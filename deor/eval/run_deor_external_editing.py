"""Run DeOR removal or full object replacement on canonical editing pairs.

This evaluator is paired with the exported LaMa/AnyDoor oracle-region inputs:

* ``removal`` supports either DeOR's predicted owner support (mask-free) or an
  oracle GT mask.  The selected support is excluded while the Writer is
  recomputed for every owner, and the target owner is then removed.  For
  training-free localization ablations, the non-target memories can instead
  be preserved and/or the removal condition can be spatially gated.
* ``replacement`` replaces the target owner's complete DeOR representation
  (semantic token and visual memories) with the canonical donor owner's bundle.
  It can optionally project the oracle target mask onto the spatial RAE-token
  grid and use the replacement condition only inside that region.

The default remains mask-free.  ``--removal_mask_source oracle_gt`` and
``--replacement_mask_source oracle_gt`` explicitly pass the shared evaluation
mask to DeOR.  The self reconstruction and the edit use the same per-pair
diffusion seed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from deor.eval.eval_recon_oracles import build_loader, load_model_and_tokenizer
from deor.eval.deor_inference import generate_siglip_latent, pgot_forward_eval
from deor.eval.probe_object_editing import condition_from_units, owner_units
from deor.eval.probe_removal_and_instruction import rewrite_memories, units_with_memory
from deor.eval.run_eval import decode_to_image, denormalize_images, load_rae_decoder
from deor.model.visual_memory import PGOTOneShotMemoryReader
from deor.train.deor_dataset import PGOTDataCollator


LOG = logging.getLogger("deor.deor_external_editing")


def _read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _resolve_manifest_asset(raw_path: str | Path, manifest_path: str | Path) -> Path:
    """Resolve an asset after a manifest has been copied to another machine.

    Existing absolute paths are preferred.  For the canonical oracle manifest,
    fall back to the path below its local ``oracle_inputs`` directory.
    """
    path = Path(raw_path).expanduser()
    if path.exists():
        return path.resolve()

    parts = path.parts
    if "oracle_inputs" in parts:
        suffix = parts[parts.index("oracle_inputs") + 1:]
        candidate = Path(manifest_path).expanduser().resolve().parent.joinpath(*suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Manifest asset does not exist: {path} (manifest={manifest_path})"
    )


def _oracle_mask_to_patch_exclusion(
    mask_path: str | Path,
    *,
    grid_size: int,
    device: torch.device,
    dilation_patches: int = 0,
) -> torch.Tensor:
    """Convert a binary image-space GT mask to DeOR's patch exclusion mask."""
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, received {grid_size}")
    if dilation_patches < 0:
        raise ValueError(
            f"dilation_patches must be non-negative, received {dilation_patches}"
        )
    array = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    mask = torch.from_numpy((array >= 128).astype(np.float32)).to(device)
    excluded = F.adaptive_max_pool2d(
        mask.view(1, 1, *mask.shape), (grid_size, grid_size)
    ) > 0
    if dilation_patches:
        kernel_size = 2 * dilation_patches + 1
        excluded = F.max_pool2d(
            excluded.float(), kernel_size=kernel_size, stride=1,
            padding=dilation_patches,
        ) > 0
    return excluded.view(1, -1)


def _oracle_mask_to_rae_weights(
    mask_path: str | Path,
    *,
    num_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    dilation_tokens: int = 0,
) -> torch.Tensor:
    """Project an image-space GT mask to soft spatial RAE-token weights.

    Area pooling retains fractional boundary coverage instead of turning every
    touched token fully on.  The result has shape ``[1, num_tokens, 1]`` and is
    suitable for blending the self and replacement conditions.
    """
    grid_size = math.isqrt(num_tokens)
    if grid_size * grid_size != num_tokens:
        raise ValueError(
            f"RAE token count must form a square grid, received {num_tokens}"
        )
    if dilation_tokens < 0:
        raise ValueError(
            f"dilation_tokens must be non-negative, received {dilation_tokens}"
        )
    array = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    mask = torch.from_numpy((array >= 128).astype(np.float32)).to(device)
    weights = F.adaptive_avg_pool2d(
        mask.view(1, 1, *mask.shape), (grid_size, grid_size)
    )
    if dilation_tokens:
        kernel_size = 2 * dilation_tokens + 1
        weights = F.max_pool2d(
            weights,
            kernel_size=kernel_size,
            stride=1,
            padding=dilation_tokens,
        )
    return weights.flatten(2).transpose(1, 2).to(dtype=dtype)


def _patch_ring_from_exclusion(
    excluded: torch.Tensor,
    *,
    dilation_patches: int,
) -> torch.Tensor:
    """Return non-target patches in a ring around an excluded target mask."""
    if excluded.ndim != 2 or excluded.shape[0] != 1:
        raise ValueError(
            f"excluded must have shape [1, P], received {tuple(excluded.shape)}"
        )
    grid_size = math.isqrt(int(excluded.shape[1]))
    if grid_size * grid_size != int(excluded.shape[1]):
        raise ValueError(
            f"Patch count must form a square grid, received {excluded.shape[1]}"
        )
    if dilation_patches < 1:
        raise ValueError(
            "dilation_patches must be at least one for a non-empty patch ring"
        )
    target = excluded.view(1, 1, grid_size, grid_size)
    kernel_size = 2 * dilation_patches + 1
    expanded = F.max_pool2d(
        target.float(),
        kernel_size=kernel_size,
        stride=1,
        padding=dilation_patches,
    ) > 0
    return (expanded & ~target).view(1, -1)


def _fill_rae_queries_from_ring(
    raw_rae_hidden: torch.Tensor,
    mask_path: str | Path,
    *,
    dilation_tokens: int,
) -> tuple[torch.Tensor, dict]:
    """Replace target-region RAE queries by the mean query of a local ring."""
    if dilation_tokens < 1:
        raise ValueError("RAE query ring dilation must be at least one token")
    num_tokens = int(raw_rae_hidden.shape[1])
    weights = _oracle_mask_to_rae_weights(
        mask_path,
        num_tokens=num_tokens,
        device=raw_rae_hidden.device,
        dtype=raw_rae_hidden.dtype,
        dilation_tokens=0,
    )
    grid_size = math.isqrt(num_tokens)
    target = (weights.transpose(1, 2).view(1, 1, grid_size, grid_size) > 0)
    kernel_size = 2 * dilation_tokens + 1
    expanded = F.max_pool2d(
        target.float(),
        kernel_size=kernel_size,
        stride=1,
        padding=dilation_tokens,
    ) > 0
    ring = (expanded & ~target).view(1, num_tokens)
    outside = (~target).view(1, num_tokens)
    support = ring if bool(ring.any()) else outside
    if not bool(support.any()):
        fill_query = raw_rae_hidden.mean(dim=1, keepdim=True)
        fallback = "global_all_tokens"
    else:
        support_weights = support.to(raw_rae_hidden.dtype).unsqueeze(-1)
        fill_query = (
            (raw_rae_hidden * support_weights).sum(dim=1, keepdim=True)
            / support_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        )
        fallback = "global_outside" if support is outside else "none"
    filled = torch.lerp(raw_rae_hidden, fill_query.expand_as(raw_rae_hidden), weights)
    return filled, {
        "query_fill_mode": "ring_mean",
        "query_ring_dilation_tokens": int(dilation_tokens),
        "query_ring_token_count": int(ring.sum()),
        "query_target_token_count": int(target.sum()),
        "query_ring_fallback": fallback,
    }


def _save_image(image: torch.Tensor, path: Path) -> None:
    array = (
        image.detach().float().clamp(0, 1).mul(255).round().byte()
        .permute(1, 2, 0).cpu().numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)


def _cpu_tensor(value):
    return value.detach().cpu() if torch.is_tensor(value) else value


def _cuda_record(record: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in record.items()
    }


def _mask_normalized_image(
    image: torch.Tensor,
    mask_path: str | Path,
) -> torch.Tensor:
    """Mean-fill a normalized image inside an oracle mask before encoding."""
    array = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    mask = torch.from_numpy((array >= 128).astype(np.float32)).view(1, 1, *array.shape)
    mask = F.interpolate(mask, size=image.shape[-2:], mode="nearest")[0].to(
        device=image.device, dtype=image.dtype
    )
    return image * (1.0 - mask)


def _target_free_sample(
    dataset,
    sample_index: int,
    target_object: int,
    mask_path: str | Path,
) -> tuple[dict, str, str]:
    """Build a masked-image sample with the selected object chunk removed."""
    sample = dict(dataset[sample_index])
    raw = dataset.samples[sample_index]
    if str(raw.get("dataset_type", "")).lower() == "coco_instance":
        source_segments, _ = dataset._prepare_coco_instance_segments(raw)
    else:
        source_segments = list(raw["segments"])

    visible_segments = source_segments[: int(sample["n_objects"])]
    if target_object < 0 or target_object >= len(visible_segments):
        raise IndexError(
            f"target_object={target_object} is outside {len(visible_segments)} caption objects"
        )
    removed_category = str(visible_segments[target_object].get("category", "unknown"))
    kept_segments = (
        visible_segments[:target_object] + visible_segments[target_object + 1 :]
    )
    caption, used = dataset._build_caption_with_ovt(kept_segments)
    if used != len(kept_segments):
        raise RuntimeError(
            "Target-free caption unexpectedly exceeded the caption budget: "
            f"kept={len(kept_segments)} used={used}"
        )

    token_ids = dataset.tokenizer.encode(caption, add_special_tokens=False)
    caption_ids = torch.tensor(token_ids, dtype=torch.long)
    positions = torch.nonzero(
        caption_ids == int(dataset.ovt_token_id), as_tuple=False
    ).flatten()
    max_ovts = int(dataset.max_objects * dataset.n_ovt_per_object)
    if positions.numel() > max_ovts:
        raise RuntimeError(
            f"Target-free caption has {positions.numel()} OVTs, maximum is {max_ovts}"
        )
    ovt_positions = torch.zeros(max_ovts, dtype=torch.long)
    ovt_valid = torch.zeros(max_ovts, dtype=torch.bool)
    ovt_positions[: positions.numel()] = positions
    ovt_valid[: positions.numel()] = True

    sample["image"] = _mask_normalized_image(sample["image"], mask_path)
    sample["target_image"] = _mask_normalized_image(sample["target_image"], mask_path)
    sample["caption_input_ids"] = caption_ids
    sample["ovt_positions_in_caption"] = ovt_positions
    sample["ovt_valid_mask"] = ovt_valid
    sample["n_objects"] = int(used)
    sample["caption_text"] = caption
    return sample, caption, removed_category


@torch.no_grad()
def run(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    torch.set_num_threads(int(args.cpu_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rows = _read_jsonl(args.pair_manifest)
    start = max(0, int(args.start))
    stop = len(rows) if int(args.limit) <= 0 else min(len(rows), start + int(args.limit))
    rows = rows[start:stop]
    if not rows:
        raise ValueError("No canonical pairs selected")

    oracle_by_pair: dict[int, dict] = {}
    oracle_mask_requested = (
        args.task == "removal" and args.removal_mask_source == "oracle_gt"
    ) or (
        args.task == "replacement" and args.replacement_mask_source == "oracle_gt"
    )
    if oracle_mask_requested:
        if not args.oracle_manifest:
            raise ValueError(
                "--oracle_manifest is required when an oracle GT mask is requested"
            )
        oracle_rows = _read_jsonl(args.oracle_manifest)
        oracle_by_pair = {int(row["pair_index"]): row for row in oracle_rows}
        missing = [
            int(row["pair_index"]) for row in rows
            if int(row["pair_index"]) not in oracle_by_pair
        ]
        if missing:
            raise ValueError(
                f"Oracle manifest is missing {len(missing)} selected pairs; first={missing[0]}"
            )
    if (
        args.task == "removal"
        and args.removal_representation_mode == "masked_reencode_target_free"
        and args.removal_mask_source != "oracle_gt"
    ):
        raise ValueError(
            "--removal_representation_mode masked_reencode_target_free requires "
            "--removal_mask_source oracle_gt"
        )
    if (
        args.removal_target_region_condition == "register_only"
        and args.removal_representation_mode != "masked_reencode_target_free"
    ):
        raise ValueError(
            "--removal_target_region_condition register_only requires "
            "--removal_representation_mode masked_reencode_target_free"
        )
    if args.task == "removal" and args.removal_memory_mode == "local_background":
        if args.removal_mask_source != "oracle_gt":
            raise ValueError(
                "--removal_memory_mode local_background requires "
                "--removal_mask_source oracle_gt"
            )
        if args.removal_representation_mode != "standard":
            raise ValueError(
                "local_background operates on the standard full-image encoding"
            )
        if args.removal_latent_gating == "none":
            raise ValueError(
                "local_background requires hard or soft latent gating"
            )
        if not 0.0 <= float(args.removal_ring_mix) <= 1.0:
            raise ValueError("--removal_ring_mix must be within [0, 1]")
    if args.task == "removal" and (
        args.removal_query_fill_mode != "original"
        or args.removal_target_fill_mode != "reader"
    ):
        if args.removal_mask_source != "oracle_gt":
            raise ValueError("Query/prior target fill requires an oracle GT mask")
        if args.removal_memory_mode != "preserve_non_target":
            raise ValueError(
                "Query/prior target fill requires preserve_non_target memory mode"
            )
        if args.removal_latent_gating == "none":
            raise ValueError("Query/prior target fill requires hard or soft gating")

    model, tokenizer, device, _ = load_model_and_tokenizer(args)
    if not isinstance(getattr(model, "pgot_e8_reader", None), PGOTOneShotMemoryReader):
        raise ValueError("This evaluator requires a one-shot visual-memory checkpoint")
    object_memories = int(model.pgot_e8_writer.object_memories_per_owner)
    register_memories = int(model.pgot_e8_writer.register_memories_per_owner)
    decoder = load_rae_decoder(model, device=device, dtype=torch.float32)

    loader = build_loader(args, tokenizer, model, args.val_jsonl, shuffle=False, max_samples=None)
    dataset = loader.dataset
    collator = PGOTDataCollator(pad_token_id=tokenizer.pad_token_id)
    target_processor = model.get_vision_tower_aux_list()[-1].image_processor
    target_mean = torch.tensor(target_processor.image_mean)
    target_std = torch.tensor(target_processor.image_std)

    needed = {int(row["target_sample_index"]) for row in rows}
    if args.task == "replacement":
        needed.update(int(row["donor_sample_index"]) for row in rows)

    keep_keys = {
        "raw_rae_hidden", "rae_hidden", "semantic_slots", "visual_memory",
        "ovt_object_valid", "ovt_object_probs", "ovt_void_probs",
        "img_hidden", "raw_img_features",
    }
    cache: dict[int, dict] = {}
    LOG.info("Caching %d required images", len(needed))
    for position, sample_index in enumerate(sorted(needed), 1):
        batch = collator([dataset[sample_index]])
        out = pgot_forward_eval(
            model,
            images=batch["images"],
            target_images=batch["target_images"],
            caption_input_ids=batch["caption_input_ids"],
            caption_attention_mask=batch["caption_attention_mask"],
            ovt_positions_in_caption=batch["ovt_positions_in_caption"],
            ovt_valid_mask=batch["ovt_valid_mask"],
        )
        record = {key: _cpu_tensor(out[key]) for key in keep_keys}
        record["source"] = denormalize_images(
            batch["target_images"].float(), target_mean, target_std
        )[0].cpu()
        record["image_id"] = int(batch["image_ids"][0]) if "image_ids" in batch else int(
            dataset[sample_index]["image_id"]
        )
        cache[sample_index] = record
        if position % 25 == 0 or position == len(needed):
            LOG.info("Cached %d/%d images", position, len(needed))

    masked_cache: dict[int, dict] = {}
    if (
        args.task == "removal"
        and args.removal_representation_mode == "masked_reencode_target_free"
    ):
        LOG.info("Re-encoding %d target-free, oracle-masked removal inputs", len(rows))
        for position, spec in enumerate(rows, 1):
            pair_index = int(spec["pair_index"])
            sample_index = int(spec["target_sample_index"])
            target_object = int(spec["target_object_index"])
            oracle_row = oracle_by_pair[pair_index]
            mask_path = _resolve_manifest_asset(
                oracle_row["target_mask"], args.oracle_manifest
            )
            masked_sample, caption, removed_category = _target_free_sample(
                dataset, sample_index, target_object, mask_path
            )
            batch = collator([masked_sample])
            out = pgot_forward_eval(
                model,
                images=batch["images"],
                target_images=batch["target_images"],
                caption_input_ids=batch["caption_input_ids"],
                caption_attention_mask=batch["caption_attention_mask"],
                ovt_positions_in_caption=batch["ovt_positions_in_caption"],
                ovt_valid_mask=batch["ovt_valid_mask"],
            )
            record = {key: _cpu_tensor(out[key]) for key in keep_keys}
            record["target_free_caption"] = caption
            record["removed_category"] = removed_category
            masked_cache[pair_index] = record
            if position % 25 == 0 or position == len(rows):
                LOG.info("Re-encoded %d/%d masked inputs", position, len(rows))

    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    result_rows = []

    for position, spec in enumerate(rows, 1):
        pair_index = int(spec["pair_index"])
        target_index = int(spec["target_sample_index"])
        target_object = int(spec["target_object_index"])
        target = _cuda_record(cache[target_index], device)
        if not bool(target["ovt_object_valid"][0, target_object]):
            raise RuntimeError(f"Invalid target owner at pair {pair_index}")

        target_objects, target_registers = owner_units(target)
        if target_object >= len(target_objects):
            raise RuntimeError(f"Target owner index out of compact range at pair {pair_index}")

        if args.task == "removal":
            mask_path = None
            expected_patches = int(target["img_hidden"].shape[1])
            if args.removal_mask_source == "none":
                if args.removal_memory_mode != "preserve_non_target":
                    raise ValueError(
                        "--removal_mask_source none requires "
                        "--removal_memory_mode preserve_non_target"
                    )
                if args.removal_latent_gating != "none":
                    raise ValueError(
                        "--removal_mask_source none requires "
                        "--removal_latent_gating none"
                    )
                # Owner-drop-only ablation: the selected owner identity comes
                # from the canonical pair manifest. No spatial mask is used to
                # rewrite or gate the generation condition.
                excluded = torch.zeros(
                    (1, expected_patches), dtype=torch.bool, device=device
                )
                operation = "remove_owner_drop_only"
                mask_metadata = {
                    "mask_source": "none",
                    "spatial_mask_used_for_generation": False,
                }
            elif args.removal_mask_source == "predicted_owner":
                owner_probs = torch.cat(
                    [target["ovt_object_probs"], target["ovt_void_probs"]], dim=1
                )
                predicted = owner_probs.argmax(dim=1) == target_object
                excluded = F.max_pool2d(
                    predicted.view(1, 1, args.grid_size, args.grid_size).float(),
                    kernel_size=3, stride=1, padding=1,
                ).view(1, -1) > 0
                operation = "remove_masked_pred_dil"
                mask_metadata = {"mask_source": "predicted_owner", "dilation_patches": 1}
            else:
                oracle_row = oracle_by_pair[pair_index]
                mask_path = _resolve_manifest_asset(
                    oracle_row["target_mask"], args.oracle_manifest
                )
                excluded = _oracle_mask_to_patch_exclusion(
                    mask_path,
                    grid_size=args.grid_size,
                    device=device,
                    dilation_patches=args.oracle_mask_dilation_patches,
                )
                operation = "remove_masked_oracle_gt"
                mask_metadata = {
                    "mask_source": "oracle_gt",
                    "oracle_mask_path": str(mask_path),
                    "dilation_patches": int(args.oracle_mask_dilation_patches),
                }
            if excluded.shape != (1, expected_patches):
                raise RuntimeError(
                    f"Removal mask has shape {tuple(excluded.shape)}, expected "
                    f"(1, {expected_patches}) at pair {pair_index}"
                )
            edited_hidden = None
            if args.removal_representation_mode == "masked_reencode_target_free":
                if args.removal_mask_source != "oracle_gt" or mask_path is None:
                    raise ValueError(
                        "masked_reencode_target_free requires oracle_gt masks"
                    )
                masked = _cuda_record(masked_cache[pair_index], device)
                rewritten = rewrite_memories(model, masked, exclude=excluded)
                objects, registers = units_with_memory(masked, rewritten)
                raw_rae_hidden = masked["raw_rae_hidden"]
                operation = "remove_masked_reencode_target_free"
                representation_metadata = {
                    "removal_representation_mode": args.removal_representation_mode,
                    "masked_before_vision_encoder": True,
                    "masked_fill": "normalized_processor_mean",
                    "target_caption_chunk_removed": True,
                    "removed_category": masked["removed_category"],
                    "target_free_caption": masked["target_free_caption"],
                }
            elif args.removal_memory_mode == "rewrite_all":
                rewritten = rewrite_memories(model, target, exclude=excluded)
                objects, registers = units_with_memory(target, rewritten)
                objects = objects[:target_object] + objects[target_object + 1:]
                raw_rae_hidden = target["raw_rae_hidden"]
                representation_metadata = {
                    "removal_representation_mode": args.removal_representation_mode,
                    "masked_before_vision_encoder": False,
                    "target_caption_chunk_removed": False,
                }
            elif args.removal_memory_mode == "preserve_non_target":
                # Dropping the target owner is sufficient for this ablation.
                # Keep every remaining owner/register exactly as encoded so
                # that mask exclusion cannot rewrite unrelated objects.
                objects = list(target_objects)
                registers = list(target_registers)
                objects = objects[:target_object] + objects[target_object + 1:]
                raw_rae_hidden = target["raw_rae_hidden"]
                representation_metadata = {
                    "removal_representation_mode": args.removal_representation_mode,
                    "masked_before_vision_encoder": False,
                    "target_caption_chunk_removed": False,
                }
            elif args.removal_memory_mode == "local_background":
                # Preserve the original non-target object memories.  Only the
                # background registers are recomputed after excluding target
                # patches, then used to fill the oracle target region.  This
                # avoids the global scene rewrite caused by rewriting every
                # object memory.
                objects = list(target_objects)
                objects = objects[:target_object] + objects[target_object + 1:]
                if args.removal_background_fill_units == "registers_only":
                    fill_objects = []
                else:
                    fill_objects = objects
                raw_rae_hidden = target["raw_rae_hidden"]

                available = ~excluded
                if not bool(available.any()):
                    global_registers = list(target_registers)
                    global_register_fallback = "original_no_available_patch"
                else:
                    global_memory = rewrite_memories(
                        model, target, exclude=excluded
                    )
                    _, global_registers = units_with_memory(target, global_memory)
                    global_register_fallback = "none"
                global_hidden = condition_from_units(
                    model, raw_rae_hidden, fill_objects, global_registers,
                    object_memories, register_memories,
                )
                edited_hidden = global_hidden

                ring_patch_count = 0
                ring_fallback = "not_requested"
                if args.removal_background_scope == "ring_global":
                    ring = _patch_ring_from_exclusion(
                        excluded,
                        dilation_patches=args.removal_ring_dilation_patches,
                    )
                    ring_patch_count = int(ring.sum())
                    if ring_patch_count:
                        ring_memory = rewrite_memories(
                            model, target, exclude=~ring
                        )
                        _, ring_registers = units_with_memory(target, ring_memory)
                        ring_hidden = condition_from_units(
                            model, raw_rae_hidden, fill_objects, ring_registers,
                            object_memories, register_memories,
                        )
                        edited_hidden = torch.lerp(
                            global_hidden,
                            ring_hidden,
                            float(args.removal_ring_mix),
                        )
                        ring_fallback = "none"
                    else:
                        ring_fallback = "global_no_ring_patch"
                operation = "remove_local_background_fill"
                registers = global_registers
                representation_metadata = {
                    "removal_representation_mode": args.removal_representation_mode,
                    "masked_before_vision_encoder": False,
                    "target_caption_chunk_removed": False,
                    "target_owner_semantic_and_visual_memory_dropped": True,
                    "non_target_object_memories": "preserved_original",
                    "background_registers": "rewritten_without_target_patches",
                    "background_fill_units": args.removal_background_fill_units,
                    "background_scope": args.removal_background_scope,
                    "available_background_patch_count": int(available.sum()),
                    "global_register_fallback": global_register_fallback,
                    "ring_dilation_patches": int(
                        args.removal_ring_dilation_patches
                    ),
                    "ring_patch_count": ring_patch_count,
                    "ring_global_mix": float(args.removal_ring_mix),
                    "ring_fallback": ring_fallback,
                }
            else:
                raise ValueError(
                    f"Unknown removal memory mode: {args.removal_memory_mode}"
                )
            if args.removal_query_fill_mode == "ring_mean":
                if mask_path is None:
                    raise ValueError("ring_mean query fill requires an oracle mask")
                raw_rae_hidden, query_metadata = _fill_rae_queries_from_ring(
                    raw_rae_hidden,
                    mask_path,
                    dilation_tokens=args.removal_query_ring_dilation_tokens,
                )
                representation_metadata.update(query_metadata)
            else:
                representation_metadata["query_fill_mode"] = "original"

            if edited_hidden is None:
                edited_hidden = condition_from_units(
                    model, raw_rae_hidden, objects, registers,
                    object_memories, register_memories,
                )
            if args.removal_target_region_condition == "register_only":
                if args.removal_representation_mode != "masked_reencode_target_free":
                    raise ValueError(
                        "register_only target-region condition requires "
                        "masked_reencode_target_free"
                    )
                register_hidden = condition_from_units(
                    model, raw_rae_hidden, [], registers,
                    object_memories, register_memories,
                )
                num_tokens = int(edited_hidden.shape[1])
                region_weights = _oracle_mask_to_rae_weights(
                    mask_path,
                    num_tokens=num_tokens,
                    device=device,
                    dtype=edited_hidden.dtype,
                    dilation_tokens=args.removal_mask_dilation_tokens,
                )
                region_weights = (region_weights > 0).to(edited_hidden.dtype)
                edited_hidden = torch.lerp(
                    edited_hidden, register_hidden, region_weights
                )
                representation_metadata.update({
                    "target_region_condition": "register_only",
                    "target_region_grid_size": math.isqrt(num_tokens),
                    "target_region_token_count": int(region_weights.sum()),
                })
            else:
                representation_metadata["target_region_condition"] = "reader_all_remaining"
            if args.removal_target_fill_mode == "dit_prior_zero":
                edited_hidden = torch.zeros_like(edited_hidden)
                representation_metadata.update({
                    "target_fill_mode": "dit_prior_zero",
                    "target_fill_condition": "zero local condition; DiT infers from surrounding condition and prior",
                })
            else:
                representation_metadata["target_fill_mode"] = "reader"
            latent_metadata = {"latent_gating": "none"}
            if args.removal_latent_gating != "none":
                if args.removal_mask_source != "oracle_gt" or mask_path is None:
                    raise ValueError(
                        "Removal latent gating requires --removal_mask_source oracle_gt"
                    )
                num_tokens = int(edited_hidden.shape[1])
                weights = _oracle_mask_to_rae_weights(
                    mask_path,
                    num_tokens=num_tokens,
                    device=device,
                    dtype=edited_hidden.dtype,
                    dilation_tokens=args.removal_mask_dilation_tokens,
                )
                if args.removal_latent_gating == "hard":
                    weights = (weights > 0).to(dtype=edited_hidden.dtype)
                self_hidden = target["rae_hidden"].to(dtype=edited_hidden.dtype)
                if self_hidden.shape != edited_hidden.shape:
                    raise RuntimeError(
                        f"Self/removal condition mismatch at pair {pair_index}: "
                        f"{tuple(self_hidden.shape)} vs {tuple(edited_hidden.shape)}"
                    )
                edited_hidden = torch.lerp(self_hidden, edited_hidden, weights)
                latent_metadata = {
                    "latent_gating": args.removal_latent_gating,
                    "latent_mask_projection": "area_pool_soft",
                    "latent_mask_grid_size": math.isqrt(num_tokens),
                    "latent_mask_weight_sum": float(weights.float().sum()),
                    "latent_mask_nonzero_token_count": int((weights > 0).sum()),
                    "latent_mask_dilation_tokens": int(
                        args.removal_mask_dilation_tokens
                    ),
                }
            edit_metadata = {
                "operation": operation,
                "excluded_patch_count": int(excluded.sum()),
                "removal_memory_mode": args.removal_memory_mode,
                **representation_metadata,
                **latent_metadata,
                **mask_metadata,
            }
        else:
            donor_index = int(spec["donor_sample_index"])
            donor_object = int(spec["donor_object_index"])
            donor = _cuda_record(cache[donor_index], device)
            if not bool(donor["ovt_object_valid"][0, donor_object]):
                raise RuntimeError(f"Invalid donor owner at pair {pair_index}")
            donor_objects, _ = owner_units(donor)
            if donor_object >= len(donor_objects):
                raise RuntimeError(f"Donor owner index out of compact range at pair {pair_index}")
            objects = list(target_objects)
            target_semantic, target_memory = target_objects[target_object]
            donor_semantic, donor_memory = donor_objects[donor_object]
            if args.replacement_mode == "full_bundle":
                replacement = (donor_semantic, donor_memory)
            elif args.replacement_mode == "visual_only":
                replacement = (target_semantic, donor_memory)
            elif args.replacement_mode == "semantic_only":
                replacement = (donor_semantic, target_memory)
            else:
                raise ValueError(f"Unknown replacement mode: {args.replacement_mode}")
            objects[target_object] = replacement
            replacement_hidden = condition_from_units(
                model, target["raw_rae_hidden"], objects, target_registers,
                object_memories, register_memories,
            )
            mask_metadata = {"mask_source": "none"}
            if args.replacement_mask_source == "oracle_gt":
                oracle_row = oracle_by_pair[pair_index]
                mask_path = _resolve_manifest_asset(
                    oracle_row["target_mask"], args.oracle_manifest
                )
                num_tokens = int(replacement_hidden.shape[1])
                weights = _oracle_mask_to_rae_weights(
                    mask_path,
                    num_tokens=num_tokens,
                    device=device,
                    dtype=replacement_hidden.dtype,
                    dilation_tokens=args.replacement_mask_dilation_tokens,
                )
                if weights.shape != (1, num_tokens, 1):
                    raise RuntimeError(
                        f"Replacement mask has shape {tuple(weights.shape)}, expected "
                        f"(1, {num_tokens}, 1) at pair {pair_index}"
                    )
                self_hidden = target["rae_hidden"].to(dtype=replacement_hidden.dtype)
                if self_hidden.shape != replacement_hidden.shape:
                    raise RuntimeError(
                        f"Self/replacement condition mismatch at pair {pair_index}: "
                        f"{tuple(self_hidden.shape)} vs {tuple(replacement_hidden.shape)}"
                    )
                edited_hidden = torch.lerp(self_hidden, replacement_hidden, weights)
                mask_metadata = {
                    "mask_source": "oracle_gt",
                    "oracle_mask_path": str(mask_path),
                    "mask_projection": "area_pool_soft",
                    "mask_grid_size": math.isqrt(num_tokens),
                    "mask_weight_sum": float(weights.float().sum()),
                    "mask_nonzero_token_count": int((weights > 0).sum()),
                    "dilation_tokens": int(args.replacement_mask_dilation_tokens),
                }
            else:
                edited_hidden = replacement_hidden
            edit_metadata = {
                "operation": f"replace_{args.replacement_mode}",
                "replacement_mode": args.replacement_mode,
                "donor_sample_index": donor_index,
                "donor_object_index": donor_object,
                "donor_image_id": int(donor["image_id"]),
                **mask_metadata,
            }
            _save_image(
                donor["source"], image_dir / f"pair_{pair_index:04d}_donor_source.png"
            )

        generation_seed = int(spec.get("diffusion_seed", args.seed + pair_index))
        generated = {}
        for name, hidden in (("self", target["rae_hidden"]), ("edited", edited_hidden)):
            torch.manual_seed(generation_seed)
            latent = generate_siglip_latent(
                model, hidden, guidance_level=args.guidance_scale
            ).float()
            generated[name] = decode_to_image(decoder, latent, device)[0]
            _save_image(
                generated[name], image_dir / f"pair_{pair_index:04d}_{name}.png"
            )
        _save_image(
            target["source"], image_dir / f"pair_{pair_index:04d}_target_source.png"
        )
        result_rows.append({
            "pair_index": pair_index,
            "category_id": int(spec["category_id"]),
            "target_sample_index": target_index,
            "target_object_index": target_object,
            "target_image_id": int(target["image_id"]),
            "diffusion_seed": generation_seed,
            **edit_metadata,
        })
        LOG.info("[%d/%d] pair=%d task=%s", position, len(rows), pair_index, args.task)

    elapsed = time.perf_counter() - started
    summary = {
        "task": args.task,
        "model_path": args.model_path,
        "pair_manifest": args.pair_manifest,
        "num_pairs": len(result_rows),
        "num_generated_outputs": 2 * len(result_rows),
        "elapsed_seconds": elapsed,
        "seconds_per_pair": elapsed / len(result_rows),
        "diffusion_inference_steps": args.diffusion_inference_steps,
        "guidance_scale": args.guidance_scale,
        "protocol": {
            "gt_masks_enter_deor": bool(
                oracle_mask_requested
            ),
            "same_seed_for_self_and_edit": True,
            "removal_mask_source": args.removal_mask_source,
            "removal_memory_mode": args.removal_memory_mode,
            "removal_background_scope": args.removal_background_scope,
            "removal_background_fill_units": args.removal_background_fill_units,
            "removal_query_fill_mode": args.removal_query_fill_mode,
            "removal_target_fill_mode": args.removal_target_fill_mode,
            "removal_ring_dilation_patches": args.removal_ring_dilation_patches,
            "removal_ring_mix": args.removal_ring_mix,
            "removal_representation_mode": args.removal_representation_mode,
            "removal_target_region_condition": args.removal_target_region_condition,
            "removal_latent_gating": args.removal_latent_gating,
            "replacement_mask_source": args.replacement_mask_source,
            "removal": (
                "selected target owner's semantic token and complete visual-memory "
                "bundle are dropped; all non-target object and register memories are "
                "preserved exactly; no spatial mask or latent gate enters generation"
                if (
                    args.removal_memory_mode == "preserve_non_target"
                    and args.removal_mask_source == "none"
                    and args.removal_latent_gating == "none"
                ) else (
                    f"{args.removal_mask_source} support; target owner drop; "
                    f"memory_mode={args.removal_memory_mode}; "
                    f"latent_gating={args.removal_latent_gating}"
                )
            ),
            "replacement": {
                "full_bundle": "donor semantic token and complete visual-memory bundle replace target owner",
                "visual_only": "donor visual-memory bundle replaces target memory; target semantic token is retained",
                "semantic_only": "donor semantic token replaces target semantic token; target visual memory is retained",
            }[args.replacement_mode] + (
                "; oracle GT target mask is area-pooled to the square RAE-token grid "
                f"and softly gates replacement condition ({int(args.replacement_mask_dilation_tokens)}-token dilation)"
                if args.replacement_mask_source == "oracle_gt" else
                "; no spatial replacement mask"
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output_dir / "records.jsonl").open("w") as stream:
        for row in result_rows:
            stream.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("removal", "replacement"), required=True)
    parser.add_argument(
        "--replacement_mode",
        choices=("full_bundle", "visual_only", "semantic_only"),
        default="full_bundle",
        help="Which part of the target owner to replace for task=replacement.",
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_init_path", default=None)
    parser.add_argument("--pair_manifest", required=True)
    parser.add_argument(
        "--removal_mask_source",
        choices=("none", "predicted_owner", "oracle_gt"),
        default="predicted_owner",
        help=(
            "Spatial support used by task=removal. oracle_gt requires "
            "--oracle_manifest; none is valid only for owner-drop-only "
            "(preserve_non_target + latent_gating=none)."
        ),
    )
    parser.add_argument(
        "--oracle_manifest",
        default="",
        help="Manifest containing pair_index and target_mask for oracle GT masking.",
    )
    parser.add_argument(
        "--oracle_mask_dilation_patches",
        type=int,
        default=0,
        help="Optional dilation radius on the DeOR patch grid for oracle GT masks.",
    )
    parser.add_argument(
        "--removal_memory_mode",
        choices=("rewrite_all", "preserve_non_target", "local_background"),
        default="rewrite_all",
        help=(
            "rewrite_all keeps the original removal implementation; "
            "preserve_non_target drops the target owner without rewriting "
            "the remaining object/register memories; local_background preserves "
            "non-target object memories and rewrites only background registers."
        ),
    )
    parser.add_argument(
        "--removal_background_scope",
        choices=("global", "ring_global"),
        default="global",
        help=(
            "For local_background, use registers written from all non-target "
            "patches or mix them with registers written from a local mask ring."
        ),
    )
    parser.add_argument(
        "--removal_background_fill_units",
        choices=("remaining_objects_and_registers", "registers_only"),
        default="remaining_objects_and_registers",
        help=(
            "Units supplied to the Reader for the local-background fill branch. "
            "registers_only prevents cross-owner object-memory leakage inside "
            "the target region; the original self condition remains outside it."
        ),
    )
    parser.add_argument(
        "--removal_ring_dilation_patches",
        type=int,
        default=4,
        help="Outer radius of the local background ring on the Writer patch grid.",
    )
    parser.add_argument(
        "--removal_ring_mix",
        type=float,
        default=0.7,
        help="Weight of local-ring condition in the ring_global background fill.",
    )
    parser.add_argument(
        "--removal_query_fill_mode",
        choices=("original", "ring_mean"),
        default="original",
        help=(
            "Optionally replace target-region RAE Reader queries with the mean "
            "query from a local non-target ring."
        ),
    )
    parser.add_argument(
        "--removal_query_ring_dilation_tokens",
        type=int,
        default=2,
        help="Outer radius of the local RAE-query ring in 16x16 token space.",
    )
    parser.add_argument(
        "--removal_target_fill_mode",
        choices=("reader", "dit_prior_zero"),
        default="reader",
        help=(
            "Use the edited Reader condition in the target region, or blank the "
            "local condition so the unchanged DiT prior and surroundings fill it."
        ),
    )
    parser.add_argument(
        "--removal_representation_mode",
        choices=("standard", "masked_reencode_target_free"),
        default="standard",
        help=(
            "standard edits cached full-image representations. "
            "masked_reencode_target_free mean-fills the oracle target before "
            "both vision encoders, removes its caption chunk, and reruns the "
            "MLLM, Writer, and Reader."
        ),
    )
    parser.add_argument(
        "--removal_target_region_condition",
        choices=("reader", "register_only"),
        default="reader",
        help=(
            "For masked_reencode_target_free, optionally replace Reader tokens "
            "inside the oracle target region by a register-only condition."
        ),
    )
    parser.add_argument(
        "--removal_latent_gating",
        choices=("none", "hard", "soft"),
        default="none",
        help=(
            "Optionally blend the removal condition with the self condition "
            "on the oracle-mask-projected RAE token grid."
        ),
    )
    parser.add_argument(
        "--removal_mask_dilation_tokens",
        type=int,
        default=0,
        help="Optional dilation radius for removal gating on the RAE token grid.",
    )
    parser.add_argument(
        "--replacement_mask_source",
        choices=("none", "oracle_gt"),
        default="none",
        help=(
            "Spatial gating for task=replacement. oracle_gt softly blends the "
            "replacement condition inside the shared target mask."
        ),
    )
    parser.add_argument(
        "--replacement_mask_dilation_tokens",
        type=int,
        default=0,
        help="Optional dilation radius on the spatial RAE-token grid.",
    )
    parser.add_argument("--val_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--max_caption_tokens", type=int, default=1024)
    parser.add_argument("--n_ovt_per_object", type=int, default=1)
    parser.add_argument("--max_objects", type=int, default=50)
    parser.add_argument("--image_preprocess_mode", default="coda_center_crop")
    parser.add_argument("--coda_crop_size", type=int, default=512)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--diffusion_inference_steps", type=int, default=10)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu_threads", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s :: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
