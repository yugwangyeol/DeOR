"""CODA-style compositional generation for DeOR one-shot memory checkpoints.

CODA (arXiv:2601.01224, Table 4) evaluates compositional generation on COCO:
"Following Wu et al. (2023), these configurations are created by randomly
mixing slots within a batch", scored with FID and KID x1e3.  The CODA release
ships no mixing script, so every choice the paper leaves open (register slots,
object count, sampling with/without replacement) is an explicit flag and is
recorded in summary.json.

Why composition is exact for one-shot memory models:
  * RAE query rows are self-only (``_pgot_e8_block_standard_rae_values``), so
    ``raw_rae_hidden`` is the same 256 queries for every image.
  * ``PGOTOneShotMemoryReader`` consumes only owner units (semantic slot s_k,
    visual memories M_k) plus validity; it never sees patches or ownership.
A mixed owner set therefore decodes through the same Reader -> DiT -> RAE
decoder path as a reconstruction.  Rebuilding the unmixed set must reproduce
the model's own condition; that is checked on every batch.

Usage:
    python -m deor.eval.run_compositional_gen --help
"""
import argparse
import json
import logging
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from deor.eval.eval_recon_oracles import load_model_and_tokenizer
from deor.release_paths import coco_annotation
from deor.eval.deor_inference import pgot_forward_eval
from deor.eval.deor_metrics import FIDAccumulator, KIDAccumulator
from deor.eval.run_eval import decode_to_image, denormalize_images, load_rae_decoder
from deor.model.visual_memory import PGOTOneShotMemoryReader, _build_memory_valid_mask
from deor.train.deor_dataset import PGOTDataCollator, Pix2CapPGOTDataset

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s :: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("deor.compositional_gen")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--val_jsonl", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=4,
                   help="Images per batch; slots are mixed only within a batch (CODA protocol).")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument(
        "--expected_samples",
        type=int,
        default=0,
        help="Fail unless the unsliced evaluation manifest has this many images.",
    )
    p.add_argument("--grid_size", type=int, default=32)
    p.add_argument("--max_caption_tokens", type=int, default=1024)
    p.add_argument("--n_ovt_per_object", type=int, default=1)
    p.add_argument("--max_objects", type=int, default=50)
    p.add_argument("--image_preprocess_mode", default="coda_center_crop")
    p.add_argument("--coda_crop_size", type=int, default=512)
    p.add_argument(
        "--metric_resolution",
        type=int,
        default=0,
        help=(
            "0 scores at the decoder's native resolution. A positive size "
            "bicubic-upsamples the native generated image and compares it "
            "with an independently loaded CODA-cropped reference at that size."
        ),
    )
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--diffusion_inference_steps", type=int, default=10)
    p.add_argument("--mix_mode", choices=["random_slots", "identity"], default="random_slots",
                   help="random_slots: each object slot comes from another image in the batch. "
                        "identity: no mixing (reconstruction through the same code path).")
    p.add_argument("--register_source", choices=["random", "target", "per_register"], default="random",
                   help="Background registers: all from one random other image (random), kept from "
                        "the target (target), or each register from an independent random image.")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--kid_subsets", type=int, default=100)
    p.add_argument("--kid_subset_size", type=int, default=1000)
    p.add_argument("--save_examples", type=int, default=8,
                   help="Number of batches saved as [real | identity recon | composed] grids.")
    p.add_argument("--identity_tolerance", type=float, default=1e-3,
                   help="Max relative error between the rebuilt identity condition and the model's.")
    args = p.parse_args()
    if args.metric_resolution < 0:
        p.error("--metric_resolution must be non-negative")
    if args.expected_samples < 0:
        p.error("--expected_samples must be non-negative")
    if args.metric_resolution and args.image_preprocess_mode != "coda_center_crop":
        p.error(
            "--metric_resolution requires --image_preprocess_mode "
            "coda_center_crop so the reference preprocessing is explicit"
        )
    return args


def build_condition(model, raw_rae, semantic, memory, object_valid, object_memories, register_memories):
    """Reader condition for an arbitrary [objects | registers] owner set."""
    B, K = object_valid.shape
    R = semantic.shape[1] - K
    slot_valid = torch.cat(
        [object_valid.bool(), torch.ones(B, R, device=object_valid.device, dtype=torch.bool)], dim=1
    )
    memory_valid = _build_memory_valid_mask(
        slot_valid=slot_valid,
        object_count=K,
        object_memories_per_owner=object_memories,
        register_memories_per_owner=register_memories,
        max_memories_per_owner=memory.shape[2],
    )
    return model.pgot_e8_reader(
        rae_queries=raw_rae,
        semantic_slots=semantic,
        visual_memory=memory,
        slot_valid=slot_valid,
        memory_valid=memory_valid,
    )["condition_hidden"]


def plan_mixing(object_valid, n_registers, rng, register_source):
    """Choose donor (image, slot) pairs for every target image in the batch."""
    B, K = object_valid.shape
    valid = object_valid.cpu().tolist()
    pool = [(j, k) for j in range(B) for k in range(K) if valid[j][k]]
    plans = []
    for i in range(B):
        own = [(i, k) for k in range(K) if valid[i][k]]
        others = [j for j in range(B) if j != i]
        plan = {"with_replacement": False, "unmixed": False}
        donors = [p for p in pool if p[0] != i]
        if not others:
            plan["objects"], plan["unmixed"] = own, True
        elif len(donors) >= len(own):
            plan["objects"] = rng.sample(donors, len(own))
        elif donors:
            plan["objects"] = [rng.choice(donors) for _ in own]
            plan["with_replacement"] = True
        else:
            plan["objects"], plan["unmixed"] = own, True
        if not others or register_source == "target":
            plan["registers"] = [(i, r) for r in range(n_registers)]
        elif register_source == "random":
            j = rng.choice(others)
            plan["registers"] = [(j, r) for r in range(n_registers)]
        else:
            plan["registers"] = [(rng.choice(others), r) for r in range(n_registers)]
        plans.append(plan)
    return plans


def gather_mixed(semantic, memory, n_objects_src, plans):
    """Materialize mixed [objects | registers] tensors from donor plans."""
    B, S, D = semantic.shape
    J = memory.shape[2]
    R = S - n_objects_src
    K_mix = max((len(p["objects"]) for p in plans), default=0)
    sem = semantic.new_zeros(B, K_mix + R, D)
    mem = memory.new_zeros(B, K_mix + R, J, D)
    obj_valid = torch.zeros(B, K_mix, device=semantic.device, dtype=torch.bool)
    for i, plan in enumerate(plans):
        for t, (j, k) in enumerate(plan["objects"]):
            sem[i, t] = semantic[j, k]
            mem[i, t] = memory[j, k]
            obj_valid[i, t] = True
        for r, (j, rr) in enumerate(plan["registers"]):
            sem[i, K_mix + r] = semantic[j, n_objects_src + rr]
            mem[i, K_mix + r] = memory[j, n_objects_src + rr]
    return sem, mem, obj_valid


def seeded_noise(model, indices, seed, device):
    """Per-sample fixed x_end so reruns and identity/composed pairs share noise."""
    diff_head = model.diff_head
    C = int(diff_head.diffusion_channels)
    side = int(round(int(diff_head.diffusion_tokens) ** 0.5))
    noise = []
    for idx in indices:
        g = torch.Generator(device="cpu").manual_seed(int(seed) * 1_000_003 + int(idx))
        noise.append(torch.randn((C, side, side), generator=g, dtype=torch.float32))
    return torch.stack(noise).to(device)


@torch.no_grad()
def generate_images(model, rae_decoder, condition, x_end, guidance, device):
    cond = model._captionslot_prepare_diffusion_condition(condition).float()
    model.set_diff_fp32()
    latent = model.diff_head.infer(z=cond, x_end=x_end, guidance_level=guidance)
    return decode_to_image(rae_decoder, latent, device)


def distributed_context():
    """Initialize torchrun workers while keeping the single-GPU path unchanged."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed compositional evaluation requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def contiguous_batch_shard(n_samples, batch_size, rank, world_size):
    """Split whole batches contiguously so CODA within-batch mixing is unchanged."""
    n_batches = math.ceil(n_samples / batch_size)
    if world_size > n_batches:
        raise ValueError(
            f"world_size={world_size} exceeds the number of batches={n_batches}"
        )
    base, remainder = divmod(n_batches, world_size)
    start_batch = rank * base + min(rank, remainder)
    local_batches = base + int(rank < remainder)
    start_index = start_batch * batch_size
    end_index = min(n_samples, (start_batch + local_batches) * batch_size)
    return start_batch, start_index, end_index


def manifest_object_count(dataset, index):
    """Reproduce __getitem__'s object count without loading an image."""
    sample = dataset.samples[index]
    segments = sample.get("segments", [])
    if dataset.rebuild_caption and segments:
        _, count = dataset._build_caption_with_ovt(segments)
        return int(count)
    caption = str(sample.get("caption", ""))
    token_ids = dataset.tokenizer.encode(caption, add_special_tokens=False)
    token_ids = token_ids[: dataset.max_caption_tokens]
    return min(
        token_ids.count(dataset.ovt_token_id) // dataset.n_ovt_per_object,
        dataset.max_objects,
    )


def advance_mixing_rng(
    dataset,
    rng,
    stop_index,
    batch_size,
    n_registers,
    register_source,
    fixed_object_count=None,
):
    """Advance a later shard to the exact RNG state of the single-GPU run."""
    for start in range(0, stop_index, batch_size):
        indices = range(start, min(start + batch_size, stop_index))
        counts = (
            [int(fixed_object_count)] * len(indices)
            if fixed_object_count is not None
            else [manifest_object_count(dataset, index) for index in indices]
        )
        width = max(counts, default=0)
        object_valid = torch.zeros((len(counts), width), dtype=torch.bool)
        for row, count in enumerate(counts):
            object_valid[row, :count] = True
        plan_mixing(object_valid, n_registers, rng, register_source)


def reduce_scalar_stats(values, device, world_size, op=dist.ReduceOp.SUM):
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(tensor, op=op)
    return tensor.cpu().tolist()


def compute_global_fid(fid_acc, rank, world_size):
    """Merge exact FID sufficient statistics and compute only on rank zero."""
    names = (
        "real_features_sum",
        "real_features_cov_sum",
        "real_features_num_samples",
        "fake_features_sum",
        "fake_features_cov_sum",
        "fake_features_num_samples",
    )
    states = {name: getattr(fid_acc.metric, name) for name in names}
    if world_size > 1:
        for value in states.values():
            dist.reduce(value, dst=0, op=dist.ReduceOp.SUM)
    if rank != 0:
        return None
    from torchmetrics.image.fid import _compute_fid

    real_n = int(states["real_features_num_samples"].item())
    fake_n = int(states["fake_features_num_samples"].item())
    if real_n != fake_n or real_n < 2:
        raise ValueError(f"Invalid merged FID counts: real={real_n}, fake={fake_n}")
    real_mean = states["real_features_sum"].double() / real_n
    fake_mean = states["fake_features_sum"].double() / fake_n
    real_cov = (
        states["real_features_cov_sum"].double()
        - real_n * torch.outer(real_mean, real_mean)
    ) / (real_n - 1)
    fake_cov = (
        states["fake_features_cov_sum"].double()
        - fake_n * torch.outer(fake_mean, fake_mean)
    ) / (fake_n - 1)
    return float(_compute_fid(real_mean, real_cov, fake_mean, fake_cov).item())


def gather_variable_features(local, rank, world_size):
    """Gather variable-length Inception feature tensors in rank order."""
    if world_size == 1:
        return local
    count = torch.tensor([local.shape[0]], device=local.device, dtype=torch.long)
    counts = [torch.zeros_like(count) for _ in range(world_size)]
    dist.all_gather(counts, count)
    sizes = [int(value.item()) for value in counts]
    max_size = max(sizes)
    padded = local.new_zeros((max_size, local.shape[1]))
    padded[: local.shape[0]] = local
    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded)
    if rank != 0:
        return None
    return torch.cat([value[:size] for value, size in zip(gathered, sizes)], dim=0)


def compute_global_kid(kid_acc, rank, world_size):
    """Gather all KID features, then reproduce torchmetrics' global computation."""
    if kid_acc is None:
        return float("nan"), float("nan")
    local_real = torch.cat(kid_acc.metric.real_features, dim=0)
    local_fake = torch.cat(kid_acc.metric.fake_features, dim=0)
    real = gather_variable_features(local_real, rank, world_size)
    fake = gather_variable_features(local_fake, rank, world_size)
    if rank != 0:
        return None, None
    from torchmetrics.image.kid import poly_mmd

    if min(real.shape[0], fake.shape[0]) < kid_acc.metric.subset_size:
        raise ValueError("KID subset_size exceeds the merged feature count")
    scores = []
    for _ in range(kid_acc.metric.subsets):
        real_indices = torch.randperm(real.shape[0], device="cpu")[: kid_acc.metric.subset_size]
        fake_indices = torch.randperm(fake.shape[0], device="cpu")[: kid_acc.metric.subset_size]
        scores.append(
            poly_mmd(
                real[real_indices],
                fake[fake_indices],
                kid_acc.metric.degree,
                kid_acc.metric.gamma,
                kid_acc.metric.coef,
            )
        )
    scores = torch.stack(scores)
    return float(scores.mean().item()), float(scores.std(unbiased=False).item())


@torch.no_grad()
def main():
    args = parse_args()
    rank, local_rank, world_size = distributed_context()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    start = time.time()

    model, tokenizer, device, dtype = load_model_and_tokenizer(args)
    if not isinstance(getattr(model, "pgot_e8_reader", None), PGOTOneShotMemoryReader):
        raise ValueError(
            "Compositional generation needs a one-shot memory checkpoint "
            "(pgot_one_shot_readout_mode memory_content/memory_id); got "
            f"{type(getattr(model, 'pgot_e8_reader', None)).__name__}"
        )
    writer = model.pgot_e8_writer
    object_memories = int(writer.object_memories_per_owner)
    register_memories = int(writer.register_memories_per_owner)
    rae_decoder = load_rae_decoder(model, device=device, dtype=torch.float32)

    vt_list = model.get_vision_tower_aux_list()
    image_proc = vt_list[0].image_processor
    target_proc = vt_list[1].image_processor if len(vt_list) > 1 else image_proc
    t_mean = torch.tensor(target_proc.image_mean).view(1, -1, 1, 1)
    t_std = torch.tensor(target_proc.image_std).view(1, -1, 1, 1)
    dataset = Pix2CapPGOTDataset(
        jsonl_path=args.val_jsonl,
        tokenizer=tokenizer,
        image_processor=image_proc,
        target_image_processor=target_proc,
        grid_size=args.grid_size,
        max_caption_tokens=args.max_caption_tokens,
        n_ovt_per_object=args.n_ovt_per_object,
        max_objects=args.max_objects,
        panoptic_categories_json=coco_annotation("panoptic_val2017.json"),
        image_preprocess_mode=args.image_preprocess_mode,
        coda_crop_size=args.coda_crop_size,
        metric_image_size=args.metric_resolution,
    )
    dataset_total_samples = len(dataset)
    if args.expected_samples and dataset_total_samples != args.expected_samples:
        raise ValueError(
            f"Compositional manifest must contain {args.expected_samples} images; "
            f"found {dataset_total_samples}: {args.val_jsonl}"
        )
    n_total = min(args.max_samples, len(dataset)) if args.max_samples is not None else len(dataset)
    start_batch, shard_start, shard_end = contiguous_batch_shard(
        n_total, args.batch_size, rank, world_size
    )
    shard_dataset = torch.utils.data.Subset(dataset, range(shard_start, shard_end))
    log.info(
        "Eval set: %d images | rank=%d/%d range=[%d,%d) | mix_mode=%s "
        "register_source=%s batch=%d",
        n_total, rank, world_size, shard_start, shard_end,
        args.mix_mode, args.register_source, args.batch_size,
    )
    loader = DataLoader(
        shard_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=PGOTDataCollator(pad_token_id=tokenizer.pad_token_id),
        num_workers=args.num_workers, pin_memory=True,
    )

    fid_acc = FIDAccumulator(device=device, feature=2048)
    kid_subset_size = min(int(args.kid_subset_size), n_total)
    kid_acc = KIDAccumulator(device=device, feature=2048, subsets=int(args.kid_subsets),
                             subset_size=kid_subset_size) if kid_subset_size >= 2 else None

    rng = random.Random(args.seed)
    n_registers = int(getattr(model.config, "pgot_n_register", 4))
    fixed_object_count = (
        int(getattr(model.config, "pgot_fixed_query_owner_count", 0))
        if bool(getattr(model.config, "pgot_fixed_query_owner_enable", False))
        else None
    )
    if args.mix_mode != "identity" and shard_start:
        advance_mixing_rng(
            dataset,
            rng,
            shard_start,
            args.batch_size,
            n_registers,
            args.register_source,
            fixed_object_count=fixed_object_count,
        )
    comp_path = os.path.join(args.output_dir, "compositions.jsonl")
    shard_comp_path = (
        comp_path if world_size == 1
        else os.path.join(args.output_dir, f"compositions.rank{rank}.jsonl")
    )
    comp_file = open(shard_comp_path, "w")
    example_files = []
    identity_max_rel = 0.0
    rae_rel_std = 0.0
    mixed_delta_sum, mixed_delta_batches = 0.0, 0
    n_objects_total = n_foreign = n_replacement = n_unmixed = 0
    n_zero_object_sources = 0
    n_generated = n_real = 0
    native_generation_hw = metric_hw = real_hw = None
    global_index = shard_start

    for batch_idx, batch in enumerate(tqdm(loader, desc=f"compgen[r{rank}]")):
        global_batch_idx = start_batch + batch_idx
        B = batch["images"].shape[0]
        n_zero_object_sources += sum(int(count) == 0 for count in batch["n_objects_list"])
        indices = list(range(global_index, global_index + B))
        global_index += B
        out = pgot_forward_eval(
            model,
            images=batch["images"],
            target_images=batch["target_images"],
            caption_input_ids=batch["caption_input_ids"],
            caption_attention_mask=batch["caption_attention_mask"],
            ovt_positions_in_caption=batch["ovt_positions_in_caption"],
            ovt_valid_mask=batch["ovt_valid_mask"],
        )
        semantic = out["semantic_slots"]
        memory = out["visual_memory"]
        object_valid = out["ovt_object_valid"].bool()
        raw_rae = out["raw_rae_hidden"]
        K = object_valid.shape[1]
        R = semantic.shape[1] - K

        identity_cond = build_condition(model, raw_rae, semantic, memory, object_valid,
                                        object_memories, register_memories)
        own = out["rae_hidden"].float()
        rel = float((identity_cond.float() - own).abs().max() / own.abs().mean().clamp_min(1e-12))
        identity_max_rel = max(identity_max_rel, rel)
        if rel > args.identity_tolerance:
            # Fail on the offending batch rather than after the full run: a
            # mismatch means the rebuilt owner set is not the model's condition.
            raise RuntimeError(
                f"Identity check failed on batch {batch_idx}: relative error "
                f"{rel:.3e} > tolerance {args.identity_tolerance}"
            )
        if B > 1:
            rq = raw_rae.float()
            rae_rel_std = max(rae_rel_std, float(rq.std(dim=0).max() / rq.abs().mean().clamp_min(1e-12)))

        image_ids = list(batch["image_ids"])
        if args.mix_mode == "identity":
            plans = [{"objects": [(i, k) for k in range(K) if object_valid[i, k]],
                      "registers": [(i, r) for r in range(R)],
                      "with_replacement": False, "unmixed": True} for i in range(B)]
            condition = identity_cond
        else:
            plans = plan_mixing(object_valid, R, rng, args.register_source)
            sem_mix, mem_mix, obj_valid_mix = gather_mixed(semantic, memory, K, plans)
            condition = build_condition(model, raw_rae, sem_mix, mem_mix, obj_valid_mix,
                                        object_memories, register_memories)
            mixed_delta_sum += float((condition.float() - identity_cond.float()).abs().mean())
            mixed_delta_batches += 1

        x_end = seeded_noise(model, indices, args.seed, device)
        fake_native = generate_images(
            model, rae_decoder, condition, x_end, args.guidance_scale, device
        )
        native_generation_hw = tuple(fake_native.shape[-2:])
        if args.metric_resolution:
            if "metric_image" not in batch:
                raise RuntimeError("High-resolution metric reference missing from batch")
            real = batch["metric_image"].to(device=device, dtype=torch.float32)
            fake = F.interpolate(
                fake_native.float(),
                size=(args.metric_resolution, args.metric_resolution),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)
        else:
            real = denormalize_images(
                batch["target_images"].to(device).float(), t_mean, t_std
            )
            if real.shape[-2:] != fake_native.shape[-2:]:
                real = F.interpolate(
                    real,
                    size=fake_native.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            fake = fake_native
        real_hw = tuple(real.shape[-2:])
        metric_hw = tuple(fake.shape[-2:])
        fid_acc.add(real, fake)
        if kid_acc is not None:
            kid_acc.add(real, fake)
        n_generated += fake.shape[0]
        n_real += real.shape[0]

        for i, plan in enumerate(plans):
            n_objects_total += len(plan["objects"])
            n_foreign += sum(1 for j, _ in plan["objects"] if j != i)
            n_replacement += int(plan["with_replacement"])
            n_unmixed += int(plan["unmixed"])
            comp_file.write(json.dumps({
                "index": indices[i],
                "target_image_id": image_ids[i],
                "objects": [{"image_id": image_ids[j], "object_index": k} for j, k in plan["objects"]],
                "registers": [{"image_id": image_ids[j], "register_index": r} for j, r in plan["registers"]],
                "with_replacement": plan["with_replacement"],
            }) + "\n")

        if global_batch_idx < args.save_examples:
            from torchvision.utils import save_image

            recon_native = fake_native if args.mix_mode == "identity" else generate_images(
                model, rae_decoder, identity_cond, x_end, args.guidance_scale, device)
            recon = (
                F.interpolate(
                    recon_native.float(),
                    size=(args.metric_resolution, args.metric_resolution),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0.0, 1.0)
                if args.metric_resolution
                else recon_native
            )
            grid_path = os.path.join(
                args.output_dir,
                "examples",
                f"batch{global_batch_idx:03d}_real_recon_composed.png",
            )
            os.makedirs(os.path.dirname(grid_path), exist_ok=True)
            save_image(torch.cat([real, recon, fake]).cpu(), grid_path, nrow=B, padding=2)
            example_files.append(grid_path)
    comp_file.close()
    if world_size > 1:
        dist.barrier()
        if rank == 0:
            with open(comp_path, "w") as destination:
                for shard_rank in range(world_size):
                    part = os.path.join(
                        args.output_dir, f"compositions.rank{shard_rank}.jsonl"
                    )
                    with open(part) as source:
                        for line in source:
                            destination.write(line)
                    os.remove(part)
        dist.barrier()

    fid = compute_global_fid(fid_acc, rank, world_size)
    kid_mean, kid_std = compute_global_kid(kid_acc, rank, world_size)
    sum_stats = reduce_scalar_stats(
        [
            mixed_delta_sum,
            mixed_delta_batches,
            n_objects_total,
            n_foreign,
            n_replacement,
            n_unmixed,
            n_zero_object_sources,
            n_generated,
            n_real,
        ],
        device,
        world_size,
    )
    (
        mixed_delta_sum,
        mixed_delta_batches,
        n_objects_total,
        n_foreign,
        n_replacement,
        n_unmixed,
        n_zero_object_sources,
        n_generated,
        n_real,
    ) = sum_stats
    identity_max_rel, rae_rel_std, peak_gpu_memory, elapsed_sec = reduce_scalar_stats(
        [
            identity_max_rel,
            rae_rel_std,
            torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0,
            time.time() - start,
        ],
        device,
        world_size,
        op=dist.ReduceOp.MAX,
    )
    n_generated, n_real = int(round(n_generated)), int(round(n_real))
    n_zero_object_sources = int(round(n_zero_object_sources))
    n_replacement, n_unmixed = int(round(n_replacement)), int(round(n_unmixed))

    if rank != 0:
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return
    summary = {
        "task": "compositional_generation",
        "protocol": ("CODA Table 4 (arXiv:2601.01224): 'configurations are created by randomly "
                     "mixing slots within a batch'; FID and KID x1e3 of composed images vs real images. "
                     "CODA publishes no mixing script: register handling, object count and sampling "
                     "rule below are DeOR choices."),
        "mixing_rule": ("each target keeps its own object count; every object slot (semantic slot + "
                        "its visual memories) is drawn without replacement from the other images' "
                        "valid objects in the same batch; registers follow register_source"),
        "model_path": args.model_path,
        "manifest_path": args.val_jsonl,
        "dataset_total_samples": dataset_total_samples,
        "full_split_evaluated": args.max_samples is None,
        "includes_objectless_images": True,
        "one_shot_readout_mode": str(getattr(model.config, "pgot_one_shot_readout_mode", "")),
        "object_memories_per_owner": object_memories,
        "register_memories_per_owner": register_memories,
        "mix_mode": args.mix_mode,
        "register_source": args.register_source,
        "batch_size_mixing_pool": args.batch_size,
        "distributed_world_size": world_size,
        "distributed_sharding": "contiguous_whole_batches",
        "seed": args.seed,
        "caption_mode": "teacher_forced",
        "diffusion_inference_steps": args.diffusion_inference_steps,
        "guidance_scale": args.guidance_scale,
        "real_reference": (
            "independently loaded CODA center crop at metric resolution"
            if args.metric_resolution
            else "native target-processor image, one real per generated image"
        ),
        "real_resolution": list(real_hw) if real_hw else None,
        "native_generation_resolution": (
            list(native_generation_hw) if native_generation_hw else None
        ),
        "metric_resolution": list(metric_hw) if metric_hw else None,
        "generation_output_resampling": (
            "bicubic_antialias" if args.metric_resolution else "none_native_decoder_output"
        ),
        "native_256_generation_claimed": False,
        "n_real": n_real,
        "n_generated": n_generated,
        "zero_object_source_images": n_zero_object_sources,
        "FID": fid,
        "KID_x1e3_mean": kid_mean * 1e3,
        "KID_x1e3_std": kid_std * 1e3,
        "kid_subsets": int(args.kid_subsets),
        "kid_subset_size": kid_subset_size,
        "identity_check": {
            "passed": identity_max_rel <= args.identity_tolerance,
            "max_relative_error": identity_max_rel,
            "tolerance": args.identity_tolerance,
        },
        "raw_rae_query_batch_std": rae_rel_std,
        "mix_stats": {
            "mean_objects_per_image": n_objects_total / max(n_generated, 1),
            "foreign_object_slot_fraction": n_foreign / max(n_objects_total, 1),
            "images_sampled_with_replacement": n_replacement,
            "images_left_unmixed": n_unmixed,
            "mixed_condition_mean_abs_delta": (mixed_delta_sum / mixed_delta_batches
                                               if mixed_delta_batches else 0.0),
        },
        "peak_gpu_memory_GiB": peak_gpu_memory,
        "elapsed_sec": elapsed_sec,
        "compositions_file": comp_path,
        "example_files": example_files,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info("FID=%.3f KID(x1e3)=%.3f±%.3f | identity max rel err=%.2e | n=%d -> %s",
             fid, kid_mean * 1e3, kid_std * 1e3, identity_max_rel, n_generated, args.output_dir)
    if not summary["identity_check"]["passed"]:
        raise RuntimeError(f"Identity check failed: {summary['identity_check']}")
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
