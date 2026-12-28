"""Full COCO, VOC, ADE20K, EntitySeg, FSS-1000, UVO and MOVi adapters."""

import json

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from deor.constants import OVT_TOKEN, SCENE_END_TOKEN, THING_TOKEN
from deor.train.deor_dataset import _coda_center_crop_image, _pil_resample


# ADE20K instance categories that are identical to, synonyms of, or clear
# refinements of COCO-80 categories.  Excluding these produces a conservative
# category-novel split instead of claiming that related labels are unseen.
_ADE_COCO_OVERLAP_NAMES = {
    "person", "table", "chair", "car", "sofa", "armchair", "seat", "desk",
    "refrigerator", "case", "pool table", "coffee table", "toilet", "book",
    "bench", "stove", "computer", "swivel chair", "boat", "bus", "truck",
    "television receiver", "airplane", "apparel", "bottle", "van", "ship",
    "plaything", "stool", "bag", "minibike", "oven", "ball", "food",
    "microwave", "animal", "bicycle", "screen", "vase", "traffic light",
    "monitor", "glass", "clock",
}


def load_ade20k_instance_metadata(
    metadata_root: str = "data/ade20k/metadata",
):
    """Return ADE instance-category metadata and the frozen novel-category split."""
    metadata_root = Path(metadata_root)
    payload = json.loads(
        (metadata_root / "ade20k_instance_imgCatIds.json").read_text()
    )
    categories = {int(row["id"]): str(row["name"]) for row in payload["categories"]}
    overlap_ids = {
        category_id
        for category_id, name in categories.items()
        if name in _ADE_COCO_OVERLAP_NAMES
    }
    novel_ids = set(categories) - overlap_ids
    return {
        "categories": categories,
        "coco_overlap_ids": overlap_ids,
        "novel_ids": novel_ids,
        "coco_overlap_names": [categories[i] for i in sorted(overlap_ids)],
        "novel_names": [categories[i] for i in sorted(novel_ids)],
        "definition": (
            "ADE20K instance categories excluding exact COCO-80 matches, synonyms, "
            "and conservative semantic refinements listed in code"
        ),
    }


def load_ade20k_instance_sample(
    root: Path,
    sample_id: str,
    eval_size: int,
    novel_category_ids,
):
    """Load one ADE20K val image and thing-instance maps at CODA resolution.

    The official instance PNG stores the instance category in the red channel
    and the within-image instance id in the green channel.  Category/id pairs
    are used as the instance key so no two categories can collide.
    """
    image = Image.open(root / "images" / "validation" / f"{sample_id}.jpg").convert("RGB")
    encoded = Image.open(
        root / "annotations_instance" / "validation" / f"{sample_id}.png"
    ).convert("RGB")
    image = _coda_center_crop_image(image, eval_size)
    encoded = _coda_center_crop_image(
        encoded, eval_size, resample=_pil_resample("NEAREST")
    )
    encoded_np = np.asarray(encoded, dtype=np.uint8)
    category = encoded_np[..., 0].astype(np.int64)
    instance_id = encoded_np[..., 1].astype(np.int64)
    valid = (category > 0) & (instance_id > 0)
    instance_key = np.where(valid, category * 256 + instance_id, 0)
    instance = _remap_contiguous(instance_key)
    semantic = _remap_contiguous(np.where(valid, category, 0))
    novel_valid = valid & np.isin(category, np.asarray(sorted(novel_category_ids)))
    novel_instance = _remap_contiguous(np.where(novel_valid, instance_key, 0))
    # Keep COCO-overlapping thing pixels out of the category-novel metrics
    # without relabelling them as background. Full ADE metrics stay unchanged.
    novel_ignore = valid & ~novel_valid
    overlap = np.zeros(instance.shape, dtype=np.uint8)
    return image, instance, semantic, novel_instance, novel_ignore.astype(np.uint8), overlap


def _remap_contiguous(mask: np.ndarray) -> np.ndarray:
    """Map the labels present in a mask to 0..N while retaining background 0."""
    labels = np.unique(mask)
    out = np.zeros(mask.shape, dtype=np.int64)
    next_label = 1
    for label in labels:
        label = int(label)
        if label == 0:
            continue
        out[mask == label] = next_label
        next_label += 1
    return out


def _dummy_caption(tokenizer, object_count: int, max_objects: int, max_tokens: int):
    """Build a collatable placeholder that AR evaluation always replaces."""
    parts: List[str] = []
    used = min(int(object_count), int(max_objects))
    for index in range(used):
        parts.append(
            f"{THING_TOKEN} Object {index + 1}: an object. {OVT_TOKEN}."
        )
    text = " ".join(parts) + f" {SCENE_END_TOKEN}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > int(max_tokens):
        raise ValueError(
            f"Placeholder caption has {len(ids)} tokens, exceeding max_tokens={max_tokens}"
        )
    return text, torch.tensor(ids, dtype=torch.long)


class CodaEvalPGOTDataset(Dataset):
    """Expose full COCO and CODA's VOC/MOVi validation data in DeOR's batch schema.

    The placeholder caption and OVT tensors exist only to satisfy the common
    collator. ``run_eval`` requires autoregressive caption mode for this class,
    so no ground-truth object count or label reaches the model forward pass.
    """

    def __init__(
        self,
        dataset_name: str,
        data_root: str,
        tokenizer,
        image_processor,
        target_image_processor=None,
        eval_size: int = 512,
        grid_size: int = 32,
        rae_grid_size: int = 16,
        max_caption_tokens: int = 1024,
        n_ovt_per_object: int = 1,
        max_objects: int = 50,
        coco_mask_cache: str = "data/coco_inst_mask_cache_coda512",
        metric_image_size: int = 0,
        entityseg_annotation: str = "entityseg_val_nonoverlap.json",
        uvo_annotation: str = "uvo_sparse_val_one_per_video.json",
    ):
        super().__init__()
        if dataset_name not in {"coco", "voc", "ade20k", "entityseg", "fss1000", "uvo", "movi-c", "movi-e"}:
            raise ValueError(f"Unsupported CODA evaluation dataset: {dataset_name}")
        if int(n_ovt_per_object) != 1:
            raise ValueError("CODA dataset AR evaluation requires n_ovt_per_object=1")

        self.dataset_name = dataset_name
        self.root = Path(data_root)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.target_image_processor = target_image_processor or image_processor
        self.eval_size = int(eval_size)
        self.grid_size = int(grid_size)
        self.rae_grid_size = int(rae_grid_size)
        self.max_caption_tokens = int(max_caption_tokens)
        self.n_ovt_per_object = int(n_ovt_per_object)
        self.max_objects = int(max_objects)
        self.metric_image_size = int(metric_image_size)
        if self.metric_image_size < 0:
            raise ValueError("metric_image_size must be non-negative")
        self.entityseg_annotation = str(entityseg_annotation)
        self.uvo_annotation = str(uvo_annotation)
        self.ovt_token_id = int(tokenizer.convert_tokens_to_ids(OVT_TOKEN))

        if dataset_name == "coco":
            cache = Path(coco_mask_cache)
            meta = json.loads((cache / "meta.json").read_text())
            if meta.get("mode") != "coda" or int(meta["size"]) != self.eval_size:
                raise ValueError("Full COCO AR requires a CODA cache matching eval_size")
            self.coco_masks = np.load(cache / "masks.npy", mmap_mode="r")
            self.coco_overlaps = np.load(cache / "overlap_masks.npy", mmap_mode="r")
            self.records = np.load(cache / "image_ids.npy").tolist()
            annotation = json.loads((self.root / "annotations/instances_val2017.json").read_text())
            official_ids = {int(image["id"]) for image in annotation["images"]}
            if len(official_ids) != 5000 or len(self.records) != 5000 or set(self.records) != official_ids:
                raise ValueError("Full COCO AR must contain exactly the 5,000 official val2017 image IDs")
            if len(set(self.records)) != len(self.records) or len(self.coco_masks) != len(self.records):
                raise ValueError("Invalid full COCO mask cache coverage")
            if self.coco_masks.shape != self.coco_overlaps.shape or self.coco_masks.shape[1:] != (self.eval_size, self.eval_size):
                raise ValueError("Full COCO masks/overlaps have inconsistent shapes")
            missing = [iid for iid in self.records if not (self.root / "val2017" / f"{iid:012d}.jpg").is_file()]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} COCO validation images, first IDs: {missing[:5]}")
        elif dataset_name == "voc":
            split_file = self.root / "sets" / "val.txt"
            if not split_file.is_file():
                raise FileNotFoundError(f"Missing VOC split: {split_file}")
            self.records = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        elif dataset_name == "ade20k":
            validation_root = self.root / "images" / "validation"
            annotation_root = self.root / "annotations_instance" / "validation"
            self.records = [path.stem for path in sorted(validation_root.glob("ADE_val_*.jpg"))]
            if len(self.records) != 2000:
                raise ValueError(
                    f"ADE20K validation must contain 2,000 images, found {len(self.records)}"
                )
            missing = [
                sample_id for sample_id in self.records
                if not (annotation_root / f"{sample_id}.png").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} ADE20K instance maps; first: {missing[:5]}"
                )
            self.ade_metadata = load_ade20k_instance_metadata()
        elif dataset_name == "entityseg":
            from deor.eval.entityseg_dataset import EntitySegThingDatasetIndex

            self.entityseg = EntitySegThingDatasetIndex(
                str(self.root), self.entityseg_annotation, self.eval_size
            )
            self.records = self.entityseg.records
        elif dataset_name == "fss1000":
            from deor.eval.fss1000_dataset import FSS1000TestIndex

            self.fss1000 = FSS1000TestIndex(str(self.root), self.eval_size)
            self.records = self.fss1000.records
        elif dataset_name == "uvo":
            from deor.eval.uvo_dataset import UVOSparseValIndex

            self.uvo = UVOSparseValIndex(
                str(self.root), self.eval_size, self.uvo_annotation
            )
            self.records = self.uvo.records
        else:
            validation_root = self.root / "validation"
            self.records = sorted(validation_root.glob("**/*.jpg"))
            if not self.records:
                raise FileNotFoundError(f"No MOVi validation images found under {validation_root}")

    def __len__(self):
        return len(self.records)

    def _load_voc(self, index: int):
        sample_id = self.records[index]
        image = Image.open(self.root / "images" / f"{sample_id}.jpg").convert("RGB")
        instance = Image.open(self.root / "SegmentationObject" / f"{sample_id}.png")
        semantic = Image.open(self.root / "SegmentationClass" / f"{sample_id}.png")

        image = _coda_center_crop_image(image, self.eval_size)
        instance = _coda_center_crop_image(
            instance, self.eval_size, resample=_pil_resample("NEAREST")
        )

        semantic = _coda_center_crop_image(
            semantic, self.eval_size, resample=_pil_resample("NEAREST")
        )
        instance_np = np.asarray(instance, dtype=np.uint8).copy()
        semantic_np = np.asarray(semantic, dtype=np.uint8).copy()
        overlap = (instance_np == 255) | (semantic_np == 255)
        instance_np[overlap] = 0
        semantic_np[overlap] = 0
        return (
            image,
            _remap_contiguous(instance_np),
            _remap_contiguous(semantic_np),
            overlap.astype(np.uint8),
        )

    def _load_coco(self, index: int):
        image_id = int(self.records[index])
        image = Image.open(self.root / "val2017" / f"{image_id:012d}.jpg").convert("RGB")
        image = _coda_center_crop_image(image, self.eval_size)
        # Preserve cache labels exactly, as run_eval scores the same GT caches.
        instance = np.asarray(self.coco_masks[index], dtype=np.int64).copy()
        overlap = np.asarray(self.coco_overlaps[index], dtype=np.uint8).copy()
        return image, instance, None, overlap

    def _load_ade20k(self, index: int):
        sample_id = self.records[index]
        return load_ade20k_instance_sample(
            self.root,
            sample_id,
            self.eval_size,
            self.ade_metadata["novel_ids"],
        )

    def _load_movi(self, index: int):
        image_path = self.records[index]
        mask_path = image_path.with_name(f"{image_path.stem}_mask.png")
        image = Image.open(image_path).convert("RGB").resize(
            (self.eval_size, self.eval_size), _pil_resample("BILINEAR")
        )
        mask = Image.open(mask_path).resize(
            (self.eval_size, self.eval_size), _pil_resample("NEAREST")
        )
        instance = np.asarray(mask, dtype=np.int64).copy()
        overlap = np.zeros(instance.shape, dtype=np.uint8)
        return image, instance, None, overlap

    def _load_entityseg(self, index: int):
        image, instance, semantic, overlap, _ = self.entityseg.load(index)
        return image, instance, semantic, overlap

    def _load_fss1000(self, index: int):
        image, instance, semantic, overlap, _ = self.fss1000.load(index)
        return image, instance, semantic, overlap

    def _load_uvo(self, index: int):
        image, instance, semantic, overlap, _ = self.uvo.load(index)
        return image, instance, semantic, overlap

    def __getitem__(self, index: int) -> Dict:
        if self.dataset_name == "coco":
            image, instance, semantic, overlap = self._load_coco(index)
        elif self.dataset_name == "voc":
            image, instance, semantic, overlap = self._load_voc(index)
        elif self.dataset_name == "ade20k":
            image, instance, semantic, novel_instance, novel_ignore, overlap = self._load_ade20k(index)
        elif self.dataset_name == "entityseg":
            image, instance, semantic, overlap = self._load_entityseg(index)
        elif self.dataset_name == "fss1000":
            image, instance, semantic, overlap = self._load_fss1000(index)
        elif self.dataset_name == "uvo":
            image, instance, semantic, overlap = self._load_uvo(index)
        else:
            image, instance, semantic, overlap = self._load_movi(index)

        image_tensor = self.image_processor.preprocess(
            image, return_tensors="pt"
        )["pixel_values"][0]
        target_image_tensor = self.target_image_processor.preprocess(
            image, return_tensors="pt"
        )["pixel_values"][0]
        metric_image_tensor = None
        if self.metric_image_size:
            metric_image = image
            if metric_image.size != (self.metric_image_size, self.metric_image_size):
                resampling = getattr(Image, "Resampling", Image)
                metric_image = metric_image.resize(
                    (self.metric_image_size, self.metric_image_size),
                    resampling.BICUBIC,
                )
            metric_image_tensor = torch.from_numpy(
                np.asarray(metric_image, dtype=np.uint8).copy()
            ).permute(2, 0, 1).float().div_(255.0)

        gt_object_count = int(np.count_nonzero(np.unique(instance[overlap == 0])))
        caption_text, caption_ids = _dummy_caption(
            self.tokenizer,
            0 if self.dataset_name == "coco" else gt_object_count,
            self.max_objects,
            self.max_caption_tokens,
        )
        ovt_positions = (
            caption_ids == self.ovt_token_id
        ).nonzero(as_tuple=False).flatten()
        n_ovt_max = self.max_objects * self.n_ovt_per_object
        keep = min(int(ovt_positions.numel()), n_ovt_max)
        ovt_pos_padded = torch.zeros(n_ovt_max, dtype=torch.long)
        ovt_valid = torch.zeros(n_ovt_max, dtype=torch.bool)
        if keep:
            ovt_pos_padded[:keep] = ovt_positions[:keep]
            ovt_valid[:keep] = True

        result = {
            "image": image_tensor,
            "target_image": target_image_tensor,
            "caption_input_ids": caption_ids,
            "ovt_positions_in_caption": ovt_pos_padded,
            "ovt_valid_mask": ovt_valid,
            "ovt_is_thing": ovt_valid.clone(),
            "ovt_category_ids": torch.full((n_ovt_max,), -1, dtype=torch.long),
            "gt_masks_per_ovt": torch.zeros(
                (n_ovt_max, self.grid_size * self.grid_size), dtype=torch.float32
            ),
            "gt_rae_masks_per_ovt": torch.zeros(
                (n_ovt_max, self.rae_grid_size * self.rae_grid_size), dtype=torch.float32
            ),
            "image_id": int(self.records[index]) if self.dataset_name == "coco" else (
                int(self.records[index]["id"])
                if self.dataset_name in {"entityseg", "fss1000", "uvo"} else int(index)
            ),
            "n_objects": gt_object_count,
            "caption_text": caption_text,
            "gt_mask": torch.from_numpy(instance).long(),
            "overlap_mask": torch.from_numpy(overlap).to(torch.uint8),
        }
        if semantic is not None:
            result["sem_mask"] = torch.from_numpy(semantic).long()
        if self.dataset_name == "ade20k":
            result["novel_gt_mask"] = torch.from_numpy(novel_instance).long()
            result["novel_ignore_mask"] = torch.from_numpy(novel_ignore).to(torch.uint8)
        if metric_image_tensor is not None:
            result["metric_image"] = metric_image_tensor
        return result
