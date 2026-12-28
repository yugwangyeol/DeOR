"""EntitySeg validation adapter shared by DeOR and structural baselines."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

from deor.train.deor_dataset import _coda_center_crop_image, _pil_resample


def _remap_contiguous(mask: np.ndarray) -> np.ndarray:
    output = np.zeros(mask.shape, dtype=np.int64)
    next_label = 1
    for label in np.unique(mask):
        if int(label) == 0:
            continue
        output[mask == label] = next_label
        next_label += 1
    return output


class EntitySegThingDatasetIndex:
    """Load the frozen source-nonoverlap manifest and thing/entity RLE masks."""

    def __init__(self, root: str, annotation_name: str, eval_size: int = 512):
        self.root = Path(root)
        self.annotation_path = self.root / "annotations" / annotation_name
        payload = json.loads(self.annotation_path.read_text())
        self.info = payload.get("info", {})
        self.records = sorted(payload["images"], key=lambda row: int(row["id"]))
        self.categories = {int(row["id"]): row for row in payload["categories"]}
        self.annotations = defaultdict(list)
        for row in payload["annotations"]:
            self.annotations[int(row["image_id"])].append(row)
        self.eval_size = int(eval_size)
        if not self.records:
            raise ValueError(f"Empty EntitySeg manifest: {self.annotation_path}")
        missing = [
            row["file_name"] for row in self.records
            if not (self.root / "images" / row["file_name"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} EntitySeg images; first: {missing[:5]}"
            )

    def __len__(self):
        return len(self.records)

    def load(self, index: int):
        record = self.records[index]
        width, height = int(record["width"]), int(record["height"])
        image = Image.open(self.root / "images" / record["file_name"]).convert("RGB")
        if image.size != (width, height):
            raise ValueError(
                f"EntitySeg image-size drift for {record['file_name']}: "
                f"{image.size} != {(width, height)}"
            )

        thing = np.zeros((height, width), dtype=np.int64)
        semantic = np.zeros((height, width), dtype=np.int64)
        ignore = np.zeros((height, width), dtype=bool)
        occupancy = np.zeros((height, width), dtype=np.uint16)
        next_instance = 1
        for annotation in self.annotations[int(record["id"])]:
            decoded = mask_util.decode(annotation["segmentation"])
            if decoded.ndim == 3:
                decoded = np.any(decoded, axis=2)
            mask = np.asarray(decoded, dtype=bool)
            if mask.shape != (height, width):
                raise ValueError(
                    f"EntitySeg RLE shape mismatch for image {record['id']}: {mask.shape}"
                )
            if int(annotation.get("iscrowd", 0)):
                ignore |= mask
                continue
            occupancy += mask.astype(np.uint16)
            category_id = int(annotation["category_id"])
            category = self.categories.get(category_id, {})
            if category.get("type") != "thing":
                continue
            writable = mask & (thing == 0)
            thing[writable] = next_instance
            semantic[writable] = category_id + 1
            next_instance += 1

        # EntitySeg is designed to be non-overlapping. Ignore any exceptional
        # overlap instead of resolving it by annotation order.
        ignore |= occupancy > 1
        thing[ignore] = 0
        semantic[ignore] = 0
        nearest = _pil_resample("NEAREST")
        image = _coda_center_crop_image(image, self.eval_size)
        thing = np.array(
            _coda_center_crop_image(
                Image.fromarray(thing.astype(np.int32), mode="I"),
                self.eval_size,
                resample=nearest,
            ),
            dtype=np.int64,
        )
        semantic = np.array(
            _coda_center_crop_image(
                Image.fromarray(semantic.astype(np.int32), mode="I"),
                self.eval_size,
                resample=nearest,
            ),
            dtype=np.int64,
        )
        ignore = np.array(
            _coda_center_crop_image(
                Image.fromarray(ignore.astype(np.uint8), mode="L"),
                self.eval_size,
                resample=nearest,
            ),
            dtype=np.uint8,
        )
        thing = _remap_contiguous(thing)
        semantic = _remap_contiguous(semantic)
        return image, thing, semantic, ignore, record
