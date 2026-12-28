"""UVO sparse validation frames for frozen multi-object discovery evaluation."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from deor.train.deor_dataset import _coda_center_crop_image, _pil_resample


class UVOSparseValIndex:
    """Read an extracted UVO sparse-val frame manifest and exhaustive masks.

    ``prepare_uvo_sparse_val.py`` creates a COCO-style annotation JSON whose
    image ``file_name`` entries point at exact frames extracted from UVO videos.
    Every valid non-crowd annotation is treated as a separate object instance.
    Pixels covered by multiple masks (or crowd masks) are ignored identically
    for every method, matching the existing COCO evaluation policy.
    """

    def __init__(
        self,
        root: str,
        eval_size: int = 512,
        annotation: str = "uvo_sparse_val_one_per_video.json",
    ):
        self.root = Path(root)
        self.eval_size = int(eval_size)
        annotation_path = Path(annotation)
        if not annotation_path.is_absolute():
            annotation_path = self.root / "annotations" / annotation_path
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing prepared UVO annotation: {annotation_path}")

        payload = json.loads(annotation_path.read_text())
        annotations = defaultdict(list)
        for ann in payload.get("annotations", []):
            annotations[int(ann["image_id"])].append(ann)

        self.records = []
        for image in sorted(payload.get("images", []), key=lambda row: int(row["id"])):
            image_id = int(image["id"])
            image_path = self.root / "frames" / image["file_name"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing extracted UVO frame: {image_path}")
            anns = annotations.get(image_id, [])
            if not anns:
                raise ValueError(f"Prepared UVO frame {image_id} has no annotations")
            self.records.append(
                {
                    "id": len(self.records),
                    "uvo_image_id": image_id,
                    "ytid": image.get("ytid"),
                    "frame_index": int(image.get("start_idx", -1)),
                    "file_name": image["file_name"],
                    "image_path": image_path,
                    "height": int(image["height"]),
                    "width": int(image["width"]),
                    "annotations": anns,
                }
            )
        if not self.records:
            raise ValueError(f"Prepared UVO annotation contains no images: {annotation_path}")

        manifest = payload.get("deor_manifest", {})
        unique_videos = {record["ytid"] for record in self.records}
        object_counts = [
            sum(not bool(ann.get("iscrowd", 0)) for ann in record["annotations"])
            for record in self.records
        ]
        self.info = {
            "annotation": str(annotation_path),
            "frame_policy": manifest.get("frame_policy", "unknown"),
            "num_images": len(self.records),
            "num_videos": len(unique_videos),
            "num_annotations": int(sum(object_counts)),
            "objects_per_image_mean": float(np.mean(object_counts)),
            "objects_per_image_min": int(min(object_counts)),
            "objects_per_image_max": int(max(object_counts)),
            "annotation_granularity": "exhaustive class-agnostic object instances",
            "source": manifest.get("source", "UVO sparse validation"),
            "source_num_videos": manifest.get("num_source_videos"),
            "raw_video_mirror_num_videos": manifest.get("num_raw_video_mirror_videos"),
            "missing_raw_video_count": manifest.get("num_missing_raw_videos"),
            "raw_video_mirror": manifest.get("raw_video_mirror"),
        }

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _decode(annotation, height: int, width: int):
        segmentation = annotation["segmentation"]
        if isinstance(segmentation, list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
            decoded = mask_utils.decode(rle)
        else:
            decoded = mask_utils.decode(segmentation)
        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)
        return np.asarray(decoded, dtype=bool)

    def load(self, index: int):
        record = self.records[int(index)]
        image = Image.open(record["image_path"]).convert("RGB")
        if image.size != (record["width"], record["height"]):
            raise ValueError(
                f"UVO frame size mismatch for {record['file_name']}: "
                f"{image.size} vs {(record['width'], record['height'])}"
            )

        masks = []
        crowd = np.zeros((record["height"], record["width"]), dtype=bool)
        for ann in record["annotations"]:
            decoded = self._decode(ann, record["height"], record["width"])
            if bool(ann.get("iscrowd", 0)):
                crowd |= decoded
            elif np.any(decoded):
                masks.append(decoded)
        if not masks:
            raise ValueError(f"No valid UVO instances in {record['file_name']}")

        occupancy = np.sum(np.stack(masks, axis=0), axis=0)
        overlap = crowd | (occupancy > 1)
        instance = np.zeros(occupancy.shape, dtype=np.int32)
        for label, mask in enumerate(masks, start=1):
            instance[mask & ~overlap] = label
        semantic = (instance > 0).astype(np.int64)

        nearest = _pil_resample("NEAREST")
        image = _coda_center_crop_image(image, self.eval_size)
        instance = np.asarray(
            _coda_center_crop_image(
                Image.fromarray(instance, mode="I"), self.eval_size, resample=nearest
            ),
            dtype=np.int64,
        )
        overlap = np.asarray(
            _coda_center_crop_image(
                Image.fromarray(overlap.astype(np.uint8) * 255),
                self.eval_size,
                resample=nearest,
            ),
            dtype=np.uint8,
        ) > 0
        semantic = (instance > 0).astype(np.int64)
        instance[overlap] = 0
        semantic[overlap] = 0
        return image, instance, semantic, overlap.astype(np.uint8), record

