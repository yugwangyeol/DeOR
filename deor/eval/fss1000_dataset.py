"""Official FSS-1000 test split adapter for frozen object-discovery evaluation."""

from pathlib import Path

import numpy as np
from PIL import Image

from deor.train.deor_dataset import _coda_center_crop_image, _pil_resample


class FSS1000TestIndex:
    """Index the official 240-class/2,400-image FSS-1000 test split.

    Each image has one binary target mask. Other visible objects are not
    exhaustively annotated, so this protocol measures target foreground
    recovery rather than exhaustive scene decomposition.
    """

    def __init__(
        self,
        root: str,
        eval_size: int = 512,
        split_file: str = "fss_test_set.txt",
    ):
        self.root = Path(root)
        self.eval_size = int(eval_size)
        split_path = Path(split_file)
        if not split_path.is_absolute():
            split_path = self.root / split_path
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing official FSS-1000 test list: {split_path}")

        classes = [
            line.strip() for line in split_path.read_text().splitlines() if line.strip()
        ]
        if len(classes) != 240 or len(set(classes)) != 240:
            raise ValueError(
                "Official FSS-1000 test split must contain 240 unique classes; "
                f"found {len(classes)} rows / {len(set(classes))} unique"
            )

        data_candidates = (
            self.root / "fewshot_data" / "fewshot_data",
            self.root / "fewshot_data",
            self.root,
        )
        self.data_root = next(
            (
                candidate
                for candidate in data_candidates
                if (candidate / classes[0]).is_dir()
            ),
            None,
        )
        if self.data_root is None:
            raise FileNotFoundError(
                "Could not locate extracted FSS-1000 class directories under "
                f"{self.root}; checked {list(map(str, data_candidates))}"
            )

        self.classes = classes
        self.records = []
        self.excluded_records = []
        source_record_count = 0
        for class_index, class_name in enumerate(classes):
            class_dir = self.data_root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing FSS-1000 test class: {class_dir}")
            images = sorted(
                class_dir.glob("*.jpg"),
                key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem,
            )
            if len(images) != 10:
                raise ValueError(
                    f"FSS-1000 class {class_name!r} must contain 10 JPGs; "
                    f"found {len(images)}"
                )
            for image_path in images:
                mask_path = image_path.with_suffix(".png")
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Missing FSS-1000 mask: {mask_path}")
                source_record_count += 1
                with Image.open(image_path) as source_image, Image.open(mask_path) as source_mask:
                    image_size = tuple(source_image.size)
                    mask_size = tuple(source_mask.size)
                if image_size != mask_size:
                    self.excluded_records.append(
                        {
                            "class_name": class_name,
                            "sample_name": image_path.stem,
                            "reason": "image_mask_size_mismatch",
                            "image_size": list(image_size),
                            "mask_size": list(mask_size),
                        }
                    )
                    continue
                self.records.append(
                    {
                        "id": len(self.records),
                        "class_index": class_index,
                        "class_name": class_name,
                        "sample_name": image_path.stem,
                        "image_path": image_path,
                        "mask_path": mask_path,
                    }
                )
        if source_record_count != 2400:
            raise ValueError(
                "Official FSS-1000 test split must contain 2,400 images; "
                f"found {source_record_count}"
            )

        self.info = {
            "split": "official fss_test_set.txt",
            "num_classes": len(self.classes),
            "source_num_images": source_record_count,
            "num_images": len(self.records),
            "images_per_class": 10,
            "annotation_granularity": "one binary target foreground per image",
            "invalid_pair_policy": (
                "exclude image/mask pairs whose native dimensions disagree; "
                "apply the identical filtered manifest to every method"
            ),
            "excluded_count": len(self.excluded_records),
            "excluded_records": self.excluded_records,
        }

    def __len__(self):
        return len(self.records)

    def load(self, index: int):
        record = self.records[int(index)]
        image = Image.open(record["image_path"]).convert("RGB")
        mask = Image.open(record["mask_path"]).convert("L")
        if image.size != mask.size:
            raise ValueError(
                f"Image/mask size mismatch for {record['class_name']}/"
                f"{record['sample_name']}: {image.size} vs {mask.size}"
            )
        image = _coda_center_crop_image(image, self.eval_size)
        mask = _coda_center_crop_image(
            mask, self.eval_size, resample=_pil_resample("NEAREST")
        )
        instance = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.int64)
        if not np.any(instance):
            raise ValueError(
                f"Empty processed FSS-1000 mask: {record['class_name']}/"
                f"{record['sample_name']}"
            )
        semantic = instance.copy()
        overlap = np.zeros(instance.shape, dtype=np.uint8)
        return image, instance, semantic, overlap, record
