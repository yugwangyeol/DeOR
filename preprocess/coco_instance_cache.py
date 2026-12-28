from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from tqdm import tqdm


def compact_instance_ids(segment):
    ids = [int(x) for x in np.unique(segment).tolist() if int(x) > 0]
    out = np.zeros_like(segment, dtype=np.uint16)
    for new_id, old_id in enumerate(ids, start=1):
        out[segment == old_id] = new_id
    return out


def center_crop_square(x):
    h, w = x.shape[:2]
    size = min(h, w)
    top = (h - size) // 2
    left = (w - size) // 2
    return x[top : top + size, left : left + size]


def preprocess_metaslot(segment, size):
    segment = center_crop_square(segment)
    segment = cv2.resize(segment, (size, size), interpolation=cv2.INTER_NEAREST)
    return compact_instance_ids(segment)


def preprocess_coda(segment, size):
    h, w = segment.shape[:2]
    factor = max(size / h, size / w)
    rh, rw = int(round(h * factor)), int(round(w * factor))
    segment = cv2.resize(segment, (rw, rh), interpolation=cv2.INTER_NEAREST)
    top = max((rh - size) // 2, 0)
    left = max((rw - size) // 2, 0)
    segment = segment[top : top + size, left : left + size]
    return compact_instance_ids(segment)


def build_instance_mask(coco, image_id):
    info = coco.loadImgs([image_id])[0]
    segment = np.zeros((info["height"], info["width"]), dtype=np.uint16)
    inst_idx = 1
    ann_ids = coco.getAnnIds(imgIds=[image_id], iscrowd=False)
    for ann in coco.loadAnns(ann_ids):
        if ann.get("area", 0) <= 0:
            continue
        mask = coco.annToMask(ann).astype(bool)
        if mask.any():
            segment[mask] = inst_idx
            inst_idx += 1
    return segment


def main():
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/coco")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--mode", choices=["metaslot", "coda", "adaslot"], required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(data_dir / "annotations" / "instances_val2017.json"))
    image_ids = sorted(coco.getImgIds())
    if args.max_samples is not None:
        image_ids = image_ids[: args.max_samples]
    image_infos = {info["id"]: info for info in coco.loadImgs(image_ids)}

    masks = np.lib.format.open_memmap(
        save_dir / "masks.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(len(image_ids), args.size, args.size),
    )
    gt_counts = np.zeros((len(image_ids),), dtype=np.uint16)

    preprocess = preprocess_metaslot if args.mode == "metaslot" else preprocess_coda
    for i, image_id in enumerate(tqdm(image_ids, ncols=100)):
        segment = build_instance_mask(coco, image_id)
        segment = preprocess(segment, args.size)
        masks[i] = segment
        gt_counts[i] = len([x for x in np.unique(segment).tolist() if int(x) > 0])

    np.save(save_dir / "image_ids.npy", np.array(image_ids, dtype=np.int64))
    np.save(save_dir / "gt_counts.npy", gt_counts)
    with (save_dir / "file_names.json").open("w") as f:
        json.dump([image_infos[image_id]["file_name"] for image_id in image_ids], f)
    with (save_dir / "meta.json").open("w") as f:
        json.dump(
            {
                "data_dir": str(data_dir),
                "mode": args.mode,
                "size": args.size,
                "num_images": len(image_ids),
                "dtype": "uint16",
            },
            f,
            indent=2,
        )
    print(f"saved cache to {save_dir}")


if __name__ == "__main__":
    main()
