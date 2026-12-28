"""Build deterministic same-category object-transfer pairs without inference.

The selection exactly follows ``eval_object_memory_transfer.py``: scan the
validation set in dataset order, use the first previously seen instance of a
category as its donor, and choose the first eligible object in each later
image as the target.  Donors are registered only after target selection, so a
target never donates to itself.

This model-free builder is intended for scaling the canonical 100-pair
protocol to larger sample counts.  ``--reference_pairs`` can be used to prove
that its prefix reproduces an existing canonical manifest exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pair_identity(row: dict) -> tuple[int, int, int, int, int]:
    return (
        int(row["target_sample_index"]),
        int(row["target_object_index"]),
        int(row["donor_sample_index"]),
        int(row["donor_object_index"]),
        int(row["category_id"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_pairs", type=int, default=1000)
    parser.add_argument("--max_objects", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--reference_pairs", default=None)
    parser.add_argument("--reference_count", type=int, default=100)
    args = parser.parse_args()

    dataset_path = Path(args.dataset_jsonl).resolve()
    samples = read_jsonl(dataset_path)
    donor_bank: dict[int, dict] = {}
    pairs: list[dict] = []

    for sample_index, sample in enumerate(samples):
        segments = sample.get("segments", [])[: int(args.max_objects)]
        selected = None
        for object_index, segment in enumerate(segments):
            category_id = int(segment["category_id"])
            if category_id in donor_bank:
                selected = (object_index, segment, donor_bank[category_id])
                break

        if selected is not None and len(pairs) < int(args.max_pairs):
            target_object_index, target_segment, donor = selected
            pair_index = len(pairs)
            pairs.append(
                {
                    "pair_index": pair_index,
                    "category_id": int(target_segment["category_id"]),
                    "category": target_segment.get("category"),
                    "target_sample_index": sample_index,
                    "target_object_index": int(target_object_index),
                    "donor_sample_index": int(donor["sample_index"]),
                    "donor_object_index": int(donor["object_index"]),
                    "diffusion_seed": int(args.seed) + 100000 + pair_index,
                    "selection": "first previous same-category donor; first eligible target object",
                }
            )

        # Match the canonical protocol: populate donors after target selection.
        for object_index, segment in enumerate(segments):
            category_id = int(segment["category_id"])
            donor_bank.setdefault(
                category_id,
                {
                    "sample_index": sample_index,
                    "object_index": object_index,
                },
            )

        if len(pairs) >= int(args.max_pairs):
            break

    if len(pairs) != int(args.max_pairs):
        raise RuntimeError(
            f"Requested {args.max_pairs} pairs, but only produced {len(pairs)} "
            f"from {len(samples)} samples"
        )

    if args.reference_pairs:
        reference = read_jsonl(Path(args.reference_pairs).resolve())
        count = min(int(args.reference_count), len(reference), len(pairs))
        for index in range(count):
            if pair_identity(pairs[index]) != pair_identity(reference[index]):
                raise RuntimeError(
                    f"Canonical prefix mismatch at pair {index}: "
                    f"new={pair_identity(pairs[index])}, "
                    f"reference={pair_identity(reference[index])}"
                )
        if count != int(args.reference_count):
            raise RuntimeError(
                f"Could validate only {count} reference pairs; "
                f"requested {args.reference_count}"
            )

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for row in pairs:
            stream.write(json.dumps(row) + "\n")

    summary = {
        "output": str(output),
        "dataset": str(dataset_path),
        "num_pairs": len(pairs),
        "selection": "deterministic same-category previous-image donor",
        "reference_prefix_verified": int(args.reference_count)
        if args.reference_pairs
        else 0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
