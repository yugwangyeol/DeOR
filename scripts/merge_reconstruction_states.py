#!/usr/bin/env python3
"""Merge sharded reconstruction FID statistics and KID features exactly."""

import argparse
import json
from pathlib import Path

import torch
from torchmetrics.image.fid import _compute_fid
from torchmetrics.image.kid import poly_mmd


FID_NAMES = (
    "real_features_sum",
    "real_features_cov_sum",
    "real_features_num_samples",
    "fake_features_sum",
    "fake_features_cov_sum",
    "fake_features_num_samples",
)


def load(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fid-states", nargs="+", required=True)
    parser.add_argument("--kid-states", nargs="+", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.fid_states) != len(args.kid_states):
        raise ValueError("FID and KID state counts differ")

    fid_states = [load(path) for path in args.fid_states]
    for path, state in zip(args.fid_states, fid_states):
        missing = [name for name in FID_NAMES if name not in state]
        if missing:
            raise ValueError(f"{path} is missing FID entries: {missing}")
    merged_fid = {
        name: sum(
            (state[name].double() for state in fid_states),
            torch.zeros_like(fid_states[0][name], dtype=torch.double),
        )
        for name in FID_NAMES
    }
    real_n = int(merged_fid["real_features_num_samples"].item())
    fake_n = int(merged_fid["fake_features_num_samples"].item())
    if real_n != args.expected_samples or fake_n != args.expected_samples:
        raise ValueError(
            f"Expected {args.expected_samples} samples, got real={real_n}, fake={fake_n}"
        )
    real_mean = merged_fid["real_features_sum"] / real_n
    fake_mean = merged_fid["fake_features_sum"] / fake_n
    real_cov = (
        merged_fid["real_features_cov_sum"]
        - real_n * torch.outer(real_mean, real_mean)
    ) / (real_n - 1)
    fake_cov = (
        merged_fid["fake_features_cov_sum"]
        - fake_n * torch.outer(fake_mean, fake_mean)
    ) / (fake_n - 1)
    rfid = float(_compute_fid(real_mean, real_cov, fake_mean, fake_cov).item())

    kid_states = [load(path) for path in args.kid_states]
    real_features = torch.cat([state["real_features"] for state in kid_states], dim=0)
    fake_features = torch.cat([state["fake_features"] for state in kid_states], dim=0)
    if real_features.shape[0] != real_n or fake_features.shape[0] != fake_n:
        raise ValueError(
            "KID/FID sample counts differ: "
            f"KID real={real_features.shape[0]} fake={fake_features.shape[0]}, "
            f"FID real={real_n} fake={fake_n}"
        )
    subset_size = min(int(args.kid_subset_size), real_n, fake_n)
    if subset_size < 2:
        raise ValueError("KID requires at least two samples")
    device_name = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    kid_device = torch.device(device_name)
    real_features = real_features.to(device=kid_device, dtype=torch.float32)
    fake_features = fake_features.to(device=kid_device, dtype=torch.float32)
    generator = torch.Generator(device=kid_device).manual_seed(int(args.seed))
    degree = int(kid_states[0].get("degree", 3))
    gamma = kid_states[0].get("gamma")
    coef = float(kid_states[0].get("coef", 1.0))
    scores = []
    for _ in range(int(args.kid_subsets)):
        real_idx = torch.randperm(real_n, generator=generator, device=kid_device)[:subset_size]
        fake_idx = torch.randperm(fake_n, generator=generator, device=kid_device)[:subset_size]
        scores.append(
            poly_mmd(
                real_features[real_idx],
                fake_features[fake_idx],
                degree=degree,
                gamma=gamma,
                coef=coef,
            )
        )
    scores_tensor = torch.stack(scores)
    kid_mean = float(scores_tensor.mean().item())
    kid_std = float(scores_tensor.std(unbiased=False).item())

    result = {
        "rFID": rfid,
        "KID_mean": kid_mean,
        "KID_std": kid_std,
        "KID_x1000": 1000.0 * kid_mean,
        "KID_std_x1000": 1000.0 * kid_std,
        "KID_subsets": int(args.kid_subsets),
        "KID_subset_size": subset_size,
        "num_samples": real_n,
        "seed": int(args.seed),
        "KID_compute_device": str(kid_device),
        "fid_states": [str(Path(path).resolve()) for path in args.fid_states],
        "kid_states": [str(Path(path).resolve()) for path in args.kid_states],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
