#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

case "${1:-}" in
    b)
        exec bash scripts/train_deor_b.sh
        ;;
    b-from-scale-rae)
        exec bash scripts/train_deor_b_from_scale_rae.sh
        ;;
    l)
        export NUM_GPUS="${NUM_GPUS:-4}"
        export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
        export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
        export FSDP_CONFIG="${FSDP_CONFIG:-$project_root/configs/fsdp_7b_full_shard_post.json}"
        export OUTPUT_DIR="${OUTPUT_DIR:-$project_root/checkpoints/deor-l-training}"
        exec bash scripts/train_deor_l_fp32.sh
        ;;
    *)
        echo "Usage: bash scripts/train_deor.sh {b|b-from-scale-rae|l}" >&2
        exit 2
        ;;
esac
