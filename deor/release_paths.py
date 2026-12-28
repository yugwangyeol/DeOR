import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def coco_annotation(filename):
    coco_root = Path(os.environ.get("DEOR_COCO_ROOT", REPOSITORY_ROOT / "data" / "coco"))
    return str(coco_root / "annotations" / filename)


def normalization_stats(saved_path):
    override = os.environ.get("DEOR_NORM_STATS")
    if override:
        return override
    if saved_path and not Path(saved_path).is_file():
        return str(REPOSITORY_ROOT / "stats" / "siglip2_target_feature_norm_stats.pt")
    return saved_path


def checkpoint_initializer(checkpoint, saved_initializer, config, explicit=None):
    if explicit:
        return explicit
    override = os.environ.get("DEOR_MODEL_INIT")
    if override:
        return override
    if Path(saved_initializer).is_dir():
        return saved_initializer
    backbone = "Qwen7B_DiT9.8B" if config.hidden_size >= 3500 else "Qwen1.5B_DiT2.4B"
    local_base = REPOSITORY_ROOT / "checkpoints" / f"Scale-RAE-{backbone}"
    if local_base.is_dir():
        return str(local_base)
    return checkpoint
