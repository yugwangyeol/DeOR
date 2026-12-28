# DeOR

DeOR forms object representations from images and object descriptions and reuses them for decomposition, referring expression grounding, reconstruction, compositional generation, and editing. This repository contains the model and training implementation, core evaluation entry points, and selected paper reproduction assets.

## Installation

Use Linux, Python 3.10, and a CUDA-enabled PyTorch and TorchVision pair appropriate for the GPU and driver. Install both from the same CUDA wheel index first. The source experiment environment used PyTorch 2.11 and TorchVision 0.26. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m deor.eval.run_eval --help
```

The RefCOCO E2E text selector uses a separate Python environment with `transformers==5.3.0`, PyTorch, Pillow, and NumPy. Set `SELECTOR_PYTHON` to its Python executable and `SELECTOR_MODEL` to a local snapshot of `Qwen/Qwen3-VL-4B-Instruct` at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

## Checkpoints

| Model | Expected local directory | Weights |
| --- | --- | --- |
| DeOR-B 5k | `checkpoints/DeOR-B-5k` | Release URL pending |
| DeOR-L 5k | `checkpoints/DeOR-L-5k` | Release URL pending |

Place the full configuration, tokenizer, safetensors index, and every listed shard in the checkpoint directory. The reconstruction decoder is loaded from `nyu-visionx/siglip2_decoder`. The loaders use the packaged SigLIP2 normalization statistics if the checkpoint points to a missing path. For an explicit local Scale-RAE initializer, set `DEOR_MODEL_INIT` or pass `--model_init_path` where available.

The Python package is `deor`. Existing checkpoints retain their original `PGOTQwen2ForCausalLM` architecture metadata and `pgot_*` fields. Keep the downloaded configuration and weights together.

## Evaluate DeOR-B

Prepare COCO and VOC as described in [Reproduction](docs/reproduction.md#datasets), then start with two VOC images. The full default run evaluates COCO and VOC.

```bash
MAX_SAMPLES=2 OUTPUT_ROOT=outputs/smoke-b bash scripts/eval_deor_coco_voc.sh voc
bash scripts/eval_deor_coco_voc.sh
```

## Evaluate DeOR-L reconstruction

Prepare the COCO images and masks as described in [Reproduction](docs/reproduction.md#datasets). Four GPUs evaluate the 5,000-image COCO validation split using the included DeOR-L 5k captions and ten diffusion steps. This launcher uses a cached-caption, sharded execution path. See [paper evaluation coverage](docs/reproduction.md#paper-evaluation-coverage) for sampling differences.

```bash
RECON_METRIC_RESOLUTION=256 bash scripts/eval_deor_l_recon_4gpu_sharded.sh
```

Set `RECON_METRIC_RESOLUTION=0` and a separate `OUTPUT_ROOT` for native 224px results. Use the merged JSON for rFID and KID.

## Reproduce experiments

[Reproduction](docs/reproduction.md) covers training, RefCOCO, compositional generation, editing, and the scope of the evaluation code. The [manifest documentation](manifests/README.md) describes the 16,477-image training split and packaged normalization statistics.

Scale-RAE and AURORA notices are in [licenses/](licenses/). The DeOR release license and public checkpoint URLs are pending author approval.
