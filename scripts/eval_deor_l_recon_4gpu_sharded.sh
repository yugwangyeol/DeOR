#!/usr/bin/env bash
# Exact full-split DeOR-L reconstruction metrics on four GPUs.
# The four shards run concurrently; model loading is serialized to limit host RAM.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/DeOR-L-5k}"
CAPTION_CACHE="${CAPTION_CACHE:-${PROJECT_ROOT}/manifests/deor_l_5k_coco_ar.jsonl}"
DIFFUSION_INFERENCE_STEPS="${DIFFUSION_INFERENCE_STEPS:-10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/deor_l_recon${DIFFUSION_INFERENCE_STEPS}_5k}"
GPU_LIST="${GPU_LIST:-0 1 2 3}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-5000}"
NUM_SHARDS=4
BASE_SEED="${RECONSTRUCTION_SEED:-1234}"
KID_SUBSETS="${KID_SUBSETS:-100}"
KID_SUBSET_SIZE="${KID_SUBSET_SIZE:-1000}"
AR_MAX_NEW_TOKENS="${AR_MAX_NEW_TOKENS:-512}"
MAX_CAPTION_TOKENS="${MAX_CAPTION_TOKENS:-1024}"
RECON_METRIC_RESOLUTION="${RECON_METRIC_RESOLUTION:-0}"
ALSO_RECON_METRIC_RESOLUTION="${ALSO_RECON_METRIC_RESOLUTION:-0}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v "${PYTHON}")"

[[ "${DIFFUSION_INFERENCE_STEPS}" =~ ^[1-9][0-9]*$ ]] || {
    echo "DIFFUSION_INFERENCE_STEPS must be positive" >&2; exit 2;
}
[[ "${TOTAL_SAMPLES}" =~ ^[1-9][0-9]*$ ]] || {
    echo "TOTAL_SAMPLES must be positive" >&2; exit 2;
}
[[ "${RECON_METRIC_RESOLUTION}" =~ ^[0-9]+$ ]] || {
    echo "RECON_METRIC_RESOLUTION must be non-negative" >&2; exit 2;
}
[[ "${ALSO_RECON_METRIC_RESOLUTION}" =~ ^[0-9]+$ ]] || {
    echo "ALSO_RECON_METRIC_RESOLUTION must be non-negative" >&2; exit 2;
}
if (( RECON_METRIC_RESOLUTION > 0 && ALSO_RECON_METRIC_RESOLUTION > 0 )); then
    echo "Choose primary or additional reconstruction resolution, not both" >&2
    exit 2
fi
read -r -a GPUS <<< "${GPU_LIST//,/ }"
(( ${#GPUS[@]} == NUM_SHARDS )) || { echo "GPU_LIST must contain four GPUs" >&2; exit 2; }
[[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq NUM_SHARDS ]] || {
    echo "GPU_LIST must contain four distinct GPUs" >&2; exit 2;
}
(( TOTAL_SAMPLES % NUM_SHARDS == 0 )) || { echo "TOTAL_SAMPLES must divide by four" >&2; exit 2; }
(( TOTAL_SAMPLES / NUM_SHARDS >= 2 )) || { echo "Each shard needs at least two samples for KID" >&2; exit 2; }
test -f "${MODEL_PATH}/config.json" || { echo "Missing model: ${MODEL_PATH}" >&2; exit 3; }
test -s "${CAPTION_CACHE}" || { echo "Missing caption cache: ${CAPTION_CACHE}" >&2; exit 3; }
mkdir -p "${OUTPUT_ROOT}/logs"
MODEL_LOAD_LOCK="${MODEL_LOAD_LOCK:-${OUTPUT_ROOT}/model_load.lock}"
MERGED_OUTPUT="${OUTPUT_ROOT}/merged_recon_steps${DIFFUSION_INFERENCE_STEPS}.json"

build_indices() {
    local shard="$1" index values=""
    for ((index=shard; index<TOTAL_SAMPLES; index+=NUM_SHARDS)); do
        values+=" ${index}"
    done
    echo "${values# }"
}

state_complete() {
    local shard="$1" expected="$((TOTAL_SAMPLES / NUM_SHARDS))"
    "${PYTHON}" - "${OUTPUT_ROOT}/shard${shard}/coco_ar/fid_state.pt" \
        "${OUTPUT_ROOT}/shard${shard}/coco_ar/kid_state.pt" \
        "${OUTPUT_ROOT}/shard${shard}/coco_ar/summary.json" \
        "${expected}" "${RECON_METRIC_RESOLUTION}" \
        "${ALSO_RECON_METRIC_RESOLUTION}" <<'PY'
import json, sys, torch
fid_path, kid_path, summary_path = sys.argv[1:4]
expected = int(sys.argv[4])
primary_resolution = int(sys.argv[5])
additional_resolution = int(sys.argv[6])
try:
    fid = torch.load(fid_path, map_location="cpu", weights_only=True)
    kid = torch.load(kid_path, map_location="cpu", weights_only=True)
    summary = json.load(open(summary_path))
    assert int(fid["real_features_num_samples"]) == expected
    assert int(fid["fake_features_num_samples"]) == expected
    assert kid["real_features"].shape[0] == expected
    assert kid["fake_features"].shape[0] == expected
    if primary_resolution:
        assert summary["reconstruction_metric_resolution"] == [
            primary_resolution, primary_resolution
        ]
    else:
        assert summary["reconstruction_output_resampling"] == "none_native_decoder_output"
    if additional_resolution:
        extra = summary["additional_reconstruction_metrics"][str(additional_resolution)]
        assert extra["metric_resolution"] == [
            additional_resolution, additional_resolution
        ]
except Exception:
    raise SystemExit(1)
PY
}

run_shard() {
    local shard="$1" gpu="$2" shard_output="${OUTPUT_ROOT}/shard${1}"
    if state_complete "${shard}"; then
        echo "[$(date -Is)] SKIP complete shard=${shard}"
        return 0
    fi
    local indices
    indices="$(build_indices "${shard}")"
    rm -f "${shard_output}/coco_ar/fid_state.pt" "${shard_output}/coco_ar/kid_state.pt"
    echo "[$(date -Is)] START steps=${DIFFUSION_INFERENCE_STEPS} shard=${shard} gpu=${gpu} samples=$((TOTAL_SAMPLES / NUM_SHARDS))"
    GPU="${gpu}" \
    MODEL_PATH="${MODEL_PATH}" \
    OUTPUT_ROOT="${shard_output}" \
    AR_CAPTION_CACHE="${CAPTION_CACHE}" \
    AR_MAX_NEW_TOKENS="${AR_MAX_NEW_TOKENS}" \
    MAX_CAPTION_TOKENS="${MAX_CAPTION_TOKENS}" \
    MAX_OBJECTS=50 \
    MAX_SAMPLES= \
    SAMPLE_INDICES="${indices}" \
    RECONSTRUCTION_SEED="$((BASE_SEED + shard * 1000000))" \
    FID_STATE_PATH="${shard_output}/coco_ar/fid_state.pt" \
    KID_STATE_PATH="${shard_output}/coco_ar/kid_state.pt" \
    DIFFUSION_INFERENCE_STEPS="${DIFFUSION_INFERENCE_STEPS}" \
    COMPUTE_RFID=True \
    COMPUTE_KID=True \
    KID_SUBSETS="${KID_SUBSETS}" \
    KID_SUBSET_SIZE="${KID_SUBSET_SIZE}" \
    RECON_METRIC_RESOLUTION="${RECON_METRIC_RESOLUTION}" \
    ALSO_RECON_METRIC_RESOLUTION="${ALSO_RECON_METRIC_RESOLUTION}" \
    PGOT_EVAL_LOAD_LOCK="${MODEL_LOAD_LOCK}" \
    BATCH_SIZE=1 \
    NUM_WORKERS="${NUM_WORKERS:-2}" \
        bash "${PROJECT_ROOT}/scripts/eval_deor_coco_voc.sh" coco \
        2>&1 | tee -a "${OUTPUT_ROOT}/logs/shard${shard}.log"
    state_complete "${shard}" || { echo "Invalid state for shard ${shard}" >&2; return 1; }
    echo "[$(date -Is)] DONE steps=${DIFFUSION_INFERENCE_STEPS} shard=${shard} gpu=${gpu}"
}

pids=()
for shard in 0 1 2 3; do
    run_shard "${shard}" "${GPUS[shard]}" &
    pids+=("$!")
done
trap 'for pid in "${pids[@]:-}"; do kill "${pid}" 2>/dev/null || true; done' INT TERM
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
(( status == 0 )) || { echo "At least one shard failed; rerun this script to resume." >&2; exit 1; }

fid_states=()
kid_states=()
for shard in 0 1 2 3; do
    state_complete "${shard}" || { echo "Shard ${shard} is incomplete" >&2; exit 1; }
    fid_states+=("${OUTPUT_ROOT}/shard${shard}/coco_ar/fid_state.pt")
    kid_states+=("${OUTPUT_ROOT}/shard${shard}/coco_ar/kid_state.pt")
done
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$(dirname "${PYTHON}")/../lib:${LD_LIBRARY_PATH:-}"
"${PYTHON}" "${PROJECT_ROOT}/scripts/merge_reconstruction_states.py" \
    --fid-states "${fid_states[@]}" \
    --kid-states "${kid_states[@]}" \
    --expected-samples "${TOTAL_SAMPLES}" \
    --kid-subsets "${KID_SUBSETS}" --kid-subset-size "${KID_SUBSET_SIZE}" --seed "${BASE_SEED}" \
    --output "${MERGED_OUTPUT}"
echo "Merged reconstruction metrics: ${MERGED_OUTPUT}"
