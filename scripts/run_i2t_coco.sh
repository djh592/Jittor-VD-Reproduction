#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${1:-0}
CSV_PATH=${2:-coco_dataset/coco_csv/captions_val2017_part_000.csv}
OUT_ROOT=${3:-outputs/coco_i2t}

START_ROW=${START_ROW:-0}
MAX_ROWS=${MAX_ROWS:-}
STEPS=${STEPS:-50}
ETA=${ETA:-0.0}
GUIDANCE=${GUIDANCE:-7.5}
N_SAMPLES=${N_SAMPLES:-4}
BASE_SEED=${BASE_SEED:-123}
SIZE=${SIZE:-512}
TEMPERATURE=${TEMPERATURE:-1.0}
TORCH_DEVICE=${TORCH_DEVICE:-cpu}

TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${OUT_ROOT}/i2t_${TS}_gpu${GPU_ID}

export CUDA_VISIBLE_DEVICES=${GPU_ID}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export JT_FORCE_FP32=1

ARGS=(
  --csv "${CSV_PATH}"
  --out-dir "${OUT_DIR}"
  --size "${SIZE}"
  --steps "${STEPS}"
  --eta "${ETA}"
  --guidance "${GUIDANCE}"
  --n-samples "${N_SAMPLES}"
  --temperature "${TEMPERATURE}"
  --base-seed "${BASE_SEED}"
  --start-row "${START_ROW}"
  --use-cuda
  --torch-device "${TORCH_DEVICE}"
)

if [[ -n "${MAX_ROWS}" ]]; then
  ARGS+=(--max-rows "${MAX_ROWS}")
fi

echo "[I2T] GPU=${GPU_ID} CSV=${CSV_PATH} OUT=${OUT_DIR}"
conda run -n versatile-diffusion python jt_i2t.py "${ARGS[@]}"
