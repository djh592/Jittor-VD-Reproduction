#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${1:-0}
CSV_PATH=${2:-coco_dataset/coco_csv/captions_val2017_part_000.csv}
OUT_ROOT=${3:-outputs/coco_iv}

START_ROW=${START_ROW:-0}
MAX_ROWS=${MAX_ROWS:-}
STEPS=${STEPS:-50}
ETA=${ETA:-0.0}
GUIDANCE=${GUIDANCE:-7.5}
N_SAMPLES=${N_SAMPLES:-2}
BASE_SEED=${BASE_SEED:-20}
SIZE=${SIZE:-512}
TORCH_DEVICE=${TORCH_DEVICE:-cpu}

FID_LVL=${FID_LVL:-0.0}
FCS_LVL=${FCS_LVL:-0.5}
CLR_ADJ=${CLR_ADJ:-Simple}

TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${OUT_ROOT}/iv_${TS}_gpu${GPU_ID}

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
  --base-seed "${BASE_SEED}"
  --start-row "${START_ROW}"
  --fid-lvl "${FID_LVL}"
  --fcs-lvl "${FCS_LVL}"
  --clr-adj "${CLR_ADJ}"
  --use-cuda
  --torch-device "${TORCH_DEVICE}"
)

if [[ -n "${MAX_ROWS}" ]]; then
  ARGS+=(--max-rows "${MAX_ROWS}")
fi

echo "[IV] GPU=${GPU_ID} CSV=${CSV_PATH} OUT=${OUT_DIR}"
conda run -n versatile-diffusion python jt_i2i.py "${ARGS[@]}"
