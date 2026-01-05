#!/usr/bin/env bash
set -euo pipefail

# Reproduce the VD paper's Image-Variation (IV) guidance-scale sweep.
#
# Paper reference (see versatile_diffusion_md/paper.md, Fig.6 + Appx B.1):
# - IV FID is reported under unconditional (classifier-free) guidance scales.
# - Common scales shown: 2.5, 5, 7.5.
# - The repo's jt_i2i.py uses all-zero unconditional embeddings (UG type (b)).
#
# This script:
# - Runs IV on both COCO val CSV shards for guidance in {2.5, 5, 7.5}
# - Writes deterministic outputs under OUT_ROOT (no timestamps)
# - Optionally computes FID(IV) using fid/fid_eval_iv.py
#
# Usage:
#   scripts/run_iv_guidance_sweep.sh [GPU_ID] [OUT_ROOT]
#
# Key env overrides:
#   CSV_DIR, CSV0, CSV1
#   START_ROW, MAX_ROWS
#   STEPS (default 50), ETA (default 0.0), SIZE (default 512)
#   N_SAMPLES (default 6)   # 5000 * 6 = 30000 samples
#   SAMPLE_BATCH (default 1)  # micro-batch for jt_i2i.py to avoid OOM
#   BASE_SEED (default 20)
#   FID_LVL (default 0.0), FCS_LVL (default 0.5), CLR_ADJ (default Simple)
#   TORCH_DEVICE (default cuda)
#   DO_FID (default 1)
#   FID_DEVICE (default: auto)

GPU_ID=${1:-0}
OUT_ROOT=${2:-outputs/_paper_guidance_sweep/iv}

CSV_DIR=${CSV_DIR:-coco_dataset/coco_csv}
CSV0=${CSV0:-${CSV_DIR}/captions_val2017_part_000.csv}
CSV1=${CSV1:-${CSV_DIR}/captions_val2017_part_001.csv}
CSVS=("${CSV0}" "${CSV1}")

START_ROW=${START_ROW:-0}
MAX_ROWS=${MAX_ROWS:-}

STEPS=${STEPS:-50}
ETA=${ETA:-0.0}
SIZE=${SIZE:-512}
N_SAMPLES=${N_SAMPLES:-6}
SAMPLE_BATCH=${SAMPLE_BATCH:-1}
BASE_SEED=${BASE_SEED:-20}
TORCH_DEVICE=${TORCH_DEVICE:-cuda}

FID_LVL=${FID_LVL:-0.0}
FCS_LVL=${FCS_LVL:-0.5}
CLR_ADJ=${CLR_ADJ:-Simple}

DO_FID=${DO_FID:-1}
FID_DEVICE=${FID_DEVICE:-}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

export CUDA_VISIBLE_DEVICES=${GPU_ID}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

need_file() {
  local p=$1
  if [[ -f "${REPO_ROOT}/${p}" ]]; then
    return 0
  fi
  if [[ -f "${p}" ]]; then
    return 0
  fi
  echo "Missing file: ${p}" >&2
  exit 1
}

need_file "${CSV0}"
need_file "${CSV1}"

scale_to_tag() {
  # 2.5 -> 2p5
  echo "$1" | sed 's/\./p/g'
}

run_one_csv() {
  local guidance=$1
  local csv_path=$2

  local csv_base
  csv_base=$(basename "${csv_path}")
  local csv_stem=${csv_base%.csv}

  local tag
  tag=$(scale_to_tag "${guidance}")

  local out_dir="${OUT_ROOT}/g${tag}/${csv_stem}"

  echo "[IV] guidance=${guidance} csv=${csv_path} out=${out_dir}"

  ARGS=(
    --csv "${csv_path}"
    --out-dir "${out_dir}"
    --size "${SIZE}"
    --steps "${STEPS}"
    --eta "${ETA}"
    --guidance "${guidance}"
    --n-samples "${N_SAMPLES}"
    --sample-batch "${SAMPLE_BATCH}"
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

  python jt_i2i.py "${ARGS[@]}"
}

run_fid_for_scale() {
  local guidance=$1
  local tag
  tag=$(scale_to_tag "${guidance}")

  local gen0="${OUT_ROOT}/g${tag}/captions_val2017_part_000/images"
  local gen1="${OUT_ROOT}/g${tag}/captions_val2017_part_001/images"

  local out_txt="${OUT_ROOT}/g${tag}/fid_iv.txt"

  local fid_args=(
    --csv "${CSV0}" "${CSV1}"
    --gen-dir "${gen0}" "${gen1}"
    --n-samples "${N_SAMPLES}"
    --out "${out_txt}"
  )

  if [[ -n "${FID_DEVICE}" ]]; then
    fid_args+=(--device "${FID_DEVICE}")
  fi

  echo "[FID] guidance=${guidance} out=${out_txt}"
  python fid/fid_eval_iv.py "${fid_args[@]}"
}

pushd "${REPO_ROOT}" >/dev/null

SCALES=(2.5 5 7.5)
for s in "${SCALES[@]}"; do
  for csv in "${CSVS[@]}"; do
    run_one_csv "${s}" "${csv}"
  done
  if [[ "${DO_FID}" == "1" ]]; then
    run_fid_for_scale "${s}"
  fi
  echo
  echo "----------------------------------------"
  echo
  
done

echo "Done. Outputs under: ${OUT_ROOT}"

popd >/dev/null
