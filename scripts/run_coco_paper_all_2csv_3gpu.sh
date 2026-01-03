#!/usr/bin/env bash
set -euo pipefail

# Run IV / T2I / I2T on both COCO CSV shards with paper-aligned defaults.
#
# Usage:
#   scripts/run_coco_paper_all_2csv_3gpu.sh [OUT_ROOT]
#
# Env overrides (applies to all unless suffixed):
#   START_ROW, MAX_ROWS
#   STEPS (default 50), ETA (default 0.0), GUIDANCE (default 7.5), SIZE (default 512)
#   TORCH_DEVICE (default cuda)
#   BASE_SEED (default 20)
#   N_SAMPLES_IV (default 2), N_SAMPLES_T2I (default 2), N_SAMPLES_I2T (default 4)
#   GPU_IV (default 1), GPU_T2I (default 2), GPU_I2T (default 3)
#   CSV_DIR (default coco_dataset/coco_csv)

OUT_ROOT=${1:-outputs/_csv_paper_full}
CSV_DIR=${CSV_DIR:-coco_dataset/coco_csv}

CSV0=${CSV0:-${CSV_DIR}/captions_val2017_part_000.csv}
CSV1=${CSV1:-${CSV_DIR}/captions_val2017_part_001.csv}
CSVS=(${CSV0} ${CSV1})

START_ROW=${START_ROW:-0}
MAX_ROWS=${MAX_ROWS:-}

STEPS=${STEPS:-50}
ETA=${ETA:-0.0}
GUIDANCE=${GUIDANCE:-7.5}
SIZE=${SIZE:-512}
TORCH_DEVICE=${TORCH_DEVICE:-cuda}
BASE_SEED=${BASE_SEED:-20}

GPU_IV=${GPU_IV:-1}
GPU_T2I=${GPU_T2I:-2}
GPU_I2T=${GPU_I2T:-3}

N_SAMPLES_IV=${N_SAMPLES_IV:-2}
N_SAMPLES_T2I=${N_SAMPLES_T2I:-2}
N_SAMPLES_I2T=${N_SAMPLES_I2T:-4}

# Optional knobs specific to I2T
TEMPERATURE=${TEMPERATURE:-1.0}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

for p in "${CSVS[@]}"; do
  if [[ ! -f "${REPO_ROOT}/${p}" && ! -f "${p}" ]]; then
    echo "Missing CSV: ${p}" >&2
    exit 1
  fi
done

run_one_task_on_csvs() {
  local task_name=$1
  local gpu_id=$2
  local wrapper_script=$3
  local n_samples=$4

  for csv_path in "${CSVS[@]}"; do
    local csv_base
    csv_base=$(basename "${csv_path}")
    local csv_stem=${csv_base%.csv}

    local out_root_task_csv="${OUT_ROOT}/${task_name}/${csv_stem}"

    echo "[${task_name}] starting CSV=${csv_path} GPU=${gpu_id} OUT_ROOT=${out_root_task_csv}"

    # Export shared paper-aligned params for the wrapper scripts.
    START_ROW=${START_ROW} \
    MAX_ROWS=${MAX_ROWS} \
    STEPS=${STEPS} \
    ETA=${ETA} \
    GUIDANCE=${GUIDANCE} \
    SIZE=${SIZE} \
    TORCH_DEVICE=${TORCH_DEVICE} \
    BASE_SEED=${BASE_SEED} \
    N_SAMPLES=${n_samples} \
    TEMPERATURE=${TEMPERATURE} \
      bash "${SCRIPT_DIR}/${wrapper_script}" "${gpu_id}" "${csv_path}" "${out_root_task_csv}"
  done
}

pushd "${REPO_ROOT}" >/dev/null

# Run the three tasks in parallel; each loops over the two CSVs sequentially.
run_one_task_on_csvs "iv" "${GPU_IV}" "run_iv_coco.sh" "${N_SAMPLES_IV}" &
PID_IV=$!

run_one_task_on_csvs "t2i" "${GPU_T2I}" "run_t2i_coco.sh" "${N_SAMPLES_T2I}" &
PID_T2I=$!

run_one_task_on_csvs "i2t" "${GPU_I2T}" "run_i2t_coco.sh" "${N_SAMPLES_I2T}" &
PID_I2T=$!

wait "${PID_IV}"
wait "${PID_T2I}"
wait "${PID_I2T}"

popd >/dev/null

echo "Done. Outputs under: ${OUT_ROOT}"
