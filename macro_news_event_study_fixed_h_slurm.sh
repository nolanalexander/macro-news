#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH -t 48:00:00
#SBATCH --array=0-15
#SBATCH --output=log/slurm_evt_fixed_%A_%a.log
#
# Fixed-h event study, addressing the referee comment that we never report
# results at fixed holding periods and only report the optimized h-star.
#
# The 16-task array sweeps (region, h) with
#   regions = americas, europe, apac, global  (4)
#   h       = 1, 5, 10, 15                    (4)
#
# Each task runs both asset classes (equity + bond) in parallel via the event
# study's --n_cores 2 pool, and writes outputs to a per-h subdirectory so the
# runs do not overwrite each other or the optimized-h results.

set -euo pipefail

while getopts "i:" opt; do
  case "$opt" in
    i) INDEX="$OPTARG" ;;
    *) echo "Usage: $0 [-i <0-15>]" >&2; exit 1 ;;
  esac
done

if [ -z "${INDEX:-}" ]; then
  INDEX="${SLURM_ARRAY_TASK_ID:-0}"
fi

REGIONS=(americas europe apac global)
HOLDING_DAYS=(1 5 10 15)
N_REGIONS=${#REGIONS[@]}

REGION_IDX=$(( INDEX % N_REGIONS ))
H_IDX=$(( INDEX / N_REGIONS ))

REGION="${REGIONS[$REGION_IDX]}"
H="${HOLDING_DAYS[$H_IDX]}"

PROJECT_DIR=/scratch/nka5we/src/macro-news
if [ ! -d "$PROJECT_DIR" ]; then
  PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$PROJECT_DIR"

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load uv || true
  module load python/3.11.4 2>/dev/null || true
fi

PYTHON_CMD="${PROJECT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_CMD" ]; then
  echo "ERROR: project .venv not found at $PYTHON_CMD. Run 'uv sync' once." >&2
  exit 1
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Fixed-h event study: region=$REGION h=$H ==="

$PYTHON_CMD "${PROJECT_DIR}/pysrc/run_event_study.py" \
  --regions "$REGION" \
  --n_cores 2 \
  --force_rerun \
  --fixed_holding_days "$H" \
  --output_subdir "event_study_h${H}"
