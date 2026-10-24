#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH -t 72:00:00
#SBATCH --array=0-3
#SBATCH --output=log/slurm_evt_%A_%a.log
#
# Event-study driver. Takes 4 tasks, one per region:
#   idx 0 = americas, 1 = europe, 2 = apac, 3 = global
# Each task runs both asset classes (equity + bond) for its region in parallel
# via the event-study script's --n_cores 2 worker pool.
#
# Walltime 72h is set for the slowest combo (equity_global, historically
# ~43h). The standard partition caps at 7 days, so there is headroom to bump
# if needed. Memory 24G is comfortable for the per-theme sentiment panels
# the event study iterates over.
#
# The event study is independent of the forecasting pipeline (different
# subnarrative set, different burn-in, different cost assumption). It can
# run concurrently with the main forecasting array.
#
# Launch (SLURM):
#   sbatch macro_news_event_study_slurm.sh
#
# Launch (local, one region):
#   bash macro_news_event_study_slurm.sh -i 0

set -euo pipefail

while getopts "i:" opt; do
  case "$opt" in
    i) INDEX="$OPTARG" ;;
    *) echo "Usage: $0 [-i <0|1|2|3>]" >&2; exit 1 ;;
  esac
done

if [ -z "${INDEX:-}" ]; then
  INDEX="${SLURM_ARRAY_TASK_ID:-0}"
fi

REGIONS=(americas europe apac global)
REGION="${REGIONS[$INDEX]}"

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

# Pin BLAS to one thread per worker to avoid oversubscription when the
# event-study runs sklearn / numpy ops across its two worker processes.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Event study: region=$REGION ==="
echo "  n_cores=2 (one per asset class), force_rerun=yes"
lscpu | grep "Model name:" || true

$PYTHON_CMD "${PROJECT_DIR}/pysrc/run_event_study.py" \
  --regions "$REGION" \
  --n_cores 2 \
  --force_rerun
