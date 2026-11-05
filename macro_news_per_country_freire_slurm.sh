#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 2:00:00
#SBATCH --array=0-1
#SBATCH --output=log/slurm_pcf_%A_%a.log
#
# Per-country Freire-style +/-1 timer backtest. Takes 2 tasks: idx 0 = equity,
# idx 1 = bond. Each task reads the individual-mode per-country forecast
# parquets for its asset class and computes a per-country Sharpe under the
# Freire portfolio construction (sign of forecast, +/-1 positions, no
# inverse-vol scaling). Writes a leaf-level summary CSV and a per-country
# detail CSV that make the direct Freire comparison apples-to-apples.
#
# Chain after the aggregator (or after the main array if aggregator not
# needed):
#   JOBID=$(sbatch --parsable macro_news_slurm.sh)
#   AGG=$(sbatch --parsable --dependency=afterok:$JOBID macro_news_aggregate_slurm.sh)
#   sbatch --dependency=afterok:$AGG macro_news_per_country_freire_slurm.sh

set -euo pipefail

while getopts "i:" opt; do
  case "$opt" in
    i) INDEX="$OPTARG" ;;
    *) echo "Usage: $0 [-i <0|1>]" >&2; exit 1 ;;
  esac
done

if [ -z "${INDEX:-}" ]; then
  INDEX="${SLURM_ARRAY_TASK_ID:-0}"
fi

ASSETS=(equity bond)
ASSET="${ASSETS[$INDEX]}"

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

END_DATE_ARG=""
if [ -n "${END_DATE:-}" ]; then
  END_DATE_ARG="--end-date ${END_DATE}"
fi

echo "=== Per-country Freire backtest: asset=$ASSET end_date=${END_DATE:-(full OOS)} ==="
$PYTHON_CMD "${PROJECT_DIR}/pysrc/per_country_freire_backtest.py" \
  --asset-class "$ASSET" \
  --output-dir "${PROJECT_DIR}/data/processed/individual_models" \
  $END_DATE_ARG
