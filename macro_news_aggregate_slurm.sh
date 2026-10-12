#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH --array=0-1
#SBATCH --output=log/slurm_agg_%A_%a.log
#
# Post-array aggregator. Takes 2 tasks: idx 0 = equity, idx 1 = bond.
# Each task combines all per-country forecast shards for its asset class
# into cross-country regional + global portfolios and writes the aggregated
# metrics CSVs that generate_latex_snippets.py consumes.
#
# Chain after the main array:
#   JOBID=$(sbatch --parsable macro_news_slurm.sh)
#   sbatch --dependency=afterok:$JOBID macro_news_aggregate_slurm.sh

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

echo "=== Aggregator: asset=$ASSET ==="
$PYTHON_CMD "${PROJECT_DIR}/pysrc/aggregate_individual.py" \
  --asset-class "$ASSET" \
  --output-dir "${PROJECT_DIR}/data/processed/individual_models"
