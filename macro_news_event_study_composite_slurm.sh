#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 6:00:00
#SBATCH --array=0-5
#SBATCH --output=log/slurm_evt_composite_%A_%a.log
#
# Composite time-varying-theme event study. Addresses the referee comment
# that our event study uses fixed subnarratives rather than letting theme
# importance vary across countries and over time.
#
# At each retrain boundary, a per-country ridge regression of forward returns
# on the subnarrative polarity vector refits the composite weights. The
# composite is then z-scored and used as the event trigger with a fixed
# holding period of 5 days.
#
# 6-task array (asset_class, region):
#   0,1,2 = equity americas, europe, apac
#   3,4,5 = bond   americas, europe, apac

set -euo pipefail

while getopts "i:" opt; do
  case "$opt" in
    i) INDEX="$OPTARG" ;;
    *) echo "Usage: $0 [-i <0-5>]" >&2; exit 1 ;;
  esac
done

if [ -z "${INDEX:-}" ]; then
  INDEX="${SLURM_ARRAY_TASK_ID:-0}"
fi

ASSETS=(equity equity equity bond bond bond)
REGIONS=(americas europe apac americas europe apac)

ASSET="${ASSETS[$INDEX]}"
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

echo "=== Composite event study: asset=$ASSET region=$REGION ==="

$PYTHON_CMD "${PROJECT_DIR}/pysrc/run_event_study_composite.py" \
  --asset-class "$ASSET" \
  --region "$REGION" \
  --holding-days 5
