#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH --array=0-3113%500
#SBATCH --output=log/slurm_%A_%a.log
#
# Fine-grained array dispatcher. Each SLURM task runs exactly one terminal
# leaf of the sweep: one (mode, asset_class, family, horizon, feature_type,
# signal_combo [, country]) row from grid.csv.
#
# Set up (one-time, from the project root):
#   uv run python pysrc/build_grid.py       # writes data/processed/grid.csv
#   uv run python pysrc/preprocess_panels.py  # caches 60 panels as parquet
#
# Launch (SLURM):
#   sbatch macro_news_slurm.sh
#
# Launch (local, one leaf at a time):
#   bash macro_news_slurm.sh -i 0
#   bash macro_news_slurm.sh -i 42
#
# QoS note: the %500 throttle caps concurrent array elements at 500 to stay
# under the "standard" QoS array limit. Raise if your account allows more.

set -euo pipefail

while getopts "i:" opt; do
  case "$opt" in
    i) INDEX="$OPTARG" ;;
    *) echo "Usage: $0 [-i <task_index>]" >&2; exit 1 ;;
  esac
done

if [ -z "${INDEX:-}" ]; then
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    INDEX="$SLURM_ARRAY_TASK_ID"
  else
    echo "Error: -i required outside a SLURM array job" >&2
    exit 1
  fi
fi

PROJECT_DIR=/scratch/nka5we/src/macro-news
if [ ! -d "$PROJECT_DIR" ]; then
  PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$PROJECT_DIR"

GRID="data/processed/grid.csv"
if [ ! -f "$GRID" ]; then
  echo "Error: grid file $GRID not found. Run 'uv run python pysrc/build_grid.py' first." >&2
  exit 1
fi

# Grid rows start at line 2 (line 1 is header). SLURM array index is 0-based.
LINE=$((INDEX + 2))
ROW=$(sed -n "${LINE}p" "$GRID")
if [ -z "$ROW" ]; then
  echo "Error: no row at index $INDEX in $GRID" >&2
  exit 1
fi

# Columns: idx,mode,asset_class,family,horizon,feature_type,signal_combo,country,region
IFS=',' read -r IDX MODE ASSET FAMILY HORIZON FEATURE_TYPE SIGNAL_COMBO COUNTRY REGION <<< "$ROW"

echo "=== Task $INDEX ==="
echo "  mode=$MODE asset=$ASSET family=$FAMILY horizon=$HORIZON"
echo "  feature_type=$FEATURE_TYPE signal_combo=$SIGNAL_COMBO country=${COUNTRY:-(pooled)} region=${REGION:-(n/a)}"
lscpu | grep "Model name:" || true

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load uv || true
  # python/gcc modules are nice-to-have but not required when a project .venv
  # is present. Don't fail the task if they can't be loaded.
  module load gcc/11.4.0 2>/dev/null || true
  module load python/3.11.4 2>/dev/null || true
fi

PYTHON_CMD="${PROJECT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_CMD" ]; then
  echo "ERROR: project .venv not found at $PYTHON_CMD" >&2
  echo "Run 'uv sync' in $PROJECT_DIR once before launching the array." >&2
  exit 1
fi

# Sanity check: make sure the imports we need actually resolve. If this fails,
# the task would otherwise crash 3,000+ times with the same ModuleNotFoundError.
if ! "$PYTHON_CMD" -c "import numpy, pandas, xgboost, sklearn" 2>/dev/null; then
  echo "ERROR: project .venv is missing required deps (numpy/pandas/xgboost/sklearn)." >&2
  echo "Run 'uv sync' in $PROJECT_DIR to install them." >&2
  exit 1
fi

if [ "$MODE" = "pooled" ]; then
  SCRIPT="${PROJECT_DIR}/pysrc/run_pooled_models.py"
  OUTDIR="${PROJECT_DIR}/data/processed/pooled_models"
  mkdir -p "$OUTDIR"
  $PYTHON_CMD "$SCRIPT" \
    --asset-class "$ASSET" \
    --family "$FAMILY" \
    --horizon "$HORIZON" \
    --feature-type "$FEATURE_TYPE" \
    --signal-combo "$SIGNAL_COMBO" \
    --region "${REGION:-global}" \
    --output-dir "$OUTDIR"
else
  SCRIPT="${PROJECT_DIR}/pysrc/run_individual_models.py"
  OUTDIR="${PROJECT_DIR}/data/processed/individual_models"
  mkdir -p "$OUTDIR"
  $PYTHON_CMD "$SCRIPT" \
    --asset-class "$ASSET" \
    --family "$FAMILY" \
    --horizon "$HORIZON" \
    --feature-type "$FEATURE_TYPE" \
    --signal-combo "$SIGNAL_COMBO" \
    --country "$COUNTRY" \
    --output-dir "$OUTDIR"
fi
