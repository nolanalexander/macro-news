#!/usr/bin/env bash
#
#SBATCH -A hsm_sie
#SBATCH -p standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH --output=log/slurm_preprocess_panels_%j.log
#
# Build the cached panel parquets so the SLURM array tasks don't have to
# rebuild from raw GDELT at task startup. The equity GDELT concat alone is
# ~16M rows and roughly 3-5 GB in memory, which overflows the Rivanna login
# nodes. Running this as a batch job avoids that.
#
# Launch:
#   sbatch macro_news_preprocess_panels_slurm.sh
#
# Expected wall-clock: ~15-30 min total for all 36 panels (18 equity + 18 bond).

set -euo pipefail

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

echo "=== Panel cache rebuild ==="
lscpu | grep "Model name:" || true

$PYTHON_CMD "${PROJECT_DIR}/pysrc/preprocess_panels.py"
