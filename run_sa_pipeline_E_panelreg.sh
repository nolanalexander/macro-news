#!/bin/bash
# Concurrent shell E: panel regression only. Uses 2 cores (one per affected combo).
# Writes marker on completion so shell F knows when to run tables.

set -euo pipefail
cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_pipeline_E_panelreg.log
MARKER=data/processed/.panel_reg_done_sa_move

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

mkdir -p log data/processed
rm -f "$MARKER"
log "===== Shell E (panel regression) starting ====="

# --- Stage E1: panel regression, daily aligned (H=1, R=1) ---
log "Stage E1: run_panel_regression.py --horizons 1 --rebalances 1 --n_cores 2"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 1 --rebalances 1 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "Stage E1 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- Stage E2: panel regression, weekly aligned (H=5, R=5) ---
log "Stage E2: run_panel_regression.py --horizons 5 --rebalances 5 --n_cores 2"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 5 --rebalances 5 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "Stage E2 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

touch "$MARKER"
log "Marker written: $MARKER"
log "===== Shell E COMPLETE ====="
