#!/bin/bash
# Concurrent shell F: panel logistic (uses 2 cores). Waits for shell E marker, then runs paper tables.
# Panel logistic writes to logistic_regression/ dir (no race with shell E's panel_regression/).

set -euo pipefail
cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_pipeline_F_panellog_tables.log
MARKER=data/processed/.panel_reg_done_sa_move
WAIT_TIMEOUT_SECS=$((60*3600))  # 60h max wait for shell E marker

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

mkdir -p log
log "===== Shell F (panel logistic + tables) starting ====="

# --- Stage F1: panel logistic, daily aligned (H=1, R=1) ---
log "Stage F1: run_panel_logistic_regression.py --horizons 1 --rebalances 1 --n_cores 2"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 1 --rebalances 1 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "Stage F1 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- Stage F2: panel logistic, weekly aligned (H=5, R=5) ---
log "Stage F2: run_panel_logistic_regression.py --horizons 5 --rebalances 5 --n_cores 2"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 5 --rebalances 5 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "Stage F2 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- Wait for shell E to finish panel regression before generating tables ---
log "Waiting for panel regression marker: $MARKER"
waited=0
while [ ! -f "$MARKER" ]; do
  if [ "$waited" -ge "$WAIT_TIMEOUT_SECS" ]; then
    log "ERROR: Panel regression marker not found after ${WAIT_TIMEOUT_SECS}s; aborting table generation"
    exit 1
  fi
  sleep 60
  waited=$((waited+60))
  if [ $((waited % 3600)) -eq 0 ]; then
    log "Still waiting for panel regression marker ($((waited/3600))h waited)"
  fi
done
log "Panel regression marker found. Proceeding with tables."

# --- Stage F3: generate paper tables and plots ---
log "Stage F3: generate_paper_tables.py + plot_sharpe_distribution.py"
t0=$(date +%s)
uv run python pysrc/generate_paper_tables.py >> "$RUN_LOG" 2>&1
uv run python pysrc/plot_sharpe_distribution.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "Stage F3 done in $(( (t1-t0)/60 ))m"

log "===== Shell F COMPLETE ====="
