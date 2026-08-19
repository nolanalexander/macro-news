#!/bin/bash
# Pipeline B2: panels aligned-only, using all 8 cores now that pipeline A is done.
# Runs each aligned regime as a separate invocation so we don't compute the wasteful (1,5) and (5,1) grid cells.
# Panel scripts have combo-level checkpointing keyed on (feature_type, signal_combo, panel_type, reg_method, horizon, rebalance_freq),
# so any config already in the metrics CSV (from prior runs or the aborted pipeline B) is skipped.

set -euo pipefail
cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_pipeline_B2_run.log

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

mkdir -p log
log "===== Pipeline B2 starting (aligned regimes, 8 cores) ====="

# --- STAGE 3a: panel regression, daily aligned (H=1, R=1) ---
log "STAGE 3a: run_panel_regression.py --horizons 1 --rebalances 1 --n_cores 8"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 1 --rebalances 1 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 3a done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 3b: panel regression, weekly aligned (H=5, R=5) ---
log "STAGE 3b: run_panel_regression.py --horizons 5 --rebalances 5 --n_cores 8"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 5 --rebalances 5 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 3b done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 4a: panel logistic, daily aligned (H=1, R=1) ---
log "STAGE 4a: run_panel_logistic_regression.py --horizons 1 --rebalances 1 --n_cores 8"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 1 --rebalances 1 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 4a done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 4b: panel logistic, weekly aligned (H=5, R=5) ---
log "STAGE 4b: run_panel_logistic_regression.py --horizons 5 --rebalances 5 --n_cores 8"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 5 --rebalances 5 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 4b done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 5: regenerate paper tables and plots ---
log "STAGE 5: generate_paper_tables.py + plot_sharpe_distribution.py"
t0=$(date +%s)
uv run python pysrc/generate_paper_tables.py >> "$RUN_LOG" 2>&1
uv run python pysrc/plot_sharpe_distribution.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 5 done in $(( (t1-t0)/60 ))m"

log "===== Pipeline B2 COMPLETE ====="
