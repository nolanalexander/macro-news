#!/bin/bash
# Pipeline shell B: waits for GDELT marker → panel regression (2 cores) → panel logistic (2 cores) → tables.
# Runs concurrently with pipeline A's event study. Uses 2 cores while A uses 6.
# Only equity europe/apac panel combos actually rebuild (others skip via checkpoint), so 2 workers is enough.

set -euo pipefail
cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_pipeline_B_run.log
GDELT_DONE_MARKER=data/preprocessed/gdelt/.gdelt_done_sa_move
WAIT_TIMEOUT_SECS=$((6*3600))  # give up if GDELT not done in 6h (should take ~1.6h)

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

mkdir -p log
log "===== Pipeline B starting — waiting for GDELT marker ====="

# --- Wait for pipeline A to finish process_gdelt ---
waited=0
while [ ! -f "$GDELT_DONE_MARKER" ]; do
  if [ "$waited" -ge "$WAIT_TIMEOUT_SECS" ]; then
    log "ERROR: GDELT marker not found after ${WAIT_TIMEOUT_SECS}s; giving up"
    exit 1
  fi
  sleep 60
  waited=$((waited+60))
done
log "GDELT marker found (waited ${waited}s / $((waited/60))m). Proceeding with panels."

# --- STAGE 3: panel regression ---
# Only equity europe/apac configs actually recompute (bond regions + equity americas skip via checkpoint).
# 2 workers = 2 affected combos in parallel = ~9-10h wall clock.
log "STAGE 3: run_panel_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 2 (~10h)"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 3 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 4: panel logistic regression ---
log "STAGE 4: run_panel_logistic_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 2 (~24h)"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 2 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 4 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 5: regenerate paper tables and plots ---
# Waits for event study (pipeline A) to be done before final tables, since tables need event study outputs.
EVENT_STUDY_DONE_MARKER=data/processed/event_study/all_results_summary.csv
log "Waiting for event study to finish before generating tables"
waited=0
# Store the mtime of the marker file when we entered this stage; if it hasn't been rewritten by pipeline A's event-study finish, wait.
target_after=$(date +%s)
while true; do
  if [ -f "$EVENT_STUDY_DONE_MARKER" ]; then
    mtime=$(stat -f %m "$EVENT_STUDY_DONE_MARKER" 2>/dev/null || stat -c %Y "$EVENT_STUDY_DONE_MARKER" 2>/dev/null || echo 0)
    if [ "$mtime" -ge "$target_after" ]; then
      log "Event study finished (marker updated). Proceeding with paper tables."
      break
    fi
  fi
  sleep 300  # check every 5 min
  waited=$((waited+300))
  if [ $((waited % 3600)) -eq 0 ]; then
    log "Still waiting for event study to complete ($((waited/3600))h waited)"
  fi
  if [ "$waited" -ge "$((60*3600))" ]; then
    log "ERROR: event study did not complete in 60h; giving up on tables"
    exit 1
  fi
done

log "STAGE 5: generate_paper_tables.py + plot_sharpe_distribution.py"
t0=$(date +%s)
uv run python pysrc/generate_paper_tables.py >> "$RUN_LOG" 2>&1
uv run python pysrc/plot_sharpe_distribution.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 5 done in $(( (t1-t0)/60 ))m"

log "===== Pipeline B COMPLETE ====="
