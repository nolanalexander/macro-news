#!/bin/bash
# Pipeline shell A: process_gdelt (blocks pipeline B) → event study (6 cores, runs in parallel with pipeline B).
# Expected wall clock: 1.6h + ~43h = ~45h.

set -euo pipefail
cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_pipeline_A_run.log
GDELT_DONE_MARKER=data/preprocessed/gdelt/.gdelt_done_sa_move

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

mkdir -p log
rm -f "$GDELT_DONE_MARKER"
log "===== Pipeline A starting ====="

# --- STAGE 1: regenerate GDELT snapped/aggregated files ---
log "STAGE 1: process_gdelt_data.py (expected ~1.6h)"
t0=$(date +%s)
uv run python pysrc/process_gdelt_data.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 1 done in $(( (t1-t0)/60 ))m"

# Signal pipeline B that GDELT is done
touch "$GDELT_DONE_MARKER"
log "Marker written: $GDELT_DONE_MARKER — pipeline B may proceed"

# --- STAGE 2: event study on 6 cores ---
# --n_cores 6 leaves 2 cores for pipeline B (panels).
# 6 combos (bond+equity x europe/apac/global) all run in parallel with 6 workers, wall clock = max combo = ~43h (equity_global).
# --force_rerun because upstream GDELT data changed and holding_days_*.csv cache would be stale.
log "STAGE 2: run_event_study.py --regions europe apac global --n_cores 6 --force_rerun (~43h wall clock)"
t0=$(date +%s)
uv run python pysrc/run_event_study.py --regions europe apac global --n_cores 6 --force_rerun >> "$RUN_LOG" 2>&1
t1=$(date +%s)
log "STAGE 2 done in $(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

log "===== Pipeline A COMPLETE ====="
