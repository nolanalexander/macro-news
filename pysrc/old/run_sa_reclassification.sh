#!/bin/bash
# Sequential rerun after South Africa moved from APAC to Europe (equity only; bond unaffected).
# Expected wall clock: ~78 hours on 8 cores.

set -euo pipefail

cd /Users/nolanalexander/Desktop/src/macro-news

RUN_LOG=log/sa_reclassification_run.log
BACKUP_DIR=data/processed/_backup_pre_sa_move_$(date +%Y%m%d_%H%M%S)

# Prevent sklearn/BLAS from spawning nested threads inside our workers.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }
stage_time() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] STAGE $1 completed in $2" | tee -a "$RUN_LOG"; }

mkdir -p log
log "===== SA reclassification rerun starting ====="
log "Working dir: $(pwd)"
log "Backup dir: $BACKUP_DIR"

# --- Backup affected outputs (rename, not copy — cheap and reversible) ---
log "Backing up affected equity outputs to $BACKUP_DIR"
mkdir -p "$BACKUP_DIR/event_study" "$BACKUP_DIR/panel_regression" "$BACKUP_DIR/panel_logistic_regression"

for r in europe apac global; do
  if [ -d "data/processed/event_study/equity_$r" ]; then
    mv "data/processed/event_study/equity_$r" "$BACKUP_DIR/event_study/equity_$r"
  fi
done
for r in europe apac; do
  if [ -d "data/processed/panel_regression/equity_$r" ]; then
    mv "data/processed/panel_regression/equity_$r" "$BACKUP_DIR/panel_regression/equity_$r"
  fi
  if [ -d "data/processed/panel_logistic_regression/equity_$r" ]; then
    mv "data/processed/panel_logistic_regression/equity_$r" "$BACKUP_DIR/panel_logistic_regression/equity_$r"
  fi
done

# Backup the affected snapped GDELT aggregation files before process_gdelt_data overwrites them.
mkdir -p "$BACKUP_DIR/snapped_per_country"
for f in data/preprocessed/gdelt/snapped_per_country/gdelt_agg_theme_weighted_equity_europe.csv \
         data/preprocessed/gdelt/snapped_per_country/gdelt_agg_theme_weighted_equity_apac.csv \
         data/preprocessed/gdelt/snapped_per_country/gdelt_weighted_equity_europe.csv \
         data/preprocessed/gdelt/snapped_per_country/gdelt_weighted_equity_apac.csv; do
  if [ -f "$f" ]; then
    cp "$f" "$BACKUP_DIR/snapped_per_country/"
  fi
done
log "Backup complete"

# --- STAGE 1: regenerate GDELT snapped/aggregated files ---
log "STAGE 1: process_gdelt_data.py (expected ~1.6h)"
t0=$(date +%s)
uv run python pysrc/process_gdelt_data.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
stage_time 1 "$(( (t1-t0)/60 )) min"

# --- STAGE 2: event study for affected equity regions ---
# --force_rerun because upstream GDELT data changed; the holding_days_*.csv cache would be stale otherwise.
# Also runs bond europe/apac/global as a byproduct (no --asset_classes flag), but with 6 combos on 8 cores they run in parallel so wall clock is capped by equity_global (~43h).
log "STAGE 2: run_event_study.py --regions europe apac global --n_cores 8 --force_rerun (expected ~43h wall clock)"
t0=$(date +%s)
uv run python pysrc/run_event_study.py --regions europe apac global --n_cores 8 --force_rerun >> "$RUN_LOG" 2>&1
t1=$(date +%s)
stage_time 2 "$(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 3: panel regression (both aligned regimes) ---
# Panels have combo-level checkpointing keyed on (feature_type, signal_combo, panel_type, reg_method, horizon, rebalance_freq).
# Unaffected regions still have their metrics CSVs, so 4 of 6 combos skip via checkpoint; only equity europe/apac rebuild.
log "STAGE 3: run_panel_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 8 (expected ~9h)"
t0=$(date +%s)
uv run python pysrc/run_panel_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
stage_time 3 "$(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 4: panel logistic regression (both aligned regimes) ---
log "STAGE 4: run_panel_logistic_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 8 (expected ~24h)"
t0=$(date +%s)
uv run python pysrc/run_panel_logistic_regression.py --horizons 1 5 --rebalances 1 5 --n_cores 8 >> "$RUN_LOG" 2>&1
t1=$(date +%s)
stage_time 4 "$(( (t1-t0)/3600 ))h $((((t1-t0)%3600)/60))m"

# --- STAGE 5: regenerate paper tables and plots ---
log "STAGE 5: generate_paper_tables.py + plot_sharpe_distribution.py"
t0=$(date +%s)
uv run python pysrc/generate_paper_tables.py >> "$RUN_LOG" 2>&1
uv run python pysrc/plot_sharpe_distribution.py >> "$RUN_LOG" 2>&1
t1=$(date +%s)
stage_time 5 "$(( (t1-t0)/60 )) min"

log "===== SA reclassification rerun COMPLETE ====="
