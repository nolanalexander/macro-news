"""
One-off backfill: add a horizon=1 column to existing panel-regression and
panel-logistic result CSVs so the new multi-horizon checkpointing logic can
recognize the pre-existing runs.

Safe to re-run: skips files that already have a horizon column.

Files updated:
  - data/processed/panel_regression/all_panel_regression_results.csv
  - data/processed/panel_regression/{asset}_{region}/metrics/panel_metrics_*.csv
  - data/processed/panel_logistic_regression/all_logistic_regression_results.csv
  - data/processed/panel_logistic_regression/{asset}_{region}/metrics/logistic_metrics_*.csv

Per-config output files (returns/, coef_history/, metrics_history/) are NOT
renamed. The new code names its per-config files with a _h{H} suffix in the
sweep key, so the un-suffixed legacy files coexist with new horizon-suffixed
files without collision. Only the aggregated metrics CSVs are backfilled.
"""
import argparse
import logging
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp


def backfill_file(path: str, horizon_value: int = 1, dry_run: bool = False) -> bool:
    """
    Add a `horizon` column with the given value to a metrics CSV if missing.

    Args:
        path: Path to the CSV to backfill.
        horizon_value: Value to assign in the new column (default 1).
        dry_run: If True, log what would change without writing.

    Returns:
        True if the file was modified (or would be under dry_run), False otherwise.
    """
    if not os.path.exists(path):
        logging.info(f"Skipping (not present): {path}")
        return False
    try:
        df = pd.read_csv(path)
    except Exception as e:
        logging.error(f"Could not read {path}: {e}")
        return False

    if 'horizon' in df.columns:
        logging.info(f"Skipping (already has horizon column, {len(df)} rows): {path}")
        return False

    df['horizon'] = horizon_value
    # Move `horizon` next to the other id columns for readability.
    id_cols = ['asset_class', 'region', 'feature_type', 'signal_combo',
               'panel_type', 'reg_method', 'horizon']
    id_cols_present = [c for c in id_cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in id_cols_present]
    df = df[id_cols_present + other_cols]

    if dry_run:
        logging.info(f"[dry-run] Would add horizon={horizon_value} to {len(df)} rows in {path}")
    else:
        df.to_csv(path, index=False)
        logging.info(f"Backfilled horizon={horizon_value} on {len(df)} rows in {path}")
    return True


def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry_run', action='store_true',
                        help="Log intended changes without writing.")
    parser.add_argument('--horizon', type=int, default=1,
                        help="Horizon value to assign to existing rows (default: 1).")
    args = parser.parse_args()

    hlp.setup_logging('backfill_horizon_column.log')
    logging.info(f"Backfill horizon column (value={args.horizon}, dry_run={args.dry_run})")

    PARAMS = hlp.get_params()
    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    processed_dir = PARAMS['data_processed_dir']

    n_modified = 0

    # Panel regression: combined + per-region.
    pr_dir = os.path.join(base_dir, data_dir, processed_dir, 'panel_regression')
    n_modified += int(backfill_file(
        os.path.join(pr_dir, 'all_panel_regression_results.csv'),
        args.horizon, args.dry_run))
    if os.path.isdir(pr_dir):
        for entry in sorted(os.listdir(pr_dir)):
            if not os.path.isdir(os.path.join(pr_dir, entry)):
                continue
            metrics_path = os.path.join(pr_dir, entry, 'metrics',
                                         f"panel_metrics_{entry}.csv")
            n_modified += int(backfill_file(metrics_path, args.horizon, args.dry_run))

    # Panel logistic: combined + per-region.
    pl_dir = os.path.join(base_dir, data_dir, processed_dir, 'panel_logistic_regression')
    n_modified += int(backfill_file(
        os.path.join(pl_dir, 'all_logistic_regression_results.csv'),
        args.horizon, args.dry_run))
    if os.path.isdir(pl_dir):
        for entry in sorted(os.listdir(pl_dir)):
            if not os.path.isdir(os.path.join(pl_dir, entry)):
                continue
            metrics_path = os.path.join(pl_dir, entry, 'metrics',
                                         f"logistic_metrics_{entry}.csv")
            n_modified += int(backfill_file(metrics_path, args.horizon, args.dry_run))

    logging.info(f"Backfill complete. {n_modified} files "
                 f"{'would be' if args.dry_run else ''} modified.")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
