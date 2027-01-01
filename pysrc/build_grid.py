"""Build the fine-grained SLURM dispatch grid.

Each row of the output grid.csv is one terminal leaf of the sweep: a single
SLURM array task runs that one leaf. For pooled leaves, the inner (reg_method,
panel_type) sweep for penalized stays inside the task because it is only
9 inner configs. For individual leaves, the per-country dimension is lifted
to the grid so one task fits one country only.

Rough counts:
  Pooled   : 2 asset x 2 horizon x 3 family x 3 feature_type x 5 signal_combo =  180
  Individual (equity, 24 countries) + (bond, 9 countries): roughly 2,970
  Total: ~3,150

Writes to data/processed/grid.csv.
"""
import argparse
import logging
import os
import sys
import time
from itertools import product

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp
from run_pooled_models import CS_SIGNAL_COMBOS, FEATURE_TYPES, SIGNAL_FEATURE_COMBOS
from trainers.data_loader import load_asset_class_data


MODES = ['pooled', 'individual']
ASSET_CLASSES = ['equity', 'bond']
FAMILIES = ['penalized', 'gbt', 'rf']
HORIZONS = [1, 5]
POOLED_REGIONS_FOR_CS = ['americas', 'europe', 'apac']


def build_grid(params: dict) -> pd.DataFrame:
    rows = []
    combo_names = [name for name, _ in SIGNAL_FEATURE_COMBOS]

    # Country lists are asset-class-specific. Load each asset class once to
    # enumerate its country universe after exclusions.
    countries_by_asset: dict = {}
    for asset in ASSET_CLASSES:
        _, _, countries_by_region, _ = load_asset_class_data(asset, params)
        all_countries = sorted({c for cs in countries_by_region.values() for c in cs})
        countries_by_asset[asset] = all_countries
        logging.info(f"{asset}: {len(all_countries)} countries after exclusions")

    for mode, asset, family, horizon, ft, sc in product(
        MODES, ASSET_CLASSES, FAMILIES, HORIZONS, FEATURE_TYPES, combo_names
    ):
        if mode == 'pooled':
            # cross_sectional / all_features: expand to one task per region
            # (per-region pooled fit, avoids cross-regional snap-time
            # lookahead). Everything else: one global-pool task.
            if sc in CS_SIGNAL_COMBOS:
                regions = POOLED_REGIONS_FOR_CS
            else:
                regions = ['global']
            for region in regions:
                rows.append({
                    'mode': mode, 'asset_class': asset, 'family': family,
                    'horizon': horizon, 'feature_type': ft, 'signal_combo': sc,
                    'country': '', 'region': region,
                })
        else:
            # Individual mode: one task per country. Region not needed in the
            # task key because the cs_zscore feature is computed within the
            # country's own region via countries_to_region.
            for c in countries_by_asset[asset]:
                rows.append({
                    'mode': mode, 'asset_class': asset, 'family': family,
                    'horizon': horizon, 'feature_type': ft, 'signal_combo': sc,
                    'country': c, 'region': '',
                })

    grid = pd.DataFrame(rows)
    grid.insert(0, 'idx', range(len(grid)))
    return grid


def main():
    start_time = time.time()
    p = argparse.ArgumentParser()
    p.add_argument('--output',
                   default='data/processed/grid.csv',
                   help='Output grid CSV path')
    args = p.parse_args()

    hlp.setup_logging('build_grid.log')
    params = hlp.get_params()

    grid = build_grid(params)
    hlp.mkdir(os.path.dirname(args.output))
    grid.to_csv(args.output, index=False)
    logging.info(f"Wrote grid: {len(grid)} tasks → {args.output}")

    # Breakdown by (mode, family) for sanity.
    counts = grid.groupby(['mode', 'family']).size().reset_index(name='count')
    for _, r in counts.iterrows():
        logging.info(f"  {r['mode']:10s} {r['family']:10s} {int(r['count']):6d} tasks")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
