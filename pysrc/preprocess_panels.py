"""Precompute aggregated panels and cache as parquet.

Each panel is a function of (asset_class, feature_type, signal_combo, horizon)
and takes ~5s to build from raw GDELT (5.7M rows). The SLURM array runs
~3,000 leaf tasks, each of which would otherwise rebuild its panel on load.

Running this script once up front writes 2 x 3 x 5 x 2 = 60 parquet files
(roughly 1-5 MB each) to data/preprocessed/panels/. The runners read the
parquet directly instead of calling prepare_panel_data at task startup.

Invocation:
    uv run python pysrc/preprocess_panels.py
    # or for a single leaf (useful for incremental runs):
    uv run python pysrc/preprocess_panels.py \
        --asset-class equity --feature-type raw --signal-combo baseline --horizon 1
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
from trainers.data_loader import build_panel, load_asset_class_data, load_theme_metadata


# Mirrors the constants in run_pooled_models.py. Kept local here to avoid a
# circular import (run_pooled_models imports load_cached_panel from this file).
FEATURE_TYPES = ['raw', 'vol_scaled', 'standardized']
SIGNAL_FEATURE_COMBOS = [
    ('baseline', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': False}),
    ('momentum', {'add_momentum': True, 'add_surprise': False, 'add_cross_sectional': False}),
    ('surprise', {'add_momentum': False, 'add_surprise': True, 'add_cross_sectional': False}),
    ('cross_sectional', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': True}),
]
# cross_sectional panels depend on the task's region restriction and cannot be
# cached as a shared parquet (the runners rebuild per task). Skip them in
# precompute_all so we don't waste disk.
CS_SIGNAL_COMBOS = {'cross_sectional'}


def _panel_path(output_dir: str, asset_class: str, feature_type: str,
                 signal_combo: str, horizon: int, n_subnarratives: int = 0) -> str:
    """Panel cache path. Includes the subnarrative count so expanding the
    themes_to_include list auto-invalidates the cache rather than silently
    loading a stale panel with a smaller feature space.
    """
    tag = f'_s{n_subnarratives}' if n_subnarratives else ''
    return os.path.join(
        output_dir,
        f'panel_{asset_class}_{feature_type}_{signal_combo}_h{horizon}{tag}.parquet',
    )


def load_cached_panel(output_dir: str, asset_class: str, feature_type: str,
                     signal_combo: str, horizon: int, n_subnarratives: int = 0):
    """Return (panel_df, X_cols) from cache if present, else None."""
    path = _panel_path(output_dir, asset_class, feature_type, signal_combo, horizon,
                       n_subnarratives=n_subnarratives)
    if not os.path.exists(path):
        return None
    panel_df = pd.read_parquet(path)
    X_cols = [c for c in panel_df.columns if c not in ('Return', 'Direction')]
    return panel_df, X_cols


def precompute_one(asset_class: str, feature_type: str, signal_combo: str,
                     horizon: int, output_dir: str, gdelt_df=None, rets_df=None,
                     theme_groupings=None, subnarratives=None,
                     combo_kwargs=None, force_rerun: bool = False):
    """Compute one (asset_class, feature_type, signal_combo, horizon) panel and cache it."""
    params = hlp.get_params()
    if theme_groupings is None or subnarratives is None:
        theme_groupings, subnarratives = load_theme_metadata(params)
    n_subs = len(subnarratives)

    path = _panel_path(output_dir, asset_class, feature_type, signal_combo, horizon,
                       n_subnarratives=n_subs)
    if os.path.exists(path) and not force_rerun:
        logging.info(f"  skip (already exists): {path}")
        return

    if gdelt_df is None or rets_df is None:
        gdelt_df, rets_df, _, _ = load_asset_class_data(asset_class, params)
    if combo_kwargs is None:
        combo_kwargs = dict(SIGNAL_FEATURE_COMBOS)[signal_combo]

    t0 = time.time()
    panel_df, X_cols = build_panel(
        gdelt_df, rets_df, theme_groupings, subnarratives,
        feature_type, combo_kwargs, horizon,
    )
    logging.info(f"  built panel {panel_df.shape} in {time.time()-t0:.1f}s")
    hlp.mkdir(os.path.dirname(path))
    panel_df.to_parquet(path)
    logging.info(f"  wrote {path}")


def precompute_all(output_dir: str, force_rerun: bool = False):
    params = hlp.get_params()
    theme_groupings, subnarratives = load_theme_metadata(params)
    combos_by_name = dict(SIGNAL_FEATURE_COMBOS)
    horizons = [1, 5]
    for asset_class in ['equity', 'bond']:
        logging.info(f"Loading {asset_class} data ...")
        gdelt_df, rets_df, _, _ = load_asset_class_data(asset_class, params)
        for feature_type, signal_combo, horizon in product(
            FEATURE_TYPES, combos_by_name.keys(), horizons
        ):
            if signal_combo in CS_SIGNAL_COMBOS:
                # cross_sectional / all_features panels are region-restricted
                # at task time and are not cached.
                continue
            logging.info(f"[{asset_class}] feature_type={feature_type}, "
                         f"signal_combo={signal_combo}, horizon={horizon}")
            precompute_one(
                asset_class, feature_type, signal_combo, horizon, output_dir,
                gdelt_df=gdelt_df, rets_df=rets_df,
                theme_groupings=theme_groupings, subnarratives=subnarratives,
                combo_kwargs=combos_by_name[signal_combo],
                force_rerun=force_rerun,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', default='data/preprocessed/panels')
    p.add_argument('--asset-class', choices=['equity', 'bond'], default=None)
    p.add_argument('--feature-type', default=None)
    p.add_argument('--signal-combo', default=None)
    p.add_argument('--horizon', type=int, default=None)
    p.add_argument('--force_rerun', action='store_true',
                   help='Rebuild cached panels even if the parquet already exists.')
    args = p.parse_args()

    hlp.setup_logging('preprocess_panels.log')
    hlp.mkdir(args.output_dir)
    t0 = time.time()

    if all(v is not None for v in (args.asset_class, args.feature_type,
                                    args.signal_combo, args.horizon)):
        precompute_one(
            args.asset_class, args.feature_type, args.signal_combo,
            args.horizon, args.output_dir, force_rerun=args.force_rerun,
        )
    else:
        precompute_all(args.output_dir, force_rerun=args.force_rerun)

    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
