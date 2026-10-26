"""Aggregate per-country individual-mode forecasts into cross-country portfolios.

Each individual-mode SLURM task fits one country and writes its per-country
forecasts to parquet. Portfolio construction (regional + global) must combine
all per-country forecasts for a given (asset, family, horizon, feature_type,
signal_combo, reg_method) group, so it is deferred to this step.

Run this once after the SLURM array completes. It reads
`data/processed/individual_models/forecasts/individual_<tag>_<country>_forecasts.parquet`
for all countries of each leaf, concatenates them, builds the four portfolios
(Americas, Europe, APAC, Global) under both directional and cross-sectional
rules, and writes per-leaf metrics CSVs to
`data/processed/individual_models/individual_metrics_<asset>_<family>_h<H>_<ft>_<sc>.csv`
in the exact format consumed by generate_latex_snippets.py.
"""
import argparse
import glob
import logging
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp
from portfolios.cross_sectional import build_cross_sectional_portfolios
from portfolios.directional import build_directional_portfolios
from run_pooled_models import (
    CS_SIGNAL_COMBOS,
    PORTFOLIO_METHODS,
    REGIONS_OUT,
    TRANSACTION_COST_BPS,
    _append_rows,
    _metrics_row,
    _save_returns,
    _save_components,
    _net_from_components,
)
from trainers.data_loader import load_asset_class_data


FORECAST_RE = re.compile(
    r'^individual_(?P<asset_class>equity|bond)_'
    r'(?P<family>penalized|gbt|rf)_'
    r'(?P<feature_type>raw|vol_scaled|standardized)_'
    r'(?P<signal_combo>baseline|momentum|surprise|cross_sectional|all_features)_'
    r'(?P<horizon>\d+)'
    r'(?:_(?P<reg_method>lasso|relaxed_lasso|elastic_net))?'
    r'_(?P<country>[A-Za-z][A-Za-z \-_]*)'
    r'_forecasts\.parquet$'
)


def _group_shards_by_leaf(forecasts_dir: str, asset_class: str) -> Dict[Tuple, List[str]]:
    """Group forecast parquets by leaf identity, filtered to one asset class.

    Equity and bond shards live in the same forecasts dir; the asset_class
    token in the filename disambiguates them.
    """
    groups: Dict[Tuple, List[str]] = defaultdict(list)
    skipped_other_asset = 0
    for path in glob.glob(os.path.join(forecasts_dir, 'individual_*_forecasts.parquet')):
        name = os.path.basename(path)
        m = FORECAST_RE.match(name)
        if not m:
            logging.warning(f"Skip unparsable file: {name}")
            continue
        if m.group('asset_class') != asset_class:
            skipped_other_asset += 1
            continue
        key = (
            m.group('family'),
            m.group('feature_type'),
            m.group('signal_combo'),
            int(m.group('horizon')),
            m.group('reg_method'),  # None for GBT/RF
        )
        groups[key].append(path)
    if skipped_other_asset:
        logging.info(f"Skipped {skipped_other_asset} shards for other asset classes")
    return groups


def aggregate(asset_class: str, output_dir: str, params: dict):
    forecasts_dir = os.path.join(output_dir, 'forecasts')
    if not os.path.isdir(forecasts_dir):
        logging.info(f"No forecasts dir found at {forecasts_dir}; nothing to aggregate.")
        return

    _, rets_df, countries_by_region, is_holiday_df = load_asset_class_data(asset_class, params)
    vol_df = rets_df.rolling(window=63, min_periods=20).std().shift(1)

    all_countries = {c for cs in countries_by_region.values() for c in cs}

    groups = _group_shards_by_leaf(forecasts_dir, asset_class)
    logging.info(f"Found {len(groups)} leaves to aggregate for {asset_class}")

    # Idempotency: remove any pre-existing aggregated metrics CSVs for this
    # asset class before the loop so a re-run starts clean. Without this,
    # re-launching the aggregator would double-count rows via `_append_rows`.
    stale = glob.glob(os.path.join(
        output_dir, f'individual_metrics_{asset_class}_*.csv'
    ))
    for p in stale:
        try:
            os.remove(p)
        except OSError as e:
            logging.warning(f"Could not remove stale {p}: {e}")
    if stale:
        logging.info(f"Removed {len(stale)} stale aggregated metrics file(s) for {asset_class}")

    for (family, feature_type, signal_combo, horizon, reg_method), paths in groups.items():
        shards = []
        for p in paths:
            try:
                df = pd.read_parquet(p)
                shards.append(df)
            except Exception as e:
                logging.warning(f"Skip bad shard {p}: {e}")
        if not shards:
            continue
        combined = pd.concat(shards, axis=0).sort_index()
        if combined.index.names != ['Datetime', 'Country']:
            combined.index = combined.index.set_names(['Datetime', 'Country'])
        # Keep only forecasts whose countries belong to this asset class's universe
        # (defensive: the filename asset_class filter should already enforce this).
        combined = combined[combined.index.get_level_values('Country').isin(all_countries)]
        if combined.empty:
            continue

        tag_parts = [family, feature_type, signal_combo, str(horizon)]
        if reg_method is not None:
            tag_parts.append(reg_method)
        tag = '_'.join(tag_parts)

        dir_components = build_directional_portfolios(
            combined, rets_df, vol_df, countries_by_region,
            is_holiday_df=is_holiday_df,
            transaction_cost_bps=TRANSACTION_COST_BPS,
            return_components=True,
        )
        cs_components = build_cross_sectional_portfolios(
            combined, rets_df, vol_df, countries_by_region,
            is_holiday_df=is_holiday_df,
            transaction_cost_bps=TRANSACTION_COST_BPS,
            return_components=True,
        )
        dir_pf = _net_from_components(dir_components)
        cs_pf = _net_from_components(cs_components)

        # Drop the lookahead-contaminated global column from the CS/all-features
        # diagnostic returns parquet so downstream readers see the same regions
        # that the metrics CSV reports.
        if signal_combo in CS_SIGNAL_COMBOS:
            dir_pf_save = {k: v for k, v in dir_pf.items() if k != 'global'}
            cs_pf_save = {k: v for k, v in cs_pf.items() if k != 'global'}
            dir_components_save = {k: v for k, v in dir_components.items() if k != 'global'}
            cs_components_save = {k: v for k, v in cs_components.items() if k != 'global'}
        else:
            dir_pf_save = dir_pf
            cs_pf_save = cs_pf
            dir_components_save = dir_components
            cs_components_save = cs_components

        _save_returns(
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_directional_returns.parquet'),
            dir_pf_save,
        )
        _save_returns(
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_cross_sectional_returns.parquet'),
            cs_pf_save,
        )
        # Save gross-return and position-change series for post-hoc TC application
        _save_components(
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_directional_gross.parquet'),
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_directional_change.parquet'),
            dir_components_save,
        )
        _save_components(
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_cross_sectional_gross.parquet'),
            os.path.join(output_dir, 'returns',
                          f'individual_{asset_class}_{tag}_cross_sectional_change.parquet'),
            cs_components_save,
        )

        metrics_file = os.path.join(
            output_dir,
            f'individual_metrics_{asset_class}_{family}_h{horizon}_{feature_type}_{signal_combo}.csv',
        )
        # Skip the "global" portfolio row for cs_zscore combos. The per-country
        # forecasts for cs/all_features used within-region cs_zscore inputs, so
        # a cross-region aggregation would mix regions with different snap
        # times and recreate the lookahead the within-region cs is designed to
        # avoid.
        regions_for_combo = (
            [r for r in REGIONS_OUT if r != 'global']
            if signal_combo in CS_SIGNAL_COMBOS else REGIONS_OUT
        )

        rows = []
        for pm_name, series_by_region in (('directional', dir_pf),
                                           ('cross_sectional', cs_pf)):
            for region in regions_for_combo:
                s = series_by_region.get(region, pd.Series(dtype=float))
                m = _metrics_row(s)
                row = {
                    'family': family,
                    'feature_type': feature_type,
                    'signal_combo': signal_combo,
                    'horizon': horizon,
                    'portfolio_method': pm_name,
                    'region': region,
                    'asset_class': asset_class,
                    **m,
                }
                if family == 'penalized' and reg_method is not None:
                    row['reg_method'] = reg_method
                rows.append(row)
        _append_rows(metrics_file, rows)
        logging.info(f"Wrote aggregated metrics for {tag} ({len(shards)} shards)")


def main():
    p = argparse.ArgumentParser(description="Aggregate individual-mode country shards")
    p.add_argument('--asset-class', choices=['equity', 'bond'], required=True)
    p.add_argument('--output-dir', default='data/processed/individual_models')
    args = p.parse_args()

    hlp.setup_logging(f'aggregate_individual_{args.asset_class}.log')
    t0 = time.time()
    params = hlp.get_params()
    aggregate(args.asset_class, args.output_dir, params)
    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
