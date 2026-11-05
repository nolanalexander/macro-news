"""Per-country Freire-style +/-1 timer backtest on individual-mode forecasts.

For each (asset_class, family, feature_type, signal_combo, horizon, reg_method)
leaf, loads the per-country forecast parquets written by run_individual_models,
constructs a +/-1 timer strategy for each country independently (position =
sign of forecast, no inverse-vol scaling), and computes a per-country Sharpe
ratio. Reports best / mean / median across countries per leaf.

This matches the portfolio-construction choice in
Freire et al. (2025, Global News Networks and Return Predictability):
    "If the forecast is positive (negative) we take a position of +1 (-1)
     during the next day t+1 and multiply this position with the realized
     return on day t+1. ... positions are restricted to -1 and +1."

The Freire US local-sentiment Sharpe of 1.11 is the US-ALONE strategy under
this construction. Our existing aggregate_individual.py combines countries
into regional portfolios with inverse-vol scaling, which is not directly
comparable. This script closes that gap.

Run:
    uv run python pysrc/per_country_freire_backtest.py --asset-class equity
    uv run python pysrc/per_country_freire_backtest.py --asset-class bond
"""
import argparse
import glob
import logging
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp
from run_pooled_models import TRANSACTION_COST_BPS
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


def _annualized_sharpe(ret_srs: pd.Series) -> float:
    """Sharpe ratio for a daily return series. Returns NaN if under 20 obs or sigma==0."""
    s = ret_srs.dropna()
    if len(s) < 20:
        return float('nan')
    mu, sigma = float(s.mean()), float(s.std())
    if sigma == 0:
        return float('nan')
    return float(np.sqrt(252) * mu / sigma)


def _country_timer_strategy(forecasts: pd.Series, returns: pd.Series,
                             transaction_cost_bps: float) -> pd.Series:
    """Freire-style +/-1 timer backtest for one country.

    position(t) = sign(forecast(t)), applied to return(t+1).
    transaction cost: |pos(t) - pos(t-1)| * tc_bps / 10000 charged at t.

    Returns a daily net-return series indexed by realization date.
    """
    pos = np.sign(forecasts).fillna(0.0)
    # Shift position forward: forecast at t decides the position held during t+1,
    # which earns return(t+1). Aligning by realization date, pos_lagged.loc[t]
    # is the position held on day t and pays return.loc[t].
    pos_lagged = pos.shift(1)
    gross = pos_lagged * returns
    tc = pos_lagged.diff().abs() * (transaction_cost_bps / 10000.0)
    net = gross - tc
    return net.dropna()


def _group_shards_by_leaf(forecasts_dir: str, asset_class: str
                           ) -> Dict[Tuple, List[Tuple[str, str]]]:
    """Group per-country forecast parquets by (family, ft, combo, h, reg_method)."""
    groups: Dict[Tuple, List[Tuple[str, str]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(forecasts_dir, 'individual_*_forecasts.parquet'))):
        name = os.path.basename(path)
        m = FORECAST_RE.match(name)
        if not m or m.group('asset_class') != asset_class:
            continue
        key = (
            m.group('family'),
            m.group('feature_type'),
            m.group('signal_combo'),
            int(m.group('horizon')),
            m.group('reg_method'),
        )
        groups[key].append((m.group('country'), path))
    return groups


def per_country_backtest(asset_class: str, output_dir: str, params: dict,
                          transaction_cost_bps: float = TRANSACTION_COST_BPS,
                          end_date: Optional[str] = None):
    forecasts_dir = os.path.join(output_dir, 'forecasts')
    if not os.path.isdir(forecasts_dir):
        logging.warning(f"No forecasts dir at {forecasts_dir}, nothing to do")
        return

    _, rets_df, _, _ = load_asset_class_data(asset_class, params)
    if end_date is not None:
        cutoff = pd.Timestamp(end_date)
        rets_df = rets_df.loc[rets_df.index <= cutoff]
        logging.info(f"Truncating OOS to end_date={end_date}; rets_df now spans "
                     f"{rets_df.index.min().date()} to {rets_df.index.max().date()}")

    groups = _group_shards_by_leaf(forecasts_dir, asset_class)
    logging.info(f"Found {len(groups)} leaves for {asset_class}")

    leaf_rows = []
    country_rows = []
    for key, shards in groups.items():
        family, feature_type, signal_combo, horizon, reg_method = key
        tag_parts = [family, feature_type, signal_combo, str(horizon)]
        if reg_method:
            tag_parts.append(reg_method)
        tag = '_'.join(tag_parts)

        country_sharpes = []
        for country, path in shards:
            try:
                df = pd.read_parquet(path)
            except Exception as e:
                logging.warning(f"Skip {path}: {e}")
                continue
            if 'Country' in (df.index.names or []):
                try:
                    df_c = df.xs(country, level='Country')
                except KeyError:
                    continue
            else:
                df_c = df
            fcst = df_c['prediction'] if 'prediction' in df_c.columns else df_c.iloc[:, 0]
            fcst = fcst[~fcst.index.duplicated(keep='last')]
            if country not in rets_df.columns:
                continue
            rets_c = rets_df[country]
            idx = fcst.index.intersection(rets_c.index)
            if len(idx) < 20:
                continue
            fcst = fcst.loc[idx].sort_index()
            rets_c = rets_c.loc[idx].sort_index()
            strat = _country_timer_strategy(fcst, rets_c, transaction_cost_bps)
            sr = _annualized_sharpe(strat)
            country_sharpes.append({
                'country': country,
                'sharpe': sr,
                'n_days': int(len(strat)),
                'n_nonzero_pos': int((strat != 0).sum()),
            })
            country_rows.append({
                'asset_class': asset_class,
                'family': family,
                'feature_type': feature_type,
                'signal_combo': signal_combo,
                'horizon': horizon,
                'reg_method': reg_method or '',
                'country': country,
                'sharpe': sr,
                'n_days': int(len(strat)),
            })

        if not country_sharpes:
            continue
        pc_df = pd.DataFrame(country_sharpes)
        valid = pc_df['sharpe'].dropna()
        if len(valid) == 0:
            continue
        best_idx = valid.idxmax()
        leaf_rows.append({
            'asset_class': asset_class,
            'family': family,
            'feature_type': feature_type,
            'signal_combo': signal_combo,
            'horizon': horizon,
            'reg_method': reg_method or '',
            'n_countries_valid': int(len(valid)),
            'best_country': pc_df.loc[best_idx, 'country'],
            'best_country_sharpe': float(valid.max()),
            'mean_country_sharpe': float(valid.mean()),
            'median_country_sharpe': float(valid.median()),
            'min_country_sharpe': float(valid.min()),
        })

    summary_df = pd.DataFrame(leaf_rows).sort_values('best_country_sharpe',
                                                      ascending=False, na_position='last')
    detail_df = pd.DataFrame(country_rows)
    suffix = f'_until_{end_date}' if end_date is not None else ''
    out_summary = os.path.join(output_dir, f'per_country_freire_summary_{asset_class}{suffix}.csv')
    out_detail = os.path.join(output_dir, f'per_country_freire_detail_{asset_class}{suffix}.csv')
    summary_df.to_csv(out_summary, index=False)
    detail_df.to_csv(out_detail, index=False)
    logging.info(f"Wrote {out_summary} ({len(summary_df)} leaves)")
    logging.info(f"Wrote {out_detail} ({len(detail_df)} country rows)")

    if not summary_df.empty:
        top = summary_df.head(10)
        logging.info(f"Top 10 leaves by best-country Sharpe ({asset_class}):")
        for _, r in top.iterrows():
            logging.info(
                f"  best_country={r['best_country']:>14s}  SR={r['best_country_sharpe']:+.3f}  "
                f"mean={r['mean_country_sharpe']:+.3f}  median={r['median_country_sharpe']:+.3f}  "
                f"tag={r['family']}_{r['feature_type']}_{r['signal_combo']}_h{int(r['horizon'])}"
                f"{'_'+r['reg_method'] if r['reg_method'] else ''}"
            )


def main():
    p = argparse.ArgumentParser(description="Freire-style per-country +/-1 timer backtest")
    p.add_argument('--asset-class', choices=['equity', 'bond'], required=True)
    p.add_argument('--output-dir', default='data/processed/individual_models')
    p.add_argument('--transaction-cost-bps', type=float, default=TRANSACTION_COST_BPS)
    p.add_argument('--end-date', default=None,
                   help='Truncate OOS to this YYYY-MM-DD (inclusive). '
                        'Used to compare against Freire sample ending Dec 2023.')
    args = p.parse_args()

    suffix = f'_until_{args.end_date}' if args.end_date else ''
    hlp.setup_logging(f'per_country_freire_{args.asset_class}{suffix}.log')
    t0 = time.time()
    params = hlp.get_params()
    per_country_backtest(args.asset_class, args.output_dir, params,
                         transaction_cost_bps=args.transaction_cost_bps,
                         end_date=args.end_date)
    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
