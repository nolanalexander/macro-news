"""Cumulative Abnormal Returns around event-study trigger dates.

For the top-performing event-study configuration in each asset class, this
script identifies the trigger dates (days when the position opens from zero to
non-zero), extracts the per-country raw return series in a window around each
trigger, and reports the average CAR path across all triggered events.

CAR is computed as the equal-weighted mean across (event, country) pairs of
raw returns in the window $[-k, +k]$ trading days around $t^\star$, then
cumulated. We also report the aggregated event volume per day in the window
for context.

The reviewer asked for this traditional event-study output alongside the
trading-strategy Sharpe metric that our paper's main results use.
"""
import argparse
import logging
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp


def load_positions(positions_dir: str, feature: str, window: int, strategy: str,
                    asset: str, region: str) -> pd.DataFrame:
    """Load the positions time-series for one event-study configuration."""
    path = os.path.join(
        positions_dir,
        f'positions_{feature}_window{window}_zthresh2_{strategy}_{asset}_{region}.csv',
    )
    df = pd.read_csv(path, parse_dates=['date'])
    return df


def find_trigger_dates(positions_df: pd.DataFrame) -> List[Tuple[pd.Timestamp, str, str, float]]:
    """Return the list of (trigger_date, theme, country, trigger_sign).

    A trigger is a date where the position transitions from zero (or absent)
    to non-zero for a (theme, country) pair.
    """
    triggers = []
    for (theme, country), g in positions_df.groupby(['theme', 'country']):
        g = g.sort_values('date')
        pos = g['position'].to_numpy()
        prev = np.concatenate([[0.0], pos[:-1]])
        is_new = (prev == 0) & (pos != 0)
        for idx in np.where(is_new)[0]:
            d = g['date'].iloc[idx]
            triggers.append((d, theme, country, float(pos[idx])))
    return triggers


def compute_car(
    triggers: List[Tuple[pd.Timestamp, str, str, float]],
    rets_df: pd.DataFrame,
    window_days: int = 10,
) -> pd.DataFrame:
    """Return a DataFrame with the CAR path averaged across events.

    rets_df is a wide DataFrame indexed by date, columns = countries.
    Returns are flipped by trigger_sign so that a positive CAR indicates the
    strategy's intended direction was correct on average.
    """
    rets_df.index = pd.to_datetime(rets_df.index).normalize()
    event_rets = []  # list of per-event return paths
    for d, theme, country, sign in triggers:
        if country not in rets_df.columns:
            continue
        d = pd.Timestamp(d).normalize()
        all_dates = rets_df.index
        if d not in all_dates:
            # Snap to the next trading day
            later = all_dates[all_dates >= d]
            if len(later) == 0:
                continue
            d = later[0]
        center_idx = all_dates.get_loc(d)
        lo = center_idx - window_days
        hi = center_idx + window_days + 1
        if lo < 0 or hi > len(all_dates):
            continue
        path = rets_df.iloc[lo:hi][country].to_numpy()
        if np.isnan(path).any():
            continue
        # Flip by trigger sign so a correct-direction move shows positive CAR
        path = sign * path
        event_rets.append(path)

    if not event_rets:
        return pd.DataFrame()
    arr = np.vstack(event_rets)
    n_events = arr.shape[0]
    rel_days = np.arange(-window_days, window_days + 1)
    mean_ret = arr.mean(axis=0)
    sem = arr.std(axis=0, ddof=1) / np.sqrt(max(1, n_events))
    car = np.cumsum(mean_ret)
    car_sem = np.sqrt(np.cumsum(sem ** 2))
    return pd.DataFrame({
        'rel_day': rel_days,
        'n_events': n_events,
        'mean_ret': mean_ret,
        'ret_sem': sem,
        'car': car,
        'car_sem': car_sem,
    })


def run_one(asset: str, region: str, feature: str, window: int, strategy: str,
             params: dict, window_days: int = 10) -> pd.DataFrame:
    """Run CAR for one event-study configuration and return the summary DataFrame."""
    event_dir = os.path.join(
        params['base_dir'], params['data_dir'], params['data_processed_dir'],
        'event_study', f'{asset}_{region}', 'positions',
    )
    positions_df = load_positions(event_dir, feature, window, strategy, asset, region)
    triggers = find_trigger_dates(positions_df)
    logging.info(f'  {asset} {region} {feature} w{window} {strategy}: {len(triggers)} triggers')

    rets_path = os.path.join(
        params['base_dir'], params['data_dir'], params['data_preprocessed_dir'],
        params['trading_subdir'], f'{asset}_fut_returns_{region}.csv',
    )
    rets_df = pd.read_csv(rets_path, index_col=0, parse_dates=True)
    car = compute_car(triggers, rets_df, window_days=window_days)
    return car


def main():
    p = argparse.ArgumentParser(description='CAR around event-study triggers')
    p.add_argument('--window-days', type=int, default=10)
    p.add_argument('--output-dir', default='latex/macro_news/tables')
    args = p.parse_args()

    hlp.setup_logging('compute_car.log')
    t0 = time.time()
    params = hlp.get_params()

    # Headline configs. These match the paper's top event-study entries.
    headline = [
        ('equity', 'europe', 'polarity', 63, 'short_long'),  # 2.10 Sharpe leader
        ('equity', 'europe', 'polarity', 63, 'long'),         # 1.36 Sharpe
        ('bond', 'europe', 'polarity', 252, 'short'),         # 1.81 Sharpe leader
        ('bond', 'apac', 'polarity', 63, 'long'),             # 1.38 Sharpe
    ]

    all_rows = []
    for asset, region, feature, window, strategy in headline:
        logging.info(f'Processing {asset} {region} {feature} w{window} {strategy}')
        car = run_one(asset, region, feature, window, strategy, params,
                       window_days=args.window_days)
        if car.empty:
            logging.warning(f'  no triggers / rows for {asset} {region}')
            continue
        car['config'] = f'{asset}_{region}_{feature}_w{window}_{strategy}'
        all_rows.append(car)

    if not all_rows:
        logging.warning('No CAR rows computed')
        return

    out = pd.concat(all_rows, axis=0, ignore_index=True)
    out_path = os.path.join(params['base_dir'], args.output_dir, 'event_study_car.csv')
    out.to_csv(out_path, index=False)
    logging.info(f'Wrote {out_path}  ({len(out)} rows across {out.config.nunique()} configs)')
    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
