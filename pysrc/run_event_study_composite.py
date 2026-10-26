"""Composite time-varying-theme trigger strategy for the event study.

Addresses the referee comment that our event study uses fixed subnarratives.
Here each country gets a per-country, time-varying composite sentiment:

    composite_{c,t} = sum_k w_{c,k,tau} * polarity_{c,t,k}

where the weights w_{c,k,tau} are refit at each retrain boundary tau on the
training window up to tau. The composite is then z-scored and used as the
event-study trigger signal, just like a single-theme signal.

Weight-fitting choice: at each retrain tau we fit a per-country ridge
regression of the forward one-day return on the subnarrative polarity vector
over the full training window up to tau, then use the fitted coefficients as
the weights. This is intentionally the simplest weighting choice that still
updates with the data; richer choices are left to future work.

Run:
    uv run python pysrc/run_event_study_composite.py \
        --asset-class equity --region europe --holding-days 5

Outputs a one-row-per-country metrics CSV at
    data/processed/event_study_composite/metrics_<asset>_<region>_h<h>.csv
"""
import argparse
import logging
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp
from run_event_study import load_region_data, compute_features_for_agg_theme
from run_panel_regression import prepare_panel_data
from trainers.data_loader import load_theme_metadata


def composite_signal(polarity_wide: pd.DataFrame,
                      rets_series: pd.Series,
                      burn_in_days: int = 756,
                      retrain_freq: int = 63) -> pd.Series:
    """Build the per-country composite sentiment series for one country.

    polarity_wide: DataFrame indexed by Datetime, columns are per-subnarrative
        polarity for the one country.
    rets_series: Series of daily returns for the same country, same index.

    Returns a Series of composite sentiment aligned to polarity_wide's index,
    with values for t >= burn_in_days (earlier dates are NaN).
    """
    dates = polarity_wide.index.sort_values()
    X_full = polarity_wide.loc[dates].astype(float).ffill().fillna(0.0).values
    y_full = rets_series.reindex(dates).astype(float).shift(-1).fillna(0.0).values
    composite = pd.Series(np.nan, index=dates, name='composite')

    train_end_idx = burn_in_days
    while train_end_idx < len(dates):
        test_end_idx = min(train_end_idx + retrain_freq, len(dates))
        Xtr = X_full[:train_end_idx]
        ytr = y_full[:train_end_idx]
        model = Ridge(alpha=1.0, fit_intercept=False)
        try:
            model.fit(Xtr, ytr)
            w = model.coef_
        except Exception:
            w = np.zeros(X_full.shape[1])
        X_test = X_full[train_end_idx:test_end_idx]
        composite.iloc[train_end_idx:test_end_idx] = X_test @ w
        train_end_idx = test_end_idx

    return composite


def event_study_composite(asset_class: str, region: str,
                           params: dict,
                           holding_days: int = 5,
                           threshold: float = 2.0,
                           burn_in_days: int = 756,
                           retrain_freq: int = 63,
                           z_window: int = 63) -> pd.DataFrame:
    """Run the composite-signal event study and return per-country metrics."""
    gdelt_df, rets_df, is_holiday_df = load_region_data(
        asset_class, region, params, use_theme_data=True,
    )
    theme_groupings, subnarratives = load_theme_metadata(params)
    gdelt_df = gdelt_df.copy()
    theme_to_sub = dict(zip(theme_groupings['Theme'], theme_groupings['Subnarrative']))
    gdelt_df['Subnarrative'] = gdelt_df['Theme'].map(theme_to_sub)
    gdelt_df = gdelt_df[gdelt_df['Subnarrative'].isin(subnarratives)]
    gdelt_agg = hlp.aggregate_gdelt_volume_weighted(
        gdelt_df, group_cols=['Datetime', 'Country', 'Subnarrative'],
    )
    gdelt_agg['polarity'] = hlp.compute_polarity(
        gdelt_agg['Positive_Sentiment'], gdelt_agg['Negative_Sentiment'],
        gdelt_agg['Positive_Volume'], gdelt_agg['Negative_Volume'],
    )
    rets_df.index = pd.to_datetime(rets_df.index).normalize()

    rows = []
    for country in rets_df.columns:
        sub = gdelt_agg[gdelt_agg['Country'] == country]
        if len(sub) == 0:
            continue
        polarity_wide = (
            sub.set_index(['Datetime', 'Subnarrative'])['polarity']
            .unstack('Subnarrative')
            .sort_index()
        )
        polarity_wide.index = pd.to_datetime(polarity_wide.index).normalize()
        rets_c = rets_df[country].reindex(polarity_wide.index).astype(float)

        composite = composite_signal(polarity_wide, rets_c,
                                      burn_in_days=burn_in_days,
                                      retrain_freq=retrain_freq)
        # Rolling z-score of composite
        comp_mean = composite.rolling(z_window, min_periods=z_window).mean().shift(1)
        comp_std = composite.rolling(z_window, min_periods=z_window).std().shift(1)
        comp_z = (composite - comp_mean) / comp_std.replace(0, np.nan)

        # Trigger: comp_z > threshold → long for holding_days
        pos = pd.Series(0.0, index=composite.index)
        hold_counter = 0
        for i, (d, z) in enumerate(comp_z.items()):
            if hold_counter > 0:
                pos.iloc[i] = pos.iloc[i - 1] if i > 0 else 0.0
                hold_counter -= 1
            elif pd.notna(z) and z > threshold:
                pos.iloc[i] = 1.0
                hold_counter = holding_days - 1
            elif pd.notna(z) and z < -threshold:
                pos.iloc[i] = -1.0
                hold_counter = holding_days - 1
        # Simple strategy: realize position * next-day return
        strat_ret = (pos.shift(1) * rets_c).dropna()
        n = len(strat_ret)
        if n < 100:
            continue
        mu = float(strat_ret.mean())
        sigma = float(strat_ret.std())
        sharpe = np.sqrt(252) * mu / sigma if sigma > 0 else float('nan')
        tstat = sharpe * np.sqrt(n / 252.0) if not np.isnan(sharpe) else float('nan')
        rows.append({
            'country': country,
            'asset_class': asset_class,
            'region': region,
            'sharpe': sharpe,
            't_stat': tstat,
            'ann_ret': 252 * mu,
            'ann_vol': np.sqrt(252) * sigma,
            'n_days': n,
            'n_long_days': int((pos > 0).sum()),
            'n_short_days': int((pos < 0).sum()),
        })

    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="Composite event study with time-varying theme weights")
    p.add_argument('--asset-class', choices=['equity', 'bond'], required=True)
    p.add_argument('--region', choices=['americas', 'europe', 'apac', 'global'], required=True)
    p.add_argument('--holding-days', type=int, default=5)
    p.add_argument('--output-dir', default='data/processed/event_study_composite')
    args = p.parse_args()

    hlp.setup_logging(f'event_study_composite_{args.asset_class}_{args.region}.log')
    t0 = time.time()
    params = hlp.get_params()
    out_df = event_study_composite(
        args.asset_class, args.region, params,
        holding_days=args.holding_days,
    )
    hlp.mkdir(args.output_dir)
    out_path = os.path.join(args.output_dir,
                             f'metrics_{args.asset_class}_{args.region}_h{args.holding_days}.csv')
    out_df.to_csv(out_path, index=False)
    logging.info(f'Wrote {out_path}  ({len(out_df)} countries)')
    if len(out_df):
        logging.info(f'  Max Sharpe: {out_df.sharpe.max():.3f} ({out_df.loc[out_df.sharpe.idxmax(), "country"]})')
        logging.info(f'  Mean Sharpe: {out_df.sharpe.mean():.3f}')
    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
