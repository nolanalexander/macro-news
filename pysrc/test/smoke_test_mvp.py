"""End-to-end smoke test for the pooled + individual MVP (penalized only).

Loads a small subset of the data, trains penalized regression in both pooled
and individual modes, builds both directional and cross-sectional portfolios,
and prints Sharpe ratios per region/global per portfolio type.
"""
import logging
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as hlp
from portfolios.cross_sectional import build_cross_sectional_portfolios
from portfolios.directional import build_directional_portfolios
from trainers.penalized_trainer import forecast_penalized


def load_asset_class_panel(
    asset_class: str, params: dict
) -> tuple:
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    gdelt_subdir = params['gdelt_subdir']
    gdelt_snapped = params['gdelt_snapped_subdir']

    gdelt_frames = []
    rets_frames = []
    countries_by_region: Dict[str, List[str]] = {}
    for region in ['americas', 'europe', 'apac']:
        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        gdelt_path = os.path.join(
            base_dir, data_dir, preprocessed_dir, gdelt_subdir, gdelt_snapped, gdelt_file
        )
        rets_file = f"{asset_class}_fut_returns_{region}.csv"
        rets_path = os.path.join(
            base_dir, data_dir, preprocessed_dir, params['trading_subdir'], rets_file
        )
        if not (os.path.exists(gdelt_path) and os.path.exists(rets_path)):
            logging.warning(f"Missing {gdelt_path} or {rets_path}; skipping {region}")
            continue
        g = hlp.load_gdelt_data(gdelt_path)
        r = hlp.load_returns_data(rets_path)
        gdelt_frames.append(g)
        rets_frames.append(r)
        countries_by_region[region] = sorted(r.columns.tolist())

    if not gdelt_frames:
        raise RuntimeError(f"No data loaded for {asset_class}")
    gdelt_df = pd.concat(gdelt_frames, axis=0)
    rets_df = pd.concat(rets_frames, axis=1)
    rets_df = rets_df.loc[:, ~rets_df.columns.duplicated()]
    return gdelt_df, rets_df, countries_by_region


def build_panel_df(
    gdelt_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    subnarratives: List[str],
    theme_to_sub: Dict[str, str],
    forecast_horizon: int = 1,
) -> tuple:
    g = gdelt_df.copy()
    g['Subnarrative'] = g['Theme'].map(theme_to_sub)
    g = g[g['Subnarrative'].isin(subnarratives)]
    if g.empty:
        raise RuntimeError("GDELT data has no rows for the requested subnarratives.")

    # Normalize GDELT datetime to date-only (snap close time -> trading day).
    g['Datetime'] = pd.to_datetime(g['Datetime']).dt.normalize()

    agg = hlp.aggregate_gdelt_volume_weighted(
        g, group_cols=['Datetime', 'Country', 'Subnarrative']
    )
    agg['polarity'] = hlp.compute_polarity(
        agg['Positive_Sentiment'], agg['Negative_Sentiment'],
        agg['Positive_Volume'], agg['Negative_Volume']
    )
    polarity = agg.set_index(['Datetime', 'Country', 'Subnarrative'])['polarity'].unstack('Subnarrative')
    polarity.columns = [f'polarity_{c}' for c in polarity.columns]

    # Build forward returns with matching index names (Datetime, Country).
    rets = rets_df.copy()
    rets.index = pd.to_datetime(rets.index).normalize()
    rets.index.name = 'Datetime'
    fwd_wide = (
        rets.rolling(window=forecast_horizon, min_periods=forecast_horizon)
        .sum()
        .shift(-forecast_horizon)
    )
    fwd = fwd_wide.stack()
    fwd.index.set_names(['Datetime', 'Country'], inplace=True)
    fwd = fwd.rename('Return')

    panel = polarity.join(fwd, how='inner').dropna(subset=['Return'])
    X_cols = [c for c in panel.columns if c.startswith('polarity_')]
    return panel, X_cols


def summarize(ret_series: pd.Series) -> Dict[str, float]:
    s = ret_series.dropna()
    if len(s) < 20:
        return {'sharpe': float('nan'), 'ann_ret': float('nan'), 'ann_vol': float('nan'), 'n': len(s)}
    mu, sigma = float(s.mean()), float(s.std())
    sharpe = np.sqrt(252) * mu / sigma if sigma > 0 else float('nan')
    return {
        'sharpe': sharpe,
        'ann_ret': 252 * mu,
        'ann_vol': np.sqrt(252) * sigma,
        'n': len(s),
    }


def main():
    hlp.setup_logging('smoke_test_mvp.log')
    t0 = time.time()
    params = hlp.get_params()

    asset_class = 'equity'
    forecast_horizon = 1
    reg_method = 'lasso'

    logging.info(f"Loading {asset_class} panels across all regions ...")
    gdelt_df, rets_df, countries_by_region = load_asset_class_panel(asset_class, params)

    tg_path = os.path.join(
        params['base_dir'], params['data_dir'], params['data_raw_dir'],
        params['gdelt_subdir'], 'theme_groupings.csv'
    )
    sub_path = os.path.join(
        params['base_dir'], params['data_dir'], params['data_raw_dir'],
        params['gdelt_subdir'], 'themes_to_include.csv'
    )
    theme_groupings = pd.read_csv(tg_path)
    subnarratives = pd.read_csv(sub_path)['Subnarrative'].tolist()
    theme_to_sub = dict(zip(theme_groupings['Theme'], theme_groupings['Subnarrative']))

    logging.info("Building panel dataframe ...")
    panel_df, X_cols = build_panel_df(
        gdelt_df, rets_df, subnarratives, theme_to_sub, forecast_horizon
    )
    logging.info(f"Panel shape: {panel_df.shape}, X_cols: {len(X_cols)}")
    logging.info(f"Panel date range: {panel_df.index.get_level_values(0).min()} "
                 f"to {panel_df.index.get_level_values(0).max()}")

    vol_df = rets_df.rolling(window=63, min_periods=20).std().shift(1)

    logging.info(f"\n[POOLED] Running penalized {reg_method} across all countries ...")
    pooled_forecasts = forecast_penalized(
        panel_df=panel_df,
        X_cols=X_cols,
        reg_method=reg_method,
        burn_in_days=1260,
        retrain_freq=63,
        forecast_horizon=forecast_horizon,
    )
    logging.info(f"Pooled forecasts shape: {pooled_forecasts.shape}")

    logging.info("[POOLED] Building directional portfolios ...")
    dir_pf = build_directional_portfolios(
        pooled_forecasts, rets_df, vol_df, countries_by_region,
    )
    for name, s in dir_pf.items():
        m = summarize(s)
        logging.info(f"  POOLED directional {name}: Sharpe={m['sharpe']:.3f} "
                     f"(ann_ret={m['ann_ret']:.4f}, n={m['n']})")

    logging.info("[POOLED] Building cross-sectional portfolios ...")
    cs_pf = build_cross_sectional_portfolios(
        pooled_forecasts, rets_df, vol_df, countries_by_region,
    )
    for name, s in cs_pf.items():
        m = summarize(s)
        logging.info(f"  POOLED cross-sec {name}: Sharpe={m['sharpe']:.3f} "
                     f"(ann_ret={m['ann_ret']:.4f}, n={m['n']})")

    logging.info(f"\n[INDIVIDUAL] Running penalized {reg_method} per country ...")
    per_country_forecasts: list = []
    countries = sorted(panel_df.index.get_level_values('Country').unique())
    for c in countries:
        sub = panel_df.loc[panel_df.index.get_level_values('Country') == c]
        if len(sub) < 1300:
            logging.info(f"  Skipping {c}: only {len(sub)} rows")
            continue
        f = forecast_penalized(
            panel_df=sub,
            X_cols=X_cols,
            reg_method=reg_method,
            burn_in_days=1260,
            retrain_freq=63,
            forecast_horizon=forecast_horizon,
        )
        per_country_forecasts.append(f)
    indiv_forecasts = pd.concat(per_country_forecasts, axis=0).sort_index()
    if indiv_forecasts.index.names != ['Datetime', 'Country']:
        indiv_forecasts.index = indiv_forecasts.index.set_names(['Datetime', 'Country'])
    logging.info(f"Individual forecasts shape: {indiv_forecasts.shape}")

    logging.info("[INDIVIDUAL] Building directional portfolios ...")
    dir_pf_i = build_directional_portfolios(
        indiv_forecasts, rets_df, vol_df, countries_by_region,
    )
    for name, s in dir_pf_i.items():
        m = summarize(s)
        logging.info(f"  INDIV directional {name}: Sharpe={m['sharpe']:.3f} "
                     f"(ann_ret={m['ann_ret']:.4f}, n={m['n']})")

    logging.info("[INDIVIDUAL] Building cross-sectional portfolios ...")
    cs_pf_i = build_cross_sectional_portfolios(
        indiv_forecasts, rets_df, vol_df, countries_by_region,
    )
    for name, s in cs_pf_i.items():
        m = summarize(s)
        logging.info(f"  INDIV cross-sec {name}: Sharpe={m['sharpe']:.3f} "
                     f"(ann_ret={m['ann_ret']:.4f}, n={m['n']})")

    hlp.print_completed_time(t0)


if __name__ == "__main__":
    main()
