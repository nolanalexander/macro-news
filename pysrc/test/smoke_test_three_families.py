"""Smoke test all three model families on the pooled equity panel.

Pooled, baseline features, horizon=1, directional portfolios only. Confirms
that penalized (lasso + FE/RE), GBT, and RF all run end-to-end and produce
sensible Sharpe magnitudes.
"""
import logging
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import helpers as hlp
from portfolios.directional import build_directional_portfolios
from trainers.gbt_trainer import forecast_gbt
from trainers.penalized_trainer import forecast_penalized
from trainers.rf_trainer import forecast_rf
from smoke_test_mvp import build_panel_df, load_asset_class_panel, summarize

import pandas as pd


def main():
    hlp.setup_logging('smoke_test_three_families.log')
    t0 = time.time()
    params = hlp.get_params()

    asset_class = 'equity'
    forecast_horizon = 1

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

    panel_df, X_cols = build_panel_df(
        gdelt_df, rets_df, subnarratives, theme_to_sub, forecast_horizon
    )
    vol_df = rets_df.rolling(window=63, min_periods=20).std().shift(1)

    runs = [
        ('penalized_lasso_none',   lambda: forecast_penalized(panel_df, X_cols, 'lasso', 'none')),
        ('penalized_lasso_fixed',  lambda: forecast_penalized(panel_df, X_cols, 'lasso', 'fixed')),
        ('penalized_lasso_random', lambda: forecast_penalized(panel_df, X_cols, 'lasso', 'random')),
        ('gbt',                    lambda: forecast_gbt(panel_df, X_cols)),
        ('rf',                     lambda: forecast_rf(panel_df, X_cols)),
    ]

    for name, fn in runs:
        t_s = time.time()
        logging.info(f"--- Running {name} ---")
        forecasts = fn()
        logging.info(f"[{name}] forecasts shape: {forecasts.shape} "
                     f"(took {time.time()-t_s:.1f}s)")
        pf = build_directional_portfolios(forecasts, rets_df, vol_df, countries_by_region)
        for region, s in pf.items():
            m = summarize(s)
            logging.info(f"  [{name}] directional {region}: Sharpe={m['sharpe']:.3f}")

    hlp.print_completed_time(t0)


if __name__ == "__main__":
    main()
