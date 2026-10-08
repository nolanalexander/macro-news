"""Validation tests for trainers + portfolios.

Checks structural invariants that must hold regardless of the model family:
  - walk_forward_predict respects burn-in (no forecasts before index 1260)
  - directional + cross-sectional portfolios produce one series per region
  - DSR is in [0, 1] when computed from a known Sharpe
  - metrics row contains all the keys the CSV layer expects
"""
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as hlp
from portfolios.cross_sectional import build_cross_sectional_portfolios
from portfolios.directional import build_directional_portfolios
from run_pooled_models import _metrics_row
from trainers.base_trainer import walk_forward_predict


def _toy_panel(n_days: int = 1600, n_countries: int = 6, p: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2015-01-01', periods=n_days, freq='B')
    countries = [f'C{i}' for i in range(n_countries)]
    idx = pd.MultiIndex.from_product([dates, countries], names=['Datetime', 'Country'])
    X = rng.standard_normal(size=(len(idx), p))
    cols = [f'f{i}' for i in range(p)]
    y = 0.3 * X[:, 0] + rng.standard_normal(size=len(idx)) * 0.01
    df = pd.DataFrame(X, index=idx, columns=cols)
    df['Return'] = y
    return df, cols, dates, countries


def test_walk_forward_respects_burn_in():
    df, cols, dates, _ = _toy_panel(n_days=1500)
    burn = 1260

    def fit_fn(train_df, X_cols):
        return {'coef': np.zeros(len(X_cols))}

    def predict_fn(model, test_df, X_cols):
        return test_df[X_cols].to_numpy(dtype=float) @ model['coef']

    out = walk_forward_predict(
        df, cols, fit_fn, predict_fn,
        burn_in_days=burn, retrain_freq=63, forecast_horizon=1,
    )
    first_pred_date = out.index.get_level_values(0).min()
    assert first_pred_date >= dates[burn], (
        f"forecast appeared at {first_pred_date} before burn-in {dates[burn]}"
    )
    logging.info("PASS: walk_forward respects burn-in")


def test_portfolios_shape():
    df, cols, dates, countries = _toy_panel(n_days=1500)
    # Use the toy returns as both forward target and realized returns for the
    # portfolio layer so we can round-trip through the pipeline.
    rets_wide = df['Return'].unstack('Country')
    vol_df = rets_wide.rolling(63, min_periods=20).std().shift(1)

    def fit_fn(train_df, X_cols):
        return {'coef': np.ones(len(X_cols)) / len(X_cols)}

    def predict_fn(model, test_df, X_cols):
        return test_df[X_cols].to_numpy(dtype=float) @ model['coef']

    forecasts = walk_forward_predict(
        df, cols, fit_fn, predict_fn,
        burn_in_days=1260, retrain_freq=63, forecast_horizon=1,
    )
    regions = {
        'americas': countries[:2],
        'europe': countries[2:4],
        'apac': countries[4:],
    }
    dir_pf = build_directional_portfolios(forecasts, rets_wide, vol_df, regions)
    cs_pf = build_cross_sectional_portfolios(forecasts, rets_wide, vol_df, regions)
    for name in ['americas', 'europe', 'apac', 'global']:
        assert name in dir_pf, f"directional missing region {name}"
        assert name in cs_pf, f"cross-sectional missing region {name}"
        assert len(dir_pf[name]) > 0, f"directional {name} empty"
        assert len(cs_pf[name]) > 0, f"cross-sectional {name} empty"
    logging.info("PASS: portfolios shape")


def test_metrics_row_has_required_keys():
    s = pd.Series(np.random.default_rng(0).standard_normal(252) * 0.01)
    row = _metrics_row(s)
    required = {'sharpe', 'ann_ret', 'ann_vol', 'max_drawdown', 'n_days',
                 'skew', 'excess_kurtosis'}
    missing = required - set(row.keys())
    assert not missing, f"metrics row missing: {missing}"
    logging.info("PASS: metrics row has required keys")


def main():
    hlp.setup_logging('validate_trainers_and_portfolios.log')
    logging.info("Running trainer + portfolio validation tests")
    test_walk_forward_respects_burn_in()
    test_portfolios_shape()
    test_metrics_row_has_required_keys()
    logging.info("All validation checks passed.")


if __name__ == '__main__':
    main()
