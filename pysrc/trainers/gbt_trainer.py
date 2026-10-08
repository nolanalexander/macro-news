"""Gradient boosted tree regressor (XGBoost) trainer.

Mirrors Zhang (2025)'s architecture: next-day return target, XGBoost regressor,
inner time-series CV for key hyperparameters. The signal is taken as the sign
of the predicted return at portfolio-construction time.
"""
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainers.base_trainer import walk_forward_predict

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


def _cv_select_xgb(
    X: np.ndarray,
    y: np.ndarray,
    param_grid: Optional[List[dict]] = None,
    n_splits: int = 3,
) -> dict:
    if param_grid is None:
        param_grid = [
            {'max_depth': 3, 'learning_rate': 0.05, 'n_estimators': 200},
            {'max_depth': 4, 'learning_rate': 0.05, 'n_estimators': 300},
            {'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100},
        ]
    n = len(X)
    if n < n_splits * 50 or XGBRegressor is None:
        return param_grid[0]
    fold_size = n // (n_splits + 1)
    best = (np.inf, param_grid[0])
    for params in param_grid:
        losses = []
        for k in range(1, n_splits + 1):
            tr_end = fold_size * k
            va_end = fold_size * (k + 1)
            Xtr, ytr = X[:tr_end], y[:tr_end]
            Xva, yva = X[tr_end:va_end], y[tr_end:va_end]
            m = XGBRegressor(
                **params,
                subsample=0.8,
                colsample_bytree=0.8,
                objective='reg:squarederror',
                tree_method='hist',
                n_jobs=1,
                verbosity=0,
            )
            m.fit(Xtr, ytr)
            pred = m.predict(Xva)
            losses.append(float(np.mean((yva - pred) ** 2)))
        mean_loss = float(np.mean(losses))
        if mean_loss < best[0]:
            best = (mean_loss, params)
    return best[1]


def make_gbt_fit_predict():
    if XGBRegressor is None:
        raise ImportError("xgboost is required for the GBT trainer")

    state: dict = {}

    def fit_fn(train_df: pd.DataFrame, X_cols: List[str]):
        X = train_df[X_cols].to_numpy(dtype=float)
        y = train_df['Return'].to_numpy(dtype=float)
        if len(X) < 100:
            return None
        params = _cv_select_xgb(X, y)
        model = XGBRegressor(
            **params,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=1,
            verbosity=0,
        )
        model.fit(X, y)
        state['params'] = params
        return model

    def predict_fn(model, test_df: pd.DataFrame, X_cols: List[str]):
        X = test_df[X_cols].to_numpy(dtype=float)
        return model.predict(X)

    return fit_fn, predict_fn


def forecast_gbt(
    panel_df: pd.DataFrame,
    X_cols: List[str],
    burn_in_days: int = 1260,
    retrain_freq: int = 63,
    forecast_horizon: int = 1,
) -> pd.DataFrame:
    fit_fn, predict_fn = make_gbt_fit_predict()
    return walk_forward_predict(
        panel_df=panel_df,
        X_cols=X_cols,
        fit_fn=fit_fn,
        predict_fn=predict_fn,
        burn_in_days=burn_in_days,
        retrain_freq=retrain_freq,
        forecast_horizon=forecast_horizon,
        expanding_window=True,
    )
