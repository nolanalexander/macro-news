"""Random Forest regressor trainer, Freire (2025) hyperparameter grid.

Hyperparameters tuned on a time-series inner CV (minimizing validation MSE),
mirroring Freire's footnote 10:
  - feature-subset fraction per tree  (max_features)
  - subagging fraction (max_samples)
  - number of trees (n_estimators)
  - max leaves per tree (max_leaf_nodes)
"""
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainers.base_trainer import walk_forward_predict


FREIRE_GRID = [
    {'max_features': 0.3, 'max_samples': 0.6, 'n_estimators': 300, 'max_leaf_nodes': 32},
    {'max_features': 0.5, 'max_samples': 0.6, 'n_estimators': 300, 'max_leaf_nodes': 64},
    {'max_features': 0.3, 'max_samples': 0.8, 'n_estimators': 500, 'max_leaf_nodes': 64},
]


def _cv_select_rf(
    X: np.ndarray,
    y: np.ndarray,
    param_grid: Optional[List[dict]] = None,
    n_splits: int = 3,
) -> dict:
    if param_grid is None:
        param_grid = FREIRE_GRID
    n = len(X)
    if n < n_splits * 50:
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
            m = RandomForestRegressor(
                **params,
                bootstrap=True,
                n_jobs=-1,
                random_state=0,
            )
            m.fit(Xtr, ytr)
            pred = m.predict(Xva)
            losses.append(float(np.mean((yva - pred) ** 2)))
        mean_loss = float(np.mean(losses))
        if mean_loss < best[0]:
            best = (mean_loss, params)
    return best[1]


def make_rf_fit_predict():
    state: dict = {}

    def fit_fn(train_df: pd.DataFrame, X_cols: List[str]):
        X = train_df[X_cols].to_numpy(dtype=float)
        y = train_df['Return'].to_numpy(dtype=float)
        if len(X) < 100:
            return None
        params = _cv_select_rf(X, y)
        model = RandomForestRegressor(
            **params,
            bootstrap=True,
            n_jobs=1,
            random_state=0,
        )
        model.fit(X, y)
        state['params'] = params
        return model

    def predict_fn(model, test_df: pd.DataFrame, X_cols: List[str]):
        X = test_df[X_cols].to_numpy(dtype=float)
        return model.predict(X)

    return fit_fn, predict_fn


def forecast_rf(
    panel_df: pd.DataFrame,
    X_cols: List[str],
    burn_in_days: int = 504,
    retrain_freq: int = 63,
    forecast_horizon: int = 1,
) -> pd.DataFrame:
    fit_fn, predict_fn = make_rf_fit_predict()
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
