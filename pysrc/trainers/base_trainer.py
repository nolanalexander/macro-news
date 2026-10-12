import logging
from typing import Callable, List

import numpy as np
import pandas as pd


def walk_forward_predict(
    panel_df: pd.DataFrame,
    X_cols: List[str],
    fit_fn: Callable[[pd.DataFrame, List[str]], object],
    predict_fn: Callable[[object, pd.DataFrame, List[str]], np.ndarray],
    burn_in_days: int = 1260,
    retrain_freq: int = 63,
    forecast_horizon: int = 1,
    expanding_window: bool = True,
    min_training_rows: int = 100,
) -> pd.DataFrame:
    """Walk-forward train+predict loop shared by all forecasting models.

    fit_fn and predict_fn take the training/test DataFrame slices directly so
    the model family can do its own preprocessing (fixed effects, standardization,
    scaling, etc.) with the training-set statistics only. Returning None from
    fit_fn aborts the fold.
    """
    all_dates = panel_df.index.get_level_values(0).unique().sort_values()
    forecasts = []

    train_end_idx = burn_in_days

    while train_end_idx < len(all_dates):
        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        if expanding_window:
            train_start_idx = 0
        else:
            train_start_idx = max(0, train_end_idx - burn_in_days)
        # Drop the last H training dates so forward-sum targets do not overlap test.
        train_cutoff_idx = max(train_start_idx, train_end_idx - forecast_horizon)
        train_dates = all_dates[train_start_idx:train_cutoff_idx]
        if len(train_dates) == 0:
            train_end_idx = test_end_idx
            continue

        train_data = panel_df.loc[panel_df.index.get_level_values(0).isin(train_dates)]
        # Only require Return to be non-NaN. Feature NaNs are handled by the
        # trainers' standardize-nan-aware + nan_to_num path. Requiring every
        # feature column to be non-NaN would drop >99% of vol_scaled /
        # standardized panel rows (one subnarrative with missing coverage would
        # take out the entire row), silently producing empty forecasts and no
        # metrics output.
        train_valid = train_data.dropna(subset=['Return'])
        if len(train_valid) < min_training_rows:
            train_end_idx = test_end_idx
            continue

        model = fit_fn(train_valid, X_cols)
        if model is None:
            train_end_idx = test_end_idx
            continue

        test_dates = all_dates[train_end_idx:test_end_idx]
        test_data = panel_df.loc[panel_df.index.get_level_values(0).isin(test_dates)]
        valid_test = ~test_data[X_cols].isna().any(axis=1)  # pandas Series of bools
        preds = np.full(len(test_data), np.nan)
        if valid_test.any():
            # Use .iloc with the bool Series's underlying numpy mask to avoid
            # label-based lookup against a MultiIndex and to silence pandas'
            # ChainedAssignment / FutureWarning on .loc[bool_ndarray].
            mask_arr = valid_test.to_numpy()
            preds[mask_arr] = predict_fn(model, test_data.iloc[mask_arr], X_cols)

        forecasts.append(pd.DataFrame({'prediction': preds}, index=test_data.index))

        train_end_idx = test_end_idx

    if not forecasts:
        return pd.DataFrame(columns=['prediction'])
    return pd.concat(forecasts, axis=0)
