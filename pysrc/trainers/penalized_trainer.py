import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as hlp
from trainers.base_trainer import walk_forward_predict


def _fit_lasso(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    model = Lasso(alpha=alpha, max_iter=10000, selection='random', random_state=0)
    model.fit(X, y)
    return model.coef_, float(model.intercept_)


def _fit_elastic_net(
    X: np.ndarray, y: np.ndarray, alpha: float, l1_ratio: float
) -> Tuple[np.ndarray, float]:
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000,
                       selection='random', random_state=0)
    model.fit(X, y)
    return model.coef_, float(model.intercept_)


def _fit_relaxed_lasso(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    coef_lasso, intercept_lasso = _fit_lasso(X, y, alpha)
    active = np.abs(coef_lasso) > 1e-8
    if not active.any():
        return coef_lasso, 0.0
    try:
        ols = LinearRegression()
        ols.fit(X[:, active], y)
        coef = np.zeros_like(coef_lasso)
        coef[active] = ols.coef_
        return coef, float(ols.intercept_)
    except np.linalg.LinAlgError:
        # SVD occasionally fails to converge on near-collinear active sets
        # (e.g. when polarity and dispersion columns for the same subnarrative
        # both get selected). Fall back to the original lasso coefficients
        # instead of letting the error propagate and skip the model variant.
        return coef_lasso, intercept_lasso


def _cv_select_alpha(
    X: np.ndarray,
    y: np.ndarray,
    reg_method: str,
    n_splits: int = 5,
    alpha_grid: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    if alpha_grid is None:
        alpha_grid = np.logspace(-4, 0, 8)
    l1_grid = [0.5] if reg_method != 'elastic_net' else [0.25, 0.5, 0.75]

    n = len(X)
    if n < n_splits * 20:
        return float(alpha_grid[len(alpha_grid) // 2]), float(l1_grid[0])
    fold_size = n // (n_splits + 1)

    best = (np.inf, float(alpha_grid[0]), float(l1_grid[0]))
    for alpha in alpha_grid:
        for l1 in l1_grid:
            losses = []
            for k in range(1, n_splits + 1):
                train_end = fold_size * k
                val_end = fold_size * (k + 1)
                X_tr, y_tr = X[:train_end], y[:train_end]
                X_va, y_va = X[train_end:val_end], y[train_end:val_end]
                if reg_method == 'lasso':
                    coef, intercept = _fit_lasso(X_tr, y_tr, alpha)
                elif reg_method == 'elastic_net':
                    coef, intercept = _fit_elastic_net(X_tr, y_tr, alpha, l1)
                elif reg_method == 'relaxed_lasso':
                    coef, intercept = _fit_relaxed_lasso(X_tr, y_tr, alpha)
                else:
                    raise ValueError(f"Unknown reg_method: {reg_method}")
                pred = X_va @ coef + intercept
                losses.append(float(np.mean((y_va - pred) ** 2)))
            mean_loss = float(np.mean(losses))
            if mean_loss < best[0]:
                best = (mean_loss, float(alpha), float(l1))
    return best[1], best[2]


def _compute_re_theta_from_df(train_df: pd.DataFrame, y_col: str = 'Return') -> float:
    group_means = train_df.groupby('Country')[y_col].mean()
    overall = float(train_df[y_col].mean())
    between_var = float(((group_means - overall) ** 2).mean())
    within = train_df[y_col] - train_df.index.get_level_values('Country').map(group_means)
    within_var = float((within ** 2).mean())
    if between_var <= 0 or within_var <= 0:
        return 0.0
    n_per = float(train_df.groupby('Country').size().mean())
    theta = 1.0 - np.sqrt(within_var / (within_var + n_per * between_var))
    return float(np.clip(theta, 0.0, 1.0))


def _apply_panel_demean(
    df: pd.DataFrame,
    X_cols: List[str],
    panel_type: str,
    train_country_means_X: Optional[pd.DataFrame],
    train_country_mean_y: Optional[pd.Series],
    train_overall_X: Optional[pd.Series],
    train_overall_y: Optional[float],
    theta: float,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Return (X_demeaned_df, y_demeaned_series_or_None).

    If 'Return' is in df, demean it too; otherwise return None for y.
    """
    if panel_type == 'none':
        y = df['Return'] if 'Return' in df.columns else None
        return df[X_cols].copy(), y

    cty = df.index.get_level_values('Country')
    cmX = train_country_means_X.copy()
    missing = ~pd.Index(cty).isin(cmX.index)
    if missing.any():
        for c in pd.Index(cty)[missing].unique():
            cmX.loc[c] = train_overall_X
    X_map = cmX.loc[cty].reset_index(drop=True)
    X_map.index = df.index

    if panel_type == 'fixed':
        X_dm = df[X_cols] - X_map
    elif panel_type == 'random':
        X_dm = df[X_cols] - theta * X_map
    else:
        raise ValueError(f"Unknown panel_type: {panel_type}")

    y_dm = None
    if 'Return' in df.columns:
        cmy = train_country_mean_y.copy()
        for c in pd.Index(cty)[missing].unique():
            cmy.loc[c] = train_overall_y
        y_map = pd.Series(cty).map(cmy).to_numpy()
        if panel_type == 'fixed':
            y_dm = pd.Series(df['Return'].to_numpy() - y_map, index=df.index)
        else:
            y_dm = pd.Series(df['Return'].to_numpy() - theta * y_map, index=df.index)
    return X_dm, y_dm


def make_penalized_fit_predict(reg_method: str, panel_type: str = 'none'):
    """Build (fit_fn, predict_fn) for penalized regression with CV-selected alpha.

    panel_type:
      'none'   - plain penalized regression on standardized features
      'fixed'  - subtract per-country means of X and y before standardization
      'random' - quasi-demean with theta from pooled training residuals

    Fixed/random demeaning uses training-set statistics only. The state dict
    carries country means + theta so predict_fn can transform test features
    into the same demeaned space without re-fitting.
    """
    state: dict = {}

    def fit_fn(train_df: pd.DataFrame, X_cols: List[str]):
        if panel_type in ('fixed', 'random'):
            country_means_X = train_df.groupby('Country')[X_cols].mean()
            country_mean_y = train_df.groupby('Country')['Return'].mean()
            overall_X = train_df[X_cols].mean()
            overall_y = float(train_df['Return'].mean())
            theta = _compute_re_theta_from_df(train_df) if panel_type == 'random' else 1.0
            state['country_means_X'] = country_means_X
            state['country_mean_y'] = country_mean_y
            state['overall_X'] = overall_X
            state['overall_y'] = overall_y
            state['theta'] = theta
        else:
            state['country_means_X'] = None
            state['country_mean_y'] = None
            state['overall_X'] = None
            state['overall_y'] = None
            state['theta'] = 0.0

        X_df, y_ser = _apply_panel_demean(
            train_df, X_cols, panel_type,
            state['country_means_X'], state['country_mean_y'],
            state['overall_X'], state['overall_y'], state['theta'],
        )
        X = X_df.to_numpy(dtype=float)
        y = y_ser.to_numpy(dtype=float)

        y_scaler = StandardScaler()
        y_std = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        X_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        alpha, l1_ratio = _cv_select_alpha(X_scaled, y_std, reg_method)
        if reg_method == 'lasso':
            coef, intercept = _fit_lasso(X_scaled, y_std, alpha)
        elif reg_method == 'elastic_net':
            coef, intercept = _fit_elastic_net(X_scaled, y_std, alpha, l1_ratio)
        elif reg_method == 'relaxed_lasso':
            coef, intercept = _fit_relaxed_lasso(X_scaled, y_std, alpha)
        else:
            raise ValueError(f"Unknown reg_method: {reg_method}")

        state['y_mean'] = float(y_scaler.mean_[0])
        state['y_scale'] = float(y_scaler.scale_[0])
        state['col_means'] = col_means
        state['col_stds'] = col_stds
        state['alpha'] = alpha
        state['l1_ratio'] = l1_ratio
        return {'coef': coef, 'intercept': intercept}

    def predict_fn(model: dict, test_df: pd.DataFrame, X_cols: List[str]):
        X_df, _ = _apply_panel_demean(
            test_df, X_cols, panel_type,
            state['country_means_X'], state['country_mean_y'],
            state['overall_X'], state['overall_y'], state['theta'],
        )
        X = X_df.to_numpy(dtype=float)
        X_scaled = hlp.transform_standardize_nan_aware(X, state['col_means'], state['col_stds'])
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        preds_std = X_scaled @ model['coef'] + model['intercept']
        preds = preds_std * state['y_scale'] + state['y_mean']
        return preds

    return fit_fn, predict_fn


def forecast_penalized(
    panel_df: pd.DataFrame,
    X_cols: List[str],
    reg_method: str,
    panel_type: str = 'none',
    burn_in_days: int = 504,
    retrain_freq: int = 63,
    forecast_horizon: int = 1,
) -> pd.DataFrame:
    fit_fn, predict_fn = make_penalized_fit_predict(reg_method, panel_type)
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
