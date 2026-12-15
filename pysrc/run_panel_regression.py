import pandas as pd
import numpy as np
import logging
import os
import time
import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
import itertools
import warnings
from sklearn.linear_model import Lasso, ElasticNet, LinearRegression
from sklearn.preprocessing import StandardScaler

import helpers as hlp
import portfolio_metrics as pm

warnings.filterwarnings('ignore', category=RuntimeWarning)

DEFAULT_N_CORES = 4


def load_theme_to_subnarrative_mapping(params: dict) -> pd.DataFrame:
    """
    Load theme to subnarrative mapping from theme_groupings.csv.

    Args:
        params: Parameters dictionary from PARAMS.yaml

    Returns:
        DataFrame with Theme to Subnarrative mapping
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    raw_dir = params['data_raw_dir']
    gdelt_subdir = params['gdelt_subdir']

    theme_groupings_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'theme_groupings.csv')
    theme_groupings_df = pd.read_csv(theme_groupings_path)

    return theme_groupings_df


def load_subnarratives_to_include(params: dict) -> List[str]:
    """
    Load list of subnarratives to include from themes_to_include.csv.

    Args:
        params: Parameters dictionary from PARAMS.yaml

    Returns:
        List of subnarrative names to include
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    raw_dir = params['data_raw_dir']
    gdelt_subdir = params['gdelt_subdir']

    subnarratives_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'themes_to_include.csv')
    subnarratives_df = pd.read_csv(subnarratives_path)

    return subnarratives_df['Subnarrative'].tolist()


def prepare_panel_data(gdelt_df: pd.DataFrame, rets_df: pd.DataFrame,
                        theme_groupings_df: pd.DataFrame,
                        subnarratives_to_include: List[str],
                        feature_type: str = 'raw',
                        vol_window: int = 63,
                        add_momentum: bool = False,
                        add_surprise: bool = False,
                        add_cross_sectional: bool = False,
                        momentum_windows: List[int] = None,
                        surprise_window: int = 20,
                        add_direction: bool = False,
                        forecast_horizon: int = 1,
                        demean_target: bool = False,
                        countries_to_region: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Prepare panel data for regression with subnarratives as features.

    Features are aggregated by subnarrative, not individual themes, to reduce
    dimensionality and improve regularization effectiveness.

    vol_scaled and standardized transformations are applied only to the raw
    polarity columns (polarity_{subnarrative}), not to derived features such as
    momentum differences, surprise deviations, cross-sectional z-scores, or
    percentile ranks. Derived features have their own natural scales and
    applying a time-series rolling transformation to them (e.g., vol-scaling a
    bounded percentile rank) is not meaningful.

    Args:
        gdelt_df: GDELT per-theme DataFrame
        rets_df: Returns DataFrame
        theme_groupings_df: DataFrame mapping themes to subnarratives
        subnarratives_to_include: List of subnarratives to include as features
        feature_type: 'raw', 'vol_scaled', or 'standardized'
        vol_window: Window for volatility/standardization
        add_momentum: Whether to add momentum features (changes over time)
        add_surprise: Whether to add surprise features (deviation from average)
        add_cross_sectional: Whether to add cross-sectional features (relative to peers)
        momentum_windows: List of lookback windows for momentum (default [5, 21])
        surprise_window: Lookback window for surprise calculation (default 20)
        add_direction: If True, add a Direction column (1 = positive next-day return,
            0 = negative, NaN = zero or missing). Used by the logistic regression.
        demean_target: If True, subtract the cross-sectional mean return for each date
            from the Return column. This makes the target the country's return relative
            to the regional average, aligning it with the cross-sectional nature of the
            sentiment features.

    Returns:
        Panel DataFrame with country-date index, subnarrative features, and Return.
        Also includes Direction if add_direction=True.
    """
    if momentum_windows is None:
        momentum_windows = [5, 21]
    gdelt_df = gdelt_df.copy()

    theme_to_subnarrative = dict(zip(
        theme_groupings_df['Theme'],
        theme_groupings_df['Subnarrative']
    ))

    gdelt_df['Subnarrative'] = gdelt_df['Theme'].map(theme_to_subnarrative)
    gdelt_df = gdelt_df[gdelt_df['Subnarrative'].isin(subnarratives_to_include)].copy()

    if len(gdelt_df) == 0:
        raise ValueError("No GDELT data after filtering by subnarratives")

    logging.info(f"GDELT data filtered to {len(gdelt_df)} rows across {gdelt_df['Subnarrative'].nunique()} subnarratives")

    gdelt_agg = hlp.aggregate_gdelt_volume_weighted(
        gdelt_df, group_cols=['Datetime', 'Country', 'Subnarrative']
    )

    gdelt_agg['polarity'] = hlp.compute_polarity(
        gdelt_agg['Positive_Sentiment'],
        gdelt_agg['Negative_Sentiment'],
        gdelt_agg['Positive_Volume'],
        gdelt_agg['Negative_Volume']
    )
    # Combined sentiment-dispersion feature per subnarrative, following
    # Zhang (2025). The volume-weighted combination of the positive-side and
    # negative-side cross-theme std summarizes how much disagreement there is
    # inside each (country, day, subnarrative) group.
    pos_vol_safe = gdelt_agg['Positive_Volume'].replace(0, np.nan)
    neg_vol_safe = gdelt_agg['Negative_Volume'].replace(0, np.nan)
    total_vol = (pos_vol_safe.fillna(0) + neg_vol_safe.fillna(0)).replace(0, np.nan)
    gdelt_agg['dispersion'] = (
        gdelt_agg.get('Positive_Sentiment_Std', 0) * pos_vol_safe.fillna(0)
        + gdelt_agg.get('Negative_Sentiment_Std', 0) * neg_vol_safe.fillna(0)
    ) / total_vol
    gdelt_agg['dispersion'] = gdelt_agg['dispersion'].fillna(0)

    polarity_pivot = (
        gdelt_agg
        .set_index(['Datetime', 'Country', 'Subnarrative'])['polarity']
        .unstack('Subnarrative')
    )
    polarity_pivot.columns = [f'polarity_{s}' for s in polarity_pivot.columns]
    dispersion_pivot = (
        gdelt_agg
        .set_index(['Datetime', 'Country', 'Subnarrative'])['dispersion']
        .unstack('Subnarrative')
    )
    dispersion_pivot.columns = [f'dispersion_{s}' for s in dispersion_pivot.columns]

    panel_df = polarity_pivot.join(dispersion_pivot, how='outer').copy()

    # Treat polarity_* and dispersion_* as the base feature set so the same
    # momentum / surprise / cross_sectional / feature_type transforms apply to
    # both the mean-sentiment features and the Zhang-style dispersion features.
    polarity_cols = [c for c in panel_df.columns if c.startswith('polarity_') or c.startswith('dispersion_')]

    if add_momentum:
        logging.info(f"Adding momentum features with windows {momentum_windows}")
        panel_df = panel_df.reset_index()
        for col in polarity_cols:
            for window in momentum_windows:
                mom_col = f'{col}_mom{window}'
                panel_df[mom_col] = panel_df.groupby('Country')[col].transform(
                    lambda x: x - x.shift(window)
                )
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    if add_surprise:
        logging.info(f"Adding surprise features with window {surprise_window}")
        panel_df = panel_df.reset_index()
        min_periods_surprise = max(surprise_window // 2, 5)
        for col in polarity_cols:
            surp_col = f'{col}_surprise'
            rolling_mean = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=surprise_window, min_periods=min_periods_surprise).mean().shift(1)
            )
            panel_df[surp_col] = panel_df[col] - rolling_mean
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    if add_cross_sectional:
        logging.info("Adding cross-sectional features (relative to peers)")
        panel_df = panel_df.reset_index()
        if countries_to_region is not None:
            # Within-region cross-section: avoids the cross-regional snap-time
            # lookahead that would otherwise contaminate `cs_zscore` and
            # `cs_rank` (countries in different regions have snap times 10-15 h
            # apart in wall-clock terms).
            panel_df['_Region'] = panel_df['Country'].map(countries_to_region)
            group_cols = ['Datetime', '_Region']
        else:
            # Legacy global cross-section (within-region snap means this is
            # still leak-free when the panel contains only one region).
            group_cols = ['Datetime']
        for col in polarity_cols:
            cs_zscore_col = f'{col}_cs_zscore'
            cs_rank_col = f'{col}_cs_rank'
            date_mean = panel_df.groupby(group_cols)[col].transform('mean')
            date_std = panel_df.groupby(group_cols)[col].transform('std')
            date_std = date_std.replace(0, np.nan)
            panel_df[cs_zscore_col] = (panel_df[col] - date_mean) / date_std
            panel_df[cs_rank_col] = panel_df.groupby(group_cols)[col].transform(
                lambda x: x.rank(pct=True)
            )
        if '_Region' in panel_df.columns:
            panel_df = panel_df.drop(columns='_Region')
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    if feature_type == 'vol_scaled':
        panel_df = panel_df.reset_index()
        for col in polarity_cols:
            rolling_vol = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
            )
            panel_df[col] = panel_df[col] / rolling_vol
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    elif feature_type == 'standardized':
        panel_df = panel_df.reset_index()
        for col in polarity_cols:
            rolling_mean = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).mean().shift(1)
            )
            rolling_std = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
            )
            panel_df[col] = (panel_df[col] - rolling_mean) / rolling_std
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    # H-day forward return: at date t, Return = sum(rets[t+1 .. t+H]).
    # For H=1 this reduces to rets_df.shift(-1) — the original next-day-return
    # behavior — and produces identical values day-by-day. For H>1 we sum H
    # future daily returns; rolling() defaults to min_periods=window, so any
    # NaN in the H-day window (holidays / missing data) yields NaN, matching
    # the strictness of the H=1 case. The exclusion of the last H training
    # dates (to avoid lookahead) is handled in run_panel_regression_backtest
    # and time_series_cv_alpha.
    if forecast_horizon < 1:
        raise ValueError(f"forecast_horizon must be >= 1, got {forecast_horizon}")
    rets_shifted_df = rets_df.rolling(forecast_horizon).sum().shift(-forecast_horizon)
    rets_long = rets_shifted_df.stack().reset_index()
    rets_long.columns = ['Datetime', 'Country', 'Return']
    rets_long['Datetime'] = pd.to_datetime(rets_long['Datetime'])
    rets_long = rets_long.set_index(['Datetime', 'Country'])

    panel_df = panel_df.reset_index()
    if hasattr(panel_df['Datetime'].iloc[0], 'date'):
        panel_df['Datetime'] = pd.to_datetime(panel_df['Datetime'].apply(
            lambda x: x.date() if hasattr(x, 'date') else x))
    panel_df = panel_df.set_index(['Datetime', 'Country'])

    rets_long.index = rets_long.index.set_levels([
        pd.to_datetime(rets_long.index.levels[0]),
        rets_long.index.levels[1]
    ])

    common_idx = panel_df.index.intersection(rets_long.index)
    panel_df = panel_df.loc[common_idx]
    rets_long = rets_long.loc[common_idx]

    panel_df['Return'] = rets_long['Return']

    if demean_target:
        cs_mean = panel_df.groupby(level='Datetime')['Return'].transform('mean')
        panel_df['Return'] = panel_df['Return'] - cs_mean

    if add_direction:
        panel_df['Direction'] = np.where(
            panel_df['Return'].isna() | (panel_df['Return'] == 0),
            np.nan,
            (panel_df['Return'] > 0).astype(float)
        )

    # Replace infinities (produced by near-zero rolling-std denominators in
    # the vol-scaling and standardization steps on sparse-coverage features
    # like the Zhang (2025) dispersion columns) with NaN so they are picked up
    # by the >30% null drop rule below and the per-row NaN check in the
    # walk-forward predictor. Without this, XGBoost's input validation
    # ("Input data contains inf or a value too large") kills the task.
    feature_cols_pre = [c for c in panel_df.columns if c not in ('Return', 'Direction')]
    if feature_cols_pre:
        panel_df[feature_cols_pre] = panel_df[feature_cols_pre].replace([np.inf, -np.inf], np.nan)

    # Feature-NaN handling. The expanded subnarrative set includes topics with
    # sparse country-day coverage. Without this step the walk-forward predictor
    # (which drops any row with a NaN in any feature column) silently returns
    # NaN predictions almost everywhere and produces zero portfolio returns.
    # Rule: drop any feature column with more than 30% nulls, then impute the
    # remaining sentiment columns (polarity-derived) with 0 and volume columns
    # with the last observed value within each country. All current features
    # are polarity-derived, so the volume branch is dormant.
    feature_cols = [c for c in panel_df.columns if c not in ('Return', 'Direction')]
    if feature_cols:
        null_frac_srs = panel_df[feature_cols].isna().mean()
        drop_cols_list = null_frac_srs[null_frac_srs > 0.30].index.tolist()
        if drop_cols_list:
            logging.info(
                f"Dropping {len(drop_cols_list)} feature columns with >30%% nulls: "
                f"{drop_cols_list[:10]}{'...' if len(drop_cols_list) > 10 else ''}"
            )
            panel_df = panel_df.drop(columns=drop_cols_list)
            feature_cols = [c for c in feature_cols if c not in drop_cols_list]

        volume_cols_list = [c for c in feature_cols if 'volume' in c.lower()]
        sentiment_cols_list = [c for c in feature_cols if c not in volume_cols_list]

        if sentiment_cols_list:
            panel_df[sentiment_cols_list] = panel_df[sentiment_cols_list].fillna(0.0)
        if volume_cols_list:
            panel_df = panel_df.reset_index()
            panel_df[volume_cols_list] = (
                panel_df.groupby('Country')[volume_cols_list]
                .transform(lambda col: col.ffill())
            )
            panel_df = panel_df.set_index(['Datetime', 'Country'])

    n_features = len([c for c in panel_df.columns if c not in ['Return', 'Direction']])
    logging.info(f"Panel data prepared with {n_features} features")
    if forecast_horizon == 1:
        logging.info("Note: Returns are shifted so features[t] predict returns[t+1] (next day)")
    else:
        logging.info(f"Note: Returns are H-day forward sum: features[t] predict "
                     f"sum(returns[t+1..t+{forecast_horizon}])")

    return panel_df


def apply_fixed_effects(panel_df: pd.DataFrame, X_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply within transformation for fixed effects (demean within entity).

    The model is trained to predict y - country_mean(y), so raw-output
    predictions on test data live in DEMEANED-y space. Cross-sectional
    ranking is performed directly on demeaned predictions to isolate the
    pure GDELT sentiment signal. Adding back country_means_y would
    contaminate the ranking with return persistence (countries with higher
    historical returns would be systematically ranked higher regardless of
    their current GDELT signal).

    Args:
        panel_df: Panel DataFrame with multi-index (date, country)
        X_cols: Feature column names

    Returns:
        Tuple of (demeaned X DataFrame, demeaned y Series)
    """
    panel_df = panel_df.copy()

    country_means = panel_df.groupby('Country')[X_cols + ['Return']].transform('mean')

    X_demeaned = panel_df[X_cols] - country_means[X_cols]
    y_demeaned = panel_df['Return'] - country_means['Return']

    return X_demeaned, y_demeaned


def apply_random_effects(panel_df: pd.DataFrame, X_cols: List[str],
                          theta: Optional[float] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply quasi-demeaning for random effects (GLS transformation).

    Uses proper within-variance estimation from residuals rather than
    overall_var - between_var approximation.

    IMPORTANT: ``panel_df`` must already have the last training date excluded
    by the caller (rolling 5-year slice ending at ``train_end_idx - 1`` in the
    backtest loop). The Return at the last training panel-date is
    rets_shifted_df = rets_df.shift(-1) ⇒ first OOS return; including it would
    leak OOS y into theta. The backtest enforces this; if you call this
    function from a new code path, do the same exclusion first.

    Args:
        panel_df: Panel DataFrame with multi-index (date, country)
        X_cols: Feature column names
        theta: Pre-computed Swamy-Arora theta. If None, computed from panel_df.
            Pass the value already computed by the caller to avoid redundant work.

    Returns:
        Tuple of (quasi-demeaned X DataFrame, quasi-demeaned y Series)
    """
    panel_df = panel_df.copy()

    if theta is None:
        theta, _ = hlp.compute_re_theta(panel_df, return_col='Return')

    country_means = panel_df.groupby('Country')[X_cols + ['Return']].transform('mean')
    overall_means = panel_df[X_cols + ['Return']].mean()

    X_quasi = panel_df[X_cols] - theta * country_means[X_cols] + theta * overall_means[X_cols]
    y_quasi = panel_df['Return'] - theta * country_means['Return'] + theta * overall_means['Return']

    return X_quasi, y_quasi


def fit_lasso(X: np.ndarray, y: np.ndarray, alpha: float = 0.01) -> Tuple[np.ndarray, float]:
    """Fit LASSO regression. Returns (coef, intercept)."""
    model = Lasso(alpha=alpha, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    return model.coef_, float(model.intercept_)


def fit_relaxed_lasso(X: np.ndarray, y: np.ndarray, alpha: float = 0.01) -> Tuple[np.ndarray, float]:
    """
    Fit Relaxed LASSO (LASSO for selection, OLS on selected features).
    Returns (coef, intercept).
    """
    lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lasso.fit(X, y)

    selected = np.abs(lasso.coef_) > 1e-6
    if selected.sum() == 0:
        return lasso.coef_, float(lasso.intercept_)

    ols = LinearRegression()
    ols.fit(X[:, selected], y)

    coef = np.zeros(X.shape[1])
    coef[selected] = ols.coef_

    return coef, float(ols.intercept_)


def fit_elastic_net(X: np.ndarray, y: np.ndarray, alpha: float = 0.01,
                    l1_ratio: float = 0.5) -> Tuple[np.ndarray, float]:
    """Fit Elastic Net regression. Returns (coef, intercept)."""
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    return model.coef_, float(model.intercept_)


# SCAD disabled: keep code commented in case we re-enable later.
# def scad_penalty(theta: float, lam: float, a: float = 3.7) -> float:
#     """
#     SCAD penalty function.
#     """
#     theta_abs = np.abs(theta)
#     if theta_abs <= lam:
#         return lam * theta_abs
#     elif theta_abs <= a * lam:
#         return (2 * a * lam * theta_abs - theta_abs**2 - lam**2) / (2 * (a - 1))
#     else:
#         return lam**2 * (a + 1) / 2
#
#
# def fit_scad(X: np.ndarray, y: np.ndarray, alpha: float = 0.01,
#               a: float = 3.7, max_iter: int = 100, tol: float = 1e-4) -> np.ndarray:
#     """
#     Fit SCAD regression using iterative reweighted LASSO.
#     """
#     lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore")
#         lasso.fit(X, y)
#     coef = lasso.coef_.copy()
#
#     for iteration in range(max_iter):
#         old_coef = coef.copy()
#
#         weights = np.ones(len(coef))
#         for j, c in enumerate(coef):
#             c_abs = np.abs(c) + 1e-8
#             if c_abs <= alpha:
#                 weights[j] = 1.0
#             elif c_abs <= a * alpha:
#                 weights[j] = (a * alpha - c_abs) / ((a - 1) * alpha * c_abs)
#             else:
#                 weights[j] = 1e-8
#
#         X_weighted = X * np.sqrt(weights)
#         lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore")
#             lasso.fit(X_weighted, y)
#         coef = lasso.coef_ / (np.sqrt(weights) + 1e-8)
#
#         if np.max(np.abs(coef - old_coef)) < tol:
#             break
#
#     return coef


def time_series_cv_alpha(train_data: pd.DataFrame, X_cols: List[str],
                          panel_type: str, method: str,
                          alphas: List[float] = None,
                          l1_ratios: List[float] = None,
                          n_splits: int = 5,
                          forecast_horizon: int = 1) -> Tuple[float, float]:
    """
    Select optimal alpha (and l1_ratio for elastic_net) using time-series cross-validation
    with proper panel structure.

    Splits by date to properly handle panel data structure, ensuring all observations
    for a given date are either in train or validation, never split across them.
    Panel effects and scaling are recomputed for each fold to avoid data leakage.

    Args:
        train_data: Training DataFrame with multi-index (date, country), features, and Return
        X_cols: Feature column names
        panel_type: 'fixed', 'random', or 'pooled'
        method: 'lasso', 'relaxed_lasso', or 'elastic_net' (scad disabled)
        alphas: List of alpha values to try
        l1_ratios: List of l1_ratio values to try (elastic_net only; ignored otherwise).
            Defaults to [0.1, 0.3, 0.5, 0.7, 0.9].
        n_splits: Number of CV splits

    Returns:
        Tuple of (optimal alpha, optimal l1_ratio). l1_ratio is 1.0 for lasso/relaxed_lasso
        (unused by those solvers but returned so the caller has a uniform interface).
    """
    if alphas is None:
        # Trimmed alpha grid: drops both the 1e-8/1e-7/1e-6 OLS-equivalent
        # values (previously biased CV toward unregularized fits) and the
        # 1e-1 max-shrinkage value (was picked by CV on weak-signal configs
        # and collapsed all coefficients to zero -> no trades).
        alphas = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2]
    if l1_ratios is None:
        l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]

    # Only elastic_net uses l1_ratio; for lasso/relaxed_lasso collapse the
    # l1_ratio dimension to a single passthrough value.
    if method != 'elastic_net':
        l1_ratios_effective = [1.0]
    else:
        l1_ratios_effective = l1_ratios

    dates = train_data.index.get_level_values(0).values
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)

    # Always train on at least n_initial_train_folds folds before evaluating
    # the first validation fold. Without this, the first fold trained on
    # ~n_dates/(n_splits+1) dates, which for ~30 features is borderline
    # rank-deficient and contributes mostly noise to alpha selection.
    n_initial_train_folds = 3
    total_folds = n_initial_train_folds + n_splits
    if n_dates < total_folds:
        logging.warning(f"Not enough unique dates ({n_dates}) for {n_splits} CV splits "
                        f"with {n_initial_train_folds}-fold initial training, using alpha=0.01")
        return 0.01, (0.5 if method == 'elastic_net' else 1.0)

    best_alpha = alphas[0]
    best_l1_ratio = l1_ratios_effective[0]
    best_score = -np.inf
    best_n_nonzero = 0

    for l1_ratio_current in l1_ratios_effective:
      for alpha in alphas:
        # Pool validation predictions/actuals across all folds and score on the
        # pooled vector. Per-fold MSE means are dominated by the worst fold;
        # pooling weights each fold by its actual sample count and gives a
        # lower-variance estimate of the alpha's expected performance.
        pooled_y = []
        pooled_pred = []
        n_nonzero_list = []

        fold_size = n_dates // total_folds

        for i in range(n_splits):
            train_end_date_idx = (n_initial_train_folds + i) * fold_size
            val_end_date_idx = min(train_end_date_idx + fold_size, n_dates)

            # Exclude the last forecast_horizon training dates: each one's
            # Return[t] = sum(rets[t+1..t+H]) partially overlaps the validation
            # period. For H=1 this drops one date (the original behavior).
            train_dates_set = set(unique_dates[:max(1, train_end_date_idx - forecast_horizon)])
            val_dates_set = set(unique_dates[train_end_date_idx:val_end_date_idx])

            train_mask = np.array([d in train_dates_set for d in dates])
            val_mask = np.array([d in val_dates_set for d in dates])

            cv_train_data = train_data.iloc[train_mask]
            cv_val_data = train_data.iloc[val_mask]

            if len(cv_train_data) == 0 or len(cv_val_data) == 0:
                continue

            y_train_cv = cv_train_data['Return'].values
            y_val_cv = cv_val_data['Return'].values

            valid_train = ~np.isnan(y_train_cv)
            valid_val = ~np.isnan(y_val_cv)

            if valid_train.sum() < 50 or valid_val.sum() < 10:
                continue

            cv_train_valid = cv_train_data.iloc[valid_train]
            cv_val_valid = cv_val_data.iloc[valid_val]

            y_scaler = StandardScaler()

            if panel_type == 'fixed':
                country_means = cv_train_valid.groupby('Country')[X_cols].mean()
                overall_mean = cv_train_valid[X_cols].mean()
                X_train_fe = cv_train_valid[X_cols] - cv_train_valid.groupby('Country')[X_cols].transform('mean')
                X_train_cv, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_train_fe.values)

                y_train_fe = cv_train_valid['Return'] - cv_train_valid.groupby('Country')['Return'].transform('mean')
                y_train_cv = y_train_fe.values

                X_val_fe = cv_val_valid[X_cols].copy()
                y_val_fe = cv_val_valid['Return'].copy()
                val_countries = cv_val_valid.index.get_level_values('Country')
                country_means_y = cv_train_valid.groupby('Country')['Return'].mean()
                overall_mean_y = cv_train_valid['Return'].mean()
                for idx, country in enumerate(val_countries):
                    if country in country_means.index:
                        X_val_fe.iloc[idx] = X_val_fe.iloc[idx] - country_means.loc[country]
                        y_val_fe.iloc[idx] = y_val_fe.iloc[idx] - country_means_y.loc[country]
                    else:
                        X_val_fe.iloc[idx] = X_val_fe.iloc[idx] - overall_mean
                        y_val_fe.iloc[idx] = y_val_fe.iloc[idx] - overall_mean_y
                X_val_cv = hlp.transform_standardize_nan_aware(X_val_fe.values, col_means, col_stds)
                y_val_cv = y_val_fe.values

            elif panel_type == 'random':
                theta, _ = hlp.compute_re_theta(cv_train_valid, return_col='Return')

                country_means = cv_train_valid.groupby('Country')[X_cols].mean()
                overall_means = cv_train_valid[X_cols].mean()
                country_means_y = cv_train_valid.groupby('Country')['Return'].mean()
                overall_mean_y = cv_train_valid['Return'].mean()

                X_train_re = cv_train_valid[X_cols] - theta * cv_train_valid.groupby('Country')[X_cols].transform('mean') + theta * overall_means
                y_train_re = cv_train_valid['Return'] - theta * cv_train_valid.groupby('Country')['Return'].transform('mean') + theta * overall_mean_y
                X_train_cv, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_train_re.values)
                y_train_cv = y_train_re.values

                X_val_re = cv_val_valid[X_cols].copy()
                y_val_re = cv_val_valid['Return'].copy()
                val_countries = cv_val_valid.index.get_level_values('Country')
                overall_means_arr = overall_means.values
                for idx, country in enumerate(val_countries):
                    if country in country_means.index:
                        X_val_re.iloc[idx] = X_val_re.iloc[idx] - theta * country_means.loc[country] + theta * overall_means_arr
                        y_val_re.iloc[idx] = y_val_re.iloc[idx] - theta * country_means_y.loc[country] + theta * overall_mean_y
                X_val_cv = hlp.transform_standardize_nan_aware(X_val_re.values, col_means, col_stds)
                y_val_cv = y_val_re.values

            else:
                X_train_cv, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(cv_train_valid[X_cols].values)
                y_train_cv = cv_train_valid['Return'].values
                X_val_cv = hlp.transform_standardize_nan_aware(cv_val_valid[X_cols].values, col_means, col_stds)
                y_val_cv = cv_val_valid['Return'].values

            X_train_cv = np.nan_to_num(X_train_cv, nan=0.0, posinf=0.0, neginf=0.0)
            X_val_cv = np.nan_to_num(X_val_cv, nan=0.0, posinf=0.0, neginf=0.0)

            y_train_scaled = y_scaler.fit_transform(y_train_cv.reshape(-1, 1)).ravel()

            if method == 'lasso':
                coef, intercept = fit_lasso(X_train_cv, y_train_scaled, alpha)
            elif method == 'relaxed_lasso':
                coef, intercept = fit_relaxed_lasso(X_train_cv, y_train_scaled, alpha)
            elif method == 'elastic_net':
                coef, intercept = fit_elastic_net(X_train_cv, y_train_scaled, alpha,
                                                   l1_ratio_current)
            # elif method == 'scad':
            #     coef = fit_scad(X_train_cv, y_train_scaled, alpha)
            else:
                raise ValueError(f"Unknown method: {method}")

            n_nonzero_list.append(np.sum(np.abs(coef) > 1e-6))
            y_pred_scaled = X_val_cv @ coef + intercept
            y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
            pooled_y.append(y_val_cv)
            pooled_pred.append(y_pred)

        if pooled_y:
            y_concat = np.concatenate(pooled_y)
            p_concat = np.concatenate(pooled_pred)
            score = -float(np.mean((y_concat - p_concat) ** 2))
            mean_n_nonzero = float(np.mean(n_nonzero_list))

            if score > best_score:
                best_score = score
                best_alpha = alpha
                best_l1_ratio = l1_ratio_current
                best_n_nonzero = mean_n_nonzero

    if method == 'elastic_net':
        logging.info(f"CV selected alpha={best_alpha:.2e}, l1_ratio={best_l1_ratio:.2f}, "
                     f"avg n_nonzero={best_n_nonzero:.1f}")
    else:
        logging.info(f"CV selected alpha={best_alpha:.2e}, avg n_nonzero={best_n_nonzero:.1f}")

    return best_alpha, best_l1_ratio


def run_panel_regression_backtest(panel_df: pd.DataFrame, X_cols: List[str],
                                    panel_type: str, reg_method: str,
                                    burn_in_days: int = 1260,
                                    retrain_freq: int = 63,
                                    vol_window: int = 63,
                                    transaction_cost_bps: float = 3.0,
                                    is_holiday_df: pd.DataFrame = None,
                                    vol_df: pd.DataFrame = None,
                                    rebalance_frequency: int = 1,
                                    returns_calendar: pd.DatetimeIndex = None,
                                    rets_df: pd.DataFrame = None,
                                    forecast_horizon: int = 1,
                                    portfolio_type: str = 'quartile') -> Tuple[pd.Series, pd.DataFrame]:
    """
    Run panel regression backtest with rolling retraining.

    Args:
        panel_df: Panel DataFrame with features and returns
        X_cols: Feature column names
        panel_type: 'fixed' or 'random'
        reg_method: 'lasso', 'relaxed_lasso', or 'elastic_net' (scad disabled)
        burn_in_days: Minimum training period
        retrain_freq: Days between retraining
        vol_window: Window for volatility scaling
        transaction_cost_bps: Transaction cost in basis points
        rets_df: Original (unshifted) returns DataFrame for full-calendar P&L.
            When provided, positions are expanded to all trading days in
            returns_calendar (forward-filling across GDELT-gap days) so that
            held positions earn returns on every calendar day, not just on days
            that have GDELT data.
        portfolio_type: Position construction method. 'quartile' (default) takes the
            top/bottom 25% by predicted return and weights by signal magnitude.
            'quintile' takes the top/bottom 20% with equal weights. 'decile' takes
            the top/bottom 10% with equal weights.

    Returns:
        Tuple of (portfolio returns, coefficients history DataFrame)
    """
    logging.info(f"Running panel regression: panel_type={panel_type}, method={reg_method}")

    all_dates = panel_df.index.get_level_values(0).unique().sort_values()
    countries = panel_df.index.get_level_values(1).unique()

    coef_history_list = []
    all_positions_list = []

    # Both last_positions_ser and test_date_local_idx persist across retrain
    # boundaries. Persisting last_positions_ser avoids a spurious TC on the
    # first day of a new period (holiday-carry-forward falls back to the actual
    # held position, not zero). Persisting test_date_local_idx keeps the
    # rebalance cadence continuous: with rebalance_frequency=5 the counter
    # advances every GDELT day regardless of retrain boundaries, so a retrain
    # on day 63 does not force an extra rebalance on day 64.
    last_positions_ser = pd.Series(0.0, index=countries)
    test_date_local_idx = 0

    train_end_idx = burn_in_days

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        # Rolling 5-year training window: use the last burn_in_days dates.
        # Exclude the last forecast_horizon training dates: at each of those
        # dates, panel_df.Return is a sum over rets that partially overlap the
        # out-of-sample period (Return[train_end_date] uses future returns
        # through train_end_date + forecast_horizon). For H=1 this drops the
        # single last training date, matching the original behavior.
        train_start_idx = max(0, train_end_idx - forecast_horizon - burn_in_days)
        train_dates = all_dates[train_start_idx:max(0, train_end_idx - forecast_horizon)]
        train_data = panel_df.loc[panel_df.index.get_level_values(0).isin(train_dates)]

        X_train = train_data[X_cols].values
        y_train = train_data['Return'].values

        valid_mask = ~np.isnan(y_train)
        X_train = X_train[valid_mask]
        y_train = y_train[valid_mask]

        if len(X_train) < 100:
            logging.warning(f"Insufficient training data at {train_end_date}")
            train_end_idx = test_end_idx
            continue

        y_scaler = StandardScaler()
        country_means_X = None
        theta = None
        col_means = None
        col_stds = None

        train_data_valid = train_data.iloc[valid_mask]

        if panel_type == 'fixed':
            country_means_X = train_data_valid.groupby('Country')[X_cols].mean()
            X_fe, y_fe = apply_fixed_effects(train_data_valid, X_cols)
            X_train_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_fe.values)
            y_train = y_fe.values
            valid_mask_fe = ~np.isnan(y_train)
            X_train_scaled = X_train_scaled[valid_mask_fe]
            y_train = y_train[valid_mask_fe]
        elif panel_type == 'random':
            theta, _ = hlp.compute_re_theta(train_data_valid, return_col='Return')
            country_means_X = train_data_valid.groupby('Country')[X_cols].mean()
            overall_means_X = train_data_valid[X_cols].mean()
            X_re, y_re = apply_random_effects(train_data_valid, X_cols, theta=theta)
            X_train_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_re.values)
            y_train = y_re.values
            valid_mask_re = ~np.isnan(y_train)
            X_train_scaled = X_train_scaled[valid_mask_re]
            y_train = y_train[valid_mask_re]
        else:
            X_train_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_train)
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        if len(X_train_scaled) < 50:
            train_end_idx = test_end_idx
            continue

        y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

        alpha, l1_ratio = time_series_cv_alpha(train_data_valid, X_cols, panel_type, reg_method,
                                                 forecast_horizon=forecast_horizon)

        if reg_method == 'lasso':
            coef, intercept = fit_lasso(X_train_scaled, y_train_scaled, alpha)
        elif reg_method == 'relaxed_lasso':
            coef, intercept = fit_relaxed_lasso(X_train_scaled, y_train_scaled, alpha)
        elif reg_method == 'elastic_net':
            coef, intercept = fit_elastic_net(X_train_scaled, y_train_scaled, alpha, l1_ratio)
        # elif reg_method == 'scad':
        #     coef = fit_scad(X_train_scaled, y_train_scaled, alpha)

        coef_record = {
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'alpha': alpha,
            'l1_ratio': l1_ratio if reg_method == 'elastic_net' else np.nan,
            'n_nonzero': np.sum(np.abs(coef) > 1e-6)
        }
        for i, col in enumerate(X_cols):
            coef_record[col] = coef[i] if i < len(coef) else 0
        coef_history_list.append(coef_record)

        if reg_method == 'elastic_net':
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                         f"alpha={alpha:.4f}, l1_ratio={l1_ratio:.2f}, "
                         f"n_nonzero={coef_record['n_nonzero']}")
        else:
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                         f"alpha={alpha:.4f}, n_nonzero={coef_record['n_nonzero']}")

        test_dates = all_dates[train_end_idx:test_end_idx]
        test_data = panel_df.loc[panel_df.index.get_level_values(0).isin(test_dates)]

        X_test = test_data[X_cols].values.astype(float)

        # Track unseen-in-training countries; their predictions cannot be
        # placed in the same feature space as training (FE: no country-mean
        # to subtract; RE: quasi-demean reduces to identity, mixing feature
        # spaces). Mark them and NaN-out their predictions below so they
        # are excluded from cross-sectional ranking.
        unseen_test_mask = np.zeros(len(X_test), dtype=bool)
        if panel_type == 'fixed' and country_means_X is not None:
            test_countries = test_data.index.get_level_values('Country')
            country_means_X_filled = country_means_X.fillna(0)
            overall_mean_X = np.nan_to_num(train_data_valid[X_cols].mean().values, nan=0.0)
            unseen_countries = set()
            for i, country in enumerate(test_countries):
                if country in country_means_X_filled.index:
                    X_test[i] = X_test[i] - country_means_X_filled.loc[country].values
                else:
                    X_test[i] = X_test[i] - overall_mean_X
                    unseen_countries.add(country)
                    unseen_test_mask[i] = True
            if unseen_countries:
                logging.warning(f"Period {test_start_date.date()}: unseen-in-training "
                                f"countries excluded from ranking (FE country-mean "
                                f"unavailable): {unseen_countries}")
        elif panel_type == 'random' and country_means_X is not None and theta is not None:
            test_countries = test_data.index.get_level_values('Country')
            overall_means_X = np.nan_to_num(train_data_valid[X_cols].mean().values, nan=0.0)
            country_means_X_filled = country_means_X.fillna(0)
            unseen_countries = set()
            for i, country in enumerate(test_countries):
                if country in country_means_X_filled.index:
                    X_test[i] = X_test[i] - theta * country_means_X_filled.loc[country].values + theta * overall_means_X
                else:
                    # Unseen-in-training country: trained model expects
                    # quasi-demeaned features. We have no country mean, so
                    # any imputation places the country's features in a
                    # different feature space than training. Exclude the
                    # country's predictions from the ranking instead of
                    # producing untrustworthy ones.
                    unseen_countries.add(country)
                    unseen_test_mask[i] = True
            if unseen_countries:
                logging.warning(f"Period {test_start_date.date()}: unseen-in-training "
                                f"countries excluded from ranking (RE quasi-demean "
                                f"requires country mean): {unseen_countries}")

        X_test_scaled = hlp.transform_standardize_nan_aware(X_test, col_means, col_stds)
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        predictions_scaled = X_test_scaled @ coef + intercept
        predictions = y_scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel()

        if unseen_test_mask.any():
            predictions = predictions.astype(float)
            predictions[unseen_test_mask] = np.nan

        # Predictions are in demeaned space (FE: y - country_mean_y;
        # RE: quasi-demeaned y). Cross-sectional ranking is performed
        # directly on demeaned predictions to isolate the pure GDELT
        # sentiment signal without contaminating it with return persistence
        # (which is what adding back country_mean_y would introduce).
        test_data_with_pred = test_data.copy()
        test_data_with_pred['prediction'] = predictions

        for date in test_dates:
            day_data = test_data_with_pred.loc[date]
            if isinstance(day_data, pd.Series):
                day_data = day_data.to_frame().T

            day_countries = (day_data.index.get_level_values('Country')
                             if hasattr(day_data.index, 'get_level_values')
                             else day_data.index)

            holiday_set = set()
            if is_holiday_df is not None and date in is_holiday_df.index:
                holiday_row = is_holiday_df.loc[date]
                for c in countries:
                    if c in holiday_row.index and bool(holiday_row[c]):
                        holiday_set.add(c)

            if test_date_local_idx % rebalance_frequency == 0:
                # Drop NaN predictions (unseen-in-training countries) before
                # ranking so they cannot fill the long/short quartiles.
                pred_sorted = day_data['prediction'].dropna().sort_values()
                n = len(pred_sorted)

                pred_range = pred_sorted.max() - pred_sorted.min()
                if pred_range < 1e-10:
                    last_positions_ser = pd.Series(0.0, index=countries)
                    all_positions_list.append({'date': date, **{c: 0.0 for c in countries}})
                    test_date_local_idx += 1
                    continue

                if portfolio_type == 'quintile':
                    n_tail = max(1, int(n * 0.2))
                elif portfolio_type == 'decile':
                    n_tail = max(1, int(n * 0.1))
                else:
                    n_tail = max(1, n // 4)

                if n < 2:
                    test_date_local_idx += 1
                    continue
                n_tail = min(n_tail, n // 2)

                long_countries = pred_sorted.index[-n_tail:]
                short_countries = pred_sorted.index[:n_tail]

                long_preds = pred_sorted.loc[long_countries]
                short_preds = pred_sorted.loc[short_countries]

                if portfolio_type in ('quintile', 'decile'):
                    # Equal weighting within each tail; vol-scale across countries
                    long_scores = pd.Series(1.0, index=long_preds.index)
                    short_scores = pd.Series(1.0, index=short_preds.index)
                    if vol_df is not None and date in vol_df.index:
                        vol_row = vol_df.loc[date].replace(0, np.nan)
                        long_scores = long_scores / vol_row.reindex(long_preds.index).fillna(1.0)
                        short_scores = short_scores / vol_row.reindex(short_preds.index).fillna(1.0)
                else:
                    # Signal-weighted: weight by distance from cross-sectional median
                    center = pred_sorted.median()
                    long_scores = (long_preds - center).clip(lower=0.0)
                    short_scores = (center - short_preds).clip(lower=0.0)
                    if vol_df is not None and date in vol_df.index:
                        vol_row = vol_df.loc[date].replace(0, np.nan)
                        long_scores = long_scores / vol_row.reindex(long_preds.index)
                        short_scores = short_scores / vol_row.reindex(short_preds.index)
                    long_scores = long_scores.fillna(0.0)
                    short_scores = short_scores.fillna(0.0)
                    if long_scores.sum() <= 0:
                        long_scores = pd.Series(1.0, index=long_preds.index)
                    if short_scores.sum() <= 0:
                        short_scores = pd.Series(1.0, index=short_preds.index)

                positions = pd.Series(0.0, index=day_countries)

                # Pin holiday-country positions to last-rebalance values and
                # debit their gross from each side's ±1 budget so we do not
                # over-book gross. Renormalizing holiday + non-holiday together
                # would rescale the pinned weight and produce a spurious "trade"
                # in TC accounting on a closed market.
                # Iterate over ALL day_countries (not just current-quartile
                # members) so that a country on holiday retains its last-
                # rebalance position even if the model wouldn't have kept it
                # in the current quartile — we cannot trade a closed market.
                pinned_long_gross = 0.0
                pinned_short_gross = 0.0
                pinned_countries = set()
                if holiday_set:
                    for c in day_countries:
                        if c in holiday_set:
                            pinned_val = (float(last_positions_ser[c])
                                          if c in last_positions_ser.index else 0.0)
                            positions[c] = pinned_val
                            pinned_countries.add(c)
                            if pinned_val > 0:
                                pinned_long_gross += pinned_val
                            else:
                                pinned_short_gross += pinned_val  # negative

                long_budget = max(0.0, 1.0 - pinned_long_gross)
                short_budget = max(0.0, 1.0 + pinned_short_gross)  # +neg shrinks

                non_holiday_longs = [c for c in long_preds.index if c not in holiday_set]
                non_holiday_shorts = [c for c in short_preds.index if c not in holiday_set]

                if non_holiday_longs and long_budget > 0:
                    ls = long_scores.loc[non_holiday_longs]
                    ls_sum = ls.sum()
                    if ls_sum > 0:
                        positions.loc[non_holiday_longs] = ls / ls_sum * long_budget

                if non_holiday_shorts and short_budget > 0:
                    ss = short_scores.loc[non_holiday_shorts]
                    ss_sum = ss.sum()
                    if ss_sum > 0:
                        positions.loc[non_holiday_shorts] = -ss / ss_sum * short_budget

                last_positions_ser = positions.reindex(countries).fillna(0.0)
            else:
                positions = last_positions_ser.reindex(day_countries).fillna(0.0)

            # Record actual held positions so positions_df.diff() at the
            # rebalance boundary reflects only real trades. Holiday-country
            # positions are already the carried-forward values from above.
            position_dict = {c: (positions[c] if c in positions.index else np.nan) for c in countries}
            all_positions_list.append({'date': date, **position_dict})

            test_date_local_idx += 1

        train_end_idx = test_end_idx

    if not all_positions_list:
        return pd.Series(dtype=float), pd.DataFrame()

    positions_df = pd.DataFrame(all_positions_list)
    positions_df = positions_df.set_index('date')

    # Carry positions for missing-country days (panel temporarily lacks a
    # country -> hold prior position rather than treating as 0/exit). After
    # ffill any leading NaN -- a country that never appeared in any day's
    # panel -- is set to 0.
    positions_df = positions_df.ffill().fillna(0.0)

    if rets_df is not None and returns_calendar is not None:
        # Expand positions to the full returns calendar so that held positions
        # earn returns on every trading day, not just on days with GDELT data.
        # Without this expansion, P&L on days between GDELT appearances (where
        # the portfolio is held but no new GDELT data arrives) is missed.
        rc_sorted = pd.DatetimeIndex(sorted(returns_calendar))
        positions_df_full = positions_df.reindex(rc_sorted).ffill().fillna(0.0)

        # positions_df_full[t] = position entered at close of t. The return
        # earned on day t+1 comes from positions_df_full.shift(1)[t+1] * rets[t+1].
        rets_aligned = rets_df.reindex(rc_sorted).reindex(columns=positions_df_full.columns)
        gross_rets = (positions_df_full.shift(1) * rets_aligned).sum(axis=1)

        position_changes = positions_df_full.diff().abs()
        position_changes.iloc[0] = positions_df_full.iloc[0].abs()
        tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

        net_returns = (gross_rets - tc_cost).dropna()
        net_returns.index.name = 'date'
    else:
        # Fallback (no rets_df): one-day-ahead P&L from panel_df['Return'] only.
        # This misses returns on GDELT-gap days; pass rets_df for the full path.
        all_returns_list = []
        panel_dates_sorted = pd.Index(sorted(all_dates))
        next_date_map = dict(zip(panel_dates_sorted[:-1], panel_dates_sorted[1:]))
        if returns_calendar is not None:
            rc_sorted_fb = pd.DatetimeIndex(sorted(returns_calendar))
            next_date_map = {}
            for d in pd.DatetimeIndex(sorted(all_dates)):
                next_dates = rc_sorted_fb[rc_sorted_fb > d]
                if len(next_dates) > 0:
                    next_date_map[d] = next_dates[0]

        position_changes = positions_df.diff().abs()
        position_changes.iloc[0] = positions_df.iloc[0].abs()
        tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

        for date in positions_df.index:
            if date in panel_df.index.get_level_values(0):
                day_data = panel_df.loc[date]
                if isinstance(day_data, pd.Series):
                    day_data = day_data.to_frame().T
                day_returns = day_data['Return']
                pos = positions_df.loc[date].reindex(day_returns.index).fillna(0.0)
                port_return = (pos * day_returns).sum()
            else:
                port_return = 0.0
            all_returns_list.append({'date': date, 'return': port_return})

        returns_df = pd.DataFrame(all_returns_list).set_index('date')
        net_returns = returns_df['return'] - tc_cost

        keep_mask = [d in next_date_map for d in net_returns.index]
        net_returns = net_returns[keep_mask]
        net_returns.index = pd.Index(
            [next_date_map[d] for d in net_returns.index], name='date'
        )

    coef_history_df = pd.DataFrame(coef_history_list)

    return net_returns, coef_history_df


SIGNAL_FEATURE_COMBOS = [
    ('baseline', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': False}),
    ('surprise', {'add_momentum': False, 'add_surprise': True, 'add_cross_sectional': False}),
    ('cross_sectional', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': True}),
]


def _load_completed_configs(metrics_file: str, id_cols: List[str]) -> set:
    """
    Load an existing per-region metrics CSV and return the set of already-
    completed config tuples for checkpointing.

    Args:
        metrics_file: Path to the existing metrics CSV. Missing file -> empty set.
        id_cols: Columns identifying a unique config (must all be present in the
            file for a row to count as complete).

    Returns:
        Set of tuples of config values, one tuple per already-completed row.
    """
    if not os.path.exists(metrics_file):
        return set()
    try:
        existing_df = pd.read_csv(metrics_file)
    except Exception as e:
        logging.warning(f"Could not read existing metrics {metrics_file}: {e}; will recompute all")
        return set()
    missing = [c for c in id_cols if c not in existing_df.columns]
    # Legacy files pre-date newer id_cols. Auto-backfill in memory so pre-
    # existing runs still count as completed for the checkpoint lookup.
    # 'horizon' was added first; before that everything was horizon=1 by construction.
    # 'rebalance_freq' was added second; before that everything used the module
    # default of 5 (weekly). Both were the only values ever used pre-schema-change.
    legacy_tags_only = set(missing).issubset({'horizon', 'rebalance_freq'})
    if legacy_tags_only:
        existing_df = existing_df.copy()
        tag_summary = []
        if 'horizon' in missing:
            existing_df['horizon'] = 1
            tag_summary.append('horizon=1')
        if 'rebalance_freq' in missing:
            existing_df['rebalance_freq'] = 5
            tag_summary.append('rebalance_freq=5')
        logging.info(f"Existing {metrics_file} lacks {missing}; treating all "
                     f"{len(existing_df)} rows as {', '.join(tag_summary)} for checkpoint lookup")
    elif missing:
        logging.warning(f"Existing metrics {metrics_file} missing id_cols {missing}; "
                        f"will recompute all")
        return set()
    completed = set(tuple(row) for row in existing_df[id_cols].itertuples(index=False, name=None))
    logging.info(f"Loaded {len(completed)} already-completed configs from {metrics_file}")
    return completed


def run_full_panel_regression(asset_class: str, region: str,
                                params: dict,
                                theme_groupings_df: pd.DataFrame,
                                subnarratives_to_include: List[str],
                                signal_feature_combos: List = None,
                                forecast_horizons: List[int] = None,
                                rebalance_frequencies: List[int] = None,
                                output_dir: str = None) -> Dict:
    """
    Run complete panel regression analysis for one asset class and region.

    Features are aggregated by subnarrative (not individual themes) to reduce
    dimensionality from ~628 features to ~56 features (28 subnarratives × 2 types).

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        theme_groupings_df: DataFrame mapping themes to subnarratives
        subnarratives_to_include: List of subnarratives to include as features
        signal_feature_combos: List of (name, kwargs) tuples for prepare_panel_data.
            Defaults to module-level SIGNAL_FEATURE_COMBOS so panel regression
            and panel logistic sweep the SAME signal datasets.
        forecast_horizons: List of return-forecasting horizons to sweep.
            Defaults to [1, 5]. Each horizon runs the full sweep independently
            and produces separate rows in the metrics DataFrame (distinguished
            by the ``horizon`` column). H=1 predicts next-day returns; H=5
            predicts the 5-day forward-sum return.
        rebalance_frequencies: List of portfolio rebalance frequencies (days)
            to sweep. Defaults to [5]. Each frequency runs the full sweep
            independently and produces separate rows (distinguished by the
            ``rebalance_freq`` column). R=1 = daily, R=5 = weekly.
        output_dir: If provided, checkpoint-load the existing metrics CSV in
            ``{output_dir}/metrics/panel_metrics_{asset_class}_{region}.csv``
            and skip any (feature_type, signal_combo, panel_type, reg_method,
            horizon, rebalance_freq) tuple already present. Enables incremental
            multi-horizon and multi-rebalance runs.

    Returns:
        Dictionary keyed by
        ``"{feature_type}_{combo}_{panel_type}_{reg_method}_h{H}_r{R}"`` with
        results for all newly-run configurations.
    """
    if signal_feature_combos is None:
        signal_feature_combos = SIGNAL_FEATURE_COMBOS
    if forecast_horizons is None:
        forecast_horizons = [1, 5]
    if rebalance_frequencies is None:
        rebalance_frequencies = [1, 5]

    if len(forecast_horizons) != len(rebalance_frequencies):
        raise ValueError(
            f"forecast_horizons and rebalance_frequencies must have the same length "
            f"(each horizon is paired with its matching rebalance frequency). "
            f"Got horizons={forecast_horizons}, rebalances={rebalance_frequencies}."
        )

    horizon_rebalance_pairs = list(zip(forecast_horizons, rebalance_frequencies))

    logging.info(f"Running panel regression for {asset_class} {region}")
    logging.info(f"Using {len(subnarratives_to_include)} subnarratives as features")
    logging.info(f"Sweeping {len(signal_feature_combos)} signal combos x 2 feature_types "
                 f"x {len(horizon_rebalance_pairs)} (horizon, rebalance) pairs {horizon_rebalance_pairs}")

    # Checkpoint: load existing metrics file (if any) to skip already-completed
    # (feature_type, signal_combo, panel_type, reg_method, horizon, rebalance_freq) tuples.
    id_cols = ['feature_type', 'signal_combo', 'panel_type', 'reg_method',
               'horizon', 'rebalance_freq']
    completed_configs = set()
    if output_dir is not None:
        metrics_file = os.path.join(output_dir, 'metrics',
                                     f"panel_metrics_{asset_class}_{region}.csv")
        completed_configs = _load_completed_configs(metrics_file, id_cols)

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              params['gdelt_subdir'], params['gdelt_snapped_subdir'], gdelt_file)

    returns_file = f"{asset_class}_fut_returns_{region}.csv"
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 params['trading_subdir'], returns_file)

    logging.info(f"Loading GDELT data from {gdelt_path}")
    gdelt_df = hlp.load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = hlp.load_returns_data(returns_path)

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)
    logging.info(f"Loading holidays data from {holidays_path}")
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

    vol_min_periods = max(63 // 2, 20)
    # .shift(1): vol used at panel-date t depends only on rets through t-1 to
    # avoid lookahead for late-closing countries whose rets[t] is not yet
    # realized at the regional snap time.
    vol_df = rets_df.rolling(window=63, min_periods=vol_min_periods).std().shift(1)

    results = {}

    feature_types = ['raw', 'standardized']
    panel_types = ['fixed', 'random']
    reg_methods = ['lasso', 'relaxed_lasso', 'elastic_net']

    returns_calendar = rets_df.index

    for horizon, matched_rebalance in horizon_rebalance_pairs:
        for feature_type in feature_types:
            for combo_name, combo_kwargs in signal_feature_combos:
                # prepare_panel_data depends only on (horizon, feature_type, combo);
                # rebalance_freq only affects backtest execution. So we prepare
                # panel_df once per (horizon, ft, combo) and reuse it for the
                # matched rebalance frequency. Each horizon is paired with exactly
                # one rebalance frequency (h=1→r=1, h=5→r=5).
                pending_configs = [
                    (matched_rebalance, pt, rm)
                    for pt in panel_types for rm in reg_methods
                    if (feature_type, combo_name, pt, rm, horizon, matched_rebalance) not in completed_configs
                ]
                if not pending_configs:
                    logging.info(f"Skipping (horizon={horizon}, rebalance={matched_rebalance}, "
                                 f"feature_type={feature_type}, combo={combo_name}): all "
                                 f"{len(panel_types) * len(reg_methods)} "
                                 f"configs already in checkpoint")
                    continue

                logging.info(f"Preparing panel data: horizon={horizon}, "
                             f"feature_type={feature_type}, combo={combo_name}")

                try:
                    panel_df = prepare_panel_data(
                        gdelt_df, rets_df,
                        theme_groupings_df=theme_groupings_df,
                        subnarratives_to_include=subnarratives_to_include,
                        feature_type=feature_type,
                        forecast_horizon=horizon,
                        **combo_kwargs
                    )
                except Exception as e:
                    logging.error(f"Error preparing panel data: {str(e)}")
                    import traceback
                    logging.error(traceback.format_exc())
                    continue

                X_cols = [c for c in panel_df.columns if c != 'Return']

                logging.info(f"Panel data shape: {panel_df.shape}")
                logging.info(f"Number of features: {len(X_cols)}")
                logging.info(f"Features: {X_cols[:10]}..." if len(X_cols) > 10 else f"Features: {X_cols}")

                for rebalance, panel_type, reg_method in pending_configs:
                    key = f"{feature_type}_{combo_name}_{panel_type}_{reg_method}_h{horizon}_r{rebalance}"
                    logging.info(f"Running: {key}")

                    try:
                        portfolio_rets, coef_history = run_panel_regression_backtest(
                            panel_df, X_cols, panel_type, reg_method,
                            burn_in_days=1260, retrain_freq=63,
                            vol_window=63, transaction_cost_bps=3.0,
                            is_holiday_df=is_holiday_df,
                            vol_df=vol_df,
                            rebalance_frequency=rebalance,
                            returns_calendar=returns_calendar,
                            rets_df=rets_df,
                            forecast_horizon=horizon,
                        )

                        if len(portfolio_rets.dropna()) > 0:
                            metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                        else:
                            metrics = pd.Series({'sharpe': np.nan})

                        results[key] = {
                            'portfolio_returns': portfolio_rets,
                            'coef_history': coef_history,
                            'metrics': metrics
                        }

                        logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                    except Exception as e:
                        logging.error(f"Error in {key}: {str(e)}")
                        import traceback
                        logging.error(traceback.format_exc())
                        results[key] = {'error': str(e)}

    return results


def save_panel_regression_results(results: Dict, asset_class: str, region: str,
                                    output_dir: str) -> pd.DataFrame:
    """
    Save panel regression results to files. Appends to any existing per-region
    metrics CSV so a multi-horizon incremental run can accumulate results across
    invocations (e.g., first pass runs horizon=1, second pass runs horizon=5).

    Args:
        results: Results dictionary. Keys are of the form
            ``"{feature_type}_{combo}_{panel_type}_{reg_method}_h{horizon}"``.
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results

    Returns:
        DataFrame with the full per-region metrics (existing + newly-run rows).
    """
    hlp.mkdir(output_dir)

    # Key format: f"{feature_type}_{combo_name}_{panel_type}_{reg_method}_h{H}_r{R}".
    # combo_name and reg_method may contain underscores (e.g., "cross_sectional",
    # "relaxed_lasso"), so parse against the known sets rather than splitting.
    # The suffix strippers use rpartition + isdigit check, which is safe even
    # when the base key contains "_r" (as in "relaxed_lasso") — the check fails
    # unless the suffix is purely digits, so no false hits.
    feature_type_set = {'raw', 'standardized', 'vol_scaled'}
    panel_type_set = {'fixed', 'random', 'pooled'}
    reg_method_set = {'lasso', 'relaxed_lasso', 'elastic_net'}

    def _parse_key(key: str):
        # Strip trailing _r{rebalance} suffix if present (default 5 for legacy).
        rebalance = 5
        if '_r' in key:
            base, sep, r_suffix = key.rpartition('_r')
            if sep and r_suffix.isdigit():
                rebalance = int(r_suffix)
                key = base
        # Strip trailing _h{horizon} suffix if present (default 1 for legacy).
        horizon = 1
        if '_h' in key:
            base, sep, h_suffix = key.rpartition('_h')
            if sep and h_suffix.isdigit():
                horizon = int(h_suffix)
                key = base
        for ft in feature_type_set:
            if key.startswith(ft + '_'):
                rest = key[len(ft) + 1:]
                for rm in reg_method_set:
                    if rest.endswith('_' + rm):
                        middle = rest[:-(len(rm) + 1)]
                        for pt in panel_type_set:
                            if middle.endswith('_' + pt):
                                combo = middle[:-(len(pt) + 1)]
                                return ft, combo, pt, rm, horizon, rebalance
        return None, None, None, None, horizon, rebalance

    metrics_list = []
    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].copy()
            ft, combo, pt, rm, horizon, rebalance = _parse_key(key)
            metrics['asset_class'] = asset_class
            metrics['region'] = region
            metrics['feature_type'] = ft
            metrics['signal_combo'] = combo
            metrics['panel_type'] = pt
            metrics['reg_method'] = rm
            metrics['horizon'] = horizon
            metrics['rebalance_freq'] = rebalance
            metrics_list.append(metrics)

    metrics_dir = os.path.join(output_dir, 'metrics')
    coef_dir = os.path.join(output_dir, 'coef_history')
    returns_dir = os.path.join(output_dir, 'returns')
    hlp.mkdir(metrics_dir)
    hlp.mkdir(coef_dir)
    hlp.mkdir(returns_dir)

    id_cols = ['asset_class', 'region', 'feature_type', 'signal_combo',
               'panel_type', 'reg_method', 'horizon', 'rebalance_freq']
    metrics_file = os.path.join(metrics_dir, f"panel_metrics_{asset_class}_{region}.csv")

    metrics_df = pd.DataFrame()
    if metrics_list:
        new_metrics_df = pd.DataFrame(metrics_list)
        col_order = id_cols + [c for c in new_metrics_df.columns if c not in id_cols]
        new_metrics_df = new_metrics_df[col_order]

        # Merge with any existing metrics file (checkpoint-aware append).
        if os.path.exists(metrics_file):
            try:
                existing_df = pd.read_csv(metrics_file)
                missing = [c for c in id_cols if c not in existing_df.columns]
                # Legacy files pre-date the horizon and/or rebalance_freq
                # columns. Auto-tag with the (only) values used before each
                # column was introduced: horizon=1 (H=1 was the only regime
                # pre-schema-change), rebalance_freq=5 (weekly was the only
                # regime pre-schema-change). Safe as long as no future run
                # writes a file with only some of the id_cols and different
                # implicit values — which the code cannot do.
                legacy_tags_only = set(missing).issubset({'horizon', 'rebalance_freq'})
                if legacy_tags_only and missing:
                    tag_summary = []
                    if 'horizon' in missing:
                        existing_df['horizon'] = 1
                        tag_summary.append('horizon=1')
                    if 'rebalance_freq' in missing:
                        existing_df['rebalance_freq'] = 5
                        tag_summary.append('rebalance_freq=5')
                    logging.info(f"Existing {metrics_file} lacks {missing}; "
                                 f"treating all {len(existing_df)} rows as "
                                 f"{', '.join(tag_summary)} for merge")
                    missing = []
                if not missing:
                    # Drop any existing rows that we are recomputing (matched on id_cols).
                    merge_keys = new_metrics_df[id_cols].apply(tuple, axis=1).tolist()
                    existing_keys = existing_df[id_cols].apply(tuple, axis=1)
                    existing_df = existing_df[~existing_keys.isin(merge_keys)]
                    metrics_df = pd.concat([existing_df, new_metrics_df], ignore_index=True)
                    logging.info(f"Appended {len(new_metrics_df)} new rows to {len(existing_df)} "
                                 f"existing rows in {metrics_file}")
                else:
                    logging.warning(f"Existing {metrics_file} missing id_cols {missing}; overwriting")
                    metrics_df = new_metrics_df
            except Exception as e:
                logging.warning(f"Could not merge with existing metrics: {e}; overwriting")
                metrics_df = new_metrics_df
        else:
            metrics_df = new_metrics_df

        # Re-order columns so id_cols come first.
        col_order = id_cols + [c for c in metrics_df.columns if c not in id_cols]
        metrics_df = metrics_df[col_order]
        metrics_df.to_csv(metrics_file, index=False)
        logging.info(f"Saved metrics to {metrics_file}")
    elif os.path.exists(metrics_file):
        # No new results — return existing file's contents so the parent
        # sees the accumulated per-region metrics for its combined CSV.
        metrics_df = pd.read_csv(metrics_file)
        # Auto-tag legacy rows so the parent's aggregated CSV has a consistent
        # schema across regions.
        if 'horizon' not in metrics_df.columns:
            metrics_df['horizon'] = 1
        if 'rebalance_freq' not in metrics_df.columns:
            metrics_df['rebalance_freq'] = 5

    for key, result in results.items():
        if 'error' not in result and 'coef_history' in result:
            # key already contains the _h{horizon} suffix, so per-config files
            # are naturally horizon-distinct.
            safe_key = key.replace('.', '_')
            coef_file = os.path.join(coef_dir, f"coef_history_{safe_key}_{asset_class}_{region}.csv")
            result['coef_history'].to_csv(coef_file, index=False)

            rets_file = os.path.join(returns_dir, f"returns_{safe_key}_{asset_class}_{region}.csv")
            result['portfolio_returns'].to_csv(rets_file)

    return metrics_df


def process_asset_region_panel(asset_class: str, region: str, params: dict,
                                theme_groupings_df: pd.DataFrame,
                                subnarratives_to_include: List[str],
                                output_base: str, log_dir: str,
                                worker_log: bool = True,
                                forecast_horizons: List[int] = None,
                                rebalance_frequencies: List[int] = None,
                                ) -> Optional[pd.DataFrame]:
    """
    Run the full panel regression for a single (asset_class, region) combination.

    Designed to be a self-contained unit of work that can be dispatched to a
    ProcessPoolExecutor worker. Per-region output files are written here since
    each worker has an exclusive subdirectory (output_base/{asset_class}_{region})
    and cannot collide with peers. Returns the per-region metrics DataFrame so
    the parent can concatenate cross-region results.

    Args:
        asset_class: 'bond' or 'equity'.
        region: 'americas', 'europe', or 'apac'.
        params: Parameters dictionary from PARAMS.yaml.
        theme_groupings_df: Theme groupings DataFrame.
        subnarratives_to_include: Subnarrative names to include as features.
        output_base: Root output directory (data/processed/panel_regression).
        log_dir: Directory in which to write the worker log file.
        worker_log: If True, redirect logging to a per-worker log file. Set
            to False when running in the parent process (n_cores=1) so we
            keep the parent's existing run_panel_regression.log handler.

    Returns:
        Per-region metrics DataFrame, or None on failure.
    """
    if worker_log:
        log_filename = f"run_panel_regression_{asset_class}_{region}.log"
        hlp.setup_logging(log_filename, log_dir=log_dir)
        # Drop the StreamHandler so N concurrent workers don't all spam the
        # parent's stderr alongside its tqdm bar. Per-worker file logs still
        # capture everything; tail them to follow progress.
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)

    logging.info(f"{'='*60}")
    logging.info(f"Processing {asset_class} - {region}")
    logging.info(f"{'='*60}")

    output_dir = os.path.join(output_base, f"{asset_class}_{region}")

    try:
        results = run_full_panel_regression(
            asset_class, region, params,
            theme_groupings_df=theme_groupings_df,
            subnarratives_to_include=subnarratives_to_include,
            forecast_horizons=forecast_horizons,
            rebalance_frequencies=rebalance_frequencies,
            output_dir=output_dir,
        )
        metrics_df = save_panel_regression_results(results, asset_class, region, output_dir)
        return metrics_df if len(metrics_df) > 0 else None
    except Exception as e:
        logging.error(f"Error processing {asset_class} {region}: {str(e)}")
        logging.error(traceback.format_exc())
        return None


def parse_args() -> argparse.Namespace:
    """Parse CLI args. --n_cores sets outer-loop parallelism; --horizons and --rebalances select what to sweep."""
    parser = argparse.ArgumentParser(description="Run panel regression analysis.")
    parser.add_argument(
        '--n_cores', type=int, default=DEFAULT_N_CORES,
        help=(f"Number of worker processes to use across (asset_class, region) "
              f"combinations (default: {DEFAULT_N_CORES}). Set to 1 to run "
              f"sequentially in the parent process (useful for debugging).")
    )
    parser.add_argument(
        '--horizons', type=int, nargs='+', default=[1, 5],
        help=("Return-forecasting horizons to sweep (default: 1 5). Each horizon "
              "runs the full sweep independently. Checkpointing skips tuples already "
              "in the per-region metrics CSV, so e.g. --horizons 5 after a completed "
              "horizon=1 run only computes the horizon=5 rows and appends.")
    )
    parser.add_argument(
        '--rebalances', type=int, nargs='+', default=[1, 5],
        help=("Portfolio rebalance frequencies paired with --horizons (default: 1 5). "
              "rebalances[i] is paired with horizons[i], so h=1 uses daily rebalance "
              "and h=5 uses weekly rebalance. Must have the same length as --horizons. "
              "Checkpointing keys are (feature_type, signal_combo, panel_type, "
              "reg_method, horizon, rebalance_freq).")
    )
    return parser.parse_args()


def main():
    """Main function to run panel regression for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_panel_regression.log')

    args = parse_args()
    n_cores = max(1, int(args.n_cores))
    forecast_horizons = list(args.horizons)
    rebalance_frequencies = list(args.rebalances)

    logging.info("Starting Panel Regression Analysis")
    logging.info("Using subnarratives (not individual themes) as features")
    logging.info(f"Worker processes: {n_cores}")
    logging.info(f"Forecast horizons: {forecast_horizons}")
    logging.info(f"Rebalance frequencies: {rebalance_frequencies}")

    PARAMS = hlp.get_params()

    theme_groupings_df = load_theme_to_subnarrative_mapping(PARAMS)
    subnarratives_to_include = load_subnarratives_to_include(PARAMS)

    logging.info(f"Loaded {len(theme_groupings_df)} theme-to-subnarrative mappings")
    logging.info(f"Including {len(subnarratives_to_include)} subnarratives as features")
    logging.info(f"Subnarratives: {subnarratives_to_include}")

    asset_classes = ['bond', 'equity']
    regions = ['americas', 'europe', 'apac']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'panel_regression')
    hlp.mkdir(output_base)

    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])
    hlp.mkdir(log_dir)

    all_metrics_list = []

    combos_list = list(itertools.product(asset_classes, regions))
    # Cap workers at the number of (asset_class, region) tasks: extra workers
    # would idle since the only unit of parallelism is the outer combo.
    effective_n_cores = min(n_cores, len(combos_list))

    if effective_n_cores <= 1:
        logging.info("Running sequentially in the parent process (n_cores<=1)")
        for asset_class, region in tqdm(combos_list,
                                         desc="Processing asset/region combinations"):
            metrics_df = process_asset_region_panel(
                asset_class, region, PARAMS, theme_groupings_df,
                subnarratives_to_include, output_base, log_dir,
                worker_log=False,
                forecast_horizons=forecast_horizons,
                rebalance_frequencies=rebalance_frequencies,
            )
            if metrics_df is not None:
                all_metrics_list.append(metrics_df)
    else:
        logging.info(f"Dispatching {len(combos_list)} combos to {effective_n_cores} workers")
        with ProcessPoolExecutor(max_workers=effective_n_cores) as executor:
            future_to_combo_dict = {
                executor.submit(
                    process_asset_region_panel, asset_class, region, PARAMS,
                    theme_groupings_df, subnarratives_to_include,
                    output_base, log_dir, True, forecast_horizons, rebalance_frequencies,
                ): (asset_class, region)
                for asset_class, region in combos_list
            }

            for future in tqdm(as_completed(future_to_combo_dict),
                                total=len(future_to_combo_dict),
                                desc="Processing asset/region combinations"):
                asset_class, region = future_to_combo_dict[future]
                try:
                    metrics_df = future.result()
                    if metrics_df is not None:
                        all_metrics_list.append(metrics_df)
                        logging.info(
                            f"Completed {asset_class} {region}: "
                            f"{len(metrics_df)} configs"
                        )
                except Exception as e:
                    logging.error(f"Worker failed for {asset_class} {region}: {str(e)}")
                    logging.error(traceback.format_exc())

    if all_metrics_list:
        combined_metrics_df = pd.concat(all_metrics_list, ignore_index=True)
        combined_metrics_df = combined_metrics_df.sort_values('sharpe', ascending=False)
        combined_file = os.path.join(output_base, "all_panel_regression_results.csv")
        combined_metrics_df.to_csv(combined_file, index=False)
        logging.info(f"Saved combined results to {combined_file}")
        logging.info(f"Top 10 configurations by Sharpe ratio:")
        logging.info(combined_metrics_df.head(10).to_string())

    hlp.print_completed_time(start_time)
    logging.info("Panel Regression Analysis Complete")


if __name__ == "__main__":
    main()
