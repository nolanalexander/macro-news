import pandas as pd
import numpy as np
import logging
import os
import time
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
import itertools
import warnings
from sklearn.linear_model import Lasso, ElasticNet, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import statsmodels.api as sm

import helpers as hlp
import portfolio_metrics as pm

warnings.filterwarnings('ignore', category=RuntimeWarning)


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


def load_gdelt_theme_data(gdelt_path: str) -> pd.DataFrame:
    """
    Load GDELT per-theme data from CSV file.

    Args:
        gdelt_path: Path to GDELT per-theme CSV file

    Returns:
        DataFrame with GDELT data
    """
    gdelt_df = pd.read_csv(gdelt_path)
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime'])
    return gdelt_df


def load_returns_data(returns_path: str) -> pd.DataFrame:
    """
    Load returns data from CSV file.

    Args:
        returns_path: Path to returns CSV file

    Returns:
        DataFrame with returns, date index and country columns
    """
    rets_df = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    return rets_df


def compute_polarity(pos_sent: pd.Series, neg_sent: pd.Series,
                     pos_vol: pd.Series, neg_vol: pd.Series) -> pd.Series:
    """Compute polarity = pos_sent * pos_vol + neg_sent * neg_vol."""
    return pos_sent * pos_vol + neg_sent * neg_vol


def compute_volume_chg(pos_vol: pd.Series, neg_vol: pd.Series,
                       neutral_vol: pd.Series) -> pd.Series:
    """Compute volume change as percentage change of total volume."""
    total_vol = pos_vol + neg_vol + neutral_vol
    return total_vol.pct_change()


def prepare_panel_data(gdelt_df: pd.DataFrame, rets_df: pd.DataFrame,
                        theme_groupings_df: pd.DataFrame,
                        subnarratives_to_include: List[str],
                        feature_type: str = 'raw',
                        vol_window: int = 63) -> pd.DataFrame:
    """
    Prepare panel data for regression with subnarratives as features.

    Features are aggregated by subnarrative, not individual themes, to reduce
    dimensionality and improve regularization effectiveness.

    Args:
        gdelt_df: GDELT per-theme DataFrame
        rets_df: Returns DataFrame
        theme_groupings_df: DataFrame mapping themes to subnarratives
        subnarratives_to_include: List of subnarratives to include as features
        feature_type: 'raw', 'vol_scaled', or 'standardized'
        vol_window: Window for volatility/standardization

    Returns:
        Panel DataFrame with country-date index and subnarrative features
    """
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

    gdelt_agg = gdelt_df.groupby(['Datetime', 'Country', 'Subnarrative']).agg({
        'Positive_Sentiment': 'mean',
        'Negative_Sentiment': 'mean',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum'
    }).reset_index()

    gdelt_agg['polarity'] = compute_polarity(
        gdelt_agg['Positive_Sentiment'],
        gdelt_agg['Negative_Sentiment'],
        gdelt_agg['Positive_Volume'],
        gdelt_agg['Negative_Volume']
    )

    gdelt_agg['total_volume'] = (gdelt_agg['Positive_Volume'] +
                                  gdelt_agg['Negative_Volume'] +
                                  gdelt_agg['Neutral_Volume'])

    gdelt_agg = gdelt_agg.sort_values(['Country', 'Subnarrative', 'Datetime'])
    gdelt_agg['volume_chg'] = gdelt_agg.groupby(['Country', 'Subnarrative'])['total_volume'].pct_change()

    polarity_pivot = gdelt_agg.pivot_table(
        index=['Datetime', 'Country'], columns='Subnarrative', values='polarity', aggfunc='first'
    )
    volume_chg_pivot = gdelt_agg.pivot_table(
        index=['Datetime', 'Country'], columns='Subnarrative', values='volume_chg', aggfunc='first'
    )

    polarity_pivot.columns = [f'polarity_{s}' for s in polarity_pivot.columns]
    volume_chg_pivot.columns = [f'volume_chg_{s}' for s in volume_chg_pivot.columns]

    panel_df = pd.concat([polarity_pivot, volume_chg_pivot], axis=1)

    if feature_type == 'vol_scaled':
        panel_df = panel_df.reset_index()
        for col in [c for c in panel_df.columns if c not in ['Datetime', 'Country']]:
            rolling_vol = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).std()
            )
            panel_df[col] = panel_df[col] / rolling_vol
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    elif feature_type == 'standardized':
        panel_df = panel_df.reset_index()
        for col in [c for c in panel_df.columns if c not in ['Datetime', 'Country']]:
            rolling_mean = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).mean()
            )
            rolling_std = panel_df.groupby('Country')[col].transform(
                lambda x: x.rolling(window=vol_window, min_periods=vol_window).std()
            )
            panel_df[col] = (panel_df[col] - rolling_mean) / rolling_std
        panel_df = panel_df.set_index(['Datetime', 'Country'])

    rets_long = rets_df.stack().reset_index()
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

    logging.info(f"Panel data prepared with {len([c for c in panel_df.columns if c != 'Return'])} features")

    return panel_df


def apply_fixed_effects(panel_df: pd.DataFrame, X_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply within transformation for fixed effects (demean within entity).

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


def apply_random_effects(panel_df: pd.DataFrame, X_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply quasi-demeaning for random effects (GLS transformation).

    Args:
        panel_df: Panel DataFrame with multi-index (date, country)
        X_cols: Feature column names

    Returns:
        Tuple of (quasi-demeaned X DataFrame, quasi-demeaned y Series)
    """
    panel_df = panel_df.copy()

    country_counts = panel_df.groupby('Country').size()
    T_bar = country_counts.mean()

    overall_var = panel_df['Return'].var()
    between_var = panel_df.groupby('Country')['Return'].mean().var()
    within_var = max(overall_var - between_var, 0.001)

    theta = 1 - np.sqrt(within_var / (within_var + T_bar * between_var))
    theta = np.clip(theta, 0, 1)

    country_means = panel_df.groupby('Country')[X_cols + ['Return']].transform('mean')
    overall_means = panel_df[X_cols + ['Return']].mean()

    X_quasi = panel_df[X_cols] - theta * country_means[X_cols] + theta * overall_means[X_cols]
    y_quasi = panel_df['Return'] - theta * country_means['Return'] + theta * overall_means['Return']

    return X_quasi, y_quasi


def fit_lasso(X: np.ndarray, y: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Fit LASSO regression."""
    model = Lasso(alpha=alpha, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    return model.coef_


def fit_relaxed_lasso(X: np.ndarray, y: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """
    Fit Relaxed LASSO (LASSO for selection, OLS on selected features).
    """
    lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lasso.fit(X, y)

    selected = np.abs(lasso.coef_) > 1e-6
    if selected.sum() == 0:
        return lasso.coef_

    ols = LinearRegression()
    ols.fit(X[:, selected], y)

    coef = np.zeros(X.shape[1])
    coef[selected] = ols.coef_

    return coef


def fit_elastic_net(X: np.ndarray, y: np.ndarray, alpha: float = 0.01,
                    l1_ratio: float = 0.5) -> np.ndarray:
    """Fit Elastic Net regression."""
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    return model.coef_


def scad_penalty(theta: float, lam: float, a: float = 3.7) -> float:
    """
    SCAD penalty function.
    """
    theta_abs = np.abs(theta)
    if theta_abs <= lam:
        return lam * theta_abs
    elif theta_abs <= a * lam:
        return (2 * a * lam * theta_abs - theta_abs**2 - lam**2) / (2 * (a - 1))
    else:
        return lam**2 * (a + 1) / 2


def fit_scad(X: np.ndarray, y: np.ndarray, alpha: float = 0.01,
              a: float = 3.7, max_iter: int = 100, tol: float = 1e-4) -> np.ndarray:
    """
    Fit SCAD regression using iterative reweighted LASSO.
    """
    lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lasso.fit(X, y)
    coef = lasso.coef_.copy()

    for iteration in range(max_iter):
        old_coef = coef.copy()

        weights = np.ones(len(coef))
        for j, c in enumerate(coef):
            c_abs = np.abs(c) + 1e-8
            if c_abs <= alpha:
                weights[j] = 1.0
            elif c_abs <= a * alpha:
                weights[j] = (a * alpha - c_abs) / ((a - 1) * alpha * c_abs)
            else:
                weights[j] = 1e-8

        X_weighted = X * np.sqrt(weights)
        lasso = Lasso(alpha=alpha, max_iter=10000, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso.fit(X_weighted, y)
        coef = lasso.coef_ / (np.sqrt(weights) + 1e-8)

        if np.max(np.abs(coef - old_coef)) < tol:
            break

    return coef


def time_series_cv_alpha(X: np.ndarray, y: np.ndarray, method: str,
                          alphas: List[float] = None, n_splits: int = 5) -> float:
    """
    Select optimal alpha using time-series cross-validation.

    Alpha range starts very low to allow more features to be selected.
    With ~56 features (subnarratives), lower alpha values are needed
    compared to 628 features (individual themes).

    Args:
        X: Feature matrix
        y: Target vector
        method: 'lasso', 'relaxed_lasso', 'elastic_net', or 'scad'
        alphas: List of alpha values to try
        n_splits: Number of CV splits

    Returns:
        Optimal alpha value
    """
    if alphas is None:
        alphas = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_alpha = alphas[0]
    best_score = -np.inf
    best_n_nonzero = 0

    for alpha in alphas:
        scores = []
        n_nonzero_list = []
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            if method == 'lasso':
                coef = fit_lasso(X_train, y_train, alpha)
            elif method == 'relaxed_lasso':
                coef = fit_relaxed_lasso(X_train, y_train, alpha)
            elif method == 'elastic_net':
                coef = fit_elastic_net(X_train, y_train, alpha)
            elif method == 'scad':
                coef = fit_scad(X_train, y_train, alpha)
            else:
                raise ValueError(f"Unknown method: {method}")

            n_nonzero_list.append(np.sum(np.abs(coef) > 1e-6))
            y_pred = X_val @ coef
            mse = np.mean((y_val - y_pred) ** 2)
            scores.append(-mse)

        mean_score = np.mean(scores)
        mean_n_nonzero = np.mean(n_nonzero_list)

        if mean_score > best_score:
            best_score = mean_score
            best_alpha = alpha
            best_n_nonzero = mean_n_nonzero

    logging.info(f"CV selected alpha={best_alpha:.2e}, avg n_nonzero={best_n_nonzero:.1f}")

    return best_alpha


def run_panel_regression_backtest(panel_df: pd.DataFrame, X_cols: List[str],
                                    panel_type: str, reg_method: str,
                                    burn_in_days: int = 756,
                                    retrain_freq: int = 63,
                                    vol_window: int = 63,
                                    transaction_cost_bps: float = 3.0) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Run panel regression backtest with rolling retraining.

    Args:
        panel_df: Panel DataFrame with features and returns
        X_cols: Feature column names
        panel_type: 'fixed' or 'random'
        reg_method: 'lasso', 'relaxed_lasso', 'elastic_net', or 'scad'
        burn_in_days: Minimum training period
        retrain_freq: Days between retraining
        vol_window: Window for volatility scaling
        transaction_cost_bps: Transaction cost in basis points

    Returns:
        Tuple of (portfolio returns, coefficients history DataFrame)
    """
    logging.info(f"Running panel regression: panel_type={panel_type}, method={reg_method}")

    all_dates = panel_df.index.get_level_values(0).unique().sort_values()
    countries = panel_df.index.get_level_values(1).unique()

    coef_history_list = []
    all_positions_list = []
    all_returns_list = []

    train_end_idx = burn_in_days

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        train_dates = all_dates[:train_end_idx]
        train_data = panel_df.loc[panel_df.index.get_level_values(0).isin(train_dates)]

        X_train = train_data[X_cols].values
        y_train = train_data['Return'].values

        X_train = np.nan_to_num(X_train, nan=0.0)

        valid_mask = ~np.isnan(y_train)
        X_train = X_train[valid_mask]
        y_train = y_train[valid_mask]

        if len(X_train) < 100:
            logging.warning(f"Insufficient training data at {train_end_date}")
            train_end_idx = test_end_idx
            continue

        scaler = StandardScaler()
        country_means_X = None
        country_means_y = None
        theta = None

        if panel_type == 'fixed':
            train_data_valid = train_data.iloc[valid_mask]
            country_means_X = train_data_valid.groupby('Country')[X_cols].mean()
            country_means_y = train_data_valid.groupby('Country')['Return'].mean()
            X_fe, y_fe = apply_fixed_effects(train_data_valid, X_cols)
            X_fe_values = np.nan_to_num(X_fe.values, nan=0.0)
            X_train_scaled = scaler.fit_transform(X_fe_values)
            X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
            y_train = y_fe.values
            valid_mask_fe = ~np.isnan(y_train)
            X_train_scaled = X_train_scaled[valid_mask_fe]
            y_train = y_train[valid_mask_fe]
        elif panel_type == 'random':
            train_data_valid = train_data.iloc[valid_mask]
            country_counts = train_data_valid.groupby('Country').size()
            T_bar = country_counts.mean()
            overall_var = train_data_valid['Return'].var()
            between_var = train_data_valid.groupby('Country')['Return'].mean().var()
            within_var = max(overall_var - between_var, 0.001)
            theta = 1 - np.sqrt(within_var / (within_var + T_bar * between_var))
            theta = np.clip(theta, 0, 1)
            country_means_X = train_data_valid.groupby('Country')[X_cols].mean()
            country_means_y = train_data_valid.groupby('Country')['Return'].mean()
            overall_means_X = train_data_valid[X_cols].mean()
            overall_mean_y = train_data_valid['Return'].mean()
            X_re, y_re = apply_random_effects(train_data_valid, X_cols)
            X_re_values = np.nan_to_num(X_re.values, nan=0.0)
            X_train_scaled = scaler.fit_transform(X_re_values)
            X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
            y_train = y_re.values
            valid_mask_re = ~np.isnan(y_train)
            X_train_scaled = X_train_scaled[valid_mask_re]
            y_train = y_train[valid_mask_re]
        else:
            X_train_scaled = scaler.fit_transform(X_train)
            X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)

        if len(X_train_scaled) < 50:
            train_end_idx = test_end_idx
            continue

        alpha = time_series_cv_alpha(X_train_scaled, y_train, reg_method)

        if reg_method == 'lasso':
            coef = fit_lasso(X_train_scaled, y_train, alpha)
        elif reg_method == 'relaxed_lasso':
            coef = fit_relaxed_lasso(X_train_scaled, y_train, alpha)
        elif reg_method == 'elastic_net':
            coef = fit_elastic_net(X_train_scaled, y_train, alpha)
        elif reg_method == 'scad':
            coef = fit_scad(X_train_scaled, y_train, alpha)

        coef_record = {
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'alpha': alpha,
            'n_nonzero': np.sum(np.abs(coef) > 1e-6)
        }
        for i, col in enumerate(X_cols):
            coef_record[col] = coef[i] if i < len(coef) else 0
        coef_history_list.append(coef_record)

        logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                     f"alpha={alpha:.4f}, n_nonzero={coef_record['n_nonzero']}")

        test_dates = all_dates[train_end_idx:test_end_idx]
        test_data = panel_df.loc[panel_df.index.get_level_values(0).isin(test_dates)]

        X_test = test_data[X_cols].values
        X_test = np.nan_to_num(X_test, nan=0.0)

        if panel_type == 'fixed' and country_means_X is not None:
            test_countries = test_data.index.get_level_values('Country')
            country_means_X_filled = country_means_X.fillna(0)
            for i, country in enumerate(test_countries):
                if country in country_means_X_filled.index:
                    X_test[i] = X_test[i] - country_means_X_filled.loc[country].values
        elif panel_type == 'random' and country_means_X is not None and theta is not None:
            test_countries = test_data.index.get_level_values('Country')
            overall_means_X = np.nan_to_num(train_data_valid[X_cols].mean().values, nan=0.0)
            country_means_X_filled = country_means_X.fillna(0)
            for i, country in enumerate(test_countries):
                if country in country_means_X_filled.index:
                    X_test[i] = X_test[i] - theta * country_means_X_filled.loc[country].values + theta * overall_means_X

        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        X_test_scaled = scaler.transform(X_test)
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        predictions = X_test_scaled @ coef

        test_data_with_pred = test_data.copy()
        test_data_with_pred['prediction'] = predictions

        for date in test_dates:
            day_data = test_data_with_pred.loc[date]
            if isinstance(day_data, pd.Series):
                day_data = day_data.to_frame().T

            pred_sorted = day_data['prediction'].sort_values()
            n = len(pred_sorted)

            pred_range = pred_sorted.max() - pred_sorted.min()
            if pred_range < 1e-10:
                all_positions_list.append({
                    'date': date,
                    **{c: 0.0 for c in countries}
                })
                all_returns_list.append({'date': date, 'return': 0.0})
                continue

            if n >= 4:
                q1 = n // 4
                long_countries = pred_sorted.index[-q1:]
                short_countries = pred_sorted.index[:q1]
            elif n >= 2:
                long_countries = [pred_sorted.index[-1]]
                short_countries = [pred_sorted.index[0]]
            else:
                continue

            positions = pd.Series(0.0, index=day_data.index.get_level_values('Country') if hasattr(day_data.index, 'get_level_values') else day_data.index)

            for c in long_countries:
                positions[c] = 1.0
            for c in short_countries:
                positions[c] = -1.0

            if abs(positions.sum()) > 0.01:
                pos_sum = positions[positions > 0].sum()
                neg_sum = abs(positions[positions < 0].sum())
                if pos_sum > neg_sum:
                    positions[positions > 0] *= neg_sum / pos_sum
                else:
                    positions[positions < 0] *= pos_sum / neg_sum

            total_abs = positions.abs().sum()
            if total_abs > 0:
                positions = positions / total_abs

            day_returns = day_data['Return']
            port_return = (positions * day_returns).sum()

            all_positions_list.append({
                'date': date,
                **{c: positions.get(c, 0) for c in countries}
            })
            all_returns_list.append({'date': date, 'return': port_return})

        train_end_idx = test_end_idx

    if not all_returns_list:
        return pd.Series(dtype=float), pd.DataFrame()

    returns_df = pd.DataFrame(all_returns_list)
    returns_df = returns_df.set_index('date')

    positions_df = pd.DataFrame(all_positions_list)
    positions_df = positions_df.set_index('date')

    position_changes = positions_df.diff().abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_returns = returns_df['return'] - tc_cost

    coef_history_df = pd.DataFrame(coef_history_list)

    return net_returns, coef_history_df


def run_full_panel_regression(asset_class: str, region: str,
                                params: dict,
                                theme_groupings_df: pd.DataFrame,
                                subnarratives_to_include: List[str]) -> Dict:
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

    Returns:
        Dictionary with results for all panel/method combinations
    """
    logging.info(f"Running panel regression for {asset_class} {region}")
    logging.info(f"Using {len(subnarratives_to_include)} subnarratives as features")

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
    gdelt_df = load_gdelt_theme_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = load_returns_data(returns_path)

    results = {}

    feature_types = ['raw', 'vol_scaled', 'standardized']
    panel_types = ['fixed', 'random']
    reg_methods = ['lasso', 'relaxed_lasso', 'elastic_net']

    for feature_type in feature_types:
        logging.info(f"Preparing panel data with feature_type={feature_type}")

        try:
            panel_df = prepare_panel_data(
                gdelt_df, rets_df,
                theme_groupings_df=theme_groupings_df,
                subnarratives_to_include=subnarratives_to_include,
                feature_type=feature_type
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

        for panel_type in panel_types:
            for reg_method in reg_methods:
                key = f"{feature_type}_{panel_type}_{reg_method}"
                logging.info(f"Running: {key}")

                try:
                    portfolio_rets, coef_history = run_panel_regression_backtest(
                        panel_df, X_cols, panel_type, reg_method,
                        burn_in_days=756, retrain_freq=63,
                        vol_window=63, transaction_cost_bps=3.0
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
                                    output_dir: str) -> None:
    """
    Save panel regression results to files.

    Args:
        results: Results dictionary
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results
    """
    hlp.mkdir(output_dir)

    metrics_list = []
    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].copy()
            metrics['config'] = key
            metrics_list.append(metrics)

    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.set_index('config')
        metrics_file = os.path.join(output_dir, f"panel_metrics_{asset_class}_{region}.csv")
        metrics_df.to_csv(metrics_file)
        logging.info(f"Saved metrics to {metrics_file}")

    for key, result in results.items():
        if 'error' not in result and 'coef_history' in result:
            safe_key = key.replace('.', '_')
            coef_file = os.path.join(output_dir, f"coef_history_{safe_key}_{asset_class}_{region}.csv")
            result['coef_history'].to_csv(coef_file, index=False)

            rets_file = os.path.join(output_dir, f"returns_{safe_key}_{asset_class}_{region}.csv")
            result['portfolio_returns'].to_csv(rets_file)


def main():
    """Main function to run panel regression for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_panel_regression.log')

    logging.info("Starting Panel Regression Analysis")
    logging.info("Using subnarratives (not individual themes) as features")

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

    for asset_class, region in tqdm(list(itertools.product(asset_classes, regions)),
                                     desc="Processing asset/region combinations"):
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing {asset_class} - {region}")
        logging.info(f"{'='*60}")

        output_dir = os.path.join(output_base, f"{asset_class}_{region}")

        try:
            results = run_full_panel_regression(
                asset_class, region, PARAMS,
                theme_groupings_df=theme_groupings_df,
                subnarratives_to_include=subnarratives_to_include
            )
            save_panel_regression_results(results, asset_class, region, output_dir)

        except Exception as e:
            logging.error(f"Error processing {asset_class} {region}: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

    hlp.print_completed_time(start_time)
    logging.info("Panel Regression Analysis Complete")


if __name__ == "__main__":
    main()
