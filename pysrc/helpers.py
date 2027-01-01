"""Utility helpers reused across the project."""
import logging
import os
import time
from pathlib import Path

import pandas as pd
import numpy as np
import yaml


def mkdir(file_path):
    """Create ``file_path`` if it does not exist."""
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    return True


def filter_zeros(x: pd.Series, drop_nans=True) -> pd.Series:
    """Drop entries that are (near-)zero; optionally drop NaN too."""
    if drop_nans:
        return x[~np.isclose(x, 0) & ~pd.isnull(x)].copy()
    return x[~np.isclose(x, 0)].copy()


def cont_to_binary(x: pd.Series, lb_cutoff=0, ub_cutoff=0, down=-1, no_cond_fill=0) -> pd.Series:
    """Discretize ``x``: ``>ub_cutoff`` → 1, ``<lb_cutoff`` → ``down``, else ``no_cond_fill``."""
    down_cond = ~x.isna() & (x < lb_cutoff)
    up_cond = ~x.isna() & (x > ub_cutoff)
    x_binary = (pd.Series(0, dtype='int8', index=x.index) if len(x.shape) < 2 else
                pd.DataFrame(0, dtype='int8', index=x.index, columns=x.columns))
    x_binary[down_cond] = down
    x_binary[up_cond] = 1
    x_binary[~down_cond & ~up_cond] = no_cond_fill
    return x_binary

def get_params(params_file: str = 'PARAMS.yaml') -> dict:
    """Load PARAMS.yaml as a dict."""
    project_root = Path(__file__).parent.parent
    params_path = project_root / params_file
    if not params_path.exists():
        raise FileNotFoundError(f"PARAMS.yaml not found at {params_path}")
    with open(params_path, 'r') as f:
        return yaml.safe_load(f)


def setup_logging(log_filename: str, log_dir: str = None) -> None:
    """Configure root logging to write to ``log_dir/log_filename`` (and stderr).

    log_dir defaults to the project log directory from PARAMS.yaml.
    """
    if log_dir is None:
        params = get_params()
        log_dir = os.path.join(params['base_dir'], params['log_dir'])

    mkdir(log_dir)
    log_path = os.path.join(log_dir, log_filename)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler()
        ],
        force=True
    )
    logging.info(f"Logging to {log_path}")

def aggregate_gdelt_volume_weighted(gdelt_df: pd.DataFrame,
                                     group_cols: list) -> pd.DataFrame:
    """Volume-weighted aggregation of GDELT sentiment within ``group_cols``.

        agg_pos_sent = sum(pos_sent_i * pos_vol_i) / sum(pos_vol_i)
        agg_pos_vol  = sum(pos_vol_i)

    Negative side is symmetric; Neutral_Volume is summed.

    Args:
        gdelt_df: GDELT DataFrame with Positive_Sentiment, Negative_Sentiment,
            Positive_Volume, Negative_Volume, Neutral_Volume plus the group keys.
        group_cols: Columns to group by (e.g. ['Datetime', 'Country']).

    Returns:
        DataFrame with the same five GDELT columns, volume-weighted; also
        includes *_Std columns for cross-row sentiment dispersion.
    """
    working_df = gdelt_df.copy()
    working_df['_pos_contrib'] = working_df['Positive_Sentiment'] * working_df['Positive_Volume']
    working_df['_neg_contrib'] = working_df['Negative_Sentiment'] * working_df['Negative_Volume']

    agg_df = working_df.groupby(group_cols).agg({
        '_pos_contrib': 'sum',
        '_neg_contrib': 'sum',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum',
        'Positive_Sentiment': 'std',
        'Negative_Sentiment': 'std',
    }).rename(columns={
        'Positive_Sentiment': 'Positive_Sentiment_Std',
        'Negative_Sentiment': 'Negative_Sentiment_Std',
    }).reset_index()

    pos_vol_safe_srs = agg_df['Positive_Volume'].replace(0, np.nan)
    neg_vol_safe_srs = agg_df['Negative_Volume'].replace(0, np.nan)
    agg_df['Positive_Sentiment'] = (agg_df['_pos_contrib'] / pos_vol_safe_srs).fillna(0)
    agg_df['Negative_Sentiment'] = (agg_df['_neg_contrib'] / neg_vol_safe_srs).fillna(0)
    agg_df['Positive_Sentiment_Std'] = agg_df['Positive_Sentiment_Std'].fillna(0)
    agg_df['Negative_Sentiment_Std'] = agg_df['Negative_Sentiment_Std'].fillna(0)

    agg_df = agg_df.drop(columns=['_pos_contrib', '_neg_contrib'])

    return agg_df


def compute_re_theta(panel_df: pd.DataFrame,
                      return_col: str = 'Return') -> tuple:
    """Swamy-Arora theta for RE quasi-demeaning on an unbalanced panel. Returns (theta, T_bar).

    theta = 1 - sigma_e / sqrt(sigma_e^2 + T_bar * sigma_u^2), with sigma_u^2
    corrected for the sigma_e^2 / T_bar bias in var(country_means). T_bar is
    the harmonic mean of T_i. Falls back to theta=0 (pooled OLS) when
    sigma_u^2 is non-positive or unidentified.
    """
    country_counts_srs = panel_df.groupby('Country').size()
    n_countries = country_counts_srs.size
    T_bar = float(n_countries / (1.0 / country_counts_srs).sum()) if n_countries > 0 else 0.0

    residuals_srs = panel_df[return_col] - panel_df.groupby('Country')[return_col].transform('mean')
    # Unbiased within-residual variance divides by N - n_countries, not pandas' N - 1.
    residuals_clean_srs = residuals_srs.dropna()
    within_dof = max(1, len(residuals_clean_srs) - n_countries)
    within_var = float((residuals_clean_srs ** 2).sum()) / within_dof if len(residuals_clean_srs) > 0 else np.nan
    if pd.isna(within_var) or within_var <= 0:
        logging.info(f"compute_re_theta: within_var undefined ({within_var}); "
                     f"falling back to pooled OLS")
        return 0.0, T_bar

    between_var_raw = panel_df.groupby('Country')[return_col].mean().var()
    between_var = max(between_var_raw - within_var / T_bar, 0.0) if pd.notna(between_var_raw) else 0.0

    if between_var > 0:
        theta = 1 - np.sqrt(within_var / (within_var + T_bar * between_var))
    else:
        theta = 0.0
    theta = float(np.clip(theta, 0.0, 1.0))

    if theta == 0.0:
        logging.info(f"compute_re_theta: theta=0 (pooled OLS fallback) — "
                     f"between_var={between_var:.3e}, within_var={within_var:.3e}, T_bar={T_bar:.1f}")
    else:
        logging.info(f"compute_re_theta: theta={theta:.4f}, T_bar={T_bar:.1f}")

    return theta, T_bar


def fit_transform_standardize_nan_aware(X: np.ndarray) -> tuple:
    """Column-wise standardize, ignoring NaN. Returns (X_scaled, col_means, col_stds).

    NaN entries fill with the column mean (so they map to 0 post-centering). Zero-std
    columns get std=1 to avoid division by zero.
    """
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    col_stds = np.nanstd(X, axis=0, ddof=1)
    col_stds = np.where(np.isnan(col_stds) | (col_stds == 0), 1.0, col_stds)
    X_filled = np.where(np.isnan(X), col_means, X)
    X_scaled = (X_filled - col_means) / col_stds
    return X_scaled, col_means, col_stds


def transform_standardize_nan_aware(X: np.ndarray, col_means: np.ndarray,
                                     col_stds: np.ndarray) -> np.ndarray:
    """Apply standardization fit by fit_transform_standardize_nan_aware to new data."""
    X_filled = np.where(np.isnan(X), col_means, X)
    return (X_filled - col_means) / col_stds


def load_gdelt_data(gdelt_path: str) -> pd.DataFrame:
    """Load GDELT from CSV, falling back to a .csv.xz companion if present (pandas infers compression)."""
    if not os.path.exists(gdelt_path):
        xz_path = gdelt_path + '.xz'
        if os.path.exists(xz_path):
            gdelt_path = xz_path
    gdelt_df = pd.read_csv(gdelt_path)
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime'])
    return gdelt_df


def load_returns_data(returns_path: str) -> pd.DataFrame:
    """Load a returns CSV with a parsed-date index and country columns."""
    return pd.read_csv(returns_path, index_col=0, parse_dates=True)


def compute_polarity(pos_sent: pd.Series, neg_sent: pd.Series,
                     pos_vol: pd.Series, neg_vol: pd.Series) -> pd.Series:
    """polarity = pos_sent * pos_vol + neg_sent * neg_vol. neg_sent must be signed negative."""
    return pos_sent * pos_vol + neg_sent * neg_vol


def print_completed_time(start_time: float) -> None:
    """Log elapsed time since ``start_time`` in the largest unit that keeps a readable magnitude."""
    elapsed = time.time() - start_time
    if elapsed < 1:
        logging.info(f"Completed in {elapsed:.2f} seconds")
    elif elapsed < 3600:
        logging.info(f"Completed in {elapsed / 60:.2f} minutes")
    else:
        logging.info(f"Completed in {elapsed / 3600:.2f} hours")