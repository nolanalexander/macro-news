import pandas as pd
import numpy as np
import os
import logging
import yaml
import time
from pathlib import Path
from xbbg import blp

'''
Utility functions used across many files
'''

def get_bbg_data(bloomberg_code, flds, start_date=None, end_date=None, drop_flds=False, max_attempts=1):
    """
    Fetch Bloomberg data for given tickers and fields.

    Args:
        bloomberg_code: Single ticker string or list of tickers
        flds: Field(s) to fetch (e.g., 'PX_LAST', ['PX_OPEN', 'PX_LAST'])
        start_date: Start date for historical data
        end_date: End date for historical data
        drop_flds: Whether to drop field level from multi-index columns
        max_attempts: Number of retry attempts for missing tickers

    Returns:
        DataFrame with Bloomberg data
    """

    logging.debug("flds: " + str(flds))
    is_mult_tickers = type(bloomberg_code) in [list, pd.Series, np.array]

    if start_date is None and end_date is None:
        try:
            h1 = blp.bdp(tickers=bloomberg_code, flds=flds)
        except Exception as e:
            logging.error("Error getting Bloomberg details for ", bloomberg_code, ": " + str(e))
            return None
        return h1

    try:
        h1 = blp.bdh(tickers=bloomberg_code, flds=flds, start_date=start_date, end_date=end_date, QuoteType='P')
    except Exception as e:
        logging.error("Error getting Bloomberg details for ", bloomberg_code, ": " + str(e))
        return None

    for i in range(max_attempts):
        is_missing_tickers = is_mult_tickers and len(h1.columns) != len(bloomberg_code)
        if is_missing_tickers:
            miss_codes = pd.Series(bloomberg_code)[~pd.Series(bloomberg_code).isin(h1.columns.get_level_values(0))].to_list()
            h1 = pd.concat([h1] + [get_bbg_data(code, flds, start_date, end_date) for code in miss_codes], axis=1).sort_index()
        else:
            break

    is_missing_tickers = is_mult_tickers and len(h1.columns) != (len(bloomberg_code) if is_mult_tickers else 1)
    if is_missing_tickers:
        miss_codes = pd.Series(bloomberg_code)[~pd.Series(bloomberg_code).isin(h1.columns.get_level_values(0))].to_list()
        if len(miss_codes) == len(bloomberg_code):
            logging.warning('Could not find any of the Bloomberg codes')
        else:
            logging.warning('Could not find the following Bloomberg codes: ' + str(miss_codes))

    if drop_flds and h1.columns.nlevels > 1:
        h1 = h1.droplevel(1, axis=1)

    h1.index.name = 'Date'
    h1.index = pd.to_datetime(h1.index)

    logging.debug("Bloomberg details: " + str(h1))
    return h1


def pull_process_bbg_df(tickers, start_date, end_date, ticker_map):
    """
    Pull Bloomberg data for multiple tickers and process into clean DataFrame.

    Args:
        tickers: List of Bloomberg tickers
        start_date: Start date
        end_date: End date
        ticker_map: Dictionary mapping tickers to column names

    Returns:
        Processed DataFrame with renamed columns
    """
    df = pd.DataFrame()
    for ticker in tickers:
        cur_df = get_bbg_data(str(ticker), 'px_last', start_date, end_date)
        df = pd.concat([df, cur_df], axis=1)
    df = df.droplevel(1, axis=1).rename(columns=ticker_map)[list(ticker_map.values())].ffill()
    df = df.reindex(pd.bdate_range(df.index.min(), df.index.max()))
    df.index.name = 'Date'
    return df


def get_bbg_px_data(bloomberg_code_list, start_date, end_date, ffill=True, price_field='PX_LAST'):
    """
    Get price data from Bloomberg for multiple tickers.

    Args:
        bloomberg_code_list: List of Bloomberg tickers
        start_date: Start date
        end_date: End date
        ffill: Whether to forward fill missing data
        price_field: Price field to fetch (default 'PX_LAST')

    Returns:
        DataFrame with price data
    """
    price_df = pd.DataFrame()
    for bloomberg_code in bloomberg_code_list:
        cur_bbg_df = get_bbg_data(str(bloomberg_code), price_field, start_date, end_date, drop_flds=True)
        if cur_bbg_df is not None and not cur_bbg_df.empty:
            price_df = pd.concat([price_df, cur_bbg_df], axis=1)
    price_df.index.name = 'date'
    price_df.index = pd.to_datetime(price_df.index)
    if ffill:
        price_df = price_df.ffill()
    return price_df

def mkdir(file_path):
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    return True

def filter_zeros(x : pd.Series, drop_nans=True) -> pd.Series:
    if drop_nans:
        return x[~np.isclose(x, 0) & ~pd.isnull(x)].copy()
    return x[~np.isclose(x, 0)].copy()

'''
Converts a series or dataframe of continuos values to binary with the rule:
    if x > lb_cutoff, set to 1, if x < ub_cutoff, set to "down" value, else set to "no_cond_fill"
'''
def cont_to_binary(x : pd.Series, lb_cutoff=0, ub_cutoff=0, down=-1, no_cond_fill=0) -> pd.Series:
    down_cond = ~x.isna() & (x < lb_cutoff)
    up_cond = ~x.isna() & (x > ub_cutoff)
    x_binary = (pd.Series(0, dtype='int8', index=x.index) if len(x.shape) < 2 else
                pd.DataFrame(0, dtype='int8', index=x.index, columns=x.columns))
    x_binary[down_cond] = down
    x_binary[up_cond] = 1
    x_binary[~down_cond & ~up_cond] = no_cond_fill
    return x_binary

def get_params(params_file: str = 'PARAMS.yaml') -> dict:
    """
    Read and return parameters from PARAMS.yaml file

    Args:
        params_file: Path to the PARAMS.yaml file

    Returns:
        Dictionary containing all parameters
    """
    project_root = Path(__file__).parent.parent
    params_path = project_root / params_file

    if not params_path.exists():
        raise FileNotFoundError(f"PARAMS.yaml not found at {params_path}")

    with open(params_path, 'r') as f:
        params = yaml.safe_load(f)

    return params

def setup_logging(log_filename: str, log_dir: str = None) -> None:
    """
    Setup logging configuration for a script

    Args:
        log_filename: Name of the log file (e.g., 'data_collection.log')
        log_dir: Directory to save logs. If None, reads from PARAMS.yaml

    Returns:
        None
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

    logging.info(f"Logging initialized. Log file: {log_path}")

def aggregate_gdelt_volume_weighted(gdelt_df: pd.DataFrame,
                                     group_cols: list) -> pd.DataFrame:
    """
    Volume-weighted aggregation of GDELT sentiment columns.

    Reconstructs the additive interpretation: Positive_Sentiment is treated
    as a volume-weighted mean per row, so aggregation must combine the
    sentiment*volume contributions before re-normalizing.

    aggregated_pos_sentiment = sum(pos_sentiment_i * pos_volume_i) / sum(pos_volume_i)
    aggregated_pos_volume    = sum(pos_volume_i)

    Same for the negative side. Neutral_Volume is summed.

    Args:
        gdelt_df: GDELT DataFrame with columns Positive_Sentiment, Negative_Sentiment,
                  Positive_Volume, Negative_Volume, Neutral_Volume plus the group keys.
        group_cols: List of columns to group by (e.g. ['Datetime', 'Country']).

    Returns:
        DataFrame indexed by group_cols (as columns after reset_index) with
        the same five GDELT columns, volume-weighted.
    """
    df = gdelt_df.copy()
    df['_pos_contrib'] = df['Positive_Sentiment'] * df['Positive_Volume']
    df['_neg_contrib'] = df['Negative_Sentiment'] * df['Negative_Volume']

    agg = df.groupby(group_cols).agg({
        '_pos_contrib': 'sum',
        '_neg_contrib': 'sum',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum',
    }).reset_index()

    pos_vol_safe = agg['Positive_Volume'].replace(0, np.nan)
    neg_vol_safe = agg['Negative_Volume'].replace(0, np.nan)
    agg['Positive_Sentiment'] = (agg['_pos_contrib'] / pos_vol_safe).fillna(0)
    agg['Negative_Sentiment'] = (agg['_neg_contrib'] / neg_vol_safe).fillna(0)

    agg = agg.drop(columns=['_pos_contrib', '_neg_contrib'])

    return agg


def compute_re_theta(panel_df: pd.DataFrame,
                      return_col: str = 'Return') -> tuple:
    """
    Compute the Swamy-Arora theta for random-effects GLS quasi-demeaning.

    Standard estimator:
        sigma_e^2  = within-residual variance (var of y - mean_y_per_country)
        sigma_u^2  = between-mean variance MINUS sigma_e^2 / T_bar
                     (the naive var(country_means) is biased upward by sigma_e^2/T)
        theta      = 1 - sigma_e / sqrt(sigma_e^2 + T_bar * sigma_u^2)

    Falls back to theta=0 (pooled OLS) when the corrected sigma_u^2 is
    non-positive (small-T noise) or when between_var is unidentified.

    Args:
        panel_df: Panel DataFrame with multi-index (date, country) containing return_col.
        return_col: Name of the dependent variable column.

    Returns:
        Tuple (theta, T_bar). theta in [0, 1]; T_bar is the harmonic mean
        of obs-per-country (Swamy-Arora unbalanced-panel convention).
    """
    country_counts = panel_df.groupby('Country').size()
    # Swamy-Arora for unbalanced panels uses the harmonic mean of T_i, not
    # the arithmetic mean. The arithmetic mean overweights long-history
    # countries and biases theta upward when histories are uneven.
    n_countries = country_counts.size
    T_bar = float(n_countries / (1.0 / country_counts).sum()) if n_countries > 0 else 0.0

    residuals = panel_df[return_col] - panel_df.groupby('Country')[return_col].transform('mean')
    # Within-residuals come from subtracting n_countries country means, so the
    # unbiased estimator divides by N - n_countries (not pandas' default N - 1).
    # The bias is small in large panels but matters for theta's location near
    # the pooled-OLS / fixed-effects boundary.
    residuals_clean = residuals.dropna()
    within_dof = max(1, len(residuals_clean) - n_countries)
    within_var = float((residuals_clean ** 2).sum()) / within_dof if len(residuals_clean) > 0 else np.nan
    # Daily-return variance is typically ~1e-4, so a hard 1e-3 floor (used
    # previously) made theta drop spuriously toward pooled-OLS even on
    # well-identified panels. Only fall back when within_var is genuinely
    # undefined (NaN) or non-positive.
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
    """
    Standardize a 2D array column-wise while ignoring NaN.

    Computes per-column mean and std using only non-NaN values (so missing
    observations do not bias the centering or scaling), fills NaN entries
    with the column mean, and returns the standardized array along with
    the fit statistics for later transform of test data.

    A column with zero std (constant column or all-NaN) gets std=1 to
    avoid division by zero; standardized values for that column are 0.

    Args:
        X: 2D numpy array, may contain NaN.

    Returns:
        Tuple (X_scaled, col_means, col_stds). NaN entries in X become 0
        in X_scaled (centered then scaled). col_means and col_stds are
        per-column 1D arrays for use with transform_standardize_nan_aware.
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
    """
    Apply column-wise standardization fit by fit_transform_standardize_nan_aware.

    Fills NaN entries with the training column means (so they map to 0
    after centering), then scales using the training stds.

    Args:
        X: 2D numpy array (test data), may contain NaN.
        col_means: per-column means from training fit.
        col_stds: per-column stds from training fit.

    Returns:
        Standardized array with NaN entries replaced by 0.
    """
    X_filled = np.where(np.isnan(X), col_means, X)
    return (X_filled - col_means) / col_stds


def load_gdelt_data(gdelt_path: str) -> pd.DataFrame:
    """
    Load GDELT data from CSV file.

    Args:
        gdelt_path: Path to GDELT CSV file

    Returns:
        DataFrame with GDELT data, Datetime column parsed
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
    return pd.read_csv(returns_path, index_col=0, parse_dates=True)


def compute_polarity(pos_sent: pd.Series, neg_sent: pd.Series,
                     pos_vol: pd.Series, neg_vol: pd.Series) -> pd.Series:
    """
    Compute polarity feature.

    polarity = positive_sentiment * positive_volume + negative_sentiment * negative_volume

    IMPORTANT: neg_sent must carry negative sign values (e.g. -5.0 for 5 units of
    negativity) as provided by GDELT. A large negative polarity then signals
    high-volume bad news, which is the convention used throughout this project.

    Args:
        pos_sent: Positive sentiment series (positive values)
        neg_sent: Negative sentiment series (negative values)
        pos_vol: Positive volume series
        neg_vol: Negative volume series

    Returns:
        Polarity series (large negative = high-volume bad news)
    """
    return pos_sent * pos_vol + neg_sent * neg_vol


def print_completed_time(start_time: float) -> None:
    """
    Log how long a process took to complete

    Args:
        start_time: Start time from time.time()

    Returns:
        None
    """
    elapsed_time = time.time() - start_time

    if elapsed_time < 1:
        logging.info(f"Completed in {elapsed_time:.2f} seconds")
    elif elapsed_time < 3600:
        logging.info(f"Completed in {elapsed_time / 60:.2f} minutes")
    else:
        logging.info(f"Completed in {elapsed_time / 3600:.2f} hours")