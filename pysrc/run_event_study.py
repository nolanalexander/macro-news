import pandas as pd
import numpy as np
import logging
import os
import time
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
import itertools

import helpers as hlp
import portfolio_metrics as pm


def compute_polarity(pos_sent: pd.Series, neg_sent: pd.Series,
                     pos_vol: pd.Series, neg_vol: pd.Series) -> pd.Series:
    """
    Compute polarity feature.

    polarity = positive_sentiment * positive_volume + negative_sentiment * negative_volume

    Args:
        pos_sent: Positive sentiment series
        neg_sent: Negative sentiment series
        pos_vol: Positive volume series
        neg_vol: Negative volume series

    Returns:
        Polarity series
    """
    return pos_sent * pos_vol + neg_sent * neg_vol


def compute_volume_chg(pos_vol: pd.Series, neg_vol: pd.Series,
                       neutral_vol: pd.Series) -> pd.Series:
    """
    Compute volume change feature.

    volume_chg = daily percentage change of total volume (sum of positive, neutral, and negative volume)

    Args:
        pos_vol: Positive volume series
        neg_vol: Negative volume series
        neutral_vol: Neutral volume series

    Returns:
        Volume change series (percentage change)
    """
    total_vol = pos_vol + neg_vol + neutral_vol
    return total_vol.pct_change()


def compute_neg_volume_chg(neg_vol: pd.Series) -> pd.Series:
    """
    Compute negative volume change feature.

    neg_volume_chg = daily percentage change of negative volume only

    Args:
        neg_vol: Negative volume series

    Returns:
        Negative volume change series (percentage change)
    """
    return neg_vol.pct_change()


def compute_pos_volume_chg(pos_vol: pd.Series) -> pd.Series:
    """
    Compute positive volume change feature.

    pos_volume_chg = daily percentage change of positive volume only

    Args:
        pos_vol: Positive volume series

    Returns:
        Positive volume change series (percentage change)
    """
    return pos_vol.pct_change()


def standardize_rolling(feature_srs: pd.Series, window: int = 63) -> pd.Series:
    """
    Standardize feature using rolling mean and std (z-score).

    z = (x - rolling_mean) / rolling_std

    Args:
        feature_srs: Feature series to standardize
        window: Rolling window size in days

    Returns:
        Standardized feature series (z-scores)
    """
    rolling_mean = feature_srs.rolling(window=window, min_periods=window).mean()
    rolling_std = feature_srs.rolling(window=window, min_periods=window).std()
    return (feature_srs - rolling_mean) / rolling_std


def load_gdelt_data(gdelt_path: str) -> pd.DataFrame:
    """
    Load GDELT data from CSV file.

    Args:
        gdelt_path: Path to GDELT CSV file

    Returns:
        DataFrame with GDELT data, datetime index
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


def load_holidays_data(holidays_path: str) -> pd.DataFrame:
    """
    Load holiday indicator data from CSV file.

    Args:
        holidays_path: Path to holidays CSV file

    Returns:
        DataFrame with boolean holiday indicators, date index and country columns
    """
    holidays_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True)
    return holidays_df.astype(bool)


def compute_features_for_agg_theme(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity, volume_chg, neg_volume_chg, pos_volume_chg) for aggregate theme GDELT data.

    Args:
        gdelt_df: GDELT aggregate theme DataFrame with columns:
                  Datetime, Country, Positive_Volume, Negative_Volume,
                  Neutral_Volume, Negative_Sentiment, Positive_Sentiment

    Returns:
        DataFrame with features, multi-index (Date, Country)
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime']).dt.normalize()

    gdelt_df['polarity'] = compute_polarity(
        gdelt_df['Positive_Sentiment'],
        gdelt_df['Negative_Sentiment'],
        gdelt_df['Positive_Volume'],
        gdelt_df['Negative_Volume']
    )

    total_vol = gdelt_df['Positive_Volume'] + gdelt_df['Negative_Volume'] + gdelt_df['Neutral_Volume']
    gdelt_df['total_volume'] = total_vol

    gdelt_df = gdelt_df.sort_values(['Country', 'Datetime'])
    gdelt_df['volume_chg'] = gdelt_df.groupby('Country')['total_volume'].pct_change()
    gdelt_df['neg_volume_chg'] = gdelt_df.groupby('Country')['Negative_Volume'].pct_change()
    gdelt_df['pos_volume_chg'] = gdelt_df.groupby('Country')['Positive_Volume'].pct_change()

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country'])

    return gdelt_df


def compute_features_for_theme_data(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity, volume_chg, neg_volume_chg, pos_volume_chg) for per-theme GDELT data.

    Args:
        gdelt_df: GDELT per-theme DataFrame with columns:
                  Datetime, Country, Theme, Positive_Sentiment, Negative_Sentiment,
                  Positive_Volume, Negative_Volume, Neutral_Volume

    Returns:
        DataFrame with features, multi-index (Date, Country, Theme)
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime']).dt.normalize()

    gdelt_df['polarity'] = compute_polarity(
        gdelt_df['Positive_Sentiment'],
        gdelt_df['Negative_Sentiment'],
        gdelt_df['Positive_Volume'],
        gdelt_df['Negative_Volume']
    )

    total_vol = gdelt_df['Positive_Volume'] + gdelt_df['Negative_Volume'] + gdelt_df['Neutral_Volume']
    gdelt_df['total_volume'] = total_vol

    gdelt_df = gdelt_df.sort_values(['Country', 'Theme', 'Datetime'])
    gdelt_df['volume_chg'] = gdelt_df.groupby(['Country', 'Theme'])['total_volume'].pct_change()
    gdelt_df['neg_volume_chg'] = gdelt_df.groupby(['Country', 'Theme'])['Negative_Volume'].pct_change()
    gdelt_df['pos_volume_chg'] = gdelt_df.groupby(['Country', 'Theme'])['Positive_Volume'].pct_change()

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country', 'Theme'])

    return gdelt_df


def add_standardized_features(features_df: pd.DataFrame,
                               group_cols: List[str] = ['Country']) -> pd.DataFrame:
    """
    Add standardized (z-score) versions of polarity, volume_chg, neg_volume_chg, pos_volume_chg.

    Adds 8 columns:
    - polarity_window63: polarity standardized with 63-day window
    - polarity_window252: polarity standardized with 252-day window
    - volume_chg_window63: volume_chg standardized with 63-day window
    - volume_chg_window252: volume_chg standardized with 252-day window
    - neg_volume_chg_window63: neg_volume_chg standardized with 63-day window
    - neg_volume_chg_window252: neg_volume_chg standardized with 252-day window
    - pos_volume_chg_window63: pos_volume_chg standardized with 63-day window
    - pos_volume_chg_window252: pos_volume_chg standardized with 252-day window

    Args:
        features_df: DataFrame with polarity, volume_chg, neg_volume_chg, pos_volume_chg columns
        group_cols: Columns to group by for rolling calculations

    Returns:
        DataFrame with added standardized feature columns
    """
    features_df = features_df.copy()

    for feature in ['polarity', 'volume_chg', 'neg_volume_chg', 'pos_volume_chg']:
        for window, suffix in [(63, 'window63'), (252, 'window252')]:
            col_name = f'{feature}_{suffix}'
            features_df[col_name] = features_df.groupby(group_cols)[feature].transform(
                lambda x: standardize_rolling(x, window=window)
            )

    return features_df


def generate_event_signals(z_scores_df: pd.DataFrame, threshold: float = 1.0,
                           holding_days: int = 5,
                           is_holiday_df: pd.DataFrame = None,
                           bidirectional: bool = False) -> pd.DataFrame:
    """
    Generate event signals based on z-score threshold.

    Once an event is triggered, it cannot re-trigger until after holding_days is over.

    Args:
        z_scores_df: DataFrame with z-scores, columns are countries
        threshold: Z-score threshold for triggering event (e.g., 1.0 or 2.0)
        holding_days: Number of days to hold after event trigger
        is_holiday_df: Holiday indicator DataFrame (same shape as z_scores_df)
        bidirectional: If True, trigger on abs(z) > threshold (both directions)

    Returns:
        DataFrame with boolean event signals
    """
    is_event_df = pd.DataFrame(False, index=z_scores_df.index, columns=z_scores_df.columns)

    for country in z_scores_df.columns:
        z_scores = z_scores_df[country].values
        is_event = np.zeros(len(z_scores), dtype=bool)

        if is_holiday_df is not None and country in is_holiday_df.columns:
            holidays = is_holiday_df[country].reindex(z_scores_df.index).fillna(False).values
        else:
            holidays = np.zeros(len(z_scores), dtype=bool)

        cooldown = 0
        for i in range(len(z_scores)):
            if cooldown > 0:
                if not holidays[i]:
                    cooldown -= 1
                continue

            if bidirectional:
                if not np.isnan(z_scores[i]) and abs(z_scores[i]) > threshold:
                    is_event[i] = True
                    cooldown = holding_days
            else:
                if not np.isnan(z_scores[i]) and z_scores[i] > threshold:
                    is_event[i] = True
                    cooldown = holding_days

        is_event_df[country] = is_event

    return is_event_df


def get_holding_positions(is_event_df: pd.DataFrame, holding_days: int,
                          is_holiday_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Convert event signals to holding positions (held for holding_days).

    Holidays extend the holding period (don't count towards holding_days).

    Args:
        is_event_df: DataFrame with boolean event signals
        holding_days: Number of trading days to hold
        is_holiday_df: Holiday indicator DataFrame

    Returns:
        DataFrame with boolean holding indicators
    """
    is_holding_df = pd.DataFrame(False, index=is_event_df.index, columns=is_event_df.columns)

    for country in is_event_df.columns:
        events = is_event_df[country].values
        is_holding = np.zeros(len(events), dtype=bool)

        if is_holiday_df is not None and country in is_holiday_df.columns:
            holidays = is_holiday_df[country].reindex(is_event_df.index).fillna(False).values
        else:
            holidays = np.zeros(len(events), dtype=bool)

        days_remaining = 0
        for i in range(len(events)):
            if events[i]:
                days_remaining = holding_days

            if days_remaining > 0:
                is_holding[i] = True
                if not holidays[i]:
                    days_remaining -= 1

        is_holding_df[country] = is_holding

    return is_holding_df


def apply_positioning_strategy(is_holding_df: pd.DataFrame,
                                rets_df: pd.DataFrame,
                                strategy: str = 'long',
                                z_scores_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Apply positioning strategy to holding indicators.

    Args:
        is_holding_df: DataFrame with boolean holding indicators
        rets_df: Returns DataFrame for momentum/reversion strategies
        strategy: One of 'long', 'short', 'momentum', 'reversion', 'long_short', 'short_long'
        z_scores_df: Z-scores DataFrame (required for long_short/short_long strategies)

    Returns:
        DataFrame with position signs (-1, 0, or 1)
    """
    positions_df = is_holding_df.astype(float).copy()

    if strategy == 'long':
        pass
    elif strategy == 'short':
        positions_df = -positions_df
    elif strategy in ['momentum', 'reversion']:
        sign_mult = 1 if strategy == 'momentum' else -1

        for country in positions_df.columns:
            is_event_start = is_holding_df[country] & ~is_holding_df[country].shift(1).fillna(False).astype(bool)

            rets_aligned = rets_df[country].reindex(is_holding_df.index) if country in rets_df.columns else pd.Series(0, index=is_holding_df.index)

            event_signs = np.where(rets_aligned >= 0, sign_mult, -sign_mult)
            event_signs = pd.Series(event_signs, index=is_holding_df.index)

            event_signs_at_start = event_signs.where(is_event_start, np.nan)
            event_signs_filled = event_signs_at_start.ffill()

            positions_df[country] = positions_df[country] * event_signs_filled.fillna(1)
    elif strategy in ['long_short', 'short_long']:
        if z_scores_df is None:
            raise ValueError(f"z_scores_df required for {strategy} strategy")

        sign_mult = 1 if strategy == 'long_short' else -1

        for country in positions_df.columns:
            is_event_start = is_holding_df[country] & ~is_holding_df[country].shift(1).fillna(False).astype(bool)

            z_aligned = z_scores_df[country].reindex(is_holding_df.index) if country in z_scores_df.columns else pd.Series(0, index=is_holding_df.index)

            event_signs = np.where(z_aligned > 0, sign_mult, -sign_mult)
            event_signs = pd.Series(event_signs, index=is_holding_df.index)

            event_signs_at_start = event_signs.where(is_event_start, np.nan)
            event_signs_filled = event_signs_at_start.ffill()

            positions_df[country] = positions_df[country] * event_signs_filled.fillna(1)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return positions_df


def scale_by_volatility(positions_df: pd.DataFrame, rets_df: pd.DataFrame,
                        vol_window: int = 63) -> pd.DataFrame:
    """
    Scale positions by inverse of rolling volatility.

    Args:
        positions_df: DataFrame with position signs
        rets_df: Returns DataFrame for volatility calculation
        vol_window: Rolling window for volatility calculation

    Returns:
        DataFrame with volatility-scaled positions
    """
    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_window).std()
    inv_vol = 1 / rolling_vol
    inv_vol = inv_vol.replace([np.inf, -np.inf], np.nan)

    inv_vol_aligned = inv_vol.reindex(positions_df.index).shift(1)

    scaled_positions = positions_df * inv_vol_aligned

    row_sums = scaled_positions.abs().sum(axis=1)
    all_zero_rows = (row_sums == 0)
    row_sums = row_sums.replace(0, np.nan)
    scaled_positions = scaled_positions.div(row_sums, axis=0)

    # Restore all-zero rows to 0 instead of NaN (no position = 0, not NaN)
    scaled_positions.loc[all_zero_rows] = 0

    return scaled_positions


def compute_backtest_returns(positions_df: pd.DataFrame, rets_df: pd.DataFrame,
                              transaction_cost_bps: float = 3.0) -> pd.Series:
    """
    Compute backtest returns from positions.

    Args:
        positions_df: DataFrame with positions
        rets_df: Returns DataFrame
        transaction_cost_bps: Transaction cost in basis points per trade

    Returns:
        Series of portfolio returns
    """
    rets_aligned = rets_df.reindex(positions_df.index)

    gross_rets = (positions_df.shift(1) * rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    # First day transaction cost is the cost of entering initial positions
    position_changes.iloc[0] = positions_df.iloc[0].abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost

    return net_rets


def compute_sharpe_for_holding_days(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                                     threshold: float, holding_days: int,
                                     strategy: str, is_holiday_df: pd.DataFrame = None,
                                     transaction_cost_bps: float = 3.0) -> float:
    """
    Compute Sharpe ratio for a given holding_days parameter.

    Args:
        z_scores_df: DataFrame with z-scores
        rets_df: Returns DataFrame
        threshold: Z-score threshold
        holding_days: Number of days to hold
        strategy: Positioning strategy
        is_holiday_df: Holiday indicator DataFrame
        transaction_cost_bps: Transaction cost in basis points

    Returns:
        Annualized Sharpe ratio
    """
    z_scores_df, rets_df = align_date_indices(z_scores_df, rets_df)

    if is_holiday_df is not None:
        is_holiday_df = is_holiday_df.copy()
        if hasattr(is_holiday_df.index, 'date'):
            is_holiday_df.index = pd.to_datetime(is_holiday_df.index.date)
        is_holiday_df = is_holiday_df.reindex(z_scores_df.index).fillna(False)

    bidirectional = strategy in ['long_short', 'short_long']

    is_event_df = generate_event_signals(z_scores_df, threshold=threshold,
                                          holding_days=holding_days,
                                          is_holiday_df=is_holiday_df,
                                          bidirectional=bidirectional)

    is_holding_df = get_holding_positions(is_event_df, holding_days, is_holiday_df)

    positions_df = apply_positioning_strategy(is_holding_df, rets_df, strategy,
                                               z_scores_df=z_scores_df if bidirectional else None)

    positions_df = scale_by_volatility(positions_df, rets_df, vol_window=63)

    net_rets = compute_backtest_returns(positions_df, rets_df, transaction_cost_bps)

    net_rets = net_rets.dropna()
    if len(net_rets) < 63:
        return np.nan

    sharpe = net_rets.mean() / net_rets.std() * np.sqrt(252)
    return sharpe


def estimate_optimal_holding_days(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                                   threshold: float, strategy: str,
                                   is_holiday_df: pd.DataFrame = None,
                                   holding_days_range: range = range(1, 16),
                                   transaction_cost_bps: float = 3.0) -> int:
    """
    Find optimal holding_days that maximizes Sharpe ratio.

    Args:
        z_scores_df: DataFrame with z-scores (training period)
        rets_df: Returns DataFrame (training period)
        threshold: Z-score threshold
        strategy: Positioning strategy
        is_holiday_df: Holiday indicator DataFrame
        holding_days_range: Range of holding_days to search
        transaction_cost_bps: Transaction cost in basis points

    Returns:
        Optimal holding_days
    """
    best_sharpe = -np.inf
    best_holding_days = 5

    for hd in holding_days_range:
        sharpe = compute_sharpe_for_holding_days(
            z_scores_df, rets_df, threshold, hd, strategy,
            is_holiday_df, transaction_cost_bps
        )
        if pd.notna(sharpe) and sharpe > best_sharpe:
            best_sharpe = sharpe
            best_holding_days = hd

    return best_holding_days


def align_date_indices(df1: pd.DataFrame, df2: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align two DataFrames by converting datetime indices to date-only.

    If multiple rows exist for the same date (e.g., different market close times),
    they are aggregated by taking the mean.

    Args:
        df1: First DataFrame
        df2: Second DataFrame

    Returns:
        Tuple of aligned DataFrames with unique date-only indices
    """
    df1 = df1.copy()
    df2 = df2.copy()

    if hasattr(df1.index, 'date'):
        df1.index = pd.to_datetime(df1.index.date)
    if hasattr(df2.index, 'date'):
        df2.index = pd.to_datetime(df2.index.date)

    if not df1.index.is_unique:
        df1 = df1.groupby(df1.index).mean()
    if not df2.index.is_unique:
        df2 = df2.groupby(df2.index).mean()

    common_idx = df1.index.intersection(df2.index)
    return df1.loc[common_idx], df2.loc[common_idx]


def run_event_study_backtest(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                              threshold: float, strategy: str,
                              is_holiday_df: pd.DataFrame = None,
                              burn_in_days: int = 756,
                              retrain_freq: int = 63,
                              transaction_cost_bps: float = 3.0) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Run full event study backtest with rolling parameter estimation.

    Tracks state across periods so that holdings continue with their original
    holding_days parameter even when new optimal_hd is estimated.

    Args:
        z_scores_df: DataFrame with z-scores, columns are countries
        rets_df: Returns DataFrame
        threshold: Z-score threshold (1.0 or 2.0)
        strategy: Positioning strategy ('long', 'short', 'momentum', 'reversion')
        is_holiday_df: Holiday indicator DataFrame
        burn_in_days: Minimum training period (default 3 years = 756 days)
        retrain_freq: Days between parameter re-estimation (default 63)
        transaction_cost_bps: Transaction cost in basis points (default 3)

    Returns:
        Tuple of (portfolio returns series, holding_days history DataFrame)
    """
    logging.info(f"Running event study backtest: threshold={threshold}, strategy={strategy}")

    z_scores_df, rets_df = align_date_indices(z_scores_df, rets_df)
    common_idx = z_scores_df.index
    countries = z_scores_df.columns.tolist()

    if is_holiday_df is not None:
        is_holiday_df = is_holiday_df.copy()
        if hasattr(is_holiday_df.index, 'date'):
            is_holiday_df.index = pd.to_datetime(is_holiday_df.index.date)
        is_holiday_df = is_holiday_df.reindex(common_idx).fillna(False)

    all_dates = z_scores_df.index.sort_values()

    # State tracking across periods
    days_remaining = {c: 0 for c in countries}
    event_start_sign = {c: 1 for c in countries}

    holding_days_history_list = []
    positions_records = []

    train_end_idx = burn_in_days
    current_optimal_hd = 5

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        train_z = z_scores_df.loc[:train_end_date]
        train_rets = rets_df.loc[:train_end_date]
        train_holidays = is_holiday_df.loc[:train_end_date] if is_holiday_df is not None else None

        current_optimal_hd = estimate_optimal_holding_days(
            train_z, train_rets, threshold, strategy, train_holidays,
            holding_days_range=range(1, 16), transaction_cost_bps=transaction_cost_bps
        )

        holding_days_history_list.append({
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'holding_days': current_optimal_hd
        })

        logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: optimal_holding_days={current_optimal_hd}")

        # Process each day in the test period with state tracking
        for i in range(train_end_idx, test_end_idx):
            date = all_dates[i]
            z_row = z_scores_df.loc[date]
            ret_row = rets_df.loc[date] if date in rets_df.index else pd.Series(0, index=countries)

            if is_holiday_df is not None and date in is_holiday_df.index:
                holiday_row = is_holiday_df.loc[date]
            else:
                holiday_row = pd.Series(False, index=countries)

            positions_row = {}

            for country in countries:
                z_val = z_row[country] if country in z_row.index else np.nan
                is_holiday = holiday_row[country] if country in holiday_row.index else False
                ret_val = ret_row[country] if country in ret_row.index else 0

                # Check for new event (only if not currently holding)
                if days_remaining[country] == 0:
                    triggered = False
                    trigger_sign = 1

                    if strategy in ['long_short', 'short_long']:
                        if not np.isnan(z_val) and abs(z_val) > threshold:
                            triggered = True
                            if strategy == 'long_short':
                                trigger_sign = 1 if z_val > threshold else -1
                            else:
                                trigger_sign = -1 if z_val > threshold else 1
                    elif not np.isnan(z_val) and z_val > threshold:
                        triggered = True
                        if strategy == 'momentum':
                            trigger_sign = 1 if ret_val >= 0 else -1
                        elif strategy == 'reversion':
                            trigger_sign = -1 if ret_val >= 0 else 1
                        elif strategy == 'short':
                            trigger_sign = -1
                        else:
                            trigger_sign = 1

                    if triggered:
                        days_remaining[country] = current_optimal_hd
                        event_start_sign[country] = trigger_sign

                # Determine position for this day
                if days_remaining[country] > 0:
                    positions_row[country] = float(event_start_sign[country])
                    if not is_holiday:
                        days_remaining[country] -= 1
                else:
                    positions_row[country] = 0.0

            positions_records.append({'date': date, **positions_row})

        train_end_idx = test_end_idx

    if not positions_records:
        logging.warning("No test periods generated")
        return pd.Series(dtype=float), pd.DataFrame()

    # Convert to DataFrame
    positions_df = pd.DataFrame(positions_records).set_index('date')
    positions_df = positions_df[countries]

    # Apply volatility scaling
    positions_df = scale_by_volatility(positions_df, rets_df, vol_window=63)

    portfolio_rets = compute_backtest_returns(positions_df, rets_df, transaction_cost_bps)

    holding_days_history_df = pd.DataFrame(holding_days_history_list)

    return portfolio_rets, holding_days_history_df


def run_full_event_study(asset_class: str, region: str,
                          params: dict, use_theme_data: bool = False,
                          theme: str = None) -> Dict:
    """
    Run complete event study for one asset class and region.
    Uses per-country snapped GDELT data (each country snapped at its own market close).

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, use per-theme data; if False, use aggregate
        theme: Theme name if use_theme_data is True

    Returns:
        Dictionary with results for all feature/threshold/strategy combinations
    """
    logging.info(f"Running event study for {asset_class} {region}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    if use_theme_data:
        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
    else:
        gdelt_file = f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv"

    gdelt_snapped_dir = params.get('gdelt_snapped_per_country_subdir', 'snapped_per_country')
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              params['gdelt_subdir'], gdelt_snapped_dir, gdelt_file)

    returns_file = f"{asset_class}_fut_returns_{region}.csv"
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 params['trading_subdir'], returns_file)

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)

    logging.info(f"Loading GDELT data from {gdelt_path}")
    gdelt_df = load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = load_returns_data(returns_path)

    logging.info(f"Loading holidays data from {holidays_path}")
    is_holiday_df = load_holidays_data(holidays_path)

    if use_theme_data:
        if theme is not None:
            gdelt_df = gdelt_df[gdelt_df['Theme'] == theme]
        features_df = compute_features_for_theme_data(gdelt_df)
        features_df = add_standardized_features(features_df, group_cols=['Country', 'Theme'])
    else:
        features_df = compute_features_for_agg_theme(gdelt_df)
        features_df = add_standardized_features(features_df, group_cols=['Country'])

    logging.info("Features computed successfully")
    logging.info(f"Features DataFrame shape: {features_df.shape}")
    logging.info(f"Features DataFrame tail:\n{features_df.tail()}")

    results = {}

    feature_cols = ['polarity_window63', 'polarity_window252', 'volume_chg_window63', 'volume_chg_window252',
                    'neg_volume_chg_window63', 'neg_volume_chg_window252', 'pos_volume_chg_window63', 'pos_volume_chg_window252']
    thresholds = [2.0]
    strategies = ['long', 'short', 'momentum', 'reversion']

    countries = rets_df.columns.tolist()

    for feature_col in feature_cols:
        logging.info(f"Processing feature: {feature_col}")

        if use_theme_data:
            z_scores_df = features_df[feature_col].unstack('Country').unstack('Theme')
            if theme is not None:
                z_scores_df = z_scores_df.xs(theme, level='Theme', axis=1)
        else:
            z_scores_df = features_df[feature_col].unstack('Country')

        z_scores_df.index = pd.to_datetime(z_scores_df.index.get_level_values(0)
                                            if hasattr(z_scores_df.index, 'get_level_values')
                                            else z_scores_df.index)

        common_countries = [c for c in countries if c in z_scores_df.columns]
        z_scores_df = z_scores_df[common_countries]
        rets_subset = rets_df[common_countries]

        # For polarity features, negate z-scores so we trigger on negative polarity (bad news)
        # For volume features, keep positive direction (trigger on volume spike)
        if feature_col.startswith('polarity'):
            z_scores_df = -z_scores_df

        for threshold in thresholds:
            for strategy in strategies:
                key = f"{feature_col}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    # Bidirectional strategies for polarity features only
    # long_short: Go long when polarity > +threshold, short when polarity < -threshold
    # short_long: Go short when polarity > +threshold, long when polarity < -threshold
    polarity_cols = ['polarity_window63', 'polarity_window252']
    bidirectional_strategies = ['long_short', 'short_long']

    for feature_col in polarity_cols:
        logging.info(f"Processing bidirectional strategies for: {feature_col}")

        if use_theme_data:
            z_scores_df = features_df[feature_col].unstack('Country').unstack('Theme')
            if theme is not None:
                z_scores_df = z_scores_df.xs(theme, level='Theme', axis=1)
        else:
            z_scores_df = features_df[feature_col].unstack('Country')

        z_scores_df.index = pd.to_datetime(z_scores_df.index.get_level_values(0)
                                            if hasattr(z_scores_df.index, 'get_level_values')
                                            else z_scores_df.index)

        common_countries = [c for c in countries if c in z_scores_df.columns]
        z_scores_df = z_scores_df[common_countries]
        rets_subset = rets_df[common_countries]

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{feature_col}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    # Combination signals: require both polarity (negative) AND neg_volume_chg (positive) to trigger
    # Combined z-score = min(-polarity_z, neg_volume_chg_z), so both must exceed threshold
    polarity_and_volume_chg_pairs = [
        ('polarity_window63', 'neg_volume_chg_window63', 'polarity_and_volume_chg_window63'),
        ('polarity_window252', 'neg_volume_chg_window252', 'polarity_and_volume_chg_window252')
    ]

    for polarity_col, negvol_col, polarity_and_volume_chg_name in polarity_and_volume_chg_pairs:
        logging.info(f"Processing combination feature: {polarity_and_volume_chg_name}")

        if use_theme_data:
            polarity_z = features_df[polarity_col].unstack('Country').unstack('Theme')
            negvol_z = features_df[negvol_col].unstack('Country').unstack('Theme')
            if theme is not None:
                polarity_z = polarity_z.xs(theme, level='Theme', axis=1)
                negvol_z = negvol_z.xs(theme, level='Theme', axis=1)
        else:
            polarity_z = features_df[polarity_col].unstack('Country')
            negvol_z = features_df[negvol_col].unstack('Country')

        polarity_z.index = pd.to_datetime(polarity_z.index.get_level_values(0)
                                           if hasattr(polarity_z.index, 'get_level_values')
                                           else polarity_z.index)
        negvol_z.index = pd.to_datetime(negvol_z.index.get_level_values(0)
                                         if hasattr(negvol_z.index, 'get_level_values')
                                         else negvol_z.index)

        common_countries = [c for c in countries if c in polarity_z.columns and c in negvol_z.columns]
        polarity_z = polarity_z[common_countries]
        negvol_z = negvol_z[common_countries]
        rets_subset = rets_df[common_countries]

        # Combined signal: min(-polarity, neg_volume_chg) - both must exceed threshold
        # Negate polarity so negative polarity (bad news) becomes positive
        polarity_and_volume_chg_z = np.minimum(-polarity_z, negvol_z)

        for threshold in thresholds:
            for strategy in strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        polarity_and_volume_chg_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

        # Bidirectional strategies for polarity_and_volume_chg
        # For bidirectional: use raw polarity_z and create a symmetric signal
        # Positive direction: min(polarity_z, pos_volume_chg_z) - good news + pos volume spike
        # Negative direction: min(-polarity_z, neg_volume_chg_z) - bad news + neg volume spike
        # Combined signal: max of both directions with sign indicating direction

        # Get pos_volume_chg for the positive direction signal
        posvol_col = negvol_col.replace('neg_', 'pos_')
        if use_theme_data:
            posvol_z = features_df[posvol_col].unstack('Country').unstack('Theme')
            if theme is not None:
                posvol_z = posvol_z.xs(theme, level='Theme', axis=1)
        else:
            posvol_z = features_df[posvol_col].unstack('Country')

        posvol_z.index = pd.to_datetime(posvol_z.index.get_level_values(0)
                                         if hasattr(posvol_z.index, 'get_level_values')
                                         else posvol_z.index)
        posvol_z = posvol_z[common_countries]

        # Positive signal: min(polarity_z, pos_volume_chg_z) - triggers on good news
        positive_signal = np.minimum(polarity_z, posvol_z)
        # Negative signal: min(-polarity_z, neg_volume_chg_z) - triggers on bad news
        negative_signal = np.minimum(-polarity_z, negvol_z)

        # Create bidirectional z-score: positive when good news, negative when bad news
        # Use the stronger of the two signals
        bidirectional_z = positive_signal.where(positive_signal > negative_signal, -negative_signal)

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        bidirectional_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    return results


def parse_config_to_dict(config: str) -> Dict:
    """
    Parse config string into separate parameter columns.

    Args:
        config: Config string like 'polarity_window63_zthresh1_long',
                'volume_chg_window252_zthresh2_momentum',
                'neg_volume_chg_window63_zthresh1_long',
                'pos_volume_chg_window63_zthresh1_long', or
                'polarity_and_volume_chg_window63_zthresh1_long'

    Returns:
        Dictionary with feature, window, threshold, strategy
    """
    if config.startswith('polarity_and_volume_chg'):
        feature = 'polarity_and_volume_chg'
        remainder = config[len('polarity_and_volume_chg_'):]
    elif config.startswith('neg_volume_chg'):
        feature = 'neg_volume_chg'
        remainder = config[len('neg_volume_chg_'):]
    elif config.startswith('pos_volume_chg'):
        feature = 'pos_volume_chg'
        remainder = config[len('pos_volume_chg_'):]
    elif config.startswith('volume_chg'):
        feature = 'volume_chg'
        remainder = config[len('volume_chg_'):]
    else:
        parts = config.split('_', 1)
        feature = parts[0]
        remainder = parts[1]

    parts = remainder.split('_')
    window = int(parts[0].replace('window', ''))
    threshold = float(parts[1].replace('zthresh', ''))
    strategy = parts[2]

    return {
        'feature': feature,
        'window': window,
        'threshold': threshold,
        'strategy': strategy
    }


def save_event_study_results(results: Dict, asset_class: str, region: str,
                              output_dir: str, theme: str = None) -> None:
    """
    Save event study results to files.

    Args:
        results: Results dictionary from run_full_event_study
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results
        theme: Theme name if applicable
    """
    hlp.mkdir(output_dir)

    theme_suffix = f"_{theme}" if theme else "_agg"

    metrics_list = []
    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].to_dict()
            config_params = parse_config_to_dict(key)
            metrics.update(config_params)
            metrics_list.append(metrics)

    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        param_cols = ['feature', 'window', 'threshold', 'strategy']
        metric_cols = [c for c in metrics_df.columns if c not in param_cols]
        metrics_df = metrics_df[param_cols + metric_cols]
        metrics_file = os.path.join(output_dir, f"event_study_metrics_{asset_class}_{region}{theme_suffix}.csv")
        metrics_df.to_csv(metrics_file, index=False)
        logging.info(f"Saved metrics to {metrics_file}")

    for key, result in results.items():
        if 'error' not in result:
            safe_key = key.replace('.', '_')

            rets_file = os.path.join(output_dir, f"returns_{safe_key}_{asset_class}_{region}{theme_suffix}.csv")
            result['portfolio_returns'].to_csv(rets_file)

            hd_file = os.path.join(output_dir, f"holding_days_{safe_key}_{asset_class}_{region}{theme_suffix}.csv")
            result['holding_days_history'].to_csv(hd_file, index=False)


def load_subnarrative_mappings(params: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load theme groupings and subnarratives to include.

    Args:
        params: Parameters dictionary from PARAMS.yaml

    Returns:
        Tuple of (theme_groupings_df, subnarratives_to_include_df)
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    raw_dir = params['data_raw_dir']
    gdelt_subdir = params['gdelt_subdir']

    theme_groupings_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'theme_groupings.csv')
    subnarratives_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'themes_to_include.csv')

    theme_groupings_df = pd.read_csv(theme_groupings_path)
    subnarratives_df = pd.read_csv(subnarratives_path)

    return theme_groupings_df, subnarratives_df


def run_subnarrative_event_study(asset_class: str, region: str,
                                   params: dict, subnarrative: str,
                                   theme_groupings_df: pd.DataFrame) -> Dict:
    """
    Run event study for a specific subnarrative.
    Uses per-country snapped GDELT data (each country snapped at its own market close).

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        subnarrative: Subnarrative name to analyze
        theme_groupings_df: DataFrame with theme to subnarrative mappings

    Returns:
        Dictionary with results for all feature/threshold/strategy combinations
    """
    logging.info(f"Running event study for {asset_class} {region} - Subnarrative: {subnarrative}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
    gdelt_snapped_dir = params.get('gdelt_snapped_per_country_subdir', 'snapped_per_country')
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              params['gdelt_subdir'], gdelt_snapped_dir, gdelt_file)

    returns_file = f"{asset_class}_fut_returns_{region}.csv"
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 params['trading_subdir'], returns_file)

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)

    logging.info(f"Loading GDELT data from {gdelt_path}")
    gdelt_df = load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = load_returns_data(returns_path)

    logging.info(f"Loading holidays data from {holidays_path}")
    is_holiday_df = load_holidays_data(holidays_path)

    themes_for_subnarrative = theme_groupings_df[
        theme_groupings_df['Subnarrative'] == subnarrative
    ]['Theme'].tolist()

    if len(themes_for_subnarrative) == 0:
        logging.warning(f"No themes found for subnarrative: {subnarrative}")
        return {}

    logging.info(f"Found {len(themes_for_subnarrative)} themes for subnarrative {subnarrative}")

    gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes_for_subnarrative)].copy()

    if len(gdelt_filtered) == 0:
        logging.warning(f"No GDELT data found for themes in subnarrative: {subnarrative}")
        return {}

    gdelt_agg = gdelt_filtered.groupby(['Datetime', 'Country']).agg({
        'Positive_Sentiment': 'mean',
        'Negative_Sentiment': 'mean',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum'
    }).reset_index()

    features_df = compute_features_for_agg_theme(gdelt_agg)
    features_df = add_standardized_features(features_df, group_cols=['Country'])

    logging.info(f"Features computed for subnarrative {subnarrative}")
    logging.info(f"Features DataFrame shape: {features_df.shape}")
    logging.info(f"Features DataFrame tail:\n{features_df.tail()}")

    results = {}

    feature_cols = ['polarity_window63', 'polarity_window252', 'volume_chg_window63', 'volume_chg_window252',
                    'neg_volume_chg_window63', 'neg_volume_chg_window252', 'pos_volume_chg_window63', 'pos_volume_chg_window252']
    thresholds = [2.0]
    strategies = ['long', 'short', 'momentum', 'reversion']

    countries = rets_df.columns.tolist()

    for feature_col in feature_cols:
        logging.info(f"Processing feature: {feature_col}")

        z_scores_df = features_df[feature_col].unstack('Country')

        z_scores_df.index = pd.to_datetime(z_scores_df.index.get_level_values(0)
                                            if hasattr(z_scores_df.index, 'get_level_values')
                                            else z_scores_df.index)

        common_countries = [c for c in countries if c in z_scores_df.columns]
        if len(common_countries) < 2:
            logging.warning(f"Not enough countries for {feature_col} in {subnarrative}")
            continue

        z_scores_df = z_scores_df[common_countries]
        rets_subset = rets_df[common_countries]

        # For polarity features, negate z-scores so we trigger on negative polarity (bad news)
        # For volume features, keep positive direction (trigger on volume spike)
        if feature_col.startswith('polarity'):
            z_scores_df = -z_scores_df

        for threshold in thresholds:
            for strategy in strategies:
                key = f"{feature_col}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    # Bidirectional strategies for polarity features only
    polarity_cols = ['polarity_window63', 'polarity_window252']
    bidirectional_strategies = ['long_short', 'short_long']

    for feature_col in polarity_cols:
        logging.info(f"Processing bidirectional strategies for: {feature_col}")

        z_scores_df = features_df[feature_col].unstack('Country')

        z_scores_df.index = pd.to_datetime(z_scores_df.index.get_level_values(0)
                                            if hasattr(z_scores_df.index, 'get_level_values')
                                            else z_scores_df.index)

        common_countries = [c for c in countries if c in z_scores_df.columns]
        if len(common_countries) < 2:
            logging.warning(f"Not enough countries for bidirectional {feature_col} in {subnarrative}")
            continue

        z_scores_df = z_scores_df[common_countries]
        rets_subset = rets_df[common_countries]

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{feature_col}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    # Combination signals: require both polarity (negative) AND neg_volume_chg (positive) to trigger
    polarity_and_volume_chg_pairs = [
        ('polarity_window63', 'neg_volume_chg_window63', 'polarity_and_volume_chg_window63'),
        ('polarity_window252', 'neg_volume_chg_window252', 'polarity_and_volume_chg_window252')
    ]

    for polarity_col, negvol_col, polarity_and_volume_chg_name in polarity_and_volume_chg_pairs:
        logging.info(f"Processing combination feature: {polarity_and_volume_chg_name}")

        polarity_z = features_df[polarity_col].unstack('Country')
        negvol_z = features_df[negvol_col].unstack('Country')

        polarity_z.index = pd.to_datetime(polarity_z.index.get_level_values(0)
                                           if hasattr(polarity_z.index, 'get_level_values')
                                           else polarity_z.index)
        negvol_z.index = pd.to_datetime(negvol_z.index.get_level_values(0)
                                         if hasattr(negvol_z.index, 'get_level_values')
                                         else negvol_z.index)

        common_countries = [c for c in countries if c in polarity_z.columns and c in negvol_z.columns]
        if len(common_countries) < 2:
            logging.warning(f"Not enough countries for {polarity_and_volume_chg_name} in {subnarrative}")
            continue

        polarity_z = polarity_z[common_countries]
        negvol_z = negvol_z[common_countries]
        rets_subset = rets_df[common_countries]

        # Combined signal: min(-polarity, neg_volume_chg) - both must exceed threshold
        polarity_and_volume_chg_z = np.minimum(-polarity_z, negvol_z)

        for threshold in thresholds:
            for strategy in strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        polarity_and_volume_chg_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

        # Bidirectional strategies for polarity_and_volume_chg
        posvol_col = negvol_col.replace('neg_', 'pos_')
        posvol_z = features_df[posvol_col].unstack('Country')

        posvol_z.index = pd.to_datetime(posvol_z.index.get_level_values(0)
                                         if hasattr(posvol_z.index, 'get_level_values')
                                         else posvol_z.index)
        posvol_z = posvol_z[common_countries]

        positive_signal = np.minimum(polarity_z, posvol_z)
        negative_signal = np.minimum(-polarity_z, negvol_z)
        bidirectional_z = positive_signal.where(positive_signal > negative_signal, -negative_signal)

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    portfolio_rets, holding_days_history = run_event_study_backtest(
                        bidirectional_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=3.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'metrics': metrics
                    }

                    logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                except Exception as e:
                    logging.error(f"Error in {key}: {str(e)}")
                    results[key] = {'error': str(e)}

    return results


def create_results_record(asset_class: str, region: str, config: str,
                           metrics: pd.Series, theme: str = None) -> Dict:
    """
    Create a results record with parsed config parameters.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        config: Config string like 'polarity_window63_zthresh1_long'
        metrics: Series with portfolio metrics
        theme: Theme/subnarrative name (None for aggregate)

    Returns:
        Dictionary with all result fields
    """
    config_params = parse_config_to_dict(config)

    record = {
        'asset_class': asset_class,
        'region': region,
        'theme': theme if theme else 'aggregate',
        'feature': config_params['feature'],
        'window': config_params['window'],
        'threshold': config_params['threshold'],
        'strategy': config_params['strategy'],
        'sharpe': metrics.get('sharpe', np.nan),
        'sortino': metrics.get('sortino', np.nan),
        'exp_return_ann': metrics.get('exp_return_ann %', np.nan),
        'vol_ann': metrics.get('vol_ann %', np.nan),
        'MDD': metrics.get('MDD', np.nan),
        'win_rate_days': metrics.get('win_rate_days', np.nan),
        'win_rate_months': metrics.get('win_rate_months', np.nan)
    }

    return record


def save_region_summary(results_list: List[Dict], output_dir: str,
                         asset_class: str, region: str) -> None:
    """
    Save a summary table for a specific region with all themes.

    Args:
        results_list: List of result records for this region
        output_dir: Directory to save the summary
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
    """
    if not results_list:
        return

    summary_df = pd.DataFrame(results_list)
    summary_df = summary_df.sort_values('sharpe', ascending=False)
    summary_file = os.path.join(output_dir, f"region_summary_{asset_class}_{region}.csv")
    summary_df.to_csv(summary_file, index=False)
    logging.info(f"Saved region summary to {summary_file}")


def main():
    """Main function to run event study for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_event_study.log')

    logging.info("Starting Event Study Analysis")

    PARAMS = hlp.get_params()

    asset_classes = ['bond', 'equity']
    regions = ['americas', 'europe', 'apac']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'event_study')
    hlp.mkdir(output_base)

    theme_groupings_df, subnarratives_df = load_subnarrative_mappings(PARAMS)
    subnarratives_to_include = subnarratives_df['Subnarrative'].unique().tolist()
    logging.info(f"Will analyze {len(subnarratives_to_include)} subnarratives: {subnarratives_to_include}")

    all_aggregate_results_list = []
    all_subnarrative_results_list = []

    for asset_class, region in tqdm(list(itertools.product(asset_classes, regions)),
                                     desc="Processing asset/region combinations"):
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing {asset_class} - {region}")
        logging.info(f"{'='*60}")

        output_dir = os.path.join(output_base, f"{asset_class}_{region}")
        region_results_list = []

        try:
            results = run_full_event_study(asset_class, region, PARAMS,
                                            use_theme_data=False)
            save_event_study_results(results, asset_class, region, output_dir)

            for key, result in results.items():
                if 'error' not in result:
                    record = create_results_record(
                        asset_class, region, key, result['metrics'], theme=None
                    )
                    all_aggregate_results_list.append(record)
                    region_results_list.append(record)

        except Exception as e:
            logging.error(f"Error processing {asset_class} {region} aggregate: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

        for subnarrative in subnarratives_to_include:
            try:
                logging.info(f"\n--- Subnarrative: {subnarrative} ---")
                results = run_subnarrative_event_study(
                    asset_class, region, PARAMS, subnarrative, theme_groupings_df
                )

                if results:
                    safe_subnarrative = subnarrative.replace(' ', '_').replace('/', '_')
                    save_event_study_results(results, asset_class, region, output_dir,
                                              theme=safe_subnarrative)

                    for key, result in results.items():
                        if 'error' not in result:
                            record = create_results_record(
                                asset_class, region, key, result['metrics'], theme=subnarrative
                            )
                            all_subnarrative_results_list.append(record)
                            region_results_list.append(record)

            except Exception as e:
                logging.error(f"Error processing {asset_class} {region} {subnarrative}: {str(e)}")
                import traceback
                logging.error(traceback.format_exc())

        save_region_summary(region_results_list, output_dir, asset_class, region)

    if all_aggregate_results_list:
        agg_df = pd.DataFrame(all_aggregate_results_list)
        agg_df = agg_df.sort_values('sharpe', ascending=False)
        agg_file = os.path.join(output_base, 'all_aggregate_results_summary.csv')
        agg_df.to_csv(agg_file, index=False)
        logging.info(f"Saved aggregate results summary to {agg_file}")
        logging.info(f"\nTop 10 aggregate configs by Sharpe:\n{agg_df.head(10)}")

    if all_subnarrative_results_list:
        sub_df = pd.DataFrame(all_subnarrative_results_list)
        sub_df = sub_df.sort_values('sharpe', ascending=False)
        sub_file = os.path.join(output_base, 'all_subnarrative_results_summary.csv')
        sub_df.to_csv(sub_file, index=False)
        logging.info(f"Saved subnarrative results summary to {sub_file}")
        logging.info(f"\nTop 10 subnarratives by Sharpe:\n{sub_df.head(10)}")

    if all_aggregate_results_list or all_subnarrative_results_list:
        all_df = pd.DataFrame(all_aggregate_results_list + all_subnarrative_results_list)
        all_df = all_df.sort_values('sharpe', ascending=False)
        all_file = os.path.join(output_base, 'all_results_summary.csv')
        all_df.to_csv(all_file, index=False)
        logging.info(f"Saved combined results summary to {all_file}")

    hlp.print_completed_time(start_time)
    logging.info("Event Study Analysis Complete")


if __name__ == "__main__":
    main()
