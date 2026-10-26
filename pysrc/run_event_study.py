import argparse
import pandas as pd
import numpy as np
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
import itertools

import helpers as hlp
import portfolio_metrics as pm


DEFAULT_N_CORES = 8


def compute_neg_volume_chg(neg_vol: pd.Series) -> pd.Series:
    """
    Compute negative volume change feature.

    neg_volume_chg = daily percentage change of negative volume only

    Args:
        neg_vol: Negative volume series

    Returns:
        Negative volume change series (percentage change)
    """
    return neg_vol.pct_change().replace([np.inf, -np.inf], np.nan)


def compute_pos_volume_chg(pos_vol: pd.Series) -> pd.Series:
    """
    Compute positive volume change feature.

    pos_volume_chg = daily percentage change of positive volume only

    Args:
        pos_vol: Positive volume series

    Returns:
        Positive volume change series (percentage change)
    """
    return pos_vol.pct_change().replace([np.inf, -np.inf], np.nan)


def standardize_rolling(feature_srs: pd.Series, window: int = 63) -> pd.Series:
    """
    Standardize feature using rolling mean and std (z-score).

    z = (x_t - rolling_mean_{t-1}) / rolling_std_{t-1}

    The rolling mean and std are calculated using only past values (shifted by 1)
    to avoid lookahead bias. This ensures the z-score at time t only uses
    information available up to time t-1 for the standardization parameters.

    Args:
        feature_srs: Feature series to standardize
        window: Rolling window size in days

    Returns:
        Standardized feature series (z-scores)
    """
    rolling_mean = feature_srs.rolling(window=window, min_periods=window).mean().shift(1)
    rolling_std = feature_srs.rolling(window=window, min_periods=window).std().shift(1)
    rolling_std = rolling_std.where(rolling_std > 0, np.nan)
    return (feature_srs - rolling_mean) / rolling_std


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


GLOBAL_SUBREGIONS = ['americas', 'europe', 'apac']


def load_region_data(asset_class: str, region: str, params: dict,
                      use_theme_data: bool = False
                      ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load GDELT, returns, and holidays data for a region.

    When region='global', loads each of the three sub-regions and concatenates
    (GDELT row-wise; returns column-wise, since the country sets are
    non-overlapping). The combined frames are then handed to the same backtest
    pipeline that runs per-region, so estimate_optimal_holding_days produces a
    single holding_days that applies to every country in every region.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', 'apac', or 'global'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, load per-theme GDELT; else aggregate-theme

    Returns:
        Tuple of (gdelt_df, rets_df, is_holiday_df)
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']
    gdelt_snapped_dir = params.get('gdelt_snapped_per_country_subdir', 'snapped_per_country')

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)
    logging.info(f"Loading holidays data from {holidays_path}")
    is_holiday_df = load_holidays_data(holidays_path)

    sub_regions_list = GLOBAL_SUBREGIONS if region == 'global' else [region]

    gdelt_df_list = []
    rets_df_list = []
    for sub_region in sub_regions_list:
        if use_theme_data:
            gdelt_file = f"gdelt_weighted_{asset_class}_{sub_region}.csv"
        else:
            gdelt_file = f"gdelt_agg_theme_weighted_{asset_class}_{sub_region}.csv"
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                   params['gdelt_subdir'], gdelt_snapped_dir, gdelt_file)
        logging.info(f"Loading GDELT data from {gdelt_path}")
        gdelt_df_list.append(hlp.load_gdelt_data(gdelt_path))

        returns_file = f"{asset_class}_fut_returns_{sub_region}.csv"
        returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                     params['trading_subdir'], returns_file)
        logging.info(f"Loading returns data from {returns_path}")
        rets_df_list.append(hlp.load_returns_data(returns_path))

    gdelt_df = pd.concat(gdelt_df_list, ignore_index=True) if len(gdelt_df_list) > 1 else gdelt_df_list[0]
    if len(rets_df_list) > 1:
        rets_df = pd.concat(rets_df_list, axis=1).sort_index()
        if not rets_df.columns.is_unique:
            dup_cols_list = rets_df.columns[rets_df.columns.duplicated()].tolist()
            raise ValueError(
                f"load_region_data: duplicate country columns across sub-regions "
                f"when building global returns: {dup_cols_list}. Sub-regions are "
                f"expected to have non-overlapping country sets."
            )
    else:
        rets_df = rets_df_list[0]

    return gdelt_df, rets_df, is_holiday_df


def compute_features_for_agg_theme(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity, neg_volume_chg, pos_volume_chg) for aggregate theme GDELT data.

    Args:
        gdelt_df: GDELT aggregate theme DataFrame with columns:
                  Datetime, Country, Positive_Volume, Negative_Volume,
                  Neutral_Volume, Negative_Sentiment, Positive_Sentiment

    Returns:
        DataFrame with features, multi-index (Date, Country)
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime']).dt.normalize()

    gdelt_df['polarity'] = hlp.compute_polarity(
        gdelt_df['Positive_Sentiment'],
        gdelt_df['Negative_Sentiment'],
        gdelt_df['Positive_Volume'],
        gdelt_df['Negative_Volume']
    )

    gdelt_df = gdelt_df.sort_values(['Country', 'Datetime'])
    gdelt_df['neg_volume_chg'] = gdelt_df.groupby('Country')['Negative_Volume'].pct_change().replace([np.inf, -np.inf], np.nan)
    gdelt_df['pos_volume_chg'] = gdelt_df.groupby('Country')['Positive_Volume'].pct_change().replace([np.inf, -np.inf], np.nan)

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country'])
    if not gdelt_df.index.is_unique:
        n_dup = len(gdelt_df) - len(gdelt_df.index.unique())
        raise ValueError(
            f"compute_features_for_agg_theme: {n_dup} duplicate (Datetime, Country) "
            f"rows after dt.normalize(); upstream snap should yield one row per day."
        )

    return gdelt_df


def compute_features_for_theme_data(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity, neg_volume_chg, pos_volume_chg) for per-theme GDELT data.

    Args:
        gdelt_df: GDELT per-theme DataFrame with columns:
                  Datetime, Country, Theme, Positive_Sentiment, Negative_Sentiment,
                  Positive_Volume, Negative_Volume, Neutral_Volume

    Returns:
        DataFrame with features, multi-index (Date, Country, Theme)
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime']).dt.normalize()

    gdelt_df['polarity'] = hlp.compute_polarity(
        gdelt_df['Positive_Sentiment'],
        gdelt_df['Negative_Sentiment'],
        gdelt_df['Positive_Volume'],
        gdelt_df['Negative_Volume']
    )

    gdelt_df = gdelt_df.sort_values(['Country', 'Theme', 'Datetime'])
    gdelt_df['neg_volume_chg'] = gdelt_df.groupby(['Country', 'Theme'])['Negative_Volume'].pct_change().replace([np.inf, -np.inf], np.nan)
    gdelt_df['pos_volume_chg'] = gdelt_df.groupby(['Country', 'Theme'])['Positive_Volume'].pct_change().replace([np.inf, -np.inf], np.nan)

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country', 'Theme'])

    return gdelt_df


def add_standardized_features(features_df: pd.DataFrame,
                               group_cols: List[str] = ['Country']) -> pd.DataFrame:
    """
    Add standardized (z-score) versions of polarity, neg_volume_chg, pos_volume_chg.

    Adds 6 columns:
    - polarity_window63: polarity standardized with 63-day window
    - polarity_window252: polarity standardized with 252-day window
    - neg_volume_chg_window63: neg_volume_chg standardized with 63-day window
    - neg_volume_chg_window252: neg_volume_chg standardized with 252-day window
    - pos_volume_chg_window63: pos_volume_chg standardized with 63-day window
    - pos_volume_chg_window252: pos_volume_chg standardized with 252-day window

    Args:
        features_df: DataFrame with polarity, neg_volume_chg, pos_volume_chg columns
        group_cols: Columns to group by for rolling calculations

    Returns:
        DataFrame with added standardized feature columns
    """
    features_df = features_df.copy()

    for feature in ['polarity', 'neg_volume_chg', 'pos_volume_chg']:
        for window, suffix in [(63, 'window63'), (252, 'window252')]:
            col_name = f'{feature}_{suffix}'
            features_df[col_name] = features_df.groupby(group_cols)[feature].transform(
                lambda x, w=window: standardize_rolling(x, window=w)
            )

    return features_df


def scale_by_volatility(positions_df: pd.DataFrame, rets_df: pd.DataFrame,
                        vol_window: int = 63) -> pd.DataFrame:
    """
    Scale positions by inverse rolling volatility, frozen at event entry.

    An earlier version of this function multiplied positions by the
    daily-recomputed inverse volatility, which made the scaled positions drift
    every day even during a held event. That drift was charged transaction
    costs on every holding day, biasing reported Sharpes downward.

    This version freezes the inverse-vol weight at event entry (where
    "entry" = the first day the country's signed position becomes non-zero,
    or any subsequent day on which the sign flips) and holds that weight
    constant for the rest of the holding period. Positions are then
    renormalized to a gross exposure of one across active countries each day.
    Note: this daily renormalization causes held-country weights to shift
    whenever another country enters or exits, so transaction costs also fire
    on those co-entry/co-exit days, not only on the country's own entry/exit.

    Args:
        positions_df: DataFrame with raw signed positions (typically ±1 or 0).
        rets_df: Returns DataFrame for volatility calculation.
        vol_window: Rolling window for volatility calculation.

    Returns:
        DataFrame with volatility-scaled positions; gross exposure equals one
        on any day with at least one active position, else zero.
    """
    # Relax min_periods so holiday/missing-day NaN returns are skipped (not
    # treated as zero-variance observations that dampen vol).
    vol_min_periods = max(vol_window // 2, 20)
    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_min_periods).std().shift(1)
    inv_vol = (1 / rolling_vol).replace([np.inf, -np.inf], np.nan)
    inv_vol_aligned = inv_vol.reindex(positions_df.index)

    pos_signed = np.sign(positions_df.fillna(0))
    sign_change = pos_signed != pos_signed.shift(1).fillna(0)
    is_entry = (pos_signed != 0) & sign_change

    inv_vol_locked = inv_vol_aligned.where(is_entry, np.nan).ffill()
    inv_vol_locked = inv_vol_locked.where(pos_signed != 0, np.nan)

    scaled_positions = positions_df * inv_vol_locked

    gross = scaled_positions.abs().sum(axis=1).replace(0, np.nan)
    scaled_positions = scaled_positions.div(gross, axis=0).fillna(0)

    return scaled_positions


def compute_backtest_returns(positions_df: pd.DataFrame, rets_df: pd.DataFrame,
                              transaction_cost_bps: float = 2.0) -> pd.Series:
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


def step_event_state(z_row: pd.Series, ret_row: pd.Series, holiday_row: pd.Series,
                      holding_days: int, strategy: str, threshold: float,
                      days_remaining: Dict[str, int], event_start_sign: Dict[str, int],
                      countries: List[str]) -> Dict[str, float]:
    """
    Advance per-country event-trigger state by one day. Mutates
    ``days_remaining`` and ``event_start_sign`` in place. Returns the
    position row for this day (one float per country).

    Single source of truth for the event-trigger semantics: both the
    holding-days optimizer (``compute_sharpe_for_holding_days``) and the
    deployed backtest (``run_event_study_backtest``) call into this helper
    so the two paths cannot drift apart. Cooldown is implicit in
    ``days_remaining`` (set to ``holding_days`` at trigger; decrements only
    on non-holiday days), so the next eligible re-trigger lands on day
    ``trigger + holding_days`` by trading-day count.

    Args:
        z_row: z-score values keyed by country for this day.
        ret_row: Same-day returns (used by momentum / reversion to set the
            initial sign at trigger time).
        holiday_row: Boolean per-country holiday indicator for this day.
        holding_days: How many trading days a fresh trigger should hold.
        strategy: One of long, short, momentum, reversion, long_short, short_long.
        threshold: z-score trigger threshold (compared as ``z > threshold``
            for unidirectional, ``abs(z) > threshold`` for bidirectional).
        days_remaining: Per-country countdown; mutated in place.
        event_start_sign: Per-country sign locked in at last trigger; mutated in place.
        countries: Iterable of country labels to process.

    Returns:
        Dictionary mapping country to today's position (-1, 0, or +1).
    """
    bidirectional = strategy in ('long_short', 'short_long')
    positions_row = {}

    for country in countries:
        z_val = z_row[country] if country in z_row.index else np.nan
        is_holiday = bool(holiday_row[country]) if country in holiday_row.index else False
        ret_val = ret_row[country] if country in ret_row.index else 0

        if days_remaining[country] == 0 and not is_holiday:
            triggered = False
            trigger_sign = 1

            if bidirectional:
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
                elif strategy == 'long':
                    trigger_sign = 1
                else:
                    raise ValueError(f'Undefined strategy: {strategy}')

            if triggered:
                days_remaining[country] = holding_days
                event_start_sign[country] = trigger_sign

        if days_remaining[country] > 0:
            positions_row[country] = float(event_start_sign[country])
            if not is_holiday:
                days_remaining[country] -= 1
        else:
            positions_row[country] = 0.0

    return positions_row


def compute_sharpe_for_holding_days(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                                     threshold: float, holding_days: int,
                                     strategy: str, is_holiday_df: pd.DataFrame = None,
                                     transaction_cost_bps: float = 2.0,
                                     eval_start_idx: int = 0) -> float:
    """
    Compute Sharpe ratio for a given holding_days parameter over the full input window.

    Uses ``step_event_state`` to drive position generation so the optimizer
    sees exactly the same per-day semantics as the deployed backtest.

    Args:
        z_scores_df: DataFrame with z-scores
        rets_df: Returns DataFrame
        threshold: Z-score threshold
        holding_days: Number of days to hold
        strategy: Positioning strategy
        is_holiday_df: Holiday indicator DataFrame
        transaction_cost_bps: Transaction cost in basis points
        eval_start_idx: Position-index from which to compute the Sharpe (default 0,
            full window). Earlier rows are still simulated for state warm-up.

    Returns:
        Annualized Sharpe ratio
    """
    z_scores_df, rets_df = align_date_indices(z_scores_df, rets_df)

    if is_holiday_df is not None:
        is_holiday_df = is_holiday_df.copy()
        if hasattr(is_holiday_df.index, 'date'):
            is_holiday_df.index = pd.to_datetime(is_holiday_df.index.date)
        is_holiday_df = is_holiday_df.reindex(z_scores_df.index).fillna(False)

    countries = z_scores_df.columns.tolist()
    days_remaining = {c: 0 for c in countries}
    event_start_sign = {c: 1 for c in countries}

    positions_records = []
    for date in z_scores_df.index:
        z_row = z_scores_df.loc[date]
        ret_row = rets_df.loc[date] if date in rets_df.index else pd.Series(0, index=countries)
        if is_holiday_df is not None and date in is_holiday_df.index:
            holiday_row = is_holiday_df.loc[date]
        else:
            holiday_row = pd.Series(False, index=countries)

        pos_row = step_event_state(z_row, ret_row, holiday_row, holding_days, strategy,
                                    threshold, days_remaining, event_start_sign, countries)
        positions_records.append({'date': date, **pos_row})

    positions_df = pd.DataFrame(positions_records).set_index('date')
    positions_df = positions_df[countries]

    positions_df = scale_by_volatility(positions_df, rets_df, vol_window=63)
    net_rets = compute_backtest_returns(positions_df, rets_df, transaction_cost_bps)

    if eval_start_idx > 0:
        net_rets = net_rets.iloc[eval_start_idx:]
    net_rets = net_rets.dropna()
    if len(net_rets) < 63:
        return np.nan

    sharpe = net_rets.mean() / net_rets.std() * np.sqrt(252)
    return sharpe


def estimate_optimal_holding_days(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                                   threshold: float, strategy: str,
                                   is_holiday_df: pd.DataFrame = None,
                                   holding_days_range: range = range(1, 16),
                                   transaction_cost_bps: float = 2.0) -> int:
    """
    Find optimal holding_days that maximizes Sharpe ratio on the full training window.

    Uses an expanding-window walk-forward design: the caller passes all data up to
    train_end_date, and each candidate holding_days is scored on the Sharpe over
    that entire window. The OOS test is the next retrain_freq-day window in the
    outer backtest loop; no further train/validation split is needed here.

    Args:
        z_scores_df: DataFrame with z-scores (full training period)
        rets_df: Returns DataFrame (full training period)
        threshold: Z-score threshold
        strategy: Positioning strategy
        is_holiday_df: Holiday indicator DataFrame
        holding_days_range: Range of holding_days to search
        transaction_cost_bps: Transaction cost in basis points

    Returns:
        Optimal holding_days
    """
    train_rets = rets_df.reindex(z_scores_df.index)
    train_holidays = is_holiday_df.reindex(z_scores_df.index) if is_holiday_df is not None else None

    hd_list = list(holding_days_range)
    sharpes_list = []
    for hd in hd_list:
        sharpe = compute_sharpe_for_holding_days(
            z_scores_df, train_rets, threshold, hd, strategy,
            train_holidays, transaction_cost_bps
        )
        sharpes_list.append(sharpe)

    sharpes_srs = pd.Series(sharpes_list, index=hd_list, dtype=float)
    if sharpes_srs.notna().sum() == 0:
        logging.warning("estimate_optimal_holding_days: training Sharpes are all NaN; "
                        "falling back to holding_days=5")
        return 5

    best_holding_days = int(sharpes_srs.idxmax())
    return best_holding_days


def align_date_indices(df1: pd.DataFrame, df2: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align two DataFrames by converting datetime indices to date-only.

    Properly preprocessed data has one row per date per asset. Duplicate
    dates after normalization indicate an upstream aggregation problem
    (e.g., GDELT snapped at multiple intraday times). A plain mean across
    duplicates is wrong for sentiment data, which is volume-weighted in the
    upstream aggregator, so this function raises rather than silently
    masking the issue.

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
        n_extra = len(df1) - len(df1.index.unique())
        raise ValueError(
            f"align_date_indices: df1 has {n_extra} extra duplicate-date rows. "
            f"Aggregate upstream (use helpers.aggregate_gdelt_volume_weighted for "
            f"GDELT data) before calling this function."
        )
    if not df2.index.is_unique:
        n_extra = len(df2) - len(df2.index.unique())
        raise ValueError(
            f"align_date_indices: df2 has {n_extra} extra duplicate-date rows. "
            f"Verify returns data preprocessing upstream."
        )

    common_idx = df1.index.intersection(df2.index)
    return df1.loc[common_idx], df2.loc[common_idx]


def run_event_study_backtest(z_scores_df: pd.DataFrame, rets_df: pd.DataFrame,
                              threshold: float, strategy: str,
                              is_holiday_df: pd.DataFrame = None,
                              burn_in_days: int = 756,
                              retrain_freq: int = 63,
                              transaction_cost_bps: float = 2.0,
                              existing_holding_days_history_df: pd.DataFrame = None,
                              fixed_holding_days: int = None
                              ) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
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
        existing_holding_days_history_df: Optional DataFrame from a prior run
            of the same config (loaded from ``holding_days_*.csv``). For each
            retrain window whose ``train_end_date`` matches a saved row, the
            saved ``holding_days`` is reused instead of re-running the
            expensive ``estimate_optimal_holding_days``. New retrain windows
            (whose train_end_date is past the saved tail) fall through to a
            fresh estimate. Position generation still runs over the whole
            date range because ``step_event_state`` is cheap and we need
            full positions to recompute the returns series.

    Returns:
        Tuple of (portfolio returns series, holding_days history DataFrame,
        raw signed positions DataFrame indexed by date with country columns
        holding ±1 during a held event and 0 otherwise).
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

    # Build a lookup of saved holding_days keyed by train_end_date. Update mode
    # uses these to skip estimate_optimal_holding_days for already-computed
    # retrain windows. If existing history is empty or None, the map stays empty
    # and every retrain runs a fresh estimate (i.e., full-rerun semantics).
    saved_hd_map = {}
    if existing_holding_days_history_df is not None and len(existing_holding_days_history_df) > 0:
        prior_hd_df = existing_holding_days_history_df.copy()
        prior_hd_df['train_end_date'] = pd.to_datetime(prior_hd_df['train_end_date'])
        saved_hd_map = dict(zip(prior_hd_df['train_end_date'], prior_hd_df['holding_days']))
        logging.info(f"Update mode: {len(saved_hd_map)} saved holding_days entries available")

    train_end_idx = burn_in_days
    current_optimal_hd = 5
    n_reused = 0
    n_recomputed = 0

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        if train_end_date in saved_hd_map:
            current_optimal_hd = int(saved_hd_map[train_end_date])
            n_reused += 1
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                          f"reusing saved holding_days={current_optimal_hd}")
        elif fixed_holding_days is not None:
            # Fixed-h mode: skip the optimizer and use the user-specified holding period
            current_optimal_hd = int(fixed_holding_days)
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                          f"fixed holding_days={current_optimal_hd}")
        else:
            train_z = z_scores_df.loc[:train_end_date]
            train_rets = rets_df.loc[:train_end_date]
            train_holidays = is_holiday_df.loc[:train_end_date] if is_holiday_df is not None else None

            current_optimal_hd = estimate_optimal_holding_days(
                train_z, train_rets, threshold, strategy, train_holidays,
                holding_days_range=range(1, 16), transaction_cost_bps=transaction_cost_bps
            )
            n_recomputed += 1
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                          f"new optimal_holding_days={current_optimal_hd}")

        holding_days_history_list.append({
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'holding_days': current_optimal_hd
        })

        # Process each day in the test period with state tracking. Existing
        # events keep their original holding_days (already locked into
        # days_remaining at trigger time); only fresh triggers see the
        # newly-estimated current_optimal_hd. step_event_state is the same
        # helper compute_sharpe_for_holding_days uses, so optimizer and
        # deployed backtest cannot drift in their per-day semantics.
        for i in range(train_end_idx, test_end_idx):
            date = all_dates[i]
            z_row = z_scores_df.loc[date]
            ret_row = rets_df.loc[date] if date in rets_df.index else pd.Series(0, index=countries)

            if is_holiday_df is not None and date in is_holiday_df.index:
                holiday_row = is_holiday_df.loc[date]
            else:
                holiday_row = pd.Series(False, index=countries)

            positions_row = step_event_state(
                z_row, ret_row, holiday_row, current_optimal_hd, strategy, threshold,
                days_remaining, event_start_sign, countries
            )

            positions_records.append({'date': date, **positions_row})

        train_end_idx = test_end_idx

    if not positions_records:
        logging.warning("No test periods generated")
        return pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame()

    # Convert to DataFrame. Keep the raw ±1/0 positions before volatility
    # scaling so downstream consumers can measure days-in-position without
    # the sizing weights confusing "was there a position" checks.
    raw_positions_df = pd.DataFrame(positions_records).set_index('date')
    raw_positions_df = raw_positions_df[countries]

    # Apply volatility scaling for return computation only
    scaled_positions_df = scale_by_volatility(raw_positions_df, rets_df, vol_window=63)

    portfolio_rets = compute_backtest_returns(scaled_positions_df, rets_df, transaction_cost_bps)

    holding_days_history_df = pd.DataFrame(holding_days_history_list)

    if saved_hd_map:
        logging.info(f"Backtest complete: {n_reused} retrain windows reused, "
                      f"{n_recomputed} re-estimated")

    return portfolio_rets, holding_days_history_df, raw_positions_df


def load_existing_holding_days_history(output_dir: str, key: str,
                                         asset_class: str, region: str,
                                         theme_suffix: str
                                         ) -> Optional[pd.DataFrame]:
    """
    Load a previously-saved holding_days_history CSV for one config.

    File is at ``holding_days/holding_days_{safe_key}_{asset_class}_{region}.csv``
    and contains a 'theme' column; rows are filtered to match ``theme_suffix``.
    Missing/empty/malformed files yield None — callers should treat that as
    "no prior history" and let the backtest recompute every retrain window.

    Args:
        output_dir: Directory containing prior outputs.
        key: Config key, e.g. ``polarity_window63_zthresh2_long``.
        asset_class: 'bond' or 'equity'.
        region: 'americas', 'europe', 'apac', or 'global'.
        theme_suffix: ``'_agg'`` for aggregate runs, ``'_{safe_subnarrative}'``
            for subnarrative runs.

    Returns:
        DataFrame with columns at least (train_end_date, holding_days), or None.
    """
    safe_key = key.replace('.', '_')
    theme_name = theme_suffix[1:]  # '_agg' -> 'agg', '_Inflation' -> 'Inflation'
    hd_file = os.path.join(output_dir, 'holding_days',
                            f"holding_days_{safe_key}_{asset_class}_{region}.csv")
    if not os.path.exists(hd_file):
        return None
    try:
        hd_df = pd.read_csv(hd_file)
    except Exception as e:
        logging.warning(f"Could not read existing holding_days file {hd_file}: {e}; "
                         f"ignoring saved history for this config")
        return None
    if 'theme' in hd_df.columns:
        hd_df = hd_df[hd_df['theme'] == theme_name].drop(columns=['theme']).reset_index(drop=True)
    if len(hd_df) == 0 or 'train_end_date' not in hd_df.columns or 'holding_days' not in hd_df.columns:
        return None
    return hd_df


def run_full_event_study(asset_class: str, region: str,
                          params: dict, use_theme_data: bool = False,
                          theme: str = None,
                          output_dir: str = None,
                          force_rerun: bool = False,
                          fixed_holding_days: int = None) -> Dict:
    """
    Run complete event study for one asset class and region.
    Uses per-country snapped GDELT data (each country snapped at its own market close).

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, use per-theme data; if False, use aggregate
        theme: Theme name if use_theme_data is True
        output_dir: Directory where prior run's outputs (if any) live. Required
            for ``force_rerun=False`` to find saved holding_days CSVs.
        force_rerun: If True, ignore any prior outputs and recompute every
            retrain window from scratch. If False (default), load saved
            ``holding_days_*.csv`` per config and reuse those values for any
            ``train_end_date`` they cover, so only retrain windows past the
            saved tail trigger ``estimate_optimal_holding_days``.

    Returns:
        Dictionary with results for all feature/threshold/strategy combinations
    """
    if use_theme_data and theme is None:
        raise ValueError(
            "run_full_event_study: use_theme_data=True requires a specific theme. "
            "For aggregate analysis use use_theme_data=False, or call "
            "run_subnarrative_event_study with a subnarrative."
        )

    theme_suffix = f"_{theme}" if theme else "_agg"
    can_load_history = (not force_rerun) and output_dir is not None
    if can_load_history:
        logging.info(f"Update mode active for {asset_class} {region}: will reuse "
                      f"saved holding_days where available")

    logging.info(f"Running event study for {asset_class} {region}")

    gdelt_df, rets_df, is_holiday_df = load_region_data(
        asset_class, region, params, use_theme_data=use_theme_data
    )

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

    feature_cols = ['polarity_window63', 'polarity_window252',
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        polarity_and_volume_chg_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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

        # Create bidirectional z-score: positive when good news, negative when bad news.
        # Use >= for the tie-breaker so an exact tie (positive_signal == negative_signal)
        # resolves to the positive side, matching the natural reading of the rule.
        bidirectional_z = positive_signal.where(positive_signal >= negative_signal, -negative_signal)

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        bidirectional_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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

    Also derives a ``trigger_on`` column that disambiguates the polarity
    sign convention. Unidirectional polarity strategies (long, short,
    momentum, reversion) negate the z-score so they fire on extreme
    \\emph{negative} polarity (bad news). Bidirectional polarity strategies
    (long_short, short_long) use the raw z-score so they fire on either
    direction. Without this column, polarity rows in the summary table are
    not directly comparable across strategies.

    Args:
        config: Config string like 'polarity_window63_zthresh1_long',
                'neg_volume_chg_window63_zthresh1_long',
                'pos_volume_chg_window63_zthresh1_long', or
                'polarity_and_volume_chg_window63_zthresh1_long'

    Returns:
        Dictionary with feature, window, threshold, strategy, trigger_on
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
    else:
        parts = config.split('_', 1)
        feature = parts[0]
        remainder = parts[1]

    parts = remainder.split('_')
    window = int(parts[0].replace('window', ''))
    threshold = float(parts[1].replace('zthresh', ''))
    strategy = '_'.join(parts[2:])

    if feature in ('polarity', 'polarity_and_volume_chg'):
        trigger_on = 'either_extreme' if strategy in ('long_short', 'short_long') else 'bad_news'
    elif feature == 'neg_volume_chg':
        trigger_on = 'neg_volume_spike'
    elif feature == 'pos_volume_chg':
        trigger_on = 'pos_volume_spike'
    else:
        trigger_on = 'unknown'

    return {
        'feature': feature,
        'window': window,
        'threshold': threshold,
        'strategy': strategy,
        'trigger_on': trigger_on
    }


def _write_combined(filepath: str, new_df: pd.DataFrame, theme_name: str) -> None:
    """
    Write new_df to filepath, replacing any existing rows for theme_name.

    If the file already exists, rows with the matching theme are removed before
    appending so re-runs stay idempotent.
    """
    if os.path.exists(filepath):
        existing_df = pd.read_csv(filepath)
        existing_df = existing_df[existing_df['theme'] != theme_name]
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df
    combined_df.to_csv(filepath, index=False)


def save_event_study_results(results: Dict, asset_class: str, region: str,
                              output_dir: str, theme: str = None) -> None:
    """
    Save event study results to files.

    Results are written to subfolders:
      output_dir/metrics/event_study_metrics_{asset_class}_{region}.csv
      output_dir/holding_days/holding_days_{config}_{asset_class}_{region}.csv
      output_dir/returns/returns_{config}_{asset_class}_{region}.csv

    Each file has a 'theme' column. Calling this function multiple times (once
    for agg, once per subnarrative) merges results into the combined files.

    Args:
        results: Results dictionary from run_full_event_study
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results
        theme: Safe theme name (underscores, no spaces) or None for aggregate
    """
    hlp.mkdir(output_dir)
    theme_name = theme if theme else 'agg'

    metrics_dir = os.path.join(output_dir, 'metrics')
    hd_dir = os.path.join(output_dir, 'holding_days')
    returns_dir = os.path.join(output_dir, 'returns')
    positions_dir = os.path.join(output_dir, 'positions')
    hlp.mkdir(metrics_dir)
    hlp.mkdir(hd_dir)
    hlp.mkdir(returns_dir)
    hlp.mkdir(positions_dir)

    metrics_list = []
    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].to_dict()
            config_params = parse_config_to_dict(key)
            metrics.update(config_params)
            # Fraction of OOS trading days on which at least one country holds
            # a nonzero position. Rounded to two decimals; NaN when positions
            # are unavailable (older runs) or the series is empty.
            pos_df = result.get('positions_df')
            if pos_df is not None and not pos_df.empty:
                active_days_srs = (pos_df.fillna(0) != 0).any(axis=1)
                total_days = int(len(active_days_srs))
                metrics['pct_days_in_position'] = (
                    round(100.0 * int(active_days_srs.sum()) / total_days, 2)
                    if total_days > 0 else np.nan
                )
            else:
                metrics['pct_days_in_position'] = np.nan
            metrics_list.append(metrics)

    if metrics_list:
        new_metrics_df = pd.DataFrame(metrics_list)
        param_cols = ['feature', 'window', 'threshold', 'strategy', 'trigger_on']
        metric_cols = [c for c in new_metrics_df.columns if c not in param_cols]
        new_metrics_df = new_metrics_df[param_cols + metric_cols]
        new_metrics_df.insert(0, 'theme', theme_name)
        metrics_file = os.path.join(metrics_dir, f"event_study_metrics_{asset_class}_{region}.csv")
        _write_combined(metrics_file, new_metrics_df, theme_name)
        logging.info(f"Saved metrics for theme '{theme_name}' to {metrics_file}")

    for key, result in results.items():
        if 'error' not in result:
            safe_key = key.replace('.', '_')

            rets_srs = result['portfolio_returns']
            rets_df = pd.DataFrame({'date': rets_srs.index, 'return': rets_srs.values,
                                    'theme': theme_name})
            rets_file = os.path.join(returns_dir,
                                     f"returns_{safe_key}_{asset_class}_{region}.csv")
            _write_combined(rets_file, rets_df, theme_name)

            hd_df = result['holding_days_history'].copy()
            hd_df['theme'] = theme_name
            hd_file = os.path.join(hd_dir,
                                    f"holding_days_{safe_key}_{asset_class}_{region}.csv")
            _write_combined(hd_file, hd_df, theme_name)

            if 'positions_df' in result and result['positions_df'] is not None:
                pos_df = result['positions_df']
                if not pos_df.empty:
                    long_pos_df = pos_df.reset_index().melt(
                        id_vars='date', var_name='country', value_name='position')
                    long_pos_df['theme'] = theme_name
                    long_pos_df = long_pos_df[['date', 'theme', 'country', 'position']]
                    pos_file = os.path.join(positions_dir,
                                             f"positions_{safe_key}_{asset_class}_{region}.csv")
                    _write_combined(pos_file, long_pos_df, theme_name)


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
                                   theme_groupings_df: pd.DataFrame,
                                   output_dir: str = None,
                                   force_rerun: bool = False,
                                   fixed_holding_days: int = None) -> Dict:
    """
    Run event study for a specific subnarrative.
    Uses per-country snapped GDELT data (each country snapped at its own market close).

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        subnarrative: Subnarrative name to analyze
        theme_groupings_df: DataFrame with theme to subnarrative mappings
        output_dir: Directory where prior run's outputs live; required for
            update mode to find saved holding_days CSVs.
        force_rerun: If True, recompute every retrain window from scratch;
            if False (default), reuse saved holding_days where available.

    Returns:
        Dictionary with results for all feature/threshold/strategy combinations
    """
    safe_subnarrative = subnarrative.replace(' ', '_').replace('/', '_')
    theme_suffix = f"_{safe_subnarrative}"
    can_load_history = (not force_rerun) and output_dir is not None

    logging.info(f"Running event study for {asset_class} {region} - Subnarrative: {subnarrative}")

    gdelt_df, rets_df, is_holiday_df = load_region_data(
        asset_class, region, params, use_theme_data=True
    )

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

    gdelt_agg = hlp.aggregate_gdelt_volume_weighted(
        gdelt_filtered, group_cols=['Datetime', 'Country']
    )

    features_df = compute_features_for_agg_theme(gdelt_agg)
    features_df = add_standardized_features(features_df, group_cols=['Country'])

    logging.info(f"Features computed for subnarrative {subnarrative}")
    logging.info(f"Features DataFrame shape: {features_df.shape}")
    logging.info(f"Features DataFrame tail:\n{features_df.tail()}")

    results = {}

    feature_cols = ['polarity_window63', 'polarity_window252',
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        z_scores_df, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        polarity_and_volume_chg_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
        bidirectional_z = positive_signal.where(positive_signal >= negative_signal, -negative_signal)

        for threshold in thresholds:
            for strategy in bidirectional_strategies:
                key = f"{polarity_and_volume_chg_name}_zthresh{int(threshold)}_{strategy}"
                logging.info(f"Running backtest: {key}")

                try:
                    existing_hd_df = (
                        load_existing_holding_days_history(
                            output_dir, key, asset_class, region, theme_suffix)
                        if can_load_history else None
                    )
                    portfolio_rets, holding_days_history, positions_df = run_event_study_backtest(
                        bidirectional_z, rets_subset, threshold, strategy,
                        is_holiday_df=is_holiday_df,
                        burn_in_days=756,
                        retrain_freq=63,
                        transaction_cost_bps=2.0,
                        existing_holding_days_history_df=existing_hd_df,
                        fixed_holding_days=fixed_holding_days,
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    results[key] = {
                        'portfolio_returns': portfolio_rets,
                        'holding_days_history': holding_days_history,
                        'positions_df': positions_df,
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
        'trigger_on': config_params['trigger_on'],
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


ALL_REGIONS = ['americas', 'europe', 'apac', 'global']


def merge_with_existing_summary(new_records_list: List[Dict], summary_path: str,
                                  regions_run: List[str]) -> pd.DataFrame:
    """
    Merge newly-computed result records with an existing summary CSV.

    Drops only rows whose region was rerun in this invocation, so prior runs
    of unrelated regions stay intact. This is what lets us add 'global'
    without redoing the 30+ hour per-region pass.

    Caller must check ``new_records_list`` is non-empty before calling; an
    empty list means no fresh data was produced (e.g. all configs errored)
    and the existing file should be left alone rather than partially edited.

    Args:
        new_records_list: List of result dicts produced by this run (must be non-empty).
        summary_path: Path to the existing summary CSV (may not exist).
        regions_run: Regions that were rerun in this invocation; their rows
                     will be replaced rather than duplicated.

    Returns:
        Combined DataFrame ready to write back, sorted by Sharpe descending.
    """
    if not new_records_list:
        raise ValueError("merge_with_existing_summary called with empty new_records_list")

    new_df = pd.DataFrame(new_records_list)

    if os.path.exists(summary_path):
        existing_df = pd.read_csv(summary_path)
        if 'region' in existing_df.columns and len(regions_run) > 0:
            existing_df = existing_df[~existing_df['region'].isin(regions_run)]
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    if 'sharpe' in combined_df.columns:
        combined_df = combined_df.sort_values('sharpe', ascending=False)
    return combined_df


def process_asset_region(asset_class: str, region: str, params: dict,
                          theme_groupings_df: pd.DataFrame,
                          subnarratives_to_include: List[str],
                          output_base: str, log_dir: str,
                          worker_log: bool = True,
                          force_rerun: bool = False,
                          fixed_holding_days: int = None
                          ) -> Tuple[List[Dict], List[Dict]]:
    """
    Run the full event study for a single (asset_class, region) combination.

    Designed to be a self-contained unit of work that can be dispatched to a
    ProcessPoolExecutor worker. All inputs are plain-Python / pandas objects
    that pickle cleanly; outputs are lists of result dicts (no DataFrames
    leave the worker) so cross-process payloads stay small. Per-region output
    files are written here, since each worker has an exclusive subdirectory
    (output_base/{asset_class}_{region}) and cannot collide with peers.

    Args:
        asset_class: 'bond' or 'equity'.
        region: 'americas', 'europe', 'apac', or 'global'.
        params: Parameters dictionary from PARAMS.yaml.
        theme_groupings_df: Theme groupings DataFrame.
        subnarratives_to_include: Subnarrative names to evaluate.
        output_base: Root output directory (data/processed/event_study).
        log_dir: Directory in which to write the worker log file.
        worker_log: If True, redirect logging to a per-worker log file. Set
            to False when running in the parent process (n_cores=1) so we
            keep the parent's existing run_event_study.log handler.
        force_rerun: If True, ignore prior outputs and recompute every retrain
            window from scratch. If False (default), reuse saved holding_days
            from the per-config ``holding_days_*.csv`` files in
            ``output_base/{asset_class}_{region}/`` for any retrain windows
            they cover. Only new windows (whose ``train_end_date`` is past
            the saved tail) trigger ``estimate_optimal_holding_days``.

    Returns:
        Tuple of (aggregate_records_list, subnarrative_records_list) where
        each record is a flat dict produced by create_results_record.
    """
    if worker_log:
        log_filename = f"run_event_study_{asset_class}_{region}.log"
        hlp.setup_logging(log_filename, log_dir=log_dir)
        # Drop the StreamHandler so 8 concurrent workers don't all spam the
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
    aggregate_records_list = []
    subnarrative_records_list = []
    region_results_list = []

    try:
        results = run_full_event_study(asset_class, region, params,
                                        use_theme_data=False,
                                        output_dir=output_dir,
                                        force_rerun=force_rerun,
                                        fixed_holding_days=fixed_holding_days)
        save_event_study_results(results, asset_class, region, output_dir)

        for key, result in results.items():
            if 'error' not in result:
                record = create_results_record(
                    asset_class, region, key, result['metrics'], theme=None
                )
                aggregate_records_list.append(record)
                region_results_list.append(record)

    except Exception as e:
        logging.error(f"Error processing {asset_class} {region} aggregate: {str(e)}")
        logging.error(traceback.format_exc())

    for subnarrative in subnarratives_to_include:
        try:
            logging.info(f"--- Subnarrative: {subnarrative} ---")
            results = run_subnarrative_event_study(
                asset_class, region, params, subnarrative, theme_groupings_df,
                output_dir=output_dir, force_rerun=force_rerun,
                fixed_holding_days=fixed_holding_days,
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
                        subnarrative_records_list.append(record)
                        region_results_list.append(record)

        except Exception as e:
            logging.error(f"Error processing {asset_class} {region} {subnarrative}: {str(e)}")
            logging.error(traceback.format_exc())

    save_region_summary(region_results_list, output_dir, asset_class, region)

    return aggregate_records_list, subnarrative_records_list


def parse_args() -> argparse.Namespace:
    """Parse CLI args. --regions chooses which regions to run; --n_cores sets parallelism."""
    parser = argparse.ArgumentParser(description="Run event study analysis.")
    parser.add_argument(
        '--regions', nargs='+', default=ALL_REGIONS, choices=ALL_REGIONS,
        help=("Regions to process (default: all four). Pass --regions global "
              "to run only the combined cross-region strategy without redoing "
              "the per-region runs. The per-region directories and the "
              "summary CSV rows for regions not specified here are left "
              "untouched.")
    )
    parser.add_argument(
        '--n_cores', type=int, default=DEFAULT_N_CORES,
        help=(f"Number of worker processes to use across (asset_class, region) "
              f"combinations (default: {DEFAULT_N_CORES}). Set to 1 to run "
              f"sequentially in the parent process (useful for debugging).")
    )
    parser.add_argument(
        '--force_rerun', action='store_true', default=False,
        help=("Force a full rerun: ignore any saved holding_days_*.csv files "
              "and recompute every retrain window from scratch. Default is "
              "incremental-update mode: prior holding_days are reused for "
              "matching train_end_dates and only new retrain windows trigger "
              "the expensive estimate_optimal_holding_days call. Use this "
              "flag when raw data has been retroactively modified or when "
              "model hyperparameters (burn_in_days, retrain_freq, threshold "
              "grid, etc.) have changed.")
    )
    parser.add_argument(
        '--fixed_holding_days', type=int, default=None,
        help=("Skip the per-retrain holding-period optimizer and use this fixed "
              "h for every retrain window. Produces a parallel set of outputs "
              "that can be reported alongside the optimized h-star results so "
              "the reader can see how much of the Sharpe comes from the search "
              "over h vs the trigger structure itself. Typical values: 1, 5, "
              "10, 15. Default (None) runs the standard optimizer.")
    )
    parser.add_argument(
        '--output_subdir', type=str, default='event_study',
        help=("Subdirectory under data/processed/ to write results into. "
              "Default 'event_study' is the standard optimized-h output. Fixed-h "
              "sweeps should set this to e.g. 'event_study_h5' so they do not "
              "overwrite the optimized-h outputs.")
    )
    return parser.parse_args()


def main():
    """Main function to run event study for the requested asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_event_study.log')

    args = parse_args()
    regions = args.regions
    n_cores = max(1, int(args.n_cores))
    force_rerun = bool(args.force_rerun)
    fixed_h = args.fixed_holding_days

    logging.info("Starting Event Study Analysis")
    logging.info(f"Regions to run: {regions}")
    logging.info(f"Worker processes: {n_cores}")
    logging.info(f"Mode: {'full rerun' if force_rerun else 'incremental update'}")
    if fixed_h is not None:
        logging.info(f"Fixed holding period: h={fixed_h} (optimizer disabled)")

    PARAMS = hlp.get_params()

    asset_classes = ['bond', 'equity']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], args.output_subdir)
    hlp.mkdir(output_base)

    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])
    hlp.mkdir(log_dir)

    theme_groupings_df, subnarratives_df = load_subnarrative_mappings(PARAMS)
    subnarratives_to_include = subnarratives_df['Subnarrative'].unique().tolist()
    logging.info(f"Will analyze {len(subnarratives_to_include)} subnarratives: {subnarratives_to_include}")

    all_aggregate_results_list = []
    all_subnarrative_results_list = []

    combos_list = list(itertools.product(asset_classes, regions))

    # Cap workers at the number of (asset_class, region) tasks: extra workers
    # would idle since the only unit of parallelism is the outer combo.
    effective_n_cores = min(n_cores, len(combos_list))

    if effective_n_cores <= 1:
        logging.info("Running sequentially in the parent process (n_cores<=1)")
        for asset_class, region in tqdm(combos_list,
                                         desc="Processing asset/region combinations"):
            agg_records, sub_records = process_asset_region(
                asset_class, region, PARAMS, theme_groupings_df,
                subnarratives_to_include, output_base, log_dir,
                worker_log=False,
                force_rerun=force_rerun,
                fixed_holding_days=fixed_h,
            )
            all_aggregate_results_list.extend(agg_records)
            all_subnarrative_results_list.extend(sub_records)
    else:
        logging.info(f"Dispatching {len(combos_list)} combos to {effective_n_cores} workers")
        with ProcessPoolExecutor(max_workers=effective_n_cores) as executor:
            future_to_combo_dict = {
                executor.submit(
                    process_asset_region, asset_class, region, PARAMS,
                    theme_groupings_df, subnarratives_to_include,
                    output_base, log_dir, True, force_rerun, fixed_h,
                ): (asset_class, region)
                for asset_class, region in combos_list
            }

            for future in tqdm(as_completed(future_to_combo_dict),
                                total=len(future_to_combo_dict),
                                desc="Processing asset/region combinations"):
                asset_class, region = future_to_combo_dict[future]
                try:
                    agg_records, sub_records = future.result()
                    all_aggregate_results_list.extend(agg_records)
                    all_subnarrative_results_list.extend(sub_records)
                    logging.info(
                        f"Completed {asset_class} {region}: "
                        f"{len(agg_records)} aggregate, {len(sub_records)} subnarrative records"
                    )
                except Exception as e:
                    logging.error(f"Worker failed for {asset_class} {region}: {str(e)}")
                    logging.error(traceback.format_exc())

    agg_file = os.path.join(output_base, 'all_aggregate_results_summary.csv')
    if all_aggregate_results_list:
        agg_df = merge_with_existing_summary(all_aggregate_results_list, agg_file, regions)
        agg_df.to_csv(agg_file, index=False)
        logging.info(f"Saved aggregate results summary to {agg_file}")
        logging.info(f"\nTop 10 aggregate configs by Sharpe:\n{agg_df.head(10)}")
    else:
        logging.warning(f"No aggregate results produced; leaving {agg_file} unchanged.")

    sub_file = os.path.join(output_base, 'all_subnarrative_results_summary.csv')
    if all_subnarrative_results_list:
        sub_df = merge_with_existing_summary(all_subnarrative_results_list, sub_file, regions)
        sub_df.to_csv(sub_file, index=False)
        logging.info(f"Saved subnarrative results summary to {sub_file}")
        logging.info(f"\nTop 10 subnarratives by Sharpe:\n{sub_df.head(10)}")
    else:
        logging.warning(f"No subnarrative results produced; leaving {sub_file} unchanged.")

    all_file = os.path.join(output_base, 'all_results_summary.csv')
    combined_records_list = all_aggregate_results_list + all_subnarrative_results_list
    if combined_records_list:
        all_df = merge_with_existing_summary(combined_records_list, all_file, regions)
        all_df.to_csv(all_file, index=False)
        logging.info(f"Saved combined results summary to {all_file}")
    else:
        logging.warning(f"No results produced; leaving {all_file} unchanged.")

    hlp.print_completed_time(start_time)
    logging.info("Event Study Analysis Complete")


if __name__ == "__main__":
    main()
