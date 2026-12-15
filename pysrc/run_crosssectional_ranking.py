import pandas as pd
import numpy as np
import logging
import os
import time
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional, Any
import itertools

import helpers as hlp
import portfolio_metrics as pm


def scale_by_volatility(feature_srs: pd.Series, window: int = 63) -> pd.Series:
    """
    Scale feature by rolling volatility (divide by vol).

    Uses prior-period volatility (.shift(1)) to avoid lookahead bias.

    Args:
        feature_srs: Feature series to scale
        window: Rolling window size in days

    Returns:
        Volatility-scaled feature series
    """
    rolling_vol = feature_srs.rolling(window=window, min_periods=window).std().shift(1)
    rolling_vol = rolling_vol.where(rolling_vol > 0, np.nan)
    return feature_srs / rolling_vol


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


def compute_features_for_agg_theme(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity) for aggregate theme GDELT data.

    Args:
        gdelt_df: GDELT aggregate theme DataFrame

    Returns:
        DataFrame with features, multi-index (Datetime, Country)
    """
    gdelt_df = gdelt_df.copy()

    gdelt_df['polarity'] = hlp.compute_polarity(
        gdelt_df['Positive_Sentiment'],
        gdelt_df['Negative_Sentiment'],
        gdelt_df['Positive_Volume'],
        gdelt_df['Negative_Volume']
    )

    gdelt_df = gdelt_df.sort_values(['Country', 'Datetime'])

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country'])
    if not gdelt_df.index.is_unique:
        n_dup = len(gdelt_df) - len(gdelt_df.index.unique())
        raise ValueError(
            f"compute_features_for_agg_theme: {n_dup} duplicate (Datetime, Country) "
            f"rows; upstream snap should yield one row per (date, country)."
        )

    return gdelt_df


def add_feature_variants(features_df: pd.DataFrame,
                          group_cols: List[str] = ['Country']) -> pd.DataFrame:
    """
    Add feature variants for cross-sectional ranking.

    Only z-scored variants are included (mean-centered and vol-scaled per country
    via rolling window). Pure vol-scaled variants (polarity_vol*) are excluded
    because they carry persistent country-level mean biases that corrupt
    cross-sectional rankings.

    Variants:
    - polarity_z63: polarity standardized with 63d rolling window

    Args:
        features_df: DataFrame with polarity column
        group_cols: Columns to group by for rolling calculations

    Returns:
        DataFrame with added feature variant columns
    """
    features_df = features_df.copy()

    for feature in ['polarity']:
        features_df[f'{feature}_z63'] = features_df.groupby(group_cols)[feature].transform(
            lambda x: standardize_rolling(x, window=63)
        )

    return features_df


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
        Tuple of aligned DataFrames with date-only indices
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


def compute_linear_interp_weights(ranks: pd.Series) -> pd.Series:
    """
    Compute linear interpolation weights from ranks.

    Rank 1 gets weight +1, Rank N gets weight -1, with linear interpolation in between.
    weight = 1 - 2 * (rank - 1) / (N - 1)

    Args:
        ranks: Series of ranks (1 to N)

    Returns:
        Series of weights (-1 to +1)
    """
    n = ranks.notna().sum()
    if n <= 1:
        return pd.Series(0.0, index=ranks.index)

    # weight = 1 - 2 * (rank - 1) / (N - 1)
    weights = 1 - 2 * (ranks - 1) / (n - 1)
    return weights


def compute_volatility_scaled_positions(weights: pd.Series, volatilities: pd.Series) -> pd.Series:
    """
    Compute inverse-vol-weighted positions normalized to gross exposure of 1.

    Each weight is divided by its asset's volatility, then both legs are
    rescaled so |sum(positions)| has unit gross exposure. Risk-neutrality
    (sum(long*vol) == sum(short*vol)) is achieved only when the input
    weight vector is symmetric (e.g. linear-interp weights of [..., +w_k,
    ..., -w_k, ...] or quintile/decile weights of [+1...+1, -1...-1] with
    equal counts). Asymmetric weight inputs produce a portfolio whose
    long/short risk legs are not balanced.

    Args:
        weights: Position weights (-1 to +1), nominally symmetric.
        volatilities: Asset volatilities (must be positive).

    Returns:
        Volatility-scaled positions; risk-neutral iff inputs are symmetric.
    """
    weights = weights.copy()
    volatilities = volatilities.copy()

    valid_mask = weights.notna() & volatilities.notna() & (volatilities > 0)
    if valid_mask.sum() == 0:
        return pd.Series(0.0, index=weights.index)

    weights_valid = weights[valid_mask]
    vols_valid = volatilities[valid_mask]

    inv_vol = 1 / vols_valid
    vol_weighted = weights_valid * inv_vol

    long_mask = vol_weighted > 0
    short_mask = vol_weighted < 0

    long_sum = vol_weighted[long_mask].sum()
    short_sum = abs(vol_weighted[short_mask].sum())

    total = long_sum + short_sum
    if total > 0:
        vol_weighted[long_mask] = vol_weighted[long_mask] / total
        vol_weighted[short_mask] = vol_weighted[short_mask] / total

    result = pd.Series(0.0, index=weights.index)
    result[valid_mask] = vol_weighted.values

    return result


def compute_cross_sectional_dispersion(feature_row: pd.Series,
                                         method: str = 'std') -> float:
    """
    Compute cross-sectional dispersion of features.

    Args:
        feature_row: Feature values for all securities on one day
        method: 'std' for standard deviation, 'iqr' for interquartile range

    Returns:
        Dispersion value
    """
    valid_values = feature_row.dropna()
    if len(valid_values) < 2:
        return np.nan

    if method == 'std':
        return valid_values.std()
    elif method == 'iqr':
        return valid_values.quantile(0.75) - valid_values.quantile(0.25)
    else:
        return valid_values.std()


def compute_daily_positions(feature_row: pd.Series, volatility_row: pd.Series,
                             is_long_highest_ranking: bool, portfolio_type: str = 'full',
                             extreme_pct: float = 0.2) -> pd.Series:
    """
    Compute positions for a single day based on feature ranking.

    Args:
        feature_row: Feature values for all securities on one day
        volatility_row: Volatility values for all securities on one day
        is_long_highest_ranking: If True, highest ranked gets long; if False, short
        portfolio_type: 'full' (all securities), 'quintile' (top/bottom 20%),
                       'decile' (top/bottom 10%), or 'custom' (custom extreme_pct)
        extreme_pct: Percentage of securities in each tail for 'custom' portfolio_type

    Returns:
        Position weights for each security
    """
    valid_mask = feature_row.notna()
    if valid_mask.sum() <= 1:
        return pd.Series(0.0, index=feature_row.index)

    ranks = feature_row.rank(ascending=False, method='average')
    n_valid = valid_mask.sum()

    if portfolio_type == 'quintile':
        extreme_pct = 0.2
    elif portfolio_type == 'decile':
        extreme_pct = 0.1

    if portfolio_type in ['quintile', 'decile', 'custom']:
        n_extreme = max(1, int(n_valid * extreme_pct))
        if 2 * n_extreme > n_valid:
            raise ValueError(
                f"compute_daily_positions: extreme_pct={extreme_pct} with n_valid={n_valid} "
                f"yields n_extreme={n_extreme}, which causes top and bottom masks to overlap. "
                f"Use extreme_pct <= 0.5 or pick a portfolio_type with smaller extremes."
            )

        top_threshold = n_extreme
        bottom_threshold = n_valid - n_extreme + 1

        top_mask = ranks <= top_threshold
        bottom_mask = ranks >= bottom_threshold

        weights = pd.Series(0.0, index=feature_row.index)

        if is_long_highest_ranking:
            weights[top_mask] = 1.0
            weights[bottom_mask] = -1.0
        else:
            weights[top_mask] = -1.0
            weights[bottom_mask] = 1.0
    else:
        weights = compute_linear_interp_weights(ranks)

        if not is_long_highest_ranking:
            weights = -weights

    positions = compute_volatility_scaled_positions(weights, volatility_row)

    return positions


def compute_backtest_sharpe(features_df: pd.DataFrame, rets_df: pd.DataFrame,
                             is_long_highest_ranking: bool,
                             vol_window: int = 63,
                             transaction_cost_bps: float = 3.0,
                             portfolio_type: str = 'full',
                             rebalance_frequency: int = 1,
                             rolling_vol: pd.DataFrame = None,
                             eval_start_idx: int = 0,
                             is_holiday_df: pd.DataFrame = None) -> float:
    """
    Compute backtest Sharpe ratio for given parameters.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        is_long_highest_ranking: Direction parameter
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        portfolio_type: 'full' (all securities), 'quintile' (top/bottom 20%), 'decile' (top/bottom 10%)
        rebalance_frequency: Rebalance every N days (matches deployed strategy
            cadence so TC accounting in validation Sharpe matches deployment).
        rolling_vol: Optional pre-computed rolling vol (DataFrame indexed like
            features_df). If provided, no in-function vol computation occurs,
            so the caller can pass vol that uses pre-validation burn-in
            history rather than wasting the first vol_window days of the
            validation slice. vol[t] is observable at end of t (the position
            sized with vol[t] earns rets[t+1] via positions.shift(1)), so no
            shift is required for non-lookahead use.
        eval_start_idx: Position-index in features_df from which to compute
            the Sharpe (earlier days are still used for position formation
            and TC accounting but excluded from the Sharpe statistic).
        is_holiday_df: Optional holiday indicator DataFrame. When provided,
            holiday countries have their prior position carried rather than
            a fresh position computed, matching the deployed backtest behavior.

    Returns:
        Annualized Sharpe ratio
    """
    features_df, rets_df = align_date_indices(features_df, rets_df)

    if rolling_vol is None:
        vol_min_periods = max(vol_window // 2, 20)
        # .shift(1) so the vol used at date t depends only on rets through t-1.
        # This avoids subtle lookahead for late-closing countries whose rets[t]
        # has not been realized yet at the regional MIN snap time.
        rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_min_periods).std().shift(1)
    else:
        rolling_vol = rolling_vol.reindex(features_df.index)

    if is_holiday_df is not None:
        is_holiday_df = is_holiday_df.reindex(features_df.index)

    positions_df = pd.DataFrame(0.0, index=features_df.index, columns=features_df.columns)
    last_positions = pd.Series(0.0, index=features_df.columns)

    rebalance_counter = 0
    for date in features_df.index:
        if rebalance_counter % rebalance_frequency == 0:
            vol_row = rolling_vol.loc[date]
            feature_row = features_df.loc[date]
            new_positions = compute_daily_positions(feature_row, vol_row, is_long_highest_ranking, portfolio_type)
            if is_holiday_df is not None and date in is_holiday_df.index:
                holiday_row = is_holiday_df.loc[date]
                holiday_countries = [c for c in new_positions.index
                                      if c in holiday_row.index and bool(holiday_row[c])
                                      and c in last_positions.index]
                for c in holiday_countries:
                    new_positions[c] = last_positions[c]
                holiday_gross = float(sum(abs(new_positions[c]) for c in holiday_countries))
                non_holiday_mask = ~new_positions.index.isin(holiday_countries)
                non_holiday_gross = float(new_positions[non_holiday_mask].abs().sum())
                remaining_budget = max(0.0, 1.0 - holiday_gross)
                if non_holiday_gross > 0 and remaining_budget > 0:
                    scale = remaining_budget / non_holiday_gross
                    new_positions[non_holiday_mask] = new_positions[non_holiday_mask] * scale
                elif non_holiday_gross > 0:
                    new_positions[non_holiday_mask] = 0.0
            last_positions = new_positions
        positions_df.loc[date] = last_positions
        rebalance_counter += 1

    rets_aligned = rets_df.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    position_changes.iloc[0] = positions_df.iloc[0].abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost
    if eval_start_idx > 0:
        net_rets = net_rets.iloc[eval_start_idx:]
    net_rets = net_rets.dropna()

    if len(net_rets) < 63:
        return np.nan

    sharpe = net_rets.mean() / net_rets.std() * np.sqrt(252)
    return sharpe


def run_crosssectional_backtest(features_df: pd.DataFrame, rets_df: pd.DataFrame,
                                  burn_in_days: int = 756,
                                  retrain_freq: int = 63,
                                  vol_window: int = 63,
                                  transaction_cost_bps: float = 3.0,
                                  rebalance_frequency: int = 1,
                                  portfolio_type: str = 'full',
                                  use_dispersion_filter: bool = False,
                                  dispersion_percentile: float = 50.0,
                                  dispersion_method: str = 'std',
                                  is_holiday_df: pd.DataFrame = None) -> Tuple[pd.Series, pd.DataFrame, Dict]:
    """
    Run cross-sectional ranking backtest with burn-in direction selection.

    The long/short direction (is_long_highest_ranking) is selected ONCE using
    only the first burn_in_days of data, then locked for the entire OOS period.
    This avoids repeated direction re-selection which conflates in-sample
    optimization noise with true alpha direction.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        burn_in_days: Initial training period before first OOS prediction;
            also the period used for the one-time direction selection
        retrain_freq: Days between window boundaries (dispersion threshold is
            updated each window; direction is NOT re-selected)
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        rebalance_frequency: Rebalance every N days (1=daily, 5=weekly, 21=monthly)
        portfolio_type: 'full' (all securities), 'quintile' (top/bottom 20%), 'decile' (top/bottom 10%)
        use_dispersion_filter: If True, only trade when dispersion exceeds threshold
        dispersion_percentile: Only trade when dispersion > this percentile (0-100)
        dispersion_method: 'std' or 'iqr' for dispersion calculation

    Returns:
        Tuple of (portfolio returns, direction history DataFrame, metrics dict).
        The direction history records the burn-in direction for each OOS window.
    """
    logging.info("Running cross-sectional ranking backtest (burn-in direction selection)")

    features_df, rets_df = align_date_indices(features_df, rets_df)
    all_dates = features_df.index.sort_values()

    if len(all_dates) <= burn_in_days:
        logging.warning(f"Not enough data: {len(all_dates)} days, need {burn_in_days}")
        return pd.Series(dtype=float), pd.DataFrame(), {}

    vol_min_periods = max(vol_window // 2, 20)
    # .shift(1): vol[t] depends only on rets through t-1 to avoid lookahead
    # for late-closing countries whose rets[t] is not yet realized at snap time.
    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_min_periods).std().shift(1)

    # Select direction ONCE on burn-in data, then lock for the entire OOS period.
    # Sharpe(short_highest) ≈ -Sharpe(long_highest); the approximation error is
    # -2 * E[TC] / std(net_rets) * sqrt(252), which is negligible at 3 bps TC.
    burn_in_features = features_df.iloc[:burn_in_days]
    burn_in_rets = rets_df.reindex(burn_in_features.index)
    burn_in_vol = rolling_vol.reindex(burn_in_features.index)
    burn_in_holidays = is_holiday_df.reindex(burn_in_features.index) if is_holiday_df is not None else None
    sharpe_long_highest_burnin = compute_backtest_sharpe(
        burn_in_features, burn_in_rets, is_long_highest_ranking=True,
        vol_window=vol_window, transaction_cost_bps=transaction_cost_bps,
        portfolio_type=portfolio_type, rebalance_frequency=rebalance_frequency,
        rolling_vol=burn_in_vol, eval_start_idx=vol_window,
        is_holiday_df=burn_in_holidays
    )

    if pd.isna(sharpe_long_highest_burnin):
        is_long_highest_ranking = True
        logging.warning("Burn-in Sharpe is NaN; defaulting to long-highest direction")
    else:
        is_long_highest_ranking = sharpe_long_highest_burnin >= 0

    burnin_sharpe_str = f"{sharpe_long_highest_burnin:.3f}" if pd.notna(sharpe_long_highest_burnin) else "NaN"
    logging.info(f"Direction selected on burn-in ({burn_in_days} days): "
                 f"long_highest_sharpe={burnin_sharpe_str}, "
                 f"selected_long_highest={is_long_highest_ranking}")

    direction_history_list = []
    positions_df = pd.DataFrame(0.0, index=features_df.index, columns=features_df.columns)
    n_filtered_days = 0

    train_end_idx = burn_in_days
    # Initialize as zeros so the holiday carry-forward logic on the first OOS
    # day (`last_positions is not None`) is well-defined and a holiday country
    # gets a 0 position rather than a fresh feature-driven position.
    last_positions = pd.Series(0.0, index=features_df.columns)
    # Counter persists across retrain boundaries so the rebalance cadence is
    # continuous across retrain windows.
    rebalance_counter = 0

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        if use_dispersion_filter:
            train_features_full = features_df.iloc[:train_end_idx]
            all_dispersions_train = train_features_full.apply(
                lambda row: compute_cross_sectional_dispersion(row, method=dispersion_method),
                axis=1
            )
            dispersion_threshold = all_dispersions_train.quantile(dispersion_percentile / 100.0)
        else:
            dispersion_threshold = None

        direction_history_list.append({
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'burnin_sharpe_long_highest': sharpe_long_highest_burnin,
            'is_long_highest_ranking': is_long_highest_ranking,
            'dispersion_threshold': dispersion_threshold
        })

        logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                     f"using locked direction long_highest={is_long_highest_ranking}")

        for i in range(train_end_idx, test_end_idx):
            date = all_dates[i]

            if rebalance_counter % rebalance_frequency == 0:
                feature_row = features_df.loc[date]
                if use_dispersion_filter:
                    current_dispersion = compute_cross_sectional_dispersion(feature_row, method=dispersion_method)
                    if pd.isna(current_dispersion) or current_dispersion < dispersion_threshold:
                        n_filtered_days += 1
                        if last_positions is not None:
                            positions_df.loc[date] = last_positions
                        continue
                vol_row = rolling_vol.loc[date]
                new_positions = compute_daily_positions(feature_row, vol_row, is_long_highest_ranking, portfolio_type)
                # On a country's holiday, pin its prior position (market closed,
                # cannot trade) and scale ONLY the non-holiday slice to fill
                # the remaining gross-of-1 budget. The previous implementation
                # carried holidays then renormalized everything together, which
                # rescaled the holiday weight and produced a spurious "trade"
                # in TC accounting on a closed market.
                if is_holiday_df is not None and date in is_holiday_df.index and last_positions is not None:
                    holiday_row = is_holiday_df.loc[date]
                    holiday_countries = [c for c in new_positions.index
                                          if c in holiday_row.index and bool(holiday_row[c])
                                          and c in last_positions.index]
                    for c in holiday_countries:
                        new_positions[c] = last_positions[c]
                    holiday_gross = float(sum(abs(new_positions[c]) for c in holiday_countries))
                    non_holiday_mask = ~new_positions.index.isin(holiday_countries)
                    non_holiday_gross = float(new_positions[non_holiday_mask].abs().sum())
                    remaining_budget = max(0.0, 1.0 - holiday_gross)
                    if non_holiday_gross > 0 and remaining_budget > 0:
                        scale = remaining_budget / non_holiday_gross
                        new_positions[non_holiday_mask] = new_positions[non_holiday_mask] * scale
                    elif non_holiday_gross > 0:
                        new_positions[non_holiday_mask] = 0.0
                last_positions = new_positions
                positions_df.loc[date] = last_positions
            elif last_positions is not None:
                positions_df.loc[date] = last_positions
            rebalance_counter += 1

        train_end_idx = test_end_idx

    test_start_date = all_dates[burn_in_days]
    positions_df = positions_df.loc[test_start_date:]

    if use_dispersion_filter:
        logging.info(f"Dispersion filter skipped {n_filtered_days} rebalance days")

    test_rets_aligned = rets_df.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * test_rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    position_changes.iloc[0] = positions_df.iloc[0].abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost

    direction_history_df = pd.DataFrame(direction_history_list)

    training_info = {
        'first_test_date': test_start_date,
        'use_dispersion_filter': use_dispersion_filter,
        'dispersion_percentile': dispersion_percentile if use_dispersion_filter else None,
        'retrain_freq': retrain_freq,
        'burnin_sharpe_long_highest': float(sharpe_long_highest_burnin) if pd.notna(sharpe_long_highest_burnin) else None,
        'is_long_highest_ranking': is_long_highest_ranking,
        'pct_long_highest_periods': float(direction_history_df['is_long_highest_ranking'].mean()) if len(direction_history_df) > 0 else None
    }

    return net_rets, direction_history_df, training_info


def load_global_data_for_crosssec(
    asset_class: str,
    params: dict,
    use_theme_data: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and stack GDELT + returns data across all regions for global cross-sectional ranking.

    Each region's snapped GDELT file uses its own regional snap time (APAC 10 AM UTC,
    Europe 3 PM UTC, Americas 8 PM UTC). Feature variants are computed per-country
    using time-series rolling windows (not cross-sectional), so stacking across regions
    introduces no snap-time lookahead. This mirrors the approach in
    trainers/data_loader.py::load_asset_class_data used for individual models.

    Args:
        asset_class: 'bond' or 'equity'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, load gdelt_weighted (per-theme); else gdelt_agg_theme_weighted

    Returns:
        Tuple of (gdelt_df, rets_df, is_holiday_df) covering all regions
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    gdelt_frames = []
    rets_frames = []

    for region in ['americas', 'europe', 'apac']:
        prefix = 'gdelt_weighted' if use_theme_data else 'gdelt_agg_theme_weighted'
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                   params['gdelt_subdir'], params['gdelt_snapped_subdir'],
                                   f"{prefix}_{asset_class}_{region}.csv")
        rets_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  params['trading_subdir'],
                                  f"{asset_class}_fut_returns_{region}.csv")

        if not (os.path.exists(gdelt_path) and os.path.exists(rets_path)):
            logging.warning(f"Missing data for {region}; skipping in global load")
            continue

        gdelt_frames.append(hlp.load_gdelt_data(gdelt_path))
        rets_frames.append(hlp.load_returns_data(rets_path))

    if not gdelt_frames:
        raise RuntimeError(f"No regional data loaded for asset_class={asset_class}")

    gdelt_df = pd.concat(gdelt_frames, axis=0, ignore_index=True)
    # Normalize timestamps to date-only so stacking three regions (APAC 10 AM,
    # Europe 3 PM, Americas 8 PM UTC) produces a unique (date, country) index
    # rather than three rows per date at different intraday times.
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime']).dt.normalize()

    rets_df = pd.concat(rets_frames, axis=1)
    rets_df = rets_df.loc[:, ~rets_df.columns.duplicated()]
    rets_df.index = pd.to_datetime(rets_df.index).normalize()

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)
    is_holiday_df.index = pd.to_datetime(is_holiday_df.index).normalize()

    logging.info(f"Global load: {len(gdelt_df):,} GDELT rows, {len(rets_df.columns)} countries, "
                 f"{len(rets_df)} dates")
    return gdelt_df, rets_df, is_holiday_df


def run_full_crosssectional_ranking(asset_class: str, region: str,
                                      params: dict, use_theme_data: bool = False,
                                      theme: str = None,
                                      forecast_horizon: int = 1) -> Dict:
    """
    Run complete cross-sectional ranking analysis for one asset class and region.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', 'apac', or 'global'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, use per-theme data; if False, use aggregate
        theme: Theme name if use_theme_data is True
        forecast_horizon: Forecast horizon in days. Sets rebalance_frequency to match
            so the hold period always equals the prediction horizon (1=daily, 5=weekly).

    Returns:
        Dictionary with results for all feature variants
    """
    logging.info(f"Running cross-sectional ranking for {asset_class} {region}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    if region == 'global':
        gdelt_df, rets_df, is_holiday_df = load_global_data_for_crosssec(
            asset_class, params, use_theme_data=use_theme_data
        )
    else:
        if use_theme_data:
            gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        else:
            gdelt_file = f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv"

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

    if use_theme_data:
        if theme is not None:
            gdelt_df = gdelt_df[gdelt_df['Theme'] == theme]
        gdelt_df_indexed = gdelt_df.copy()
        gdelt_df_indexed['polarity'] = hlp.compute_polarity(
            gdelt_df_indexed['Positive_Sentiment'],
            gdelt_df_indexed['Negative_Sentiment'],
            gdelt_df_indexed['Positive_Volume'],
            gdelt_df_indexed['Negative_Volume']
        )

        gdelt_df_indexed = gdelt_df_indexed.sort_values(['Country', 'Theme', 'Datetime'])

        gdelt_df_indexed = gdelt_df_indexed.set_index(['Datetime', 'Country', 'Theme'])
        features_df = add_feature_variants(gdelt_df_indexed, group_cols=['Country', 'Theme'])
    else:
        features_df = compute_features_for_agg_theme(gdelt_df)
        features_df = add_feature_variants(features_df, group_cols=['Country'])

    logging.info("Features computed successfully")
    logging.info(f"Features DataFrame shape: {features_df.shape}")
    logging.info(f"Features DataFrame tail:\n{features_df.tail()}")

    results = {}

    feature_cols = ['polarity_z63']

    countries = rets_df.columns.tolist()

    for feature_col in feature_cols:
        logging.info(f"Processing feature: {feature_col}")

        if use_theme_data:
            feat_df = features_df[feature_col].unstack('Country').unstack('Theme')
            if theme is not None:
                feat_df = feat_df.xs(theme, level='Theme', axis=1)
        else:
            feat_df = features_df[feature_col].unstack('Country')

        feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                        if hasattr(feat_df.index, 'get_level_values')
                                        else feat_df.index)

        common_countries = [c for c in countries if c in feat_df.columns]
        feat_df = feat_df[common_countries]
        rets_subset = rets_df[common_countries]

        try:
            portfolio_rets, direction_history, training_info = run_crosssectional_backtest(
                feat_df, rets_subset,
                burn_in_days=756,
                retrain_freq=63,
                vol_window=63,
                transaction_cost_bps=3.0,
                is_holiday_df=is_holiday_df,
                rebalance_frequency=forecast_horizon,
                portfolio_type='quintile',
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            results[feature_col] = {
                'portfolio_returns': portfolio_rets,
                'direction_history': direction_history,
                'training_info': training_info,
                'metrics': metrics
            }

            pct_long = training_info.get('pct_long_highest_periods')
            logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")
            if pct_long is not None:
                logging.info(f"  Pct of OOS periods using long-highest: {pct_long:.0%}")

        except Exception as e:
            logging.error(f"Error in {feature_col}: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())
            results[feature_col] = {'error': str(e)}

    return results


def run_composite_crosssectional_ranking(asset_class: str, region: str,
                                           params: dict,
                                           theme_groupings_df: pd.DataFrame,
                                           forecast_horizon: int = 1) -> Dict:
    """
    Run cross-sectional ranking using a composite signal that averages z-scores
    across all subnarratives per (date, country).

    Rather than testing each subnarrative independently (which inflates Sharpe via
    multiple testing), this computes polarity_z63 and polarity_z252 for each
    subnarrative separately, then averages across subnarratives to form a single
    composite signal. Each subnarrative contributes equally regardless of news volume.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', 'apac', or 'global'
        params: Parameters dictionary from PARAMS.yaml
        theme_groupings_df: DataFrame with Theme -> Subnarrative mappings

    Returns:
        Dictionary with results keyed by feature name ('composite_z63', 'composite_z252')
    """
    logging.info(f"Running composite cross-sectional ranking for {asset_class} {region}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    if region == 'global':
        gdelt_df, rets_df, is_holiday_df = load_global_data_for_crosssec(
            asset_class, params, use_theme_data=True
        )
    else:
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  params['gdelt_subdir'], params['gdelt_snapped_subdir'],
                                  f"gdelt_weighted_{asset_class}_{region}.csv")
        rets_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  params['trading_subdir'],
                                  f"{asset_class}_fut_returns_{region}.csv")
        holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                      params['holidays_subdir'],
                                      f"{asset_class}_fut_holidays.csv")

        logging.info(f"Loading GDELT data from {gdelt_path}")
        gdelt_df = hlp.load_gdelt_data(gdelt_path)
        logging.info(f"Loading returns data from {rets_path}")
        rets_df = hlp.load_returns_data(rets_path)
        logging.info(f"Loading holidays data from {holidays_path}")
        is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

    subnarratives = theme_groupings_df['Subnarrative'].unique().tolist()
    logging.info(f"Building composite signal from {len(subnarratives)} subnarratives")

    # Compute per-subnarrative z-score signals, then average across subnarratives.
    # Averaging after z-scoring gives equal weight to each subnarrative regardless
    # of its raw news volume.
    z63_frames = []
    z252_frames = []

    for subnarrative in subnarratives:
        themes_for_sub = theme_groupings_df[
            theme_groupings_df['Subnarrative'] == subnarrative
        ]['Theme'].tolist()

        sub_data = gdelt_df[gdelt_df['Theme'].isin(themes_for_sub)]
        if len(sub_data) == 0:
            continue

        sub_agg = hlp.aggregate_gdelt_volume_weighted(
            sub_data, group_cols=['Datetime', 'Country']
        )
        sub_features = compute_features_for_agg_theme(sub_agg)
        sub_features = add_feature_variants(sub_features, group_cols=['Country'])

        z63_frames.append(sub_features['polarity_z63'].unstack('Country'))
        z252_frames.append(sub_features['polarity_z252'].unstack('Country'))

    if not z63_frames:
        raise ValueError(f"No subnarrative data found for {asset_class} {region}")

    composite_z63_df = pd.concat(z63_frames, axis=0).groupby(level=0).mean()
    composite_z252_df = pd.concat(z252_frames, axis=0).groupby(level=0).mean()

    composite_z63_df.index = pd.to_datetime(composite_z63_df.index)
    composite_z252_df.index = pd.to_datetime(composite_z252_df.index)

    logging.info(f"Composite signal shape: {composite_z63_df.shape}")
    logging.info(f"Composite z63 tail:\n{composite_z63_df.tail()}")

    countries = rets_df.columns.tolist()
    results = {}

    for feat_name, feat_df in [('composite_z63', composite_z63_df),
                                 ('composite_z252', composite_z252_df)]:
        logging.info(f"Processing feature: {feat_name}")

        common_countries = [c for c in countries if c in feat_df.columns]
        feat_df_sub = feat_df[common_countries]
        rets_subset = rets_df[common_countries]

        try:
            portfolio_rets, direction_history, training_info = run_crosssectional_backtest(
                feat_df_sub, rets_subset,
                burn_in_days=756,
                retrain_freq=63,
                vol_window=63,
                transaction_cost_bps=3.0,
                is_holiday_df=is_holiday_df,
                rebalance_frequency=forecast_horizon
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            pct_long = training_info.get('pct_long_highest_periods')
            logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")
            if pct_long is not None:
                logging.info(f"  Pct of OOS periods using long-highest: {pct_long:.0%}")

            results[feat_name] = {
                'portfolio_returns': portfolio_rets,
                'direction_history': direction_history,
                'training_info': training_info,
                'metrics': metrics
            }

        except Exception as e:
            logging.error(f"Error in {feat_name}: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())
            results[feat_name] = {'error': str(e)}

    return results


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


def save_crosssectional_results(results: Dict, asset_class: str, region: str,
                                  output_dir: str, theme: str = None) -> None:
    """
    Save cross-sectional ranking results to files.

    Results are written to subfolders:
      output_dir/metrics/crosssec_metrics_{asset_class}_{region}.csv
      output_dir/training/crosssec_training_{asset_class}_{region}.csv
      output_dir/direction_history/crosssec_direction_history_{asset_class}_{region}.csv
      output_dir/returns/returns_{config}_{asset_class}_{region}.csv

    Each file has a 'theme' column. Calling this function multiple times merges
    results into the combined files.

    Args:
        results: Results dictionary from run_full_crosssectional_ranking
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results
        theme: Safe theme name (underscores, no spaces) or None for aggregate
    """
    hlp.mkdir(output_dir)
    theme_name = theme if theme else 'agg'

    metrics_dir = os.path.join(output_dir, 'metrics')
    training_dir = os.path.join(output_dir, 'training')
    direction_dir = os.path.join(output_dir, 'direction_history')
    returns_dir = os.path.join(output_dir, 'returns')
    hlp.mkdir(metrics_dir)
    hlp.mkdir(training_dir)
    hlp.mkdir(direction_dir)
    hlp.mkdir(returns_dir)

    metrics_list = []
    training_params_list = []
    direction_history_records = []

    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].copy()
            metrics['config'] = key
            metrics['theme'] = theme_name
            metrics_list.append(metrics)

            training_info = result['training_info'].copy()
            training_info['config'] = key
            training_info['theme'] = theme_name
            training_params_list.append(training_info)

            direction_history = result.get('direction_history')
            if direction_history is not None and len(direction_history) > 0:
                direction_history = direction_history.copy()
                direction_history['config'] = key
                direction_history['theme'] = theme_name
                direction_history_records.append(direction_history)

    if metrics_list:
        new_df = pd.DataFrame(metrics_list)
        id_cols = ['theme', 'config']
        other_cols = [c for c in new_df.columns if c not in id_cols]
        new_df = new_df[id_cols + other_cols]
        metrics_file = os.path.join(metrics_dir, f"crosssec_metrics_{asset_class}_{region}.csv")
        _write_combined(metrics_file, new_df, theme_name)
        logging.info(f"Saved metrics for theme '{theme_name}' to {metrics_file}")

    if training_params_list:
        new_df = pd.DataFrame(training_params_list)
        id_cols = ['theme', 'config']
        other_cols = [c for c in new_df.columns if c not in id_cols]
        new_df = new_df[id_cols + other_cols]
        training_file = os.path.join(training_dir, f"crosssec_training_{asset_class}_{region}.csv")
        _write_combined(training_file, new_df, theme_name)
        logging.info(f"Saved training params for theme '{theme_name}' to {training_file}")

    if direction_history_records:
        new_df = pd.concat(direction_history_records, ignore_index=True)
        direction_file = os.path.join(direction_dir,
                                       f"crosssec_direction_history_{asset_class}_{region}.csv")
        _write_combined(direction_file, new_df, theme_name)
        logging.info(f"Saved direction history for theme '{theme_name}' to {direction_file}")

    for key, result in results.items():
        if 'error' not in result:
            safe_key = key.replace('.', '_')
            rets_srs = result['portfolio_returns']
            rets_df = pd.DataFrame({'date': rets_srs.index, 'return': rets_srs.values,
                                    'theme': theme_name})
            rets_file = os.path.join(returns_dir,
                                     f"returns_{safe_key}_{asset_class}_{region}.csv")
            _write_combined(rets_file, rets_df, theme_name)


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


def run_subnarrative_crosssectional_ranking(asset_class: str, region: str,
                                              params: dict, subnarrative: str,
                                              theme_groupings_df: pd.DataFrame,
                                              forecast_horizon: int = 1,
                                              portfolio_type: str = 'full',
                                              use_dispersion_filter: bool = False,
                                              dispersion_percentile: float = 75.0) -> Dict:
    """
    Run cross-sectional ranking for a specific subnarrative.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', 'apac', or 'global'
        params: Parameters dictionary from PARAMS.yaml
        subnarrative: Subnarrative name to analyze
        theme_groupings_df: DataFrame with theme to subnarrative mappings
        forecast_horizon: Forecast horizon in days; sets rebalance_frequency to match.
        portfolio_type: 'full', 'quintile', or 'decile'.
        use_dispersion_filter: If True, only trade when cross-sectional sentiment
            dispersion exceeds dispersion_percentile.
        dispersion_percentile: Percentile threshold for the dispersion filter.

    Returns:
        Dictionary with results for all feature variants
    """
    logging.info(f"Running cross-sectional ranking for {asset_class} {region} - Subnarrative: {subnarrative}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    if region == 'global':
        gdelt_df, rets_df, is_holiday_df = load_global_data_for_crosssec(
            asset_class, params, use_theme_data=True
        )
    else:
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
    features_df = add_feature_variants(features_df, group_cols=['Country'])

    logging.info(f"Features computed for subnarrative {subnarrative}")
    logging.info(f"Features DataFrame shape: {features_df.shape}")

    results = {}

    feature_cols = ['polarity_z63']

    countries = rets_df.columns.tolist()

    for feature_col in feature_cols:
        logging.info(f"Processing feature: {feature_col}")

        feat_df = features_df[feature_col].unstack('Country')

        feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                        if hasattr(feat_df.index, 'get_level_values')
                                        else feat_df.index)

        common_countries = [c for c in countries if c in feat_df.columns]
        if len(common_countries) < 2:
            logging.warning(f"Not enough countries for {feature_col} in {subnarrative}")
            continue

        feat_df = feat_df[common_countries]
        rets_subset = rets_df[common_countries]

        try:
            portfolio_rets, direction_history, training_info = run_crosssectional_backtest(
                feat_df, rets_subset,
                burn_in_days=756,
                retrain_freq=63,
                vol_window=63,
                transaction_cost_bps=3.0,
                is_holiday_df=is_holiday_df,
                rebalance_frequency=forecast_horizon,
                portfolio_type=portfolio_type,
                use_dispersion_filter=use_dispersion_filter,
                dispersion_percentile=dispersion_percentile,
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            results[feature_col] = {
                'portfolio_returns': portfolio_rets,
                'direction_history': direction_history,
                'training_info': training_info,
                'metrics': metrics
            }

            pct_long = training_info.get('pct_long_highest_periods')
            logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")
            if pct_long is not None:
                logging.info(f"  Pct of OOS periods using long-highest: {pct_long:.0%}")

        except Exception as e:
            logging.error(f"Error in {feature_col}: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())
            results[feature_col] = {'error': str(e)}

    return results


def main():
    """Main function to run cross-sectional ranking for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_crosssectional_ranking.log')

    logging.info("Starting Cross-Sectional Ranking Analysis")

    PARAMS = hlp.get_params()

    asset_classes = ['bond', 'equity']
    regions = ['americas', 'europe', 'apac', 'global']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'crosssectional_ranking')
    hlp.mkdir(output_base)

    theme_groupings_df, subnarratives_df = load_subnarrative_mappings(PARAMS)
    subnarratives_to_include = subnarratives_df['Subnarrative'].unique().tolist()
    logging.info(f"Will analyze {len(subnarratives_to_include)} subnarratives: {subnarratives_to_include}")

    all_results_list = []

    forecast_horizons = [1, 5]

    for forecast_horizon, asset_class, region in tqdm(
        list(itertools.product(forecast_horizons, asset_classes, regions)),
        desc="Processing horizon/asset/region combinations"
    ):
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing {asset_class} - {region} (h={forecast_horizon})")
        logging.info(f"{'='*60}")

        output_dir = os.path.join(output_base, f"{asset_class}_{region}_h{forecast_horizon}")

        try:
            results = run_full_crosssectional_ranking(asset_class, region, PARAMS,
                                                        use_theme_data=False,
                                                        forecast_horizon=forecast_horizon)
            save_crosssectional_results(results, asset_class, region, output_dir)

        except Exception as e:
            logging.error(f"Error processing {asset_class} {region} h{forecast_horizon} aggregate: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

        for subnarrative in subnarratives_to_include:
            try:
                logging.info(f"\n--- Subnarrative: {subnarrative} ---")
                results = run_subnarrative_crosssectional_ranking(
                    asset_class, region, PARAMS, subnarrative, theme_groupings_df,
                    forecast_horizon=forecast_horizon
                )

                if results:
                    safe_subnarrative = subnarrative.replace(' ', '_').replace('/', '_')
                    save_crosssectional_results(results, asset_class, region, output_dir,
                                                  theme=safe_subnarrative)

                    for feature_col, result in results.items():
                        if 'error' not in result:
                            all_results_list.append({
                                'asset_class': asset_class,
                                'region': region,
                                'forecast_horizon': forecast_horizon,
                                'subnarrative': subnarrative,
                                'feature': feature_col,
                                'sharpe': result['metrics'].get('sharpe', np.nan),
                                'pct_long_highest_periods': result.get('training_info', {}).get('pct_long_highest_periods')
                            })

            except Exception as e:
                logging.error(f"Error processing {asset_class} {region} h{forecast_horizon} {subnarrative}: {str(e)}")
                import traceback
                logging.error(traceback.format_exc())

    if all_results_list:
        all_results_df = pd.DataFrame(all_results_list)
        all_results_df = all_results_df.sort_values('sharpe', ascending=False)
        summary_file = os.path.join(output_base, 'all_subnarrative_results_summary.csv')
        all_results_df.to_csv(summary_file, index=False)
        logging.info(f"Saved summary of all results to {summary_file}")
        logging.info(f"\nTop 10 subnarratives by Sharpe:\n{all_results_df.head(10)}")

    hlp.print_completed_time(start_time)
    logging.info("Cross-Sectional Ranking Analysis Complete")


if __name__ == "__main__":
    main()
