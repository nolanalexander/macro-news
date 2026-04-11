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

    volume_chg = daily percentage change of total volume

    Args:
        pos_vol: Positive volume series
        neg_vol: Negative volume series
        neutral_vol: Neutral volume series

    Returns:
        Volume change series (percentage change)
    """
    total_vol = pos_vol + neg_vol + neutral_vol
    return total_vol.pct_change()


def scale_by_volatility(feature_srs: pd.Series, window: int = 63) -> pd.Series:
    """
    Scale feature by rolling volatility (divide by vol).

    Args:
        feature_srs: Feature series to scale
        window: Rolling window size in days

    Returns:
        Volatility-scaled feature series
    """
    rolling_vol = feature_srs.rolling(window=window, min_periods=window).std()
    return feature_srs / rolling_vol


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


def compute_features_for_agg_theme(gdelt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features (polarity, volume_chg) for aggregate theme GDELT data.

    Args:
        gdelt_df: GDELT aggregate theme DataFrame

    Returns:
        DataFrame with features, multi-index (Datetime, Country)
    """
    gdelt_df = gdelt_df.copy()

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

    gdelt_df = gdelt_df.set_index(['Datetime', 'Country'])

    return gdelt_df


def add_feature_variants(features_df: pd.DataFrame,
                          group_cols: List[str] = ['Country']) -> pd.DataFrame:
    """
    Add feature variants for cross-sectional ranking.

    Variants:
    - polarity_vol63: polarity / 63d volatility
    - polarity_vol252: polarity / 252d volatility
    - polarity_z63: polarity standardized with 63d window
    - polarity_z252: polarity standardized with 252d window
    - Same for volume_chg

    Args:
        features_df: DataFrame with polarity and volume_chg columns
        group_cols: Columns to group by for rolling calculations

    Returns:
        DataFrame with added feature variant columns
    """
    features_df = features_df.copy()

    for feature in ['polarity', 'volume_chg']:
        features_df[f'{feature}_vol63'] = features_df.groupby(group_cols)[feature].transform(
            lambda x: scale_by_volatility(x, window=63)
        )
        features_df[f'{feature}_vol252'] = features_df.groupby(group_cols)[feature].transform(
            lambda x: scale_by_volatility(x, window=252)
        )
        features_df[f'{feature}_z63'] = features_df.groupby(group_cols)[feature].transform(
            lambda x: standardize_rolling(x, window=63)
        )
        features_df[f'{feature}_z252'] = features_df.groupby(group_cols)[feature].transform(
            lambda x: standardize_rolling(x, window=252)
        )

    return features_df


def align_date_indices(df1: pd.DataFrame, df2: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align two DataFrames by converting datetime indices to date-only.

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
        df1 = df1[~df1.index.duplicated(keep='first')]
    if not df2.index.is_unique:
        df2 = df2[~df2.index.duplicated(keep='first')]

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
    Scale weights to make portfolio risk-neutral.

    Ensures sum(long_weight * vol) = sum(short_weight * vol).

    Args:
        weights: Position weights (-1 to +1)
        volatilities: Asset volatilities

    Returns:
        Volatility-scaled positions that are risk-neutral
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

    if long_sum > 0 and short_sum > 0:
        total = long_sum + short_sum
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
        extreme_pct: Percentage of securities to include in each extreme (default 0.2 for quintile)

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
    elif portfolio_type == 'tercile':
        extreme_pct = 0.33

    if portfolio_type in ['quintile', 'decile', 'tercile', 'custom']:
        n_extreme = max(1, int(n_valid * extreme_pct))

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
                             portfolio_type: str = 'full') -> float:
    """
    Compute backtest Sharpe ratio for given parameters.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        is_long_highest_ranking: Direction parameter
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        portfolio_type: 'full' (all securities), 'quintile' (top/bottom 20%), 'decile' (top/bottom 10%)

    Returns:
        Annualized Sharpe ratio
    """
    features_df, rets_df = align_date_indices(features_df, rets_df)

    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_window).std().shift(1)

    positions_df = pd.DataFrame(0.0, index=features_df.index, columns=features_df.columns)

    for date in features_df.index:
        if date not in rolling_vol.index:
            continue
        vol_row = rolling_vol.loc[date]
        feature_row = features_df.loc[date]
        positions_df.loc[date] = compute_daily_positions(feature_row, vol_row, is_long_highest_ranking, portfolio_type)

    rets_aligned = rets_df.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    position_changes.iloc[0] = positions_df.iloc[0].abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost
    net_rets = net_rets.dropna()

    if len(net_rets) < 63:
        return np.nan

    sharpe = net_rets.mean() / net_rets.std() * np.sqrt(252)
    return sharpe


def run_crosssectional_backtest(features_df: pd.DataFrame, rets_df: pd.DataFrame,
                                  burn_in_days: int = 756,
                                  vol_window: int = 63,
                                  transaction_cost_bps: float = 3.0,
                                  rebalance_frequency: int = 1,
                                  portfolio_type: str = 'full',
                                  use_dispersion_filter: bool = False,
                                  dispersion_percentile: float = 50.0,
                                  dispersion_method: str = 'std') -> Tuple[pd.Series, bool, Dict]:
    """
    Run cross-sectional ranking backtest.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        burn_in_days: Training period for determining is_long_highest_ranking
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        rebalance_frequency: Rebalance every N days (1=daily, 5=weekly, 21=monthly)
        portfolio_type: 'full' (all securities), 'quintile' (top/bottom 20%), 'decile' (top/bottom 10%)
        use_dispersion_filter: If True, only trade when dispersion exceeds threshold
        dispersion_percentile: Only trade when dispersion > this percentile (0-100)
        dispersion_method: 'std' or 'iqr' for dispersion calculation

    Returns:
        Tuple of (portfolio returns, is_long_highest_ranking, metrics dict)
    """
    logging.info("Running cross-sectional ranking backtest")

    features_df, rets_df = align_date_indices(features_df, rets_df)
    all_dates = features_df.index.sort_values()

    if len(all_dates) <= burn_in_days:
        logging.warning(f"Not enough data: {len(all_dates)} days, need {burn_in_days}")
        return pd.Series(dtype=float), None, {}

    train_end_date = all_dates[burn_in_days - 1]
    test_start_date = all_dates[burn_in_days]

    train_features = features_df.loc[:train_end_date]
    train_rets = rets_df.loc[:train_end_date]

    sharpe_long_highest = compute_backtest_sharpe(
        train_features, train_rets, is_long_highest_ranking=True,
        vol_window=vol_window, transaction_cost_bps=transaction_cost_bps,
        portfolio_type=portfolio_type
    )
    sharpe_short_highest = compute_backtest_sharpe(
        train_features, train_rets, is_long_highest_ranking=False,
        vol_window=vol_window, transaction_cost_bps=transaction_cost_bps,
        portfolio_type=portfolio_type
    )

    logging.info(f"Training Sharpe (long highest): {sharpe_long_highest:.3f}")
    logging.info(f"Training Sharpe (short highest): {sharpe_short_highest:.3f}")

    if pd.isna(sharpe_long_highest) and pd.isna(sharpe_short_highest):
        is_long_highest_ranking = True
    elif pd.isna(sharpe_long_highest):
        is_long_highest_ranking = False
    elif pd.isna(sharpe_short_highest):
        is_long_highest_ranking = True
    else:
        is_long_highest_ranking = sharpe_long_highest >= sharpe_short_highest

    logging.info(f"Selected is_long_highest_ranking: {is_long_highest_ranking}")

    test_features = features_df.loc[test_start_date:]
    test_rets = rets_df.loc[test_start_date:]

    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
    rolling_vol = rolling_vol.reindex(test_features.index)

    dispersion_threshold = None
    if use_dispersion_filter:
        all_dispersions = features_df.apply(
            lambda row: compute_cross_sectional_dispersion(row, method=dispersion_method),
            axis=1
        )
        dispersion_threshold = all_dispersions.loc[:train_end_date].quantile(dispersion_percentile / 100.0)
        logging.info(f"Dispersion filter enabled: threshold={dispersion_threshold:.4f} "
                    f"({dispersion_percentile}th percentile)")

    positions_df = pd.DataFrame(0.0, index=test_features.index, columns=test_features.columns)

    last_positions = None
    n_filtered_days = 0
    for idx, date in enumerate(test_features.index):
        if date not in rolling_vol.index:
            continue

        if idx % rebalance_frequency == 0:
            feature_row = test_features.loc[date]

            if use_dispersion_filter:
                current_dispersion = compute_cross_sectional_dispersion(feature_row, method=dispersion_method)
                if pd.isna(current_dispersion) or current_dispersion < dispersion_threshold:
                    n_filtered_days += 1
                    if last_positions is not None:
                        positions_df.loc[date] = last_positions
                    continue

            vol_row = rolling_vol.loc[date]
            last_positions = compute_daily_positions(feature_row, vol_row, is_long_highest_ranking, portfolio_type)
            positions_df.loc[date] = last_positions
        elif last_positions is not None:
            positions_df.loc[date] = last_positions

    if use_dispersion_filter:
        logging.info(f"Dispersion filter skipped {n_filtered_days} rebalance days")

    test_rets_aligned = test_rets.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * test_rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    position_changes.iloc[0] = positions_df.iloc[0].abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost

    training_info = {
        'train_sharpe_long_highest': sharpe_long_highest,
        'train_sharpe_short_highest': sharpe_short_highest,
        'is_long_highest_ranking': is_long_highest_ranking,
        'train_end_date': train_end_date,
        'test_start_date': test_start_date,
        'use_dispersion_filter': use_dispersion_filter,
        'dispersion_threshold': dispersion_threshold if use_dispersion_filter else None
    }

    return net_rets, is_long_highest_ranking, training_info


def run_full_crosssectional_ranking(asset_class: str, region: str,
                                      params: dict, use_theme_data: bool = False,
                                      theme: str = None) -> Dict:
    """
    Run complete cross-sectional ranking analysis for one asset class and region.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        use_theme_data: If True, use per-theme data; if False, use aggregate
        theme: Theme name if use_theme_data is True

    Returns:
        Dictionary with results for all feature variants
    """
    logging.info(f"Running cross-sectional ranking for {asset_class} {region}")

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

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
    gdelt_df = load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = load_returns_data(returns_path)

    if use_theme_data:
        if theme is not None:
            gdelt_df = gdelt_df[gdelt_df['Theme'] == theme]
        gdelt_df_indexed = gdelt_df.copy()
        gdelt_df_indexed['polarity'] = compute_polarity(
            gdelt_df_indexed['Positive_Sentiment'],
            gdelt_df_indexed['Negative_Sentiment'],
            gdelt_df_indexed['Positive_Volume'],
            gdelt_df_indexed['Negative_Volume']
        )
        total_vol = gdelt_df_indexed['Positive_Volume'] + gdelt_df_indexed['Negative_Volume'] + gdelt_df_indexed['Neutral_Volume']
        gdelt_df_indexed['total_volume'] = total_vol

        gdelt_df_indexed = gdelt_df_indexed.sort_values(['Country', 'Theme', 'Datetime'])
        gdelt_df_indexed['volume_chg'] = gdelt_df_indexed.groupby(['Country', 'Theme'])['total_volume'].pct_change()

        gdelt_df_indexed = gdelt_df_indexed.set_index(['Datetime', 'Country', 'Theme'])
        features_df = add_feature_variants(gdelt_df_indexed, group_cols=['Country', 'Theme'])
    else:
        features_df = compute_features_for_agg_theme(gdelt_df)
        features_df = add_feature_variants(features_df, group_cols=['Country'])

    logging.info("Features computed successfully")
    logging.info(f"Features DataFrame shape: {features_df.shape}")
    logging.info(f"Features DataFrame tail:\n{features_df.tail()}")

    results = {}

    feature_cols = ['polarity_vol63', 'polarity_vol252', 'polarity_z63', 'polarity_z252',
                    'volume_chg_vol63', 'volume_chg_vol252', 'volume_chg_z63', 'volume_chg_z252']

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
            portfolio_rets, is_long_highest, training_info = run_crosssectional_backtest(
                feat_df, rets_subset,
                burn_in_days=756,
                vol_window=63,
                transaction_cost_bps=3.0
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            results[feature_col] = {
                'portfolio_returns': portfolio_rets,
                'is_long_highest_ranking': is_long_highest,
                'training_info': training_info,
                'metrics': metrics
            }

            logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")
            logging.info(f"  Direction: {'long highest' if is_long_highest else 'short highest'}")

        except Exception as e:
            logging.error(f"Error in {feature_col}: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())
            results[feature_col] = {'error': str(e)}

    return results


def save_crosssectional_results(results: Dict, asset_class: str, region: str,
                                  output_dir: str, theme: str = None) -> None:
    """
    Save cross-sectional ranking results to files.

    Args:
        results: Results dictionary from run_full_crosssectional_ranking
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results
        theme: Theme name if applicable
    """
    hlp.mkdir(output_dir)

    theme_suffix = f"_{theme}" if theme else "_agg"

    metrics_list = []
    training_params_list = []

    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].copy()
            metrics['config'] = key
            metrics_list.append(metrics)

            training_info = result['training_info'].copy()
            training_info['config'] = key
            training_params_list.append(training_info)

    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.set_index('config')
        metrics_file = os.path.join(output_dir, f"crosssec_metrics_{asset_class}_{region}{theme_suffix}.csv")
        metrics_df.to_csv(metrics_file)
        logging.info(f"Saved metrics to {metrics_file}")

    if training_params_list:
        training_df = pd.DataFrame(training_params_list)
        training_df = training_df.set_index('config')
        training_file = os.path.join(output_dir, f"crosssec_training_{asset_class}_{region}{theme_suffix}.csv")
        training_df.to_csv(training_file)
        logging.info(f"Saved training params to {training_file}")

    for key, result in results.items():
        if 'error' not in result:
            safe_key = key.replace('.', '_')
            rets_file = os.path.join(output_dir, f"returns_{safe_key}_{asset_class}_{region}{theme_suffix}.csv")
            result['portfolio_returns'].to_csv(rets_file)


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
                                              theme_groupings_df: pd.DataFrame) -> Dict:
    """
    Run cross-sectional ranking for a specific subnarrative.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        subnarrative: Subnarrative name to analyze
        theme_groupings_df: DataFrame with theme to subnarrative mappings

    Returns:
        Dictionary with results for all feature variants
    """
    logging.info(f"Running cross-sectional ranking for {asset_class} {region} - Subnarrative: {subnarrative}")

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
    gdelt_df = load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = load_returns_data(returns_path)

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
    features_df = add_feature_variants(features_df, group_cols=['Country'])

    logging.info(f"Features computed for subnarrative {subnarrative}")
    logging.info(f"Features DataFrame shape: {features_df.shape}")

    results = {}

    feature_cols = ['polarity_vol63', 'polarity_vol252', 'polarity_z63', 'polarity_z252',
                    'volume_chg_vol63', 'volume_chg_vol252', 'volume_chg_z63', 'volume_chg_z252']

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
            portfolio_rets, is_long_highest, training_info = run_crosssectional_backtest(
                feat_df, rets_subset,
                burn_in_days=756,
                vol_window=63,
                transaction_cost_bps=3.0
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            results[feature_col] = {
                'portfolio_returns': portfolio_rets,
                'is_long_highest_ranking': is_long_highest,
                'training_info': training_info,
                'metrics': metrics
            }

            logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")
            logging.info(f"  Direction: {'long highest' if is_long_highest else 'short highest'}")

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
    regions = ['americas', 'europe', 'apac']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'crosssectional_ranking')
    hlp.mkdir(output_base)

    theme_groupings_df, subnarratives_df = load_subnarrative_mappings(PARAMS)
    subnarratives_to_include = subnarratives_df['Subnarrative'].unique().tolist()
    logging.info(f"Will analyze {len(subnarratives_to_include)} subnarratives: {subnarratives_to_include}")

    all_results_list = []

    for asset_class, region in tqdm(list(itertools.product(asset_classes, regions)),
                                     desc="Processing asset/region combinations"):
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing {asset_class} - {region}")
        logging.info(f"{'='*60}")

        output_dir = os.path.join(output_base, f"{asset_class}_{region}")

        try:
            results = run_full_crosssectional_ranking(asset_class, region, PARAMS,
                                                        use_theme_data=False)
            save_crosssectional_results(results, asset_class, region, output_dir)

        except Exception as e:
            logging.error(f"Error processing {asset_class} {region} aggregate: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

        for subnarrative in subnarratives_to_include:
            try:
                logging.info(f"\n--- Subnarrative: {subnarrative} ---")
                results = run_subnarrative_crosssectional_ranking(
                    asset_class, region, PARAMS, subnarrative, theme_groupings_df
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
                                'subnarrative': subnarrative,
                                'feature': feature_col,
                                'sharpe': result['metrics'].get('sharpe', np.nan),
                                'is_long_highest': result.get('is_long_highest_ranking', None)
                            })

            except Exception as e:
                logging.error(f"Error processing {asset_class} {region} {subnarrative}: {str(e)}")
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
