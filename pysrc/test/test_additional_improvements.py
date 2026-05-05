import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
pysrc_dir = os.path.dirname(script_dir)
project_root = os.path.dirname(pysrc_dir)
sys.path.insert(0, pysrc_dir)
os.chdir(project_root)

import pandas as pd
import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


SUPER_NARRATIVES = {
    'Monetary': ['Central Bank Intervention', 'Interest Rates', 'Monetary Policy'],
    'Geopolitical': ['War', 'Tensions', 'Sanctions', 'Attacks'],
    'Economic_Growth': ['Growth', 'Productivity', 'Employment'],
    'Prices': ['Inflation', 'Commodity Prices'],
}


def run_backtest_with_volume_filter(
    features_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    gdelt_volume_df: pd.DataFrame,
    burn_in_days: int = 756,
    vol_window: int = 63,
    transaction_cost_bps: float = 3.0,
    rebalance_frequency: int = 21,
    volume_percentile: float = 25.0,
    use_dispersion_filter: bool = True,
    dispersion_percentile: float = 25.0
) -> Tuple[pd.Series, bool, Dict]:
    """
    Run cross-sectional backtest with minimum news volume filter.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        gdelt_volume_df: DataFrame with total GDELT volume per day
        burn_in_days: Training period for determining is_long_highest_ranking
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        rebalance_frequency: Rebalance every N days
        volume_percentile: Only trade when volume > this percentile
        use_dispersion_filter: Whether to also use dispersion filter
        dispersion_percentile: Dispersion filter percentile

    Returns:
        Tuple of (portfolio returns, is_long_highest_ranking, info dict)
    """
    features_df, rets_df = csr.align_date_indices(features_df, rets_df)
    all_dates = features_df.index.sort_values()

    if len(all_dates) <= burn_in_days:
        return pd.Series(dtype=float), None, {}

    train_end_date = all_dates[burn_in_days - 1]
    test_start_date = all_dates[burn_in_days]

    train_features = features_df.loc[:train_end_date]
    train_rets = rets_df.loc[:train_end_date]

    sharpe_long = csr.compute_backtest_sharpe(train_features, train_rets, True, vol_window, transaction_cost_bps)
    sharpe_short = csr.compute_backtest_sharpe(train_features, train_rets, False, vol_window, transaction_cost_bps)

    if pd.isna(sharpe_long) and pd.isna(sharpe_short):
        is_long_highest = True
    elif pd.isna(sharpe_long):
        is_long_highest = False
    elif pd.isna(sharpe_short):
        is_long_highest = True
    else:
        is_long_highest = sharpe_long >= sharpe_short

    test_features = features_df.loc[test_start_date:]
    test_rets = rets_df.loc[test_start_date:]

    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
    rolling_vol = rolling_vol.reindex(test_features.index)

    gdelt_volume_df_copy = gdelt_volume_df.copy()
    if hasattr(gdelt_volume_df_copy.index, 'date'):
        gdelt_volume_df_copy.index = pd.to_datetime(gdelt_volume_df_copy.index.date)
    gdelt_volume_aligned = gdelt_volume_df_copy.reindex(features_df.index)
    train_volume = gdelt_volume_aligned.loc[:train_end_date].dropna()
    if len(train_volume) == 0:
        volume_threshold = 0
    else:
        volume_threshold = train_volume.quantile(volume_percentile / 100.0)

    dispersion_threshold = None
    if use_dispersion_filter:
        all_dispersions = features_df.apply(
            lambda row: csr.compute_cross_sectional_dispersion(row, method='std'), axis=1
        )
        dispersion_threshold = all_dispersions.loc[:train_end_date].quantile(dispersion_percentile / 100.0)

    positions_df = pd.DataFrame(0.0, index=test_features.index, columns=test_features.columns)
    last_positions = None
    n_volume_filtered = 0
    n_dispersion_filtered = 0

    for idx, date in enumerate(test_features.index):
        if date not in rolling_vol.index:
            continue

        if idx % rebalance_frequency == 0:
            current_volume = gdelt_volume_aligned.loc[date] if date in gdelt_volume_aligned.index else np.nan
            if pd.isna(current_volume) or current_volume < volume_threshold:
                n_volume_filtered += 1
                if last_positions is not None:
                    positions_df.loc[date] = last_positions
                continue

            feature_row = test_features.loc[date]

            if use_dispersion_filter:
                current_dispersion = csr.compute_cross_sectional_dispersion(feature_row, method='std')
                if pd.isna(current_dispersion) or current_dispersion < dispersion_threshold:
                    n_dispersion_filtered += 1
                    if last_positions is not None:
                        positions_df.loc[date] = last_positions
                    continue

            vol_row = rolling_vol.loc[date]
            last_positions = csr.compute_daily_positions(feature_row, vol_row, is_long_highest)
            positions_df.loc[date] = last_positions
        elif last_positions is not None:
            positions_df.loc[date] = last_positions

    test_rets_aligned = test_rets.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * test_rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost

    info = {
        'is_long_highest': is_long_highest,
        'volume_threshold': volume_threshold,
        'dispersion_threshold': dispersion_threshold,
        'n_volume_filtered': n_volume_filtered,
        'n_dispersion_filtered': n_dispersion_filtered,
    }

    return net_rets, is_long_highest, info


def run_backtest_with_rank_threshold(
    features_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    burn_in_days: int = 756,
    vol_window: int = 63,
    transaction_cost_bps: float = 3.0,
    rebalance_frequency: int = 21,
    rank_change_threshold: int = 2,
    use_dispersion_filter: bool = True,
    dispersion_percentile: float = 25.0
) -> Tuple[pd.Series, bool, Dict]:
    """
    Run cross-sectional backtest with rank-change threshold rebalancing.

    Only rebalances positions when a country's rank changes by more than the threshold.

    Args:
        features_df: DataFrame with features, columns are countries
        rets_df: Returns DataFrame
        burn_in_days: Training period
        vol_window: Window for volatility calculation
        transaction_cost_bps: Transaction cost in basis points
        rebalance_frequency: Check for rebalancing every N days
        rank_change_threshold: Only rebalance if any country rank changes by more than this
        use_dispersion_filter: Whether to also use dispersion filter
        dispersion_percentile: Dispersion filter percentile

    Returns:
        Tuple of (portfolio returns, is_long_highest_ranking, info dict)
    """
    features_df, rets_df = csr.align_date_indices(features_df, rets_df)
    all_dates = features_df.index.sort_values()

    if len(all_dates) <= burn_in_days:
        return pd.Series(dtype=float), None, {}

    train_end_date = all_dates[burn_in_days - 1]
    test_start_date = all_dates[burn_in_days]

    train_features = features_df.loc[:train_end_date]
    train_rets = rets_df.loc[:train_end_date]

    sharpe_long = csr.compute_backtest_sharpe(train_features, train_rets, True, vol_window, transaction_cost_bps)
    sharpe_short = csr.compute_backtest_sharpe(train_features, train_rets, False, vol_window, transaction_cost_bps)

    if pd.isna(sharpe_long) and pd.isna(sharpe_short):
        is_long_highest = True
    elif pd.isna(sharpe_long):
        is_long_highest = False
    elif pd.isna(sharpe_short):
        is_long_highest = True
    else:
        is_long_highest = sharpe_long >= sharpe_short

    test_features = features_df.loc[test_start_date:]
    test_rets = rets_df.loc[test_start_date:]

    rolling_vol = rets_df.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
    rolling_vol = rolling_vol.reindex(test_features.index)

    dispersion_threshold = None
    if use_dispersion_filter:
        all_dispersions = features_df.apply(
            lambda row: csr.compute_cross_sectional_dispersion(row, method='std'), axis=1
        )
        dispersion_threshold = all_dispersions.loc[:train_end_date].quantile(dispersion_percentile / 100.0)

    positions_df = pd.DataFrame(0.0, index=test_features.index, columns=test_features.columns)
    last_positions = None
    last_ranks = None
    n_skipped_small_change = 0
    n_dispersion_filtered = 0
    n_rebalanced = 0

    for idx, date in enumerate(test_features.index):
        if date not in rolling_vol.index:
            continue

        if idx % rebalance_frequency == 0:
            feature_row = test_features.loc[date]

            if use_dispersion_filter:
                current_dispersion = csr.compute_cross_sectional_dispersion(feature_row, method='std')
                if pd.isna(current_dispersion) or current_dispersion < dispersion_threshold:
                    n_dispersion_filtered += 1
                    if last_positions is not None:
                        positions_df.loc[date] = last_positions
                    continue

            current_ranks = feature_row.rank(ascending=False, method='average')

            should_rebalance = True
            if last_ranks is not None:
                rank_changes = (current_ranks - last_ranks).abs()
                max_rank_change = rank_changes.max()
                if max_rank_change <= rank_change_threshold:
                    should_rebalance = False
                    n_skipped_small_change += 1

            if should_rebalance:
                vol_row = rolling_vol.loc[date]
                last_positions = csr.compute_daily_positions(feature_row, vol_row, is_long_highest)
                last_ranks = current_ranks
                n_rebalanced += 1

            if last_positions is not None:
                positions_df.loc[date] = last_positions
        elif last_positions is not None:
            positions_df.loc[date] = last_positions

    test_rets_aligned = test_rets.reindex(positions_df.index)
    gross_rets = (positions_df.shift(1) * test_rets_aligned).sum(axis=1)

    position_changes = positions_df.diff().abs()
    tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

    net_rets = gross_rets - tc_cost

    info = {
        'is_long_highest': is_long_highest,
        'dispersion_threshold': dispersion_threshold,
        'n_skipped_small_change': n_skipped_small_change,
        'n_dispersion_filtered': n_dispersion_filtered,
        'n_rebalanced': n_rebalanced,
    }

    return net_rets, is_long_highest, info


def test_combined_subnarratives():
    """
    Test combining related subnarratives into super-narratives.
    """
    start_time = time.time()
    hlp.setup_logging('test_combined_subnarratives.log')

    logging.info("Testing Combined Subnarratives (Super-Narratives)")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)

    all_results_list = []

    for asset_class, region in test_configs:
        logging.info(f"\n{'='*80}")
        logging.info(f"Testing {asset_class} {region}")
        logging.info(f"{'='*80}")

        base_dir = PARAMS['base_dir']
        data_dir = PARAMS['data_dir']
        preprocessed_dir = PARAMS['data_preprocessed_dir']

        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'], gdelt_file)

        returns_file = f"{asset_class}_fut_returns_{region}.csv"
        returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                     PARAMS['trading_subdir'], returns_file)

        logging.info(f"Loading GDELT data from {gdelt_path}")
        gdelt_df = csr.load_gdelt_data(gdelt_path)

        logging.info(f"Loading returns data from {returns_path}")
        rets_df = csr.load_returns_data(returns_path)

        for super_name, subnarrative_list in SUPER_NARRATIVES.items():
            logging.info(f"\n--- Super-Narrative: {super_name} ---")
            logging.info(f"  Component subnarratives: {subnarrative_list}")

            all_themes = []
            for subnarrative in subnarrative_list:
                themes = theme_groupings_df[
                    theme_groupings_df['Subnarrative'] == subnarrative
                ]['Theme'].tolist()
                all_themes.extend(themes)
                logging.info(f"  {subnarrative}: {len(themes)} themes")

            if len(all_themes) == 0:
                logging.warning(f"  No themes found for {super_name}")
                continue

            logging.info(f"  Total themes for {super_name}: {len(all_themes)}")

            gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(all_themes)].copy()
            if len(gdelt_filtered) == 0:
                logging.warning(f"  No GDELT data found for {super_name}")
                continue

            gdelt_agg = gdelt_filtered.groupby(['Datetime', 'Country']).agg({
                'Positive_Sentiment': 'mean',
                'Negative_Sentiment': 'mean',
                'Positive_Volume': 'sum',
                'Negative_Volume': 'sum',
                'Neutral_Volume': 'sum'
            }).reset_index()

            features_df = csr.compute_features_for_agg_theme(gdelt_agg)
            features_df = csr.add_feature_variants(features_df, group_cols=['Country'])

            feature_col = 'polarity_z252'

            feat_df = features_df[feature_col].unstack('Country')
            feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                            if hasattr(feat_df.index, 'get_level_values')
                                            else feat_df.index)

            countries = rets_df.columns.tolist()
            common_countries = [c for c in countries if c in feat_df.columns]

            if len(common_countries) < 3:
                logging.warning(f"  Not enough countries: {len(common_countries)}")
                continue

            feat_df = feat_df[common_countries]
            rets_subset = rets_df[common_countries]

            for config_name, rebalance, disp_pct in [
                ('monthly_disp25', 21, 25),
                ('monthly', 21, 0),
            ]:
                try:
                    use_disp = disp_pct > 0
                    portfolio_rets, direction_history, info = csr.run_crosssectional_backtest(
                        feat_df, rets_subset,
                        burn_in_days=756,
                        retrain_freq=63,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        rebalance_frequency=rebalance,
                        portfolio_type='full',
                        use_dispersion_filter=use_disp,
                        dispersion_percentile=disp_pct,
                        dispersion_method='std'
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    result = {
                        'asset_class': asset_class,
                        'region': region,
                        'super_narrative': super_name,
                        'n_subnarratives': len(subnarrative_list),
                        'n_themes': len(all_themes),
                        'feature': feature_col,
                        'config': config_name,
                        'sharpe': metrics.get('sharpe', np.nan),
                        'ann_return': metrics.get('exp_return_ann %', np.nan),
                        'MDD': metrics.get('MDD', np.nan),
                        'pct_long_highest_periods': info.get('pct_long_highest_periods')
                    }
                    all_results_list.append(result)

                    logging.info(f"  {config_name}: Sharpe={result['sharpe']:.3f}, MDD={result['MDD']:.1f}%")

                except Exception as e:
                    logging.error(f"  Error with {config_name}: {str(e)}")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'combined_subnarratives_results.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS")
    logging.info("=" * 80)

    logging.info("\n--- Mean Sharpe by Super-Narrative ---")
    super_summary = results_df.groupby('super_narrative')['sharpe'].agg(['mean', 'std', 'count'])
    super_summary = super_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{super_summary.to_string()}")

    logging.info("\n--- Best Results ---")
    best = results_df.sort_values('sharpe', ascending=False).head(10)
    logging.info(f"\n{best.to_string()}")

    hlp.print_completed_time(start_time)
    return results_df


def test_volume_filter():
    """
    Test minimum news volume filter.
    """
    start_time = time.time()
    hlp.setup_logging('test_volume_filter.log')

    logging.info("Testing Minimum News Volume Filter")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    subnarratives_to_test = ['War', 'Sanctions', 'Employment', 'Inflation', 'Growth']

    volume_percentiles = [0, 10, 25, 50]

    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)

    all_results_list = []

    for asset_class, region in test_configs:
        logging.info(f"\n{'='*80}")
        logging.info(f"Testing {asset_class} {region}")
        logging.info(f"{'='*80}")

        base_dir = PARAMS['base_dir']
        data_dir = PARAMS['data_dir']
        preprocessed_dir = PARAMS['data_preprocessed_dir']

        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'], gdelt_file)

        returns_file = f"{asset_class}_fut_returns_{region}.csv"
        returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                     PARAMS['trading_subdir'], returns_file)

        gdelt_df = csr.load_gdelt_data(gdelt_path)
        rets_df = csr.load_returns_data(returns_path)

        for subnarrative in subnarratives_to_test:
            themes = theme_groupings_df[
                theme_groupings_df['Subnarrative'] == subnarrative
            ]['Theme'].tolist()

            if len(themes) == 0:
                continue

            gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes)].copy()
            if len(gdelt_filtered) == 0:
                continue

            gdelt_agg = gdelt_filtered.groupby(['Datetime', 'Country']).agg({
                'Positive_Sentiment': 'mean',
                'Negative_Sentiment': 'mean',
                'Positive_Volume': 'sum',
                'Negative_Volume': 'sum',
                'Neutral_Volume': 'sum'
            }).reset_index()

            gdelt_agg['Datetime'] = pd.to_datetime(gdelt_agg['Datetime'])
            daily_volume = gdelt_agg.groupby('Datetime').agg({
                'Positive_Volume': 'sum',
                'Negative_Volume': 'sum',
                'Neutral_Volume': 'sum'
            })
            daily_volume['total_volume'] = daily_volume.sum(axis=1)
            daily_volume_srs = daily_volume['total_volume']
            daily_volume_srs.index = pd.to_datetime(daily_volume_srs.index.date)

            features_df = csr.compute_features_for_agg_theme(gdelt_agg)
            features_df = csr.add_feature_variants(features_df, group_cols=['Country'])

            feature_col = 'polarity_z252'

            feat_df = features_df[feature_col].unstack('Country')
            feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                            if hasattr(feat_df.index, 'get_level_values')
                                            else feat_df.index)

            countries = rets_df.columns.tolist()
            common_countries = [c for c in countries if c in feat_df.columns]

            if len(common_countries) < 3:
                continue

            feat_df = feat_df[common_countries]
            rets_subset = rets_df[common_countries]

            logging.info(f"\n--- {subnarrative} ({len(common_countries)} countries) ---")

            for vol_pct in volume_percentiles:
                try:
                    portfolio_rets, is_long, info = run_backtest_with_volume_filter(
                        feat_df, rets_subset, daily_volume_srs,
                        burn_in_days=756,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        rebalance_frequency=21,
                        volume_percentile=vol_pct,
                        use_dispersion_filter=True,
                        dispersion_percentile=25.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    result = {
                        'asset_class': asset_class,
                        'region': region,
                        'subnarrative': subnarrative,
                        'feature': feature_col,
                        'volume_percentile': vol_pct,
                        'sharpe': metrics.get('sharpe', np.nan),
                        'MDD': metrics.get('MDD', np.nan),
                        'n_volume_filtered': info.get('n_volume_filtered', 0),
                        'n_dispersion_filtered': info.get('n_dispersion_filtered', 0),
                    }
                    all_results_list.append(result)

                    logging.info(f"  vol_pct={vol_pct}: Sharpe={result['sharpe']:.3f}, "
                                f"vol_filtered={info.get('n_volume_filtered', 0)}")

                except Exception as e:
                    logging.error(f"  Error with vol_pct={vol_pct}: {str(e)}")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'volume_filter_results.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS")
    logging.info("=" * 80)

    logging.info("\n--- Mean Sharpe by Volume Percentile ---")
    vol_summary = results_df.groupby('volume_percentile')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    vol_summary = vol_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{vol_summary.to_string()}")

    logging.info("\n--- Best Results ---")
    best = results_df.sort_values('sharpe', ascending=False).head(10)
    logging.info(f"\n{best.to_string()}")

    hlp.print_completed_time(start_time)
    return results_df


def test_rank_threshold():
    """
    Test threshold-based rebalancing.
    """
    start_time = time.time()
    hlp.setup_logging('test_rank_threshold.log')

    logging.info("Testing Threshold-Based Rebalancing (Rank Change Threshold)")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    subnarratives_to_test = ['War', 'Sanctions', 'Employment', 'Inflation', 'Growth']

    rank_thresholds = [0, 1, 2, 3, 4]

    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)

    all_results_list = []

    for asset_class, region in test_configs:
        logging.info(f"\n{'='*80}")
        logging.info(f"Testing {asset_class} {region}")
        logging.info(f"{'='*80}")

        base_dir = PARAMS['base_dir']
        data_dir = PARAMS['data_dir']
        preprocessed_dir = PARAMS['data_preprocessed_dir']

        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                  PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'], gdelt_file)

        returns_file = f"{asset_class}_fut_returns_{region}.csv"
        returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                     PARAMS['trading_subdir'], returns_file)

        gdelt_df = csr.load_gdelt_data(gdelt_path)
        rets_df = csr.load_returns_data(returns_path)

        for subnarrative in subnarratives_to_test:
            themes = theme_groupings_df[
                theme_groupings_df['Subnarrative'] == subnarrative
            ]['Theme'].tolist()

            if len(themes) == 0:
                continue

            gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes)].copy()
            if len(gdelt_filtered) == 0:
                continue

            gdelt_agg = gdelt_filtered.groupby(['Datetime', 'Country']).agg({
                'Positive_Sentiment': 'mean',
                'Negative_Sentiment': 'mean',
                'Positive_Volume': 'sum',
                'Negative_Volume': 'sum',
                'Neutral_Volume': 'sum'
            }).reset_index()

            features_df = csr.compute_features_for_agg_theme(gdelt_agg)
            features_df = csr.add_feature_variants(features_df, group_cols=['Country'])

            feature_col = 'polarity_z252'

            feat_df = features_df[feature_col].unstack('Country')
            feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                            if hasattr(feat_df.index, 'get_level_values')
                                            else feat_df.index)

            countries = rets_df.columns.tolist()
            common_countries = [c for c in countries if c in feat_df.columns]

            if len(common_countries) < 3:
                continue

            feat_df = feat_df[common_countries]
            rets_subset = rets_df[common_countries]

            logging.info(f"\n--- {subnarrative} ({len(common_countries)} countries) ---")

            for rank_thresh in rank_thresholds:
                try:
                    portfolio_rets, is_long, info = run_backtest_with_rank_threshold(
                        feat_df, rets_subset,
                        burn_in_days=756,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        rebalance_frequency=21,
                        rank_change_threshold=rank_thresh,
                        use_dispersion_filter=True,
                        dispersion_percentile=25.0
                    )

                    if len(portfolio_rets.dropna()) > 0:
                        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                    else:
                        metrics = pd.Series({'sharpe': np.nan})

                    result = {
                        'asset_class': asset_class,
                        'region': region,
                        'subnarrative': subnarrative,
                        'feature': feature_col,
                        'rank_threshold': rank_thresh,
                        'sharpe': metrics.get('sharpe', np.nan),
                        'MDD': metrics.get('MDD', np.nan),
                        'n_skipped': info.get('n_skipped_small_change', 0),
                        'n_rebalanced': info.get('n_rebalanced', 0),
                    }
                    all_results_list.append(result)

                    logging.info(f"  rank_thresh={rank_thresh}: Sharpe={result['sharpe']:.3f}, "
                                f"rebalanced={info.get('n_rebalanced', 0)}, skipped={info.get('n_skipped_small_change', 0)}")

                except Exception as e:
                    logging.error(f"  Error with rank_thresh={rank_thresh}: {str(e)}")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'rank_threshold_results.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS")
    logging.info("=" * 80)

    logging.info("\n--- Mean Sharpe by Rank Threshold ---")
    rank_summary = results_df.groupby('rank_threshold')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    rank_summary = rank_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{rank_summary.to_string()}")

    logging.info("\n--- Best Results ---")
    best = results_df.sort_values('sharpe', ascending=False).head(10)
    logging.info(f"\n{best.to_string()}")

    hlp.print_completed_time(start_time)
    return results_df


def main():
    """Run all additional improvement tests."""
    start_time = time.time()
    hlp.setup_logging('test_additional_improvements.log')

    logging.info("Running All Additional Improvement Tests")
    logging.info("=" * 80)

    logging.info("\n\n" + "=" * 80)
    logging.info("TEST 1: Combined Subnarratives (Super-Narratives)")
    logging.info("=" * 80)
    combined_results = test_combined_subnarratives()

    logging.info("\n\n" + "=" * 80)
    logging.info("TEST 2: Minimum News Volume Filter")
    logging.info("=" * 80)
    volume_results = test_volume_filter()

    logging.info("\n\n" + "=" * 80)
    logging.info("TEST 3: Threshold-Based Rebalancing")
    logging.info("=" * 80)
    rank_results = test_rank_threshold()

    logging.info("\n\n" + "=" * 80)
    logging.info("SUMMARY OF ALL TESTS")
    logging.info("=" * 80)

    logging.info("\n--- Combined Subnarratives ---")
    if len(combined_results) > 0:
        logging.info(f"Mean Sharpe: {combined_results['sharpe'].mean():.3f}")
        logging.info(f"Best: {combined_results['sharpe'].max():.3f}")
        logging.info(f"Positive Sharpe %: {(combined_results['sharpe'] > 0).mean() * 100:.1f}%")

    logging.info("\n--- Volume Filter ---")
    if len(volume_results) > 0:
        best_vol_pct = volume_results.groupby('volume_percentile')['sharpe'].mean().idxmax()
        logging.info(f"Best volume percentile: {best_vol_pct}")
        logging.info(f"Mean Sharpe at best: {volume_results[volume_results['volume_percentile'] == best_vol_pct]['sharpe'].mean():.3f}")

    logging.info("\n--- Rank Threshold ---")
    if len(rank_results) > 0:
        best_rank_thresh = rank_results.groupby('rank_threshold')['sharpe'].mean().idxmax()
        logging.info(f"Best rank threshold: {best_rank_thresh}")
        logging.info(f"Mean Sharpe at best: {rank_results[rank_results['rank_threshold'] == best_rank_thresh]['sharpe'].mean():.3f}")

    hlp.print_completed_time(start_time)
    logging.info("All Additional Improvement Tests Complete")


if __name__ == "__main__":
    main()
