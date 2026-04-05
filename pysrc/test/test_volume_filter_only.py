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
from typing import Dict, Tuple

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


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
    """Run cross-sectional backtest with minimum news volume filter."""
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


def test_volume_filter():
    """Test minimum news volume filter."""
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
            logging.info(f"  Volume data range: {daily_volume_srs.index.min()} to {daily_volume_srs.index.max()}")
            logging.info(f"  Features data range: {feat_df.index.min()} to {feat_df.index.max()}")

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
                        'volume_threshold': info.get('volume_threshold', 0),
                    }
                    all_results_list.append(result)

                    logging.info(f"  vol_pct={vol_pct}: Sharpe={result['sharpe']:.3f}, "
                                f"vol_filtered={info.get('n_volume_filtered', 0)}, "
                                f"threshold={info.get('volume_threshold', 0):.0f}")

                except Exception as e:
                    logging.error(f"  Error with vol_pct={vol_pct}: {str(e)}")
                    import traceback
                    logging.error(traceback.format_exc())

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

    valid_results = results_df[results_df['sharpe'].notna()]
    if len(valid_results) > 0:
        logging.info("\n--- Mean Sharpe by Volume Percentile ---")
        vol_summary = valid_results.groupby('volume_percentile')['sharpe'].agg(['mean', 'median', 'std', 'count'])
        vol_summary = vol_summary.sort_values('mean', ascending=False)
        logging.info(f"\n{vol_summary.to_string()}")

        logging.info("\n--- Best Results ---")
        best = valid_results.sort_values('sharpe', ascending=False).head(10)
        logging.info(f"\n{best.to_string()}")
    else:
        logging.warning("No valid results to analyze")

    hlp.print_completed_time(start_time)
    return results_df


if __name__ == "__main__":
    test_volume_filter()
