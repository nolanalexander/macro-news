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
import itertools
from tqdm import tqdm

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def test_all_features():
    """
    Comprehensive test of all features with multiple configurations.

    Tests:
    - All 10 features (polarity and volume_chg variants)
    - Multiple configurations (baseline, monthly, hybrid approaches)
    - Across multiple asset/region combinations
    - Multiple subnarratives
    """
    start_time = time.time()
    hlp.setup_logging('test_all_features.log')

    logging.info("Comprehensive Feature Comparison Test")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    subnarratives_to_test = [
        'War', 'Inflation', 'Central_Bank_Intervention',
        'Interest_Rates', 'Sanctions', 'Growth', 'Employment'
    ]

    feature_cols = [
        'polarity',
        'polarity_vol63', 'polarity_vol252',
        'polarity_z63', 'polarity_z252',
        'volume_chg',
        'volume_chg_vol63', 'volume_chg_vol252',
        'volume_chg_z63', 'volume_chg_z252'
    ]

    configurations = [
        {'name': 'daily_baseline', 'rebalance': 1, 'dispersion': False, 'disp_pct': 0},
        {'name': 'weekly', 'rebalance': 5, 'dispersion': False, 'disp_pct': 0},
        {'name': 'monthly', 'rebalance': 21, 'dispersion': False, 'disp_pct': 0},
        {'name': 'monthly_disp25', 'rebalance': 21, 'dispersion': True, 'disp_pct': 25},
        {'name': 'monthly_disp50', 'rebalance': 21, 'dispersion': True, 'disp_pct': 50},
    ]

    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)

    all_results_list = []

    total_combinations = len(test_configs) * len(subnarratives_to_test)
    logging.info(f"Total asset/region/subnarrative combinations: {total_combinations}")
    logging.info(f"Features to test: {len(feature_cols)}")
    logging.info(f"Configurations to test: {len(configurations)}")
    logging.info(f"Total backtests to run: {total_combinations * len(feature_cols) * len(configurations)}")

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

        n_countries = len(rets_df.columns)
        logging.info(f"Number of countries in cross-section: {n_countries}")

        for subnarrative in subnarratives_to_test:
            themes_for_subnarrative = theme_groupings_df[
                theme_groupings_df['Subnarrative'] == subnarrative
            ]['Theme'].tolist()

            if len(themes_for_subnarrative) == 0:
                continue

            gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes_for_subnarrative)].copy()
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

            countries = rets_df.columns.tolist()

            logging.info(f"\n--- {subnarrative} ---")

            for feature_col in feature_cols:
                if feature_col not in features_df.columns:
                    logging.warning(f"Feature {feature_col} not found, skipping")
                    continue

                feat_df = features_df[feature_col].unstack('Country')
                feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                                if hasattr(feat_df.index, 'get_level_values')
                                                else feat_df.index)

                common_countries = [c for c in countries if c in feat_df.columns]

                if len(common_countries) < 3:
                    continue

                feat_df = feat_df[common_countries]
                rets_subset = rets_df[common_countries]

                for config in configurations:
                    try:
                        portfolio_rets, is_long_highest, training_info = csr.run_crosssectional_backtest(
                            feat_df, rets_subset,
                            burn_in_days=756,
                            vol_window=63,
                            transaction_cost_bps=3.0,
                            rebalance_frequency=config['rebalance'],
                            portfolio_type='full',
                            use_dispersion_filter=config['dispersion'],
                            dispersion_percentile=config['disp_pct'],
                            dispersion_method='std'
                        )

                        if len(portfolio_rets.dropna()) > 0:
                            metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                        else:
                            metrics = pd.Series({'sharpe': np.nan})

                        result_dict = {
                            'asset_class': asset_class,
                            'region': region,
                            'n_countries': len(common_countries),
                            'subnarrative': subnarrative,
                            'feature': feature_col,
                            'config_name': config['name'],
                            'rebalance_freq': config['rebalance'],
                            'use_dispersion': config['dispersion'],
                            'dispersion_pct': config['disp_pct'],
                            'sharpe': metrics.get('sharpe', np.nan),
                            'ann_return': metrics.get('exp_return_ann %', np.nan),
                            'ann_vol': metrics.get('vol_ann %', np.nan),
                            'MDD': metrics.get('MDD', np.nan),
                            'win_rate_months': metrics.get('win_rate_months', np.nan),
                            'is_long_highest': is_long_highest
                        }
                        all_results_list.append(result_dict)

                    except Exception as e:
                        logging.error(f"Error with {feature_col}/{config['name']}: {str(e)}")

            logging.info(f"  Completed {subnarrative}: {len(feature_cols) * len(configurations)} backtests")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'all_features_comparison.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS OF RESULTS")
    logging.info("=" * 80)

    logging.info("\n--- Mean Sharpe by Feature (across all configs) ---")
    feature_summary = results_df.groupby('feature')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    feature_summary = feature_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{feature_summary.to_string()}")

    logging.info("\n--- Mean Sharpe by Configuration (across all features) ---")
    config_summary = results_df.groupby('config_name')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    config_summary = config_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{config_summary.to_string()}")

    logging.info("\n--- Feature x Configuration Matrix (Mean Sharpe) ---")
    pivot_table = results_df.pivot_table(
        values='sharpe',
        index='feature',
        columns='config_name',
        aggfunc='mean'
    )
    pivot_table = pivot_table.sort_values('monthly_disp25', ascending=False)
    logging.info(f"\n{pivot_table.to_string()}")

    logging.info("\n--- Positive Sharpe Count by Feature ---")
    positive_by_feature = results_df[results_df['sharpe'] > 0].groupby('feature').size()
    total_by_feature = results_df.groupby('feature').size()
    positive_pct_feature = (positive_by_feature / total_by_feature * 100).fillna(0).sort_values(ascending=False)
    logging.info(f"\n{positive_pct_feature.to_string()}")

    logging.info("\n--- Positive Sharpe Count by Configuration ---")
    positive_by_config = results_df[results_df['sharpe'] > 0].groupby('config_name').size()
    total_by_config = results_df.groupby('config_name').size()
    positive_pct_config = (positive_by_config / total_by_config * 100).fillna(0).sort_values(ascending=False)
    logging.info(f"\n{positive_pct_config.to_string()}")

    logging.info("\n--- Best Feature/Config Combinations (Top 20) ---")
    best_combos = results_df.groupby(['feature', 'config_name'])['sharpe'].agg(['mean', 'count'])
    best_combos = best_combos.sort_values('mean', ascending=False).head(20)
    logging.info(f"\n{best_combos.to_string()}")

    logging.info("\n--- Best Individual Results (Sharpe > 0.4) ---")
    top_results = results_df[results_df['sharpe'] > 0.4].sort_values('sharpe', ascending=False)
    if len(top_results) > 0:
        display_cols = ['asset_class', 'region', 'subnarrative', 'feature', 'config_name', 'sharpe', 'MDD']
        logging.info(f"\n{top_results[display_cols].head(20).to_string()}")
    else:
        logging.info("No results with Sharpe > 0.4")
        top_results = results_df.nlargest(20, 'sharpe')
        display_cols = ['asset_class', 'region', 'subnarrative', 'feature', 'config_name', 'sharpe', 'MDD']
        logging.info(f"\nTop 20 results:\n{top_results[display_cols].to_string()}")

    logging.info("\n--- Mean Sharpe by Subnarrative ---")
    subnarrative_summary = results_df.groupby('subnarrative')['sharpe'].agg(['mean', 'median', 'std'])
    subnarrative_summary = subnarrative_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{subnarrative_summary.to_string()}")

    logging.info("\n--- Best Feature for Each Subnarrative ---")
    best_feature_per_sub = results_df.groupby(['subnarrative', 'feature'])['sharpe'].mean().reset_index()
    best_feature_per_sub = best_feature_per_sub.loc[best_feature_per_sub.groupby('subnarrative')['sharpe'].idxmax()]
    logging.info(f"\n{best_feature_per_sub.to_string()}")

    hlp.print_completed_time(start_time)
    logging.info("All Features Comparison Test Complete")

    return results_df


if __name__ == "__main__":
    test_all_features()
