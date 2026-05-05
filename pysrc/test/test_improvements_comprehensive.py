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


def run_comprehensive_improvement_test():
    """
    Run comprehensive test of cross-sectional ranking improvements.

    Tests:
    1. Rebalance frequency (daily, weekly, monthly)
    2. Portfolio type (full, quintile, decile)
    3. Across multiple asset/region combinations with sufficient cross-section
    4. Multiple subnarratives to identify patterns
    """
    start_time = time.time()
    hlp.setup_logging('test_improvements_comprehensive.log')

    logging.info("Comprehensive Cross-Sectional Ranking Improvements Test")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    subnarratives_to_test = ['War', 'Inflation', 'Central_Bank_Intervention', 'Interest_Rates', 'Trade_Barriers']

    rebalance_frequencies = {'daily': 1, 'weekly': 5, 'monthly': 21}
    portfolio_types = ['full', 'quintile', 'decile']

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

        n_countries = len(rets_df.columns)
        logging.info(f"Number of countries in cross-section: {n_countries}")

        for subnarrative in subnarratives_to_test:
            logging.info(f"\n--- Subnarrative: {subnarrative} ---")

            themes_for_subnarrative = theme_groupings_df[
                theme_groupings_df['Subnarrative'] == subnarrative
            ]['Theme'].tolist()

            if len(themes_for_subnarrative) == 0:
                logging.warning(f"No themes found for subnarrative: {subnarrative}")
                continue

            gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes_for_subnarrative)].copy()
            if len(gdelt_filtered) == 0:
                logging.warning(f"No data for subnarrative: {subnarrative}")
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

            feature_col = 'polarity_z63'

            feat_df = features_df[feature_col].unstack('Country')
            feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                            if hasattr(feat_df.index, 'get_level_values')
                                            else feat_df.index)

            countries = rets_df.columns.tolist()
            common_countries = [c for c in countries if c in feat_df.columns]

            if len(common_countries) < 3:
                logging.warning(f"Insufficient countries ({len(common_countries)}) for {subnarrative}")
                continue

            feat_df = feat_df[common_countries]
            rets_subset = rets_df[common_countries]

            for freq_name, freq_value in rebalance_frequencies.items():
                for portfolio_type in portfolio_types:
                    config_name = f"{freq_name}_{portfolio_type}"

                    try:
                        portfolio_rets, direction_history, training_info = csr.run_crosssectional_backtest(
                            feat_df, rets_subset,
                            burn_in_days=756,
                            retrain_freq=63,
                            vol_window=63,
                            transaction_cost_bps=3.0,
                            rebalance_frequency=freq_value,
                            portfolio_type=portfolio_type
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
                            'rebalance_freq': freq_name,
                            'portfolio_type': portfolio_type,
                            'sharpe': metrics.get('sharpe', np.nan),
                            'ann_return': metrics.get('exp_return_ann %', np.nan),
                            'ann_vol': metrics.get('vol_ann %', np.nan),
                            'MDD': metrics.get('MDD', np.nan),
                            'win_rate_months': metrics.get('win_rate_months', np.nan),
                            'pct_long_highest_periods': training_info.get('pct_long_highest_periods')
                        }
                        all_results_list.append(result_dict)

                        logging.info(f"  {config_name}: Sharpe={result_dict['sharpe']:.3f}, "
                                    f"MDD={result_dict['MDD']:.1f}%")

                    except Exception as e:
                        logging.error(f"Error with {config_name}: {str(e)}")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'comprehensive_improvement_results.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS OF RESULTS")
    logging.info("=" * 80)

    logging.info("\n--- Effect of Rebalance Frequency ---")
    freq_summary = results_df.groupby('rebalance_freq')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    logging.info(f"\n{freq_summary.to_string()}")

    logging.info("\n--- Effect of Portfolio Type ---")
    portfolio_summary = results_df.groupby('portfolio_type')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    logging.info(f"\n{portfolio_summary.to_string()}")

    logging.info("\n--- Combined Effect (Rebalance x Portfolio) ---")
    combined_summary = results_df.pivot_table(
        values='sharpe',
        index='rebalance_freq',
        columns='portfolio_type',
        aggfunc='mean'
    )
    logging.info(f"\n{combined_summary.to_string()}")

    logging.info("\n--- Best Configurations by Sharpe ---")
    top_10 = results_df.nlargest(10, 'sharpe')[['asset_class', 'region', 'subnarrative',
                                                  'rebalance_freq', 'portfolio_type', 'sharpe', 'MDD']]
    logging.info(f"\n{top_10.to_string()}")

    logging.info("\n--- Positive Sharpe Count by Configuration ---")
    positive_sharpe_df = results_df[results_df['sharpe'] > 0]
    positive_counts = positive_sharpe_df.groupby(['rebalance_freq', 'portfolio_type']).size().unstack(fill_value=0)
    logging.info(f"\n{positive_counts.to_string()}")

    hlp.print_completed_time(start_time)
    logging.info("Comprehensive Test Complete")

    return results_df


if __name__ == "__main__":
    run_comprehensive_improvement_test()
