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

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def test_rebalance_frequencies():
    """Test cross-sectional ranking with different rebalance frequencies."""
    start_time = time.time()
    hlp.setup_logging('test_rebalance_frequency.log')

    logging.info("Testing Cross-Sectional Ranking with Different Rebalance Frequencies")

    PARAMS = hlp.get_params()

    asset_class = 'bond'
    region = 'americas'
    subnarrative = 'War'

    logging.info(f"Testing {asset_class} {region} - Subnarrative: {subnarrative}")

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

    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)
    themes_for_subnarrative = theme_groupings_df[
        theme_groupings_df['Subnarrative'] == subnarrative
    ]['Theme'].tolist()

    logging.info(f"Found {len(themes_for_subnarrative)} themes for subnarrative {subnarrative}")

    gdelt_filtered = gdelt_df[gdelt_df['Theme'].isin(themes_for_subnarrative)].copy()
    gdelt_agg = gdelt_filtered.groupby(['Datetime', 'Country']).agg({
        'Positive_Sentiment': 'mean',
        'Negative_Sentiment': 'mean',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum'
    }).reset_index()

    features_df = csr.compute_features_for_agg_theme(gdelt_agg)
    features_df = csr.add_feature_variants(features_df, group_cols=['Country'])

    logging.info(f"Features computed for subnarrative {subnarrative}")

    rebalance_frequencies = {
        'daily': 1,
        'weekly': 5,
        'monthly': 21
    }

    feature_col = 'polarity_vol63'

    logging.info(f"\nTesting feature: {feature_col}")

    feat_df = features_df[feature_col].unstack('Country')
    feat_df.index = pd.to_datetime(feat_df.index.get_level_values(0)
                                    if hasattr(feat_df.index, 'get_level_values')
                                    else feat_df.index)

    countries = rets_df.columns.tolist()
    common_countries = [c for c in countries if c in feat_df.columns]
    feat_df = feat_df[common_countries]
    rets_subset = rets_df[common_countries]

    results_comparison = []

    for freq_name, freq_value in rebalance_frequencies.items():
        logging.info(f"\n{'='*60}")
        logging.info(f"Testing {freq_name} rebalancing (frequency={freq_value})")
        logging.info(f"{'='*60}")

        try:
            portfolio_rets, direction_history, training_info = csr.run_crosssectional_backtest(
                feat_df, rets_subset,
                burn_in_days=756,
                retrain_freq=63,
                vol_window=63,
                transaction_cost_bps=3.0,
                rebalance_frequency=freq_value
            )

            if len(portfolio_rets.dropna()) > 0:
                metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
            else:
                metrics = pd.Series({'sharpe': np.nan})

            logging.info(f"  Sharpe Ratio: {metrics.get('sharpe', np.nan):.4f}")
            logging.info(f"  Annualized Return: {metrics.get('exp_return_ann %', np.nan):.4f}%")
            logging.info(f"  Annualized Vol: {metrics.get('vol_ann %', np.nan):.4f}%")
            logging.info(f"  Max Drawdown: {metrics.get('MDD', np.nan):.4f}%")
            logging.info(f"  Win Rate (Days): {metrics.get('win_rate_days', np.nan):.2f}%")

            results_comparison.append({
                'rebalance_frequency': freq_name,
                'freq_value': freq_value,
                'sharpe': metrics.get('sharpe', np.nan),
                'exp_return_ann': metrics.get('exp_return_ann %', np.nan),
                'vol_ann': metrics.get('vol_ann %', np.nan),
                'MDD': metrics.get('MDD', np.nan),
                'win_rate_days': metrics.get('win_rate_days', np.nan),
                'win_rate_months': metrics.get('win_rate_months', np.nan),
                'pct_long_highest_periods': training_info.get('pct_long_highest_periods')
            })

        except Exception as e:
            logging.error(f"Error with {freq_name} rebalancing: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

    results_df = pd.DataFrame(results_comparison)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, f'rebalance_frequency_comparison_{asset_class}_{region}_{subnarrative}.csv')
    results_df.to_csv(output_file, index=False)

    logging.info(f"\n{'='*60}")
    logging.info("SUMMARY OF RESULTS")
    logging.info(f"{'='*60}")
    logging.info(f"\n{results_df.to_string(index=False)}")
    logging.info(f"\nResults saved to {output_file}")

    sharpe_improvement = {}
    baseline_sharpe = results_df[results_df['rebalance_frequency'] == 'daily']['sharpe'].values[0]

    for _, row in results_df.iterrows():
        if row['rebalance_frequency'] != 'daily':
            improvement = row['sharpe'] - baseline_sharpe
            sharpe_improvement[row['rebalance_frequency']] = improvement
            logging.info(f"Sharpe improvement ({row['rebalance_frequency']} vs daily): {improvement:+.4f}")

    hlp.print_completed_time(start_time)
    logging.info("Test Complete")

    return results_df


if __name__ == "__main__":
    test_rebalance_frequencies()
