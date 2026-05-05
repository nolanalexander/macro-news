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


def test_hybrid_improvements():
    """
    Test hybrid approach: monthly rebalancing + dispersion filter.

    This combines the best-performing improvements from Phase 1 and Phase 2:
    - Monthly rebalancing (reduced transaction costs)
    - 50th percentile dispersion filter (only trade on high-dispersion days)
    """
    start_time = time.time()
    hlp.setup_logging('test_hybrid_improvements.log')

    logging.info("Testing Hybrid Approach: Monthly Rebalancing + Dispersion Filter")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'apac'),
        ('equity', 'europe'),
        ('bond', 'europe'),
    ]

    subnarratives_to_test = [
        'War', 'Inflation', 'Central_Bank_Intervention',
        'Interest_Rates', 'Trade_Barriers', 'Sanctions',
        'Monetary_Policy', 'Growth', 'Employment'
    ]

    configurations = [
        {'name': 'baseline_daily', 'rebalance': 1, 'dispersion': False, 'disp_pct': 0},
        {'name': 'monthly_only', 'rebalance': 21, 'dispersion': False, 'disp_pct': 0},
        {'name': 'disp50_daily', 'rebalance': 1, 'dispersion': True, 'disp_pct': 50},
        {'name': 'hybrid_monthly_disp50', 'rebalance': 21, 'dispersion': True, 'disp_pct': 50},
        {'name': 'hybrid_monthly_disp25', 'rebalance': 21, 'dispersion': True, 'disp_pct': 25},
        {'name': 'hybrid_weekly_disp50', 'rebalance': 5, 'dispersion': True, 'disp_pct': 50},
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

            feature_col = 'polarity_z63'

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

            for config in configurations:
                try:
                    portfolio_rets, direction_history, training_info = csr.run_crosssectional_backtest(
                        feat_df, rets_subset,
                        burn_in_days=756,
                        retrain_freq=63,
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
                        'pct_long_highest_periods': training_info.get('pct_long_highest_periods')
                    }
                    all_results_list.append(result_dict)

                    logging.info(f"  {config['name']}: Sharpe={result_dict['sharpe']:.3f}, "
                                f"MDD={result_dict['MDD']:.1f}%")

                except Exception as e:
                    logging.error(f"Error with {config['name']}: {str(e)}")

    results_df = pd.DataFrame(all_results_list)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'crosssectional_ranking', 'tests')
    hlp.mkdir(output_dir)

    output_file = os.path.join(output_dir, 'hybrid_improvement_results.csv')
    results_df.to_csv(output_file, index=False)
    logging.info(f"\nResults saved to {output_file}")

    logging.info("\n" + "=" * 80)
    logging.info("ANALYSIS OF RESULTS")
    logging.info("=" * 80)

    logging.info("\n--- Mean Sharpe by Configuration ---")
    config_summary = results_df.groupby('config_name')['sharpe'].agg(['mean', 'median', 'std', 'count'])
    config_summary = config_summary.sort_values('mean', ascending=False)
    logging.info(f"\n{config_summary.to_string()}")

    logging.info("\n--- Improvement vs Baseline (Daily No Filter) ---")
    baseline_sharpes = results_df[results_df['config_name'] == 'baseline_daily'].set_index(
        ['asset_class', 'region', 'subnarrative'])['sharpe']

    for config_name in ['monthly_only', 'disp50_daily', 'hybrid_monthly_disp50']:
        config_sharpes = results_df[results_df['config_name'] == config_name].set_index(
            ['asset_class', 'region', 'subnarrative'])['sharpe']
        common_idx = baseline_sharpes.index.intersection(config_sharpes.index)
        if len(common_idx) > 0:
            improvements = config_sharpes.loc[common_idx] - baseline_sharpes.loc[common_idx]
            avg_improvement = improvements.mean()
            pct_improved = (improvements > 0).mean() * 100
            logging.info(f"  {config_name}: avg improvement = {avg_improvement:+.3f}, "
                        f"improved in {pct_improved:.0f}% of cases")

    logging.info("\n--- Positive Sharpe Count by Configuration ---")
    positive_count = results_df[results_df['sharpe'] > 0].groupby('config_name').size()
    total_count = results_df.groupby('config_name').size()
    positive_pct = (positive_count / total_count * 100).fillna(0)
    positive_summary = pd.DataFrame({
        'positive_count': positive_count,
        'total_count': total_count,
        'positive_pct': positive_pct
    }).sort_values('positive_pct', ascending=False)
    logging.info(f"\n{positive_summary.to_string()}")

    logging.info("\n--- Best Individual Results (Sharpe > 0.3) ---")
    top_results = results_df[results_df['sharpe'] > 0.3].sort_values('sharpe', ascending=False)
    if len(top_results) > 0:
        display_cols = ['asset_class', 'region', 'subnarrative', 'config_name', 'sharpe', 'MDD']
        logging.info(f"\n{top_results[display_cols].head(15).to_string()}")
    else:
        logging.info("No results with Sharpe > 0.3")

    logging.info("\n--- Mean MDD by Configuration ---")
    mdd_summary = results_df.groupby('config_name')['MDD'].agg(['mean', 'median'])
    mdd_summary = mdd_summary.sort_values('mean')
    logging.info(f"\n{mdd_summary.to_string()}")

    hlp.print_completed_time(start_time)
    logging.info("Hybrid Improvements Test Complete")

    return results_df


if __name__ == "__main__":
    test_hybrid_improvements()
