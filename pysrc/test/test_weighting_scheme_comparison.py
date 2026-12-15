"""
Compare weighting schemes (full/linear-interp, tercile, quintile, decile) for
cross-sectional ranking across all asset/region combinations including global.

For each combination we run the 4-feature set (polarity_vol63, polarity_vol252,
polarity_z63, polarity_z252) under each portfolio_type and report OOS Sharpe.
"""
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

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def run_scheme_comparison() -> None:
    """Run weighting scheme comparison for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('test_weighting_scheme_comparison.log')

    logging.info("Weighting Scheme Comparison: full vs tercile vs quintile vs decile")
    logging.info("=" * 70)

    PARAMS = hlp.get_params()

    asset_classes = ['bond', 'equity']
    regions = ['americas', 'europe', 'apac', 'global']
    portfolio_types = ['full', 'tercile', 'quintile', 'decile']
    feature_cols = ['polarity_z63', 'polarity_z252']

    all_rows = []

    for asset_class, region in itertools.product(asset_classes, regions):
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing {asset_class} {region}")
        logging.info(f"{'='*60}")

        try:
            if region == 'global':
                gdelt_df, rets_df, is_holiday_df = csr.load_global_data_for_crosssec(
                    asset_class, PARAMS, use_theme_data=False
                )
            else:
                base = PARAMS['base_dir']
                data = PARAMS['data_dir']
                pre = PARAMS['data_preprocessed_dir']

                gdelt_path = os.path.join(base, data, pre, PARAMS['gdelt_subdir'],
                                          PARAMS['gdelt_snapped_subdir'],
                                          f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv")
                rets_path = os.path.join(base, data, pre, PARAMS['trading_subdir'],
                                         f"{asset_class}_fut_returns_{region}.csv")
                holidays_path = os.path.join(base, data, PARAMS['data_raw_dir'],
                                              PARAMS['holidays_subdir'],
                                              f"{asset_class}_fut_holidays.csv")

                logging.info(f"Loading GDELT from {gdelt_path}")
                gdelt_df = hlp.load_gdelt_data(gdelt_path)
                logging.info(f"Loading returns from {rets_path}")
                rets_df = hlp.load_returns_data(rets_path)
                logging.info(f"Loading holidays from {holidays_path}")
                is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

            n_countries = len(rets_df.columns)
            logging.info(f"N countries: {n_countries}")

            features_df = csr.compute_features_for_agg_theme(gdelt_df)
            features_df = csr.add_feature_variants(features_df, group_cols=['Country'])

            countries = rets_df.columns.tolist()

            for feature_col in feature_cols:
                feat_df = features_df[feature_col].unstack('Country')
                feat_df.index = pd.to_datetime(
                    feat_df.index.get_level_values(0)
                    if hasattr(feat_df.index, 'get_level_values')
                    else feat_df.index
                )
                common_countries = [c for c in countries if c in feat_df.columns]
                feat_df = feat_df[common_countries]
                rets_subset = rets_df[common_countries]

                for portfolio_type in portfolio_types:
                    if portfolio_type in ('quintile', 'decile', 'tercile') and n_countries < 3:
                        logging.info(f"  Skipping {portfolio_type} — N={n_countries} too small")
                        all_rows.append({
                            'asset_class': asset_class, 'region': region,
                            'n_countries': n_countries, 'feature': feature_col,
                            'portfolio_type': portfolio_type, 'sharpe': np.nan,
                            'vol_ann': np.nan, 'ret_ann': np.nan
                        })
                        continue

                    try:
                        portfolio_rets, _, _ = csr.run_crosssectional_backtest(
                            feat_df, rets_subset,
                            burn_in_days=756,
                            retrain_freq=63,
                            vol_window=63,
                            transaction_cost_bps=3.0,
                            is_holiday_df=is_holiday_df,
                            portfolio_type=portfolio_type
                        )
                        valid = portfolio_rets.dropna()
                        if len(valid) > 0:
                            m = pm.get_portfolio_metrics(valid)
                            sharpe = m.get('sharpe', np.nan)
                            vol = m.get('vol_ann', np.nan)
                            ret = m.get('exp_return_ann', np.nan)
                        else:
                            sharpe = vol = ret = np.nan

                        logging.info(f"  {feature_col} | {portfolio_type:8s}: Sharpe={sharpe:.3f}")

                    except Exception as e:
                        logging.error(f"  Error {feature_col} {portfolio_type}: {e}")
                        sharpe = vol = ret = np.nan

                    all_rows.append({
                        'asset_class': asset_class, 'region': region,
                        'n_countries': n_countries, 'feature': feature_col,
                        'portfolio_type': portfolio_type, 'sharpe': sharpe,
                        'vol_ann': vol, 'ret_ann': ret
                    })

        except Exception as e:
            logging.error(f"Error loading {asset_class} {region}: {e}")
            import traceback
            logging.error(traceback.format_exc())

    results_df = pd.DataFrame(all_rows)

    output_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                               'weighting_scheme_comparison.csv')
    results_df.to_csv(output_path, index=False)
    logging.info(f"\nSaved full results to {output_path}")

    logging.info("\n\n=== SUMMARY: Mean Sharpe by portfolio_type ===")
    summary = results_df.groupby('portfolio_type')['sharpe'].agg(['mean', 'median', 'count'])
    logging.info(f"\n{summary}")

    logging.info("\n=== SUMMARY: Mean Sharpe by asset_class x region x portfolio_type ===")
    pivot = results_df.groupby(['asset_class', 'region', 'portfolio_type'])['sharpe'].mean().unstack('portfolio_type')
    logging.info(f"\n{pivot.to_string()}")

    logging.info("\n=== SUMMARY: Best feature per region ===")
    best = (results_df.sort_values('sharpe', ascending=False)
            .groupby(['asset_class', 'region', 'portfolio_type'])
            .first()
            .reset_index()[['asset_class', 'region', 'portfolio_type', 'feature', 'sharpe']])
    logging.info(f"\n{best.to_string()}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    run_scheme_comparison()
