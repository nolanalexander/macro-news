"""
Test improvement #3: Combine features before ranking.

Average the polarity_z63 and polarity_z252 ranks per country per day into a
single combined rank, then run the cross-sectional backtest. Test with and
without the dispersion filter (75th pct, the best threshold from test #2).

Configs tested:
  - z63 only, no filter (baseline)
  - z252 only, no filter
  - combined (avg rank of z63+z252), no filter
  - z63 only, disp_pct=75
  - combined, disp_pct=75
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

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def test_combined_features() -> None:
    """Test combining z63 and z252 ranks before the cross-sectional backtest."""
    start_time = time.time()
    hlp.setup_logging('test_combined_features.log')

    logging.info("Test: Combined feature ranks vs individual features")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'europe'),
        ('equity', 'apac'),
        ('equity', 'global'),
    ]

    rows = []

    for asset_class, region in test_configs:
        logging.info(f"\n{'='*50}")
        logging.info(f"{asset_class} {region}")
        logging.info(f"{'='*50}")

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
                gdelt_df = hlp.load_gdelt_data(gdelt_path)
                rets_df = hlp.load_returns_data(rets_path)
                is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

            features_df = csr.compute_features_for_agg_theme(gdelt_df)
            features_df = csr.add_feature_variants(features_df, group_cols=['Country'])
            countries = rets_df.columns.tolist()

            z63_df = features_df['polarity_z63'].unstack('Country')
            z252_df = features_df['polarity_z252'].unstack('Country')
            z63_df.index = pd.to_datetime(
                z63_df.index.get_level_values(0)
                if hasattr(z63_df.index, 'get_level_values') else z63_df.index
            )
            z252_df.index = pd.to_datetime(
                z252_df.index.get_level_values(0)
                if hasattr(z252_df.index, 'get_level_values') else z252_df.index
            )

            common = [c for c in countries if c in z63_df.columns and c in z252_df.columns]
            z63_df = z63_df[common]
            z252_df = z252_df[common]
            rets_sub = rets_df[common]

            # Combined feature: average cross-sectional rank of z63 and z252
            # Rank within each date (axis=1), average, produces a single combined signal
            z63_ranked = z63_df.rank(axis=1)
            z252_ranked = z252_df.rank(axis=1)
            combined_df = (z63_ranked + z252_ranked) / 2.0

            test_cases = [
                ('z63_no_filter',       z63_df,      False, 0),
                ('z252_no_filter',      z252_df,     False, 0),
                ('combined_no_filter',  combined_df, False, 0),
                ('z63_disp75',          z63_df,      True,  75),
                ('combined_disp75',     combined_df, True,  75),
            ]

            for config_name, feat_df, use_disp, disp_pct in test_cases:
                try:
                    portfolio_rets, _, _ = csr.run_crosssectional_backtest(
                        feat_df, rets_sub,
                        burn_in_days=756,
                        retrain_freq=63,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        is_holiday_df=is_holiday_df,
                        use_dispersion_filter=use_disp,
                        dispersion_percentile=float(disp_pct)
                    )
                    valid = portfolio_rets.dropna()
                    sharpe = pm.get_portfolio_metrics(valid).get('sharpe', np.nan) if len(valid) > 0 else np.nan
                    logging.info(f"  {config_name}: Sharpe={sharpe:.3f}")
                    rows.append({'asset_class': asset_class, 'region': region,
                                 'config': config_name, 'sharpe': sharpe})
                except Exception as e:
                    logging.error(f"  Error {config_name}: {e}")
                    import traceback
                    logging.error(traceback.format_exc())

        except Exception as e:
            logging.error(f"Load error {asset_class} {region}: {e}")
            import traceback
            logging.error(traceback.format_exc())

    results_df = pd.DataFrame(rows)

    logging.info("\n\n=== SUMMARY ===")
    pivot = results_df.pivot_table(
        index=['asset_class', 'region'],
        columns='config',
        values='sharpe'
    )
    col_order = ['z63_no_filter', 'z252_no_filter', 'combined_no_filter',
                 'z63_disp75', 'combined_disp75']
    pivot = pivot[[c for c in col_order if c in pivot.columns]]
    logging.info(f"\n{pivot.round(3).to_string()}")

    out_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                            'test_combined_features.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_combined_features()
