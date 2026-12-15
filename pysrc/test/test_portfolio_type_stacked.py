"""
Test improvement #5: Decile portfolio type stacked on best config per region.

Best configs found so far:
  equity_europe: weekly rebalancing, no dispersion filter
  equity_apac:   daily rebalancing, dispersion filter 75th pct
  equity_global: daily rebalancing, dispersion filter 75th pct

Tests full (linear interp) vs quintile vs decile on top of each region's best config.
All using polarity_z63.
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


def test_portfolio_type_stacked() -> None:
    """Test decile/quintile on top of each region's best config."""
    start_time = time.time()
    hlp.setup_logging('test_portfolio_type_stacked.log')

    logging.info("Test: Portfolio type (full/quintile/decile) stacked on best config")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()

    # (asset_class, region, rebalance_freq, use_disp, disp_pct)
    best_configs = [
        ('equity', 'europe', 5,  False, 0),
        ('equity', 'apac',   1,  True,  75),
        ('equity', 'global', 1,  True,  75),
    ]
    portfolio_types = ['full', 'quintile', 'decile']
    rows = []

    for asset_class, region, freq, use_disp, disp_pct in best_configs:
        logging.info(f"\n{'='*50}")
        logging.info(f"{asset_class} {region} (freq={freq}, disp={disp_pct})")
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

            feat_df = features_df['polarity_z63'].unstack('Country')
            feat_df.index = pd.to_datetime(
                feat_df.index.get_level_values(0)
                if hasattr(feat_df.index, 'get_level_values') else feat_df.index
            )
            common = [c for c in countries if c in feat_df.columns]
            feat_df = feat_df[common]
            rets_sub = rets_df[common]

            for pt in portfolio_types:
                try:
                    portfolio_rets, _, _ = csr.run_crosssectional_backtest(
                        feat_df, rets_sub,
                        burn_in_days=756,
                        retrain_freq=63,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        is_holiday_df=is_holiday_df,
                        rebalance_frequency=freq,
                        use_dispersion_filter=use_disp,
                        dispersion_percentile=float(disp_pct),
                        portfolio_type=pt
                    )
                    valid = portfolio_rets.dropna()
                    sharpe = pm.get_portfolio_metrics(valid).get('sharpe', np.nan) if len(valid) > 0 else np.nan
                    logging.info(f"  {pt:8s}: Sharpe={sharpe:.3f}")
                    rows.append({'asset_class': asset_class, 'region': region,
                                 'portfolio_type': pt, 'sharpe': sharpe})
                except Exception as e:
                    logging.error(f"  Error {pt}: {e}")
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
        columns='portfolio_type',
        values='sharpe'
    )
    pivot = pivot[['full', 'quintile', 'decile']]
    logging.info(f"\n{pivot.round(3).to_string()}")

    out_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                            'test_portfolio_type_stacked.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_portfolio_type_stacked()
