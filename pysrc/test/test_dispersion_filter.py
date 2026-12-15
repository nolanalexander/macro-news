"""
Test improvement #2: Dispersion filter.

Only take positions on days where cross-sectional sentiment dispersion is
above a percentile threshold. When all countries cluster together in sentiment,
the cross-sectional ranking is noise not signal.

Tests dispersion_percentile in [0, 25, 50, 75] for equity_europe, equity_apac,
equity_global using the aggregate z-scored signal (polarity_z63/z252).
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


def test_dispersion_filter() -> None:
    """Test dispersion filter at different percentile thresholds."""
    start_time = time.time()
    hlp.setup_logging('test_dispersion_filter.log')

    logging.info("Test: Dispersion filter at various thresholds")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()

    test_configs = [
        ('equity', 'europe'),
        ('equity', 'apac'),
        ('equity', 'global'),
    ]

    dispersion_percentiles = [0, 25, 50, 75]
    feature_cols = ['polarity_z63', 'polarity_z252']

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

            for feature_col in feature_cols:
                feat_df = features_df[feature_col].unstack('Country')
                feat_df.index = pd.to_datetime(
                    feat_df.index.get_level_values(0)
                    if hasattr(feat_df.index, 'get_level_values')
                    else feat_df.index
                )
                common = [c for c in countries if c in feat_df.columns]
                feat_df = feat_df[common]
                rets_sub = rets_df[common]

                for disp_pct in dispersion_percentiles:
                    try:
                        portfolio_rets, _, _ = csr.run_crosssectional_backtest(
                            feat_df, rets_sub,
                            burn_in_days=756,
                            retrain_freq=63,
                            vol_window=63,
                            transaction_cost_bps=3.0,
                            is_holiday_df=is_holiday_df,
                            use_dispersion_filter=(disp_pct > 0),
                            dispersion_percentile=float(disp_pct)
                        )
                        valid = portfolio_rets.dropna()
                        sharpe = pm.get_portfolio_metrics(valid).get('sharpe', np.nan) if len(valid) > 0 else np.nan
                        logging.info(f"  {feature_col} | disp_pct={disp_pct:3d}: Sharpe={sharpe:.3f}")
                        rows.append({'asset_class': asset_class, 'region': region,
                                     'feature': feature_col, 'dispersion_pct': disp_pct,
                                     'sharpe': sharpe})
                    except Exception as e:
                        logging.error(f"  Error {feature_col} disp={disp_pct}: {e}")
                        import traceback
                        logging.error(traceback.format_exc())

        except Exception as e:
            logging.error(f"Load error {asset_class} {region}: {e}")
            import traceback
            logging.error(traceback.format_exc())

    results_df = pd.DataFrame(rows)

    logging.info("\n\n=== SUMMARY: Sharpe by region/feature/dispersion_pct ===")
    pivot = results_df.pivot_table(
        index=['asset_class', 'region', 'feature'],
        columns='dispersion_pct',
        values='sharpe'
    )
    logging.info(f"\n{pivot.round(3).to_string()}")

    out_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                            'test_dispersion_filter.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_dispersion_filter()
