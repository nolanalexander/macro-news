"""
Test h=1 (daily) vs h=5 (weekly) forecast horizons for cross-sectional ranking.

Best configs identified from prior tests:
  equity_europe:  h=5 weekly + quintile (no dispersion filter)
  equity_apac:    h=1 daily + dispersion filter pct=75 + quintile
  equity_global:  h=1 daily + dispersion filter pct=75 + decile (or full)
  bond_europe:    h=1 and h=5, full portfolio (N too small for percentile)

Reports OOS Sharpe for both horizons across polarity_z63 and polarity_z252.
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


def test_horizon_comparison() -> None:
    """Compare h=1 vs h=5 for cross-sectional ranking across key asset/region combos."""
    start_time = time.time()
    hlp.setup_logging('test_horizon_comparison.log')

    logging.info("Test: h=1 vs h=5 forecast horizon comparison")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()

    test_configs = [
        {
            'asset_class': 'equity', 'region': 'europe',
            'h1': {'portfolio_type': 'full',     'dispersion_percentile': 0.0,  'label': 'daily+full'},
            'h5': {'portfolio_type': 'quintile',  'dispersion_percentile': 0.0,  'label': 'weekly+quintile'},
        },
        {
            'asset_class': 'equity', 'region': 'apac',
            'h1': {'portfolio_type': 'quintile', 'dispersion_percentile': 75.0, 'label': 'daily+disp75+quintile'},
            'h5': {'portfolio_type': 'quintile', 'dispersion_percentile': 0.0,  'label': 'weekly+quintile'},
        },
        {
            'asset_class': 'equity', 'region': 'global',
            'h1': {'portfolio_type': 'decile',   'dispersion_percentile': 75.0, 'label': 'daily+disp75+decile'},
            'h5': {'portfolio_type': 'decile',   'dispersion_percentile': 0.0,  'label': 'weekly+decile'},
        },
        {
            'asset_class': 'bond', 'region': 'europe',
            'h1': {'portfolio_type': 'full',     'dispersion_percentile': 0.0,  'label': 'daily+full'},
            'h5': {'portfolio_type': 'full',     'dispersion_percentile': 0.0,  'label': 'weekly+full'},
        },
    ]

    feature_cols = ['polarity_z63', 'polarity_z252']
    rows = []

    for cfg in test_configs:
        asset_class = cfg['asset_class']
        region = cfg['region']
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
            n_countries = len(countries)
            logging.info(f"N countries: {n_countries}")

        except Exception as e:
            logging.error(f"Data load error for {asset_class} {region}: {e}")
            import traceback
            logging.error(traceback.format_exc())
            continue

        for forecast_horizon in [1, 5]:
            horizon_cfg = cfg[f'h{forecast_horizon}']
            portfolio_type = horizon_cfg['portfolio_type']
            dispersion_percentile = horizon_cfg['dispersion_percentile']
            label = horizon_cfg['label']

            for feature_col in feature_cols:
                try:
                    feat_df = features_df[feature_col].unstack('Country')
                    feat_df.index = pd.to_datetime(
                        feat_df.index.get_level_values(0)
                        if hasattr(feat_df.index, 'get_level_values')
                        else feat_df.index
                    )
                    common_countries = [c for c in countries if c in feat_df.columns]
                    feat_df = feat_df[common_countries]
                    rets_subset = rets_df[common_countries]

                    use_disp = dispersion_percentile > 0.0
                    portfolio_rets, _, _ = csr.run_crosssectional_backtest(
                        feat_df, rets_subset,
                        burn_in_days=756,
                        retrain_freq=63,
                        vol_window=63,
                        transaction_cost_bps=3.0,
                        is_holiday_df=is_holiday_df,
                        portfolio_type=portfolio_type,
                        rebalance_frequency=forecast_horizon,
                        use_dispersion_filter=use_disp,
                        dispersion_percentile=dispersion_percentile
                    )
                    valid = portfolio_rets.dropna()
                    if len(valid) > 0:
                        m = pm.get_portfolio_metrics(valid)
                        sharpe = m.get('sharpe', np.nan)
                        vol = m.get('vol_ann', np.nan)
                        ret = m.get('exp_return_ann', np.nan)
                    else:
                        sharpe = vol = ret = np.nan

                    logging.info(f"  h={forecast_horizon} {label} | {feature_col}: Sharpe={sharpe:.3f}")

                except Exception as e:
                    logging.error(f"  Error h={forecast_horizon} {feature_col}: {e}")
                    import traceback
                    logging.error(traceback.format_exc())
                    sharpe = vol = ret = np.nan

                rows.append({
                    'asset_class': asset_class, 'region': region,
                    'forecast_horizon': forecast_horizon, 'label': label,
                    'portfolio_type': portfolio_type,
                    'dispersion_percentile': dispersion_percentile,
                    'feature': feature_col,
                    'sharpe': sharpe, 'vol_ann': vol, 'ret_ann': ret,
                    'n_countries': n_countries
                })

    results_df = pd.DataFrame(rows)

    out_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                            'test_horizon_comparison.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")

    logging.info("\n\n=== SUMMARY: h=1 vs h=5 by feature ===")
    pivot = results_df.pivot_table(
        index=['asset_class', 'region', 'feature'],
        columns='forecast_horizon',
        values='sharpe'
    )
    if 1 in pivot.columns and 5 in pivot.columns:
        pivot['h5_minus_h1'] = pivot[5] - pivot[1]
    logging.info(f"\n{pivot.round(3).to_string()}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_horizon_comparison()
