"""
Smoke test: compare daily (rebalance_frequency=1) vs weekly (=5) rebalancing
on the current top panel-regression config to see whether fresher signal beats
the extra TC drag under the new signal-weighted / gross=2 setup.

Config: equity_americas · standardized · surprise · fixed · elastic_net
        (top of the completed run at Sharpe=0.328 with rebalance_frequency=5)

Runs one panel_df prep + two backtests -> ~2-5 min total.
"""
import sys
import os
import time
import logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import helpers as hlp
import portfolio_metrics as pm
from run_panel_regression import (
    prepare_panel_data,
    run_panel_regression_backtest,
    load_theme_to_subnarrative_mapping,
    load_subnarratives_to_include,
)


def main():
    hlp.setup_logging('rebalance_freq_smoke.log')
    logging.info("=" * 60)
    logging.info("Rebalance-frequency smoke test (daily vs weekly)")
    logging.info("Config: equity_americas standardized surprise fixed elastic_net")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()
    theme_groupings_df = load_theme_to_subnarrative_mapping(PARAMS)
    subnarratives_to_include = load_subnarratives_to_include(PARAMS)

    asset_class, region = 'equity', 'americas'
    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    preprocessed_dir = PARAMS['data_preprocessed_dir']

    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                               PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'],
                               f"gdelt_weighted_{asset_class}_{region}.csv")
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 PARAMS['trading_subdir'],
                                 f"{asset_class}_fut_returns_{region}.csv")
    holidays_path = os.path.join(base_dir, data_dir, PARAMS['data_raw_dir'],
                                  PARAMS['holidays_subdir'],
                                  f"{asset_class}_fut_holidays.csv")

    logging.info(f"Loading data for {asset_class} {region}")
    gdelt_df = hlp.load_gdelt_data(gdelt_path)
    rets_df = hlp.load_returns_data(returns_path)
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

    vol_min_periods = max(63 // 2, 20)
    vol_df = rets_df.rolling(window=63, min_periods=vol_min_periods).std().shift(1)

    logging.info("Preparing panel data (feature_type=standardized, signal=surprise)")
    panel_df = prepare_panel_data(
        gdelt_df, rets_df,
        theme_groupings_df=theme_groupings_df,
        subnarratives_to_include=subnarratives_to_include,
        feature_type='standardized',
        add_momentum=False, add_surprise=True, add_cross_sectional=False,
    )
    X_cols = [c for c in panel_df.columns if c != 'Return']
    logging.info(f"Panel shape: {panel_df.shape}, n_features: {len(X_cols)}")

    results = {}
    for rebalance_freq in [5, 1]:
        label = 'weekly' if rebalance_freq == 5 else 'daily'
        logging.info("=" * 60)
        logging.info(f"Running config with rebalance_frequency={rebalance_freq} ({label})")
        logging.info("=" * 60)
        t0 = time.time()
        portfolio_rets, coef_history = run_panel_regression_backtest(
            panel_df, X_cols, panel_type='fixed', reg_method='elastic_net',
            burn_in_days=1260, retrain_freq=63,
            vol_window=63, transaction_cost_bps=3.0,
            is_holiday_df=is_holiday_df, vol_df=vol_df,
            rebalance_frequency=rebalance_freq,
            returns_calendar=rets_df.index, rets_df=rets_df,
        )
        elapsed_min = (time.time() - t0) / 60
        net_metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())

        # Also compute gross metrics (TC=0) so we can attribute the delta.
        portfolio_rets_gross, _ = run_panel_regression_backtest(
            panel_df, X_cols, panel_type='fixed', reg_method='elastic_net',
            burn_in_days=1260, retrain_freq=63,
            vol_window=63, transaction_cost_bps=0.0,
            is_holiday_df=is_holiday_df, vol_df=vol_df,
            rebalance_frequency=rebalance_freq,
            returns_calendar=rets_df.index, rets_df=rets_df,
        )
        gross_metrics = pm.get_portfolio_metrics(portfolio_rets_gross.dropna())
        tc_drag_ann = (gross_metrics['exp_return_ann %'] - net_metrics['exp_return_ann %'])

        results[label] = {
            'net_sharpe': net_metrics['sharpe'],
            'gross_sharpe': gross_metrics['sharpe'],
            'net_ann_return_%': net_metrics['exp_return_ann %'],
            'gross_ann_return_%': gross_metrics['exp_return_ann %'],
            'vol_ann_%': net_metrics['vol_ann %'],
            'MDD': net_metrics['MDD'],
            'tc_drag_ann_%': tc_drag_ann,
            'elapsed_min': elapsed_min,
        }
        logging.info(f"[{label}] net Sharpe={net_metrics['sharpe']:.4f}, "
                     f"gross Sharpe={gross_metrics['sharpe']:.4f}, "
                     f"TC drag={tc_drag_ann:.3f}%/yr, elapsed={elapsed_min:.1f} min")

    logging.info("=" * 60)
    logging.info("SMOKE-TEST SUMMARY")
    logging.info("=" * 60)
    summary_df = pd.DataFrame(results).T
    logging.info("\n" + summary_df.round(4).to_string())
    print("\n" + summary_df.round(4).to_string())

    delta_sharpe = results['daily']['net_sharpe'] - results['weekly']['net_sharpe']
    delta_tc = results['daily']['tc_drag_ann_%'] - results['weekly']['tc_drag_ann_%']
    verdict = "DAILY WINS" if delta_sharpe > 0 else "WEEKLY WINS"
    logging.info(f"\nΔSharpe (daily − weekly) = {delta_sharpe:+.4f}  → {verdict}")
    logging.info(f"ΔTC drag (daily − weekly) = {delta_tc:+.3f}%/yr")
    print(f"\nΔSharpe (daily − weekly) = {delta_sharpe:+.4f}  → {verdict}")
    print(f"ΔTC drag (daily − weekly) = {delta_tc:+.3f}%/yr")


if __name__ == '__main__':
    t_all = time.time()
    main()
    logging.info(f"Total elapsed: {(time.time() - t_all) / 60:.1f} min")
