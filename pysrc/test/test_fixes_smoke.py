"""End-to-end smoke tests on a single asset/region combo for each pipeline."""
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
pysrc_dir = os.path.dirname(script_dir)
project_root = os.path.dirname(pysrc_dir)
sys.path.insert(0, pysrc_dir)
os.chdir(project_root)

import numpy as np
import logging
import time

import helpers as hlp
import run_event_study as es
import run_crosssectional_ranking as cs
import run_panel_logistic_regression as plr
import portfolio_metrics as pm


def smoke_event_study():
    print("=== EVENT STUDY ===")
    PARAMS = hlp.get_params()
    asset_class, region = 'bond', 'americas'
    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    preprocessed_dir = PARAMS['data_preprocessed_dir']
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              PARAMS['gdelt_subdir'], 'snapped_per_country',
                              f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv")
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 PARAMS['trading_subdir'],
                                 f"{asset_class}_fut_returns_{region}.csv")
    holidays_path = os.path.join(base_dir, data_dir, PARAMS['data_raw_dir'],
                                  PARAMS['holidays_subdir'],
                                  f"{asset_class}_fut_holidays.csv")

    gdelt_df = es.load_gdelt_data(gdelt_path)
    rets_df = es.load_returns_data(returns_path)
    is_holiday_df = es.load_holidays_data(holidays_path)

    features_df = es.compute_features_for_agg_theme(gdelt_df)
    features_df = es.add_standardized_features(features_df, group_cols=['Country'])

    z_scores_df = features_df['polarity_window63'].unstack('Country')
    z_scores_df = -z_scores_df  # bad-news direction

    common = [c for c in rets_df.columns if c in z_scores_df.columns]
    z_scores_df = z_scores_df[common]
    rets_subset = rets_df[common]

    portfolio_rets, hd_history, _ = es.run_event_study_backtest(
        z_scores_df, rets_subset, threshold=2.0, strategy='long',
        is_holiday_df=is_holiday_df, burn_in_days=756, retrain_freq=63,
    )
    metrics = pm.get_portfolio_metrics(portfolio_rets.dropna()) if len(portfolio_rets.dropna()) > 0 else None
    print(f"event_study {asset_class}/{region}: trades={int((portfolio_rets != 0).sum())}, "
          f"sharpe={(metrics.get('sharpe', np.nan) if metrics is not None else np.nan):.3f}")
    print(f"  optimal hd over {len(hd_history)} periods: {hd_history['holding_days'].tolist()[:5]}...")
    print("PASS")


def smoke_crosssectional():
    print("\n=== CROSS-SECTIONAL RANKING ===")
    PARAMS = hlp.get_params()
    asset_class, region = 'bond', 'americas'
    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    preprocessed_dir = PARAMS['data_preprocessed_dir']
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'],
                              f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv")
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 PARAMS['trading_subdir'],
                                 f"{asset_class}_fut_returns_{region}.csv")

    gdelt_df = cs.load_gdelt_data(gdelt_path)
    rets_df = cs.load_returns_data(returns_path)

    features_df = cs.compute_features_for_agg_theme(gdelt_df)
    features_df = cs.add_feature_variants(features_df, group_cols=['Country'])

    feat_df = features_df['polarity_z63'].unstack('Country')
    common = [c for c in rets_df.columns if c in feat_df.columns]
    feat_df = feat_df[common]
    rets_subset = rets_df[common]

    portfolio_rets, direction_history, info = cs.run_crosssectional_backtest(
        feat_df, rets_subset, burn_in_days=756, retrain_freq=63, vol_window=63, transaction_cost_bps=3.0
    )
    metrics = pm.get_portfolio_metrics(portfolio_rets.dropna()) if len(portfolio_rets.dropna()) > 0 else None
    sharpe = metrics.get('sharpe', np.nan) if metrics is not None else np.nan
    pct_long = info.get('pct_long_highest_periods')
    pct_long_str = f"{pct_long:.0%}" if pct_long is not None else "N/A"
    print(f"crossec {asset_class}/{region}: trades={int((portfolio_rets != 0).sum())}, "
          f"sharpe={sharpe:.3f}, oos_periods={len(direction_history)}, "
          f"pct_long_highest={pct_long_str}")
    print("PASS")


def smoke_panel_logistic():
    print("\n=== PANEL LOGISTIC ===")
    PARAMS = hlp.get_params()
    theme_groupings_df = plr.load_theme_to_subnarrative_mapping(PARAMS)
    subnarratives = plr.load_subnarratives_to_include(PARAMS)
    asset_class, region = 'bond', 'americas'
    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    preprocessed_dir = PARAMS['data_preprocessed_dir']
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              PARAMS['gdelt_subdir'], PARAMS['gdelt_snapped_subdir'],
                              f"gdelt_weighted_{asset_class}_{region}.csv")
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 PARAMS['trading_subdir'],
                                 f"{asset_class}_fut_returns_{region}.csv")

    gdelt_df = plr.load_gdelt_theme_data(gdelt_path)
    rets_df = plr.load_returns_data(returns_path)
    vol_df = plr.compute_rolling_volatility(rets_df, window=63)

    panel_df = plr.prepare_panel_data(
        gdelt_df, rets_df, theme_groupings_df=theme_groupings_df,
        subnarratives_to_include=subnarratives, feature_type='raw',
    )
    X_cols = [c for c in panel_df.columns if c not in ('Return', 'Direction')]

    rets_mundlak, _ = plr.run_logistic_regression_backtest(
        panel_df, X_cols, vol_df, 'mundlak', 'l2',
        burn_in_days=756, retrain_freq=63
    )

    if len(rets_mundlak) > 0:
        m = pm.get_portfolio_metrics(rets_mundlak.dropna()) if len(rets_mundlak.dropna()) > 0 else None
        sharpe = m.get('sharpe', np.nan) if m is not None else np.nan
        print(f"logistic {asset_class}/{region}: sharpe={sharpe:.3f}, n_returns={len(rets_mundlak.dropna())}")
    print("PASS")


if __name__ == '__main__':
    t0 = time.time()
    logging.basicConfig(level=logging.WARNING)
    smoke_event_study()
    smoke_crosssectional()
    smoke_panel_logistic()
    print(f"\ntotal smoke time: {(time.time() - t0)/60:.1f} min")
