"""
Test three panel regression improvements on equity_europe (h=5) and
equity_americas (h=1) — the two regions with positive baseline Sharpe.

Improvement 1 — Cross-sectional target demeaning:
    Subtract the cross-sectional mean return for each date from the target.

Improvement 2 — Concentrated equal-weighted portfolios:
    Replace signal-weighted quartile positions with equal-weighted quintile
    or decile positions, mirroring the construction used in cross-sectional ranking.

Improvement 3 — Ensemble with cross-sectional signal:
    Average daily returns of the best panel config and the cross-sectional
    polarity_z63 strategy with equal weight, then report the combined Sharpe
    and the correlation between the two return series.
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
import run_panel_regression as rpr
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def _load_region_data(asset_class: str, region: str, params: dict):
    """Load GDELT, returns, holidays, vol, theme mappings for one region."""
    base = params['base_dir']
    data = params['data_dir']
    pre  = params['data_preprocessed_dir']
    raw  = params['data_raw_dir']

    gdelt_path = os.path.join(base, data, pre, params['gdelt_subdir'],
                              params['gdelt_snapped_subdir'],
                              f"gdelt_weighted_{asset_class}_{region}.csv")
    rets_path = os.path.join(base, data, pre, params['trading_subdir'],
                              f"{asset_class}_fut_returns_{region}.csv")
    holidays_path = os.path.join(base, data, raw, params['holidays_subdir'],
                                  f"{asset_class}_fut_holidays.csv")

    gdelt_df    = hlp.load_gdelt_data(gdelt_path)
    rets_df     = hlp.load_returns_data(rets_path)
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

    vol_min     = max(63 // 2, 20)
    vol_df      = rets_df.rolling(window=63, min_periods=vol_min).std().shift(1)

    theme_groupings_df = rpr.load_theme_to_subnarrative_mapping(params)
    subnarratives      = rpr.load_subnarratives_to_include(params)

    return gdelt_df, rets_df, is_holiday_df, vol_df, theme_groupings_df, subnarratives


def _run_panel(panel_df, rets_df, is_holiday_df, vol_df,
               forecast_horizon, panel_type, reg_method,
               portfolio_type='quartile'):
    """Run panel backtest and return Sharpe, vol, return."""
    X_cols = [c for c in panel_df.columns if c != 'Return']
    portfolio_rets, _ = rpr.run_panel_regression_backtest(
        panel_df, X_cols, panel_type, reg_method,
        burn_in_days=1260, retrain_freq=63,
        vol_window=63, transaction_cost_bps=3.0,
        is_holiday_df=is_holiday_df, vol_df=vol_df,
        rebalance_frequency=forecast_horizon,
        returns_calendar=rets_df.index,
        rets_df=rets_df,
        forecast_horizon=forecast_horizon,
        portfolio_type=portfolio_type,
    )
    valid = portfolio_rets.dropna()
    if len(valid) == 0:
        return np.nan, np.nan, np.nan, portfolio_rets
    m = pm.get_portfolio_metrics(valid)
    return m.get('sharpe', np.nan), m.get('vol_ann', np.nan), m.get('exp_return_ann', np.nan), portfolio_rets


def _load_agg_gdelt(asset_class: str, region: str, params: dict) -> pd.DataFrame:
    """Load the aggregated (one row per date/country) GDELT file for cross-sectional use."""
    base = params['base_dir']
    data = params['data_dir']
    pre  = params['data_preprocessed_dir']
    path = os.path.join(base, data, pre, params['gdelt_subdir'],
                        params['gdelt_snapped_subdir'],
                        f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv")
    return hlp.load_gdelt_data(path)


def _run_crosssectional(gdelt_agg_df, rets_df, is_holiday_df, forecast_horizon,
                         portfolio_type='quintile'):
    """Run cross-sectional polarity_z63 backtest and return Sharpe, returns series."""
    features_df = csr.compute_features_for_agg_theme(gdelt_agg_df)
    features_df = csr.add_feature_variants(features_df, group_cols=['Country'])
    countries   = rets_df.columns.tolist()

    feat_df = features_df['polarity_z63'].unstack('Country')
    feat_df.index = pd.to_datetime(
        feat_df.index.get_level_values(0)
        if hasattr(feat_df.index, 'get_level_values')
        else feat_df.index
    )
    common = [c for c in countries if c in feat_df.columns]
    portfolio_rets, _, _ = csr.run_crosssectional_backtest(
        feat_df[common], rets_df[common],
        burn_in_days=756, retrain_freq=63, vol_window=63,
        transaction_cost_bps=3.0,
        is_holiday_df=is_holiday_df,
        portfolio_type=portfolio_type,
        rebalance_frequency=forecast_horizon,
    )
    valid = portfolio_rets.dropna()
    if len(valid) == 0:
        return np.nan, portfolio_rets
    m = pm.get_portfolio_metrics(valid)
    return m.get('sharpe', np.nan), portfolio_rets


def test_panel_improvements() -> None:
    start_time = time.time()
    hlp.setup_logging('test_panel_improvements.log')

    logging.info("Test: Panel regression improvements")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()

    configs = [
        ('equity', 'europe', 5, 'standardized', 'baseline', 'fixed',  'relaxed_lasso', 'quintile'),
        ('equity', 'americas', 1, 'raw',         'baseline', 'random', 'lasso',         'quintile'),
    ]

    rows = []

    for asset_class, region, h, feat_type, combo, ptype, reg, cs_port in configs:
        logging.info(f"\n{'='*55}")
        logging.info(f"{asset_class} {region} h={h} | base: {feat_type}/{combo}/{ptype}/{reg}")
        logging.info(f"{'='*55}")

        try:
            (gdelt_df, rets_df, is_holiday_df, vol_df,
             theme_groupings_df, subnarratives) = _load_region_data(asset_class, region, PARAMS)
            gdelt_agg_df = _load_agg_gdelt(asset_class, region, PARAMS)
        except Exception as e:
            logging.error(f"Data load error: {e}")
            continue

        combo_kwargs = {
            'baseline':         {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': False},
            'surprise':         {'add_momentum': False, 'add_surprise': True,  'add_cross_sectional': False},
            'cross_sectional':  {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': True},
        }[combo]

        # ── Baseline ──────────────────────────────────────────────────────────
        try:
            panel_base = rpr.prepare_panel_data(
                gdelt_df, rets_df, theme_groupings_df, subnarratives,
                feature_type=feat_type, forecast_horizon=h,
                demean_target=False, **combo_kwargs
            )
            sharpe, vol, ret, rets_base = _run_panel(
                panel_base, rets_df, is_holiday_df, vol_df, h, ptype, reg, 'quartile'
            )
            logging.info(f"  baseline (quartile, no demean):  Sharpe={sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': 'baseline', 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"  baseline error: {e}")
            import traceback; logging.error(traceback.format_exc())
            rets_base = pd.Series(dtype=float)

        # ── Improvement 1: demean target ──────────────────────────────────────
        try:
            panel_dm = rpr.prepare_panel_data(
                gdelt_df, rets_df, theme_groupings_df, subnarratives,
                feature_type=feat_type, forecast_horizon=h,
                demean_target=True, **combo_kwargs
            )
            sharpe, vol, ret, _ = _run_panel(
                panel_dm, rets_df, is_holiday_df, vol_df, h, ptype, reg, 'quartile'
            )
            logging.info(f"  demean target (quartile):        Sharpe={sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': 'demean_target', 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"  demean_target error: {e}")
            import traceback; logging.error(traceback.format_exc())

        # ── Improvement 2a: quintile concentration ────────────────────────────
        try:
            sharpe, vol, ret, _ = _run_panel(
                panel_base, rets_df, is_holiday_df, vol_df, h, ptype, reg, 'quintile'
            )
            logging.info(f"  quintile (no demean):            Sharpe={sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': 'quintile', 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"  quintile error: {e}")
            import traceback; logging.error(traceback.format_exc())

        # ── Improvement 2b: decile concentration ─────────────────────────────
        try:
            sharpe, vol, ret, _ = _run_panel(
                panel_base, rets_df, is_holiday_df, vol_df, h, ptype, reg, 'decile'
            )
            logging.info(f"  decile (no demean):              Sharpe={sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': 'decile', 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"  decile error: {e}")
            import traceback; logging.error(traceback.format_exc())

        # ── Improvement 1+2: demean + quintile ───────────────────────────────
        try:
            sharpe, vol, ret, _ = _run_panel(
                panel_dm, rets_df, is_holiday_df, vol_df, h, ptype, reg, 'quintile'
            )
            logging.info(f"  demean + quintile:               Sharpe={sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': 'demean+quintile', 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"  demean+quintile error: {e}")
            import traceback; logging.error(traceback.format_exc())

        # ── Improvement 3: ensemble with cross-sectional ──────────────────────
        try:
            cs_sharpe, rets_cs = _run_crosssectional(
                gdelt_agg_df, rets_df, is_holiday_df, h, cs_port
            )
            logging.info(f"  cross-sectional ({cs_port}, standalone): Sharpe={cs_sharpe:.3f}")
            rows.append({'region': f'{asset_class}_{region}', 'h': h,
                         'improvement': f'cs_standalone_{cs_port}', 'sharpe': cs_sharpe})

            if len(rets_base.dropna()) > 0 and len(rets_cs.dropna()) > 0:
                aligned = pd.concat([rets_base.rename('panel'), rets_cs.rename('cs')],
                                     axis=1).dropna()
                if len(aligned) > 0:
                    corr = aligned['panel'].corr(aligned['cs'])
                    combined = 0.5 * aligned['panel'] + 0.5 * aligned['cs']
                    m_ens = pm.get_portfolio_metrics(combined)
                    sharpe_ens = m_ens.get('sharpe', np.nan)
                    logging.info(f"  ensemble (panel+cs, corr={corr:.3f}): Sharpe={sharpe_ens:.3f}")
                    rows.append({'region': f'{asset_class}_{region}', 'h': h,
                                 'improvement': 'ensemble_panel_cs', 'sharpe': sharpe_ens,
                                 'corr_panel_cs': corr})
        except Exception as e:
            logging.error(f"  ensemble error: {e}")
            import traceback; logging.error(traceback.format_exc())

    results_df = pd.DataFrame(rows)
    out_path = os.path.join('data', 'processed', 'panel_regression',
                            'test_panel_improvements.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")

    logging.info("\n\n=== SUMMARY ===")
    pivot = results_df.pivot_table(
        index='improvement', columns='region', values='sharpe', aggfunc='first'
    )
    logging.info(f"\n{pivot.round(3).to_string()}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_panel_improvements()
