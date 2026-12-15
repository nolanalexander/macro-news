"""
Two improvements for the cross-sectional ranking model:

Part A — Dispersion filter sweep for best aggregate configs:
    Test dispersion_percentile in [0, 25, 50, 75] on each region's best
    portfolio_type and forecast_horizon combination.

Part B — Subnarrative-level cross-sectional ranking:
    Run polarity_z63 CS ranking for each individual subnarrative and compare
    the best subnarrative against the aggregate signal.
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
from tqdm import tqdm

import helpers as hlp
import run_crosssectional_ranking as csr
import portfolio_metrics as pm


def _load_agg_data(asset_class: str, region: str, params: dict):
    """Load aggregated GDELT, returns, and holidays for a region."""
    base = params['base_dir']
    data = params['data_dir']
    pre  = params['data_preprocessed_dir']
    raw  = params['data_raw_dir']

    gdelt_path = os.path.join(base, data, pre, params['gdelt_subdir'],
                              params['gdelt_snapped_subdir'],
                              f"gdelt_agg_theme_weighted_{asset_class}_{region}.csv")
    rets_path = os.path.join(base, data, pre, params['trading_subdir'],
                              f"{asset_class}_fut_returns_{region}.csv")
    hol_path  = os.path.join(base, data, raw, params['holidays_subdir'],
                              f"{asset_class}_fut_holidays.csv")

    gdelt_df      = hlp.load_gdelt_data(gdelt_path)
    rets_df       = hlp.load_returns_data(rets_path)
    is_holiday_df = pd.read_csv(hol_path, index_col=0, parse_dates=True).astype(bool)
    return gdelt_df, rets_df, is_holiday_df


def _backtest_agg(gdelt_df, rets_df, is_holiday_df, forecast_horizon,
                  portfolio_type, use_disp, disp_pct):
    """Run aggregate polarity_z63 backtest with given settings."""
    features_df = csr.compute_features_for_agg_theme(gdelt_df)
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
        transaction_cost_bps=3.0, is_holiday_df=is_holiday_df,
        portfolio_type=portfolio_type,
        rebalance_frequency=forecast_horizon,
        use_dispersion_filter=use_disp,
        dispersion_percentile=disp_pct,
    )
    valid = portfolio_rets.dropna()
    if len(valid) == 0:
        return np.nan
    return pm.get_portfolio_metrics(valid).get('sharpe', np.nan)


def test_cs_improvements() -> None:
    start_time = time.time()
    hlp.setup_logging('test_cs_improvements.log')

    logging.info("Test: Cross-sectional ranking improvements")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()
    theme_groupings_df, subnarratives_df = csr.load_subnarrative_mappings(PARAMS)
    subnarratives = subnarratives_df['Subnarrative'].unique().tolist()
    logging.info(f"Subnarratives to test: {subnarratives}")

    # Best configs per region from prior tests
    region_configs = [
        ('equity', 'europe', 5, 'quintile'),
        ('equity', 'apac',   1, 'quintile'),
        ('equity', 'global', 5, 'decile'),
    ]

    rows_disp = []
    rows_sub  = []

    for asset_class, region, h, portfolio_type in region_configs:
        logging.info(f"\n{'='*55}")
        logging.info(f"{asset_class} {region} h={h} portfolio={portfolio_type}")
        logging.info(f"{'='*55}")

        try:
            gdelt_df, rets_df, is_holiday_df = _load_agg_data(asset_class, region, PARAMS)
        except Exception as e:
            logging.error(f"Data load error: {e}")
            continue

        # ── Part A: dispersion filter sweep ───────────────────────────────────
        logging.info("Part A: dispersion filter sweep")
        for disp_pct in [0, 25, 50, 75]:
            use_disp = disp_pct > 0
            try:
                sharpe = _backtest_agg(gdelt_df, rets_df, is_holiday_df,
                                       h, portfolio_type, use_disp, float(disp_pct))
                logging.info(f"  disp_pct={disp_pct:2d}: Sharpe={sharpe:.3f}")
            except Exception as e:
                logging.error(f"  disp_pct={disp_pct} error: {e}")
                sharpe = np.nan
            rows_disp.append({'asset_class': asset_class, 'region': region,
                               'h': h, 'portfolio_type': portfolio_type,
                               'disp_pct': disp_pct, 'sharpe': sharpe})

        # ── Part B: subnarrative sweep ─────────────────────────────────────────
        logging.info("Part B: subnarrative sweep")

        # equity_apac h=1: use dispersion filter at 75 (best known setting)
        sub_use_disp = (region == 'apac' and h == 1)
        sub_disp_pct = 75.0 if sub_use_disp else 0.0

        for subnarrative in tqdm(subnarratives,
                                  desc=f"{asset_class}_{region}_h{h}"):
            try:
                result = csr.run_subnarrative_crosssectional_ranking(
                    asset_class, region, PARAMS, subnarrative, theme_groupings_df,
                    forecast_horizon=h,
                    portfolio_type=portfolio_type,
                    use_dispersion_filter=sub_use_disp,
                    dispersion_percentile=sub_disp_pct,
                )
                sharpe = np.nan
                if result and 'polarity_z63' in result:
                    r = result['polarity_z63']
                    if 'error' not in r:
                        sharpe = r['metrics'].get('sharpe', np.nan)
                logging.info(f"  {subnarrative}: Sharpe={sharpe:.3f}" if not np.isnan(sharpe)
                             else f"  {subnarrative}: Sharpe=nan")
            except Exception as e:
                logging.error(f"  {subnarrative} error: {e}")
                sharpe = np.nan
            rows_sub.append({'asset_class': asset_class, 'region': region,
                              'h': h, 'portfolio_type': portfolio_type,
                              'subnarrative': subnarrative, 'sharpe': sharpe})

    # ── Save and summarise ────────────────────────────────────────────────────
    out_base = os.path.join('data', 'processed', 'crosssectional_ranking')

    disp_df = pd.DataFrame(rows_disp)
    disp_df.to_csv(os.path.join(out_base, 'test_cs_dispersion.csv'), index=False)

    sub_df = pd.DataFrame(rows_sub)
    sub_df.to_csv(os.path.join(out_base, 'test_cs_subnarrative.csv'), index=False)

    logging.info("\n\n=== PART A: Dispersion filter ===")
    pivot_disp = disp_df.pivot_table(
        index='disp_pct',
        columns=['asset_class', 'region'],
        values='sharpe',
        aggfunc='first'
    )
    logging.info(f"\n{pivot_disp.round(3).to_string()}")

    logging.info("\n\n=== PART B: Best subnarrative per region ===")
    best_sub = (sub_df.dropna(subset=['sharpe'])
                .sort_values('sharpe', ascending=False)
                .groupby(['asset_class', 'region'])
                .head(5)
                [['asset_class', 'region', 'subnarrative', 'sharpe']])
    logging.info(f"\n{best_sub.to_string(index=False)}")

    logging.info("\n\n=== PART B: Aggregate baseline vs best subnarrative ===")
    agg_sharpes = disp_df[disp_df['disp_pct'] == 0].set_index(['asset_class', 'region'])['sharpe']
    best_per_region = sub_df.dropna(subset=['sharpe']).groupby(['asset_class', 'region'])['sharpe'].max()
    comparison = pd.DataFrame({'aggregate': agg_sharpes, 'best_subnarrative': best_per_region})
    comparison['improvement'] = comparison['best_subnarrative'] - comparison['aggregate']
    logging.info(f"\n{comparison.round(3).to_string()}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_cs_improvements()
