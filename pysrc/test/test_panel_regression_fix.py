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
import run_panel_regression as pr
import portfolio_metrics as pm


def test_panel_regression_fix():
    """Test the fixed panel regression with subnarratives as features."""
    start_time = time.time()
    hlp.setup_logging('test_panel_regression_fix.log')

    logging.info("Testing Fixed Panel Regression")
    logging.info("=" * 80)

    PARAMS = hlp.get_params()

    theme_groupings_df = pr.load_theme_to_subnarrative_mapping(PARAMS)
    subnarratives_to_include = pr.load_subnarratives_to_include(PARAMS)

    logging.info(f"Loaded {len(theme_groupings_df)} theme-to-subnarrative mappings")
    logging.info(f"Including {len(subnarratives_to_include)} subnarratives")
    logging.info(f"Subnarratives: {subnarratives_to_include}")

    asset_class = 'equity'
    region = 'europe'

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
    gdelt_df = pr.load_gdelt_theme_data(gdelt_path)
    logging.info(f"GDELT data shape: {gdelt_df.shape}")
    logging.info(f"GDELT themes: {gdelt_df['Theme'].nunique()}")

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = pr.load_returns_data(returns_path)
    logging.info(f"Returns data shape: {rets_df.shape}")

    logging.info("\n" + "=" * 80)
    logging.info("Testing prepare_panel_data with subnarratives")
    logging.info("=" * 80)

    for feature_type in ['raw', 'vol_scaled', 'standardized']:
        logging.info(f"\nTesting feature_type={feature_type}")
        try:
            panel_df = pr.prepare_panel_data(
                gdelt_df, rets_df,
                theme_groupings_df=theme_groupings_df,
                subnarratives_to_include=subnarratives_to_include,
                feature_type=feature_type
            )

            X_cols = [c for c in panel_df.columns if c != 'Return']
            logging.info(f"  Panel data shape: {panel_df.shape}")
            logging.info(f"  Number of features: {len(X_cols)}")
            logging.info(f"  Sample features: {X_cols[:5]}")
            logging.info(f"  Non-null values: {panel_df[X_cols].notna().sum().sum()}")
            logging.info(f"  Panel data tail:\n{panel_df.tail()}")

        except Exception as e:
            logging.error(f"Error: {str(e)}")
            import traceback
            logging.error(traceback.format_exc())

    logging.info("\n" + "=" * 80)
    logging.info("Testing full backtest on raw_fixed_lasso")
    logging.info("=" * 80)

    panel_df = pr.prepare_panel_data(
        gdelt_df, rets_df,
        theme_groupings_df=theme_groupings_df,
        subnarratives_to_include=subnarratives_to_include,
        feature_type='raw'
    )
    X_cols = [c for c in panel_df.columns if c != 'Return']

    portfolio_rets, coef_history = pr.run_panel_regression_backtest(
        panel_df, X_cols, 'fixed', 'lasso',
        burn_in_days=756, retrain_freq=63,
        vol_window=63, transaction_cost_bps=3.0
    )

    if len(portfolio_rets.dropna()) > 0:
        metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
        logging.info(f"\nPortfolio metrics:")
        logging.info(f"  Sharpe: {metrics.get('sharpe', np.nan):.3f}")
        logging.info(f"  MDD: {metrics.get('MDD', np.nan):.2f}%")
        logging.info(f"  Annual Return: {metrics.get('exp_return_ann %', np.nan):.2f}%")
    else:
        logging.warning("No valid returns")

    logging.info(f"\nCoefficient history shape: {coef_history.shape}")
    logging.info(f"Coefficient history columns: {coef_history.columns.tolist()}")

    if len(coef_history) > 0:
        logging.info(f"\nAlpha values: {coef_history['alpha'].unique()}")
        logging.info(f"n_nonzero values: {coef_history['n_nonzero'].unique()}")
        logging.info(f"\nCoefficient history sample:\n{coef_history.head()}")

    hlp.print_completed_time(start_time)
    return portfolio_rets, coef_history, metrics


if __name__ == "__main__":
    test_panel_regression_fix()
