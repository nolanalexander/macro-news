"""
Test improvement #1: Composite theme signal vs aggregate signal.

Runs both approaches on equity_europe (N=11) and equity_apac (N=10) —
the two regional equity cross-sections with enough countries to differentiate.
Reports OOS Sharpe for agg_z63, agg_z252, composite_z63, composite_z252.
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


def test_composite_vs_agg() -> None:
    """Compare composite theme signal against aggregate signal."""
    start_time = time.time()
    hlp.setup_logging('test_composite_signal.log')

    logging.info("Test: Composite theme signal vs aggregate signal")
    logging.info("=" * 60)

    PARAMS = hlp.get_params()
    theme_groupings_df, _ = csr.load_subnarrative_mappings(PARAMS)

    test_configs = [
        ('equity', 'europe'),
        ('equity', 'apac'),
        ('equity', 'global'),
        ('bond', 'europe'),
    ]

    rows = []

    for asset_class, region in test_configs:
        logging.info(f"\n{'='*50}")
        logging.info(f"{asset_class} {region}")
        logging.info(f"{'='*50}")

        try:
            agg_results = csr.run_full_crosssectional_ranking(
                asset_class, region, PARAMS, use_theme_data=False
            )
            for feat, result in agg_results.items():
                if 'error' not in result:
                    sharpe = result['metrics'].get('sharpe', np.nan)
                    logging.info(f"  agg   | {feat}: Sharpe={sharpe:.3f}")
                    rows.append({'asset_class': asset_class, 'region': region,
                                 'signal': 'agg', 'feature': feat, 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"Aggregate error: {e}")

        try:
            comp_results = csr.run_composite_crosssectional_ranking(
                asset_class, region, PARAMS, theme_groupings_df
            )
            for feat, result in comp_results.items():
                if 'error' not in result:
                    sharpe = result['metrics'].get('sharpe', np.nan)
                    logging.info(f"  comp  | {feat}: Sharpe={sharpe:.3f}")
                    rows.append({'asset_class': asset_class, 'region': region,
                                 'signal': 'composite', 'feature': feat, 'sharpe': sharpe})
        except Exception as e:
            logging.error(f"Composite error: {e}")
            import traceback
            logging.error(traceback.format_exc())

    results_df = pd.DataFrame(rows)
    logging.info("\n\n=== SUMMARY ===")
    pivot = results_df.pivot_table(
        index=['asset_class', 'region', 'feature'],
        columns='signal',
        values='sharpe'
    )
    if 'composite' in pivot.columns and 'agg' in pivot.columns:
        pivot['improvement'] = pivot['composite'] - pivot['agg']
    logging.info(f"\n{pivot.round(3).to_string()}")

    out_path = os.path.join('data', 'processed', 'crosssectional_ranking',
                            'test_composite_vs_agg.csv')
    results_df.to_csv(out_path, index=False)
    logging.info(f"\nSaved to {out_path}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    test_composite_vs_agg()
