"""Compute metrics at arbitrary transaction-cost levels from saved gross/change parquets.

The pooled and individual runners now save per-portfolio gross-return and
position-change series alongside the primary net-returns parquet. This script
reads those two parquets and recomputes Sharpe / mean / vol / max-drawdown at
any requested transaction-cost rate, without having to rerun the sweep.

Net returns at cost ``tc_bps`` are:

    net_t = gross_t - (tc_bps / 10000) * change_t

Run:
    uv run python pysrc/tc_sensitivity.py --mode pooled --tc-bps 1 2 3 5
    uv run python pysrc/tc_sensitivity.py --mode individual --tc-bps 1 2 3 5
"""
import argparse
import glob
import logging
import os
import re
import sys
import time
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp


POOLED_RE = re.compile(
    r'^pooled_(?P<asset>equity|bond)_(?P<family>penalized|gbt|rf)_(?P<ft>raw|vol_scaled|standardized)_'
    r'(?P<combo>baseline|momentum|surprise|cross_sectional|all_features)_(?P<h>\d+)_?(?P<extra>.*?)_(?P<region>americas|europe|apac|global)_(?P<pm>directional|cross_sectional)_gross\.parquet$'
)
INDIV_RE = re.compile(
    r'^individual_(?P<asset>equity|bond)_(?P<family>penalized|gbt|rf)_(?P<ft>raw|vol_scaled|standardized)_'
    r'(?P<combo>baseline|momentum|surprise|cross_sectional|all_features)_(?P<h>\d+)_?(?P<reg_method>lasso|relaxed_lasso|elastic_net|)?_?(?P<pm>directional|cross_sectional)_gross\.parquet$'
)


def _metrics(net: pd.Series) -> dict:
    s = net.dropna()
    if len(s) < 20:
        return {'sharpe': float('nan'), 'ann_ret': float('nan'), 'ann_vol': float('nan'),
                'max_drawdown': float('nan'), 'n_days': int(len(s))}
    mu, sigma = float(s.mean()), float(s.std())
    sharpe = np.sqrt(252) * mu / sigma if sigma > 0 else float('nan')
    equity = (1.0 + s).cumprod()
    dd = (equity / equity.cummax() - 1.0).min()
    return {
        'sharpe': sharpe,
        'ann_ret': 252 * mu,
        'ann_vol': np.sqrt(252) * sigma,
        'max_drawdown': float(dd),
        'n_days': int(len(s)),
    }


def tc_sensitivity_sweep(returns_dir: str, mode: str, tc_bps_list: List[float],
                          output_csv: str) -> pd.DataFrame:
    """Scan returns_dir for *_gross.parquet, compute metrics at each tc_bps."""
    gross_files = sorted(glob.glob(os.path.join(returns_dir, f'{mode}_*_gross.parquet')))
    logging.info(f"Found {len(gross_files)} gross-return files for mode={mode}")
    rows = []
    for gf in gross_files:
        cf = gf.replace('_gross.parquet', '_change.parquet')
        if not os.path.exists(cf):
            logging.warning(f"Skip (no change file): {gf}")
            continue
        try:
            gross_df = pd.read_parquet(gf)
            change_df = pd.read_parquet(cf)
        except Exception as e:
            logging.warning(f"Skip {gf}: {e}")
            continue
        tag = os.path.basename(gf).replace('_gross.parquet', '')
        for region in gross_df.columns:
            if region not in change_df.columns:
                continue
            gross = gross_df[region].astype(float)
            change = change_df[region].astype(float)
            for tc_bps in tc_bps_list:
                net = gross - (tc_bps / 10000.0) * change
                m = _metrics(net)
                rows.append({'tag': tag, 'region': region, 'tc_bps': tc_bps, **m})
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    logging.info(f"Wrote {output_csv}  ({len(df)} rows across {df.tag.nunique()} tags)")
    return df


def main():
    p = argparse.ArgumentParser(description="Post-hoc transaction-cost sensitivity")
    p.add_argument('--mode', choices=['pooled', 'individual'], required=True)
    p.add_argument('--returns-dir', default=None,
                   help="Default: data/processed/{mode}_models/returns")
    p.add_argument('--output-dir', default=None,
                   help="Default: data/processed/{mode}_models")
    p.add_argument('--tc-bps', nargs='+', type=float, default=[1.0, 2.0, 3.0, 5.0])
    args = p.parse_args()

    hlp.setup_logging(f'tc_sensitivity_{args.mode}.log')
    t0 = time.time()
    returns_dir = args.returns_dir or f'data/processed/{args.mode}_models/returns'
    output_dir = args.output_dir or f'data/processed/{args.mode}_models'
    out = os.path.join(output_dir, f'tc_sensitivity_{args.mode}.csv')
    tc_sensitivity_sweep(returns_dir, args.mode, args.tc_bps, out)

    # Print the max Sharpe at each TC level
    df = pd.read_csv(out)
    logging.info("Max Sharpe at each TC level:")
    for tc, grp in df.groupby('tc_bps'):
        best = grp.loc[grp.sharpe.idxmax()]
        logging.info(f"  tc={tc:.1f} bps: max Sharpe {best.sharpe:.3f} (tag={best.tag} region={best.region})")
    hlp.print_completed_time(t0)


if __name__ == '__main__':
    main()
