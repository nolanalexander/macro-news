"""
One-off backfill: reconstruct raw ±1/0 daily positions for every existing
event study configuration and save them under

  data/processed/event_study/{asset}_{region}/positions/positions_{key}_{asset}_{region}.csv

Reuses saved holding_days_*.csv so no re-optimization runs; the state machine
is replayed via run_event_study_backtest in update mode.

Also derives a per-year %-days-in-position summary and writes

  data/processed/event_study/{asset}_{region}/positions_summary_{asset}_{region}.csv

Usage:
  uv run python pysrc/backfill_position_days.py [--n_cores 8]
"""
import argparse
import itertools
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

import helpers as hlp
import run_event_study as res

PARAMS = hlp.get_params()


def summarize_positions_by_year(positions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-year fraction of trading days with at least one active
    country position.

    Args:
        positions_df: Raw ±1/0 positions indexed by date with country columns.

    Returns:
        DataFrame with columns year, days_in_position, trading_days,
        pct_days_in_position.
    """
    if positions_df is None or positions_df.empty:
        return pd.DataFrame(columns=['year', 'days_in_position', 'trading_days',
                                      'pct_days_in_position'])
    any_active_srs = (positions_df.fillna(0) != 0).any(axis=1).astype(int)
    year_srs = pd.Series(pd.to_datetime(any_active_srs.index).year,
                          index=any_active_srs.index, name='year')
    grouped = any_active_srs.groupby(year_srs)
    out_df = pd.DataFrame({
        'days_in_position': grouped.sum().astype(int),
        'trading_days': grouped.size().astype(int),
    })
    out_df['pct_days_in_position'] = (100 * out_df['days_in_position']
                                       / out_df['trading_days']).round(2)
    out_df = out_df.reset_index()
    out_df['year'] = out_df['year'].astype(int)
    return out_df


def backfill_one_combo(asset_class: str, region: str,
                        theme_groupings_df: pd.DataFrame,
                        subnarratives_to_include: List[str],
                        output_base: str, log_dir: str,
                        worker_log: bool = True
                        ) -> List[Dict]:
    """
    Backfill positions for one (asset_class, region) combo across all
    subnarratives and the aggregate theme. Writes per-config positions CSVs
    and returns a list of per-(theme, config, year) summary rows.
    """
    if worker_log:
        log_filename = f"backfill_position_days_{asset_class}_{region}.log"
        hlp.setup_logging(log_filename, log_dir=log_dir)
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)

    logging.info(f"=== Backfilling {asset_class} {region} ===")

    output_dir = os.path.join(output_base, f"{asset_class}_{region}")
    if not os.path.isdir(output_dir):
        logging.warning(f"No existing output_dir at {output_dir}; skipping")
        return []

    summary_rows_list = []

    try:
        agg_results = res.run_full_event_study(
            asset_class, region, PARAMS, use_theme_data=False,
            output_dir=output_dir, force_rerun=False,
        )
        res.save_event_study_results(agg_results, asset_class, region, output_dir,
                                      theme=None)

        for key, result in agg_results.items():
            if 'error' in result or 'positions_df' not in result:
                continue
            year_df = summarize_positions_by_year(result['positions_df'])
            config = res.parse_config_to_dict(key)
            for _, row in year_df.iterrows():
                summary_rows_list.append({
                    'asset': asset_class, 'region': region, 'theme': 'agg',
                    **config, **row.to_dict(),
                })
    except Exception as e:
        logging.error(f"Error backfilling aggregate for {asset_class} {region}: {e}")
        logging.error(traceback.format_exc())

    for subnarrative in subnarratives_to_include:
        try:
            safe_sub = subnarrative.replace(' ', '_').replace('/', '_')
            logging.info(f"--- Subnarrative: {subnarrative} ---")
            sub_results = res.run_subnarrative_event_study(
                asset_class, region, PARAMS, subnarrative, theme_groupings_df,
                output_dir=output_dir, force_rerun=False,
            )
            if not sub_results:
                continue

            res.save_event_study_results(sub_results, asset_class, region,
                                          output_dir, theme=safe_sub)

            for key, result in sub_results.items():
                if 'error' in result or 'positions_df' not in result:
                    continue
                year_df = summarize_positions_by_year(result['positions_df'])
                config = res.parse_config_to_dict(key)
                for _, row in year_df.iterrows():
                    summary_rows_list.append({
                        'asset': asset_class, 'region': region, 'theme': safe_sub,
                        **config, **row.to_dict(),
                    })
        except Exception as e:
            logging.error(f"Error backfilling {subnarrative} for {asset_class} {region}: {e}")
            logging.error(traceback.format_exc())

    if summary_rows_list:
        summary_df = pd.DataFrame(summary_rows_list)
        summary_file = os.path.join(
            output_dir, f"positions_summary_{asset_class}_{region}.csv"
        )
        summary_df.to_csv(summary_file, index=False)
        logging.info(f"Saved position-days summary to {summary_file} "
                      f"({len(summary_df)} rows)")
        logging.info(f"summary_df tail:\n{summary_df.tail()}")

    return summary_rows_list


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions', nargs='+',
                         default=['americas', 'europe', 'apac', 'global'])
    parser.add_argument('--n_cores', type=int, default=res.DEFAULT_N_CORES)
    return parser.parse_args()


def main():
    """Run the backfill for every (asset, region) combo."""
    start_time = time.time()
    hlp.setup_logging('backfill_position_days.log')
    args = parse_args()
    regions = args.regions
    n_cores = max(1, int(args.n_cores))

    logging.info("Starting position-days backfill")
    logging.info(f"Regions: {regions}")
    logging.info(f"Worker processes: {n_cores}")

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'event_study')
    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])
    hlp.mkdir(log_dir)

    theme_groupings_df, subnarratives_df = res.load_subnarrative_mappings(PARAMS)
    subnarratives_to_include = subnarratives_df['Subnarrative'].unique().tolist()

    asset_classes = ['bond', 'equity']
    combos_list = list(itertools.product(asset_classes, regions))
    effective_n_cores = min(n_cores, len(combos_list))

    all_summary_rows_list = []

    if effective_n_cores <= 1:
        for asset_class, region in tqdm(combos_list, desc="Backfilling"):
            rows = backfill_one_combo(
                asset_class, region, theme_groupings_df,
                subnarratives_to_include, output_base, log_dir,
                worker_log=False,
            )
            all_summary_rows_list.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=effective_n_cores) as executor:
            future_to_combo_dict = {
                executor.submit(
                    backfill_one_combo, asset_class, region, theme_groupings_df,
                    subnarratives_to_include, output_base, log_dir, True,
                ): (asset_class, region)
                for asset_class, region in combos_list
            }
            for future in tqdm(as_completed(future_to_combo_dict),
                                total=len(future_to_combo_dict),
                                desc="Backfilling"):
                asset_class, region = future_to_combo_dict[future]
                try:
                    all_summary_rows_list.extend(future.result())
                    logging.info(f"Completed {asset_class} {region}")
                except Exception as e:
                    logging.error(f"Worker failed for {asset_class} {region}: {e}")
                    logging.error(traceback.format_exc())

    if all_summary_rows_list:
        combined_df = pd.DataFrame(all_summary_rows_list)
        combined_file = os.path.join(output_base, 'positions_summary_all.csv')
        combined_df.to_csv(combined_file, index=False)
        logging.info(f"Saved combined position-days summary to {combined_file} "
                      f"({len(combined_df)} rows)")
        logging.info(f"Combined summary tail:\n{combined_df.tail()}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
