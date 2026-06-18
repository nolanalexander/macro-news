"""
Migrate processed data from flat per-theme files to organized subfolders with a combined theme column.

For event_study and crosssectional_ranking: combines per-theme CSV files into single
files with a 'theme' column, organized into metrics/, holding_days/, returns/, etc.

For panel_regression and panel_logistic_regression: copies files into subfolders
(metrics/, coef_history/ or metrics_history/, returns/).

Run this script once. Old files are left in place so the migration can be verified
and retried if needed. After verifying the new structure, old flat files can be
manually deleted.
"""

import os
import glob
import shutil
import logging
import time

import pandas as pd
from tqdm import tqdm

import helpers as hlp

PARAMS = hlp.get_params()


def _get_asset_region_dirs(study_dir: str) -> list:
    """Return sorted list of asset_region subdirectory names (skips non-directories)."""
    return sorted(
        d for d in os.listdir(study_dir)
        if os.path.isdir(os.path.join(study_dir, d)) and '_' in d and d not in ('tests',)
    )


def _combine_and_save(file_theme_list: list, out_file: str, reader_kwargs: dict,
                      theme_position: str = 'first', reset_index: bool = False) -> None:
    """
    Read each (filepath, theme) pair, add 'theme' column, concat, and write.

    Args:
        file_theme_list: List of (filepath, theme_name) tuples.
        out_file: Destination CSV path.
        reader_kwargs: kwargs for pd.read_csv.
        theme_position: 'first' inserts theme as first column.
        reset_index: If True, call reset_index() after reading (for index-based CSVs).
    """
    combined_list = []
    for filepath, theme in file_theme_list:
        df = pd.read_csv(filepath, **reader_kwargs)
        if reset_index:
            df = df.reset_index()
        if theme_position == 'first':
            df.insert(0, 'theme', theme)
        else:
            df['theme'] = theme
        combined_list.append(df)

    if not combined_list:
        return
    combined_df = pd.concat(combined_list, ignore_index=True)
    combined_df.to_csv(out_file, index=False)
    logging.info(f"Wrote {len(combined_list)} themes -> {os.path.basename(out_file)}")


def _group_files_by_config(files: list, sep: str) -> dict:
    """
    Group files by their config prefix, extracting theme from the suffix.

    For a file whose basename (without .csv) looks like:
        {config}{sep}_{theme}
    Returns dict mapping config -> [(filepath, theme), ...].
    """
    config_to_files = {}
    for f in files:
        name_no_ext = os.path.basename(f).replace('.csv', '')
        marker = sep + '_'
        parts = name_no_ext.rsplit(marker, 1)
        if len(parts) != 2:
            logging.warning(f"Skipping unexpected filename: {f}")
            continue
        config, theme = parts
        config_to_files.setdefault(config, []).append((f, theme))
    return config_to_files


def _migrate_returns_combined(config_to_files: dict, out_dir: str,
                               asset: str, region: str) -> None:
    """
    For each config, read all per-theme returns files, combine with 'theme' column,
    and save to out_dir/{config}_{asset}_{region}.csv.
    """
    for config, file_theme_list in config_to_files.items():
        combined_list = []
        for filepath, theme in file_theme_list:
            df = pd.read_csv(filepath, index_col=0)
            df.index.name = 'date'
            df.columns = ['return']
            df['theme'] = theme
            df = df.reset_index()
            combined_list.append(df)
        if combined_list:
            combined_df = pd.concat(combined_list, ignore_index=True)
            out_name = f"{config}_{asset}_{region}.csv"
            combined_df.to_csv(os.path.join(out_dir, out_name), index=False)


def migrate_event_study(base_dir: str) -> None:
    """
    Migrate event_study processed data.

    For each {asset}_{region} subdirectory:
      - Combines per-theme event_study_metrics_*.csv -> metrics/event_study_metrics_{asset}_{region}.csv
      - Combines per-theme holding_days_*.csv       -> holding_days/holding_days_{config}_{asset}_{region}.csv
      - Combines per-theme returns_*.csv             -> returns/returns_{config}_{asset}_{region}.csv
    """
    study_dir = os.path.join(base_dir, PARAMS['data_dir'],
                              PARAMS['data_processed_dir'], 'event_study')
    if not os.path.exists(study_dir):
        logging.warning(f"event_study directory not found: {study_dir}")
        return

    ar_names = _get_asset_region_dirs(study_dir)
    logging.info(f"Migrating event_study: {len(ar_names)} asset/region directories")

    for ar in tqdm(ar_names, desc="event_study"):
        ar_dir = os.path.join(study_dir, ar)
        asset, region = ar.split('_', 1)
        sep = f"_{asset}_{region}"

        metrics_dir = os.path.join(ar_dir, 'metrics')
        hd_dir = os.path.join(ar_dir, 'holding_days')
        returns_dir = os.path.join(ar_dir, 'returns')
        hlp.mkdir(metrics_dir)
        hlp.mkdir(hd_dir)
        hlp.mkdir(returns_dir)

        # --- Metrics ---
        prefix = f"event_study_metrics_{asset}_{region}_"
        metrics_files = glob.glob(os.path.join(ar_dir, f"{prefix}*.csv"))
        file_theme_list = []
        for f in metrics_files:
            theme = os.path.basename(f).replace(prefix, '').replace('.csv', '')
            file_theme_list.append((f, theme))
        if file_theme_list:
            out_file = os.path.join(metrics_dir, f"event_study_metrics_{asset}_{region}.csv")
            if not os.path.exists(out_file):
                _combine_and_save(file_theme_list, out_file, {}, theme_position='first')
            else:
                logging.info(f"Skipping existing: {out_file}")

        # --- Holding days ---
        hd_files = glob.glob(os.path.join(ar_dir, f"holding_days_*{sep}_*.csv"))
        config_to_files = _group_files_by_config(hd_files, sep)
        for config, ft_list in config_to_files.items():
            out_file = os.path.join(hd_dir, f"{config}_{asset}_{region}.csv")
            if not os.path.exists(out_file):
                _combine_and_save(ft_list, out_file, {}, theme_position='last')

        logging.info(f"{ar}: migrated {len(config_to_files)} holding_days configs")

        # --- Returns ---
        ret_files = glob.glob(os.path.join(ar_dir, f"returns_*{sep}_*.csv"))
        config_to_files = _group_files_by_config(ret_files, sep)
        if not os.path.exists(returns_dir):
            hlp.mkdir(returns_dir)
        _migrate_returns_combined(config_to_files, returns_dir, asset, region)
        logging.info(f"{ar}: migrated {len(config_to_files)} returns configs")


def migrate_crosssectional_ranking(base_dir: str) -> None:
    """
    Migrate crosssectional_ranking processed data.

    For each {asset}_{region} subdirectory:
      - Combines crosssec_metrics_*.csv         -> metrics/crosssec_metrics_{asset}_{region}.csv
      - Combines crosssec_training_*.csv        -> training/crosssec_training_{asset}_{region}.csv
      - Combines crosssec_direction_history_*.csv -> direction_history/crosssec_direction_history_{asset}_{region}.csv
      - Combines per-theme returns_*.csv         -> returns/returns_{config}_{asset}_{region}.csv
    """
    study_dir = os.path.join(base_dir, PARAMS['data_dir'],
                              PARAMS['data_processed_dir'], 'crosssectional_ranking')
    if not os.path.exists(study_dir):
        logging.warning(f"crosssectional_ranking directory not found: {study_dir}")
        return

    ar_names = _get_asset_region_dirs(study_dir)
    logging.info(f"Migrating crosssectional_ranking: {len(ar_names)} asset/region directories")

    for ar in tqdm(ar_names, desc="crosssectional_ranking"):
        ar_dir = os.path.join(study_dir, ar)
        asset, region = ar.split('_', 1)
        sep = f"_{asset}_{region}"

        metrics_dir = os.path.join(ar_dir, 'metrics')
        training_dir = os.path.join(ar_dir, 'training')
        direction_dir = os.path.join(ar_dir, 'direction_history')
        returns_dir = os.path.join(ar_dir, 'returns')
        for d in (metrics_dir, training_dir, direction_dir, returns_dir):
            hlp.mkdir(d)

        # --- crosssec_metrics ---
        prefix = f"crosssec_metrics_{asset}_{region}_"
        files = glob.glob(os.path.join(ar_dir, f"{prefix}*.csv"))
        file_theme_list = [(f, os.path.basename(f).replace(prefix, '').replace('.csv', ''))
                           for f in files]
        if file_theme_list:
            out_file = os.path.join(metrics_dir, f"crosssec_metrics_{asset}_{region}.csv")
            if not os.path.exists(out_file):
                _combine_and_save(file_theme_list, out_file,
                                   {'index_col': 0}, theme_position='first', reset_index=True)

        # --- crosssec_training ---
        prefix = f"crosssec_training_{asset}_{region}_"
        files = glob.glob(os.path.join(ar_dir, f"{prefix}*.csv"))
        file_theme_list = [(f, os.path.basename(f).replace(prefix, '').replace('.csv', ''))
                           for f in files]
        if file_theme_list:
            out_file = os.path.join(training_dir, f"crosssec_training_{asset}_{region}.csv")
            if not os.path.exists(out_file):
                _combine_and_save(file_theme_list, out_file,
                                   {'index_col': 0}, theme_position='first', reset_index=True)

        # --- crosssec_direction_history ---
        prefix = f"crosssec_direction_history_{asset}_{region}_"
        files = glob.glob(os.path.join(ar_dir, f"{prefix}*.csv"))
        file_theme_list = [(f, os.path.basename(f).replace(prefix, '').replace('.csv', ''))
                           for f in files]
        if file_theme_list:
            out_file = os.path.join(direction_dir, f"crosssec_direction_history_{asset}_{region}.csv")
            if not os.path.exists(out_file):
                _combine_and_save(file_theme_list, out_file, {}, theme_position='last')

        # --- returns ---
        ret_files = glob.glob(os.path.join(ar_dir, f"returns_*{sep}_*.csv"))
        config_to_files = _group_files_by_config(ret_files, sep)
        _migrate_returns_combined(config_to_files, returns_dir, asset, region)
        logging.info(f"{ar}: migrated {len(config_to_files)} returns configs")


def migrate_panel_regression(base_dir: str) -> None:
    """
    Migrate panel_regression processed data.

    For each {asset}_{region} subdirectory, copies:
      - panel_metrics_*.csv   -> metrics/
      - coef_history_*.csv    -> coef_history/
      - returns_*.csv         -> returns/
    """
    study_dir = os.path.join(base_dir, PARAMS['data_dir'],
                              PARAMS['data_processed_dir'], 'panel_regression')
    if not os.path.exists(study_dir):
        logging.warning(f"panel_regression directory not found: {study_dir}")
        return

    ar_names = _get_asset_region_dirs(study_dir)
    logging.info(f"Migrating panel_regression: {len(ar_names)} asset/region directories")

    for ar in tqdm(ar_names, desc="panel_regression"):
        ar_dir = os.path.join(study_dir, ar)

        metrics_dir = os.path.join(ar_dir, 'metrics')
        coef_dir = os.path.join(ar_dir, 'coef_history')
        returns_dir = os.path.join(ar_dir, 'returns')
        hlp.mkdir(metrics_dir)
        hlp.mkdir(coef_dir)
        hlp.mkdir(returns_dir)

        for pattern, dst_dir in [
            ('panel_metrics_*.csv', metrics_dir),
            ('coef_history_*.csv', coef_dir),
            ('returns_*.csv', returns_dir),
        ]:
            for f in glob.glob(os.path.join(ar_dir, pattern)):
                dst = os.path.join(dst_dir, os.path.basename(f))
                if not os.path.exists(dst):
                    shutil.copy2(f, dst)

        logging.info(f"Migrated {ar}")


def migrate_panel_logistic_regression(base_dir: str) -> None:
    """
    Migrate panel_logistic_regression processed data.

    For each {asset}_{region} subdirectory, copies:
      - logistic_metrics_*.csv   -> metrics/
      - metrics_history_*.csv    -> metrics_history/
      - returns_*.csv            -> returns/
    """
    study_dir = os.path.join(base_dir, PARAMS['data_dir'],
                              PARAMS['data_processed_dir'], 'panel_logistic_regression')
    if not os.path.exists(study_dir):
        logging.warning(f"panel_logistic_regression directory not found: {study_dir}")
        return

    ar_names = _get_asset_region_dirs(study_dir)
    logging.info(f"Migrating panel_logistic_regression: {len(ar_names)} asset/region directories")

    for ar in tqdm(ar_names, desc="panel_logistic_regression"):
        ar_dir = os.path.join(study_dir, ar)

        metrics_dir = os.path.join(ar_dir, 'metrics')
        history_dir = os.path.join(ar_dir, 'metrics_history')
        returns_dir = os.path.join(ar_dir, 'returns')
        hlp.mkdir(metrics_dir)
        hlp.mkdir(history_dir)
        hlp.mkdir(returns_dir)

        for pattern, dst_dir in [
            ('logistic_metrics_*.csv', metrics_dir),
            ('metrics_history_*.csv', history_dir),
            ('returns_*.csv', returns_dir),
        ]:
            for f in glob.glob(os.path.join(ar_dir, pattern)):
                dst = os.path.join(dst_dir, os.path.basename(f))
                if not os.path.exists(dst):
                    shutil.copy2(f, dst)

        logging.info(f"Migrated {ar}")


def main():
    """Run full data migration."""
    start_time = time.time()
    hlp.setup_logging('migrate_processed_data.log')

    logging.info("Starting processed data migration")
    logging.info("Old flat files are left in place; new subfolder structure will be created.")

    base_dir = PARAMS['base_dir']

    migrate_event_study(base_dir)
    migrate_crosssectional_ranking(base_dir)
    migrate_panel_regression(base_dir)
    migrate_panel_logistic_regression(base_dir)

    hlp.print_completed_time(start_time)
    logging.info("Migration complete. Verify new files, then delete old flat files manually.")


if __name__ == '__main__':
    main()
