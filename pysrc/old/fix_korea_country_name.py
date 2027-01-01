import pandas as pd
import os
import logging
import time

import helpers as hlp

"""
One-off script to fix country name mismatch: 'Korea, South' -> 'South Korea'
in the GDELT preprocessed data files.
"""


def fix_country_name_in_file(filepath: str, old_name: str, new_name: str) -> int:
    """
    Fix country name in a CSV file.

    Args:
        filepath: Path to CSV file
        old_name: Old country name to replace
        new_name: New country name

    Returns:
        Number of rows updated
    """
    if not os.path.exists(filepath):
        logging.warning(f"File not found: {filepath}")
        return 0

    logging.info(f"Processing {filepath}")
    df = pd.read_csv(filepath)

    if 'Country' not in df.columns:
        logging.warning(f"No 'Country' column in {filepath}")
        return 0

    rows_before = (df['Country'] == old_name).sum()
    if rows_before == 0:
        logging.info(f"No '{old_name}' found in {filepath}")
        return 0

    df['Country'] = df['Country'].replace(old_name, new_name)
    df.to_csv(filepath, index=False)

    logging.info(f"Updated {rows_before} rows: '{old_name}' -> '{new_name}'")
    return rows_before


def main() -> None:
    """Main function to fix Korea country name in all GDELT files."""
    start_time = time.time()
    hlp.setup_logging('fix_korea_country_name.log')

    logging.info("Starting Korea country name fix")
    logging.info("Mapping 'Korea, South' -> 'South Korea'")

    PARAMS = hlp.get_params()

    base_dir = PARAMS['base_dir']
    data_dir = PARAMS['data_dir']
    preprocessed_dir = PARAMS['data_preprocessed_dir']
    gdelt_subdir = PARAMS['gdelt_subdir']

    gdelt_base_path = os.path.join(base_dir, data_dir, preprocessed_dir, gdelt_subdir)

    files_to_fix = [
        'gdelt_processed_data_weighted.csv',
        'gdelt_processed_data_agg_theme_weighted.csv',
    ]

    total_updated = 0

    for filename in files_to_fix:
        filepath = os.path.join(gdelt_base_path, filename)
        updated = fix_country_name_in_file(filepath, 'Korea, South', 'South Korea')
        total_updated += updated

    logging.info(f"Total rows updated: {total_updated}")
    logging.info("Korea country name fix completed")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
