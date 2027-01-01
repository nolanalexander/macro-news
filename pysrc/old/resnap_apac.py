import pandas as pd
import os
import time
import logging
from datetime import datetime

import helpers as hlp
import process_gdelt_data as pgd

"""
Targeted script to regenerate APAC snapped GDELT files only.
Reads the large gdelt_weighted CSV in chunks to avoid OOM, filtering for APAC
countries at the correct snap time during the scan rather than loading all 714M
rows into memory.
"""

EQUITY_APAC_COUNTRIES = [
    'Hong Kong', 'Malaysia', 'South Korea', 'Japan', 'Singapore',
    'Taiwan', 'Australia', 'China', 'Thailand', 'India'
]

BOND_APAC_COUNTRIES = ['Australia', 'Japan', 'South Korea']

CHUNK_SIZE = 5_000_000


def filter_chunks_by_snap(
    input_path: str,
    countries_list: list,
    snap_hour: int,
    snap_minute: int,
    chunk_size: int = CHUNK_SIZE
) -> pd.DataFrame:
    """
    Read a large CSV in chunks and filter to rows matching the given snap time and countries.
    Uses string slicing on the Datetime column instead of pd.to_datetime for speed.

    Args:
        input_path: Path to the CSV file
        countries_list: List of country names to include
        snap_hour: UTC hour to filter on (0-23)
        snap_minute: UTC minute to filter on (0-59)
        chunk_size: Number of rows per chunk

    Returns:
        Dataframe with filtered rows
    """
    countries_set = set(countries_list)
    hour_str = f"{snap_hour:02d}"
    minute_str = f"{snap_minute:02d}"

    filtered_chunks_list = []
    total_rows = 0
    kept_rows = 0

    for chunk_df in pd.read_csv(input_path, chunksize=chunk_size):
        total_rows += len(chunk_df)

        chunk_df['Country'] = chunk_df['Country'].str.strip('"')

        country_mask = chunk_df['Country'].isin(countries_set)
        chunk_df = chunk_df[country_mask]

        if len(chunk_df) == 0:
            continue

        # Datetime format is "YYYY-MM-DD HH:MM:SS" — slice directly to avoid
        # the cost of full pd.to_datetime parsing on hundreds of millions of rows
        chunk_df['_hour'] = chunk_df['Datetime'].str[11:13]
        chunk_df['_minute'] = chunk_df['Datetime'].str[14:16]

        time_mask = (chunk_df['_hour'] == hour_str) & (chunk_df['_minute'] == minute_str)
        chunk_df = chunk_df[time_mask].drop(columns=['_hour', '_minute'])

        if len(chunk_df) > 0:
            kept_rows += len(chunk_df)
            filtered_chunks_list.append(chunk_df)

        if total_rows % (chunk_size * 10) == 0:
            logging.info(f"  Scanned {total_rows:,} rows, kept {kept_rows:,}")

    logging.info(f"Scan complete: {total_rows:,} total rows, {kept_rows:,} kept")

    if not filtered_chunks_list:
        raise ValueError(f"No rows found for countries={countries_list}, snap={snap_hour:02d}:{snap_minute:02d}")

    return pd.concat(filtered_chunks_list, ignore_index=True)


def main() -> None:
    start_time = time.time()

    hlp.setup_logging('resnap_apac.log')
    logging.info("Starting APAC resnap for gdelt_weighted files (chunked scan)")

    PARAMS = hlp.get_params()

    equity_exclusion_list = PARAMS.get('equity_exclusion_list', [])
    bond_exclusion_list = PARAMS.get('bond_exclusion_list', [])
    winsorize_window = PARAMS.get('gdelt_winsorize_window', 252)
    winsorize_n_std = PARAMS.get('gdelt_winsorize_n_std', 5.0)

    gdelt_input_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_raw_dir'],
        PARAMS['gdelt_subdir']
    )

    output_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['gdelt_subdir'],
        PARAMS['gdelt_snapped_subdir']
    )

    snap_times_path = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['trading_subdir'],
        PARAMS['snap_times_file']
    )

    snap_times_df = pd.read_csv(snap_times_path)
    logging.info(f"Snap times:\n{snap_times_df}")

    equity_apac_snap = snap_times_df.loc[
        (snap_times_df['asset_type'] == 'equity') & (snap_times_df['region'] == 'APAC'),
        'snap_time_utc'
    ].values[0]
    bond_apac_snap = snap_times_df.loc[
        (snap_times_df['asset_type'] == 'bond') & (snap_times_df['region'] == 'APAC'),
        'snap_time_utc'
    ].values[0]

    equity_snap_hour, equity_snap_minute = pgd.parse_snap_time_to_hour(equity_apac_snap)
    bond_snap_hour, bond_snap_minute = pgd.parse_snap_time_to_hour(bond_apac_snap)

    logging.info(f"Equity APAC snap: {equity_apac_snap} -> {equity_snap_hour:02d}:{equity_snap_minute:02d} UTC")
    logging.info(f"Bond APAC snap:   {bond_apac_snap} -> {bond_snap_hour:02d}:{bond_snap_minute:02d} UTC")

    weighted_path = os.path.join(gdelt_input_dir, PARAMS['gdelt_weighted_file'])
    value_cols = ['Positive_Sentiment', 'Negative_Sentiment',
                  'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']

    equity_countries = [c for c in EQUITY_APAC_COUNTRIES if c not in equity_exclusion_list]
    bond_countries = [c for c in BOND_APAC_COUNTRIES if c not in bond_exclusion_list]

    for asset_type, countries, snap_hour, snap_minute in [
        ('equity', equity_countries, equity_snap_hour, equity_snap_minute),
        ('bond', bond_countries, bond_snap_hour, bond_snap_minute),
    ]:
        logging.info(f"Scanning {weighted_path} for {asset_type} APAC snap={snap_hour:02d}:{snap_minute:02d} UTC, {len(countries)} countries")

        filtered_df = filter_chunks_by_snap(weighted_path, countries, snap_hour, snap_minute)
        logging.info(f"Filtered to {len(filtered_df):,} rows")
        logging.info(f"Sample:\n{filtered_df.tail()}")

        logging.info(f"Applying rolling winsorization (window={winsorize_window}, n_std={winsorize_n_std})")
        group_cols = ['Country', 'Theme'] if 'Theme' in filtered_df.columns else ['Country']
        winsorized_list = []
        for group_keys, group_df in filtered_df.groupby(group_cols):
            winsorized_group = pgd.winsorize_rolling(group_df, value_cols, window=winsorize_window, n_std=winsorize_n_std)
            winsorized_list.append(winsorized_group)
        filtered_df = pd.concat(winsorized_list, ignore_index=True)
        logging.info("Winsorization completed")

        output_path = os.path.join(output_dir, f"gdelt_weighted_{asset_type}_apac.csv")
        filtered_df.to_csv(output_path, index=False)
        logging.info(f"Saved to {output_path}")

    logging.info("APAC resnap complete")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
