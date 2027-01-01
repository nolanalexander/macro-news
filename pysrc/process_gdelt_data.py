"""Snap GDELT to cash-market close and write to preprocessed/gdelt/snapped/."""
import logging
import os
import time
from datetime import datetime

import pandas as pd
import numpy as np

import helpers as hlp

EQUITY_REGIONS = {
    'Americas': ['Brazil', 'Mexico', 'United States', 'Canada'],
    'Europe': ['Turkey', 'France', 'Netherlands', 'Germany', 'Spain', 'Poland',
               'Sweden', 'Norway', 'Switzerland', 'Italy', 'EU', 'United Kingdom',
               'South Africa'],
    'APAC': ['Hong Kong', 'Malaysia', 'South Korea', 'Japan', 'Singapore',
             'Taiwan', 'Australia', 'China', 'Thailand', 'India']
}

BOND_REGIONS = {
    'Americas': ['United States', 'Canada'],
    'Europe': ['Germany', 'France', 'Italy', 'United Kingdom'],
    'APAC': ['Australia', 'Japan', 'South Korea']
}


def parse_snap_time_to_hour(time_str: str) -> tuple:
    """Parse an 'HH:MM:SS AM/PM' string to a 24-hour (hour, minute) tuple."""
    dt = datetime.strptime(time_str, '%I:%M:%S %p')
    return dt.hour, dt.minute


def winsorize_rolling(
    df: pd.DataFrame,
    value_cols: list,
    window: int = 252,
    n_std: float = 5.0
) -> pd.DataFrame:
    """Winsorize ``value_cols`` at ``mean +/- n_std * std`` from a trailing ``window``-day rolling window."""
    df = df.copy()

    if 'Datetime' not in df.index.names and 'Datetime' in df.columns:
        df = df.set_index('Datetime')
        reset_index = True
    else:
        reset_index = False

    df = df.sort_index()

    for col in value_cols:
        if col not in df.columns:
            continue

        rolling_mean = df[col].rolling(window=window, min_periods=1).mean()
        rolling_std = df[col].rolling(window=window, min_periods=1).std()

        upper_bound = rolling_mean + n_std * rolling_std
        lower_bound = rolling_mean - n_std * rolling_std

        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    if reset_index:
        df = df.reset_index()

    return df


def _aggregate_up_to_snap(
    gdelt_df: pd.DataFrame,
    snap_hour: int,
    snap_minute: int,
    group_cols: list,
) -> pd.DataFrame:
    """
    Aggregate intra-day GDELT data into one row per trading day, including all
    sub-daily buckets whose timestamp falls on or before the snap time.

    A GDELT row with timestamp t belongs to trading day d when
    snap_time(d-1) < t <= snap_time(d). Volumes sum; sentiments are re-weighted
    by volume across the included buckets.

    Args:
        gdelt_df: GDELT dataframe with Datetime, Country, and value columns
        snap_hour: Snap hour of the cash-market close (UTC)
        snap_minute: Snap minute of the cash-market close (UTC)
        group_cols: Non-time grouping columns (e.g., ['Country', 'Theme']).

    Returns:
        Aggregated dataframe with one row per (group_cols, Datetime), where
        Datetime is set to the snap time on each trading day.
    """
    gdelt_df = gdelt_df.copy()
    snap_td = pd.Timedelta(hours=int(snap_hour), minutes=int(snap_minute))
    # Shift so snap_time becomes end-of-day; take date to label the trading day.
    offset = pd.Timedelta(days=1) - snap_td - pd.Timedelta(nanoseconds=1)
    gdelt_df['TradingDate'] = (gdelt_df['Datetime'] + offset).dt.date

    gdelt_df['_pos_sent_x_vol'] = gdelt_df['Positive_Sentiment'] * gdelt_df['Positive_Volume']
    gdelt_df['_neg_sent_x_vol'] = gdelt_df['Negative_Sentiment'] * gdelt_df['Negative_Volume']

    full_group = group_cols + ['TradingDate']
    agg_df = gdelt_df.groupby(full_group, as_index=False).agg({
        '_pos_sent_x_vol': 'sum',
        '_neg_sent_x_vol': 'sum',
        'Positive_Volume': 'sum',
        'Negative_Volume': 'sum',
        'Neutral_Volume': 'sum',
    })

    pos_vol_safe = agg_df['Positive_Volume'].replace(0, np.nan)
    neg_vol_safe = agg_df['Negative_Volume'].replace(0, np.nan)
    agg_df['Positive_Sentiment'] = (agg_df['_pos_sent_x_vol'] / pos_vol_safe).fillna(0)
    agg_df['Negative_Sentiment'] = (agg_df['_neg_sent_x_vol'] / neg_vol_safe).fillna(0)
    agg_df = agg_df.drop(columns=['_pos_sent_x_vol', '_neg_sent_x_vol'])

    agg_df['Datetime'] = pd.to_datetime(agg_df['TradingDate']) + snap_td
    agg_df = agg_df.drop(columns=['TradingDate'])
    return agg_df


def filter_gdelt_by_snap_time(
    gdelt_df: pd.DataFrame,
    snap_hour: int,
    countries: list,
    snap_minute: int = 0
) -> pd.DataFrame:
    """
    Aggregate GDELT data up to the regional cash-market close for each trading day.

    All sub-daily GDELT buckets whose timestamp lies within the trading-day window
    (prior-day snap, current-day snap] are summed/volume-weighted into a single
    row per (Country, Theme, trading day). This is the ``snap to close'' operation
    used for cross-sectional ranking and panel regression.

    Args:
        gdelt_df: GDELT dataframe with Datetime and Country columns
        snap_hour: Hour (0-23) at which to snap data
        countries: List of countries to include
        snap_minute: Minute (0-59) at which to snap data

    Returns:
        Aggregated dataframe with one row per (Country, Theme, trading day).
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Country'] = gdelt_df['Country'].str.strip('"')
    gdelt_df = gdelt_df[gdelt_df['Country'].isin(countries)]
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime'])

    group_cols = ['Country', 'Theme'] if 'Theme' in gdelt_df.columns else ['Country']
    return _aggregate_up_to_snap(gdelt_df, snap_hour, snap_minute, group_cols)


def filter_gdelt_by_per_country_snap_time(
    gdelt_df: pd.DataFrame,
    per_country_snap_times_df: pd.DataFrame,
    asset_type: str,
    countries: list
) -> pd.DataFrame:
    """
    Aggregate GDELT data up to each country's own cash-market close.

    For each country, all sub-daily GDELT buckets in the trading-day window
    (prior-day snap, current-day snap] are summed/volume-weighted into a single
    row per (Country, Theme, trading day). This is the ``snap to close''
    operation used for the event study.

    Args:
        gdelt_df: GDELT dataframe with Datetime and Country columns
        per_country_snap_times_df: Dataframe with country-specific snap times
        asset_type: Asset type ('equity' or 'bond')
        countries: List of countries to include

    Returns:
        Aggregated dataframe with one row per (Country, Theme, trading day),
        each country's rows aligned to its own cash-market close.
    """
    gdelt_df = gdelt_df.copy()
    gdelt_df['Country'] = gdelt_df['Country'].str.strip('"')
    gdelt_df = gdelt_df[gdelt_df['Country'].isin(countries)]
    gdelt_df['Datetime'] = pd.to_datetime(gdelt_df['Datetime'])

    snap_times_subset = per_country_snap_times_df[
        per_country_snap_times_df['asset_type'] == asset_type
    ]

    country_to_snap_time = {}
    for _, row in snap_times_subset.iterrows():
        country = row['country']
        snap_hour, snap_minute = parse_snap_time_to_hour(row['snap_time_utc'])
        country_to_snap_time[country] = (snap_hour, snap_minute)

    group_cols_base = ['Country', 'Theme'] if 'Theme' in gdelt_df.columns else ['Country']
    aggregated_list = []
    for country in countries:
        if country not in country_to_snap_time:
            logging.warning(f"No snap time found for {country} in {asset_type}, skipping")
            continue

        snap_hour, snap_minute = country_to_snap_time[country]
        country_df = gdelt_df[gdelt_df['Country'] == country]
        if len(country_df) == 0:
            continue
        aggregated_list.append(_aggregate_up_to_snap(country_df, snap_hour, snap_minute, group_cols_base))

    if aggregated_list:
        filtered_df = pd.concat(aggregated_list, ignore_index=True)
    else:
        filtered_df = pd.DataFrame()

    return filtered_df


def process_gdelt_file(
    input_path: str,
    snap_times_df: pd.DataFrame,
    output_dir: str,
    file_type: str,
    exclusion_list_equity: list = None,
    exclusion_list_bond: list = None,
    winsorize: bool = True,
    winsorize_window: int = 252,
    winsorize_n_std: float = 5.0
) -> None:
    """
    Process a GDELT file by filtering based on regional snap times for each asset/region combination.
    Uses earliest market close time per region. Used for cross-sectional ranking and panel regression.

    Args:
        input_path: Path to input GDELT CSV file
        snap_times_df: Dataframe with snap times for each asset_type/region
        output_dir: Directory to save filtered files
        file_type: Type of file being processed (for naming)
        exclusion_list_equity: List of countries to exclude from equity
        exclusion_list_bond: List of countries to exclude from bond
        winsorize: Whether to apply rolling winsorization
        winsorize_window: Rolling window size in days for winsorization
        winsorize_n_std: Number of standard deviations for winsorization threshold

    Returns:
        None
    """
    exclusion_list_equity = exclusion_list_equity or []
    exclusion_list_bond = exclusion_list_bond or []

    logging.info(f"Processing {file_type} from {input_path} (regional snap)")
    logging.info("Reading GDELT data (this may take a while for large files)...")

    gdelt_df = pd.read_csv(input_path)
    logging.info(f"Loaded {len(gdelt_df):,} rows")

    for _, row in snap_times_df.iterrows():
        asset_type = row['asset_type']
        region = row['region']
        snap_time_utc = row['snap_time_utc']

        snap_hour, snap_minute = parse_snap_time_to_hour(snap_time_utc)

        if asset_type == 'equity':
            regions_dict = EQUITY_REGIONS
            exclusion_list = exclusion_list_equity
        else:
            regions_dict = BOND_REGIONS
            exclusion_list = exclusion_list_bond

        countries = regions_dict.get(region, [])
        countries = [c for c in countries if c not in exclusion_list]

        if not countries:
            logging.warning(f"No countries found for {asset_type} {region}")
            continue

        logging.info(f"Processing {asset_type} {region}: snap_hour={snap_hour}, snap_minute={snap_minute} UTC, {len(countries)} countries")

        filtered_df = filter_gdelt_by_snap_time(gdelt_df, snap_hour, countries, snap_minute=snap_minute)

        logging.info(f"Filtered to {len(filtered_df):,} rows")

        if winsorize:
            logging.info(f"Applying rolling winsorization (window={winsorize_window}, n_std={winsorize_n_std})")

            value_cols = ['Positive_Sentiment', 'Negative_Sentiment',
                         'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']

            group_cols = ['Country', 'Theme'] if 'Theme' in filtered_df.columns else ['Country']

            winsorized_list = []
            for group_keys, group_df in filtered_df.groupby(group_cols):
                winsorized_group = winsorize_rolling(
                    group_df,
                    value_cols,
                    window=winsorize_window,
                    n_std=winsorize_n_std
                )
                winsorized_list.append(winsorized_group)

            filtered_df = pd.concat(winsorized_list, ignore_index=True)
            logging.info("Winsorization completed")

        output_filename = f"gdelt_{file_type}_{asset_type}_{region.lower()}.csv"
        output_path = os.path.join(output_dir, output_filename)

        filtered_df.to_csv(output_path, index=False)
        logging.info(f"Saved to {output_path}")


def process_gdelt_file_per_country(
    input_path: str,
    per_country_snap_times_df: pd.DataFrame,
    output_dir: str,
    file_type: str,
    exclusion_list_equity: list = None,
    exclusion_list_bond: list = None,
    winsorize: bool = True,
    winsorize_window: int = 252,
    winsorize_n_std: float = 5.0
) -> None:
    """
    Process a GDELT file by filtering based on per-country snap times.
    Each country uses its own market close time. Used for event study.

    Args:
        input_path: Path to input GDELT CSV file
        per_country_snap_times_df: Dataframe with per-country snap times
        output_dir: Directory to save filtered files
        file_type: Type of file being processed (for naming)
        exclusion_list_equity: List of countries to exclude from equity
        exclusion_list_bond: List of countries to exclude from bond
        winsorize: Whether to apply rolling winsorization
        winsorize_window: Rolling window size in days for winsorization
        winsorize_n_std: Number of standard deviations for winsorization threshold

    Returns:
        None
    """
    exclusion_list_equity = exclusion_list_equity or []
    exclusion_list_bond = exclusion_list_bond or []

    logging.info(f"Processing {file_type} from {input_path} (per-country snap)")
    logging.info("Reading GDELT data (this may take a while for large files)...")

    gdelt_df = pd.read_csv(input_path)
    logging.info(f"Loaded {len(gdelt_df):,} rows")

    for asset_type in ['equity', 'bond']:
        for region in ['Americas', 'Europe', 'APAC']:
            if asset_type == 'equity':
                regions_dict = EQUITY_REGIONS
                exclusion_list = exclusion_list_equity
            else:
                regions_dict = BOND_REGIONS
                exclusion_list = exclusion_list_bond

            countries = regions_dict.get(region, [])
            countries = [c for c in countries if c not in exclusion_list]

            if not countries:
                logging.warning(f"No countries found for {asset_type} {region}")
                continue

            logging.info(f"Processing {asset_type} {region}: per-country snap, {len(countries)} countries")

            filtered_df = filter_gdelt_by_per_country_snap_time(
                gdelt_df, per_country_snap_times_df, asset_type, countries
            )

            logging.info(f"Filtered to {len(filtered_df):,} rows")

            if len(filtered_df) == 0:
                logging.warning(f"No data after filtering for {asset_type} {region}")
                continue

            if winsorize:
                logging.info(f"Applying rolling winsorization (window={winsorize_window}, n_std={winsorize_n_std})")

                value_cols = ['Positive_Sentiment', 'Negative_Sentiment',
                             'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']

                group_cols = ['Country', 'Theme'] if 'Theme' in filtered_df.columns else ['Country']

                winsorized_list = []
                for group_keys, group_df in filtered_df.groupby(group_cols):
                    winsorized_group = winsorize_rolling(
                        group_df,
                        value_cols,
                        window=winsorize_window,
                        n_std=winsorize_n_std
                    )
                    winsorized_list.append(winsorized_group)

                filtered_df = pd.concat(winsorized_list, ignore_index=True)
                logging.info("Winsorization completed")

            output_filename = f"gdelt_{file_type}_{asset_type}_{region.lower()}.csv"
            output_path = os.path.join(output_dir, output_filename)

            filtered_df.to_csv(output_path, index=False)
            logging.info(f"Saved to {output_path}")


def main() -> None:
    """Snap GDELT to regional close (for CS ranking and panel reg) and to per-country close (for event study)."""
    start_time = time.time()

    hlp.setup_logging('process_gdelt_data.log')
    logging.info("Starting GDELT data processing with snap times")

    PARAMS = hlp.get_params()

    equity_exclusion_list = PARAMS.get('equity_exclusion_list', [])
    bond_exclusion_list = PARAMS.get('bond_exclusion_list', [])
    winsorize = PARAMS.get('gdelt_winsorize', True)
    winsorize_window = PARAMS.get('gdelt_winsorize_window', 252)
    winsorize_n_std = PARAMS.get('gdelt_winsorize_n_std', 5.0)

    if equity_exclusion_list:
        logging.info(f"Excluding equity countries: {', '.join(equity_exclusion_list)}")
    if bond_exclusion_list:
        logging.info(f"Excluding bond countries: {', '.join(bond_exclusion_list)}")

    if winsorize:
        logging.info(f"Winsorization enabled: window={winsorize_window}, n_std={winsorize_n_std}")

    snap_times_path = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['trading_subdir'],
        PARAMS['snap_times_file']
    )

    per_country_snap_times_path = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['trading_subdir'],
        PARAMS.get('snap_times_per_country_file', 'snap_times_per_country.csv')
    )

    logging.info(f"Reading regional snap times from {snap_times_path}")
    snap_times_df = pd.read_csv(snap_times_path)
    logging.info(f"Loaded regional snap times:\n{snap_times_df}")

    logging.info(f"Reading per-country snap times from {per_country_snap_times_path}")
    per_country_snap_times_df = pd.read_csv(per_country_snap_times_path)
    logging.info(f"Loaded per-country snap times:\n{per_country_snap_times_df}")

    gdelt_input_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_raw_dir'],
        PARAMS['gdelt_subdir']
    )

    gdelt_regional_output_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['gdelt_subdir'],
        PARAMS['gdelt_snapped_subdir']
    )

    gdelt_per_country_output_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['gdelt_subdir'],
        PARAMS.get('gdelt_snapped_per_country_subdir', 'snapped_per_country')
    )

    hlp.mkdir(gdelt_regional_output_dir)
    hlp.mkdir(gdelt_per_country_output_dir)

    weighted_path = os.path.join(gdelt_input_dir, PARAMS['gdelt_weighted_file'])
    agg_theme_path = os.path.join(gdelt_input_dir, PARAMS['gdelt_agg_theme_weighted_file'])

    logging.info("Regional snap for CS ranking and panel regression")
    logging.info("Processing gdelt_processed_data_agg_theme_weighted (regional snap)")
    process_gdelt_file(
        agg_theme_path,
        snap_times_df,
        gdelt_regional_output_dir,
        'agg_theme_weighted',
        equity_exclusion_list,
        bond_exclusion_list,
        winsorize,
        winsorize_window,
        winsorize_n_std
    )

    logging.info("Processing gdelt_processed_data_weighted (regional snap)")
    process_gdelt_file(
        weighted_path,
        snap_times_df,
        gdelt_regional_output_dir,
        'weighted',
        equity_exclusion_list,
        bond_exclusion_list,
        winsorize,
        winsorize_window,
        winsorize_n_std
    )

    logging.info("Per-country snap for event study")
    logging.info("Processing gdelt_processed_data_agg_theme_weighted (per-country snap)")
    process_gdelt_file_per_country(
        agg_theme_path,
        per_country_snap_times_df,
        gdelt_per_country_output_dir,
        'agg_theme_weighted',
        equity_exclusion_list,
        bond_exclusion_list,
        winsorize,
        winsorize_window,
        winsorize_n_std
    )

    logging.info("Processing gdelt_processed_data_weighted (per-country snap)")
    process_gdelt_file_per_country(
        weighted_path,
        per_country_snap_times_df,
        gdelt_per_country_output_dir,
        'weighted',
        equity_exclusion_list,
        bond_exclusion_list,
        winsorize,
        winsorize_window,
        winsorize_n_std
    )

    logging.info("GDELT data processing completed")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
