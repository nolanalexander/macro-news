import pandas as pd
import numpy as np
import os
import time
import logging
from datetime import datetime

import helpers as hlp

"""
Calculate percent returns for bond and equity futures from price data.
Separates data by region (Americas, Europe, APAC) and saves separate files.
Fills all non-leading NANs with 0s and saves to preprocessed/asset_returns/.
"""

EQUITY_REGIONS = {
    'americas': ['Brazil', 'Mexico', 'United States', 'Canada'],
    'europe': ['Turkey', 'France', 'Netherlands', 'Germany', 'Spain', 'Poland',
               'Sweden', 'Norway', 'Switzerland', 'Italy', 'EU', 'United Kingdom'],
    'apac': ['Hong Kong', 'Malaysia', 'South Korea', 'Japan', 'Singapore',
             'Taiwan', 'Australia', 'China', 'South Africa', 'Thailand', 'India']
}

BOND_REGIONS = {
    'americas': ['United States', 'Canada'],
    'europe': ['Germany', 'France', 'Italy', 'United Kingdom'],
    'apac': ['Australia', 'Japan', 'South Korea']
}


def fill_non_leading_nans(df: pd.DataFrame, fill_value: float = 0.0) -> pd.DataFrame:
    """
    Fill all non-leading NANs in a dataframe with a specified value.
    Leading NANs (before first valid value in each column) are preserved.

    Args:
        df: Input dataframe with potential NANs
        fill_value: Value to fill non-leading NANs with

    Returns:
        Dataframe with non-leading NANs filled
    """
    df_filled = df.copy()

    for col in df_filled.columns:
        if col == 'Date':
            continue

        col_data = df_filled[col]
        first_valid_idx = col_data.first_valid_index()

        if first_valid_idx is not None:
            mask = (df_filled.index >= first_valid_idx) & col_data.isna()
            df_filled.loc[mask, col] = fill_value

    return df_filled


def apply_exclusion_list(regions_dict: dict, exclusion_list: list) -> dict:
    """
    Remove excluded countries from regional mappings.

    Args:
        regions_dict: Dictionary mapping regions to lists of countries
        exclusion_list: List of countries to exclude

    Returns:
        Dictionary with excluded countries removed from all regions
    """
    filtered_dict = {}
    for region, countries in regions_dict.items():
        filtered_dict[region] = [c for c in countries if c not in exclusion_list]
    return filtered_dict


def calculate_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate percent returns from price data.

    Args:
        prices_df: Dataframe with Date column and price columns for each asset

    Returns:
        Dataframe with percent returns
    """
    prices_df = prices_df.set_index('Date')
    returns_df = prices_df.pct_change(fill_method=None)
    returns_df = returns_df.reset_index()

    return returns_df


def process_futures_data(
    input_filepath: str,
    output_filepath: str,
    asset_type: str,
    region_name: str,
    columns_to_include: list
) -> None:
    """
    Process futures price data to calculate returns and save to file.

    Args:
        input_filepath: Path to input price data CSV
        output_filepath: Path to save output returns CSV
        asset_type: Type of asset (for logging purposes)
        region_name: Name of region being processed
        columns_to_include: List of column names to include for this region

    Returns:
        None
    """
    logging.info(f"Processing {asset_type} futures data for {region_name} region")
    logging.info(f"Reading data from {input_filepath}")

    prices_df = pd.read_csv(input_filepath)
    logging.info(f"Loaded {len(prices_df)} rows and {len(prices_df.columns)} columns")

    available_columns = [col for col in columns_to_include if col in prices_df.columns]
    if not available_columns:
        logging.warning(f"No columns found for {region_name} region in {asset_type} futures")
        return

    columns_with_date = ['Date'] + available_columns
    prices_df = prices_df[columns_with_date]
    logging.info(f"Filtered to {len(available_columns)} columns for {region_name}")
    logging.info(f"Price data tail:\n{prices_df.tail()}")

    returns_df = calculate_returns(prices_df)
    logging.info(f"Calculated returns, tail:\n{returns_df.tail()}")

    returns_df = fill_non_leading_nans(returns_df, fill_value=0.0)
    logging.info(f"Filled non-leading NANs with 0s")
    logging.info(f"Returns data after filling tail:\n{returns_df.tail()}")

    hlp.mkdir(os.path.dirname(output_filepath))
    returns_df.to_csv(output_filepath, index=False)
    logging.info(f"Saved returns data to {output_filepath}")


def parse_utc_time(time_str: str) -> datetime:
    """
    Parse UTC time string in format 'HH:MM:SS AM/PM' to datetime object.

    Args:
        time_str: Time string (e.g., '2:30:00 PM')

    Returns:
        datetime object for comparison
    """
    return datetime.strptime(time_str, '%I:%M:%S %p')


def create_snap_times(
    bond_refdata_path: str,
    equity_refdata_path: str,
    output_path: str,
    exclusion_list_equity: list = None,
    exclusion_list_bond: list = None
) -> None:
    """
    Create snap times CSV with minimum UTC market close time for each asset type and region.
    This is used for cross-sectional ranking and panel regression where all countries
    in a region need to be compared at the same point in time.

    Args:
        bond_refdata_path: Path to bond futures reference data CSV
        equity_refdata_path: Path to equity futures reference data CSV
        output_path: Path to save snap times CSV
        exclusion_list_equity: List of countries to exclude from equity futures
        exclusion_list_bond: List of countries to exclude from bond futures

    Returns:
        None
    """
    logging.info("Creating regional snap times from reference data")

    exclusion_list_equity = exclusion_list_equity or []
    exclusion_list_bond = exclusion_list_bond or []

    bond_refdata_df = pd.read_csv(bond_refdata_path)
    equity_refdata_df = pd.read_csv(equity_refdata_path)

    logging.info(f"Loaded bond refdata: {len(bond_refdata_df)} rows")
    logging.info(f"Loaded equity refdata: {len(equity_refdata_df)} rows")

    if exclusion_list_equity:
        equity_refdata_df = equity_refdata_df[~equity_refdata_df['Country'].isin(exclusion_list_equity)]
        logging.info(f"Excluded {len(exclusion_list_equity)} countries from equity refdata")

    if exclusion_list_bond:
        bond_refdata_df = bond_refdata_df[~bond_refdata_df['Country'].isin(exclusion_list_bond)]
        logging.info(f"Excluded {len(exclusion_list_bond)} countries from bond refdata")

    bond_refdata_df['asset_type'] = 'bond'
    equity_refdata_df['asset_type'] = 'equity'

    combined_df = pd.concat([bond_refdata_df, equity_refdata_df], ignore_index=True)

    combined_df['utc_time_parsed'] = combined_df['underlying_market_close_utc'].apply(parse_utc_time)

    snap_times_list = []

    for asset_type in ['bond', 'equity']:
        for region in ['Americas', 'Europe', 'APAC']:
            subset_df = combined_df[
                (combined_df['asset_type'] == asset_type) &
                (combined_df['Region'] == region)
            ]

            if len(subset_df) > 0:
                min_time = subset_df['utc_time_parsed'].min()
                min_time_str = min_time.strftime('%I:%M:%S %p')

                snap_times_list.append({
                    'asset_type': asset_type,
                    'region': region,
                    'snap_time_utc': min_time_str
                })

                logging.info(f"{asset_type.capitalize()} {region}: snap_time_utc = {min_time_str} ({len(subset_df)} countries)")
            else:
                logging.warning(f"No data found for {asset_type} {region}")

    snap_times_df = pd.DataFrame(snap_times_list)

    hlp.mkdir(os.path.dirname(output_path))
    snap_times_df.to_csv(output_path, index=False)
    logging.info(f"Saved regional snap times to {output_path}")
    logging.info(f"Regional snap times:\n{snap_times_df}")


def create_per_country_snap_times(
    bond_refdata_path: str,
    equity_refdata_path: str,
    output_path: str,
    exclusion_list_equity: list = None,
    exclusion_list_bond: list = None
) -> None:
    """
    Create snap times CSV with UTC market close time for each country and asset type.
    This is used for event study where each country is analyzed independently
    and should use its own market close time.

    Args:
        bond_refdata_path: Path to bond futures reference data CSV
        equity_refdata_path: Path to equity futures reference data CSV
        output_path: Path to save per-country snap times CSV
        exclusion_list_equity: List of countries to exclude from equity futures
        exclusion_list_bond: List of countries to exclude from bond futures

    Returns:
        None
    """
    logging.info("Creating per-country snap times from reference data")

    exclusion_list_equity = exclusion_list_equity or []
    exclusion_list_bond = exclusion_list_bond or []

    bond_refdata_df = pd.read_csv(bond_refdata_path)
    equity_refdata_df = pd.read_csv(equity_refdata_path)

    logging.info(f"Loaded bond refdata: {len(bond_refdata_df)} rows")
    logging.info(f"Loaded equity refdata: {len(equity_refdata_df)} rows")

    if exclusion_list_equity:
        equity_refdata_df = equity_refdata_df[~equity_refdata_df['Country'].isin(exclusion_list_equity)]
        logging.info(f"Excluded {len(exclusion_list_equity)} countries from equity refdata")

    if exclusion_list_bond:
        bond_refdata_df = bond_refdata_df[~bond_refdata_df['Country'].isin(exclusion_list_bond)]
        logging.info(f"Excluded {len(exclusion_list_bond)} countries from bond refdata")

    bond_refdata_df['asset_type'] = 'bond'
    equity_refdata_df['asset_type'] = 'equity'

    combined_df = pd.concat([bond_refdata_df, equity_refdata_df], ignore_index=True)

    snap_times_list = []

    for _, row in combined_df.iterrows():
        snap_times_list.append({
            'asset_type': row['asset_type'],
            'country': row['Country'],
            'region': row['Region'],
            'snap_time_utc': row['underlying_market_close_utc']
        })

    snap_times_df = pd.DataFrame(snap_times_list)

    hlp.mkdir(os.path.dirname(output_path))
    snap_times_df.to_csv(output_path, index=False)
    logging.info(f"Saved per-country snap times to {output_path}")
    logging.info(f"Per-country snap times:\n{snap_times_df}")


def main() -> None:
    """
    Main function to calculate returns for bond and equity futures by region.

    Returns:
        None
    """
    start_time = time.time()

    hlp.setup_logging('process_price_data.log')
    logging.info("Starting asset returns calculation by region")

    PARAMS = hlp.get_params()

    equity_exclusion_list = PARAMS.get('equity_exclusion_list', [])
    bond_exclusion_list = PARAMS.get('bond_exclusion_list', [])

    if equity_exclusion_list:
        logging.info(f"Excluding equity countries: {', '.join(equity_exclusion_list)}")
    if bond_exclusion_list:
        logging.info(f"Excluding bond countries: {', '.join(bond_exclusion_list)}")

    equity_regions = apply_exclusion_list(EQUITY_REGIONS, equity_exclusion_list)
    bond_regions = apply_exclusion_list(BOND_REGIONS, bond_exclusion_list)

    raw_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_raw_dir'],
        PARAMS['trading_subdir']
    )

    preprocessed_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['trading_subdir']
    )

    bond_input = os.path.join(raw_dir, PARAMS['bond_fut_prices_file'])
    equity_input = os.path.join(raw_dir, PARAMS['equity_fut_prices_file'])

    for region in ['americas', 'europe', 'apac']:
        logging.info(f"Processing {region.upper()} region")

        bond_output = os.path.join(
            preprocessed_dir,
            PARAMS[f'bond_fut_returns_{region}_file']
        )
        equity_output = os.path.join(
            preprocessed_dir,
            PARAMS[f'equity_fut_returns_{region}_file']
        )

        process_futures_data(
            bond_input,
            bond_output,
            'bond',
            region.upper(),
            bond_regions[region]
        )

        process_futures_data(
            equity_input,
            equity_output,
            'equity',
            region.upper(),
            equity_regions[region]
        )

    logging.info("Asset returns calculation completed for all regions")

    logging.info("Creating regional snap times CSV (for cross-sectional and panel regression)")
    bond_refdata_path = os.path.join(raw_dir, PARAMS['bond_fut_refdata_file'])
    equity_refdata_path = os.path.join(raw_dir, PARAMS['equity_fut_refdata_file'])
    snap_times_output = os.path.join(preprocessed_dir, PARAMS['snap_times_file'])

    create_snap_times(
        bond_refdata_path,
        equity_refdata_path,
        snap_times_output,
        equity_exclusion_list,
        bond_exclusion_list
    )

    logging.info("Creating per-country snap times CSV (for event study)")
    per_country_snap_times_output = os.path.join(preprocessed_dir, PARAMS.get('snap_times_per_country_file', 'snap_times_per_country.csv'))

    create_per_country_snap_times(
        bond_refdata_path,
        equity_refdata_path,
        per_country_snap_times_output,
        equity_exclusion_list,
        bond_exclusion_list
    )

    logging.info("All processing completed")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
