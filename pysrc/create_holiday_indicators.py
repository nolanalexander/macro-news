import pandas as pd
import numpy as np
import os
import time
import logging

import helpers as hlp

"""
Create holiday indicator files for bond and equity futures.
For each day and ticker, if the return is close to 0 (using np.isclose),
mark it as a holiday (1), otherwise mark as not a holiday (0).
"""


def create_holiday_indicators(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create holiday indicators from returns data.
    A NaN return (asset did not trade) or a return ~0 (no price move) is
    marked as a holiday (1); otherwise 0.

    Args:
        returns_df: Dataframe with Date column and return columns for each asset

    Returns:
        Dataframe with Date column and holiday indicators (1 or 0) for each asset
    """
    holidays_df = returns_df.copy()

    for col in holidays_df.columns:
        if col == 'Date':
            continue

        col_data = returns_df[col]
        is_nan = col_data.isna().values
        is_zero = np.isclose(col_data.fillna(-1).values, 0.0)
        holidays_df[col] = np.where(is_nan | is_zero, 1, 0)

    return holidays_df


def combine_regional_returns(
    preprocessed_dir: str,
    asset_type: str,
    regions: list,
    params: dict
) -> pd.DataFrame:
    """
    Combine regional return files into a single dataframe.

    Args:
        preprocessed_dir: Directory containing regional return files
        asset_type: Type of asset ('bond' or 'equity')
        regions: List of regions to combine
        params: Parameters dictionary

    Returns:
        Combined dataframe with all regional returns
    """
    combined_df = None

    for region in regions:
        filename = params[f'{asset_type}_fut_returns_{region}_file']
        filepath = os.path.join(preprocessed_dir, filename)

        if not os.path.exists(filepath):
            filepath_data = filepath.replace('.csv', '_data.csv')
            if os.path.exists(filepath_data):
                filepath = filepath_data
            else:
                logging.warning(f"File not found: {filepath}")
                continue

        region_df = pd.read_csv(filepath)
        logging.info(f"Loaded {asset_type} returns for {region.upper()}: {len(region_df)} rows, {len(region_df.columns)-1} countries")

        if combined_df is None:
            combined_df = region_df
        else:
            combined_df = combined_df.merge(region_df, on='Date', how='outer')

    if combined_df is not None:
        combined_df = combined_df.sort_values('Date').reset_index(drop=True)
        logging.info(f"Combined {asset_type} returns: {len(combined_df)} rows, {len(combined_df.columns)-1} countries")

    return combined_df


def main() -> None:
    """
    Main function to create holiday indicator files for bond and equity futures.

    Returns:
        None
    """
    start_time = time.time()

    hlp.setup_logging('create_holiday_indicators.log')
    logging.info("Starting holiday indicator creation")

    PARAMS = hlp.get_params()

    preprocessed_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_preprocessed_dir'],
        PARAMS['trading_subdir']
    )

    holidays_dir = os.path.join(
        PARAMS['base_dir'],
        PARAMS['data_dir'],
        PARAMS['data_raw_dir'],
        PARAMS['holidays_subdir']
    )

    hlp.mkdir(holidays_dir)

    regions = ['americas', 'europe', 'apac']

    logging.info("Processing bond futures")
    bond_returns_df = combine_regional_returns(
        preprocessed_dir,
        'bond',
        regions,
        PARAMS
    )

    if bond_returns_df is not None:
        logging.info(f"Bond returns tail:\n{bond_returns_df.tail()}")

        bond_holidays_df = create_holiday_indicators(bond_returns_df)
        logging.info(f"Bond holidays tail:\n{bond_holidays_df.tail()}")

        bond_output = os.path.join(holidays_dir, PARAMS['bond_fut_holidays_file'])
        bond_holidays_df.to_csv(bond_output, index=False)
        logging.info(f"Saved bond holiday indicators to {bond_output}")

    logging.info("Processing equity futures")
    equity_returns_df = combine_regional_returns(
        preprocessed_dir,
        'equity',
        regions,
        PARAMS
    )

    if equity_returns_df is not None:
        logging.info(f"Equity returns tail:\n{equity_returns_df.tail()}")

        equity_holidays_df = create_holiday_indicators(equity_returns_df)
        logging.info(f"Equity holidays tail:\n{equity_holidays_df.tail()}")

        equity_output = os.path.join(holidays_dir, PARAMS['equity_fut_holidays_file'])
        equity_holidays_df.to_csv(equity_output, index=False)
        logging.info(f"Saved equity holiday indicators to {equity_output}")

    logging.info("Holiday indicator creation completed")
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
