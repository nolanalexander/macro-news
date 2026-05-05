"""
Data Collection Script for Event Study
Generates: bond_fut_close_prices.csv, equity_fut_close_prices.csv

This script pulls data from Bloomberg using xbbg.
Note: Requires Bloomberg terminal access to run.

Code extracted from:
- pysrc/notebook/eom_bond_portfolio_backtest.ipynb
- pysrc/notebook/overnight_eq_futures.ipynb
- pysrc/helpers.py
"""

import pandas as pd
import os
import logging

# Import helpers directly (collect_data.py is in same directory)
import helpers as hlp

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Directory setup (data is one level up from pysrc)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
hlp.mkdir(DATA_DIR)

# Date range for data collection
START_DATE = '2024-01-01'
END_DATE = 'today'
ROLL_CODE = 'N:03_0_R'


def collect_bond_fut_close_prices(start_date=START_DATE, end_date=END_DATE, roll_code=ROLL_CODE):
    """
    Collect bond futures close prices from Bloomberg.

    This function pulls Last_Price for major bond futures contracts across multiple countries.
    The data is saved to 'bond_fut_close_prices.csv' with country names as columns.

    Source: pysrc/notebook/eom_bond_portfolio_backtest.ipynb (get_fi_price_data function)

    Args:
        start_date: Start date for data collection
        end_date: End date for data collection
        roll_code: Roll specification for futures (default: 'N:03_0_R' for 3-day roll before first notice)

    Returns:
        DataFrame with bond futures close prices by country
    """
    logging.info("=" * 80)
    logging.info("COLLECTING BOND FUTURES CLOSE PRICES")
    logging.info("=" * 80)

    # Map of futures tickers to countries
    tickers_by_country = {
        'Australia'     : 'XM',
        'Japan'         : 'JB',
        'Korea'         : 'KAA',
        'United States' : 'TY',
        'Germany'       : 'RX',
        'France'        : 'OAT',
        'Italy'         : 'IK',
        'UK'            : 'G ',
        'Canada'        : 'CN',
    }

    tickers = []
    for country, ticker_head in tickers_by_country.items():
        full_ticker = f'{ticker_head}1 {roll_code} Comdty'
        tickers.append(full_ticker)
        logging.info(f"  {country:15s} -> {full_ticker}")

    country_by_tickers = {f'{ticker_head}1 {roll_code} Comdty': country
                          for country, ticker_head in tickers_by_country.items()}

    logging.info(f"\nFetching data from {start_date} to {end_date}...")
    logging.info("NOTE: This requires Bloomberg terminal access via xbbg")

    price_df = hlp.get_bbg_data(tickers, 'Last_Price', start_date, end_date)

    if price_df is None or price_df.empty:
        logging.error("Failed to fetch bond futures data from Bloomberg")
        return None

    price_df = price_df.rename(columns=country_by_tickers)
    price_df.index.name = 'Date'
    price_df = price_df.droplevel(1, axis=1)

    output_path = os.path.join(DATA_DIR, 'bond_fut_close_prices.csv')
    price_df.to_csv(output_path)
    logging.info(f"\nSaved to: {output_path}")
    logging.info(f"Shape: {price_df.shape}")
    logging.info(f"Date range: {price_df.index.min()} to {price_df.index.max()}")

    return price_df


def collect_equity_fut_close_prices(start_date=START_DATE, end_date=END_DATE, roll_code=ROLL_CODE):
    """
    Collect equity futures close/settle prices from Bloomberg.

    This function pulls PX_LAST (settle/close price) for equity index futures across
    multiple countries. The data is used for overnight vs intraday return analysis.
    The data is saved to 'equity_fut_close_prices.csv' with country names as columns.

    Source: pysrc/notebook/overnight_eq_futures.ipynb

    Args:
        start_date: Start date for data collection
        end_date: End date for data collection
        roll_code: Roll specification for futures (default: 'N:03_0_R' for 3-day roll before first notice)

    Returns:
        DataFrame with equity futures close prices by country
    """
    logging.info("=" * 80)
    logging.info("COLLECTING EQUITY FUTURES CLOSE PRICES")
    logging.info("=" * 80)

    # Read reference data to get tickers
    ref_data_path = os.path.join(DATA_DIR, 'equity_fut_refdata.csv')
    if not os.path.exists(ref_data_path):
        logging.error(f"Missing reference file: {ref_data_path}")
        logging.error("Please copy equity_fut_refdata.csv to data_collection/data/")
        return None

    ref_df = pd.read_csv(ref_data_path)

    # Build tickers with roll codes and create mapping to countries
    tickers = []
    ticker_to_country = {}
    for _, row in ref_df.iterrows():
        ticker = row['Future']
        ticker_with_rollcode = ticker.rsplit(maxsplit=1)[0] + f' {roll_code} ' + ticker.rsplit(maxsplit=1)[1]
        tickers.append(ticker_with_rollcode)
        # Map ticker to country name (already in proper case in reference file)
        ticker_to_country[ticker] = row['Country']
        logging.info(f"  {row['Country']:15s} -> {ticker}")

    logging.info(f"\nFetching PX_LAST data from {start_date} to {end_date}...")
    logging.info("NOTE: This requires Bloomberg terminal access via xbbg")

    # Fetch close/settle prices from Bloomberg
    close_price_df = hlp.get_bbg_px_data(tickers, start_date, end_date, price_field='PX_LAST')

    if close_price_df is None or close_price_df.empty:
        logging.error("Failed to fetch equity futures data from Bloomberg")
        return None

    # Remove roll code from column names
    close_price_df.columns = [col.replace(f'{roll_code} ', '') for col in close_price_df.columns]

    # Rename columns from tickers to country names
    close_price_df = close_price_df.rename(columns=ticker_to_country)
    close_price_df.index.name = 'Date'

    # Save to CSV
    output_path = os.path.join(DATA_DIR, 'equity_fut_close_prices.csv')
    close_price_df.to_csv(output_path)
    logging.info(f"\nSaved to: {output_path}")
    logging.info(f"Shape: {close_price_df.shape}")
    logging.info(f"Date range: {close_price_df.index.min()} to {close_price_df.index.max()}")

    return close_price_df


def main():
    """Main function to collect all datasets."""
    logging.info("=" * 80)
    logging.info("EVENT STUDY DATA COLLECTION")
    logging.info("=" * 80)
    logging.info(f"Start Date: {START_DATE}")
    logging.info(f"End Date: {END_DATE}")
    logging.info(f"Roll Code: {ROLL_CODE}")
    logging.info(f"Output Directory: {DATA_DIR}")
    logging.info("=" * 80)
    logging.info("\nWARNING: This script requires Bloomberg terminal access.")
    logging.info("It will fail without xbbg and an active Bloomberg connection.\n")

    # Collect all datasets
    try:
        # 1. Bond futures close prices
        bond_fut_df = collect_bond_fut_close_prices()

        # 2. Equity futures close prices
        equity_fut_df = collect_equity_fut_close_prices()

        # Summary
        logging.info("\n" + "=" * 80)
        logging.info("DATA COLLECTION COMPLETE")
        logging.info("=" * 80)

        if bond_fut_df is not None:
            logging.info(f"bond_fut_close_prices.csv: {bond_fut_df.shape}")
        else:
            logging.error(f"bond_fut_close_prices.csv: FAILED")

        if equity_fut_df is not None:
            logging.info(f"equity_fut_close_prices.csv: {equity_fut_df.shape}")
        else:
            logging.error(f"equity_fut_close_prices.csv: FAILED")

        logging.info("=" * 80)

    except Exception as e:
        logging.error(f"Error during data collection: {str(e)}")
        logging.exception("Full traceback:")
        raise


if __name__ == "__main__":
    main()
