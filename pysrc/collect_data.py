"""Pull bond and equity futures close prices from Bloomberg (requires xbbg)."""

import logging
import os
import time

import pandas as pd
import numpy as np
from xbbg import blp

import helpers as hlp


PARAMS = hlp.get_params()
DATA_DIR = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'])
hlp.mkdir(DATA_DIR)

START_DATE = '2015-02-18'
END_DATE = 'today'
ROLL_CODE = 'N:05_0_R'

def get_bbg_data(bloomberg_code, flds, start_date=None, end_date=None, drop_flds=False, max_attempts=1):
    """Fetch Bloomberg data for one or more tickers."""
    is_mult_tickers = type(bloomberg_code) in [list, pd.Series, np.array]

    if start_date is None and end_date is None:
        try:
            h1 = blp.bdp(tickers=bloomberg_code, flds=flds)
        except Exception as e:
            logging.error("Error getting Bloomberg details for ", bloomberg_code, ": " + str(e))
            return None
        return h1

    try:
        h1 = blp.bdh(tickers=bloomberg_code, flds=flds, start_date=start_date, end_date=end_date, QuoteType='P')
    except Exception as e:
        logging.error("Error getting Bloomberg details for ", bloomberg_code, ": " + str(e))
        return None

    for i in range(max_attempts):
        is_missing_tickers = is_mult_tickers and len(h1.columns) != len(bloomberg_code)
        if is_missing_tickers:
            miss_codes = pd.Series(bloomberg_code)[~pd.Series(bloomberg_code).isin(h1.columns.get_level_values(0))].to_list()
            h1 = pd.concat([h1] + [get_bbg_data(code, flds, start_date, end_date) for code in miss_codes], axis=1).sort_index()
        else:
            break

    is_missing_tickers = is_mult_tickers and len(h1.columns) != (len(bloomberg_code) if is_mult_tickers else 1)
    if is_missing_tickers:
        miss_codes = pd.Series(bloomberg_code)[~pd.Series(bloomberg_code).isin(h1.columns.get_level_values(0))].to_list()
        if len(miss_codes) == len(bloomberg_code):
            logging.warning('Could not find any of the Bloomberg codes')
        else:
            logging.warning('Could not find the following Bloomberg codes: ' + str(miss_codes))

    if drop_flds and h1.columns.nlevels > 1:
        h1 = h1.droplevel(1, axis=1)

    h1.index.name = 'Date'
    h1.index = pd.to_datetime(h1.index)

    logging.debug("Bloomberg details: " + str(h1))
    return h1


def pull_process_bbg_df(tickers, start_date, end_date, ticker_map):
    """Pull px_last for a list of tickers, rename to ticker_map values, and bfill to business days."""
    bbg_df = pd.DataFrame()
    for ticker in tickers:
        cur_df = get_bbg_data(str(ticker), 'px_last', start_date, end_date)
        bbg_df = pd.concat([bbg_df, cur_df], axis=1)
    bbg_df = bbg_df.droplevel(1, axis=1).rename(columns=ticker_map)[list(ticker_map.values())].ffill()
    bbg_df = bbg_df.reindex(pd.bdate_range(bbg_df.index.min(), bbg_df.index.max()))
    bbg_df.index.name = 'Date'
    return bbg_df


def get_bbg_px_data(bloomberg_code_list, start_date, end_date, ffill=True, price_field='PX_LAST'):
    """Fetch a price field for a list of tickers; optional ffill."""
    price_df = pd.DataFrame()
    for bloomberg_code in bloomberg_code_list:
        cur_bbg_df = get_bbg_data(str(bloomberg_code), price_field, start_date, end_date, drop_flds=True)
        if cur_bbg_df is not None and not cur_bbg_df.empty:
            price_df = pd.concat([price_df, cur_bbg_df], axis=1)
    price_df.index.name = 'date'
    price_df.index = pd.to_datetime(price_df.index)
    if ffill:
        price_df = price_df.ffill()
    return price_df

def collect_bond_fut_close_prices(start_date=START_DATE, end_date=END_DATE, roll_code=ROLL_CODE):
    """Pull bond futures Last_Price per country and write bond_fut_close_prices.csv."""
    logging.info("Collecting bond futures close prices")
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

    logging.info(f"Fetching Last_Price from {start_date} to {end_date} (requires xbbg)")
    price_df = hlp.get_bbg_data(tickers, 'Last_Price', start_date, end_date)
    if price_df is None or price_df.empty:
        logging.error("Failed to fetch bond futures data from Bloomberg")
        return None

    price_df = price_df.rename(columns=country_by_tickers)
    price_df.index.name = 'Date'
    price_df = price_df.droplevel(1, axis=1)

    output_path = os.path.join(DATA_DIR, 'bond_fut_close_prices.csv')
    price_df.to_csv(output_path)
    logging.info(f"Saved {output_path} (shape={price_df.shape}, "
                 f"range={price_df.index.min()} to {price_df.index.max()})")
    return price_df


def collect_equity_fut_close_prices(start_date=START_DATE, end_date=END_DATE, roll_code=ROLL_CODE):
    """Pull equity index futures PX_LAST per country and write equity_fut_close_prices.csv."""
    logging.info("Collecting equity futures close prices")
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

    logging.info(f"Fetching PX_LAST from {start_date} to {end_date} (requires xbbg)")
    close_price_df = hlp.get_bbg_px_data(tickers, start_date, end_date, price_field='PX_LAST')
    if close_price_df is None or close_price_df.empty:
        logging.error("Failed to fetch equity futures data from Bloomberg")
        return None

    close_price_df.columns = [col.replace(f'{roll_code} ', '') for col in close_price_df.columns]
    close_price_df = close_price_df.rename(columns=ticker_to_country)
    close_price_df.index.name = 'Date'

    output_path = os.path.join(DATA_DIR, 'equity_fut_close_prices.csv')
    close_price_df.to_csv(output_path)
    logging.info(f"Saved {output_path} (shape={close_price_df.shape}, "
                 f"range={close_price_df.index.min()} to {close_price_df.index.max()})")
    return close_price_df


def main():
    start_time = time.time()
    hlp.setup_logging('collect_data.log')
    logging.info(f"Collecting bond and equity futures from {START_DATE} to {END_DATE} (roll={ROLL_CODE})")
    logging.info(f"Output dir: {DATA_DIR}")

    bond_fut_df = collect_bond_fut_close_prices()
    equity_fut_df = collect_equity_fut_close_prices()

    if bond_fut_df is not None:
        logging.info(f"bond_fut_close_prices.csv: {bond_fut_df.shape}")
    else:
        logging.error("bond_fut_close_prices.csv: failed")
    if equity_fut_df is not None:
        logging.info(f"equity_fut_close_prices.csv: {equity_fut_df.shape}")
    else:
        logging.error("equity_fut_close_prices.csv: failed")

    hlp.print_completed_time(start_time)


if __name__ == "__main__":
    main()
