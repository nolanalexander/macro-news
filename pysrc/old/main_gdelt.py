import logging
import os
import time
import warnings

import pandas as pd
import numpy as np

import gdelt_data.gdelt_helpers as gdelt_helpers
import helpers as hlp

warnings.simplefilter("ignore")

data_dir = os.path.join('data')
read_data_dir = os.path.join(data_dir, 'raw', 'gdelt')
save_dir = os.path.join(data_dir, 'raw', 'gdelt')

wait_hrs = 1
n_cores = 8

if __name__ == '__main__':
    start_time = time.time()
    hlp.setup_logging('main_gdelt.log')
    countries = [
        'United States', 'Canada', 'France', 'Germany', 'United Kingdom', 'Spain', 'Italy', 'Netherlands', 'Sweden', 'Switzerland',
        'Poland', 'Turkey', 'South Africa',
        'China', 'Hong Kong', 'Japan', 'Korea, South', 'Thailand', 'Malaysia', 'Singapore', 'India', 'Taiwan', 'Australia',
        'Brazil',
    ]
    news_sources = []
    
    save_data_fp = os.path.join(save_dir, 'gdelt_processed_data_weighted.csv')

    success = False
    
    while not success:
        try:
            gdelt_helpers.pull_process_gdelt(save_data_fp, read_data_dir,
                                            start_date='2015-02-19', end_date=pd.to_datetime('today') - pd.offsets.BDay(1),
                                            countries=countries, news_sources=news_sources,
                                            include_non_english=True,
                                            min_word_count=100, weight_volume=True, agg_hourly=True,
                                            theme_count_cutoff=None, country_count_cutoff=None,
                                            force_rerun=False, append_only=False,
                                            n_cores=n_cores)
            success = True

        except Exception as e:
            logging.error(f'Error: {e}')
            logging.info(f'Begin waiting for {wait_hrs}hrs before restarting...')
            time.sleep(1*60*60*wait_hrs)
            logging.info('Finished waiting for 1hr')
            success = False

    agg_theme_gdelt_df = gdelt_helpers.aggregate_along_col(save_data_fp, 'Theme')
    agg_theme_gdelt_df.to_csv(os.path.join(save_dir, 'gdelt_processed_data_agg_theme_weighted.csv'))

    hlp.print_completed_time(start_time)
