import pandas as pd
import numpy as np
import warnings
warnings.simplefilter("ignore")
import time
import os

import gdelt.gdelt_helpers as gdelt_helpers

read_data_dir = '.'
save_dir = './data/processed/'

if __name__ == '__main__':
    countries = [
        'United States', 'Canada', 'France', 'Germany', 'United Kingdom', 'Spain', 'Italy',
        'Russia', 'Poland', 'Turkey', 'South Africa',
        'China', 'Japan', 'Korea, South', 'Thailand', 'Malaysia', 'Singapore', 'India', 'Taiwan', 'Australia',
        'Brazil', 'Mexico'
    ]
    news_sources = []
    
    save_data_fp = os.path.join(save_dir, 'gdelt_processed_data_weighted_test.csv')
    success = gdelt_helpers.pull_process_gdelt(save_data_fp, read_data_dir,
                                    start_date='2015-02-19', end_date=pd.to_datetime('today'),
                                    )
    save_data_fp = os.path.join(save_dir, 'gdelt_processed_data_weighted.csv')
    agg_theme_gdelt_df = gdelt_helpers.aggregate_along_col(save_data_fp, 'Theme')
    agg_theme_gdelt_df.to_csv(os.path.join(save_dir, 'gdelt_processed_data_agg_theme_weighted.csv'))
    