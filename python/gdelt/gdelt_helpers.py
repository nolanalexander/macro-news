import gdelt.base as gdelt
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.simplefilter("ignore")
from multiprocessing import Pool, set_start_method
from functools import partial
import time
import os

import big_data
import multiprocessing_helpers as mp_helpers


def pull_process_gdelt(save_data_filename : str, read_data_dir : str,
                       start_date='2015-02-19', end_date=pd.to_datetime('today'),
                       countries=[], news_sources=[], include_non_english=False, min_word_count=100,
                       weight_volume=False, theme_count_cutoff=None, country_count_cutoff=None,
                       force_rerun=False, append_only=False, n_cores=1):
    print('Starting to pull and process GDELT data')
    start_time = time.time()
    dates = pd.date_range(start=start_date, end=end_date)
    num_dates = len(dates)
    theme_group_df = pd.read_csv(os.path.join(read_data_dir, 'theme_groupings.csv'))
    themes = theme_group_df['Theme'].str.upper()
    fips_df = pd.read_csv(os.path.join(read_data_dir, 'fips_codes.csv', inddex=0))
    fips_series = fips_df.set_index('Name')['FIPS 10-4']
    countries_not_in_fips = np.array(countries)[~pd.Series(countries).isin(fips_series.index)]
    if len(countries_not_in_fips) > 0:
        raise ValueError('The follow countires are not in fips_codes.csv:', pd.Series(countries_not_in_fips).to_list())    
    country_fips = fips_series[countries]
    
    csv_exists = Path(save_data_filename).is_file()
    
    # Logic for force_rerun and append_only options
    if csv_exists and not force_rerun:
        if append_only:
            print('Using append_only mode')
        else:
            print(('Using a warm run, determine which dates have not been pulled yet'))
            proc_dates = big_data.unique_dates_large_csv(save_data_filename)
            dates = dates[~dates.isin(proc_dates)]
    else:
        print('Data file does not exist, creating...')
        proc_df = pd.DataFrame(columns=['Country', 'Narrative', 'Subnarrative', 'Theme', 'Datetime',
                                        'Pos_Sentiment', 'Neg_Sentiment', 'Pos_Volume', 'Neg_Volume', 'Neutral_Volume'])
        proc_df['Datetime'] = pd.to_datetime(proc_df['Datetime'])
        proc_df = proc_df.set_index(['Country', 'Narrative', 'Subnarrative', 'Theme', 'Datetime'])
        proc_df.to_csv(save_data_filename)
        print('Created data file: ' + save_data_filename)
    
    print(f'{num_dates} total dates, need to pull {len(dates)}')
    
    kwargs = {
        'theme_group_df'      : theme_group_df,
        'fips_series'         : fips_series,
        'country_fips'        : country_fips,
        'themes'              : themes,
        'news_sources'        : news_sources,
        'include_non_english' : include_non_english,
        'min_word_count'      : min_word_count,
        'weight_volume'       : weight_volume,
        'theme_count_cutoff'  : theme_count_cutoff,
        'country_count_cutoff' : country_count_cutoff,
    }
    
    if n_cores > 1:
        # Multiprocessing
        def multiprocess_map(func, arr, n_processors, kwargs={}):
            set_start_method('forkserver', force=True)
            pool = mp_helpers.NoDaemonProcessPool(processes=n_processors, maxtasksperchild=1)
            counter = 0
            n = len(arr)
            for cur_proc_df in pool.imap(partial(func, **kwargs), arr):
                cur_proc_df.to_csv(save_data_filename, mode='a', header=False)
                del cur_proc_df
                counter += 1
                print(f'Finished {counter} / {n}')
            pool.close()
            pool.join()
            return True
        print(f'Using {n_cores} cores')
        sucess = multiprocess_map(pull_process_gdelt_on_day, dates, n_cores, kwargs)
    else:
        print('Using 1 core')
        # Single Thread
        for date in dates:
            cur_proc_df = pull_process_gdelt_on_day(date, **kwargs)
            cur_proc_df.to_csv(save_data_filename, mode='a', header=False)
    
    runtime = round((time.time() - start_time)/(60*60), 1)
    print(f'Finished pulling and processing GDELT data in {runtime} hrs')
    
def pull_process_gdelt_on_day(date, theme_group_df, fips_series, 
                              country_fips=[], themes=[], news_sources=[],
                              include_non_english=False, min_word_count=100, weight_volume=False,
                              theme_count_cutoff=None, country_count_cutoff=None, max_attempts=5):
    # print(date)
    
    # Scrape CSV file on GDELT webpage
    gd2 = gdelt.gdelt(version=2, cores=1)
    for i in range(1, max_attempts+1):
        with warnings.catch_warnings(record=True):
            try:
                raw_df = gd2.Search(str(date), table='gkg', coverage=True, output='df')
                if include_non_english:
                    raw_translated_df = gd2.Search([str(date)], table='gkg', coverage=True, output='df', translation=True)
                    raw_df = pd.concat([raw_df, raw_translated_df]).copy()
                    del raw_translated_df
                break
            except:
                if i < max_attempts:
                    print(f'Faled to scrape GDELT data on attempt {i}')
                else:
                    raise ValueError('Failed to scrape GDELT data after {max_attempts} attempts')
                    
    # Parse GDELT data
    raw_df = (raw_df[['GKGRECORDID', 'DATE', 'SourceCommonName', 'V2Locations', 'V2Themes', 'V2Tone']]
              .dropna().set_index('GKGRECORDID').sort_index())
    raw_df['Datetime'] = pd.to_datetime(raw_df['DATE'].astype(int).astype(str), format='%Y%m%d%H%M%S')
    raw_df = raw_df.drop(columns=['DATE'])
    raw_df['Sentiment'] = raw_df['V2Tone'].str.partition(',')[0].astype(float)
    raw_df['Word_Count'] = raw_df['V2Tone'].str.split(',').str[-1].astype(int)
    raw_df = raw_df[raw_df['Word_Count'] >= min_word_count]
    if len(news_sources) > 0:
        raw_df = raw_df[raw_df['SourceCommonName'].isin(news_sources)]
    raw_df = raw_df.groupby(level=0).first() # Ensure GKGRECORDID is unique
    
    # Create lookup tables for filtering
    theme_lookup_df = big_data.create_lookup_df(raw_df.copy(), 'V2Themes', ';', 'GKGRECORDID', 
                                       len_filter_func=(lambda x : x > 0), 
                                       remove_char_offset=True, filter_list=themes)
    theme_lookup_df = theme_lookup_df.rename(columns={
        'V2Themes' : 'Theme', 
        'Count'    : 'Theme_Count', 
        'Weight'   : 'Theme_Weight'
    })
    country_lookup_df = big_data.create_lookup_df(raw_df.copy(), 'V2Locations', ';', 'GKGRECORDID', 
                                         len_filter_func=(lambda x : x == 2), 
                                         remove_char_offset=True, filter_list=country_fips)
    country_lookup_df = country_lookup_df.rename(columns={
        'V2Locations' : 'Country', 
        'Count'    : 'Country_Count', 
        'Weight'   : 'Country_Weight'
    })
    
    if weight_volume:
        theme_lookup_df = theme_lookup_df.drop(columns=['Theme_Countr'])
        country_lookup_df = country_lookup_df.drop(columns=['Country_Count'])
    else:
        if theme_count_cutoff is not None:
            theme_lookup_df = theme_lookup_df[theme_lookup_df['Theme_Count'] > theme_count_cutoff]
        theme_lookup_df = theme_lookup_df.drop(columns=['Theme_Count', 'Theme_Weight'])
        
        if country_count_cutoff is not None:
            country_lookup_df = country_lookup_df[country_lookup_df['Country_Count'] > country_count_cutoff]
        country_lookup_df = country_lookup_df.drop(columns=['Country_Count', 'Country_Weight'])
        
    country_theme_lookup_df = country_lookup_df.merge(theme_lookup_df, on='GKGRECORDID').copy()
    raw_df = (raw_df.drop(columns=['V2Locations', 'V2Themes', 'V2Tone'])
                    .merge(country_theme_lookup_df, left_index=True, right_on='GKGRECORDID')).copy()
    
    del country_theme_lookup_df
    del theme_lookup_df
    del country_lookup_df
    
    raw_df['Country'] = raw_df['Country'].replace(pd.Series(fips_series.index, index=fips_series.values).to_dict())
    
    if weight_volume:
        raw_df['Weight'] = raw_df['Theme_Weight'] * raw_df['Country_Weight']
        raw_df = raw_df.drop(columns=['Theme_Weight', 'Country_Weight'])
        raw_df['Weighted_Sentiment'] = raw_df['Sentiment'] * raw_df['Weight']
        print(raw_df)
    
    # Aggregate avg sentiment and total volume
    pos_sent_raw_df = raw_df[raw_df['Sentiment'] > 0]
    pos_sent_raw_df_grouped = pos_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])
    neg_sent_raw_df = raw_df[raw_df['Sentiment'] < 0]
    neg_sent_raw_df_grouped = neg_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])
    neutral_sent_raw_df = raw_df[raw_df['Sentiment'] == 0]
    neutral_sent_raw_df_grouped = neutral_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])
    
    if weight_volume:
        cur_proc_df = pd.DataFrame({
            'Pos_Sentiment' : pos_sent_raw_df_grouped['Weighted_Sentiment'].sum().copy(),
            'Neg_Sentiment' : neg_sent_raw_df_grouped['Weighted_Sentiment'].sum().copy(),
            'Pos_Volume'    : pos_sent_raw_df_grouped['Weight'].sum().copy(),
            'Neg_Volume'    : neg_sent_raw_df_grouped['Weight'].sum().copy(),
            'Neutral_Volume': neutral_sent_raw_df_grouped['Weight'].sum().copy(),
            }).fillna(0).sort_index()
        print(cur_proc_df)
        
        # Convert sum of weighted sentiment to sentiment volume-weighted by dividing by weighted volume
        is_zero_pos_volume = np.isclose(cur_proc_df['Pos_Volume'], 0)
        cur_proc_df.loc[is_zero_pos_volume, 'Pos_Sentiment'] = 0
        cur_proc_df.loc[~is_zero_pos_volume, 'Pos_Sentiment'] /= cur_proc_df.loc[~is_zero_pos_volume, 'Pos_Volume']
        is_zero_neg_volume = np.isclose(cur_proc_df['Neg_Volume'], 0)
        cur_proc_df.loc[is_zero_neg_volume, 'Neg_Sentiment'] = 0
        cur_proc_df.loc[~is_zero_neg_volume, 'Neg_Sentiment'] /= cur_proc_df.loc[~is_zero_pos_volume, 'Neg_Volume']
    else:
        cur_proc_df = pd.DataFrame({
            'Pos_Sentiment' : pos_sent_raw_df_grouped['Sentiment'].mean().copy(),
            'Neg_Sentiment' : neg_sent_raw_df_grouped['Sentiment'].mean().copy(),
            'Pos_Volume'    : pos_sent_raw_df_grouped['Sentiment'].mean().copy(),
            'Neg_Volume'    : neg_sent_raw_df_grouped['Sentiment'].count().copy(),
            'Neutral_Volume': neutral_sent_raw_df_grouped['Sentiment'].count().copy(),
            }).fillna(0).sort_index()
    del raw_df
    
    cur_proc_df = (cur_proc_df.reset_index().merge(theme_group_df, on='Theme')
                   .set_index(['Country', 'Narrative', 'Subnarrative', 'Theme', 'Datetime'])).sort_index()
    print(cur_proc_df.head())
    return cur_proc_df
    
def aggregate_along_col(gdelt_data_filename : str, col_name : str, chunksize=1e8, save_filename=None):
    '''
    Aggregate along a column by volume-weighting sentiment and adding volume
    '''
    agg_gdelt_df = pd.DataFrame()
    gdelt_head_df = pd.read_csv(gdelt_data_filename, nrows=1)
    index_cols = pd.Series(['Country', 'Narrative', '1`AggregateSubnarrative', 'Theme', 'Datetime', 'Date'])
    index_cols = index_cols[index_cols.isin(gdelt_head_df)].values
    datetime_col = index_cols[pd.Series(index_cols).isin(['Datetime', 'Date'])][0]
    
    for gdelt_df_chunk in pd.read_csv(gdelt_data_filename, index_col=index_cols, parse_dates=[datetime_col], chunksize=chunksize):
        gdelt_df_chunk['Negative_Sentiment_Volume'] = gdelt_df_chunk['Negative_Sentiment'] * gdelt_df_chunk['Negative_Volume']
        gdelt_df_chunk['Positive_Sentiment_Volume'] = gdelt_df_chunk['Positive_Sentiment'] * gdelt_df_chunk['Positive_Volume']
        index_names = np.array(gdelt_df_chunk.index.names)
        filter_names = list(index_names[index_names != col_name])
        volume_colnames = ['Negative_Sentiment_Volume', 'Positive_Sentiment_Volume', 'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']
        agg_gdelt_df_chunk = gdelt_df_chunk.groupby(filter_names)[volume_colnames].sum()
        agg_gdelt_df = pd.concat([agg_gdelt_df, agg_gdelt_df_chunk])
    agg_gdelt_df = agg_gdelt_df.groupby(filter_names).sum()
    agg_gdelt_df['Negative_Sentiment'] = agg_gdelt_df['Negative_Sentiment_Volume'] / agg_gdelt_df['Negative_Volume']
    agg_gdelt_df['Positive_Sentiment'] = agg_gdelt_df['Positive_Sentiment_Volume'] / agg_gdelt_df['Positive_Volume']
    agg_gdelt_df = agg_gdelt_df.drop(columns=['Negative_Sentiment_Volume', 'Positive_Sentiment_Volume'])
    
    if save_filename is not None:
        agg_gdelt_df.to_csv(save_filename)
    return agg_gdelt_df
    
    