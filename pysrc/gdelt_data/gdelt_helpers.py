import gdelt_data.gdelt_lib.base as gdelt
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.simplefilter("ignore")
import multiprocessing as mp
from functools import partial
import time
import os
from tqdm import tqdm

import gdelt_data.big_data as big_data
import gdelt_data.multiprocessing_helpers as mp_helpers

'''
GDELT Docs
http://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf
'''

def print_runtime(start_time):
    runtime = (time.time() - start_time)
    if runtime / 60 < 60:
        print(f'Total Runtime: {round((time.time() - start_time)/60)} mins')
    elif runtime / 60 / 60 < 24:
        print(f'Total Runtime: {round((time.time() - start_time)/60/60, 1)} hrs')
    else:
        print(f'Total Runtime: {round((time.time() - start_time)/60/60/24, 1)} days')

def multiprocess_map(func, arr, n_processors, save_data_fp, start_time, kwargs={}):
    mp.set_start_method('spawn', force=True)
    pool = mp_helpers.NoDaemonProcessPool(processes=n_processors, maxtasksperchild=1)
    # pool = mp.Pool(processes=n_processors, maxtasksperchild=1)
    counter = 0
    n = len(arr)
    for cur_proc_df in pool.imap(partial(func, **kwargs), arr):
        cur_proc_df.reset_index().to_csv(save_data_fp, mode='a', header=False)
        del cur_proc_df
        counter += 1
        print(f'Finished {counter} / {n}')
        print_runtime(start_time)
    pool.close()
    pool.join()
    return True

def pull_process_gdelt(save_data_fp : str, read_data_dir : str,
                       start_date='2015-02-19', end_date=pd.to_datetime('today'),
                       countries=[], news_sources=[], include_non_english=False, min_word_count=100,
                       weight_volume=True, agg_hourly=False,
                       theme_count_cutoff=None, country_count_cutoff=None,
                       force_rerun=False, append_only=False, n_cores=1, multithread_gdelt=False):
    print('Starting to pull and process GDELT data')
    start_time = time.time()
    dates = pd.date_range(start=start_date, end=end_date)
    num_dates = len(dates)
    theme_group_df = pd.read_csv(os.path.join(read_data_dir, 'theme_groupings.csv'))
    themes = theme_group_df['Theme'].str.upper()
    fips_df = pd.read_csv(os.path.join(read_data_dir, 'fips_codes.csv'))
    fips_series = fips_df.set_index('Name')['FIPS 10-4']
    countries_not_in_fips = np.array(countries)[~pd.Series(countries).isin(fips_series.index)]
    if len(countries_not_in_fips) > 0:
        raise ValueError('The follow countires are not in fips_codes.csv:', pd.Series(countries_not_in_fips).to_list())    
    country_fips = fips_series[countries]
    
    csv_exists = Path(save_data_fp).is_file()
    
    # Logic for force_rerun and append_only options
    if csv_exists and not force_rerun:
        if append_only:
            print('Using append_only mode')
        else:
            print('Using a warm run, determine which dates have not been pulled yet')
            proc_dates = big_data.unique_dates_large_csv(save_data_fp)
            dates = dates[~dates.isin(proc_dates)]
    else:
        if not csv_exists:
            print('Data file does not exist, creating...')
        elif force_rerun:
            print('force_rerun set to True, overwritting...')
        proc_df = pd.DataFrame(columns=['Country', 'Theme', 'Datetime',
                                        'Positive_Sentiment', 'Negative_Sentiment', 'Positive_Volume', 'Negative_Volume', 'Neutral_Volume'])
        proc_df['Datetime'] = pd.to_datetime(proc_df['Datetime'])
        proc_df = proc_df.set_index(['Country', 'Theme', 'Datetime'])
        proc_df.to_csv(save_data_fp)
        print('Created/overwrote data file: ' + save_data_fp)
    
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
        'country_count_cutoff': country_count_cutoff,
        'multithread_gdelt'   : multithread_gdelt,
        'agg_hourly'          : agg_hourly,
    }
    
    if n_cores != 1:
        # Multiprocessing
        print(f'Using {n_cores} cores')
        start_time = time.time()
        success = multiprocess_map(pull_process_gdelt_on_day, dates, n_cores, save_data_fp, start_time, kwargs)
    else:
        print('Using 1 core')
        # Single Thread
        for date in tqdm(dates):
            cur_proc_df = pull_process_gdelt_on_day(date, **kwargs)
            cur_proc_df.reset_index().to_csv(save_data_fp, mode='a', header=False)
    
    runtime = round((time.time() - start_time)/(60*60), 1)
    print(f'Finished pulling and processing GDELT data in {runtime} hrs')
    return True
    
def pull_process_gdelt_on_day(date, theme_group_df, fips_series, 
                              country_fips=[], themes=[], news_sources=[],
                              include_non_english=False, min_word_count=100, weight_volume=True,
                              theme_count_cutoff=None, country_count_cutoff=None, max_attempts=5, multithread_gdelt=False,
                              agg_hourly=False):
    # print(date)
    
    # Scrape CSV file on GDELT webpage
    gd2 = gdelt.gdelt(version=2, cores=(-1 if multithread_gdelt else 1))
    for i in range(1, max_attempts+1):
        with warnings.catch_warnings(record=True):
            try:
                raw_df = gd2.Search(str(date), table='gkg', coverage=True, output='df')
            except ValueError as e:
                if 'No objects to concatenate' in str(e):
                    print(f'No GDELT data available for {date} (data gap in GDELT), skipping...')
                    return pd.DataFrame(columns=['Country', 'Theme', 'Datetime',
                                                 'Positive_Sentiment', 'Negative_Sentiment',
                                                 'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']).set_index(['Country', 'Theme', 'Datetime'])
                else:
                    raise
            except Exception as e:
                print('ERROR in try/catch getting raw_df: ', e)
                if i < max_attempts:
                    print(f'Failed to scrape GDELT data on attempt {i}')
                    print('Retrying...')
                    continue
                else:
                    raise ValueError(f'Failed to scrape GDELT data after {max_attempts} attempts')
                
            if include_non_english:
                try:
                    raw_translated_df = gd2.Search([str(date)], table='gkg', coverage=True, output='df', translation=True)
                    raw_translated_df['TranslationInfo'] = raw_translated_df['TranslationInfo'].fillna('unknown_translation')
                    raw_df = pd.concat([raw_df, raw_translated_df]).copy()
                    del raw_translated_df
                except Exception as e:
                    print('ERROR in try/catch getting raw_translated_df: ', e)
                    if i < max_attempts:
                        print(f'Failed to scrape GDELT data on attempt {i}')
                        print('Retrying...')
                        continue
                    else:
                        print('Error in getting translated data, skipping...')
                        continue
                        # raise ValueError(f'Failed to scrape GDELT data after {max_attempts} attempts')
            raw_df = raw_df[~raw_df['DATE'].astype(str).str.contains('[A-Za-z]', na=False)]
            raw_df = raw_df[~raw_df['DATE'].astype(str).str.contains('               ', na=False)]
            raw_df['DATE'] = pd.to_numeric(raw_df['DATE']).ffill()
            raw_df = raw_df.sort_values('DATE').reset_index(drop=True)
            break
                    
    # Parse GDELT data; use V2EnhancedLocations (per-mention character offsets, otherwise same schema as V2Locations)
    enh_loc_col = 'V2EnhancedLocations' if 'V2EnhancedLocations' in raw_df.columns else 'V2Locations'
    raw_df = raw_df[['GKGRECORDID', 'DATE', 'SourceCommonName', enh_loc_col, 'V2Themes', 'V2Tone', 'TranslationInfo']]
    raw_df = raw_df.rename(columns={enh_loc_col: 'V2EnhancedLocations'})
    raw_df = raw_df[~raw_df[['DATE', 'V2EnhancedLocations', 'V2Themes']].isnull().any(axis=1)].set_index('GKGRECORDID').sort_index()
    raw_df['Datetime'] = pd.to_datetime(raw_df['DATE'].astype('int64').astype(str), format='%Y%m%d%H%M%S')
    raw_df = raw_df.drop(columns=['DATE'])
    # V2Tone fields (comma-separated): avg_tone, pos_score, neg_score, polarity, activity_ref_density, group_ref_density, word_count
    v2tone_split_df = raw_df['V2Tone'].str.split(',', expand=True)
    raw_df['Sentiment'] = v2tone_split_df[0].astype(float)
    raw_df['Pos_Score'] = v2tone_split_df[1].astype(float)
    # GKG reports neg_score as a positive magnitude; negate so polarity = pos*vol + neg*vol has sign where large-negative = bad news
    raw_df['Neg_Score'] = -v2tone_split_df[2].astype(float)
    raw_df['Word_Count'] = v2tone_split_df[6].astype(int)
    raw_df = raw_df[raw_df['Word_Count'] >= min_word_count]
    if news_sources is not None and len(news_sources) > 0:
        raw_df = raw_df[raw_df['SourceCommonName'].isin(news_sources)]
    raw_df = raw_df.groupby(level=0).first() # Ensure GKGRECORDID is unique
    
    # Create lookup tables for filtering
    theme_lookup_df = big_data.create_lookup_df(raw_df.copy(), 'V2Themes', ';', 'GKGRECORDID', 
                                       len_filter_func=(lambda x : x > 0), 
                                       remove_char_offset=True, filter_list=themes)
    theme_lookup_df = theme_lookup_df.rename(columns={
        'V2Themes' : 'Theme', 
        'Count'    : 'Theme_Count', 
        'Weight'   : 'Theme_Weight',
    })
    # Extract country FIPS codes from V2EnhancedLocations (split by ';' then take #-field 2 of each location)
    country_fips_df = raw_df[['V2EnhancedLocations']].copy()
    country_fips_df['Country_FIPS'] = big_data.extract_country_fips_from_locations(country_fips_df['V2EnhancedLocations'])
    country_lookup_df = big_data.create_lookup_df(country_fips_df, 'Country_FIPS', ';', 'GKGRECORDID',
                                         len_filter_func=(lambda x : x == 2),
                                         remove_char_offset=False, filter_list=country_fips)
    country_lookup_df = country_lookup_df.rename(columns={
        'Country_FIPS' : 'Country',
        'Count'        : 'Country_Count',
        'Weight'       : 'Country_Weight',
    })
    
    if theme_count_cutoff is not None:
        theme_lookup_df = theme_lookup_df[theme_lookup_df['Theme_Count'] > theme_count_cutoff]
    if country_count_cutoff is not None:
        country_lookup_df = country_lookup_df[country_lookup_df['Country_Count'] > country_count_cutoff]
    
    if weight_volume:
        theme_lookup_df = theme_lookup_df.drop(columns=['Theme_Count'])
        country_lookup_df = country_lookup_df.drop(columns=['Country_Count'])
    else:
        theme_lookup_df = theme_lookup_df.drop(columns=['Theme_Count', 'Theme_Weight'])
        country_lookup_df = country_lookup_df.drop(columns=['Country_Count', 'Country_Weight'])
        
    country_theme_lookup_df = country_lookup_df.merge(theme_lookup_df, on='GKGRECORDID').copy()
    raw_df = (raw_df.drop(columns=['V2EnhancedLocations', 'V2Themes', 'V2Tone'])
                    .merge(country_theme_lookup_df, left_index=True, right_on='GKGRECORDID')).copy()
    
    del country_theme_lookup_df
    del theme_lookup_df
    del country_lookup_df
    
    raw_df['Country'] = raw_df['Country'].replace(pd.Series(fips_series.index, index=fips_series.values).to_dict())
    raw_df['Country'] = raw_df['Country'].replace({'Korea, South': 'South Korea'})

    if weight_volume:
        raw_df['Weight'] = raw_df['Theme_Weight'] * raw_df['Country_Weight']
        raw_df = raw_df.drop(columns=['Theme_Weight', 'Country_Weight'])
        raw_df['Weighted_Pos_Score'] = raw_df['Pos_Score'] * raw_df['Weight']
        raw_df['Weighted_Neg_Score'] = raw_df['Neg_Score'] * raw_df['Weight']

    # Classify article by sign of avg tone; store the per-article pos/neg score (V2Tone fields 1 and 2) for the aggregate
    pos_sent_raw_df = raw_df[raw_df['Sentiment'] > 0].copy()
    pos_sent_raw_df_grouped = pos_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])
    neg_sent_raw_df = raw_df[raw_df['Sentiment'] < 0].copy()
    neg_sent_raw_df_grouped = neg_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])
    neutral_sent_raw_df = raw_df[raw_df['Sentiment'] == 0].copy()
    neutral_sent_raw_df_grouped = neutral_sent_raw_df.groupby(['Country', 'Theme', 'Datetime'])

    if weight_volume:
        cur_proc_df = pd.DataFrame({
            'Positive_Sentiment' : pos_sent_raw_df_grouped['Weighted_Pos_Score'].sum().copy(),
            'Negative_Sentiment' : neg_sent_raw_df_grouped['Weighted_Neg_Score'].sum().copy(),
            'Positive_Volume'    : pos_sent_raw_df_grouped['Weight'].sum().copy(),
            'Negative_Volume'    : neg_sent_raw_df_grouped['Weight'].sum().copy(),
            'Neutral_Volume'     : neutral_sent_raw_df_grouped['Weight'].sum().copy(),
            }).fillna(0).sort_index()
        # cur_proc_df['Volume'] = cur_proc_df['Positive_Volume'] + cur_proc_df['Negative_Volume'] + cur_proc_df['Neutral_Volume']
        
        # Convert sum of weighted sentiment to sentiment volume-weighted by dividing by weighted volume
        is_zero_pos_volume = np.isclose(cur_proc_df['Positive_Volume'], 0)
        cur_proc_df.loc[is_zero_pos_volume, 'Positive_Sentiment'] = 0
        cur_proc_df.loc[~is_zero_pos_volume, 'Positive_Sentiment'] /= cur_proc_df.loc[~is_zero_pos_volume, 'Positive_Volume']
        is_zero_neg_volume = np.isclose(cur_proc_df['Negative_Volume'], 0)
        cur_proc_df.loc[is_zero_neg_volume, 'Negative_Sentiment'] = 0
        cur_proc_df.loc[~is_zero_neg_volume, 'Negative_Sentiment'] /= cur_proc_df.loc[~is_zero_neg_volume, 'Negative_Volume']
    else:
        cur_proc_df = pd.DataFrame({
            'Positive_Sentiment' : pos_sent_raw_df_grouped['Pos_Score'].mean().copy(),
            'Negative_Sentiment' : neg_sent_raw_df_grouped['Neg_Score'].mean().copy(),
            'Positive_Volume'    : pos_sent_raw_df_grouped['Pos_Score'].count().copy(),
            'Negative_Volume'    : neg_sent_raw_df_grouped['Neg_Score'].count().copy(),
            'Neutral_Volume'     : neutral_sent_raw_df_grouped['Sentiment'].count().copy(),
            }).fillna(0).sort_index()
    del raw_df
    
    cur_proc_df = cur_proc_df.sort_index()
    
    if agg_hourly:
        cur_proc_df['Negative_Sentiment_Volume'] = cur_proc_df['Negative_Sentiment'] * cur_proc_df['Negative_Volume']
        cur_proc_df['Positive_Sentiment_Volume'] = cur_proc_df['Positive_Sentiment'] * cur_proc_df['Positive_Volume']
        
        volume_colnames = ['Negative_Sentiment_Volume', 'Positive_Sentiment_Volume', 'Positive_Volume', 'Negative_Volume', 'Neutral_Volume']
        cur_proc_df_hourly = cur_proc_df.reset_index().set_index('Datetime').groupby(['Country', 'Theme'])[volume_colnames].resample('30min').sum().fillna(0)
        
        is_zero_pos_volume_hourly = np.isclose(cur_proc_df_hourly['Positive_Volume'], 0)
        cur_proc_df_hourly.loc[is_zero_pos_volume_hourly, 'Positive_Sentiment'] = 0
        cur_proc_df_hourly.loc[~is_zero_pos_volume_hourly, 'Positive_Sentiment'] = (cur_proc_df_hourly.loc[~is_zero_pos_volume_hourly, 'Positive_Sentiment_Volume'] 
                                                                                    / cur_proc_df_hourly.loc[~is_zero_pos_volume_hourly, 'Positive_Volume'])
        is_zero_neg_volume_hourly = np.isclose(cur_proc_df_hourly['Negative_Volume'], 0)
        cur_proc_df_hourly.loc[is_zero_neg_volume_hourly, 'Negative_Sentiment'] = 0
        cur_proc_df_hourly.loc[~is_zero_neg_volume_hourly, 'Negative_Sentiment'] = (cur_proc_df_hourly.loc[~is_zero_neg_volume_hourly, 'Negative_Sentiment_Volume'] 
                                                                                    / cur_proc_df_hourly.loc[~is_zero_neg_volume_hourly, 'Negative_Volume'])
        cur_proc_df = cur_proc_df.drop(columns=['Negative_Sentiment_Volume', 'Positive_Sentiment_Volume'])
        cur_proc_df_hourly = cur_proc_df_hourly.drop(columns=['Negative_Sentiment_Volume', 'Positive_Sentiment_Volume'])
        cur_proc_df_hourly = cur_proc_df_hourly[cur_proc_df.columns]
        cur_proc_df = cur_proc_df_hourly.copy()
    
    return cur_proc_df

def add_theme_grouping(proc_df, read_data_dir):
    theme_group_df = pd.read_csv(os.path.join(read_data_dir, 'theme_groupings.csv'))
    proc_df = (proc_df.reset_index().merge(theme_group_df, on='Theme')
                   .set_index(['Country', 'Narrative', 'Subnarrative', 'Theme', 'Datetime'])).sort_index()
    return proc_df
    
def aggregate_along_col(gdelt_data_filename : str, col_name : str, chunksize=1e8, save_filename=None):
    '''
    Aggregate along a column by volume-weighting sentiment and adding volume
    '''
    agg_gdelt_df = pd.DataFrame()
    gdelt_head_df = pd.read_csv(gdelt_data_filename, nrows=1)
    index_cols = pd.Series(['Country', 'Narrative', 'Subnarrative', 'Theme', 'Datetime', 'Date'])
    index_cols = index_cols[index_cols.isin(gdelt_head_df)].values
    datetime_col = index_cols[pd.Series(index_cols).isin(['Datetime', 'Date'])][0]
    index_cols = list(index_cols)
    
    for gdelt_df_chunk in pd.read_csv(gdelt_data_filename, parse_dates=[datetime_col], chunksize=chunksize):
        gdelt_df_chunk = gdelt_df_chunk.set_index(index_cols)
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
    
    