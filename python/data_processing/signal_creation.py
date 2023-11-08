import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from statsmodels.regression.rolling import RollingOLS

from naive_backtest_framework.data_processing.data_cleaning import unstack_on_one_col
from naive_backtest_framework.utils.utils import mkdir, filter_zeros, cont_to_binary

'''
Creates the signals to test
'''

'''
Divides two series replacing 0/0 and n/0 with 0
'''
def div_handle_0(numerator : pd.Series, denominator : pd.Series):
    numerator, denominator = numerator.copy(), denominator.copy()
    denominator[np.isclose(numerator, 0) & np.isclose(denominator, 0)] = 1 # handles 0 / 0
    ratio = numerator / denominator
    ratio = ratio.replace([np.inf, -np.inf], 0)
    return ratio

'''
Calculates a rolling zscore for a series indexed by date or each column in a dataframe
x : a series of dataframe to compute the ts zscore
window : the rolling window of the zscore
shift : boolean of whether to shift and not include the current value in the sample used
        to calculate the sample mean and standard deviation
'''
def ts_zscore(x : pd.Series, window : int, shift=True) -> pd.Series:
    sample_x = x if not shift else x.shift()
    zscore_numerator = x - sample_x.rolling(window, min_periods=int(window*0.9)).mean()
    zscore_denominator = sample_x.rolling(window, min_periods=int(window*0.9)).std()
    zscore_x = div_handle_0(zscore_numerator, zscore_denominator)
    return zscore_x

'''
Calculates a cross-sectional zscore for a series indexed by tickers.
x : a series indexed by tickers
mean_0 : whether the mean is 0
exclude_self : a boolean of whether to include the ticker value itself in the sample
               used to calculate the sample mean and standard deviation
'''
def xs_zscore(x : pd.Series, mean_0=False, exclude_self=True) -> pd.Series:
    x_df = pd.DataFrame([x] * len(x), index=x.index, columns=x.index, dtype=float)
        
    if exclude_self:
        np.fill_diagonal(x_df.values, np.nan)

    zscore_numerator = x - (x_df.mean(1) if not mean_0 else 0)
    zscore_denominator = x_df.std(1)
    
    zscore_x = div_handle_0(zscore_numerator, zscore_denominator)
    return zscore_x
    
'''
Run a regression through x-axis as time, y-axis as ts, calculate the slope,
determines if trending up/down
'''
# TODO: Speed up rolling beta calculation
def ts_slope(ts):
    x = np.vstack([np.arange(len(ts)), np.ones(len(ts))]).T
    betas = np.linalg.inv(x.T @ x) @ x.T @ ts.values
    return betas[0]

def ts_slope_sd(ts):
    x = np.vstack([np.arange(len(ts)), np.ones(len(ts))]).T
    return np.sqrt((ts.std()**2 * np.linalg.inv(x.T @ x))[0][0])
'''
Proportion of positive among non-zero values
'''
def prop_pos(x : pd.Series) -> pd.Series:
    return (x > 0).sum() / sum(~np.isclose(x, 0))

'''
Calculates a streak of consecutive wins as positive count, and consecutive
losses as a negative value. When there is only one in the streak, the streak is 0. 
When there are two of the same signs in a row, that is a streak of +/-1. 
Three of the same sign is a streak of +/-2.
'''
def streak(x : pd.Series) -> pd.Series:
    x_0_ffill = x.replace(to_replace=0, method='ffill').copy()
    return x.groupby((x_0_ffill != x_0_ffill.shift()).cumsum().values).cumsum().replace([-1,1],0)

'''
Conditions a signal on a boolean condition (e.g. signal only works when high vol)
signal_df : the signals multiindexed by (Date, Ticker) 
condition_srs : a series multiindexed by (Date, Ticker) of 1s and 0s for whether to turn each signal on/off when it meets a condition
condition_name : the name of the condition to append to the name of the signal
'''
def condition_signals(signal_df : pd.DataFrame, condition_srs : pd.Series, condition_name : str):
    cond_signal_df = (signal_df.multiply(condition_srs, axis=0)).copy()
    cond_signal_df.columns = [signal+'_'+condition_name for signal in signal_df.columns]
    return cond_signal_df
'''
Given the standard deviation of a halfnormal distribution, returns the underlying normal
distributino standard deviation.
'''
def halfnormal_sd(sd):
    return sd * np.sqrt(np.pi/(np.pi-2))
    
'''
Creates the signals
assets_df : a dataframe with a multiindex of (Date, Ticker)
zscore_window : the window to use to calculate the zscore of signals that are not inherently calculated with a window
'''       
def create_signals(assets_df, universe_name='', save_filepath='.', save_csv=True, zscore_window=63, add_cond_signals=False) -> pd.DataFrame:
    start_time = time.time()
    assets_df = assets_df.copy()
    if assets_df.index[0] != 0: # If index is not 0, 1, 2, 3, ...
        assets_df = assets_df.reset_index()
    assets_df = assets_df.set_index(['Date', 'Ticker']).sort_values(['Date', 'Ticker']).copy()
    signal_df = pd.DataFrame(index=assets_df.index.copy())
    windows = np.array([5, 10, 21, 63, 126, 252])
    
    # Intermediate variables
    assets_df['Chg'] = assets_df.groupby('Ticker')['Adj Close'].pct_change()
    assets_df['close_1lag'] = assets_df.groupby('Ticker')['Close'].shift(1)
    assets_df['overnight_chg'] =assets_df['Open']/assets_df['close_1lag']-1
    assets_df['intraday_chg'] = (assets_df['Close'] - assets_df['Open']) / assets_df['Open']
    assets_df['true_range'] = ((assets_df[['High','close_1lag']].max(axis=1)) - (assets_df[['Low','close_1lag']].min(axis=1))) / assets_df['Close']
    assets_df['true_range_chg'] = assets_df['true_range'].pct_change()
    assets_df['vol_21d'] = assets_df.groupby('Ticker')['Chg'].rolling(21, min_periods=int(21*0.9)).std().droplevel(level=0)
    assets_df['volume_chg'] = assets_df['Volume'].pct_change()
    assets_df['vol_21d_MA_200d'] = assets_df.groupby('Ticker')['vol_21d'].rolling(200, min_periods=int(200*0.9)).mean().droplevel(level=0)
    assets_df['vol_21d_SD_200d'] = assets_df.groupby('Ticker')['vol_21d'].rolling(200, min_periods=int(200*0.9)).std().droplevel(level=0)
    assets_df['true_range_SD_63d'] = assets_df.groupby('Ticker')['true_range'].rolling(63, min_periods=int(63*0.9)).std().droplevel(level=0)
    assets_df['volume_MA_63d'] = assets_df.groupby('Ticker')['Volume'].rolling(63, min_periods=int(63*0.9)).mean().droplevel(level=0)
    assets_df['volume_SD_63d'] = assets_df.groupby('Ticker')['Volume'].rolling(63, min_periods=int(63*0.9)).std().droplevel(level=0)
    
    assets_df['is_up'] = assets_df['Chg'] > 0
    assets_df['intraday_is_up'] = assets_df['intraday_chg'] > 0
    assets_df['overnight_is_up'] = assets_df['overnight_chg'] > 0
    assets_df['not_zero'] = ~np.isclose(assets_df['Chg'], 0)
    assets_df['intraday_not_zero'] = ~np.isclose(assets_df['intraday_chg'], 0)
    assets_df['overnight_not_zero'] = ~np.isclose(assets_df['overnight_chg'], 0)
    assets_df['up_down'] = cont_to_binary(assets_df['Chg'])
    assets_df['streak'] = assets_df.groupby('Ticker')['up_down'].apply(streak)
    
    assets_df['close_in_range_raw'] = ((((assets_df['Close'] - assets_df[['Low','close_1lag']].min(axis=1)) / 
                                         ((assets_df[['High','close_1lag']].max(axis=1)) - (assets_df[['Low','close_1lag']].min(axis=1)))) - 0.5) * 2).copy()
    
    p_bar = tqdm(windows)
    for window in p_bar:
        p_bar.set_description(f'Processing {universe_name} window {window}d intermediate values')
        cur_assets_df = pd.DataFrame(index=assets_df.index)
        
        # Intermediate variables
        # cur_assets_df[f'price_MA_{window}d'] = assets_df.groupby('Ticker')['Adj Close'].rolling(window, min_periods=int(window*0.9)).mean().droplevel(level=0).copy()
        cur_assets_df[f'price_MA_{window}d_1lag'] = assets_df.groupby('Ticker')['Adj Close'].shift().rolling(window, min_periods=int(window*0.9)).mean().copy()
        cur_assets_df[f'price_SD_{window}d_1lag'] = assets_df.groupby('Ticker')['Adj Close'].shift().rolling(window, min_periods=int(window*0.9)).std().copy()
        
        cur_assets_df[f'mom_{window}d'] = assets_df.groupby('Ticker')['Chg'].rolling(window, min_periods=int(window*0.9)).mean().droplevel(0).copy()
        cur_assets_df[f'mom_SD_{window}d_1lag'] = assets_df.groupby('Ticker')['Chg'].shift().rolling(window, min_periods=int(window*0.9)).std().copy()
        cur_assets_df[f'overnight_mom_{window}d'] = assets_df.groupby('Ticker')['overnight_chg'].rolling(window, min_periods=int(window*0.9)).mean().droplevel(0).copy()
        cur_assets_df[f'overnight_mom_SD_{window}d_1lag'] = assets_df.groupby('Ticker')['overnight_chg'].shift().rolling(window, min_periods=int(window*0.9)).std().copy()
        cur_assets_df[f'intraday_mom_{window}d'] = assets_df.groupby('Ticker')['intraday_chg'].rolling(window, min_periods=int(window*0.9)).mean().droplevel(0).copy()
        cur_assets_df[f'intraday_mom_SD_{window}d_1lag'] = assets_df.groupby('Ticker')['intraday_chg'].shift().rolling(window, min_periods=int(window*0.9)).std().copy()
        
        cur_assets_df[f'up_count_{window}d'] = assets_df.groupby('Ticker')['is_up'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'nonzero_count_{window}d'] = assets_df.groupby('Ticker')['not_zero'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'prop_up_{window}d'] = cur_assets_df[f'up_count_{window}d'] / cur_assets_df[f'nonzero_count_{window}d']
        cur_assets_df[f'up_count_SD_{window}d'] = np.sqrt(cur_assets_df[f'prop_up_{window}d'] * (1-cur_assets_df[f'prop_up_{window}d']) * window)
        cur_assets_df[f'intraday_up_count_{window}d'] = assets_df.groupby('Ticker')['intraday_is_up'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'intraday_nonzero_count_{window}d'] = assets_df.groupby('Ticker')['intraday_not_zero'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'intraday_prop_up_{window}d'] = cur_assets_df[f'intraday_up_count_{window}d'] / cur_assets_df[f'intraday_nonzero_count_{window}d']
        cur_assets_df[f'intraday_up_count_SD_{window}d'] = np.sqrt(cur_assets_df[f'intraday_prop_up_{window}d'] * (1-cur_assets_df[f'intraday_prop_up_{window}d']) * window)
        cur_assets_df[f'overnight_up_count_{window}d'] = assets_df.groupby('Ticker')['overnight_is_up'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'overnight_nonzero_count_{window}d'] = assets_df.groupby('Ticker')['overnight_not_zero'].rolling(window, min_periods=int(window*0.9)).sum().droplevel(0).copy()
        cur_assets_df[f'overnight_prop_up_{window}d'] = cur_assets_df[f'overnight_up_count_{window}d'] / cur_assets_df[f'overnight_nonzero_count_{window}d']
        cur_assets_df[f'overnight_up_count_SD_{window}d'] = np.sqrt(cur_assets_df[f'overnight_prop_up_{window}d'] * (1-cur_assets_df[f'overnight_prop_up_{window}d']) * window)
        
        cur_assets_df[f'ts_slope_{window}d_raw'] = assets_df.groupby(['Ticker'])['Chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope).droplevel(level=0).copy()
        cur_assets_df[f'ts_slope_SD_{window}d'] = assets_df.groupby(['Ticker'])['Chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope_sd).droplevel(level=0).copy()
        cur_assets_df[f'intraday_ts_slope_{window}d_raw'] = assets_df.groupby(['Ticker'])['intraday_chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope).droplevel(level=0).copy()
        cur_assets_df[f'intraday_ts_slope_SD_{window}d'] = assets_df.groupby(['Ticker'])['intraday_chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope_sd).droplevel(level=0).copy()
        cur_assets_df[f'overnight_ts_slope_{window}d_raw'] = assets_df.groupby(['Ticker'])['overnight_chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope).droplevel(level=0).copy()
        cur_assets_df[f'overnight_ts_slope_SD_{window}d'] = assets_df.groupby(['Ticker'])['overnight_chg'].rolling(window, min_periods=int(window*0.9)).apply(ts_slope_sd).droplevel(level=0).copy()
        
        assets_df = pd.concat([assets_df, cur_assets_df.copy()], axis=1)
    del cur_assets_df
    
    # Non window-dependent signals
    signal_df['mom_1d'] = (assets_df['Chg'] / assets_df[f'mom_SD_{zscore_window}d_1lag']).copy()
    signal_df['overnight_mom_1d'] = (assets_df['overnight_chg'] / assets_df[f'overnight_mom_SD_{zscore_window}d_1lag']).copy()
    signal_df['intraday_mom_1d'] = (assets_df['intraday_chg'] / assets_df[f'intraday_mom_SD_{zscore_window}d_1lag']).copy()
    signal_df['close_in_range'] = div_handle_0(assets_df['close_in_range_raw'], assets_df['close_in_range_raw'].groupby('Ticker').shift().rolling(zscore_window).std()).copy()
    signal_df['streak'] = (assets_df['streak'] / assets_df.groupby('Ticker')['streak'].shift().rolling(zscore_window).std()).copy()
    for window in [5, 252]:
        signal_df[f'price_diff_MA_{window}d'] = ((assets_df['Adj Close'] - assets_df[f'price_MA_{window}d_1lag']) 
                                                 / assets_df[f'price_SD_{window}d_1lag']).copy()
    signal_df = signal_df.astype('float32')
    
    p_bar = tqdm(windows)
    for window in p_bar:
        p_bar.set_description(f'Processing {universe_name} window {window}d signals')
        cur_signal_df = pd.DataFrame(index=signal_df.index)
        # Window-dependent signals
        cur_signal_df[f'mom_{window}d'] = ((assets_df[f'mom_{window}d'] - 0) 
                                           / assets_df[f'mom_SD_{window}d_1lag']).copy()
        # winrate has 80% corr for 63-252d
        cur_signal_df[f'winrate_diff_half_{window}d'] = div_handle_0((assets_df[f'prop_up_{window}d'] - 0.5) * window, 
                                                                     assets_df[f'up_count_SD_{window}d']).copy()
        # ts_slope has 80% corr to intraday ts_slop
        cur_signal_df[f'ts_slope_{window}d'] = ((assets_df[f'ts_slope_{window}d_raw'] - 0) 
                                                / assets_df[f'ts_slope_SD_{window}d']).copy()
        
        cur_signal_df[f'intraday_mom_{window}d'] = ((assets_df[f'intraday_mom_{window}d'] - 0) 
                                                         / assets_df[f'intraday_mom_SD_{window}d_1lag']).copy()
        cur_signal_df[f'intraday_winrate_diff_half_{window}d'] = div_handle_0((assets_df[f'intraday_prop_up_{window}d'] - 0.5) * window, 
                                                                              assets_df[f'intraday_up_count_SD_{window}d']).copy()
        cur_signal_df[f'intraday_ts_slope_{window}d'] = ((assets_df[f'intraday_ts_slope_{window}d_raw'] - 0) 
                                                          / assets_df[f'intraday_ts_slope_SD_{window}d']).copy()
        
        cur_signal_df[f'overnight_mom_{window}d'] = ((assets_df[f'overnight_mom_{window}d'] - 0) 
                                                     / assets_df[f'overnight_mom_SD_{window}d_1lag']).copy()
        cur_signal_df[f'overnight_winrate_diff_half_{window}d'] = div_handle_0((assets_df[f'overnight_prop_up_{window}d'] - 0.5) * window, 
                                                                               assets_df[f'overnight_up_count_SD_{window}d']).copy()
        cur_signal_df[f'overnight_ts_slope_{window}d'] = ((assets_df[f'overnight_ts_slope_{window}d_raw'] - 0) 
                                                          / assets_df[f'overnight_ts_slope_SD_{window}d']).copy()
        
        signal_df = pd.concat([signal_df, cur_signal_df.astype('float32').copy()], axis=1)
    del cur_signal_df
    signal_df = signal_df.groupby('Ticker').apply(drop_first_n_rows, n=252).droplevel(level=0).dropna(how='all')
    
    if add_cond_signals:
        
        # Creates the conditioned versions of all of the signals in signal_df
        vol_zscore_ts = div_handle_0(assets_df['vol_21d'] - assets_df['vol_21d_MA_200d'], assets_df['vol_21d_SD_200d']
                                     ).groupby('Ticker').apply(drop_first_n_rows, n=252).dropna().droplevel(0).copy()
        high_vol_ts_cond_srs        = vol_zscore_ts > 1
        low_vol_ts_cond_srs         = vol_zscore_ts < 1
        volume_zscore_ts = div_handle_0(assets_df['Volume'] - assets_df['volume_MA_63d'], assets_df['volume_SD_63d']
                                        ).groupby('Ticker').apply(drop_first_n_rows, n=252).dropna().droplevel(0).copy()
        high_volume_ts_cond_srs     = volume_zscore_ts > 1
        low_volume_ts_cond_srs      = volume_zscore_ts < 1
        
        vol_zscore_xs = assets_df['vol_21d'].groupby('Ticker').apply(drop_first_n_rows, n=252).droplevel(0).groupby('Date').apply(xs_zscore)
        volume_zscore_xs = assets_df['Volume'].groupby('Ticker').apply(drop_first_n_rows, n=252).droplevel(0).groupby('Date').apply(xs_zscore)
        
        del assets_df
        
        high_vol_xs_cond_srs        = (vol_zscore_xs > 1)
        low_vol_xs_cond_srs         = (vol_zscore_xs < 1)
        high_volume_xs_cond_srs     = (volume_zscore_xs > 1)
        low_volume_xs_cond_srs      = (volume_zscore_xs < 1)
        
        high_vol_ts_cond_signal_df        = condition_signals(signal_df, high_vol_ts_cond_srs, 'cond_high_vol_ts')
        low_vol_ts_cond_signal_df         = condition_signals(signal_df, low_vol_ts_cond_srs, 'cond_low_vol_ts')
        high_volume_ts_cond_signal_df     = condition_signals(signal_df, high_volume_ts_cond_srs, 'cond_high_volume_ts')
        low_volume_ts_cond_signal_df      = condition_signals(signal_df, low_volume_ts_cond_srs, 'cond_low_volume_ts')
        
        high_vol_xs_cond_signal_df        = condition_signals(signal_df, high_vol_xs_cond_srs, 'cond_high_vol_xs')
        low_vol_xs_cond_signal_df         = condition_signals(signal_df, low_vol_xs_cond_srs, 'cond_low_vol_xs')
        high_volume_xs_cond_signal_df     = condition_signals(signal_df, high_volume_xs_cond_srs, 'cond_high_volume_xs')
        low_volume_xs_cond_signal_df      = condition_signals(signal_df, low_volume_xs_cond_srs, 'cond_low_volume_xs')
        
        signal_df = pd.concat([signal_df, high_vol_ts_cond_signal_df, low_vol_ts_cond_signal_df,
                               high_volume_ts_cond_signal_df, low_volume_ts_cond_signal_df,
                               high_vol_xs_cond_signal_df, low_vol_xs_cond_signal_df,
                               high_volume_xs_cond_signal_df, low_volume_xs_cond_signal_df,
                               ], axis=1)
    else:
        del assets_df
    
    signal_df = signal_df.sort_values(['Ticker', 'Date'])
    if save_csv:
        signal_df.to_csv(save_filepath+universe_name+'/'+universe_name+'_zscore_signals_data.csv')
    
    print(f'Create {universe_name} signals runtime:', round((time.time() - start_time)/60), 'mins')
    return signal_df

def wr_avg(assets_df, window1, window2):
    signal_df = pd.DataFrame(index=assets_df.index.copy())
    signal_df['Chg'] = assets_df.groupby('Ticker')['Adj Close'].pct_change()
    signal_df['is_up'] = signal_df['Chg'] > 0
    signal_df['not_zero'] = ~np.isclose(signal_df['Chg'], 0)
    signal_df[f'up_count_{window1}d'] = signal_df.groupby('Ticker')['is_up'].rolling(window1, min_periods=int(window1*0.9)).sum().droplevel(0).copy()
    signal_df[f'nonzero_count_{window1}d'] = signal_df.groupby('Ticker')['not_zero'].rolling(window1, min_periods=int(window1*0.9)).sum().droplevel(0).copy()
    signal_df[f'prop_up_{window1}d'] = signal_df[f'up_count_{window1}d'] / signal_df[f'nonzero_count_{window1}d']
    signal_df[f'up_count_{window2}d'] = signal_df.groupby('Ticker')['is_up'].rolling(window2, min_periods=int(window2*0.9)).sum().droplevel(0).copy()
    signal_df[f'nonzero_count_{window2}d'] = signal_df.groupby('Ticker')['not_zero'].rolling(window2, min_periods=int(window2*0.9)).sum().droplevel(0).copy()
    signal_df[f'prop_up_{window2}d'] = signal_df[f'up_count_{window2}d'] / signal_df[f'nonzero_count_{window2}d']
    signal_df[f'avg_winrate_{window1}d_{window2}d'] = (signal_df[f'prop_up_{window1}d'] + signal_df[f'prop_up_{window2}d']) / 2
    return signal_df[f'avg_winrate_{window1}d_{window2}d']

def create_indiv_signal(signal_name, signal_func, signal_func_kwargs, assets_df, universe_name='', save_filepath='.', save_csv=True):
    signal_df = pd.DataFrame(index=assets_df.index.copy())
    signal_df[signal_name] = signal_func(assets_df, **signal_func_kwargs)
    signal_df = signal_df.astype('float32')
    signal_df = signal_df.groupby('Ticker').apply(drop_first_n_rows, n=252).droplevel(level=0).dropna(how='all')
    signal_df = signal_df.sort_values(['Ticker', 'Date'])
    if save_csv:
        signal_df.to_csv(save_filepath+universe_name+'/'+universe_name+f'_zscore_{signal_name}_signal_data.csv')
    return signal_df

def drop_first_n_rows(x : pd.Series, n=1):
    return x.iloc[n:]

def create_returns_data(assets_df, universe_name='', save_filepath='.', save_csv=True) -> pd.DataFrame:
    assets_df['Chg'] = assets_df.groupby('Ticker')['Adj Close'].pct_change()
    assets_returns_df = assets_df.groupby('Ticker')[['Chg']].apply(drop_first_n_rows).droplevel(level=0)
    if save_csv:
        universe_filepath = save_filepath+'/'+universe_name+'/'
        mkdir(universe_filepath)
        assets_returns_df.to_csv(universe_filepath+universe_name+'_returns_data.csv', index=True)
    return assets_returns_df

def filter_top_yearly_and_price(signal_df, rets_df, start_year, end_year, top_cutoff, min_trade_price=10, max_trade_price=60,
                                universe_name='', save_filepath='.', save_signal_filename_ending='zscore_signals_data',
                                filter_filepath='Data/Filter/', save_csv=True) -> pd.DataFrame:
    signal_df = signal_df.dropna(how='all').sort_index().copy()
    rets_df = rets_df.sort_index()
    filt_signal_df, filt_rets_df = pd.DataFrame(), pd.DataFrame()
    unadj_price_df = pd.read_csv(filter_filepath+'price1500_unadj.csv', index_col=['Tickers', 'Date'], parse_dates=True).sort_index()
    unadj_price_df.index.names = ['Ticker', 'Date']
    for year in range(start_year, end_year+1):
        cur_cap_df = pd.read_csv(filter_filepath+f'cap{year}.csv', index_col=0)
        top_cap_tickers = cur_cap_df.iloc[:top_cutoff]['Ticker'].values
        cur_unadj_price_df = unadj_price_df[unadj_price_df.index.get_level_values('Date').year == year]
        tradable_tickers = cur_unadj_price_df[(cur_unadj_price_df['close'] >= min_trade_price) & 
                                              (cur_unadj_price_df['close'] <= max_trade_price)].index.get_level_values('Ticker').values
        filt_tickers = np.concatenate([top_cap_tickers, tradable_tickers])
        cur_signal_df = signal_df.loc[signal_df.index.get_level_values('Date').year == year]
        cur_rets_df = rets_df.loc[rets_df.index.get_level_values('Date').year == year]
        filt_signal_df = pd.concat([filt_signal_df, cur_signal_df.loc[cur_signal_df.index.get_level_values('Ticker').isin(filt_tickers)]])
        filt_rets_df = pd.concat([filt_rets_df, cur_rets_df.loc[cur_rets_df.index.get_level_values('Ticker').isin(filt_tickers)]])
    
    filt_signal_df = filt_signal_df.reset_index().set_index(['Ticker', 'Date']).sort_index()
    filt_rets_df = filt_rets_df.reset_index().set_index(['Ticker', 'Date']).sort_index()
    
    if save_csv:
        filt_signal_df.to_csv(save_filepath+universe_name+'/'+universe_name+'_'+save_signal_filename_ending+'.csv')
        filt_rets_df.to_csv(save_filepath+universe_name+'/'+universe_name+'_returns_data.csv')
    return filt_signal_df, filt_rets_df


