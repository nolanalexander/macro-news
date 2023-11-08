import pandas as pd

from data_processing.read_in_data import read_in_mult_universes
from data_processing.signal_creation import create_returns_data, create_signals, create_indiv_signal, filter_top_yearly_and_price, wr_avg
from naive_backtest.data_processing.data_checking import calc_corr
from naive_backtest.utils.utils import mkdir

'''
Main file to read in data and create signals
'''

run_read_in_data    = 0
run_create_ret_data = 0
run_create_signals  = 1
run_corr_check      = 0

universes = ['Stocks']

save_filepath='../Data/Universe/'
mkdir(save_filepath)


# assets_df = pd.read_csv(save_filepath+'Stocks/Stocks_data.csv', index_col=['Tickers', 'Date'], parse_dates=True)
# assets_df.index.names = ['Ticker', 'Date']
# assets_df.to_csv(save_filepath+'Stocks/Stocks_data.csv')

if run_read_in_data:
    read_in_mult_universes(universes, save_filepath=save_filepath,
                           universe_settings_filepath='backtest_framework/',
                           read_in_spxtr=True, read_in_eq_weight=True)
if run_create_ret_data:
    for universe in universes:
        assets_df = pd.read_csv(save_filepath+universe+'/'+universe+'_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
        create_returns_data(assets_df, universe_name=universe, save_filepath=save_filepath)
    
if run_create_signals:
    for universe in universes:
        assets_df = pd.read_csv(save_filepath+universe+'/'+universe+'_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
        signal_df = create_signals(assets_df, universe_name=universe, save_filepath=save_filepath, 
                                    save_csv=True, zscore_window=63)
        if universe in 'Stocks':
            rets_df = pd.read_csv(save_filepath+universe+'/'+universe+'_returns_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
            filter_top_yearly_and_price(signal_df, rets_df, 2014, 2022, 1500, universe_name=universe, 
                                        filter_filepath='../Data/Filter/', save_filepath=save_filepath, save_csv=True)

            
        window1, window2 = 5, 15
        signal_func_kwargs = {'window1' : window1, 'window2' : window2}
        signal_name = f'avg_winrate_{window1}d_{window2}d'
        signal_df = create_indiv_signal(signal_name, wr_avg, signal_func_kwargs, assets_df, universe_name=universe, save_filepath=save_filepath, save_csv=True)
        if universe in 'Stocks':
            rets_df = pd.read_csv(save_filepath+universe+'/'+universe+'_returns_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
            filter_top_yearly_and_price(signal_df, rets_df, 2014, 2022, 1500, universe_name=universe, 
                                        filter_filepath='../Data/Filter/', save_filepath=save_filepath, 
                                        save_signal_filename_ending=f'zscore_{signal_name}_signal_data', save_csv=True)
            
if run_corr_check:
    for universe in universes:
        signal_df = pd.read_csv(save_filepath+universe+'/'+universe+'_zscore_signals_data.csv', index_col=['Ticker', 'Date'])
        calc_corr(signal_df, save_filepath=save_filepath+universe+'/')
            
            