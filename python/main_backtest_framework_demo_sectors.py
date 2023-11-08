import pandas as pd
import numpy as np
import time

from data_processing.preprocess_data import ts_train_test_split
from naive_backtest import naive_backtest as nbt
from naive_backtest.combine_signals import combine_signals

run_train = 0
run_test  = 0
run_comb  = 1

comb_name = 'Comb1'

universe = 'Sectors'
data_filepath = f'../Data/Universe/{universe}/'
results_filepath = f'../Results/{universe}/'
test_start_date = pd.to_datetime('2019-01-01')

# Read in local data
start_time = time.time()
ret_df = pd.read_csv(data_filepath+universe+'_returns_data.csv', index_col=['Ticker', 'Date', ], parse_dates=True)
train_ret_df, test_ret_df = ts_train_test_split(ret_df, test_start_date) 

spx_df = pd.read_csv(data_filepath+'spx_data.csv', index_col='Date', parse_dates=True)
spx_df = spx_df[spx_df.index >= ret_df.index.get_level_values('Date')[0]]
benchmark_df = pd.DataFrame({'SPX' : spx_df['Chg']})
train_benchmark_df, test_benchmark_df = ts_train_test_split(benchmark_df, test_start_date)

signal_df = pd.read_csv(data_filepath+f'{universe}_zscore_signals_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
train_signal_df, test_signal_df = ts_train_test_split(signal_df, test_start_date)
del signal_df
trade_conditions = [] # [2, 3, 4]

if run_train:
    nbt.ts_full_sim(train_signal_df, train_ret_df, train_benchmark_df,
                            x_lb_cutoff=0, x_ub_cutoff=0, train_mode=True, leverage=1,
                            benchmark_name='SPX', plot_title='TS 0 Cut Strat PnL', plot_signals_list=[],
                            save_filepath=results_filepath, version_name='ts_0_cut')
    
    nbt.ts_full_sim(train_signal_df, train_ret_df, train_benchmark_df,
                            x_lb_cutoff=-1, x_ub_cutoff=1, train_mode=True, leverage=1,
                            benchmark_name='SPX', plot_title='TS 1 SD Cut Strat PnL', plot_signals_list=[], 
                            trade_conditions=trade_conditions,
                            save_filepath=results_filepath, version_name='ts_1_sd_cut')
    
    nbt.ts_full_sim(train_signal_df, train_ret_df, train_benchmark_df,
                            x_lb_cutoff=-2, x_ub_cutoff=2, train_mode=True, leverage=1,
                            benchmark_name='SPX', plot_title='TS 2 SD Cut Strat PnL', plot_signals_list=[], 
                            trade_conditions=trade_conditions,
                            save_filepath=results_filepath, version_name='ts_2_sd_cut')
    
    nbt.xs_full_sim(train_signal_df, train_ret_df, train_benchmark_df, 
                            method_kwargs={'trade_prop' : 0.5}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
                            benchmark_name='SPX', plot_title='XS Strat PnL', plot_signals_list=[], 
                            save_filepath=results_filepath, version_name='xs_50pct_trade')
    
    nbt.xs_full_sim(train_signal_df, train_ret_df, train_benchmark_df, 
                            method_kwargs={'trade_prop' : 0.25}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
                            benchmark_name='SPX', plot_title='XS Strat PnL', plot_signals_list=[], 
                            save_filepath=results_filepath, version_name='xs_25pct_trade')
if run_test:
    plot_signals_list = []
    nbt.ts_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                           x_lb_cutoff=0, x_ub_cutoff=0, train_mode=False, leverage=1,
                           benchmark_name='SPX', plot_title='TS 0 Cut Strat PnL', plot_signals_list=plot_signals_list,
                           save_filepath=results_filepath, version_name='ts_0_cut')
    
    plot_signals_list = []
    nbt.ts_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                           x_lb_cutoff=-1, x_ub_cutoff=1, train_mode=False, leverage=1,
                           benchmark_name='SPX', plot_title='TS 1 SD Cut Strat PnL', plot_signals_list=plot_signals_list,
                           trade_conditions=trade_conditions,
                           save_filepath=results_filepath, version_name='ts_1_sd_cut')
    
    plot_signals_list = []
    nbt.ts_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                           x_lb_cutoff=-2, x_ub_cutoff=2, train_mode=False, leverage=1,
                           benchmark_name='SPX', plot_title='TS 2 SD Cut Strat PnL', plot_signals_list=plot_signals_list,
                           trade_conditions=trade_conditions,
                           save_filepath=results_filepath, version_name='ts_2_sd_cut')
    plot_signals_list = []
    nbt.xs_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                           method_kwargs={'trade_prop' : 0.5}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
                           benchmark_name='SPX', plot_title='XS Strat PnL', plot_signals_list=plot_signals_list, 
                           save_filepath=results_filepath, version_name='xs_50pct_trade')
    
    plot_signals_list = []
    nbt.xs_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                           method_kwargs={'trade_prop' : 0.25}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
                           benchmark_name='SPX', plot_title='XS Strat PnL', plot_signals_list=plot_signals_list, 
                           save_filepath=results_filepath, version_name='xs_25pct_trade')
    
    
if run_comb:
    version_names = ['ts_0_cut', 'ts_1_sd_cut', 'ts_2_sd_cut', 'xs_50pct_trade', 'xs_25pct_trade']
    signals = []
    combine_signals(results_filepath, comb_name, version_names, signals, benchmark_df)


print(f'Finished processing naive backtest in {round((time.time() - start_time)/3600, 1)} hrs')




