import pandas as pd
import numpy as np
import time

from data_processing.preprocess_data import ts_train_test_split
from naive_backtest import naive_backtest as nbt
from naive_backtest.combine_signals import combine_signals

run_train = 0
run_test  = 0
run_comb  = 1

universe = 'Stocks'
data_filepath = f'../Data/Universe/{universe}/'
results_filepath = f'../Results/{universe}/'
test_start_date = pd.to_datetime('2019-01-01')

# Read in local data
start_time = time.time()
ret_df = pd.read_csv(data_filepath+universe+'_returns_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
train_ret_df, test_ret_df = ts_train_test_split(ret_df, test_start_date) 

spx_df = pd.read_csv(data_filepath+'spx_data.csv', index_col='Date', parse_dates=True)
spx_df = spx_df[spx_df.index >= ret_df.index.get_level_values('Date')[0]]
benchmark_df = pd.DataFrame({'SPX' : spx_df['Chg']})
train_benchmark_df, test_benchmark_df = ts_train_test_split(benchmark_df, test_start_date)

signal_df = pd.read_csv(data_filepath+f'{universe}_zscore_signals_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
train_signal_df, test_signal_df = ts_train_test_split(signal_df, test_start_date)
del signal_df

wr_avg_signal_df = pd.read_csv(data_filepath+f'{universe}_zscore_avg_winrate_5d_15d_signal_data.csv', index_col=['Ticker', 'Date'], parse_dates=True)
train_wr_avg_signal_df, test_wr_avg_signal_df = ts_train_test_split(wr_avg_signal_df, test_start_date)
del wr_avg_signal_df

trade_conditions = [] # [5, 10, 20]

if run_train:
    
    nbt.ts_full_sim(train_signal_df, train_ret_df, train_benchmark_df,
                    x_lb_cutoff=-2, x_ub_cutoff=2, train_mode=True, leverage=1,
                    benchmark_name='SPX', signals_list=[], plot_title='TS 2 SD Cut Strat PnL', plot_signals_list=[], 
                    trade_conditions=trade_conditions,
                    save_filepath=results_filepath, version_name='ts_2_sd_cut')
    
    nbt.xs_full_sim(train_signal_df, train_ret_df, train_benchmark_df, 
                    method_kwargs={'one_side_trade_amount' : 5}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
                    benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                    save_filepath=results_filepath, version_name='xs_5trade')
    
    nbt.ts_xs_full_sim(train_benchmark_df['SPX'] < 0, train_signal_df, train_ret_df, train_benchmark_df, 
                        method_kwargs={'one_side_trade_amount' : 5}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
                        benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                        save_filepath=results_filepath, version_name='ts_rev_xs_5trade')
    
    nbt.ts_xs_full_sim(train_benchmark_df['SPX'] > 0, train_signal_df, train_ret_df, train_benchmark_df, 
                        method_kwargs={'one_side_trade_amount' : 5}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
                        benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                        save_filepath=results_filepath, version_name='ts_mom_xs_5trade')
    
    # nbt.xs_full_sim(train_wr_avg_signal_df, train_ret_df, train_benchmark_df, 
    #                 method_kwargs={'one_side_trade_amount' : 5}, train_mode=True, leverage=1, signal_vol_adj_lookback=63, 
    #                 benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
    #                 save_filepath=results_filepath, version_name='xs_avg_wr_515_5trade')
    
if run_test:
    
    nbt.ts_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                    x_lb_cutoff=-2, x_ub_cutoff=2, train_mode=False, leverage=1,
                    benchmark_name='SPX', signals_list=[], plot_title='TS 2 SD Cut Strat PnL', plot_signals_list=[], 
                    trade_conditions=trade_conditions,
                    save_filepath=results_filepath, version_name='ts_2_sd_cut')
    
    nbt.xs_full_sim(test_signal_df, test_ret_df, test_benchmark_df, 
                    method_kwargs={'one_side_trade_amount' : 5}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
                    benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                    save_filepath=results_filepath, version_name='xs_5trade')
    
    nbt.ts_xs_full_sim(test_benchmark_df['SPX'] < 0, test_signal_df, test_ret_df, test_benchmark_df, 
                        method_kwargs={'one_side_trade_amount' : 5}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
                        benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                        save_filepath=results_filepath, version_name='ts_rev_xs_5trade')
    
    nbt.ts_xs_full_sim(test_benchmark_df['SPX'] > 0, test_signal_df, test_ret_df, test_benchmark_df, 
                        method_kwargs={'one_side_trade_amount' : 5}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
                        benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
                        save_filepath=results_filepath, version_name='ts_mom_xs_5trade')
    
    # nbt.xs_full_sim(test_wr_avg_signal_df, test_signal_df, test_benchmark_df, 
    #                 method_kwargs={'one_side_trade_amount' : 5}, train_mode=False, leverage=1, signal_vol_adj_lookback=63, 
    #                 benchmark_name='SPX', signals_list=[], plot_title='XS Strat PnL', plot_signals_list=[], 
    #                 save_filepath=results_filepath, version_name='xs_avg_wr_515_5trade')
    
if run_comb:
    version_names = ['ts_2_sd_cut', 'xs_5trade', 'ts_rev_xs_5trade', 'ts_mom_xs_5trade']
    t4_signals = [
        'neg_intraday_winrate_diff_half_252d__xs_5trade',
        'neg_close_in_range__ts_mom_xs_5trade',
        'neg_streak_cond_low_vol_ts__ts_rev_xs_5trade',
        'overnight_mom_252d_cond_low_volume_ts__xs_5trade',
    ]
    
    t3_signals = [
        'neg_intraday_mom_1d_cond_high_vol_ts__xs_5trade',
        'neg_intraday_ts_slope_63d_cond_high_volume_ts__ts_mom_xs_5trade',
        'neg_winrate_diff_half_21d__xs_5trade',
        'overnight_winrate_diff_half_126d_cond_high_vol_xs__xs_5trade',
        'neg_intraday_ts_slope_63d_cond_high_volume_ts__xs_5trade',
                   ]
    
    t2_signals = [
        'neg_intraday_winrate_diff_half_63d_cond_high_vol_xs__ts_2_sd_cut',
    ]
    
    t1_signals = [
        'overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
        'neg_overnight_winrate_diff_half_126d_cond_high_volume_ts__ts_rev_xs_5trade',
        'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
        'neg_intraday_winrate_diff_half_21d__ts_mom_xs_5trade',
        'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',
                   ]
    
    all_signals = t1_signals + t2_signals + t3_signals + t4_signals
    
    selected_signals = {}
    selected_signals[1] = t1_signals
    selected_signals[2] = t1_signals + t2_signals
    selected_signals[3] = t1_signals + t2_signals + t3_signals
    selected_signals[4] = [
    'neg_overnight_winrate_diff_half_126d_cond_high_volume_ts__ts_rev_xs_5trade',
    'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
    'neg_intraday_winrate_diff_half_21d__ts_mom_xs_5trade',
    'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',]
    selected_signals[5] = ['overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
    'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
    'neg_intraday_winrate_diff_half_21d__ts_mom_xs_5trade',
    'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',]
    selected_signals[6] = ['overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
    'neg_overnight_winrate_diff_half_126d_cond_high_volume_ts__ts_rev_xs_5trade',
    'neg_intraday_winrate_diff_half_21d__ts_mom_xs_5trade',
    'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',]
    selected_signals[7] = ['overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
    'neg_overnight_winrate_diff_half_126d_cond_high_volume_ts__ts_rev_xs_5trade',
    'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
    'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',]
    selected_signals[8] = ['overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
    'neg_overnight_winrate_diff_half_126d_cond_high_volume_ts__ts_rev_xs_5trade',
    'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
    'neg_intraday_winrate_diff_half_21d__ts_mom_xs_5trade',]
    selected_signals[9] = ['overnight_winrate_diff_half_21d_cond_high_vol_ts__ts_2_sd_cut',
    'neg_overnight_ts_slope_5d_cond_low_volume_ts__xs_5trade',
    'neg_price_diff_MA_252d_cond_high_vol_xs__xs_5trade',]
    
    for i in range(9, 9+1):
        signals = selected_signals[i]
        comb_name = f'Comb{i}'
        combine_signals(results_filepath, comb_name, version_names, signals, benchmark_df)


print(f'Finished processing naive backtest in {round((time.time() - start_time)/3600, 1)} hrs')




