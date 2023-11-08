import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from portfolio_optimization.markowitz import calc_all_markowitz_weights_daily_expanding, calc_all_markowitz_weights_daily_rolling
from data_processing.read_in_data import read_in_rf
from naive_backtest.utils.utils import mkdir
from naive_backtest.metrics.strategy_metrics import signal_metrics
from naive_backtest.plotting.plot_ts import plot_signal_pnl


def combine_signals(save_filepath : str, comb_name : str, version_names : list, 
                    signals : list, benchmarks_pnl_df : pd.DataFrame) -> pd.DataFrame:
    
    sig_pnl_df = pd.DataFrame()
    for version_name in version_names:
        cur_train_sig_pnl_df = pd.read_csv(save_filepath+'Train/'+'/PnL/'+version_name+'_train'+'_agg_pnl.csv', index_col='Date', parse_dates=True)
        cur_test_sig_pnl_df = pd.read_csv(save_filepath+'Test/'+'/PnL/'+version_name+'_test'+'_agg_pnl.csv', index_col='Date', parse_dates=True)
        cur_sig_pnl_df = cur_train_sig_pnl_df
        cur_sig_pnl_df = pd.concat([cur_train_sig_pnl_df, cur_test_sig_pnl_df]).sort_index()
        cur_sig_pnl_df.columns = [col + '__' + version_name for col in cur_sig_pnl_df.columns]
        sig_pnl_df = pd.concat([sig_pnl_df, cur_sig_pnl_df], axis=1)
    
    # signals = sig_pnl_df.columns[:2]
    
    sig_pnl_df = sig_pnl_df[signals].fillna(0)
    rfs = read_in_rf(sig_pnl_df.index)
    
    mark_sig_weights_rolling_df = calc_all_markowitz_weights_daily_rolling(sig_pnl_df, 252, rfs, 
                                                                            portfolio_selection='tangency',
                                                                            weights_sum_list=[1], lower_bound=0, upper_bound=1,
                                                                            max_leverage=1)
    
    mark_sig_weights_expanding_df = calc_all_markowitz_weights_daily_expanding(sig_pnl_df, 20, rfs, 
                                                                                portfolio_selection='tangency',
                                                                                weights_sum_list=[1], lower_bound=0, upper_bound=1,
                                                                                max_leverage=1)
    mark_sig_weights_expanding_df[(mark_sig_weights_expanding_df > -0.01) & (mark_sig_weights_expanding_df < 0.01)] = 0
    mark_sig_weights_rolling_df = calc_all_markowitz_weights_daily_rolling(sig_pnl_df, 252, rfs, 
                                                                            portfolio_selection='tangency',
                                                                            weights_sum_list=[1], lower_bound=0, upper_bound=1,
                                                                            max_leverage=1)
    mark_sig_weights_rolling_df[(mark_sig_weights_expanding_df > -0.01) & (mark_sig_weights_expanding_df < 0.01)] = 0
    mkdir(save_filepath+'Full/'+comb_name+'/Weights/')
    mark_sig_weights_expanding_df.to_csv(save_filepath+'Full/'+comb_name+'/Weights/comb_sig_weights_expanding.csv')
    mark_sig_weights_rolling_df.to_csv(save_filepath+'Full/'+comb_name+'/Weights/comb_sig_weights_rolling_1yr.csv')
    
    mark_sig_weights_expanding_df = pd.read_csv(save_filepath+'Full/'+comb_name+'/Weights/comb_sig_weights_expanding.csv', index_col='Date', parse_dates=True)
    mark_sig_weights_rolling_df = pd.read_csv(save_filepath+'Full/'+comb_name+'/Weights/comb_sig_weights_rolling_1yr.csv', index_col='Date', parse_dates=True)
    
    sig_positions_df = pd.DataFrame()
    for signal in signals:
        cur_train_sig_positions_df = pd.read_csv(save_filepath+f'Train/Weights/{signal}_train_weights.csv', index_col=['Ticker', 'Date'], parse_dates=True)
        cur_test_sig_positions_df = pd.read_csv(save_filepath+f'Test/Weights/{signal}_test_weights.csv', index_col=['Ticker', 'Date'], parse_dates=True)
        cur_sig_positions_df = pd.concat([cur_train_sig_positions_df, cur_test_sig_positions_df])
        sig_positions_df[signal] = cur_sig_positions_df['Weight']
    sig_positions_df.columns.name = 'Signal'
    sig_positions_df_stack = pd.DataFrame({'Signal_Position' : sig_positions_df.stack()})
    
    mark_sig_weights_expanding_df.columns.name = 'Signal'
    mark_sig_weights_expanding_df_stack = pd.DataFrame({'Signal_Weight' : mark_sig_weights_expanding_df.stack()})
    comb_expanding_sig_weights_df = sig_positions_df_stack.reset_index().merge(mark_sig_weights_expanding_df_stack, on=['Signal', 'Date']).set_index(['Signal', 'Ticker', 'Date'])
    comb_expanding_sig_weights_df['Weight'] = comb_expanding_sig_weights_df['Signal_Weight'] * comb_expanding_sig_weights_df['Signal_Position']
    comb_expanding_sig_weights_df = comb_expanding_sig_weights_df['Weight'].unstack('Signal')
    
    mark_sig_weights_rolling_df.columns.name = 'Signal'
    mark_sig_weights_rolling_df_stack = pd.DataFrame({'Signal_Weight' : mark_sig_weights_rolling_df.stack()})
    comb_rolling_sig_weights_df = sig_positions_df_stack.reset_index().merge(mark_sig_weights_rolling_df_stack, on=['Signal', 'Date']).set_index(['Signal', 'Ticker', 'Date'])
    comb_rolling_sig_weights_df['Weight'] = comb_rolling_sig_weights_df['Signal_Weight'] * comb_rolling_sig_weights_df['Signal_Position']
    comb_rolling_sig_weights_df = comb_rolling_sig_weights_df['Weight'].unstack('Signal')
    
    # comb_sig_weights_df.to_csv(save_filepath+'Full/Weights/comb_sig_asset_weights.csv')
    
    eq_sig_weights_df = sig_positions_df / len(sig_positions_df.columns)
    
    
    comb_sig_pnl = pd.DataFrame({'Mean_Var_Expanding' : (mark_sig_weights_expanding_df.shift() * sig_pnl_df).iloc[1:].sum(1),
                                 'Mean_Var_Rolling_1yr' : (mark_sig_weights_rolling_df.shift() * sig_pnl_df).iloc[1:].sum(1),
                                 'Eq_Weight': (sig_pnl_df / len(sig_pnl_df.columns)).iloc[1:].sum(1)})
    mkdir(save_filepath+'Full/'+comb_name+'/PnL/')
    comb_sig_pnl.to_csv(save_filepath+'Full/'+comb_name+'/PnL/combined_signals_pnl.csv')
    
    metrics_df = signal_metrics(comb_sig_pnl, benchmarks_pnl_df)
    metrics_df['Avg_Daily_Trades'] = pd.Series({
        'Mean_Var_Expanding'   : (comb_expanding_sig_weights_df.sum(1).abs() > 0).groupby('Date').sum().mean(),
        'Mean_Var_Rolling_1yr' : (comb_rolling_sig_weights_df.sum(1).abs() > 0).groupby('Date').sum().mean(),
        'Eq_Weight'            : (eq_sig_weights_df.sum(1).abs() > 0).groupby('Date').sum().mean(),
        benchmarks_pnl_df.columns[0] : np.nan,
        })
    metrics_df['Avg_Daily_Weight'] = pd.Series({
        'Mean_Var_Expanding'   : comb_expanding_sig_weights_df.sum(1).groupby('Date').sum().mean(),
        'Mean_Var_Rolling_1yr' : comb_rolling_sig_weights_df.sum(1).groupby('Date').sum().mean(),
        'Eq_Weight'            : eq_sig_weights_df.sum(1).groupby('Date').sum().mean(),
        benchmarks_pnl_df.columns[0] : np.nan,
        })
    mkdir(save_filepath+'Full/'+comb_name+'/Metrics/')
    metrics_df.to_csv(save_filepath+'Full/'+comb_name+'/Metrics/comb_sig_metrics.csv')
    
    mkdir(save_filepath+'Full/'+comb_name+'/Plots/')
    plot_signal_pnl(comb_sig_pnl, benchmarks_pnl_df, 
                    title='Combined Signals PnL', figsize=(12,8), interactive=False)
    plt.savefig(save_filepath+'Full/'+comb_name+'/Plots/comb_sig_metrics.png')
    plt.close()
    
    return True
    
    
    
    
    