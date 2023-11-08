import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from naive_backtest.metrics.classif_metrics import classif_metrics
from naive_backtest.metrics.strategy_metrics import signal_metrics, weights_metrics
from naive_backtest.plotting.plot_ts import plot_signal_pnl
from naive_backtest.utils.utils import mkdir, cont_to_binary



### General

'''
Backtests forecasts given df of forecasts/weights and returns
leverage : how many times current capital can to lever as long + short weights (1 = no leverage)
adj_pnl_leverage_to_vol : scale strategy returns leverage so the signal pnl is the same vol as the asset returns
'''
def backtest_forecasts(forecasts_df : pd.DataFrame, rets_df : pd.DataFrame, leverage=1, adj_pnl_leverage_to_vol=False) -> pd.DataFrame:
    abs_sum_forecast_rows = pd.DataFrame({'Abs_Sum' : forecasts_df.abs().groupby('Date').sum()['Weight']})
    abs_sum_forecast_rows[np.isclose(abs_sum_forecast_rows, 0)] = 1 # prevents divide by 0 error, when weights all 0
    weights_df = forecasts_df.reset_index().merge(abs_sum_forecast_rows, left_on=['Date'], right_on=['Date']).set_index(['Date', 'Ticker'])
    weights_df = pd.DataFrame({'Weight' : weights_df['Weight'] * leverage / weights_df['Abs_Sum']})
    strat_rets_df = pd.DataFrame({'PnL' : weights_df['Weight'].groupby('Ticker').shift(1) * rets_df['Chg']})
    strat_rets_df = strat_rets_df.dropna(how='all').groupby('Ticker').apply(lambda x : x.iloc[1:]).droplevel(0)
    # abs_sum_forecast_rows = forecasts_df.abs().sum(1)
    # abs_sum_forecast_rows[np.isclose(abs_sum_forecast_rows, 0)] = 1 # prevents divide by 0 error, when weights all 0
    # weights_df = forecasts_df.multiply(leverage / abs_sum_forecast_rows, axis=0)
    # strat_rets_df = weights_df.shift(1) * rets_df.loc[weights_df.index, weights_df.columns]
    # strat_rets_df = strat_rets_df.iloc[1:]
    if adj_pnl_leverage_to_vol:
        strat_rets_df /= strat_rets_df.groupby('Ticker').std() * rets_df.groupby('Ticker').std()
    return strat_rets_df

### Time-series

'''
Returns predictions for one asset based on simple rule: 
    predict up if x < x_lb_cutoff and predict down if x > x_ub_cutoff
2 Variants: mom_rev and disagreement, both require daily asset returns data (rets)
mom_rev: 
    if x < x_lb_cutoff, then use 1d momentum direction, 
    if x > x_ub_cutoff, then use 1d mean-rev direction
disagreement: 
    calc up/down predictions based on threshold rule. If that is a different direction than the 
    daily return, then trade, otherwise if the same, then no trade
'''
def ts_binary_forecast(x_binary : pd.Series, rets=None, mom_rev=False, disagreement=False) -> pd.Series:
    # if len(x_binary.shape) > 1:
    #     return ts_binary_forecast_df(x_binary, x_lb_cutoff, x_ub_cutoff, rets, mom_rev, disagreement)
    
    if mom_rev and disagreement:
        raise ValueError('mom_rev and disagreement are both true')
    elif rets is None and mom_rev:
        raise ValueError('rets not input, but mom_rev=True')
    elif rets is None and disagreement:
        raise ValueError('rets not input, but disagreement=True')

    if rets is not None and (mom_rev or disagreement):
        rets_binary = cont_to_binary(rets.copy())
    
    y_hat = x_binary.copy()
    
    if mom_rev:
        y_hat *= rets_binary.loc[y_hat.index]
    elif disagreement:
        y_hat *= (y_hat != rets_binary.loc[y_hat.index]).astype(int)
    y_hat = y_hat.fillna(0).astype('int8')
    return y_hat

'''
Applies ts_binary_forecast() to multiple signals (X)
'''
def ts_binary_forecast_df(X_binary : pd.DataFrame, x_lb_cutoff=0, x_ub_cutoff=0, ret_df=None, mom_rev=False, disagreement=False) -> pd.DataFrame:
    Y_hat = pd.DataFrame(dtype='int8')
    for column in X_binary.columns:
        Y_hat[column] = ts_binary_forecast(X_binary[column], 
                                           x_lb_cutoff=x_lb_cutoff, x_ub_cutoff=x_ub_cutoff,
                                           rets=ret_df[column] if ret_df is not None else None, mom_rev=mom_rev, disagreement=disagreement)
    return Y_hat

'''
Add signals where the number of trades must be at least a minimum value
'''
def add_trade_cond_signals(discrete_signal_df, base_signals, trade_conditions=[]):
    if len(trade_conditions) > 0:
        base_signal_df = discrete_signal_df[base_signals]
        base_signal_df.columns.name = 'Signal'
        base_signal_df = pd.DataFrame({'Weight' : base_signal_df.stack()}, dtype='int8').copy()
        trades_df = pd.DataFrame({'Num_Trades' : base_signal_df['Weight'].abs().groupby(['Date', 'Signal']).sum(), 
                                  'Num_Long_Trades' : base_signal_df['Weight'][base_signal_df['Weight'] > 0].groupby(['Date', 'Signal']).sum(),
                                  'Num_Short_Trades' : base_signal_df['Weight'][base_signal_df['Weight'] < 0].groupby(['Date', 'Signal']).sum().abs(),
                                  }, dtype=int)
        base_signal_df = base_signal_df.merge(trades_df, left_on=['Date', 'Signal'], right_index=True)
        for trade_condition in trade_conditions:
            trade_cond_ge_signal_df = ((base_signal_df['Num_Long_Trades'] >= trade_condition) * 
                                       (base_signal_df['Num_Short_Trades'] >= trade_condition) *
                                       base_signal_df['Weight']).unstack('Signal').astype('int8')
            trade_cond_ge_signal_df.columns = [name+f'_cond_ge_{trade_condition}_trades'for name in trade_cond_ge_signal_df.columns]
            discrete_signal_df = pd.concat([discrete_signal_df, trade_cond_ge_signal_df], axis=1)
    return discrete_signal_df
    

'''
Tests a binary time-series model for muliple signals and multiple assets,
and runs a full binary time-series backtest and saves results + plots
signal_df : a df multiindexed with (Date, Ticker), and signals as columns
ret_df : a df of asset returns
x_lb_cutoff : the lower bound to cut to go long the signal 
x_ub_cutoff : the upper bound to cut to go short the signal
flip_signals : boolean of whether to flip the signal if the pnl is negative
min_prop_daily_trades : the minimum proportion of daily trades to keep the signal
trade_conditions : list of trade cutoffs to condition signals on
mom_rev and disagreement : booleans to use variants of the model, explained in ts_binary_forecast()
benchmark_name : e.g. SPX, defaults to the first column in benchmark_ret_df
save_filepath : the folder to save all the results in
variant_name : the name of the version run to append to the name of each file
'''
def ts_full_sim(signal_df : pd.DataFrame, ret_df : pd.DataFrame, benchmark_ret_df : pd.DataFrame,
                 x_lb_cutoff=0, x_ub_cutoff=0, train_mode=True,
                 flip_signals=True, mom_rev=False, disagreement=False,
                 benchmark_name=None, signals_list=[], plot_title='', plot_signals_list=[], save_filepath='.', version_name='ts',
                 leverage=1, adj_pnl_leverage_to_vol=False, min_prop_daily_trades=0.05, trade_conditions=[]):
    
    save_filepath += 'Train/' if train_mode else 'Test/'
    version_name += '_train' if train_mode else '_test'
    mkdir(save_filepath+'/PnL/')
    mkdir(save_filepath+'/Weights/')
    mkdir(save_filepath+'/Metrics/')
    
    # Discretize signal_df and reformat data
    signal_df = cont_to_binary(signal_df.astype('float16'), lb_cutoff=x_lb_cutoff, ub_cutoff=x_ub_cutoff).sort_index()
    base_signals = signal_df.columns[~pd.Series(signal_df.columns).str.contains('_cond_')].copy()
    signal_df = add_trade_cond_signals(signal_df, base_signals, trade_conditions=trade_conditions)
    ret_df = ret_df.fillna(0)[['Chg']].sort_index().copy()
    fwd_ret_df = ret_df.groupby('Ticker').shift(-1).groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0)
    true_next_day_up_down_df = cont_to_binary(fwd_ret_df).reset_index().set_index(['Ticker', 'Date'])
    if len(signals_list) > 0:
        signal_df = signal_df[signals_list].copy()
    
    # sig_weights_df = pd.DataFrame(columns=signal_df.columns, index=signal_df.index, dtype='int8')
    # sig_weights_df.to_csv(save_filepath+'/Weights/'+version_name+'_weights.csv')
    forecast_metrics_df_dict, weights_metrics_df_dict = {}, {} # classification/weights metrics for each signal
    sig_agg_pnl_df_dict, long_sig_agg_pnl_df_dict, short_sig_agg_pnl_df_dict = {}, {}, {} # pnl for each signal aggregate across all all assets in universe
    p_bar = tqdm(signal_df.columns)
    for signal in p_bar:
        cur_signal_df = pd.DataFrame({'Weight' : signal_df[signal]})
        p_bar.set_description(f'Processing {version_name} signal {signal}')
        if cur_signal_df.isnull().all().all():
            print(f'RuntimeWarning: all values in the {signal} signal are nan')
        cur_sig_weights_df = ts_binary_forecast(cur_signal_df, 
                                                rets=ret_df, mom_rev=mom_rev, disagreement=disagreement)
        prop_daily_trades = cur_sig_weights_df['Weight'].abs().groupby('Date').sum().mean()
        if prop_daily_trades >= min_prop_daily_trades:
            cur_sig_pnl_df = backtest_forecasts(cur_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
            
            cur_sig_agg_pnl = cur_sig_pnl_df.groupby('Date').sum().dropna()
            
            if cur_sig_agg_pnl['PnL'].mean() < 0 and flip_signals:
                signal = 'neg_'+signal
                cur_sig_weights_df *= -1
                cur_sig_pnl_df     *= -1
                cur_sig_agg_pnl    *= -1
            
            # Separate long and short
            cur_long_sig_weights_df = cur_sig_weights_df.copy()
            cur_long_sig_weights_df[cur_sig_weights_df < 0] = 0
            cur_short_sig_weights_df = cur_sig_weights_df.copy()
            cur_short_sig_weights_df[cur_sig_weights_df > 0] = 0
            cur_long_sig_pnl_df = backtest_forecasts(cur_long_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
            cur_short_sig_pnl_df = backtest_forecasts(cur_short_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
            cur_long_sig_agg_pnl = cur_long_sig_pnl_df.groupby('Date').sum().dropna()
            cur_short_sig_agg_pnl = cur_short_sig_pnl_df.groupby('Date').sum().dropna()
                
            # Update / save current results
            # cur_sig_pnl_df.sort_index().dropna().to_csv(save_filepath+'/PnL/'+version_name+'_ticker_pnl.csv', mode='a', header=False)
            cur_sig_weights_df.to_csv(save_filepath+f'/Weights/{signal}__{version_name}_weights.csv')
            sig_agg_pnl_df_dict[signal] = cur_sig_agg_pnl['PnL']
            long_sig_agg_pnl_df_dict[signal] = cur_long_sig_agg_pnl['PnL']
            short_sig_agg_pnl_df_dict[signal] = cur_short_sig_agg_pnl['PnL']
            cur_sig_weights_df_eval = cur_sig_weights_df.sort_index().groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0).reset_index().set_index(['Ticker', 'Date'])
            forecast_metrics_df_dict[signal] = classif_metrics(cur_sig_weights_df_eval['Weight'], 
                                                               true_next_day_up_down_df.loc[cur_sig_weights_df_eval.index, 'Chg']).astype('float32')
            weights_metrics_df_dict[signal] = weights_metrics(cur_sig_weights_df['Weight']).astype('float32')
    
    # Save final results
    sig_agg_pnl_df = pd.DataFrame(sig_agg_pnl_df_dict)
    long_sig_agg_pnl_df = pd.DataFrame(long_sig_agg_pnl_df_dict)
    short_sig_agg_pnl_df = pd.DataFrame(short_sig_agg_pnl_df_dict)
    forecast_metrics_df = pd.DataFrame(forecast_metrics_df_dict).T.sort_values('Min_PPV_NPV', ascending=False)
    
    sig_agg_pnl_df.to_csv(save_filepath+'/PnL/'+version_name+'_agg_pnl.csv')
    forecast_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_classif_metrics.csv')
    
    signal_metrics_df = signal_metrics(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = signal_metrics(long_sig_agg_pnl_df, benchmark_ret_df.loc[long_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    short_signal_metrics_df = signal_metrics(short_sig_agg_pnl_df, benchmark_ret_df.loc[short_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = long_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    long_signal_metrics_df.columns = ['Long_'+col for col in long_signal_metrics_df.columns]
    short_signal_metrics_df = short_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    short_signal_metrics_df.columns = ['Short_'+col for col in short_signal_metrics_df.columns]
    
    weights_metrics_df = pd.DataFrame(weights_metrics_df_dict).T
    signal_metrics_df = pd.concat([signal_metrics_df, long_signal_metrics_df, short_signal_metrics_df, weights_metrics_df], axis=1)
    signal_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_signal_metrics.csv')
    
    # Plotting
    for rank_metric in ['Min_Regime_Sharpe', 'Sharpe', 'Alpha_tstat']:
        mkdir(save_filepath+f'/Plots/{rank_metric}/')
        plot_signal_pnl(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], 
                        title=plot_title + f' Top {rank_metric}', metrics_df=signal_metrics_df, rank_metric=rank_metric,
                        interactive=False, plot_signals_list=plot_signals_list, max_signals=5)
        plt.savefig(save_filepath+f'/Plots/{rank_metric}/'+version_name+'_'+rank_metric+'_pnl.png')
        plt.close()


### Cross-sectional

def ranks_to_ls_weights(ranks):
    ls_ranks = ranks.copy() - ranks.mean()
    long_ranks_sum = sum(ranks[ranks > 0])
    ls_weights = ls_ranks / long_ranks_sum
    ls_weights[np.isnan(ls_weights)] = 0
    return ls_weights

def scale_weights_to_sum_to_0(weights):
    weights = weights.copy()
    weights[weights < 0] = weights[weights < 0] / weights[weights < 0].abs().sum()
    weights[weights > 0] = weights[weights > 0] * weights[weights < 0].abs().sum() / weights[weights > 0].sum()
    return weights

def rank_linear_interop(signal_df):
    weight_df = signal_df.groupby('Date').rank().groupby('Date').apply(ranks_to_ls_weights, axis=1)
    return weight_df

'''
Ranks by a signal each day and goes long the top and short the bottom
Note: Specifying trade_amount overrides trade_prop
'''
def rank_trade_top_bottom(signal_df, trade_prop=0.5, one_side_trade_amount=None):
    ranks = signal_df.groupby('Date').rank().copy()
    n = ranks.notnull().groupby('Date').sum()
    if one_side_trade_amount is None:
        one_side_trade_amount = (trade_prop/2 * n).round().astype(int)
    weight_df = pd.DataFrame(index=ranks.index, columns=ranks.columns, dtype='int8')
    weight_df[ranks.gt(n - one_side_trade_amount, axis=0)] = 1
    weight_df[ranks.le(one_side_trade_amount, axis=0) & (ranks > 0)] = -1
    weight_df[ranks.gt(one_side_trade_amount, axis=0) & ranks.le(n - one_side_trade_amount, axis=0)] = 0
    weight_df[n <= 1] = 0
    weight_df = weight_df.fillna(0)
    return weight_df

'''
Tests a cross-sectional long-short model for muliple signals and multiple assets,
and runs a full cross-sectional backtest and saves results + plots
signal_df : a df multiindexed with (Date, Ticker), and signals as columns
ret_df : a df of asset returns
xs_method : a function defining how to convert rank and convert signals to weights
method_kwargs : kwargs to input to the xs_method (e.g. {'trade_prop' : 0.6} would modify the trade_prop to 0.6)
signal_vol_adj_lookback : the lookback window to compute the vol scaling of the signals, set to None to prevent vol adjusting
                          used to help ensure there is no bias in one assets signal always being ranked high because its vol is high.
flip_signals : boolean of whether to flip the signal if the pnl is negative
benchmark_name : e.g. SPX, defaults to the first column in benchmark_ret_df
save_filepath : the folder to save all the results in
variant_name : the name of the version run to append to the name of each file
'''
def xs_full_sim(signal_df : pd.DataFrame, ret_df : pd.DataFrame, benchmark_ret_df : pd.DataFrame, 
                xs_method=rank_trade_top_bottom, method_kwargs={},
                signal_vol_adj_lookback=63, train_mode=True, flip_signals=True,
                benchmark_name=None, signals_list=[], plot_title='', plot_signals_list=[], save_filepath='.', version_name='xs',
                leverage=1, adj_pnl_leverage_to_vol=False) -> dict:
    
    save_filepath += 'Train/' if train_mode else 'Test/'
    version_name += '_train' if train_mode else '_test'
    mkdir(save_filepath+'/PnL/')
    mkdir(save_filepath+'/Weights/')
    mkdir(save_filepath+'/Metrics/')
    
    ret_df = ret_df.fillna(0)[['Chg']].sort_index().copy()
    fwd_ret_df = ret_df.groupby('Ticker').shift(-1).groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0)
    true_next_day_up_down_df = cont_to_binary(fwd_ret_df).reset_index().set_index(['Ticker', 'Date'])
    if len(signals_list) > 0:
        signal_df = signal_df[signals_list].copy()
    
    # sig_weights_df = pd.DataFrame(columns=signal_df.columns, index=signal_df.index, dtype='int8')
    # sig_weights_df.to_csv(save_filepath+'/Weights/'+version_name+'_weights.csv')
    forecast_metrics_df_dict, weights_metrics_df_dict = {}, {} # classification/weights metrics for each signal
    sig_agg_pnl_df_dict, long_sig_agg_pnl_df_dict, short_sig_agg_pnl_df_dict = {}, {}, {} # pnl for each signal aggregate across all all assets in universe
    p_bar = tqdm(signal_df.columns)
    for signal in p_bar:
        cur_signal_df = pd.DataFrame({'Weight' : signal_df[signal]})
        p_bar.set_description(f'Processing {version_name} signal {signal}')
        if cur_signal_df.isnull().all().all():
            print(f'RuntimeWarning: all values in the {signal} signal are nan')
        if signal_vol_adj_lookback is not None:
            cur_signal_df = pd.DataFrame({'Weight' : (cur_signal_df['Weight'] / cur_signal_df.groupby('Ticker')['Weight'].rolling(signal_vol_adj_lookback).std()
                                                      .droplevel(0).loc[cur_signal_df.index]).astype('float32')}).dropna()
        cur_sig_weights_df = xs_method(cur_signal_df, **method_kwargs)
        ### If we are using continuous weights, we may need this
        # if signal_vol_adj_lookback is not None:
        #     cur_sig_weights_df = cur_sig_weights_df / ret_df.rolling(signal_vol_adj_lookback).std().loc[cur_sig_weights_df.index]
        #     cur_sig_weights_df = cur_sig_weights_df.apply(scale_weights_to_sum_to_0, axis=1)
        cur_sig_pnl_df = backtest_forecasts(cur_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_sig_agg_pnl = cur_sig_pnl_df.groupby('Date').sum().dropna()
        
        if cur_sig_agg_pnl['PnL'].mean() < 0 and flip_signals:
            signal = 'neg_'+signal
            cur_sig_weights_df *= -1
            cur_sig_pnl_df     *= -1
            cur_sig_agg_pnl    *= -1
        
        # Separate long and short
        cur_long_sig_weights_df = cur_sig_weights_df.copy()
        cur_long_sig_weights_df[cur_sig_weights_df < 0] = 0
        cur_short_sig_weights_df = cur_sig_weights_df.copy()
        cur_short_sig_weights_df[cur_sig_weights_df > 0] = 0
        cur_long_sig_pnl_df = backtest_forecasts(cur_long_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_short_sig_pnl_df = backtest_forecasts(cur_short_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_long_sig_agg_pnl = cur_long_sig_pnl_df.groupby('Date').sum().dropna()
        cur_short_sig_agg_pnl = cur_short_sig_pnl_df.groupby('Date').sum().dropna()
        
        # Update / save current results
        # cur_sig_weights_df.sort_index().dropna().to_csv(save_filepath+'/Weight/'+version_name+'_weights.csv', mode='a', header=False)
        cur_sig_weights_df.to_csv(save_filepath+f'/Weights/{signal}__{version_name}_weights.csv')
        sig_agg_pnl_df_dict[signal] = cur_sig_agg_pnl['PnL']
        long_sig_agg_pnl_df_dict[signal] = cur_long_sig_agg_pnl['PnL']
        short_sig_agg_pnl_df_dict[signal] = cur_short_sig_agg_pnl['PnL']
        if xs_method == rank_trade_top_bottom:
            cur_sig_weights_df_eval = cur_sig_weights_df.sort_index().groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0).reset_index().set_index(['Ticker', 'Date'])
            forecast_metrics_df_dict[signal] = classif_metrics(cur_sig_weights_df_eval['Weight'], 
                                                               true_next_day_up_down_df.loc[cur_sig_weights_df_eval.index, 'Chg']).astype('float32')
            weights_metrics_df_dict[signal] = weights_metrics(cur_sig_weights_df_eval.droplevel(0)['Weight']).astype('float32')
    
    # Save final results
    sig_agg_pnl_df = pd.DataFrame(sig_agg_pnl_df_dict)
    long_sig_agg_pnl_df = pd.DataFrame(long_sig_agg_pnl_df_dict)
    short_sig_agg_pnl_df = pd.DataFrame(short_sig_agg_pnl_df_dict)
    sig_agg_pnl_df.to_csv(save_filepath+'/PnL/'+version_name+'_agg_pnl.csv')
    
    signal_metrics_df = signal_metrics(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = signal_metrics(long_sig_agg_pnl_df, benchmark_ret_df.loc[long_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    short_signal_metrics_df = signal_metrics(short_sig_agg_pnl_df, benchmark_ret_df.loc[short_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = long_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    long_signal_metrics_df.columns = ['Long_'+col for col in long_signal_metrics_df.columns]
    short_signal_metrics_df = short_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    short_signal_metrics_df.columns = ['Short_'+col for col in short_signal_metrics_df.columns]
    signal_metrics_df = pd.concat([signal_metrics_df, long_signal_metrics_df, short_signal_metrics_df], axis=1)
    
    if len(forecast_metrics_df_dict.keys()) > 0:
        forecast_metrics_df = pd.DataFrame(forecast_metrics_df_dict).T.sort_values('Min_PPV_NPV', ascending=False)
        forecast_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_classif_metrics.csv')
        weights_metrics_df = pd.DataFrame(weights_metrics_df_dict).T
        signal_metrics_df = pd.concat([signal_metrics_df, weights_metrics_df, forecast_metrics_df], axis=1)

    signal_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_signal_metrics.csv')
    
    # Plotting
    for rank_metric in ['Min_Regime_Sharpe', 'Sharpe', 'Alpha_tstat']:
        mkdir(save_filepath+f'/Plots/{rank_metric}/')
        plot_signal_pnl(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], 
                        title=plot_title + f' Top {rank_metric}', metrics_df=signal_metrics_df, rank_metric=rank_metric,
                        interactive=False, plot_signals_list=plot_signals_list, max_signals=5)
        plt.savefig(save_filepath+f'/Plots/{rank_metric}/'+version_name+'_'+rank_metric+'_pnl.png')
        plt.close()
    
    
'''
Tests a cross-sectional long-short model for muliple signals and multiple assets,
and runs a full cross-sectional backtest and saves results + plots
ts_signal : a series of conditions indexed by Date to determine the direction of the XS weights
xs_signal_df : a df multiindexed with (Date, Ticker), and signals as columns
ret_df : a df of asset returns
xs_method : a function defining how to convert rank and convert signals to weights
method_kwargs : kwargs to input to the xs_method (e.g. {'trade_prop' : 0.6} would modify the trade_prop to 0.6)
signal_vol_adj_lookback : the lookback window to compute the vol scaling of the signals, set to None to prevent vol adjusting
                          used to help ensure there is no bias in one assets signal always being ranked high because its vol is high.
flip_signals : boolean of whether to flip the signal if the pnl is negative
benchmark_name : e.g. SPX, defaults to the first column in benchmark_ret_df
save_filepath : the folder to save all the results in
variant_name : the name of the version run to append to the name of each file
'''
def ts_xs_full_sim(ts_signal : pd.Series, xs_signal_df : pd.DataFrame, ret_df : pd.DataFrame, benchmark_ret_df : pd.DataFrame, 
                   xs_method=rank_trade_top_bottom, method_kwargs={},
                   signal_vol_adj_lookback=63, train_mode=True, flip_signals=True,
                   benchmark_name=None, signals_list=[], plot_title='', plot_signals_list=[], save_filepath='.', version_name='xs',
                   leverage=1, adj_pnl_leverage_to_vol=False) -> dict:
    
    save_filepath += 'Train/' if train_mode else 'Test/'
    version_name += '_train' if train_mode else '_test'
    mkdir(save_filepath+'/PnL/')
    mkdir(save_filepath+'/Weights/')
    mkdir(save_filepath+'/Metrics/')
    
    ret_df = ret_df.fillna(0)[['Chg']].sort_index().copy()
    fwd_ret_df = ret_df.groupby('Ticker').shift(-1).groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0)
    true_next_day_up_down_df = cont_to_binary(fwd_ret_df).reset_index().set_index(['Ticker', 'Date'])
    if len(signals_list) > 0:
        xs_signal_df = xs_signal_df[signals_list].copy()
    
    # sig_weights_df = pd.DataFrame(columns=signal_df.columns, index=signal_df.index, dtype='int8')
    # sig_weights_df.to_csv(save_filepath+'/Weights/'+version_name+'_weights.csv')
    forecast_metrics_df_dict, weights_metrics_df_dict = {}, {} # classification/weights metrics for each signal
    sig_agg_pnl_df_dict, long_sig_agg_pnl_df_dict, short_sig_agg_pnl_df_dict = {}, {}, {} # pnl for each signal aggregate across all all assets in universe
    p_bar = tqdm(xs_signal_df.columns)
    for signal in p_bar:
        cur_xs_signal_df = pd.DataFrame({'Weight' : xs_signal_df[signal]})
        p_bar.set_description(f'Processing {version_name} signal {signal}')
        if cur_xs_signal_df.isnull().all().all():
            print(f'RuntimeWarning: all values in the {signal} signal are nan')
        if signal_vol_adj_lookback is not None:
            cur_xs_signal_df = pd.DataFrame({'Weight' : (cur_xs_signal_df['Weight'] / cur_xs_signal_df.groupby('Ticker')['Weight'].rolling(signal_vol_adj_lookback).std()
                                                      .droplevel(0).loc[cur_xs_signal_df.index]).astype('float32')}).dropna()
        cur_xs_sig_weights_df = xs_method(cur_xs_signal_df, **method_kwargs)
        # Use TS signal to determine direction of XS signal
        ts_signal.index.name = 'Date'
        cur_sig_weights_df = cur_xs_sig_weights_df.merge(pd.DataFrame({'TS_Signal' : ts_signal}), left_on='Date', right_index=True).copy()
        cur_sig_weights_df.loc[cur_sig_weights_df['TS_Signal']  & (cur_sig_weights_df['Weight'] > 0), 'Weight'] = 0
        cur_sig_weights_df.loc[~cur_sig_weights_df['TS_Signal'] & (cur_sig_weights_df['Weight'] < 0), 'Weight'] = 0
        # cur_sig_weights_df[(cur_sig_weights_df < 0).multiply(ts_signal, axis=0)] = 0
        # cur_sig_weights_df[(cur_sig_weights_df > 0).multiply(~ts_signal, axis=0)] = 0
        cur_sig_weights_df = cur_sig_weights_df[['Weight']]
        cur_sig_pnl_df = backtest_forecasts(cur_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_sig_agg_pnl = cur_sig_pnl_df.groupby('Date').sum().dropna()
        
        if cur_sig_agg_pnl['PnL'].mean() < 0 and flip_signals:
            signal = 'neg_'+signal
            cur_sig_weights_df *= -1
            cur_sig_pnl_df     *= -1
            cur_sig_agg_pnl    *= -1
        
        # Separate long and short
        cur_long_sig_weights_df = cur_sig_weights_df.copy()
        cur_long_sig_weights_df[cur_sig_weights_df < 0] = 0
        cur_short_sig_weights_df = cur_sig_weights_df.copy()
        cur_short_sig_weights_df[cur_sig_weights_df > 0] = 0
        cur_long_sig_pnl_df = backtest_forecasts(cur_long_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_short_sig_pnl_df = backtest_forecasts(cur_short_sig_weights_df, ret_df, leverage=leverage, adj_pnl_leverage_to_vol=adj_pnl_leverage_to_vol)
        cur_long_sig_agg_pnl = cur_long_sig_pnl_df.groupby('Date').sum().dropna()
        cur_short_sig_agg_pnl = cur_short_sig_pnl_df.groupby('Date').sum().dropna()
        
        # Update / save current results
        # cur_sig_weights_df.sort_index().dropna().to_csv(save_filepath+'/Weight/'+version_name+'_weights.csv', mode='a', header=False)
        cur_sig_weights_df.to_csv(save_filepath+f'/Weights/{signal}__{version_name}_weights.csv')
        sig_agg_pnl_df_dict[signal] = cur_sig_agg_pnl['PnL']
        long_sig_agg_pnl_df_dict[signal] = cur_long_sig_agg_pnl['PnL']
        short_sig_agg_pnl_df_dict[signal] = cur_short_sig_agg_pnl['PnL']
        if xs_method == rank_trade_top_bottom:
            cur_sig_weights_df_eval = cur_sig_weights_df.sort_index().groupby('Ticker').apply(lambda x : x.iloc[:-1]).droplevel(0).reset_index().set_index(['Ticker', 'Date'])
            forecast_metrics_df_dict[signal] = classif_metrics(cur_sig_weights_df_eval['Weight'], 
                                                               true_next_day_up_down_df.loc[cur_sig_weights_df_eval.index, 'Chg']).astype('float32')
            weights_metrics_df_dict[signal] = weights_metrics(cur_sig_weights_df_eval.droplevel(0)['Weight']).astype('float32')
    
    # Save final results
    sig_agg_pnl_df = pd.DataFrame(sig_agg_pnl_df_dict)
    long_sig_agg_pnl_df = pd.DataFrame(long_sig_agg_pnl_df_dict)
    short_sig_agg_pnl_df = pd.DataFrame(short_sig_agg_pnl_df_dict)
    sig_agg_pnl_df.to_csv(save_filepath+'/PnL/'+version_name+'_agg_pnl.csv')
    
    signal_metrics_df = signal_metrics(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = signal_metrics(long_sig_agg_pnl_df, benchmark_ret_df.loc[long_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    short_signal_metrics_df = signal_metrics(short_sig_agg_pnl_df, benchmark_ret_df.loc[short_sig_agg_pnl_df.index], benchmark_name=benchmark_name)
    long_signal_metrics_df = long_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    long_signal_metrics_df.columns = ['Long_'+col for col in long_signal_metrics_df.columns]
    short_signal_metrics_df = short_signal_metrics_df[['Sharpe', 'Avg_Annual_Ret', 'Max_Drawdown']]
    short_signal_metrics_df.columns = ['Short_'+col for col in short_signal_metrics_df.columns]
    signal_metrics_df = pd.concat([signal_metrics_df, long_signal_metrics_df, short_signal_metrics_df], axis=1)
    
    if len(forecast_metrics_df_dict.keys()) > 0:
        forecast_metrics_df = pd.DataFrame(forecast_metrics_df_dict).T.sort_values('Min_PPV_NPV', ascending=False)
        forecast_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_classif_metrics.csv')
        weights_metrics_df = pd.DataFrame(weights_metrics_df_dict).T
        signal_metrics_df = pd.concat([signal_metrics_df, weights_metrics_df, forecast_metrics_df], axis=1)

    signal_metrics_df.to_csv(save_filepath+'/Metrics/'+version_name+'_signal_metrics.csv')
    
    # Plotting
    for rank_metric in ['Min_Regime_Sharpe', 'Sharpe', 'Alpha_tstat']:
        mkdir(save_filepath+f'/Plots/{rank_metric}/')
        plot_signal_pnl(sig_agg_pnl_df, benchmark_ret_df.loc[sig_agg_pnl_df.index], 
                        title=plot_title + f' Top {rank_metric}', metrics_df=signal_metrics_df, rank_metric=rank_metric,
                        interactive=False, plot_signals_list=plot_signals_list, max_signals=5)
        plt.savefig(save_filepath+f'/Plots/{rank_metric}/'+version_name+'_'+rank_metric+'_pnl.png')
        plt.close()
        
        