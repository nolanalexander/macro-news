import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.offline import iplot
import matplotlib.pyplot as plt
import statsmodels.api as sm

from naive_backtest.metrics.strategy_metrics import sharpe, min_regime_sharpe


def plot_mult_ts(ts_df : pd.DataFrame, title='', figsize=(12,8), interactive=False):
    if not interactive:
        ts_df.plot(title=title, figsize=figsize)
    else:
        data = [go.Scatter(x=ts_df.index, y=ts_df[s], name=s) for s in list(ts_df)]
        layout = {'title' : title}
        fig = go.Figure(data=data, layout=layout)
        iplot(fig)
        
'''
Selects signals 
'''
def select_signals(sig_pnl_df, max_signals, metrics_df, rank_metric='Min_Regime_Sharpe', max_corr=0.5, 
                   metric_threshold=0.1, sharpe_threshold=0.5, days_traded_threshold=0.05):
    sig_pnl_df = sig_pnl_df.dropna().copy()
    signal_metrics = metrics_df[rank_metric]
    signal_metrics = signal_metrics[~pd.isnull(signal_metrics) & 
                                    (signal_metrics >= metric_threshold) & 
                                    (metrics_df['Sharpe'] >= sharpe_threshold) &
                                    (metrics_df['Prop_Days_Traded'] >= days_traded_threshold)].sort_values(ascending=False)
    sig_pnl_df = sig_pnl_df[signal_metrics.index].copy()
    if len(sig_pnl_df.columns) == 0:
        print(f'Warning: All signals had values less than {metric_threshold} for the rank_metric: {rank_metric}')
        return sig_pnl_df
    reduc_sig_pnl_df = sig_pnl_df.iloc[:,[0]]
    num_signals_left_to_select = max_signals - 1
    for i in range(1,len(sig_pnl_df.columns)):
        if num_signals_left_to_select <= 0:
            break
        candidate_signal = sig_pnl_df.iloc[:,i]
        regr = sm.OLS(candidate_signal, sm.add_constant(reduc_sig_pnl_df)).fit()
        corr = np.sqrt(regr.rsquared)
        if corr <= max_corr:
            reduc_sig_pnl_df = pd.concat([reduc_sig_pnl_df, sig_pnl_df.iloc[:,[i]]], axis=1)
            num_signals_left_to_select -= 1
    return reduc_sig_pnl_df
    
    
def plot_signal_pnl(sig_pnl_df : pd.DataFrame, benchmarks_pnl_df : pd.DataFrame, 
                    title='', figsize=(12,8), interactive=False, 
                    max_signals=None, metrics_df=None, rank_metric='Min_Regime_Sharpe', 
                    metric_threshold=0, max_corr=0.5, plot_signals_list=[]):
    sig_pnl_df = sig_pnl_df.copy()
    if len(plot_signals_list) > 0:
        sig_pnl_df = sig_pnl_df[plot_signals_list]
    if max_signals is not None:
        sig_pnl_df = select_signals(sig_pnl_df, max_signals, metrics_df.loc[~pd.Series(metrics_df.index).isin(benchmarks_pnl_df.columns).values], 
                                    rank_metric=rank_metric, metric_threshold=metric_threshold, max_corr=max_corr).copy()
    sig_and_benchmark_pnl_df = pd.concat([sig_pnl_df, benchmarks_pnl_df[benchmarks_pnl_df.index >= sig_pnl_df.index[0]]], axis=1)
    ts_cum_pnl_df = sig_and_benchmark_pnl_df.apply(np.cumsum) * 100
    plot_mult_ts(ts_cum_pnl_df, title=title, figsize=figsize, interactive=interactive)
    
    