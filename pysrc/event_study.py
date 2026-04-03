import pandas as pd
import numpy as np
import logging
from scipy.stats import ttest_ind, ttest_1samp
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm
import os

import portfolio_metrics
import helpers as hlp

def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)

def event_ttest(event_rets, non_event_rets=None, population_rets=None, ttest_num_samps=2):
    if ttest_num_samps == 1:
        ttest_res = ttest_1samp(event_rets, population_rets.mean())
    elif ttest_num_samps == 2:
        ttest_res = ttest_ind(event_rets, non_event_rets)
    else:
        raise ValueError('Invalid ttest_num_samps: ' + str(ttest_num_samps))
    return ttest_res

def shift_no_dup(x, periods, freq=None, fillna=0):
    '''
    Shift function that handles when freq='B', and multiple days are shifted onto 
    the same business day. For example, if Friday, Saturday, and Sunday are in the 
    index, the shift(freq='B'), will shift all three days to Monday, and create 3 
    repeat indices on that Monday. This function will handle theses duplicate indices.
    '''
    if periods == 0:
        return x
    x_shift = x.shift(periods, freq=freq)
    x_shift = x_shift.groupby(x_shift.index).max().reindex(x.index)
    if fillna is not None:
        x_shift = x_shift.fillna(fillna)
    return x_shift

def trimmed_mean(x, prop_keep=0.67):
    oneside_trim_prop = (1 - prop_keep) / 2
    oneside_trim_count = int(round(oneside_trim_prop * len(x)))
    x = pd.Series(x).sort_values().copy()
    x_trimmed = x[oneside_trim_count:-oneside_trim_count]
    return x_trimmed.mean()

def test_event_timedelta(is_event_df : pd.DataFrame, log_ret_df : pd.DataFrame, num_days_around=5, 
                         is_holiday_df=None, event_is_holiday=False, drop_zeros=False):
    '''
    Tests returns of a set of specific days around the event date
    '''
    logging.debug('begin test_event_timedelta()')
    if type(is_event_df) == pd.Series:
        is_event_df = is_event_df.to_frame()
    if type(log_ret_df) == pd.Series:
        log_ret_df = log_ret_df.to_frame()
    
    if event_is_holiday:
        is_holiday_df = is_event_df
    if is_holiday_df is not None and (is_event_df.shape == is_holiday_df.shape) and (is_event_df == is_holiday_df).all().all():
        event_is_holiday = True
    
    res_df = pd.DataFrame(columns=['time_delta', 'tstat', 'pval', 
                                   'event_sharpe', 'nonevent_sharpe', 'avg_event_return', 'avg_nonevent_return',
                                   'median_event_return', 'median_nonevent_return', 
                                   'trimmed_mean_event_return', 'trimmed_mean_nonevent_return'])
    for day_delta in range(-num_days_around, num_days_around+1):
        cur_is_event_df = pd.DataFrame(columns=is_event_df.columns, index=is_event_df.index)
        for country in is_event_df.columns:
            if is_holiday_df is not None:
                holidays = is_holiday_df.index[is_holiday_df[country]].dropna()
                freq = pd.tseries.offsets.CustomBusinessDay(holidays=holidays)
            else:
                freq = 'B'
                
            cur_is_event = is_event_df[country].copy()
                
            cur_is_event_df[country] = shift_no_dup(cur_is_event, day_delta, freq=freq, fillna=False)
            logging.debug('cur_is_event_df: \n ' + str(cur_is_event_df.head()))
            
        if is_holiday_df is not None:
            log_ret_df = log_ret_df.copy()
            log_ret_df[is_holiday_df] = np.nan
        
        non_event_ret_df = log_ret_df[~cur_is_event_df]
        logging.debug('non_event_avg_ret_df: \n' + str(non_event_ret_df.head()))
        event_ret_df = log_ret_df[cur_is_event_df]
        logging.debug('event_avg_ret_df: \n' + str(event_ret_df.head()))
        
        population_rets = log_ret_df.stack().dropna()
        logging.debug('population_rets: \n' + str(population_rets.head()))
        non_event_rets = non_event_ret_df.stack().dropna()
        logging.debug('non_event_rets: \n' + str(non_event_rets.head()))
        event_rets = event_ret_df.stack().dropna()
        logging.debug('event_rets: \n' + str(event_rets.head()))
        
        ttest_res = event_ttest(event_rets, non_event_rets)
        if drop_zeros:
            event_ret_df = event_ret_df[~np.isclose(event_ret_df,0)]
            non_event_ret_df = non_event_ret_df[~np.isclose(non_event_ret_df,0)]
        event_port_rets = event_ret_df.mean(1).dropna()
        nonevent_port_rets = non_event_ret_df.mean(1).dropna()
        cur_res = pd.Series([day_delta, ttest_res.statistic, ttest_res.pvalue, 
                             sharpe(event_port_rets), sharpe(nonevent_port_rets),
                             event_port_rets.mean(), nonevent_port_rets.mean(),
                             event_port_rets.median(), nonevent_port_rets.median(),
                             trimmed_mean(event_port_rets), trimmed_mean(nonevent_port_rets)], index=res_df.columns)
        logging.debug('cur_res: \n' + str(cur_res))
        res_df.loc[len(res_df.index)] = cur_res
    
    res_df['cumul_avg_event_return'] = res_df['avg_event_return'].fillna(0).cumsum()
    res_df = res_df.set_index('time_delta')
    res_df.index = res_df.index.astype(int)
    logging.debug('finished test_event_timedelta()')
    return res_df

def get_holding_df(is_event_df : pd.DataFrame, holding_periods_before : pd.Series, holding_periods_after : pd.Series,
                   is_holiday_df=None, event_is_holiday=False):
    is_holding_event_df = pd.DataFrame(False, index=is_event_df.index, 
                                       columns=is_event_df.columns).copy()
    for country in is_event_df.columns:
        cur_is_event = is_event_df[country].copy()
        
        cur_is_holding = pd.Series(False, index=is_event_df.index)
        
        if type(holding_periods_before) not in [pd.Series, np.array, list] :
            cur_holding_before = holding_periods_before
            cur_holding_after = holding_periods_after
        else:
            cur_holding_before = holding_periods_before[country]
            cur_holding_after = holding_periods_after[country]
        
        if event_is_holiday:
            is_holiday_df = is_event_df
        if is_holiday_df is not None and (is_event_df.shape == is_holiday_df.shape) and (is_event_df == is_holiday_df).all().all():
            event_is_holiday = True
            
        if is_holiday_df is not None:
            holidays = is_holiday_df.index[is_holiday_df[country]].dropna()
            freq = pd.tseries.offsets.CustomBusinessDay(holidays=holidays)
        else:
            freq = 'B'
            
        for i in range(-cur_holding_before, cur_holding_after+1):
            if event_is_holiday and (i == 0) and (cur_holding_after == 0):
                continue # used to ensure that not holding over holiday when days after is 0
            cur_is_holding = cur_is_holding | shift_no_dup(cur_is_event, i, freq=freq, fillna=False)
            
        is_holding_event_df[country] = cur_is_holding
    return is_holding_event_df

def fill_flyer_gaps(weight_df, freq='B'):
    ''' 
    Handles flyer trades where you quickly trade, sell, and then trade, leading to higher transaction cost
    '''
    weight_df[(shift_no_dup(weight_df, 1, freq=freq, fillna=0) != 0) & 
            (weight_df == 0) & 
            (shift_no_dup(weight_df, -1, freq=freq, fillna=0) != 0)] = shift_no_dup(weight_df, 1, freq=freq, fillna=0)
    return weight_df

def test_holding(is_event_df : pd.DataFrame, log_ret_df : pd.DataFrame, 
                 holding_period_before_list=[-2, -1, 0, 1, 2, 3, 4, 5], 
                 holding_period_after_list=[-2, -1, 0, 1, 2, 3, 4, 5], 
                 ttest_num_samps=2, agg_year=False,
                 event_is_holiday=False, fill_trade_gap=False, is_holiday_df=None, drop_zeros=False):
    '''
    Tests holding periods for an event with a T-test and calculating metrics like Sharpe
    '''
    if type(is_event_df) == pd.Series:
        is_event_df = is_event_df.to_frame()
    if type(log_ret_df) == pd.Series:
        log_ret_df = log_ret_df.to_frame()
    is_event_df.columns = log_ret_df.columns
    hold_res_df = pd.DataFrame(columns=['holding_period_before', 'holding_period_after', 'tstat', 'pval', 
                                        'event_sharpe', 'nonevent_sharpe', 'avg_event_return', 'avg_nonevent_return',
                                        'median_event_return', 'median_nonevent_return'])
    
    if is_holiday_df is not None:
        log_ret_df = log_ret_df.copy()
        log_ret_df[is_holiday_df] = np.nan
    
    for holding_period_before in holding_period_before_list:
        for holding_period_after in holding_period_after_list:
            logging.debug('holding_period_before: ' + str(holding_period_before))
            logging.debug('holding_period_after: ' + str(holding_period_after))
            
            days_on_per_trade = holding_period_before + holding_period_after
            if np.sign(holding_period_before) != np.sign(holding_period_after):
                days_on_per_trade += 1
            logging.debug('days_on_per_trade: ' + str(days_on_per_trade))
            
            if ((holding_period_before < 0 and holding_period_before + holding_period_after < 0) or 
                (holding_period_after < 0 and holding_period_before + holding_period_after < 0)):
                continue
            
            holding_periods_before = pd.Series(holding_period_before, index=is_event_df.columns)
            holding_periods_after = pd.Series(holding_period_after, index=is_event_df.columns)
            
            is_holding_event_df = get_holding_df(is_event_df, holding_periods_before, holding_periods_after,
                                                 event_is_holiday=event_is_holiday, is_holiday_df=is_holiday_df)

            if fill_trade_gap:
                is_holding_event_df = fill_flyer_gaps(is_holding_event_df, freq='B')
            
            logging.debug('is_holding_event_df: \n' + str(is_holding_event_df.head()))
            
            non_event_ret_df = log_ret_df[~is_holding_event_df]
            logging.debug('non_event_avg_ret_df: \n' + str(non_event_ret_df.head()))
            event_ret_df = log_ret_df[is_holding_event_df]
            logging.debug('event_avg_ret_df: \n' + str(event_ret_df.head()))
            
            if drop_zeros:
                log_ret_df = log_ret_df[~np.isclose(log_ret_df,0)]
                event_ret_df = event_ret_df[~np.isclose(event_ret_df,0)]
                non_event_ret_df = non_event_ret_df[~np.isclose(non_event_ret_df,0)]
            
            population_rets = log_ret_df.stack().dropna()
            logging.debug('population_rets: \n' + str(population_rets.head()))
            non_event_rets = non_event_ret_df.stack().dropna()
            logging.debug('non_event_rets: \n' + str(non_event_rets.head()))
            event_rets = event_ret_df.stack().dropna()
            logging.debug('event_rets: \n' + str(event_rets.head()))

            ttest_res = event_ttest(event_rets, non_event_rets, population_rets, ttest_num_samps)
            logging.debug('ttest_res: ' + str(ttest_res))
            
            population_rets = log_ret_df.stack().dropna()
            event_rets = event_ret_df.mean(1)
            non_event_rets = non_event_ret_df.mean(1)
            if agg_year:
                event_rets = event_rets.groupby(pd.Grouper(freq="Y")).mean()
                non_event_rets = non_event_rets.groupby(pd.Grouper(freq="Y")).mean()
            
            cur_res = pd.Series([holding_period_before, holding_period_after, ttest_res.statistic, ttest_res.pvalue, 
                                 sharpe(event_rets), sharpe(non_event_rets), 
                                 event_rets.mean() * days_on_per_trade, non_event_rets.mean() * days_on_per_trade,
                                 event_rets.median() * days_on_per_trade, non_event_rets.median() * days_on_per_trade], index=hold_res_df.columns)
            logging.debug('cur_res: \n' + str(cur_res))
            hold_res_df.loc[len(hold_res_df.index)] = cur_res
    
    hold_res_df['event_excess_return'] = hold_res_df['avg_event_return'] - hold_res_df['avg_nonevent_return']
    hold_res_df[['holding_period_before', 'holding_period_after']] = hold_res_df[['holding_period_before', 'holding_period_after']].astype(int)
    hold_res_df = hold_res_df.set_index(['holding_period_before', 'holding_period_after'])
    return hold_res_df

def test_event(is_event_df : pd.DataFrame, log_ret_df : pd.DataFrame, 
               holding_period_before_list=[-1, 0, 1, 2, 3, 4, 5], 
               holding_period_after_list=[-1, 0, 1, 2, 3, 4, 5], 
               ttest_num_samps=2, lookback_years=None, num_days_around=5, 
               agg_year=False, event_is_holiday=False, fill_trade_gap=False,
               is_holiday_df=None):
    '''
    Runs an Event Study: ttest of whether the returns around events are statistically greater than others
    is_event_df : dataframe of whether the date is an event for that asset
    log_ret_df       : log returns
    holding_period_before_list : list of holding periods before to test
    holding_period_after_list : list of holding periods after to test
    ttest_num_samp   : 1 is a one-sample ttest of event returns to population, and 
                       2 is a two-sample ttest of event returns to non-event returns
    exclude_zeros    : whether to exclude samples with 0 return
    fill_trade_gap   : a gap is when one day trades, then next day sells, then next trade trades.
                       This leads to high transaction costs, so you would want to hold for the
                       entire period instead of selling to reduce transaction cost.
    '''
    
    logging.debug('begin event_study()')
    
    if len(is_event_df.shape) < 2 and len(log_ret_df.shape) < 2:
        is_event_df = is_event_df.to_frame()
        log_ret_df = log_ret_df.to_frame()
        
    if lookback_years is not None:
        is_event_df = is_event_df.iloc[-int(252*lookback_years):].copy()
        log_ret_df = log_ret_df.iloc[-int(252*lookback_years):].copy()
    
    hold_res_df = test_holding(is_event_df, log_ret_df, 
                            holding_period_before_list=holding_period_before_list, 
                            holding_period_after_list=holding_period_after_list, 
                            ttest_num_samps=ttest_num_samps,
                            agg_year=agg_year, event_is_holiday=event_is_holiday, 
                            is_holiday_df=is_holiday_df, fill_trade_gap=fill_trade_gap)
    
    time_delta_ttest_res = test_event_timedelta(is_event_df, log_ret_df, num_days_around, 
                                                is_holiday_df=is_holiday_df, event_is_holiday=event_is_holiday)
    logging.debug('finished event_study()')
    return hold_res_df, time_delta_ttest_res

def backtest_event_portfolio(is_event_df : pd.DataFrame, rets_df : pd.DataFrame, 
                             holding_periods_before : pd.Series, 
                             holding_periods_after : pd.Series, 
                             event_is_holiday=False, fill_trade_gap=True,
                             is_holiday_df=None):
    is_holding_df = get_holding_df(is_event_df, holding_periods_before, holding_periods_after, 
                                   event_is_holiday=event_is_holiday, is_holiday_df=is_holiday_df)
    if fill_trade_gap:
        is_holding_df = fill_flyer_gaps(is_holding_df)
        
    event_rets_df = is_holding_df.astype(float) * rets_df
    
    risk_parity_weights = 1/rets_df.std()
    risk_parity_weights /= risk_parity_weights.sum()
    weighted_rets_df = event_rets_df.multiply(risk_parity_weights, axis=1)
    backtest_rets = weighted_rets_df.sum(1)
    
    indiv_metrics_df = event_rets_df.apply(lambda x : portfolio_metrics.get_portfolio_metrics(x))
    
    return is_holding_df, weighted_rets_df, indiv_metrics_df

def backtest_event_portfolio_hedged(is_event_df : pd.DataFrame, rets_df : pd.DataFrame, 
                             holding_periods_before : pd.Series, 
                             holding_periods_after : pd.Series, 
                             event_is_holiday=False, fill_trade_gap=True,
                             is_holiday_df=None):
    is_holding_df = get_holding_df(is_event_df, holding_periods_before, holding_periods_after, 
                                   event_is_holiday=event_is_holiday, is_holiday_df=is_holiday_df)
    if fill_trade_gap:
        is_holding_df = fill_flyer_gaps(is_holding_df)
        
    weight_df = is_holding_df.astype(float)
    weight_is_0_df = pd.DataFrame(np.isclose(weight_df, 0), index=weight_df.index, columns=weight_df.columns)
    
    for ix in weight_df.index:
        rowsum = weight_df.loc[ix].sum()
        if not np.isclose(rowsum, 0):
            row_is_zero = weight_is_0_df.loc[ix]
            weight_df.loc[ix, row_is_zero] = max(-rowsum/row_is_zero.sum(), -1)
        
    event_rets_df = weight_df.astype(float) * rets_df
    
    risk_parity_weights = 1/rets_df.std()
    risk_parity_weights /= risk_parity_weights.sum()
    weighted_rets_df = event_rets_df.multiply(risk_parity_weights, axis=1)
    backtest_rets = weighted_rets_df.sum(1)
    
    indiv_metrics_df = event_rets_df.apply(lambda x : portfolio_metrics.get_portfolio_metrics(x))
    
    return is_holding_df, backtest_rets, indiv_metrics_df

def backtest_eomhd_portfolio(is_eom_df : pd.DataFrame, is_hd_df : pd.DataFrame,  rets_df : pd.DataFrame, 
                             holding_period_params_df : pd.DataFrame,
                             eom_weight=1, hd_weight=1, eom_and_hd_weight=1.5,
                             fill_trade_gap=True, avg_params=False):
    if not avg_params:
        is_holding_eom_df = get_holding_df(is_eom_df, holding_period_params_df['me_holding_period_before'], 
                                        holding_period_params_df['me_holding_period_after'], 
                                        event_is_holiday=False, is_holiday_df=is_hd_df)
        is_holding_hd_df = get_holding_df(is_hd_df, holding_period_params_df['hd_holding_period_before'], 
                                        holding_period_params_df['hd_holding_period_after'], 
                                        event_is_holiday=True, is_holiday_df=is_hd_df)
    else:
        is_holding_eom_df = get_holding_df(is_eom_df, int(round(holding_period_params_df['me_holding_period_before'].mean())), 
                                        int(round(holding_period_params_df['me_holding_period_after'].mean())), 
                                        event_is_holiday=False, is_holiday_df=is_hd_df)
        is_holding_hd_df = get_holding_df(is_hd_df, int(round(holding_period_params_df['hd_holding_period_before'].mean())), 
                                        int(round(holding_period_params_df['hd_holding_period_after'].mean())), 
                                        event_is_holiday=True, is_holiday_df=is_hd_df)
    is_holding_eom_or_hd_df = (is_holding_eom_df | is_holding_hd_df).copy()
    eom_hd_weight_df = is_holding_eom_or_hd_df.astype(int).copy()
    eom_hd_weight_df[is_holding_eom_df] = eom_weight
    eom_hd_weight_df[is_holding_hd_df] = hd_weight
    eom_hd_weight_df[is_holding_eom_df & is_holding_hd_df] = eom_and_hd_weight
    
    if fill_trade_gap:
        eom_hd_weight_df = fill_flyer_gaps(eom_hd_weight_df)
        
    event_rets_df = eom_hd_weight_df * rets_df
    
    risk_parity_weights = 1/rets_df.std()
    risk_parity_weights /= risk_parity_weights.sum()
    weighted_rets_df = event_rets_df.multiply(risk_parity_weights, axis=1)
    backtest_rets = weighted_rets_df.sum(1)
    
    indiv_metrics_df = event_rets_df.apply(lambda x : portfolio_metrics.get_portfolio_metrics(x[~np.isclose(x, 0)].dropna()))
    
    return eom_hd_weight_df, backtest_rets, indiv_metrics_df

def backtest_eom_and_hd_portfolio(is_eom_df : pd.DataFrame, is_hd_df : pd.DataFrame,  rets_df : pd.DataFrame, 
                             holding_period_params_df : pd.DataFrame,
                             fill_trade_gap=True):
    is_holding_eom_df = get_holding_df(is_eom_df, holding_period_params_df['me_holding_period_before'], 
                                       holding_period_params_df['me_holding_period_after'], 
                                       event_is_holiday=False, is_holiday_df=is_hd_df)
    is_holding_hd_df = get_holding_df(is_hd_df, holding_period_params_df['hd_holding_period_before'], 
                                       holding_period_params_df['hd_holding_period_after'], 
                                       event_is_holiday=True, is_holiday_df=is_hd_df)
    is_holding_eom_or_hd_df = (is_holding_eom_df & is_holding_hd_df).copy()
    eom_hd_weight_df = is_holding_eom_or_hd_df.astype(int).copy()
    
    if fill_trade_gap:
        eom_hd_weight_df = fill_flyer_gaps(eom_hd_weight_df)
        
    event_rets_df = eom_hd_weight_df * rets_df
    
    risk_parity_weights = 1/rets_df.std()
    risk_parity_weights /= risk_parity_weights.sum()
    weighted_rets_df = event_rets_df.multiply(risk_parity_weights, axis=1)
    backtest_rets = weighted_rets_df.sum(1)
    
    indiv_metrics_df = event_rets_df.apply(lambda x : portfolio_metrics.get_portfolio_metrics(x[~np.isclose(x, 0)].dropna()))
    
    return eom_hd_weight_df, backtest_rets, indiv_metrics_df

def plot_avg_around(avg_rets_around, study_name, median_rets_around=None, name=None):
    plt.figure(figsize=(10,4))
    plt.bar(avg_rets_around.index.astype(int), avg_rets_around * 100, label='Average', alpha=0.7)
    if median_rets_around is not None:
        plt.bar(median_rets_around.index, median_rets_around * 100, label='Median', alpha=0.7)
    plt.ylabel('Return (%)')
    plt.xlabel('Day')
    plt.xticks(avg_rets_around.index.astype(int))
    plt.title('Average ' + name + ' Returns Around ' + study_name)
    plt.legend()
    plt.show()
    
def plot_median_around(median_rets_around, study_name, avg_rets_around=None, name=None):
    plt.figure(figsize=(10,4))
    plt.bar(median_rets_around.index.astype(int), median_rets_around * 100, label='Median', alpha=0.7)
    if avg_rets_around is not None:
        plt.bar(avg_rets_around.index, avg_rets_around * 100, label='Average', alpha=0.7)
    plt.ylabel('Return (%)')
    plt.xlabel('Day')
    plt.xticks(median_rets_around.index.astype(int))
    plt.title('Median ' + name + ' Returns Around ' + study_name)
    plt.legend()
    plt.show()

def plot_cum_avg_around(cum_avgs_around, name, study_name, median=False, is_yield_chg=False,
                        y_min=None, y_max=None):
    ylabel = 'Return (%)' if not is_yield_chg else 'Yield Change (bps)'
    multiplier = 100 if not is_yield_chg else 10000
    plt.figure(figsize=(10,4))
    
    if type(cum_avgs_around) == pd.DataFrame:
        for col in cum_avgs_around:
            plt.plot(cum_avgs_around.index, cum_avgs_around[col] * multiplier, ylabel=col)
    else:
        plt.plot(cum_avgs_around.index, cum_avgs_around * multiplier)
         
    metric_name = 'Avg' if not median else 'Median'
    plt.ylabel(f'{metric_name} ' + ylabel)
    plt.xlabel('Day')
    plt.xticks(cum_avgs_around.index.astype(int))
    plt.title(name + f' Cumulative {metric_name} Returns Around ' + study_name)
    if y_min is not None and y_max is not None:
        plt.ylim(y_min, y_max)
        
    if type(cum_avgs_around) == pd.DataFrame:
        plt.legend()
    plt.show()
    
def plot_avg_median_around(avg_rets_around, median_rets_around, trim_mean_rets_around, study_name, name, 
                           is_yield_chg=False, int_x_axis=True, y_min=None, y_max=None):
    ylabel = 'Return (%)' if not is_yield_chg else 'Yield Change (bps)'
    multiplier = 100 if not is_yield_chg else 10000
    
    if int_x_axis:
        avg_rets_around = avg_rets_around.copy()
        median_rets_around = median_rets_around.copy()
        trim_mean_rets_around = trim_mean_rets_around.copy()
        avg_rets_around.index = avg_rets_around.index.astype(int)
        median_rets_around.index = median_rets_around.index.astype(int)
        trim_mean_rets_around.index = trim_mean_rets_around.index.astype(int)
    
    fig, axs = plt.subplots(1, 3, figsize=(14,4), sharey=True)
    fig.suptitle(name + ' ' + ('Returns' if not is_yield_chg else 'Yield Chg') + ' Around ' + study_name)
    avg_colors = ['g' if m > 0 else 'r' for m in avg_rets_around]
    axs[0].set_axisbelow(True)
    axs[0].grid()
    axs[0].bar(avg_rets_around.index, avg_rets_around * multiplier, label='Average', color=avg_colors)
    axs[0].set_ylabel(ylabel)
    axs[0].set_xlabel('Day')
    if len(avg_rets_around.index) < 21:
        axs[0].set_xticks(avg_rets_around.index)
    axs[0].set_title('Average')
    if y_min is not None and y_max is not None:
        axs[0].set_ylim(y_min, y_max)
    
    median_colors = ['g' if m > 0 else 'r' for m in median_rets_around]
    axs[1].set_axisbelow(True)
    axs[1].grid()
    axs[1].bar(median_rets_around.index, median_rets_around * multiplier, label='Median', color=median_colors)
    axs[1].set_xlabel('Day')
    if len(median_rets_around.index) < 21:
        axs[1].set_xticks(median_rets_around.index)
    axs[1].set_title('Median')
    axs[1].yaxis.set_tick_params(labelbottom=True)
    if y_min is not None and y_max is not None:
        axs[1].set_ylim(y_min, y_max)
    
    trim_mean_colors = ['g' if m > 0 else 'r' for m in trim_mean_rets_around]
    axs[2].set_axisbelow(True)
    axs[2].grid()
    axs[2].bar(trim_mean_rets_around.index, trim_mean_rets_around * multiplier, label='Trimmed Mean', color=trim_mean_colors)
    axs[2].set_xlabel('Day')
    if len(trim_mean_rets_around.index) < 21:
        axs[2].set_xticks(trim_mean_rets_around.index)
    axs[2].set_title('Trimmed Mean')
    axs[2].yaxis.set_tick_params(labelbottom=True)
    if y_min is not None and y_max is not None:
        axs[2].set_ylim(y_min, y_max)
    
    plt.show()
    
def test_event_for_all_tickers(is_event_df, chgs_df, data_dir, study_name, chgs_are_yields=False, 
                               min_tdelta=-1, max_tdelta=7, num_days_around=None):
    
    if num_days_around is None:
        num_days_around = max_tdelta

    holding_df, tdelta_df = pd.DataFrame(), pd.DataFrame()
    for col in tqdm(chgs_df.columns):
        cur_holding_df, cur_tdelta_df = test_event(is_event_df[col], chgs_df[col], 
                                                    holding_period_before_list=np.arange(min_tdelta,max_tdelta+1), 
                                                    holding_period_after_list=np.arange(min_tdelta,max_tdelta+1),
                                                    num_days_around=num_days_around,
                                                    )
        
        # cur_tdelta_df = event_study.test_event_timedelta(is_event_df[col], yld_chg_df[col], num_days_around=7)
        cur_holding_df = cur_holding_df.reset_index()
        cur_holding_df['ticker'] = col
        cur_holding_df = cur_holding_df.set_index(['ticker', 'holding_period_before', 'holding_period_after'])
        holding_df = pd.concat([holding_df, cur_holding_df])
        if chgs_are_yields:
            holding_df[['tstat', 'event_sharpe', 'avg_event_return']] *= -1
        holding_df.to_csv(os.path.join(data_dir, 'processed', study_name.lower()+'_holding_stats.csv'))
        
        cur_tdelta_df = cur_tdelta_df.reset_index()
        cur_tdelta_df['ticker'] = col
        cur_tdelta_df = cur_tdelta_df.set_index(['ticker', 'time_delta'])
        tdelta_df = pd.concat([tdelta_df, cur_tdelta_df])
        tdelta_df.to_csv(os.path.join(data_dir, 'processed', study_name.lower()+'_tdelta_stats.csv'))
        
    return holding_df, tdelta_df

def display_event_study_results(chgs_df, event_params_df, data_dir, study_name, is_yield_chg=False):
    holding_df = pd.read_csv(os.path.join(data_dir, 'processed', study_name.lower()+'_holding_stats.csv'), index_col=['ticker', 'holding_period_before', 'holding_period_after'])
    tdelta_df = pd.read_csv(os.path.join(data_dir, 'processed', study_name.lower()+'_tdelta_stats.csv'), index_col=['ticker', 'time_delta'])
    
    for col in chgs_df.columns:
        print(col)
        cur_params = event_params_df.loc[col, ['Holding Before', 'Holding After']]
        holding_df_display = (holding_df.loc[holding_df.index.get_level_values('ticker') == col, 
                            ['tstat', 'pval', 'event_sharpe','avg_event_return']]
                .sort_values('tstat', ascending=False).round({'tstat' : 2, 'pval' : 5, 'event_sharpe' : 2, 'avg_event_return' : 5})
                # .head()
                .loc[[tuple([col] + list(cur_params))]])
        holding_df_index_names = list(holding_df_display.index.names)
        holding_df_display = holding_df_display.reset_index()
        holding_df_display['holding_period_before'] = holding_df_display['holding_period_before'].apply(hlp.convert_int_to_tdelta, is_before=True)
        holding_df_display['holding_period_after'] = holding_df_display['holding_period_after'].apply(hlp.convert_int_to_tdelta, is_before=False)
        holding_df_display = holding_df_display.set_index(holding_df_index_names)

        print(holding_df_display.to_string())
        plot_avg_median_around(tdelta_df.loc[tdelta_df.index.get_level_values('ticker') == col, 'avg_event_return'].droplevel('ticker'),
                                        tdelta_df.loc[tdelta_df.index.get_level_values('ticker') == col, 'median_event_return'].droplevel('ticker'),
                                        tdelta_df.loc[tdelta_df.index.get_level_values('ticker') == col, 'trimmed_mean_event_return'].droplevel('ticker'), 
                                        study_name, col, is_yield_chg=is_yield_chg)
        plot_cum_avg_around(tdelta_df.loc[tdelta_df.index.get_level_values('ticker') == col, 'cumul_avg_event_return'].droplevel('ticker'), 
                                        col, study_name, is_yield_chg=is_yield_chg)