import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import confusion_matrix

from naive_backtest.utils import filter_zeros, cont_to_binary


def signal_metrics(sig_pnl_df : pd.DataFrame, benchmarks_pnl_df : pd.DataFrame, benchmark_name=None) -> pd.DataFrame:
    df = pd.concat([sig_pnl_df, benchmarks_pnl_df], axis=1)
    benchmark_rets = benchmarks_pnl_df.iloc[:,0] if benchmark_name is None else benchmarks_pnl_df[benchmark_name]
    capm_stats = df.apply(capm_metrics, benchmark_rets=benchmark_rets)
    metrics_df = pd.DataFrame({
        'Min_Regime_Sharpe' : df.apply(min_regime_sharpe),
        'Sharpe'            : df.apply(sharpe),
        # 'Sortino'           : df.apply(sortino),
        # 'Avg_Monthly_Sharpe': df.apply(avg_monthly_sharpe),
        # 'Avg_Yearly_Sharpe' : df.apply(avg_yearly_sharpe),
        # 'Sharpe_Alt'        : df.apply(avg_down_median_up_sortino),
        
        'Avg_Annual_Ret'    : df.apply(avg_annual_ret),
        # 'Median_Annual_Ret' : df.apply(median_annual_ret),
        
        'Max_Drawdown'      : df.apply(max_drawdown),
        
        'Beta'              : capm_stats.loc['beta'],
        # 'Alpha'             : capm_stats.loc['alpha'],
        'Alpha_tstat'       : capm_stats.loc['t'],
        
        'Pearson_Skew'      : df.apply(pearson_skew),
        'Kurtosis_Bounded'  : df.apply(kurtosis_bounded),
        
        'Cumul_pnl_R2'      : df.apply(cum_pnl_r2),
        
        'Winrate'           : df.apply(winrate),
        'Prop_Days_Traded'  : df.apply(prop_nonzero),
        'Prop_Days_Long'    : df.apply(prop_days_same_dir, y=benchmark_rets),
        # 'Max_Consec_Loss'   : df.apply(max_consec_loss),
        
            }).sort_values('Min_Regime_Sharpe', ascending=False)
    return metrics_df


### Utility functions
# If SD of x not = 0, return val_if_std_not_0, else return invalid_sd_val
def ifelse_sd_not_0(x : pd.Series, val_if_std_not_0, invalid_sd_val=np.nan) -> pd.Series:
    return val_if_std_not_0 if not np.isclose(x.std(), 0) else invalid_sd_val

### Right-side of the Trade Metrics
def winrate(x : pd.Series) -> pd.Series:
    non_zero_count = sum(~np.isclose(x, 0))
    if non_zero_count <= 0:
        return np.nan
    return (x > 0).sum() / non_zero_count
def prop_nonzero(x : pd.Series) -> pd.Series:
    return sum(~np.isclose(x, 0)) / len(x)

def prop_days_same_dir(x : pd.Series, y : pd.Series) -> pd.Series:
    y_pred = cont_to_binary(x)
    y_true = cont_to_binary(y)
    y_pred_is_0_or_nan = np.isclose(y_pred, 0) | pd.isnull(y_pred)
    y_true_is_0_or_nan = np.isclose(y_true, 0) | pd.isnull(y_true)
    is_0_or_nan = (y_pred_is_0_or_nan | y_true_is_0_or_nan)
    if sum(~is_0_or_nan) == 0:
        return np.nan
    y_true, y_pred = y_true[~is_0_or_nan].copy(), y_pred[~is_0_or_nan].copy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1,1]).ravel()
    return (fp + tp) / (tn + fp + fn + tp)


# TODO: fix function to not count 0 as loss
def max_consec_loss(x : pd.Series) -> pd.Series:
    is_down = (x < 0)
    is_diff = (is_down != is_down.shift())
    cons_id = is_diff.cumsum()
    cons_loss_count = cons_id.groupby(cons_id).cumcount() + 1
    return cons_loss_count.max()

### Risk-adjusted Return Metrics
def sharpe(x : pd.Series, rf=0.001/252) -> pd.Series:
    if sum(~np.isclose(x, 0)) <= 5:
        return np.nan
    return ifelse_sd_not_0(x, (x.mean() - rf) / x.std() * np.sqrt(252))
def avg_monthly_sharpe(x : pd.Series, rf=0.001/252) -> pd.Series:
    return x.groupby([x.index.month, x.index.year]).apply(sharpe, rf=rf).mean()
def avg_yearly_sharpe(x : pd.Series, rf=0.001/252) -> pd.Series:
    return x.groupby(x.index.year).apply(sharpe, rf=rf).mean()
def downside_vol(x : pd.Series) -> pd.Series:
    return x[x<0].std()
def sortino(x : pd.Series, rf=0.001/252) -> pd.Series:
    if sum(~np.isclose(x, 0)) <= 5:
        return np.nan
    sd_neg = downside_vol(x)
    return (x.mean() - rf) / sd_neg * np.sqrt(252) if not np.isclose(sd_neg, 0) else np.nan

# Raw Return Metrics
def avg_annual_ret(x : pd.Series, compound=False) -> pd.Series:
    return x.mean() * 252 * 100 if not compound else ((1+x.mean())**252 - 1)*100
def median_annual_ret(x : pd.Series, compound=False) -> pd.Series:
    return x.median() * 252 * 100 if not compound else ((1+x.median())**252 - 1)*100
def median_up(x : pd.Series) -> pd.Series:
    return x[x>0].median()
def median_down(x : pd.Series) -> pd.Series:
    return x[x<0].median()
def avg_down(x : pd.Series) -> pd.Series:
    return x[x<0].mean()

# Alternative to Sharpe that penalizes inconsistent returns
def avg_down_median_up_sortino(x : pd.Series) -> pd.Series:
    wr = winrate(x)
    avg_down_median_up = ((1-wr) * x[x<0].mean() + wr * x[x>0].median())
    sd_neg = downside_vol(x)
    return avg_down_median_up / sd_neg * np.sqrt(252) if sd_neg > 0 else np.nan
# Alternative to Sharpe that calculates the worst sharpe in any regime longer than a year
# Define regimes by cutting pnl at 1/2 cut points into 2/3 sections
# TODO: vectorize this function
def min_regime_sharpe(x : pd.Series, min_regime_len=int(252*2), increments=21, num_cuts=1) -> pd.Series:
    if sum(~np.isclose(x,0) & ~pd.isnull(x)) < 5:
        return np.nan
    
    local_min_regime_sharpes = []
    if num_cuts == 1:
        for cut_1 in np.arange(min_regime_len, len(x)-min_regime_len, increments):
            cur_regime_sharpes = pd.Series({
                    1 : sharpe(x.iloc[:cut_1]),
                    2 : sharpe(x.iloc[cut_1:]),
                    })
            local_min_regime_sharpes += [min(cur_regime_sharpes) if np.nan not in cur_regime_sharpes else np.nan]
    elif num_cuts == 2:
        for cut_1 in np.arange(min_regime_len, len(x)-2*min_regime_len, increments):
            for cut_2 in np.arange(cut_1+min_regime_len, len(x)-min_regime_len, increments):
                cur_regime_sharpes = pd.Series({
                        1 : sharpe(x.iloc[cut_1:]),
                        2 : sharpe(x.iloc[cut_1:cut_2]),
                        3 : sharpe(x.iloc[cut_2:]),
                        })
                local_min_regime_sharpes += [min(cur_regime_sharpes) if np.nan not in cur_regime_sharpes else np.nan]
    else:
        raise ValueError(f'Invalid value for ncut: {num_cuts}')
        
    result = min(local_min_regime_sharpes) if (np.nan not in local_min_regime_sharpes and len(local_min_regime_sharpes) != 0) else np.nan
    return result

### Beating the Market Metrics
def capm_metrics(x : pd.Series, benchmark_rets : pd.Series) -> pd.Series:
    x = x.dropna().copy()
    benchmark_rets = benchmark_rets.loc[x.index].copy()
    if sum(~np.isclose(x, 0)) <= 5 or (x == benchmark_rets).all():
        return pd.Series(np.nan, index=['beta', 'alpha', 't'])
    capm = sm.OLS(x, sm.add_constant(benchmark_rets)).fit()
    if len(capm.params) < 0:
        return pd.Series(np.nan, index=['beta', 'alpha', 't'])
    return pd.Series({'beta' : capm.params[0] if len(capm.params) > 0 else np.nan, 
                      'alpha' : capm.params['const'] if 'const' in capm.params else np.nan, 
                      't' : (capm.tvalues['const'] if 'const' in capm.tvalues else np.nan)})

def alpha_tstat(x : pd.Series, benchmark_rets : pd.Series) -> pd.Series:
    return capm_metrics(x, benchmark_rets)['t']

### Black Swan Metrics
def max_drawdown(x : pd.Series) -> pd.Series:
    cumret = x.cumsum() + 1
    roll_max = cumret.cummax()
    dd = cumret/roll_max - 1
    return dd.min() * 100
def cvar(x : pd.Series, bottom_prop=0.05) -> pd.Series:
    return x[x < x.quantile(bottom_prop)].mean() * 252 * 100

### Higher-order Moment Metrics
# Skew measure bounded between [-1, 1]
def pearson_skew(x : pd.Series) -> pd.Series:
    if sum(~np.isclose(x, 0)) <= 5:
        return np.nan
    return ifelse_sd_not_0(x, (x.mean() - x.median()) / x.std())
def mean_abs_dev(x):
    return (x - x.mean()).abs().mean()
# Kurtosis measure bounded between [0, 1]
def kurtosis_bounded(x : pd.Series) -> pd.Series:
    if sum(~np.isclose(x, 0)) <= 5:
        return np.nan
    return ifelse_sd_not_0(x, 1 - mean_abs_dev(x)/x.std())

def cum_pnl_r2(rets : pd.Series) -> float:
    if sum(~np.isclose(rets, 0)) <= 5:
        return np.nan
    regr = sm.OLS(rets.cumsum(), sm.add_constant(np.arange(len(rets)))).fit()
    return regr.rsquared

def weights_metrics(weights_df):
    return pd.Series({
        'Avg_Daily_Longs' : weights_df[weights_df > 0].abs().groupby('Date').sum().mean(),
        'Avg_Daily_Shorts' : weights_df[weights_df < 0].abs().groupby('Date').sum().mean(),
        })
