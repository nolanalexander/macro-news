"""Portfolio-level performance metrics."""
import pandas as pd
import numpy as np
import scipy as sp
from sklearn.linear_model import LinearRegression


def mdd(rets):
    """Maximum drawdown of a return series (negative number)."""
    level = (1 + rets).cumprod()
    roll_max = level.cummax()
    return (level / roll_max - 1.0).cummin().min()


def ann_avg(rets, freq=252, compound=False, prop_keep=1, winsorize=False, dropna=True):
    """Annualized mean return (simple by default, compounded with ``compound=True``)."""
    if prop_keep != 1:
        avg_ret = trimmed_mean(rets, prop_keep=prop_keep, winsorize=winsorize, dropna=dropna)
    else:
        avg_ret = rets.mean()
    return (1 + avg_ret) ** freq - 1 if compound else avg_ret * freq


def ann_sd(rets, freq=252):
    """Annualized standard deviation."""
    return rets.std() * np.sqrt(freq)


def sharpe(rets, freq=252):
    """Annualized Sharpe ratio (mean / std, both annualized)."""
    return ann_avg(rets, freq=freq) / ann_sd(rets, freq=freq)


def trimmed_mean(x, prop_keep=0.68, winsorize=False, dropna=True):
    """Mean of ``x`` after symmetrically trimming or winsorizing the tails."""
    x = pd.Series(x).sort_values().copy()
    if dropna:
        x = x.dropna()
    if len(x) == 0:
        return np.nan
    oneside_trim_prop = (1 - prop_keep) / 2
    oneside_trim_count = int(round(oneside_trim_prop * len(x)))
    if not winsorize:
        x_trimmed = x[oneside_trim_count:-oneside_trim_count]
    else:
        x_trimmed = x.copy()
        x_trimmed[:oneside_trim_count] = x_trimmed.iloc[oneside_trim_count]
        x_trimmed[-oneside_trim_count:] = x_trimmed.iloc[-oneside_trim_count]
    return x_trimmed.mean()


def sharpe_trimmed(rets, freq=252, prop_keep=0.68, winsorize=False, dropna=True):
    """Sharpe computed on a trimmed-mean numerator."""
    return ann_avg(rets, freq=freq, prop_keep=prop_keep, winsorize=winsorize, dropna=dropna) / ann_sd(rets, freq=freq)


def sortino(rets, freq=252):
    """Annualized Sortino ratio (mean / downside std, both annualized)."""
    return rets.mean() / rets[rets < 0].std() * np.sqrt(freq)

def get_portfolio_metrics(rets, freq=252, compound=False, spx_rets=None, bps=False, filter_zeroes=False):
    """Return a Series of standard portfolio metrics (Sharpe, Sortino, MDD, win rates, Alpha/Beta if ``spx_rets`` given)."""
    rets_nonzero = rets[~np.isclose(rets, 0)].dropna().copy()
    rets_filtered = rets.dropna() if not filter_zeroes else rets_nonzero
    rets_monthly = rets_nonzero.resample('ME').mean()
    rets_monthly = rets_monthly[~np.isclose(rets_monthly, 0)]
    rets_yearly = rets_nonzero.resample('YE').mean()
    rets_yearly = rets_yearly[~np.isclose(rets_yearly, 0)]
    
    unit = '(bps)' if bps else '%'
    mult_factor = 10000 if bps else 100
    
    metrics = pd.Series({
        'sharpe'          : sharpe(rets_filtered, freq=freq),
        # 'sharpe_trimmed'  : sharpe_trimmed(rets_filtered, freq=freq),
        'sortino'         : sortino(rets_filtered, freq=freq),
        f'exp_return_ann {unit}': ann_avg(rets, freq=freq, compound=compound) * mult_factor,
        # f'total_return {unit}'    : total_return(rets) * mult_factor,
        f'vol_ann {unit}'       : rets.std() * np.sqrt(freq) * mult_factor,
        'MDD'             : mdd(rets_filtered) * mult_factor,
        'Skew'            : sp.stats.skew(rets_filtered),
        'Kurtosis'        : sp.stats.kurtosis(rets_filtered, fisher=True),
        'win_rate_days'   : np.mean(rets_nonzero > 0) * 100,
        'win_rate_months' : np.mean(rets_monthly > 0) * 100,
        'win_rate_years'  : np.mean(rets_yearly > 0) * 100,
    })
    if freq < 12+1:
        metrics = metrics.drop('win_rate_days')
    if freq < 1+1:
        metrics = metrics.drop('win_rate_months')
        
    if spx_rets is not None:
        spx_rets = spx_rets.dropna().copy()
        spx_rets = spx_rets.loc[spx_rets.index.to_series().isin(rets.index)].copy()
        rets = rets.loc[rets.index.to_series().isin(spx_rets.index)].copy()
        metrics['SPX_corr'] = sp.stats.pearsonr(rets, spx_rets).statistic
        y = rets.dropna()
        X = spx_rets.reindex(y.index).to_frame()
        regr = LinearRegression().fit(X, y)
        intercept = regr.intercept_
        slope = regr.coef_[0]
        metrics['Beta'] = slope
        metrics['Alpha'] = intercept
    return metrics