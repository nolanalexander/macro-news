"""
Deflated Sharpe Ratio calculation following Bailey and Lopez de Prado (2014).

The Deflated Sharpe Ratio (DSR) corrects the observed Sharpe ratio for
selection bias from multiple testing, non-normality of returns, and
finite sample length. It is expressed as a probability. A DSR above
0.95 is commonly treated as evidence that the observed Sharpe exceeds
what would be expected under the null of no skill after correcting
for the size of the search.

Reference:
    Bailey, D. H., and Lopez de Prado, M. (2014). The Deflated Sharpe
    Ratio: Correcting for Selection Bias, Backtest Overfitting, and
    Non-Normality. Journal of Portfolio Management, 40(5), 94-107.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sr_variance_across_trials: float) -> float:
    """
    Expected maximum Sharpe ratio across N independent trials.

    Uses the asymptotic formula of Bailey and Lopez de Prado (2014):
        E[max SR] = sigma_SR * ((1 - gamma_em) * Z^{-1}(1 - 1/N) +
                                gamma_em * Z^{-1}(1 - 1/(N*e)))

    Args:
        n_trials: Number of trials in the multiple-testing family.
        sr_variance_across_trials: Variance of Sharpe estimates across
            the n_trials, in per-period units.

    Returns:
        Expected maximum Sharpe under the null, per-period units.
    """
    if n_trials < 2 or sr_variance_across_trials <= 0:
        return 0.0
    sigma_sr = np.sqrt(sr_variance_across_trials)
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return sigma_sr * ((1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def sharpe_estimator_std(sharpe: float, n_obs: int, skew: float,
                           excess_kurtosis: float) -> float:
    """
    Standard deviation of the Sharpe ratio estimator under
    non-normality, following Mertens (2002) as used by Bailey and
    Lopez de Prado (2014).

    sigma[SR_hat] = sqrt((1 - gamma_3 * SR + ((gamma_4 - 1)/4) * SR^2) / (T - 1))

    Here gamma_4 is Pearson kurtosis (normal = 3), so
    (gamma_4 - 1) / 4 = (excess_kurtosis + 2) / 4 when we pass in
    Fisher (excess) kurtosis.

    Args:
        sharpe: Observed Sharpe ratio in per-period units.
        n_obs: Number of return observations T.
        skew: Sample skewness of returns.
        excess_kurtosis: Sample excess (Fisher) kurtosis of returns.

    Returns:
        Standard deviation of the Sharpe estimator, per-period units.
    """
    if n_obs < 2:
        return np.nan
    inner = 1.0 - skew * sharpe + ((excess_kurtosis + 2.0) / 4.0) * sharpe ** 2
    inner = max(inner, 0.0)
    return np.sqrt(inner / (n_obs - 1))


def deflated_sharpe_ratio(sharpe: float, n_obs: int, skew: float,
                            excess_kurtosis: float, n_trials: int,
                            sr_variance_across_trials: float) -> float:
    """
    Compute the Deflated Sharpe Ratio as a probability.

    DSR = Phi((SR - SR_0) / sigma[SR_hat])

    where SR_0 is the expected maximum Sharpe across the family and
    sigma[SR_hat] is the higher-moment-adjusted estimator standard
    deviation. All Sharpe values must be in per-period units for the
    (T - 1) scaling to be dimensionally consistent.

    Args:
        sharpe: Observed Sharpe ratio in per-period units.
        n_obs: Number of return observations T.
        skew: Sample skewness of returns.
        excess_kurtosis: Sample excess (Fisher) kurtosis of returns.
        n_trials: Number of trials in the family.
        sr_variance_across_trials: Variance of Sharpe estimates across
            the family, in per-period units.

    Returns:
        Deflated Sharpe Ratio in [0, 1], or NaN if not computable.
    """
    if n_obs is None or n_obs < 2:
        return np.nan
    sr_0 = expected_max_sharpe(n_trials, sr_variance_across_trials)
    sigma_hat = sharpe_estimator_std(sharpe, n_obs, skew, excess_kurtosis)
    if sigma_hat is None or np.isnan(sigma_hat) or sigma_hat == 0:
        return np.nan
    return float(norm.cdf((sharpe - sr_0) / sigma_hat))


def compute_dsr_family(sharpes_annual: np.ndarray, n_obs_arr: np.ndarray,
                         skews: np.ndarray, excess_kurtoses: np.ndarray,
                         freq: int = 252) -> np.ndarray:
    """
    Compute Deflated Sharpe Ratio for an entire family of trials in a
    single vectorized call.

    The family variance is estimated empirically from the observed
    annualized Sharpes, then converted to per-period units for use
    in the DSR formula. Rows with missing sharpe, skew, kurtosis, or
    n_obs receive NaN.

    Args:
        sharpes_annual: Annualized Sharpe ratios for each trial.
        n_obs_arr: Return observation counts T for each trial.
        skews: Sample skewness values for each trial's returns.
        excess_kurtoses: Sample excess kurtosis values for each
            trial's returns (Fisher, normal = 0).
        freq: Periods per year for annualization (252 for daily).

    Returns:
        Array of DSR values (probabilities in [0, 1]) with the same
        length as inputs.
    """
    sharpes_annual = np.asarray(sharpes_annual, dtype=float)
    n_obs_arr = np.asarray(n_obs_arr, dtype=float)
    skews = np.asarray(skews, dtype=float)
    excess_kurtoses = np.asarray(excess_kurtoses, dtype=float)

    sharpes_daily = sharpes_annual / np.sqrt(freq)
    valid_mask = np.isfinite(sharpes_daily) & np.isfinite(n_obs_arr)
    if valid_mask.sum() < 2:
        return np.full_like(sharpes_annual, np.nan, dtype=float)

    var_sr_daily = float(np.nanvar(sharpes_daily[valid_mask], ddof=1))
    n_trials = int(valid_mask.sum())

    dsr_arr = np.full_like(sharpes_annual, np.nan, dtype=float)
    for i in range(len(sharpes_annual)):
        if not valid_mask[i]:
            continue
        sk = float(skews[i]) if np.isfinite(skews[i]) else 0.0
        kt = float(excess_kurtoses[i]) if np.isfinite(excess_kurtoses[i]) else 0.0
        dsr_arr[i] = deflated_sharpe_ratio(
            sharpe=sharpes_daily[i],
            n_obs=int(n_obs_arr[i]),
            skew=sk,
            excess_kurtosis=kt,
            n_trials=n_trials,
            sr_variance_across_trials=var_sr_daily,
        )
    return dsr_arr


def attach_dsr(df: pd.DataFrame, sharpe_col: str = 'sharpe',
                skew_col: str = 'Skew', kurt_col: str = 'Kurtosis',
                n_obs_col: str = 'n_obs', freq: int = 252,
                dsr_col: str = 'dsr') -> pd.DataFrame:
    """
    Attach a Deflated Sharpe Ratio column to a metrics DataFrame,
    treating all rows as a single testing family.

    Args:
        df: DataFrame of metrics with at least sharpe_col, skew_col,
            kurt_col, and n_obs_col populated.
        sharpe_col: Column name for annualized Sharpe.
        skew_col: Column name for sample skewness.
        kurt_col: Column name for sample excess kurtosis.
        n_obs_col: Column name for observation count.
        freq: Periods per year for annualization.
        dsr_col: Output column name for the DSR.

    Returns:
        Copy of df with a new dsr_col column appended.
    """
    df_out = df.copy()
    df_out[dsr_col] = compute_dsr_family(
        sharpes_annual=df_out[sharpe_col].values,
        n_obs_arr=df_out[n_obs_col].values,
        skews=df_out[skew_col].values,
        excess_kurtoses=df_out[kurt_col].values,
        freq=freq,
    )
    return df_out
