"""Directional +1/-1 per-country portfolios aggregated by region/global.

For each country-day: position = sign(forecast). Positions are inverse-vol
scaled within each region so each contract contributes equal expected risk.
On holiday days a country holds its last position. Portfolio returns = sum of
position * next-day return, less transaction costs on position changes.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def build_directional_portfolios(
    forecasts_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    countries_by_region: Dict[str, List[str]],
    is_holiday_df: Optional[pd.DataFrame] = None,
    transaction_cost_bps: float = 2.0,
    return_components: bool = False,
) -> Dict[str, pd.Series]:
    """Return dict of region_name -> daily net return series.

    Args:
        forecasts_df: MultiIndex (Datetime, Country) with 'prediction' column.
        rets_df: Wide returns DataFrame, index Datetime, columns Countries.
        vol_df: Wide volatility DataFrame (same shape as rets_df), already
            shifted by one day to avoid lookahead.
        countries_by_region: {'americas': [...], 'europe': [...], 'apac': [...]}.
            A 'global' key is auto-added as the union.
        is_holiday_df: Wide boolean DataFrame, True = holiday for that country-day.
        transaction_cost_bps: Per-dollar-of-position-change cost in bps.
        return_components: If True, return a dict region -> {'gross','change','net'}
            of per-component series instead of just the net series. This lets the
            caller apply any TC post-hoc via ``net = gross - (tc_bps/10000)*change``,
            which decouples the sweep from the transaction-cost assumption.

    Returns:
        Dict region -> pd.Series of daily net returns (default), or dict
        region -> dict of 'gross', 'change', 'net' Series when
        ``return_components=True``.
    """
    regions = dict(countries_by_region)
    all_countries = sorted({c for cs in regions.values() for c in cs})
    regions['global'] = all_countries

    preds_wide = forecasts_df['prediction'].unstack('Country').astype(float)

    rc = pd.DatetimeIndex(sorted(pd.DatetimeIndex(rets_df.index).union(pd.DatetimeIndex(preds_wide.index))))
    preds_wide = preds_wide.reindex(rc)
    rets_aligned = rets_df.reindex(rc).reindex(columns=all_countries)
    vol_aligned = vol_df.reindex(rc).reindex(columns=all_countries)
    if is_holiday_df is not None:
        hol = is_holiday_df.reindex(rc).reindex(columns=all_countries).fillna(False).astype(bool)
    else:
        hol = pd.DataFrame(False, index=rc, columns=all_countries)

    out: Dict[str, pd.Series] = {}

    for region_name, countries in regions.items():
        cols = [c for c in countries if c in preds_wide.columns]
        if not cols:
            out[region_name] = pd.Series(dtype=float)
            continue
        p = preds_wide[cols]
        r = rets_aligned[cols]
        v = vol_aligned[cols].replace(0, np.nan)
        h = hol[cols]

        inv_vol = 1.0 / v
        inv_vol = inv_vol.where(~h, np.nan)  # exclude holiday markets from weighting

        # Sign-based position per country
        pos_raw = np.sign(p).fillna(0.0)

        # Inverse-vol-weighted and renormalized so sum(|w|) = 1 across non-holiday markets
        weights = (pos_raw * inv_vol).abs()
        wsum = weights.sum(axis=1).replace(0, np.nan)
        weights = weights.div(wsum, axis=0).fillna(0.0)
        pos_norm = pos_raw * weights

        # Holiday carry: on holiday days, pin last position
        pos_norm = pos_norm.where(~h).ffill().fillna(0.0)

        # Returns realized next day
        gross = (pos_norm.shift(1) * r).sum(axis=1)

        change = pos_norm.diff().abs()
        change.iloc[0] = pos_norm.iloc[0].abs()
        change_sum = change.sum(axis=1)
        tc = change_sum * (transaction_cost_bps / 10000.0)

        gross_series = gross.rename(region_name)
        change_series = change_sum.rename(region_name)
        net = (gross - tc).rename(region_name).dropna()
        if return_components:
            # Align gross/change to net's index for consistency downstream
            idx = net.index
            out[region_name] = {
                'gross': gross_series.reindex(idx).fillna(0.0),
                'change': change_series.reindex(idx).fillna(0.0),
                'net': net,
            }
        else:
            out[region_name] = net

    return out
