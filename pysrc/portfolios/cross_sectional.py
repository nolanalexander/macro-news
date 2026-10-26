"""Cross-sectional long-short portfolios by region/global.

For each date and each portfolio scope (region or global), countries are
ranked by their forecast. Top quartile goes long, bottom quartile goes short.
Each side is independently inverse-vol scaled so sum of |weights| per side = 1.
Gross = 2, net = 0. Holiday carry mirrors directional.py.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _quartile_long_short(
    pred_row: pd.Series, vol_row: pd.Series, hol_row: pd.Series
) -> pd.Series:
    valid = pred_row.dropna().index.difference(hol_row[hol_row].index)
    if len(valid) < 2:
        return pd.Series(0.0, index=pred_row.index)
    sorted_pred = pred_row.loc[valid].sort_values()
    n = len(sorted_pred)
    if n >= 4:
        q = n // 4
        longs = list(sorted_pred.index[-q:])
        shorts = list(sorted_pred.index[:q])
    else:
        longs = [sorted_pred.index[-1]]
        shorts = [sorted_pred.index[0]]

    pos = pd.Series(0.0, index=pred_row.index, dtype=float)
    center = sorted_pred.median()

    long_scores = (sorted_pred.loc[longs] - center).clip(lower=0.0).astype(float)
    short_scores = (center - sorted_pred.loc[shorts]).clip(lower=0.0).astype(float)

    inv_vol = (1.0 / vol_row.replace(0, np.nan)).astype(float)
    long_scores = long_scores * inv_vol.reindex(long_scores.index).fillna(0.0)
    short_scores = short_scores * inv_vol.reindex(short_scores.index).fillna(0.0)

    if long_scores.sum() <= 0:
        long_scores = pd.Series(1.0, index=longs, dtype=float)
    if short_scores.sum() <= 0:
        short_scores = pd.Series(1.0, index=shorts, dtype=float)

    long_norm = (long_scores / long_scores.sum()).astype(float)
    short_norm = (short_scores / short_scores.sum()).astype(float)
    for c, w in long_norm.items():
        pos[c] = float(w)
    for c, w in short_norm.items():
        pos[c] = -float(w)
    return pos


def build_cross_sectional_portfolios(
    forecasts_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    countries_by_region: Dict[str, List[str]],
    is_holiday_df: Optional[pd.DataFrame] = None,
    transaction_cost_bps: float = 2.0,
    return_components: bool = False,
) -> Dict[str, pd.Series]:
    """When ``return_components=True``, returns dict region -> {'gross','change','net'}
    instead of a bare net-returns Series. Lets the caller apply any TC post-hoc.
    """
    regions = dict(countries_by_region)
    all_countries = sorted({c for cs in regions.values() for c in cs})
    regions['global'] = all_countries

    preds_wide = forecasts_df['prediction'].unstack('Country')
    rc = pd.DatetimeIndex(sorted(set(rets_df.index) | set(preds_wide.index)))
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
        v = vol_aligned[cols]
        h = hol[cols]

        positions_rows = []
        for date in p.index:
            pos = _quartile_long_short(p.loc[date], v.loc[date], h.loc[date])
            positions_rows.append(pos.rename(date))
        pos_df = pd.DataFrame(positions_rows)
        pos_df.index.name = 'date'

        pos_df = pos_df.where(~h.reindex(pos_df.index).fillna(False)).ffill().fillna(0.0)

        gross = (pos_df.shift(1) * r.reindex(pos_df.index)).sum(axis=1)
        change = pos_df.diff().abs()
        change.iloc[0] = pos_df.iloc[0].abs()
        change_sum = change.sum(axis=1)
        tc = change_sum * (transaction_cost_bps / 10000.0)
        gross_series = gross.rename(region_name)
        change_series = change_sum.rename(region_name)
        net = (gross - tc).rename(region_name).dropna()
        if return_components:
            idx = net.index
            out[region_name] = {
                'gross': gross_series.reindex(idx).fillna(0.0),
                'change': change_series.reindex(idx).fillna(0.0),
                'net': net,
            }
        else:
            out[region_name] = net

    return out
