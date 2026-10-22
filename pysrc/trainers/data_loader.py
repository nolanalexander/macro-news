"""Shared data loading and panel preparation for pooled + individual runners."""
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as hlp
from run_panel_regression import prepare_panel_data  # reuse the existing feature logic


REGIONS = ['americas', 'europe', 'apac']


def load_asset_class_data(asset_class: str, params: dict) -> Tuple[pd.DataFrame, pd.DataFrame,
                                                                     Dict[str, List[str]],
                                                                     pd.DataFrame]:
    """Load combined GDELT + returns + regional country lists + holidays."""
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']
    raw_dir = params['data_raw_dir']

    gdelt_frames = []
    rets_frames = []
    countries_by_region: Dict[str, List[str]] = {}
    for region in REGIONS:
        gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
        gdelt_path = os.path.join(
            base_dir, data_dir, preprocessed_dir, params['gdelt_subdir'],
            params['gdelt_snapped_subdir'], gdelt_file,
        )
        rets_file = f"{asset_class}_fut_returns_{region}.csv"
        rets_path = os.path.join(
            base_dir, data_dir, preprocessed_dir, params['trading_subdir'], rets_file,
        )
        # Accept either the uncompressed .csv or an .xz-compressed companion
        # (committed to git in place of the >100 MB CSVs to stay under
        # GitHub's per-file hard limit). helpers.load_gdelt_data() picks the
        # right one; pandas handles .xz decompression natively via the suffix.
        gdelt_present = os.path.exists(gdelt_path) or os.path.exists(gdelt_path + '.xz')
        if not (gdelt_present and os.path.exists(rets_path)):
            logging.warning(f"Missing data for {region}; skipping")
            continue
        g = hlp.load_gdelt_data(gdelt_path)
        r = hlp.load_returns_data(rets_path)
        gdelt_frames.append(g)
        rets_frames.append(r)
        countries_by_region[region] = sorted(r.columns.tolist())

    if not gdelt_frames:
        raise RuntimeError(f"No data loaded for asset_class={asset_class}")

    gdelt_df = pd.concat(gdelt_frames, axis=0)
    rets_df = pd.concat(rets_frames, axis=1)
    rets_df = rets_df.loc[:, ~rets_df.columns.duplicated()]
    rets_df.index = pd.to_datetime(rets_df.index).normalize()

    exclude = params.get(f'{asset_class}_exclusion_list', []) or []
    if exclude:
        for region, cs in list(countries_by_region.items()):
            countries_by_region[region] = [c for c in cs if c not in exclude]
        rets_df = rets_df.drop(columns=[c for c in exclude if c in rets_df.columns])
        gdelt_df = gdelt_df[~gdelt_df['Country'].isin(exclude)]

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, raw_dir, params['holidays_subdir'], holidays_file)
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)
    is_holiday_df.index = pd.to_datetime(is_holiday_df.index).normalize()

    return gdelt_df, rets_df, countries_by_region, is_holiday_df


def load_theme_metadata(params: dict) -> Tuple[pd.DataFrame, List[str]]:
    """Load theme groupings and the forecasting-mode subnarrative list.

    Forecasting (pooled and individual) uses the expanded subnarrative set from
    themes_to_include_forecasting.csv so the regression and tree-based models
    see a richer feature space. The event study continues to use the original
    themes_to_include.csv via its own loader in run_event_study.py.
    """
    tg_path = os.path.join(
        params['base_dir'], params['data_dir'], params['data_raw_dir'],
        params['gdelt_subdir'], 'theme_groupings.csv',
    )
    forecasting_file = params.get(
        'themes_to_include_forecasting_file', 'themes_to_include_forecasting.csv'
    )
    sub_path = os.path.join(
        params['base_dir'], params['data_dir'], params['data_raw_dir'],
        params['gdelt_subdir'], forecasting_file,
    )
    theme_groupings = pd.read_csv(tg_path)
    subnarratives = pd.read_csv(sub_path)['Subnarrative'].tolist()
    return theme_groupings, subnarratives


def build_panel(
    gdelt_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    theme_groupings: pd.DataFrame,
    subnarratives: List[str],
    feature_type: str,
    combo_kwargs: dict,
    forecast_horizon: int,
    countries_to_region: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Thin wrapper around prepare_panel_data normalizing output for the trainers.

    If ``countries_to_region`` is provided and ``combo_kwargs['add_cross_sectional']``
    is True, the cross-sectional moments are computed within each region to
    avoid cross-regional snap-time lookahead.
    """
    panel_df = prepare_panel_data(
        gdelt_df, rets_df,
        theme_groupings_df=theme_groupings,
        subnarratives_to_include=subnarratives,
        feature_type=feature_type,
        forecast_horizon=forecast_horizon,
        countries_to_region=countries_to_region,
        **combo_kwargs,
    )
    X_cols = [c for c in panel_df.columns if c not in ('Return', 'Direction')]
    panel_df = panel_df.dropna(subset=['Return'])
    return panel_df, X_cols
