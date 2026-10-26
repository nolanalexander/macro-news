"""Production pooled-model sweep.

One model is fit across all countries in the asset class for each
(feature_type, signal_combo, horizon, model_family) configuration. Per-country
forecasts are produced from that one model, then combined into four portfolios
(Americas, Europe, APAC, Global) under both the directional (+/-1 inverse-vol)
and cross-sectional (quartile long-short) construction rules.

Dispatch:
    python pysrc/run_pooled_models.py \
        --asset-class equity --family penalized --horizon 1 \
        --output-dir data/processed/pooled

One SLURM array task per (asset-class, family, horizon). All within-family
sweeps (feature_type x signal_combo x (reg_method x panel_type for penalized))
are iterated inside this script with checkpoint-skipping on an existing
metrics CSV.
"""
import argparse
import logging
import os
import sys
import time
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as hlp
from portfolios.cross_sectional import build_cross_sectional_portfolios
from portfolios.directional import build_directional_portfolios
import portfolio_metrics as pm
from preprocess_panels import load_cached_panel
from trainers.data_loader import build_panel, load_asset_class_data, load_theme_metadata
from trainers.gbt_trainer import forecast_gbt
from trainers.penalized_trainer import forecast_penalized
from trainers.rf_trainer import forecast_rf


PANEL_CACHE_DIR = 'data/preprocessed/panels'


SIGNAL_FEATURE_COMBOS = [
    ('baseline', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': False}),
    ('momentum', {'add_momentum': True, 'add_surprise': False, 'add_cross_sectional': False}),
    ('surprise', {'add_momentum': False, 'add_surprise': True, 'add_cross_sectional': False}),
    ('cross_sectional', {'add_momentum': False, 'add_surprise': False, 'add_cross_sectional': True}),
    ('all_features', {'add_momentum': True, 'add_surprise': True, 'add_cross_sectional': True}),
]

FEATURE_TYPES = ['raw', 'vol_scaled', 'standardized']

PENALIZED_REG_METHODS = ['lasso', 'relaxed_lasso', 'elastic_net']
PENALIZED_PANEL_TYPES = ['none', 'fixed', 'random']

PORTFOLIO_METHODS = ['directional', 'cross_sectional']
REGIONS_OUT = ['americas', 'europe', 'apac', 'global']

BURN_IN_DAYS = 504
RETRAIN_FREQ = 63
TRANSACTION_COST_BPS = 2.0


def _config_id_cols(family: str) -> List[str]:
    base = ['family', 'feature_type', 'signal_combo', 'horizon']
    if family == 'penalized':
        base += ['reg_method', 'panel_type']
    base += ['portfolio_method', 'region']
    return base


def _load_completed(metrics_file: str, id_cols: List[str]) -> set:
    if not os.path.exists(metrics_file):
        return set()
    try:
        existing = pd.read_csv(metrics_file)
    except Exception as e:
        logging.warning(f"Could not read {metrics_file}: {e}; recomputing all")
        return set()
    missing = [c for c in id_cols if c not in existing.columns]
    if missing:
        logging.warning(f"{metrics_file} missing cols {missing}; recomputing all")
        return set()
    return set(tuple(r) for r in existing[id_cols].itertuples(index=False, name=None))


def _append_rows(path: str, rows: List[dict]):
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    if os.path.exists(path):
        df_existing = pd.read_csv(path)
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_new
    hlp.mkdir(os.path.dirname(path))
    df.to_csv(path, index=False)


def _save_forecasts(path: str, forecasts_df: pd.DataFrame):
    hlp.mkdir(os.path.dirname(path))
    forecasts_df.to_parquet(path)


def _save_returns(path: str, series_by_region: Dict[str, pd.Series]):
    hlp.mkdir(os.path.dirname(path))
    df = pd.DataFrame({k: v for k, v in series_by_region.items() if len(v) > 0})
    if not df.empty:
        df.to_parquet(path)


def _save_components(path_gross: str, path_change: str,
                      components_by_region: Dict[str, Dict[str, pd.Series]]):
    """Save gross-return and position-change series so TC can be applied post-hoc.

    components_by_region[region] is {'gross': Series, 'change': Series, 'net': Series}.
    We write the gross series to path_gross and the per-region abs-position-change
    series to path_change. Net returns are still written to the usual returns path
    at the sweep's primary TC assumption.
    """
    gross_df = pd.DataFrame({k: v['gross'] for k, v in components_by_region.items() if len(v.get('gross', [])) > 0})
    change_df = pd.DataFrame({k: v['change'] for k, v in components_by_region.items() if len(v.get('change', [])) > 0})
    if not gross_df.empty:
        hlp.mkdir(os.path.dirname(path_gross))
        gross_df.to_parquet(path_gross)
    if not change_df.empty:
        hlp.mkdir(os.path.dirname(path_change))
        change_df.to_parquet(path_change)


def _net_from_components(components_by_region: Dict[str, Dict[str, pd.Series]]) -> Dict[str, pd.Series]:
    """Extract the net-return series dict from a components dict (for metrics)."""
    return {r: comps['net'] for r, comps in components_by_region.items()}


def _metrics_row(ret_series: pd.Series) -> Dict[str, float]:
    s = ret_series.dropna()
    if len(s) < 20:
        return {'sharpe': float('nan'), 'ann_ret': float('nan'), 'ann_vol': float('nan'),
                'max_drawdown': float('nan'), 'n_days': int(len(s)),
                'skew': float('nan'), 'excess_kurtosis': float('nan')}
    mu, sigma = float(s.mean()), float(s.std())
    sharpe = np.sqrt(252) * mu / sigma if sigma > 0 else float('nan')
    equity = (1.0 + s).cumprod()
    peak = equity.cummax()
    dd = (equity / peak - 1.0).min()
    try:
        skew = float(s.skew())
    except Exception:
        skew = float('nan')
    try:
        ekurt = float(s.kurt())  # pandas kurt() returns excess kurtosis (Fisher's definition)
    except Exception:
        ekurt = float('nan')
    return {
        'sharpe': sharpe,
        'ann_ret': 252 * mu,
        'ann_vol': np.sqrt(252) * sigma,
        'max_drawdown': float(dd),
        'n_days': int(len(s)),
        'skew': skew,
        'excess_kurtosis': ekurt,
    }


def _run_single_model(
    family: str,
    panel_df: pd.DataFrame,
    X_cols: List[str],
    forecast_horizon: int,
    reg_method: Optional[str] = None,
    panel_type: Optional[str] = None,
) -> pd.DataFrame:
    if family == 'penalized':
        return forecast_penalized(
            panel_df=panel_df, X_cols=X_cols,
            reg_method=reg_method, panel_type=panel_type,
            burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
            forecast_horizon=forecast_horizon,
        )
    if family == 'gbt':
        return forecast_gbt(
            panel_df=panel_df, X_cols=X_cols,
            burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
            forecast_horizon=forecast_horizon,
        )
    if family == 'rf':
        return forecast_rf(
            panel_df=panel_df, X_cols=X_cols,
            burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
            forecast_horizon=forecast_horizon,
        )
    raise ValueError(f"Unknown family: {family}")


def _enumerate_configs(family: str, feature_type: str, signal_combo: str, horizon: int):
    if family == 'penalized':
        for rm in PENALIZED_REG_METHODS:
            for pt in PENALIZED_PANEL_TYPES:
                yield {'reg_method': rm, 'panel_type': pt}
    else:
        yield {}


CS_SIGNAL_COMBOS = {'cross_sectional', 'all_features'}


def run_pooled(
    asset_class: str,
    family: str,
    horizon: int,
    output_dir: str,
    params: dict,
    signal_combos: Optional[List[Tuple[str, dict]]] = None,
    feature_types: Optional[List[str]] = None,
    checkpoint: bool = True,
    feature_type_filter: Optional[str] = None,
    signal_combo_filter: Optional[str] = None,
    region_filter: Optional[str] = None,
):
    t0 = time.time()
    if signal_combos is None:
        signal_combos = SIGNAL_FEATURE_COMBOS
    if feature_types is None:
        feature_types = FEATURE_TYPES
    if feature_type_filter is not None:
        feature_types = [feature_type_filter]
    if signal_combo_filter is not None:
        signal_combos = [sc for sc in signal_combos if sc[0] == signal_combo_filter]

    logging.info(f"[POOLED] Loading {asset_class} data ...")
    gdelt_df, rets_df, countries_by_region, is_holiday_df = load_asset_class_data(asset_class, params)
    theme_groupings, subnarratives = load_theme_metadata(params)
    vol_df = rets_df.rolling(window=63, min_periods=20).std().shift(1)

    # Build a country -> region map for within-region cross-sectional features.
    countries_to_region = {
        c: region for region, cs in countries_by_region.items() for c in cs
    }

    # When a region is pinned (cross_sectional / all_features sweep expands by
    # region to avoid cross-regional snap-time lookahead), restrict the
    # universe to that region's countries up front.
    region_tag = region_filter or 'global'
    if region_filter is not None and region_filter != 'global':
        region_countries = set(countries_by_region.get(region_filter, []))
        rets_df = rets_df.loc[:, [c for c in rets_df.columns if c in region_countries]]
        vol_df = vol_df.loc[:, [c for c in vol_df.columns if c in region_countries]]
        gdelt_df = gdelt_df[gdelt_df['Country'].isin(region_countries)]
        countries_by_region = {region_filter: sorted(region_countries)}

    # Leaf-level metrics file: one file per terminal leaf so a 3,000-task
    # SLURM array can write concurrently without any locking or race on
    # a shared CSV.
    if feature_type_filter is not None and signal_combo_filter is not None:
        metrics_file = os.path.join(
            output_dir,
            f'pooled_metrics_{asset_class}_{family}_h{horizon}'
            f'_{feature_type_filter}_{signal_combo_filter}_{region_tag}.csv',
        )
    else:
        metrics_file = os.path.join(
            output_dir, f'pooled_metrics_{asset_class}_{family}_h{horizon}.csv'
        )
    id_cols = _config_id_cols(family)
    completed = _load_completed(metrics_file, id_cols) if checkpoint else set()

    for feature_type, (combo_name, combo_kwargs) in product(feature_types, signal_combos):
        # cross_sectional and all_features signal combos: the cs_zscore feature
        # must be computed within region to avoid cross-regional snap-time
        # lookahead, and the model is fit per-region (not globally).
        combo_uses_cs = combo_name in CS_SIGNAL_COMBOS
        if combo_uses_cs and (region_filter is None or region_filter == 'global'):
            logging.info(f"[POOLED] Skipping global pool for combo={combo_name}; "
                         f"use --region americas|europe|apac instead")
            continue

        logging.info(f"[POOLED] Preparing panel for feature_type={feature_type}, "
                     f"combo={combo_name}, horizon={horizon}, region={region_tag}")
        try:
            # Only use the shared cache when the combo does not need the
            # region-aware cs_zscore columns. For cs combos we always rebuild
            # the panel so the cross-sectional moments respect the regional
            # restriction already applied to gdelt_df / countries_by_region.
            cached = None
            if not combo_uses_cs:
                cached = load_cached_panel(
                    PANEL_CACHE_DIR, asset_class, feature_type, combo_name, horizon,
                    n_subnarratives=len(subnarratives),
                )
            if cached is not None:
                panel_df, X_cols = cached
                logging.info(f"  loaded cached panel {panel_df.shape}")
            else:
                panel_df, X_cols = build_panel(
                    gdelt_df, rets_df, theme_groupings, subnarratives,
                    feature_type, combo_kwargs, horizon,
                    countries_to_region=countries_to_region if combo_uses_cs else None,
                )
        except Exception as e:
            logging.error(f"Panel prep failed: {e}")
            continue

        if panel_df.empty:
            logging.warning("Panel is empty; skipping")
            continue

        for extra in _enumerate_configs(family, feature_type, combo_name, horizon):
            cfg_tag = [family, feature_type, combo_name, horizon]
            if family == 'penalized':
                cfg_tag += [extra['reg_method'], extra['panel_type']]

            # Portfolio-level configs are checkpointed, so run the single model
            # (which is the expensive part) only if any of the downstream
            # portfolios are still pending. When a region is pinned, only that
            # region's portfolio is produced (no global portfolio for pinned
            # per-region fits).
            if region_filter is not None and region_filter != 'global':
                portfolio_regions = [region_filter]
            else:
                portfolio_regions = REGIONS_OUT
            all_portfolios = list(product(PORTFOLIO_METHODS, portfolio_regions))
            pending = []
            for pm_name, region in all_portfolios:
                row_key = tuple(cfg_tag + [pm_name, region])
                if row_key not in completed:
                    pending.append((pm_name, region))
            if not pending:
                continue

            tag_str = '_'.join(str(x) for x in cfg_tag)
            logging.info(f"[POOLED] Fitting {tag_str}  (pending={len(pending)})")

            try:
                forecasts = _run_single_model(
                    family, panel_df, X_cols, horizon,
                    reg_method=extra.get('reg_method'),
                    panel_type=extra.get('panel_type'),
                )
            except Exception as e:
                logging.error(f"Model fit failed for {tag_str}: {e}")
                import traceback; logging.error(traceback.format_exc())
                continue

            if forecasts.empty:
                continue

            # Include asset_class in the forecast filename for symmetry with the
            # individual runner. Pooled equity and bond forecasts live in the
            # same dir and would otherwise collide for shared country names.
            # Region tag disambiguates per-region pooled fits (cross_sectional
            # / all_features) from the single global pool.
            fc_path = os.path.join(
                output_dir, 'forecasts',
                f'pooled_{asset_class}_{tag_str}_{region_tag}_forecasts.parquet',
            )
            _save_forecasts(fc_path, forecasts)

            dir_components = build_directional_portfolios(
                forecasts, rets_df, vol_df, countries_by_region,
                is_holiday_df=is_holiday_df,
                transaction_cost_bps=TRANSACTION_COST_BPS,
                return_components=True,
            )
            cs_components = build_cross_sectional_portfolios(
                forecasts, rets_df, vol_df, countries_by_region,
                is_holiday_df=is_holiday_df,
                transaction_cost_bps=TRANSACTION_COST_BPS,
                return_components=True,
            )
            dir_pf = _net_from_components(dir_components)
            cs_pf = _net_from_components(cs_components)

            # Net-returns parquet at the sweep's primary TC (unchanged interface)
            _save_returns(
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_directional_returns.parquet'),
                dir_pf,
            )
            _save_returns(
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_cross_sectional_returns.parquet'),
                cs_pf,
            )
            # Also save gross-returns + position-change parquets for post-hoc TC application
            _save_components(
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_directional_gross.parquet'),
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_directional_change.parquet'),
                dir_components,
            )
            _save_components(
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_cross_sectional_gross.parquet'),
                os.path.join(output_dir, 'returns',
                             f'pooled_{asset_class}_{tag_str}_{region_tag}_cross_sectional_change.parquet'),
                cs_components,
            )

            rows = []
            for pm_name, series_by_region in (('directional', dir_pf),
                                               ('cross_sectional', cs_pf)):
                for region in portfolio_regions:
                    s = series_by_region.get(region, pd.Series(dtype=float))
                    m = _metrics_row(s)
                    row = {
                        'family': family,
                        'feature_type': feature_type,
                        'signal_combo': combo_name,
                        'horizon': horizon,
                        'portfolio_method': pm_name,
                        'region': region,
                        'asset_class': asset_class,
                        **m,
                    }
                    if family == 'penalized':
                        row['reg_method'] = extra['reg_method']
                        row['panel_type'] = extra['panel_type']
                    rows.append(row)
            _append_rows(metrics_file, rows)
            completed.update(
                tuple(r[c] for c in id_cols) for r in rows
            )

    hlp.print_completed_time(t0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pooled model sweep")
    p.add_argument('--asset-class', choices=['equity', 'bond'], required=True)
    p.add_argument('--family', choices=['penalized', 'gbt', 'rf'], required=True)
    p.add_argument('--horizon', type=int, choices=[1, 5], required=True)
    p.add_argument('--output-dir',
                   default='data/processed/pooled_models')
    p.add_argument('--no-checkpoint', action='store_true')
    p.add_argument('--feature-type', default=None,
                   help='Restrict to one feature-scaling variant (leaf mode).')
    p.add_argument('--signal-combo', default=None,
                   help='Restrict to one signal-combo (leaf mode).')
    p.add_argument('--region', default='global',
                   choices=['global', 'americas', 'europe', 'apac'],
                   help='Fit a per-region pool instead of the global pool. '
                        'Required for cross_sectional and all_features signal combos.')
    return p.parse_args()


def main():
    args = parse_args()
    log_tag = f'{args.asset_class}_{args.family}_h{args.horizon}'
    if args.feature_type:
        log_tag += f'_{args.feature_type}'
    if args.signal_combo:
        log_tag += f'_{args.signal_combo}'
    if args.region and args.region != 'global':
        log_tag += f'_{args.region}'
    hlp.setup_logging(f'run_pooled_models_{log_tag}.log')
    logging.info(f"Starting pooled sweep: asset={args.asset_class}, "
                 f"family={args.family}, horizon={args.horizon}, "
                 f"feature_type={args.feature_type}, signal_combo={args.signal_combo}, "
                 f"region={args.region}")
    params = hlp.get_params()
    hlp.mkdir(args.output_dir)
    run_pooled(
        asset_class=args.asset_class,
        family=args.family,
        horizon=args.horizon,
        output_dir=args.output_dir,
        params=params,
        checkpoint=not args.no_checkpoint,
        feature_type_filter=args.feature_type,
        signal_combo_filter=args.signal_combo,
        region_filter=args.region,
    )


if __name__ == "__main__":
    main()
