"""Production individual-model sweep (Freire-style per-country fits).

For each (feature_type, signal_combo, horizon, model_family) configuration a
separate model is trained per country. Per-country forecasts are then combined
into four portfolios (Americas, Europe, APAC, Global) under directional (+/-1
inverse-vol) and cross-sectional (quartile long-short) construction rules.

Dispatch:
    python pysrc/run_individual_models.py \
        --asset-class equity --family penalized --horizon 1 \
        --output-dir data/processed/individual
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
from preprocess_panels import load_cached_panel
from trainers.data_loader import build_panel, load_asset_class_data, load_theme_metadata
from trainers.gbt_trainer import forecast_gbt
from trainers.penalized_trainer import forecast_penalized
from trainers.rf_trainer import forecast_rf
from run_pooled_models import (
    PANEL_CACHE_DIR,
    BURN_IN_DAYS,
    CS_SIGNAL_COMBOS,
    FEATURE_TYPES,
    PENALIZED_REG_METHODS,
    PORTFOLIO_METHODS,
    REGIONS_OUT,
    RETRAIN_FREQ,
    SIGNAL_FEATURE_COMBOS,
    TRANSACTION_COST_BPS,
    _append_rows,
    _load_completed,
    _metrics_row,
    _save_forecasts,
    _save_returns,
)


# Individual-mode penalized has no panel-type sweep (single-country fit).
def _config_id_cols(family: str) -> List[str]:
    base = ['family', 'feature_type', 'signal_combo', 'horizon']
    if family == 'penalized':
        base += ['reg_method']
    base += ['portfolio_method', 'region']
    return base


def _enumerate_configs(family: str):
    if family == 'penalized':
        for rm in PENALIZED_REG_METHODS:
            yield {'reg_method': rm}
    else:
        yield {}


def _fit_per_country(
    family: str,
    panel_df: pd.DataFrame,
    X_cols: List[str],
    horizon: int,
    reg_method: Optional[str] = None,
    country_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Return per-country concatenated forecasts (Datetime, Country) -> prediction.

    If country_filter is given, only that one country is fit.
    """
    all_forecasts = []
    countries = sorted(panel_df.index.get_level_values('Country').unique())
    if country_filter is not None:
        countries = [c for c in countries if c == country_filter]
    for c in countries:
        sub = panel_df.loc[panel_df.index.get_level_values('Country') == c]
        if len(sub) < BURN_IN_DAYS + 50:
            continue
        try:
            if family == 'penalized':
                f = forecast_penalized(
                    panel_df=sub, X_cols=X_cols,
                    reg_method=reg_method, panel_type='none',
                    burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
                    forecast_horizon=horizon,
                )
            elif family == 'gbt':
                f = forecast_gbt(
                    panel_df=sub, X_cols=X_cols,
                    burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
                    forecast_horizon=horizon,
                )
            elif family == 'rf':
                f = forecast_rf(
                    panel_df=sub, X_cols=X_cols,
                    burn_in_days=BURN_IN_DAYS, retrain_freq=RETRAIN_FREQ,
                    forecast_horizon=horizon,
                )
            else:
                raise ValueError(f"Unknown family: {family}")
            if not f.empty:
                all_forecasts.append(f)
        except Exception as e:
            logging.warning(f"Per-country fit failed for {c}: {e}")

    if not all_forecasts:
        return pd.DataFrame(columns=['prediction'])
    combined = pd.concat(all_forecasts, axis=0).sort_index()
    if combined.index.names != ['Datetime', 'Country']:
        combined.index = combined.index.set_names(['Datetime', 'Country'])
    return combined


def run_individual(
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
    country_filter: Optional[str] = None,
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

    logging.info(f"[INDIVIDUAL] Loading {asset_class} data ...")
    gdelt_df, rets_df, countries_by_region, is_holiday_df = load_asset_class_data(asset_class, params)
    theme_groupings, subnarratives = load_theme_metadata(params)
    vol_df = rets_df.rolling(window=63, min_periods=20).std().shift(1)

    # Country -> region map so that cross_sectional / all_features signal
    # combos compute cs_zscore within region (avoiding cross-regional
    # snap-time lookahead).
    countries_to_region = {
        c: region for region, cs in countries_by_region.items() for c in cs
    }

    # Leaf-level metrics file: one file per (asset, family, horizon, ft, sc, country)
    # for lock-free concurrent writes from a 3,000-task SLURM array.
    if all(v is not None for v in (feature_type_filter, signal_combo_filter, country_filter)):
        metrics_file = os.path.join(
            output_dir,
            f'individual_metrics_{asset_class}_{family}_h{horizon}'
            f'_{feature_type_filter}_{signal_combo_filter}_{country_filter}.csv',
        )
    else:
        metrics_file = os.path.join(
            output_dir, f'individual_metrics_{asset_class}_{family}_h{horizon}.csv'
        )
    id_cols = _config_id_cols(family)
    completed = _load_completed(metrics_file, id_cols) if checkpoint else set()

    for feature_type, (combo_name, combo_kwargs) in product(feature_types, signal_combos):
        logging.info(f"[INDIVIDUAL] Preparing panel for feature_type={feature_type}, "
                     f"combo={combo_name}, horizon={horizon}")
        try:
            # Bypass the shared panel cache for cs_zscore combos because the
            # cached panels use the legacy global cross-section; cs/all_features
            # need the within-region computation.
            combo_uses_cs = combo_name in CS_SIGNAL_COMBOS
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

        for extra in _enumerate_configs(family):
            cfg_tag = [family, feature_type, combo_name, horizon]
            if family == 'penalized':
                cfg_tag += [extra['reg_method']]

            # For cs_zscore signal combos, do not produce the "global" row —
            # the regional pooled model counterpart does not produce it either,
            # and cross-region aggregation of per-country forecasts would
            # recreate the lookahead the within-region cs_zscore is designed
            # to avoid.
            portfolio_regions = (
                [r for r in REGIONS_OUT if r != 'global']
                if combo_uses_cs else REGIONS_OUT
            )
            all_portfolios = list(product(PORTFOLIO_METHODS, portfolio_regions))
            pending = []
            for pm_name, region in all_portfolios:
                row_key = tuple(cfg_tag + [pm_name, region])
                if row_key not in completed:
                    pending.append((pm_name, region))
            if not pending:
                continue

            tag_str = '_'.join(str(x) for x in cfg_tag)

            # Country-filtered leaf runs: skip entirely if the forecast parquet
            # for this exact (asset, family, ft, sc, horizon, reg_method, country)
            # already exists. Avoids re-fitting an already-completed leaf on a
            # SLURM array re-launch.
            if country_filter is not None:
                country_tag = f'_{country_filter}'
                leaf_fc_path = os.path.join(
                    output_dir, 'forecasts',
                    f'individual_{asset_class}_{tag_str}{country_tag}_forecasts.parquet',
                )
                if os.path.exists(leaf_fc_path):
                    logging.info(f"[INDIVIDUAL] Skip (cached): {tag_str}{country_tag}")
                    continue

            logging.info(f"[INDIVIDUAL] Fitting {tag_str}  (pending={len(pending)})")

            try:
                forecasts = _fit_per_country(
                    family, panel_df, X_cols, horizon,
                    reg_method=extra.get('reg_method'),
                    country_filter=country_filter,
                )
            except Exception as e:
                logging.error(f"Per-country fit failed for {tag_str}: {e}")
                import traceback; logging.error(traceback.format_exc())
                continue

            if forecasts.empty:
                continue

            # Forecast filenames must include asset_class because the equity and
            # bond universes share country names (US, Canada, UK, ...). Without
            # the asset_class token the second write would clobber the first,
            # and the aggregator could not tell them apart.
            country_tag = f'_{country_filter}' if country_filter else ''
            fc_path = os.path.join(
                output_dir, 'forecasts',
                f'individual_{asset_class}_{tag_str}{country_tag}_forecasts.parquet',
            )
            _save_forecasts(fc_path, forecasts)

            # When this leaf is country-scoped (SLURM array fine-grained mode),
            # SKIP portfolio construction. A single-country panel cannot form
            # meaningful cross-country regional or global portfolios; those are
            # computed by aggregate_individual.py after all country shards for
            # this (feature_type, signal_combo, reg_method) complete.
            if country_filter is not None:
                continue

            dir_pf = build_directional_portfolios(
                forecasts, rets_df, vol_df, countries_by_region,
                is_holiday_df=is_holiday_df,
                transaction_cost_bps=TRANSACTION_COST_BPS,
            )
            cs_pf = build_cross_sectional_portfolios(
                forecasts, rets_df, vol_df, countries_by_region,
                is_holiday_df=is_holiday_df,
                transaction_cost_bps=TRANSACTION_COST_BPS,
            )

            # Drop the lookahead-contaminated global column for CS/all-features
            # so the diagnostic returns parquets match the metrics CSV.
            if combo_uses_cs:
                dir_pf_save = {k: v for k, v in dir_pf.items() if k != 'global'}
                cs_pf_save = {k: v for k, v in cs_pf.items() if k != 'global'}
            else:
                dir_pf_save = dir_pf
                cs_pf_save = cs_pf

            _save_returns(
                os.path.join(output_dir, 'returns', f'individual_{tag_str}_directional_returns.parquet'),
                dir_pf_save,
            )
            _save_returns(
                os.path.join(output_dir, 'returns', f'individual_{tag_str}_cross_sectional_returns.parquet'),
                cs_pf_save,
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
                    rows.append(row)
            _append_rows(metrics_file, rows)
            completed.update(
                tuple(r[c] for c in id_cols) for r in rows
            )

    hlp.print_completed_time(t0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Individual (per-country) model sweep")
    p.add_argument('--asset-class', choices=['equity', 'bond'], required=True)
    p.add_argument('--family', choices=['penalized', 'gbt', 'rf'], required=True)
    p.add_argument('--horizon', type=int, choices=[1, 5], required=True)
    p.add_argument('--output-dir',
                   default='data/processed/individual_models')
    p.add_argument('--no-checkpoint', action='store_true')
    p.add_argument('--feature-type', default=None,
                   help='Restrict to one feature-scaling variant (leaf mode).')
    p.add_argument('--signal-combo', default=None,
                   help='Restrict to one signal-combo (leaf mode).')
    p.add_argument('--country', default=None,
                   help='Restrict to one country (leaf mode).')
    return p.parse_args()


def main():
    args = parse_args()
    log_tag = f'{args.asset_class}_{args.family}_h{args.horizon}'
    if args.feature_type:
        log_tag += f'_{args.feature_type}'
    if args.signal_combo:
        log_tag += f'_{args.signal_combo}'
    if args.country:
        log_tag += f'_{args.country}'
    hlp.setup_logging(f'run_individual_models_{log_tag}.log')
    logging.info(f"Starting individual sweep: asset={args.asset_class}, "
                 f"family={args.family}, horizon={args.horizon}, "
                 f"feature_type={args.feature_type}, signal_combo={args.signal_combo}, "
                 f"country={args.country}")
    params = hlp.get_params()
    hlp.mkdir(args.output_dir)
    run_individual(
        asset_class=args.asset_class,
        family=args.family,
        horizon=args.horizon,
        output_dir=args.output_dir,
        params=params,
        checkpoint=not args.no_checkpoint,
        feature_type_filter=args.feature_type,
        signal_combo_filter=args.signal_combo,
        country_filter=args.country,
    )


if __name__ == "__main__":
    main()
