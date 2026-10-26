"""
Generate tables for the paper from processed results.

This script generates CSV tables from the event study, panel regression, and
logistic regression results. Tables are saved to data/processed/paper_tables/
and then copied to latex/macro_news/tables/ to ensure exact replicability.

The LaTeX tables in main.tex should match these CSV files exactly.
"""

import pandas as pd
import numpy as np
import glob
import os
import shutil
import logging
import time

import helpers as hlp
from deflated_sharpe import compute_dsr_family

PARAMS = hlp.get_params()

DSR_THRESHOLD = 0.95


def load_event_study_results(valid_themes: list) -> pd.DataFrame:
    """
    Load event study results from metrics files for every strategy.

    Args:
        valid_themes: List of valid theme names to include

    Returns:
        DataFrame with all event study results (per-region and global)
    """
    logging.info("Loading event study results from metrics files")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                            PARAMS['data_processed_dir'], 'event_study')

    files = glob.glob(os.path.join(base_dir, '*', 'metrics', 'event_study_metrics_*.csv'))

    all_data = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df = df[(df['theme'] != 'agg') & (df['theme'].isin(valid_themes))]
            if df.empty:
                continue

            basename = os.path.basename(f)
            parts = basename.replace('event_study_metrics_', '').replace('.csv', '').split('_')
            asset = parts[0]
            region = parts[1]
            df['asset'] = asset
            df['region'] = region
            all_data.append(df)
        except Exception as e:
            logging.warning(f"Error reading {f}: {e}")

    if not all_data:
        raise ValueError("No event study metrics files found")

    all_event = pd.concat(all_data, ignore_index=True)
    all_event = all_event[all_event['sharpe'].notna()]

    keep_cols = ['feature', 'window', 'threshold', 'strategy',
                 'asset', 'region', 'theme', 'sharpe', 'Skew', 'Kurtosis']
    if 'pct_days_in_position' in all_event.columns:
        keep_cols.append('pct_days_in_position')
    else:
        logging.warning("pct_days_in_position missing from metrics files; "
                        "run backfill_position_days.py to populate it")
        all_event['pct_days_in_position'] = np.nan
        keep_cols.append('pct_days_in_position')
    all_event = all_event[keep_cols]

    logging.info(f"Loaded {len(all_event)} total event study configs")
    logging.info(f"  regions: {sorted(all_event['region'].unique())}")
    logging.info(f"  strategies: {sorted(all_event['strategy'].unique())}")
    logging.info(f"  features: {sorted(all_event['feature'].unique())}")

    return all_event


def load_panel_regression_results() -> pd.DataFrame:
    """
    Load panel regression results.

    Returns:
        DataFrame with all panel regression results
    """
    logging.info("Loading panel regression results")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                            PARAMS['data_processed_dir'], 'panel_regression')

    files = glob.glob(os.path.join(base_dir, '*', 'metrics', 'panel_metrics_*.csv'))

    all_data = []
    for f in files:
        try:
            df = pd.read_csv(f)
            all_data.append(df)
        except Exception as e:
            logging.warning(f"Error reading {f}: {e}")

    if not all_data:
        raise ValueError("No panel regression metrics files found")

    panel_df = pd.concat(all_data, ignore_index=True)
    logging.info(f"Loaded {len(panel_df)} panel regression configs")

    return panel_df


def load_logistic_regression_results() -> pd.DataFrame:
    """
    Load logistic regression results.

    Returns:
        DataFrame with all logistic regression results
    """
    logging.info("Loading logistic regression results")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                            PARAMS['data_processed_dir'], 'panel_logistic_regression')

    files = glob.glob(os.path.join(base_dir, '*', 'metrics', 'logistic_metrics_*.csv'))

    all_data = []
    for f in files:
        try:
            df = pd.read_csv(f)
            all_data.append(df)
        except Exception as e:
            logging.warning(f"Error reading {f}: {e}")

    if not all_data:
        raise ValueError("No logistic regression metrics files found")

    logistic_df = pd.concat(all_data, ignore_index=True)
    logging.info(f"Loaded {len(logistic_df)} logistic regression configs")

    return logistic_df


def compute_event_study_n_obs(event_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach an ``n_obs`` column to every event-study row by counting the
    non-null return observations for the row's (asset, region, theme)
    cell. All strategies within an (asset, region, theme) cell share the
    same date range, so one lookup per cell is sufficient.

    Args:
        event_df: DataFrame of event-study metrics rows.

    Returns:
        Same DataFrame with an added integer ``n_obs`` column.
    """
    logging.info("Computing event-study observation counts from returns files")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                             PARAMS['data_processed_dir'], 'event_study')

    cell_counts_dict = {}
    unique_cells = event_df[['asset', 'region', 'feature', 'window',
                              'threshold', 'strategy']].drop_duplicates()
    for _, cell in unique_cells.iterrows():
        asset = cell['asset']
        region = cell['region']
        feature = cell['feature']
        window = int(cell['window'])
        threshold = cell['threshold']
        strategy = cell['strategy']

        thresh_int = int(threshold)
        thresh_str = f"zthresh{thresh_int}"
        fname = (f"returns_{feature}_window{window}_{thresh_str}_"
                 f"{strategy}_{asset}_{region}.csv")
        rpath = os.path.join(base_dir, f"{asset}_{region}", 'returns', fname)
        if not os.path.exists(rpath):
            continue

        try:
            returns_df = pd.read_csv(rpath, usecols=['return', 'theme'])
            counts_srs = (returns_df.dropna(subset=['return'])
                                     .groupby('theme').size())
            for theme, count in counts_srs.items():
                cell_counts_dict[(asset, region, feature, window,
                                   threshold, strategy, theme)] = int(count)
        except Exception as e:
            logging.warning(f"Failed to read {rpath}: {e}")

    def lookup(row):
        key = (row['asset'], row['region'], row['feature'], int(row['window']),
                row['threshold'], row['strategy'], row['theme'])
        return cell_counts_dict.get(key, np.nan)

    event_df = event_df.copy()
    event_df['n_obs'] = event_df.apply(lookup, axis=1)
    n_missing = event_df['n_obs'].isna().sum()
    if n_missing:
        logging.warning(f"Could not resolve n_obs for {n_missing} event-study rows")
    logging.info(f"Event-study n_obs summary:\n{event_df['n_obs'].describe()}")
    return event_df


def compute_panel_n_obs(panel_df: pd.DataFrame, base_subdir: str) -> pd.DataFrame:
    """
    Attach an ``n_obs`` column to every panel-model row by counting the
    non-null return observations in the corresponding returns file.
    Panel returns files store one column of daily portfolio returns per
    (feature_type, signal_combo, panel_type, reg_method, horizon,
    rebalance_freq, asset, region) configuration.

    Args:
        panel_df: DataFrame of panel-model metrics rows.
        base_subdir: Subdirectory name under ``data/processed/`` that
            holds the model outputs. Typically ``'panel_regression'`` or
            ``'panel_logistic_regression'``.

    Returns:
        Same DataFrame with an added integer ``n_obs`` column.
    """
    logging.info(f"Computing panel n_obs from returns files under {base_subdir}")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                             PARAMS['data_processed_dir'], base_subdir)

    file_n_obs_dict = {}
    for asset_region_dir in glob.glob(os.path.join(base_dir, '*')):
        rets_dir = os.path.join(asset_region_dir, 'returns')
        if not os.path.isdir(rets_dir):
            continue
        for rets_file in glob.glob(os.path.join(rets_dir, '*.csv')):
            try:
                rets_df = pd.read_csv(rets_file)
                value_col = rets_df.columns[1]
                file_n_obs_dict[os.path.basename(rets_file)] = int(
                    rets_df[value_col].dropna().shape[0])
            except Exception as e:
                logging.warning(f"Failed to read {rets_file}: {e}")

    def build_candidate_filenames(row) -> list:
        asset = row['asset_class']
        region = row['region']
        feature = row['feature_type']
        combo = row['signal_combo']
        panel = row['panel_type']
        method = row['reg_method']
        horizon = int(row.get('horizon', 1))
        rebalance = int(row.get('rebalance_freq', 5))
        prefix = f"returns_{feature}_{combo}_{panel}_{method}"
        suffix = f"_{asset}_{region}.csv"
        candidates = [
            f"{prefix}_h{horizon}_r{rebalance}{suffix}",
            f"{prefix}_h{horizon}{suffix}",
            f"{prefix}{suffix}",
        ]
        return candidates

    def lookup(row):
        for cand in build_candidate_filenames(row):
            if cand in file_n_obs_dict:
                return file_n_obs_dict[cand]
        return np.nan

    panel_df = panel_df.copy()
    panel_df['n_obs'] = panel_df.apply(lookup, axis=1)
    n_missing = panel_df['n_obs'].isna().sum()
    if n_missing:
        logging.warning(f"Could not resolve n_obs for {n_missing} panel rows in {base_subdir}")
    logging.info(f"Panel n_obs summary ({base_subdir}):\n"
                  f"{panel_df['n_obs'].describe()}")
    return panel_df


def attach_dsr_within_family(df: pd.DataFrame, family_cols: list,
                              freq: int = 252) -> pd.DataFrame:
    """
    Attach a Deflated Sharpe Ratio ``dsr`` column to df, computing DSR
    within each unique combination of ``family_cols``. Every configuration
    in the same family contributes to the family variance and trial count
    used in the DSR formula.

    Args:
        df: DataFrame of configuration-level metrics with ``sharpe``,
            ``Skew``, ``Kurtosis``, and ``n_obs`` columns populated.
        family_cols: Columns whose unique combinations define testing
            families. Pass an empty list to treat all rows as one family.
        freq: Periods per year for annualization (252 for daily).

    Returns:
        Copy of df with a new ``dsr`` column populated.
    """
    df_out = df.copy()
    df_out['dsr'] = np.nan
    if not family_cols:
        family_iter = [((), df_out)]
    else:
        family_iter = df_out.groupby(family_cols, dropna=False)

    for family_key, family_rows in family_iter:
        dsr_vals = compute_dsr_family(
            sharpes_annual=family_rows['sharpe'].values,
            n_obs_arr=family_rows['n_obs'].values,
            skews=family_rows['Skew'].values,
            excess_kurtoses=family_rows['Kurtosis'].values,
            freq=freq,
        )
        df_out.loc[family_rows.index, 'dsr'] = dsr_vals
        logging.info(f"DSR family {family_key}: {len(family_rows)} trials, "
                      f"top DSR = {np.nanmax(dsr_vals):.4f}, "
                      f"n above {DSR_THRESHOLD} = {int(np.nansum(dsr_vals >= DSR_THRESHOLD))}")
    return df_out


def generate_event_study_tables(event_df: pd.DataFrame, output_dir: str) -> None:
    """
    Generate event study tables for the paper.

    Excludes the combined polarity-and-volume signal and the momentum/reversion
    strategy variants from every table (raw metrics files still hold them).

    Args:
        event_df: DataFrame with all event study results (per-region + global)
        output_dir: Directory to save tables
    """
    logging.info("Generating event study tables")

    # Save full data for reference
    full_path = os.path.join(output_dir, 'event_study_all_configs.csv')
    event_df.to_csv(full_path, index=False)
    logging.info(f"Saved full event study data to {full_path}")

    # Exclude combined signal and momentum/reversion strategies from every paper table
    display_df = event_df[
        (event_df['feature'] != 'polarity_and_volume_chg')
        & (event_df['strategy'].isin(['long', 'short', 'long_short', 'short_long']))
    ].copy()
    logging.info(
        f"Filtered {len(event_df) - len(display_df)} rows (combined signal / momentum / reversion); "
        f"{len(display_df)} rows remain for display tables")

    per_region_df = display_df[display_df['region'] != 'global'].copy()
    global_df = display_df[display_df['region'] == 'global'].copy()
    logging.info(f"Per-region configs: {len(per_region_df)}, global configs: {len(global_df)}")

    if 'dsr' not in per_region_df.columns:
        per_region_df = attach_dsr_within_family(per_region_df, family_cols=[])
    if 'dsr' not in global_df.columns:
        global_df = attach_dsr_within_family(global_df, family_cols=[])

    # Top per-region equity configs
    equity_top = per_region_df[(per_region_df['asset'] == 'equity') & (per_region_df['sharpe'] >= 0.5)].copy()
    equity_top = equity_top.sort_values('sharpe', ascending=False)
    equity_top = equity_top.drop_duplicates(subset=['theme', 'region', 'feature', 'window', 'sharpe'])

    equity_table = equity_top[['theme', 'feature', 'window', 'strategy', 'region',
                                'sharpe', 'dsr', 'pct_days_in_position', 'n_obs']].head(15).copy()
    equity_table['theme'] = equity_table['theme'].str.replace('_', ' ')
    equity_table['feature'] = equity_table['feature'].str.replace('_', ' ')
    equity_table['region'] = equity_table['region'].map(
        {'americas': 'Americas', 'europe': 'Europe', 'apac': 'APAC'}
    ).fillna(equity_table['region'])
    equity_table['sharpe'] = equity_table['sharpe'].round(2)
    equity_table['dsr'] = equity_table['dsr'].round(3)
    equity_table['pct_days_in_position'] = equity_table['pct_days_in_position'].round(1)
    equity_table.columns = ['Theme', 'Signal', 'Window', 'Strategy', 'Region',
                             'Sharpe', 'DSR', 'Pct Days Active', 'N Days']

    equity_path = os.path.join(output_dir, 'event_study_equity.csv')
    equity_table.to_csv(equity_path, index=False)
    logging.info(f"Saved equity event study table to {equity_path}")
    logging.info(f"Equity table:\n{equity_table.to_string(index=False)}")

    # Top per-region bond configs
    bond_top = per_region_df[(per_region_df['asset'] == 'bond') & (per_region_df['sharpe'] >= 0.5)].copy()
    bond_top = bond_top.sort_values('sharpe', ascending=False)
    bond_top = bond_top.drop_duplicates(subset=['theme', 'region', 'feature', 'window', 'sharpe'])

    bond_table = bond_top[['theme', 'feature', 'window', 'strategy', 'region',
                            'sharpe', 'dsr', 'pct_days_in_position', 'n_obs']].head(15).copy()
    bond_table['theme'] = bond_table['theme'].str.replace('_', ' ')
    bond_table['feature'] = bond_table['feature'].str.replace('_', ' ')
    bond_table['region'] = bond_table['region'].map(
        {'americas': 'Americas', 'europe': 'Europe', 'apac': 'APAC'}
    ).fillna(bond_table['region'])
    bond_table['sharpe'] = bond_table['sharpe'].round(2)
    bond_table['dsr'] = bond_table['dsr'].round(3)
    bond_table['pct_days_in_position'] = bond_table['pct_days_in_position'].round(1)
    bond_table.columns = ['Theme', 'Signal', 'Window', 'Strategy', 'Region',
                           'Sharpe', 'DSR', 'Pct Days Active', 'N Days']

    bond_path = os.path.join(output_dir, 'event_study_bond.csv')
    bond_table.to_csv(bond_path, index=False)
    logging.info(f"Saved bond event study table to {bond_path}")
    logging.info(f"Bond table:\n{bond_table.to_string(index=False)}")

    # Top global configs (both assets, pooled across regions)
    global_top = global_df[global_df['sharpe'] >= 0.5].copy()
    global_top = global_top.sort_values('sharpe', ascending=False)
    global_top = global_top.drop_duplicates(subset=['asset', 'theme', 'feature', 'window', 'sharpe'])

    global_table = global_top[['asset', 'theme', 'feature', 'window', 'strategy',
                                'sharpe', 'dsr', 'pct_days_in_position', 'n_obs']].head(15).copy()
    global_table['theme'] = global_table['theme'].str.replace('_', ' ')
    global_table['feature'] = global_table['feature'].str.replace('_', ' ')
    global_table['sharpe'] = global_table['sharpe'].round(2)
    global_table['dsr'] = global_table['dsr'].round(3)
    global_table['pct_days_in_position'] = global_table['pct_days_in_position'].round(1)
    global_table.columns = ['Asset', 'Theme', 'Signal', 'Window', 'Strategy',
                             'Sharpe', 'DSR', 'Pct Days Active', 'N Days']

    global_path = os.path.join(output_dir, 'event_study_global.csv')
    global_table.to_csv(global_path, index=False)
    logging.info(f"Saved global event study table to {global_path}")
    logging.info(f"Global table:\n{global_table.to_string(index=False)}")

    # Persist the full DSR-annotated per-region and global sets for the paper
    # summary tables and for the distribution figure.
    per_region_df.to_csv(os.path.join(output_dir, 'event_study_per_region_with_dsr.csv'),
                          index=False)
    global_df.to_csv(os.path.join(output_dir, 'event_study_global_with_dsr.csv'),
                      index=False)


def generate_panel_regression_table(panel_df: pd.DataFrame, output_dir: str) -> None:
    """
    Generate panel regression table for the paper.

    Args:
        panel_df: DataFrame with all panel regression results
        output_dir: Directory to save tables
    """
    logging.info("Generating panel regression table")

    # Save full data
    full_path = os.path.join(output_dir, 'panel_regression_all_configs.csv')
    panel_df.to_csv(full_path, index=False)
    logging.info(f"Saved full panel regression data to {full_path}")

    # Best config per asset/region
    results = []
    for (asset, region), group in panel_df.groupby(['asset_class', 'region']):
        best = group.loc[group['sharpe'].idxmax()]
        results.append({
            'Asset': asset,
            'Region': region,
            'Features': best['feature_type'],
            'Method': best['reg_method'],
            'Sharpe': round(best['sharpe'], 2)
        })

    panel_table = pd.DataFrame(results).sort_values('Sharpe', ascending=False)

    panel_path = os.path.join(output_dir, 'panel_regression.csv')
    panel_table.to_csv(panel_path, index=False)
    logging.info(f"Saved panel regression table to {panel_path}")
    logging.info(f"Panel regression table:\n{panel_table.to_string(index=False)}")


def generate_logistic_regression_table(logistic_df: pd.DataFrame, output_dir: str) -> None:
    """
    Generate logistic regression table for the paper.

    Args:
        logistic_df: DataFrame with all logistic regression results
        output_dir: Directory to save tables
    """
    logging.info("Generating logistic regression table")

    # Save full data
    full_path = os.path.join(output_dir, 'logistic_regression_all_configs.csv')
    logistic_df.to_csv(full_path, index=False)
    logging.info(f"Saved full logistic regression data to {full_path}")

    # Best config per asset/region
    results = []
    for (asset, region), group in logistic_df.groupby(['asset_class', 'region']):
        best = group.loc[group['sharpe'].idxmax()]
        results.append({
            'Asset': asset,
            'Region': region,
            'Features': best['feature_type'],
            'Method': best['reg_method'],
            'Sharpe': round(best['sharpe'], 2)
        })

    logistic_table = pd.DataFrame(results).sort_values('Sharpe', ascending=False)

    logistic_path = os.path.join(output_dir, 'logistic_regression.csv')
    logistic_table.to_csv(logistic_path, index=False)
    logging.info(f"Saved logistic regression table to {logistic_path}")
    logging.info(f"Logistic regression table:\n{logistic_table.to_string(index=False)}")


def generate_panel_regime_table(panel_df: pd.DataFrame, model_type: str,
                                  horizon: int, rebalance_freq: int,
                                  output_dir: str, top_n: int = 15,
                                  min_sharpe: float = None) -> None:
    """
    Generate a top-N table for a single (horizon, rebalance_freq) regime of a
    panel model. Written as the paper's per-regime results tables.

    Args:
        panel_df: DataFrame with panel-model results (must contain 'horizon' and
            'rebalance_freq' columns; auto-tagged if missing).
        model_type: 'regression' or 'logistic'; drives filename and label.
        horizon: Forecasting horizon (H) to filter to.
        rebalance_freq: Rebalance frequency (R) to filter to.
        output_dir: Directory to save the CSV.
        top_n: Number of rows to keep (default 15, matching event-study tables).
        min_sharpe: If set, only keep rows with sharpe >= this threshold before
            taking top-N. Leave None to keep the full top-N regardless of sign.
    """
    logging.info(f"Generating panel {model_type} table for (H={horizon}, R={rebalance_freq})")

    df = panel_df.copy()
    # Auto-tag legacy files that lack the newer id columns so downstream code
    # can filter on them uniformly.
    if 'horizon' not in df.columns:
        df['horizon'] = 1
    if 'rebalance_freq' not in df.columns:
        df['rebalance_freq'] = 5
    subset = df[(df['horizon'] == horizon) & (df['rebalance_freq'] == rebalance_freq)].copy()
    subset = subset[subset['sharpe'].notna()].sort_values('sharpe', ascending=False)
    if min_sharpe is not None:
        subset = subset[subset['sharpe'] >= min_sharpe]
    subset = subset.head(top_n)

    display = subset[['asset_class', 'region', 'feature_type', 'signal_combo',
                       'panel_type', 'reg_method', 'sharpe', 'dsr']].copy()
    display['asset_class'] = display['asset_class'].map(
        {'bond': 'Bond', 'equity': 'Equity'}).fillna(display['asset_class'])
    display['region'] = display['region'].map(
        {'americas': 'Americas', 'europe': 'Europe', 'apac': 'APAC'}).fillna(display['region'])
    display['feature_type'] = display['feature_type'].str.replace('_', ' ')
    display['signal_combo'] = display['signal_combo'].str.replace('_', ' ')
    display['reg_method'] = display['reg_method'].str.replace('_', ' ')
    display['sharpe'] = display['sharpe'].round(3)
    display['dsr'] = display['dsr'].round(3)
    display.columns = ['Asset', 'Region', 'Features', 'Signal Combo',
                        'Panel Type', 'Method', 'Sharpe', 'DSR']

    fname = f'panel_{model_type}_h{horizon}_r{rebalance_freq}.csv'
    out_path = os.path.join(output_dir, fname)
    display.to_csv(out_path, index=False)
    logging.info(f"Saved {out_path} ({len(display)} rows)")
    logging.info(f"Contents:\n{display.to_string(index=False)}")


def generate_panel_distribution_summary(panel_df: pd.DataFrame,
                                         logistic_df: pd.DataFrame,
                                         output_dir: str) -> None:
    """
    Generate a compact distribution-summary table for the paper. For each
    (model, horizon, rebalance_freq) cell, report count of configurations,
    count with a valid Sharpe, median Sharpe, best Sharpe, and count of
    configurations that reach Sharpe >= 0.5.
    """
    logging.info("Generating panel distribution-summary table")

    rows = []
    for model_name, df in [('Panel Regression', panel_df),
                             ('Panel Logistic', logistic_df)]:
        d = df.copy()
        if 'horizon' not in d.columns:
            d['horizon'] = 1
        if 'rebalance_freq' not in d.columns:
            d['rebalance_freq'] = 5
        for (h, r), sub in d.groupby(['horizon', 'rebalance_freq']):
            valid = sub['sharpe'].dropna()
            dsr_valid = sub['dsr'].dropna() if 'dsr' in sub.columns else pd.Series(dtype=float)
            rows.append({
                'Model': model_name,
                'Horizon': int(h),
                'Rebalance': int(r),
                'N Configs': len(sub),
                'N Valid': int(len(valid)),
                'Median Sharpe': round(valid.median(), 3) if len(valid) else float('nan'),
                'Best Sharpe': round(valid.max(), 3) if len(valid) else float('nan'),
                'N Above 0.5': int((valid >= 0.5).sum()),
                'Best DSR': round(dsr_valid.max(), 3) if len(dsr_valid) else float('nan'),
                'N DSR Above 0.95': int((dsr_valid >= DSR_THRESHOLD).sum()),
            })

    summary = pd.DataFrame(rows).sort_values(['Model', 'Horizon', 'Rebalance'])
    out_path = os.path.join(output_dir, 'panel_distribution_summary.csv')
    summary.to_csv(out_path, index=False)
    logging.info(f"Saved {out_path}")
    logging.info(f"Contents:\n{summary.to_string(index=False)}")


def generate_futures_data_tables(output_dir: str) -> None:
    """
    Generate futures data tables from refdata files.

    Args:
        output_dir: Directory to save tables
    """
    logging.info("Generating futures data tables")

    trading_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_raw_dir'], 'trading')

    # Load equity futures refdata
    equity_path = os.path.join(trading_dir, 'equity_fut_refdata.csv')
    equity_df = pd.read_csv(equity_path)

    # Format equity table
    equity_table = equity_df[['Country', 'Region', 'Future',
                              'underlying_market_open_utc',
                              'underlying_market_close_utc']].copy()
    equity_table.columns = ['Country', 'Region', 'Ticker', 'Open_UTC', 'Close_UTC']

    # Convert time format to HH:MM
    equity_table['Open_UTC'] = equity_table['Open_UTC'].apply(
        lambda x: pd.to_datetime(x, format='%I:%M:%S %p').strftime('%H:%M'))
    equity_table['Close_UTC'] = equity_table['Close_UTC'].apply(
        lambda x: pd.to_datetime(x, format='%I:%M:%S %p').strftime('%H:%M'))

    equity_out_path = os.path.join(output_dir, 'futures_equity.csv')
    equity_table.to_csv(equity_out_path, index=False)
    logging.info(f"Saved equity futures table to {equity_out_path}")
    logging.info(f"Equity futures ({len(equity_table)} contracts):\n{equity_table.head().to_string(index=False)}")

    # Load bond futures refdata
    bond_path = os.path.join(trading_dir, 'bond_fut_refdata.csv')
    bond_df = pd.read_csv(bond_path)

    # Format bond table
    bond_table = bond_df[['Country', 'Region', 'Future',
                          'underlying_market_open_utc',
                          'underlying_market_close_utc']].copy()
    bond_table.columns = ['Country', 'Region', 'Ticker', 'Open_UTC', 'Close_UTC']

    # Convert time format to HH:MM
    bond_table['Open_UTC'] = bond_table['Open_UTC'].apply(
        lambda x: pd.to_datetime(x, format='%I:%M:%S %p').strftime('%H:%M'))
    bond_table['Close_UTC'] = bond_table['Close_UTC'].apply(
        lambda x: pd.to_datetime(x, format='%I:%M:%S %p').strftime('%H:%M'))

    bond_out_path = os.path.join(output_dir, 'futures_bond.csv')
    bond_table.to_csv(bond_out_path, index=False)
    logging.info(f"Saved bond futures table to {bond_out_path}")
    logging.info(f"Bond futures ({len(bond_table)} contracts):\n{bond_table.to_string(index=False)}")


def copy_tables_to_latex(data_dir: str, latex_dir: str) -> None:
    """
    Copy tables from data folder to latex folder.

    Args:
        data_dir: Source directory with tables
        latex_dir: Destination latex tables directory
    """
    logging.info(f"Copying tables from {data_dir} to {latex_dir}")

    hlp.mkdir(latex_dir)

    # Tables to copy (the summary tables, not full configs)
    tables_to_copy = [
        'event_study_equity.csv',
        'event_study_bond.csv',
        'event_study_global.csv',
        'panel_regression.csv',
        'logistic_regression.csv',
        'panel_regression_h1_r1.csv',
        'panel_regression_h5_r5.csv',
        'panel_logistic_h1_r1.csv',
        'panel_logistic_h5_r5.csv',
        'panel_distribution_summary.csv',
        'event_study_all_configs.csv',
        'panel_regression_all_configs.csv',
        'logistic_regression_all_configs.csv',
        'futures_equity.csv',
        'futures_bond.csv'
    ]

    for table in tables_to_copy:
        src = os.path.join(data_dir, table)
        dst = os.path.join(latex_dir, table)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            logging.info(f"Copied {table}")
        else:
            logging.warning(f"Table not found: {src}")


def print_summary_statistics(event_df: pd.DataFrame, panel_df: pd.DataFrame,
                             logistic_df: pd.DataFrame) -> None:
    """
    Print summary statistics for the paper.

    Args:
        event_df: Event study results
        panel_df: Panel regression results
        logistic_df: Logistic regression results
    """
    logging.info("="*80)
    logging.info("SUMMARY STATISTICS FOR PAPER")
    logging.info("="*80)

    # The paper reports counts after excluding combined signal + momentum/reversion
    filtered = event_df[
        (event_df['feature'] != 'polarity_and_volume_chg')
        & (event_df['strategy'].isin(['long', 'short', 'long_short', 'short_long']))
    ]
    per_region = filtered[filtered['region'] != 'global']
    global_ = filtered[filtered['region'] == 'global']

    logging.info(f"\nEvent Study (raw metrics rows, all strategies/features): {len(event_df)}")
    logging.info(f"After filter (drop combined + momentum/reversion): {len(filtered)}")

    logging.info(f"\nPer-region:")
    logging.info(f"  Total configs: {len(per_region)}")
    logging.info(f"  Sharpe >= 1.0: {len(per_region[per_region['sharpe'] >= 1.0])}")
    logging.info(f"  Sharpe >= 0.5: {len(per_region[per_region['sharpe'] >= 0.5])}")
    logging.info(f"  Median Sharpe: {per_region['sharpe'].median():.4f}")
    logging.info(f"  Best equity Sharpe: {per_region[per_region['asset'] == 'equity']['sharpe'].max():.4f}")
    logging.info(f"  Best bond Sharpe: {per_region[per_region['asset'] == 'bond']['sharpe'].max():.4f}")
    if 'dsr' in per_region.columns:
        logging.info(f"  Best DSR: {per_region['dsr'].max():.4f}")
        logging.info(f"  DSR >= 0.95: {int((per_region['dsr'] >= DSR_THRESHOLD).sum())}")

    logging.info(f"\nGlobal:")
    logging.info(f"  Total configs: {len(global_)}")
    logging.info(f"  Sharpe >= 1.0: {len(global_[global_['sharpe'] >= 1.0])}")
    logging.info(f"  Sharpe >= 0.5: {len(global_[global_['sharpe'] >= 0.5])}")
    logging.info(f"  Median Sharpe: {global_['sharpe'].median():.4f}")
    logging.info(f"  Best Sharpe (equity): {global_[global_['asset'] == 'equity']['sharpe'].max():.4f}")
    logging.info(f"  Best Sharpe (bond): {global_[global_['asset'] == 'bond']['sharpe'].max():.4f}")
    if 'dsr' in global_.columns:
        logging.info(f"  Best DSR: {global_['dsr'].max():.4f}")
        logging.info(f"  DSR >= 0.95: {int((global_['dsr'] >= DSR_THRESHOLD).sum())}")

    logging.info(f"\nPanel Regression:")
    logging.info(f"  Total configs: {len(panel_df)}")
    logging.info(f"  Best Sharpe: {panel_df['sharpe'].max():.2f}")
    logging.info(f"  Worst Sharpe: {panel_df['sharpe'].min():.2f}")
    logging.info(f"  Mean Sharpe: {panel_df['sharpe'].mean():.2f}")

    logging.info(f"\nLogistic Regression:")
    if logistic_df is not None and not logistic_df.empty:
        logging.info(f"  Total configs: {len(logistic_df)}")
        logging.info(f"  Best Sharpe: {logistic_df['sharpe'].max():.2f}")
        logging.info(f"  Worst Sharpe: {logistic_df['sharpe'].min():.2f}")
        logging.info(f"  Mean Sharpe: {logistic_df['sharpe'].mean():.2f}")
        logging.info(f"  Equity mean: {logistic_df[logistic_df['asset_class'] == 'equity']['sharpe'].mean():.2f}")
        logging.info(f"  Bond mean: {logistic_df[logistic_df['asset_class'] == 'bond']['sharpe'].mean():.2f}")
    else:
        logging.info("  (logistic no longer part of the paper)")


def main():
    """Generate all paper tables."""
    start_time = time.time()
    hlp.setup_logging('generate_paper_tables')

    logging.info("Starting paper table generation")

    # Load valid themes
    themes_path = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_raw_dir'], 'gdelt', 'themes_to_include.csv')
    themes_df = pd.read_csv(themes_path)
    valid_themes = themes_df['Subnarrative'].str.replace(' ', '_').tolist()
    logging.info(f"Valid themes: {valid_themes}")

    # Create output directory
    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                              PARAMS['data_processed_dir'], 'paper_tables')
    hlp.mkdir(output_dir)

    # Load results
    event_df = load_event_study_results(valid_themes)
    panel_df = load_panel_regression_results()
    try:
        logistic_df = load_logistic_regression_results()
    except Exception as e:
        logging.warning(f"Skipping logistic results (no longer used by paper): {e}")
        logistic_df = pd.DataFrame()

    # Attach n_obs (T) and Deflated Sharpe Ratio (DSR) to every configuration
    # before generating any display tables. DSR is computed within families
    # matching how the paper reports results: per-region and pooled global for
    # the event study, and per (horizon, rebalance_freq) regime for the panel
    # model. The logistic model is no longer part of the paper; its loader is
    # tolerated here only so legacy data paths do not break this script.
    event_df = compute_event_study_n_obs(event_df)
    panel_df = compute_panel_n_obs(panel_df, 'panel_regression')
    if not logistic_df.empty:
        logistic_df = compute_panel_n_obs(logistic_df, 'panel_logistic_regression')
    for panel_var_df in [panel_df, logistic_df]:
        if panel_var_df.empty:
            continue
        if 'horizon' not in panel_var_df.columns:
            panel_var_df['horizon'] = 1
        if 'rebalance_freq' not in panel_var_df.columns:
            panel_var_df['rebalance_freq'] = 5
    panel_df = attach_dsr_within_family(panel_df,
                                         family_cols=['horizon', 'rebalance_freq'])
    if not logistic_df.empty:
        logistic_df = attach_dsr_within_family(logistic_df,
                                            family_cols=['horizon', 'rebalance_freq'])

    # Also attach DSR to the display-filtered event-study set (matching the
    # 974 per-region and 372 global configuration counts reported in the paper).
    display_event_df = event_df[
        (event_df['feature'] != 'polarity_and_volume_chg')
        & (event_df['strategy'].isin(['long', 'short', 'long_short', 'short_long']))
    ].copy()
    per_region_display_df = display_event_df[display_event_df['region'] != 'global'].copy()
    global_display_df = display_event_df[display_event_df['region'] == 'global'].copy()
    per_region_display_df = attach_dsr_within_family(per_region_display_df,
                                                       family_cols=[])
    global_display_df = attach_dsr_within_family(global_display_df, family_cols=[])
    # Merge DSR back onto the full event_df so downstream generators and the
    # summary printer see the same values that populate the display tables.
    dsr_lookup_df = pd.concat([per_region_display_df, global_display_df],
                                ignore_index=True)[
        ['asset', 'region', 'feature', 'window', 'threshold', 'strategy',
         'theme', 'dsr']]
    event_df = event_df.merge(dsr_lookup_df, how='left',
                               on=['asset', 'region', 'feature', 'window',
                                    'threshold', 'strategy', 'theme'])

    # Generate tables
    generate_event_study_tables(event_df, output_dir)
    generate_panel_regression_table(panel_df, output_dir)
    # Aligned-regime top-15 tables for the paper's panel-model sections.
    # Only the two horizon/rebalance combinations that align prediction and
    # rebalance cadence are reported: daily (H=1, R=1) and weekly (H=5, R=5).
    for h, r in [(1, 1), (5, 5)]:
        generate_panel_regime_table(panel_df, 'regression', h, r, output_dir)
    generate_futures_data_tables(output_dir)

    # Copy to latex folder
    latex_dir = os.path.join(PARAMS['base_dir'], 'latex', 'macro_news', 'tables')
    copy_tables_to_latex(output_dir, latex_dir)

    # Regenerate LaTeX tabular snippets so main.tex \input targets stay in sync.
    # The forecasting-model snippets (pooled_top, individual_top, forecasting_summary)
    # read directly from data/processed/{pooled,individual}_models and do not
    # need the paper_tables intermediate CSVs.
    import generate_latex_snippets
    generate_latex_snippets.gen_gdelt_summary()
    generate_latex_snippets.gen_event_study_per_region()
    generate_latex_snippets.gen_event_study_global()
    generate_latex_snippets.gen_pooled_top()
    generate_latex_snippets.gen_individual_top()
    generate_latex_snippets.gen_forecasting_summary()
    generate_latex_snippets.gen_futures_equity()
    generate_latex_snippets.gen_futures_bond()

    # Print summary (panel + logistic kept legacy; logistic no longer used by paper).
    print_summary_statistics(event_df, panel_df, None)

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
