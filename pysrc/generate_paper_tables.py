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

PARAMS = hlp.get_params()


def load_event_study_results(valid_themes: list) -> pd.DataFrame:
    """
    Load event study results for long, short, long_short, short_long strategies.

    Args:
        valid_themes: List of valid theme names to include

    Returns:
        DataFrame with all event study results
    """
    logging.info("Loading event study results from metrics files")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                            PARAMS['data_processed_dir'], 'event_study')

    files = glob.glob(os.path.join(base_dir, '*', 'event_study_metrics_*.csv'))
    files = [f for f in files if '_agg.csv' not in f]

    all_data = []
    for f in files:
        try:
            df = pd.read_csv(f)
            basename = os.path.basename(f)
            parts = basename.replace('event_study_metrics_', '').replace('.csv', '')
            split_parts = parts.split('_')
            asset = split_parts[0]
            region = split_parts[1]
            theme = '_'.join(split_parts[2:])

            if theme not in valid_themes:
                continue

            df['asset'] = asset
            df['region'] = region
            df['theme'] = theme
            all_data.append(df)
        except Exception as e:
            logging.warning(f"Error reading {f}: {e}")

    if not all_data:
        raise ValueError("No event study metrics files found")

    metrics_df = pd.concat(all_data, ignore_index=True)

    # Filter to long and short only from metrics files
    metrics_df = metrics_df[metrics_df['strategy'].isin(['long', 'short'])]
    metrics_df = metrics_df[metrics_df['sharpe'].notna()]

    logging.info(f"Loaded {len(metrics_df)} configs from metrics files (long/short)")

    # Load long_short and short_long from return files
    logging.info("Loading long_short and short_long from return files")

    return_files = glob.glob(os.path.join(base_dir, '*', 'returns_*_long_short_*.csv'))
    return_files += glob.glob(os.path.join(base_dir, '*', 'returns_*_short_long_*.csv'))

    bidir_results = []
    for f in return_files:
        try:
            rets = pd.read_csv(f, index_col=0, parse_dates=True)
            if 'portfolio_return' in rets.columns:
                rets = rets['portfolio_return']
            else:
                rets = rets.iloc[:, 0]

            rets = rets.dropna()
            if len(rets) > 100:
                sharpe = rets.mean() / rets.std() * np.sqrt(252)

                basename = os.path.basename(f)
                parts = basename.replace('returns_', '').replace('.csv', '')

                if '_long_short_' in parts:
                    strategy = 'long_short'
                    pre_strat, post_strat = parts.split('_long_short_')
                else:
                    strategy = 'short_long'
                    pre_strat, post_strat = parts.split('_short_long_')

                if 'polarity_and_volume_chg_window' in pre_strat:
                    feature = 'polarity_and_volume_chg'
                    window = int(pre_strat.split('window')[1].split('_')[0])
                elif 'polarity_window' in pre_strat:
                    feature = 'polarity'
                    window = int(pre_strat.split('window')[1].split('_')[0])
                else:
                    continue

                region_parts = post_strat.split('_')
                asset = region_parts[0]
                region = region_parts[1]
                theme = '_'.join(region_parts[2:]) if len(region_parts) > 2 else 'agg'

                if theme not in valid_themes:
                    continue

                bidir_results.append({
                    'feature': feature,
                    'window': window,
                    'threshold': 2.0,
                    'strategy': strategy,
                    'asset': asset,
                    'region': region,
                    'theme': theme,
                    'sharpe': sharpe
                })
        except Exception as e:
            pass

    bidir_df = pd.DataFrame(bidir_results)
    logging.info(f"Loaded {len(bidir_df)} configs from return files (long_short/short_long)")

    # Combine all results
    all_event = pd.concat([
        metrics_df[['feature', 'window', 'threshold', 'strategy', 'asset', 'region', 'theme', 'sharpe']],
        bidir_df
    ], ignore_index=True)

    logging.info(f"Total event study configs: {len(all_event)}")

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

    files = glob.glob(os.path.join(base_dir, '*', 'panel_metrics_*.csv'))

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

    files = glob.glob(os.path.join(base_dir, '*', 'logistic_metrics_*.csv'))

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


def generate_event_study_tables(event_df: pd.DataFrame, output_dir: str) -> None:
    """
    Generate event study tables for the paper.

    Args:
        event_df: DataFrame with all event study results
        output_dir: Directory to save tables
    """
    logging.info("Generating event study tables")

    # Save full data for reference
    full_path = os.path.join(output_dir, 'event_study_all_configs.csv')
    event_df.to_csv(full_path, index=False)
    logging.info(f"Saved full event study data to {full_path}")

    # Top equity configs
    equity_top = event_df[(event_df['asset'] == 'equity') & (event_df['sharpe'] >= 0.5)].copy()
    equity_top = equity_top.sort_values('sharpe', ascending=False)
    equity_top = equity_top.drop_duplicates(subset=['theme', 'region', 'feature', 'window', 'sharpe'])

    equity_table = equity_top[['theme', 'feature', 'window', 'strategy', 'region', 'sharpe']].head(15).copy()
    equity_table['theme'] = equity_table['theme'].str.replace('_', ' ')
    equity_table['feature'] = equity_table['feature'].str.replace('_', ' ').str.replace('polarity and volume chg', 'combined')
    equity_table['sharpe'] = equity_table['sharpe'].round(2)
    equity_table.columns = ['Theme', 'Signal', 'Window', 'Strategy', 'Region', 'Sharpe']

    equity_path = os.path.join(output_dir, 'event_study_equity.csv')
    equity_table.to_csv(equity_path, index=False)
    logging.info(f"Saved equity event study table to {equity_path}")
    logging.info(f"Equity table:\n{equity_table.to_string(index=False)}")

    # Top bond configs
    bond_top = event_df[(event_df['asset'] == 'bond') & (event_df['sharpe'] >= 0.5)].copy()
    bond_top = bond_top.sort_values('sharpe', ascending=False)
    bond_top = bond_top.drop_duplicates(subset=['theme', 'region', 'feature', 'window', 'sharpe'])

    bond_table = bond_top[['theme', 'feature', 'window', 'strategy', 'region', 'sharpe']].head(15).copy()
    bond_table['theme'] = bond_table['theme'].str.replace('_', ' ')
    bond_table['feature'] = bond_table['feature'].str.replace('_', ' ').str.replace('polarity and volume chg', 'combined')
    bond_table['sharpe'] = bond_table['sharpe'].round(2)
    bond_table.columns = ['Theme', 'Signal', 'Window', 'Strategy', 'Region', 'Sharpe']

    bond_path = os.path.join(output_dir, 'event_study_bond.csv')
    bond_table.to_csv(bond_path, index=False)
    logging.info(f"Saved bond event study table to {bond_path}")
    logging.info(f"Bond table:\n{bond_table.to_string(index=False)}")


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
        'panel_regression.csv',
        'logistic_regression.csv',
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

    logging.info(f"\nEvent Study:")
    logging.info(f"  Total configs (long, short, long_short, short_long): {len(event_df)}")
    logging.info(f"  Configs with Sharpe >= 1.0: {len(event_df[event_df['sharpe'] >= 1.0])}")
    logging.info(f"  Configs with Sharpe >= 0.5: {len(event_df[event_df['sharpe'] >= 0.5])}")
    logging.info(f"  Best equity Sharpe: {event_df[event_df['asset'] == 'equity']['sharpe'].max():.2f}")
    logging.info(f"  Best bond Sharpe: {event_df[event_df['asset'] == 'bond']['sharpe'].max():.2f}")

    logging.info(f"\nPanel Regression:")
    logging.info(f"  Total configs: {len(panel_df)}")
    logging.info(f"  Best Sharpe: {panel_df['sharpe'].max():.2f}")
    logging.info(f"  Worst Sharpe: {panel_df['sharpe'].min():.2f}")
    logging.info(f"  Mean Sharpe: {panel_df['sharpe'].mean():.2f}")

    logging.info(f"\nLogistic Regression:")
    logging.info(f"  Total configs: {len(logistic_df)}")
    logging.info(f"  Best Sharpe: {logistic_df['sharpe'].max():.2f}")
    logging.info(f"  Worst Sharpe: {logistic_df['sharpe'].min():.2f}")
    logging.info(f"  Mean Sharpe: {logistic_df['sharpe'].mean():.2f}")
    logging.info(f"  Equity mean: {logistic_df[logistic_df['asset_class'] == 'equity']['sharpe'].mean():.2f}")
    logging.info(f"  Bond mean: {logistic_df[logistic_df['asset_class'] == 'bond']['sharpe'].mean():.2f}")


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
    logistic_df = load_logistic_regression_results()

    # Generate tables
    generate_event_study_tables(event_df, output_dir)
    generate_panel_regression_table(panel_df, output_dir)
    generate_logistic_regression_table(logistic_df, output_dir)
    generate_futures_data_tables(output_dir)

    # Copy to latex folder
    latex_dir = os.path.join(PARAMS['base_dir'], 'latex', 'macro_news', 'tables')
    copy_tables_to_latex(output_dir, latex_dir)

    # Print summary
    print_summary_statistics(event_df, panel_df, logistic_df)

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
