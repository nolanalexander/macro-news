"""
Plot cumulative returns (as percent) for every event study backtest with
out-of-sample Sharpe > 1.

Loads paper_tables/event_study_all_configs.csv (filtered to the paper's
signals and strategies: excludes combined polarity-and-volume and
momentum/reversion), finds configs with Sharpe > 1, pulls each config's
per-theme return series from data/processed/event_study/{asset}_{region}/returns/
and overlays them on a single chart.

Output: plots/high_sharpe_cumulative_returns.png
"""
import logging
import os
import time

import matplotlib.pyplot as plt
import pandas as pd

import helpers as hlp

PARAMS = hlp.get_params()

SHARPE_THRESHOLD = 1.0


def build_returns_file_key(feature: str, window: int, threshold: float,
                            strategy: str) -> str:
    """
    Reconstruct the config key used in returns_*.csv filenames.

    Matches ``key = f"{feature_col}_zthresh{int(threshold)}_{strategy}"`` from
    run_event_study.py where feature_col already embeds the window.
    """
    return f"{feature}_window{window}_zthresh{int(threshold)}_{strategy}"


def load_returns_for_config(base_dir: str, asset: str, region: str,
                             feature: str, window: int, threshold: float,
                             strategy: str, theme: str) -> pd.Series:
    """
    Load the OOS return series for one (theme, config) row.

    Args:
        base_dir: Root of data/processed/event_study.
        asset, region, feature, window, threshold, strategy: config coords.
        theme: Underscore-separated theme name as stored in the returns file.

    Returns:
        Return series indexed by date, dropped-NA.

    Raises:
        FileNotFoundError: If the returns file for this config is missing.
        ValueError: If the theme is absent from the returns file.
    """
    key = build_returns_file_key(feature, window, threshold, strategy)
    path = os.path.join(base_dir, f"{asset}_{region}", 'returns',
                        f"returns_{key}_{asset}_{region}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Returns file missing: {path}")
    df = pd.read_csv(path, parse_dates=['date'])
    sub = df[df['theme'] == theme]
    if sub.empty:
        raise ValueError(
            f"Theme '{theme}' not found in {path}; available: {df['theme'].unique().tolist()}"
        )
    rets_srs = sub.set_index('date')['return'].sort_index().dropna()
    return rets_srs


def make_pretty_label(row: pd.Series) -> str:
    """Human-readable legend label for a config row."""
    theme = row['theme'].replace('_', ' ')
    signal = row['feature'].replace('_', ' ')
    return (f"{theme} | {signal} | w={int(row['window'])} | "
             f"{row['strategy']} | {row['asset']} {row['region']} "
             f"(Sharpe {row['sharpe']:.2f})")


def main():
    """Load high-Sharpe backtests, plot cumulative % returns, save PNG."""
    start_time = time.time()
    hlp.setup_logging('plot_high_sharpe_backtests.log')

    all_configs_path = os.path.join(
        PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_processed_dir'],
        'paper_tables', 'event_study_all_configs.csv'
    )
    all_configs_df = pd.read_csv(all_configs_path)
    logging.info(f"Loaded {len(all_configs_df)} rows from {all_configs_path}")
    logging.info(f"all_configs_df tail:\n{all_configs_df.tail()}")

    # Same filter as the paper tables: drop combined signal and momentum/reversion
    filtered_configs_df = all_configs_df[
        (all_configs_df['feature'] != 'polarity_and_volume_chg')
        & (all_configs_df['strategy'].isin(['long', 'short', 'long_short', 'short_long']))
    ].copy()
    logging.info(f"After paper-consistent filter: {len(filtered_configs_df)}")

    high_sharpe_df = filtered_configs_df[filtered_configs_df['sharpe'] > SHARPE_THRESHOLD].copy()
    high_sharpe_df = high_sharpe_df.sort_values('sharpe', ascending=False).reset_index(drop=True)
    logging.info(f"Configs with Sharpe > {SHARPE_THRESHOLD}: {len(high_sharpe_df)}")
    if high_sharpe_df.empty:
        raise ValueError(f"No configs found with Sharpe > {SHARPE_THRESHOLD}")
    logging.info(f"High-Sharpe configs:\n{high_sharpe_df.to_string(index=False)}")

    base_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                             PARAMS['data_processed_dir'], 'event_study')

    fig, ax = plt.subplots(figsize=(12, 7))

    cmap = plt.get_cmap('tab10')
    for i, row in high_sharpe_df.iterrows():
        rets_srs = load_returns_for_config(
            base_dir, row['asset'], row['region'], row['feature'],
            int(row['window']), float(row['threshold']), row['strategy'],
            row['theme']
        )
        # cumulative percent return, expressed in percent: (Product(1+r) - 1) * 100
        cumret_pct_srs = ((1.0 + rets_srs).cumprod() - 1.0) * 100.0
        logging.info(
            f"{make_pretty_label(row)}: "
            f"{len(rets_srs)} obs, "
            f"first {rets_srs.index.min().date()}, "
            f"last {rets_srs.index.max().date()}, "
            f"final cumret {cumret_pct_srs.iloc[-1]:.2f}%"
        )
        ax.plot(cumret_pct_srs.index, cumret_pct_srs.values,
                label=make_pretty_label(row),
                color=cmap(i % 10), linewidth=1.4)

    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_title(f"Cumulative Returns for Backtests with Sharpe > {SHARPE_THRESHOLD:.1f}",
                  fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative return (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8, framealpha=0.9)
    fig.tight_layout()

    plots_dir = os.path.join(PARAMS['base_dir'], PARAMS['plots_dir'])
    hlp.mkdir(plots_dir)
    out_path = os.path.join(plots_dir, 'high_sharpe_cumulative_returns.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    logging.info(f"Saved plot to {out_path}")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
