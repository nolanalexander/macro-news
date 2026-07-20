"""
Plot the distribution of out-of-sample Sharpe ratios across all event-study
configurations tested in the paper.

Uses the same filter as the paper tables (drops the combined
polarity-and-volume signal and the momentum/reversion strategy variants).
Overlays per-region and pooled global histograms so readers can see the
sparse-signal tail as well as the general shape.

Output: plots/sharpe_distribution.png
"""
import logging
import os
import shutil
import time

import matplotlib.pyplot as plt
import pandas as pd

import helpers as hlp

PARAMS = hlp.get_params()


def load_filtered_configs() -> pd.DataFrame:
    """
    Load the paper's full config table and apply the same signal- and
    strategy-level filters used in the paper display tables.

    Returns:
        DataFrame of event-study configurations (per-region and global)
        with the combined signal and momentum/reversion strategies removed.
    """
    all_configs_path = os.path.join(
        PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_processed_dir'],
        'paper_tables', 'event_study_all_configs.csv'
    )
    all_configs_df = pd.read_csv(all_configs_path)
    logging.info(f"Loaded {len(all_configs_df)} rows from {all_configs_path}")
    logging.info(f"all_configs_df tail:\n{all_configs_df.tail()}")
    filtered_configs_df = all_configs_df[
        (all_configs_df['feature'] != 'polarity_and_volume_chg')
        & (all_configs_df['strategy'].isin(['long', 'short', 'long_short', 'short_long']))
    ].copy()
    logging.info(f"After paper-consistent filter: {len(filtered_configs_df)}")
    return filtered_configs_df


def main():
    """Build and save the Sharpe-distribution histogram."""
    start_time = time.time()
    hlp.setup_logging('plot_sharpe_distribution.log')

    filtered_configs_df = load_filtered_configs()

    per_region_sharpe_srs = filtered_configs_df[
        filtered_configs_df['region'] != 'global'
    ]['sharpe'].dropna()
    global_sharpe_srs = filtered_configs_df[
        filtered_configs_df['region'] == 'global'
    ]['sharpe'].dropna()

    logging.info(f"Per-region Sharpes: n={len(per_region_sharpe_srs)}, "
                  f"median={per_region_sharpe_srs.median():.3f}, "
                  f"max={per_region_sharpe_srs.max():.3f}, "
                  f">=0.5: {(per_region_sharpe_srs >= 0.5).sum()}, "
                  f">=1.0: {(per_region_sharpe_srs >= 1.0).sum()}")
    logging.info(f"Global Sharpes: n={len(global_sharpe_srs)}, "
                  f"median={global_sharpe_srs.median():.3f}, "
                  f"max={global_sharpe_srs.max():.3f}, "
                  f">=0.5: {(global_sharpe_srs >= 0.5).sum()}, "
                  f">=1.0: {(global_sharpe_srs >= 1.0).sum()}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bin_edges = [x * 0.1 for x in range(-25, 26)]
    ax.hist(per_region_sharpe_srs, bins=bin_edges, alpha=0.55, color='steelblue',
             label=f'Per-region (n={len(per_region_sharpe_srs)})',
             edgecolor='white', linewidth=0.4)
    ax.hist(global_sharpe_srs, bins=bin_edges, alpha=0.55, color='darkorange',
             label=f'Global (n={len(global_sharpe_srs)})',
             edgecolor='white', linewidth=0.4)

    ax.axvline(0, color='black', linewidth=0.6, linestyle='--')
    ax.axvline(0.5, color='gray', linewidth=0.6, linestyle=':')
    ax.axvline(1.0, color='gray', linewidth=0.6, linestyle=':')
    ax.text(0.5, ax.get_ylim()[1] * 0.95, ' Sharpe = 0.5',
             color='gray', fontsize=8, va='top', ha='left')
    ax.text(1.0, ax.get_ylim()[1] * 0.95, ' Sharpe = 1.0',
             color='gray', fontsize=8, va='top', ha='left')
    ax.set_xlabel('Out-of-sample Sharpe ratio')
    ax.set_ylabel('Number of configurations')
    ax.set_title('Distribution of Out-of-Sample Sharpe Ratios Across Event-Study Configurations')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    plots_dir = os.path.join(PARAMS['base_dir'], PARAMS['plots_dir'])
    hlp.mkdir(plots_dir)
    out_path = os.path.join(plots_dir, 'sharpe_distribution.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    logging.info(f"Saved plot to {out_path}")

    latex_plots_dir = os.path.join(PARAMS['base_dir'], 'latex', 'macro_news', 'plots')
    hlp.mkdir(latex_plots_dir)
    shutil.copy2(out_path, os.path.join(latex_plots_dir, 'sharpe_distribution.png'))
    logging.info(f"Copied plot to {latex_plots_dir}/sharpe_distribution.png")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
