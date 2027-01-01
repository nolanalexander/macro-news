"""Plot CAR paths from event_study_car.csv."""
import logging
import os
import time

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import helpers as hlp


def main():
    start_time = time.time()
    hlp.setup_logging('plot_car.log')
    car_df = pd.read_csv('latex/macro_news/tables/event_study_car.csv')
    cfg_to_label = {
        'equity_europe_polarity_w63_short_long': 'Equity Europe LP polarity 63 short-long (Sharpe 2.10)',
        'equity_europe_polarity_w63_long':       'Equity Europe LP polarity 63 long (Sharpe 1.36)',
        'bond_europe_polarity_w252_short':       'Bond Europe LP polarity 252 short (Sharpe 1.81)',
        'bond_apac_polarity_w63_long':           'Bond APAC LP polarity 63 long (Sharpe 1.38)',
    }
    cfg_to_color = {
        'equity_europe_polarity_w63_short_long': 'C0',
        'equity_europe_polarity_w63_long':       'C1',
        'bond_europe_polarity_w252_short':       'C2',
        'bond_apac_polarity_w63_long':           'C3',
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    for cfg, cfg_df in car_df.groupby('config'):
        cfg_df = cfg_df.sort_values('rel_day')
        label = cfg_to_label.get(cfg, cfg)
        color = cfg_to_color.get(cfg, 'k')
        ax = ax1 if cfg.startswith('equity') else ax2
        ax.plot(cfg_df['rel_day'], 100 * cfg_df['car'], label=label, color=color, linewidth=2)
        ax.fill_between(
            cfg_df['rel_day'],
            100 * (cfg_df['car'] - 1.96 * cfg_df['car_sem']),
            100 * (cfg_df['car'] + 1.96 * cfg_df['car_sem']),
            alpha=0.15, color=color,
        )

    for ax, title in [(ax1, 'Equity: top-ranked polarity trigger configurations'),
                       (ax2, 'Bond: top-ranked polarity trigger configurations')]:
        ax.axvline(0, color='k', linewidth=0.6, linestyle=':')
        ax.axhline(0, color='k', linewidth=0.6, linestyle=':')
        ax.set_xlabel('Trading day relative to trigger $t^\\star$')
        ax.set_ylabel('Cumulative abnormal return (\\%)')
        ax.set_title(title)
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plot_dir = 'latex/macro_news/plots'
    hlp.mkdir(plot_dir)
    out_path = os.path.join(plot_dir, 'event_study_car.png')
    plt.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'Wrote {out_path}')
    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
