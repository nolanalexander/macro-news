"""Plot CAR paths from event_study_car.csv."""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv('latex/macro_news/tables/event_study_car.csv')
    labels = {
        'equity_europe_polarity_w63_short_long': 'Equity Europe LP polarity 63 short-long (Sharpe 2.10)',
        'equity_europe_polarity_w63_long':       'Equity Europe LP polarity 63 long (Sharpe 1.36)',
        'bond_europe_polarity_w252_short':       'Bond Europe LP polarity 252 short (Sharpe 1.81)',
        'bond_apac_polarity_w63_long':           'Bond APAC LP polarity 63 long (Sharpe 1.38)',
    }
    colors = {
        'equity_europe_polarity_w63_short_long': 'C0',
        'equity_europe_polarity_w63_long':       'C1',
        'bond_europe_polarity_w252_short':       'C2',
        'bond_apac_polarity_w63_long':           'C3',
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    for cfg, grp in df.groupby('config'):
        grp = grp.sort_values('rel_day')
        label = labels.get(cfg, cfg)
        color = colors.get(cfg, 'k')
        if cfg.startswith('equity'):
            ax = ax1
        else:
            ax = ax2
        ax.plot(grp['rel_day'], 100 * grp['car'], label=label, color=color, linewidth=2)
        ax.fill_between(
            grp['rel_day'],
            100 * (grp['car'] - 1.96 * grp['car_sem']),
            100 * (grp['car'] + 1.96 * grp['car_sem']),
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
    os.makedirs('latex/macro_news/plots', exist_ok=True)
    out = 'latex/macro_news/plots/event_study_car.png'
    plt.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
