"""Generate LaTeX tabular snippets from paper_tables CSVs, to be \\input'd from main.tex.

Reads the CSV files in latex/macro_news/tables/ and writes tabular snippets to
latex/macro_news/tables/tex_snippets/. main.tex \\input's each snippet inside the
existing \\begin{table} ... \\caption ... \\resizebox wrapper, so the LaTeX numbers
always match what the Python pipeline produced.
"""

import logging
import os
import time

import pandas as pd

import helpers as hlp


PARAMS = hlp.get_params()

TABLES_DIR = os.path.join(PARAMS['base_dir'], 'latex', 'macro_news', 'tables')
SNIPPETS_DIR = os.path.join(TABLES_DIR, 'tex_snippets')


def tex_escape(s: str) -> str:
    """Escape a raw string for LaTeX (underscores, percent, ampersand only — enough for our tables)."""
    if s is None:
        return ''
    out = str(s)
    out = out.replace('\\', '\\textbackslash{}')
    out = out.replace('&', '\\&')
    out = out.replace('%', '\\%')
    out = out.replace('_', '\\_')
    return out


def fmt_int(x, thousands=True) -> str:
    """Format an integer with LaTeX-friendly thousands separator."""
    try:
        n = int(x)
    except (TypeError, ValueError):
        return tex_escape(x)
    if thousands and abs(n) >= 1000:
        return f"{n:,}".replace(',', '{,}')
    return str(n)


def fmt_num(x, decimals: int) -> str:
    """Format a numeric with fixed decimals; wrap negatives in $-$ for proper LaTeX minus."""
    if pd.isna(x):
        return ''
    try:
        v = float(x)
    except (TypeError, ValueError):
        return tex_escape(x)
    if v < 0:
        return f"$-${abs(v):.{decimals}f}"
    return f"{v:.{decimals}f}"


def write_snippet(name: str, body: str) -> None:
    hlp.mkdir(SNIPPETS_DIR)
    path = os.path.join(SNIPPETS_DIR, name)
    with open(path, 'w') as f:
        f.write(body)
    logging.info(f"Wrote {path}")


def gen_gdelt_summary() -> None:
    df = pd.read_csv(os.path.join(TABLES_DIR, 'gdelt_summary.csv'))
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Subnarrative & N Themes & N Country-Day Obs & Median Pos Vol & Median Neg Vol \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(f"{tex_escape(r['Subnarrative'])} & {fmt_int(r['N Themes'])} & {fmt_int(r['N Country-Day Obs'])} & {fmt_num(r['Median Pos Vol'], 2)} & {fmt_num(r['Median Neg Vol'], 2)} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('gdelt_summary.tex', '\n'.join(lines) + '\n')


def _event_study_row(r: pd.Series, include_asset: bool = False) -> str:
    """Format a single event-study row. Columns come from event_study_{equity,bond,global}.csv."""
    cells = []
    if include_asset:
        cells.append(tex_escape(r['Asset']))
    cells.extend([
        tex_escape(r['Theme']),
        tex_escape(r['Signal']),
        str(int(r['Window'])),
        tex_escape(r['Strategy']),
    ])
    if not include_asset:
        cells.append(tex_escape(r['Region']))
    cells.extend([
        fmt_num(r['Sharpe'], 2),
        fmt_num(r['DSR'], 3),
        fmt_num(r['Pct Days Active'], 1),
    ])
    return ' & '.join(cells) + r' \\'


def gen_event_study_per_region() -> None:
    """Panel A: equity top 10; Panel B: bond top 10."""
    eq = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_equity.csv')).head(10)
    bd = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_bond.csv')).head(10)
    lines = [
        r"\begin{tabular}{llclcrrr}",
        r"\toprule",
        r"Theme & Signal & Win & Strategy & Region & Sharpe & DSR & \% Days \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel A: Equity Futures (Top 10)}} \\",
    ]
    for _, r in eq.iterrows():
        lines.append(_event_study_row(r))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{Panel B: Bond Futures (Top 10)}} \\")
    for _, r in bd.iterrows():
        lines.append(_event_study_row(r))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('event_study_per_region.tex', '\n'.join(lines) + '\n')


def gen_event_study_global() -> None:
    df = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_global.csv'))
    lines = [
        r"\begin{tabular}{lllclrrr}",
        r"\toprule",
        r"Asset & Theme & Signal & Win & Strategy & Sharpe & DSR & \% Days \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(_event_study_row(r, include_asset=True))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('event_study_global.tex', '\n'.join(lines) + '\n')


def _panel_row(r: pd.Series) -> str:
    return ' & '.join([
        tex_escape(r['Asset']),
        tex_escape(r['Region']),
        tex_escape(r['Features']),
        tex_escape(r['Signal Combo']),
        tex_escape(r['Panel Type']),
        tex_escape(r['Method']),
        fmt_num(r['Sharpe'], 3),
        fmt_num(r['DSR'], 3),
    ]) + r' \\'


def gen_panel_regression() -> None:
    d = pd.read_csv(os.path.join(TABLES_DIR, 'panel_regression_h1_r1.csv')).head(8)
    w = pd.read_csv(os.path.join(TABLES_DIR, 'panel_regression_h5_r5.csv')).head(8)
    lines = [
        r"\begin{tabular}{llllllrr}",
        r"\toprule",
        r"Asset & Region & Features & Signal Combo & Panel Type & Method & Sharpe & DSR \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel A: Daily Aligned Regime ($H=1$, Rebalance $=1$)}} \\",
    ]
    for _, r in d.iterrows():
        lines.append(_panel_row(r))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{Panel B: Weekly Aligned Regime ($H=5$, Rebalance $=5$)}} \\")
    for _, r in w.iterrows():
        lines.append(_panel_row(r))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('panel_regression.tex', '\n'.join(lines) + '\n')


def gen_panel_logistic() -> None:
    d = pd.read_csv(os.path.join(TABLES_DIR, 'panel_logistic_h1_r1.csv')).head(8)
    w = pd.read_csv(os.path.join(TABLES_DIR, 'panel_logistic_h5_r5.csv')).head(8)
    lines = [
        r"\begin{tabular}{llllllrr}",
        r"\toprule",
        r"Asset & Region & Features & Signal Combo & Panel Type & Method & Sharpe & DSR \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel A: Daily Aligned Regime ($H=1$, Rebalance $=1$)}} \\",
    ]
    for _, r in d.iterrows():
        lines.append(_panel_row(r))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{Panel B: Weekly Aligned Regime ($H=5$, Rebalance $=5$)}} \\")
    for _, r in w.iterrows():
        lines.append(_panel_row(r))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('panel_logistic.tex', '\n'.join(lines) + '\n')


def gen_panel_summary() -> None:
    """Aligned regimes only: (1,1) and (5,5) for each model."""
    df = pd.read_csv(os.path.join(TABLES_DIR, 'panel_distribution_summary.csv'))
    aligned = df[df.apply(lambda r: (r['Horizon'], r['Rebalance']) in [(1, 1), (5, 5)], axis=1)].copy()
    # Order: logistic then regression, each daily then weekly.
    order = [
        ('Panel Logistic', 1, 1),
        ('Panel Logistic', 5, 5),
        ('Panel Regression', 1, 1),
        ('Panel Regression', 5, 5),
    ]
    lines = [
        r"\begin{tabular}{llccccrccc}",
        r"\toprule",
        r"Model & Horizon & Rebalance & N Configs & N Valid & Median Sharpe & Best Sharpe & N Above 0.5 & Best DSR & N DSR $\geq$ 0.95 \\",
        r"\midrule",
    ]
    for model, h, rebal in order:
        row = aligned[(aligned['Model'] == model) & (aligned['Horizon'] == h) & (aligned['Rebalance'] == rebal)]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        lines.append(' & '.join([
            tex_escape(r['Model']),
            str(int(r['Horizon'])),
            str(int(r['Rebalance'])),
            fmt_int(r['N Configs']),
            fmt_int(r['N Valid']),
            fmt_num(r['Median Sharpe'], 3),
            fmt_num(r['Best Sharpe'], 3),
            fmt_int(r['N Above 0.5']),
            fmt_num(r['Best DSR'], 3),
            fmt_int(r['N DSR Above 0.95']),
        ]) + r' \\')
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('panel_summary.tex', '\n'.join(lines) + '\n')


def _futures_snippet(csv_name: str, out_name: str) -> None:
    """One row per contract, grouped by region with an italic region header row."""
    df = pd.read_csv(os.path.join(TABLES_DIR, csv_name))
    lines = [
        r"\begin{tabular}{lllcc}",
        r"\toprule",
        r"Country & Region & Ticker & Open (UTC) & Close (UTC) \\",
        r"\midrule",
    ]
    region_label_map = {'Americas': 'Americas', 'Europe': 'Europe', 'APAC': 'Asia-Pacific'}
    first = True
    for region in ['Americas', 'Europe', 'APAC']:
        sub = df[df['Region'] == region]
        if len(sub) == 0:
            continue
        if not first:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{region_label_map[region]}}}}} \\")
        for _, r in sub.iterrows():
            lines.append(f"{tex_escape(r['Country'])} & {tex_escape(r['Region'])} & {tex_escape(r['Ticker'])} & {tex_escape(r['Open_UTC'])} & {tex_escape(r['Close_UTC'])} \\\\")
        first = False
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet(out_name, '\n'.join(lines) + '\n')


def gen_futures_equity() -> None:
    _futures_snippet('futures_equity.csv', 'futures_equity.tex')


def gen_futures_bond() -> None:
    _futures_snippet('futures_bond.csv', 'futures_bond.tex')


def main() -> None:
    start = time.time()
    hlp.setup_logging('generate_latex_snippets.log')
    logging.info("Generating LaTeX tabular snippets from paper_tables CSVs")

    gen_gdelt_summary()
    gen_event_study_per_region()
    gen_event_study_global()
    gen_panel_regression()
    gen_panel_logistic()
    gen_panel_summary()
    gen_futures_equity()
    gen_futures_bond()

    hlp.print_completed_time(start)


if __name__ == '__main__':
    main()
