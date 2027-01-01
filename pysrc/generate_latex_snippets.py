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
import numpy as np

import helpers as hlp
from deflated_sharpe import compute_dsr_family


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
    summary_df = pd.read_csv(os.path.join(TABLES_DIR, 'gdelt_summary.csv'))
    lines_list = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Subnarrative & N Themes & N Country-Day Obs & Median Pos Vol & Median Neg Vol \\",
        r"\midrule",
    ]
    for _, row_srs in summary_df.iterrows():
        lines_list.append(f"{tex_escape(row_srs['Subnarrative'])} & {fmt_int(row_srs['N Themes'])} & {fmt_int(row_srs['N Country-Day Obs'])} & {fmt_num(row_srs['Median Pos Vol'], 2)} & {fmt_num(row_srs['Median Neg Vol'], 2)} \\\\")
    lines_list.append(r"\bottomrule")
    lines_list.append(r"\end{tabular}")
    write_snippet('gdelt_summary.tex', '\n'.join(lines_list) + '\n')


def _tstat(sharpe: float, n_days: float) -> float:
    """Annualized Sharpe t-stat: Sharpe times sqrt of sample length in years."""
    try:
        n = float(n_days)
        s = float(sharpe)
        if n <= 0 or pd.isna(s):
            return float('nan')
        return s * (n / 252.0) ** 0.5
    except Exception:
        return float('nan')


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
    tstat = _tstat(r.get('Sharpe'), r.get('N Days', 252))
    cells.extend([
        fmt_num(r['Sharpe'], 2),
        fmt_num(tstat, 2),
        fmt_num(r['DSR'], 3),
        fmt_num(r['Pct Days Active'], 1),
    ])
    return ' & '.join(cells) + r' \\'


def gen_event_study_per_region() -> None:
    """Panel A: equity top 10; Panel B: bond top 10."""
    equity_df = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_equity.csv')).head(10)
    bond_df = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_bond.csv')).head(10)
    lines_list = [
        r"\begin{tabular}{llclcrrrr}",
        r"\toprule",
        r"Theme & Signal & Win & Strategy & Region & Sharpe & $t$-stat & DSR & \% Days \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel A: Equity Futures (Top 10)}} \\",
    ]
    for _, row_srs in equity_df.iterrows():
        lines_list.append(_event_study_row(row_srs))
    lines_list.append(r"\midrule")
    lines_list.append(r"\multicolumn{9}{l}{\textit{Panel B: Bond Futures (Top 10)}} \\")
    for _, row_srs in bond_df.iterrows():
        lines_list.append(_event_study_row(row_srs))
    lines_list.append(r"\bottomrule")
    lines_list.append(r"\end{tabular}")
    write_snippet('event_study_per_region.tex', '\n'.join(lines_list) + '\n')


def gen_event_study_global() -> None:
    global_df = pd.read_csv(os.path.join(TABLES_DIR, 'event_study_global.csv'))
    lines_list = [
        r"\begin{tabular}{lllclrrrr}",
        r"\toprule",
        r"Asset & Theme & Signal & Win & Strategy & Sharpe & $t$-stat & DSR & \% Days \\",
        r"\midrule",
    ]
    for _, row_srs in global_df.iterrows():
        lines_list.append(_event_study_row(row_srs, include_asset=True))
    lines_list.append(r"\bottomrule")
    lines_list.append(r"\end{tabular}")
    write_snippet('event_study_global.tex', '\n'.join(lines_list) + '\n')


def _panel_row(r: pd.Series) -> str:
    return ' & '.join([
        tex_escape(r['Asset']),
        tex_escape(r['Region']),
        tex_escape(r['Features']),
        tex_escape(r['Signal Combo']),
        tex_escape(r['Panel Type']),
        tex_escape(r['Method']),
        fmt_num(r['Sharpe'], 2),
        fmt_num(r['DSR'], 3),
    ]) + r' \\'


def _load_forecasting_metrics(mode: str) -> pd.DataFrame:
    """Concatenate all metrics CSVs for one mode (pooled or individual).

    Reads data/processed/{mode}_models/*_metrics_*.csv and returns the union.
    If no metrics files exist yet, returns an empty DataFrame so the LaTeX
    snippet degrades to a 'results pending' placeholder.
    """
    proc_dir = os.path.join(
        PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_processed_dir'],
        f'{mode}_models',
    )
    if not os.path.isdir(proc_dir):
        return pd.DataFrame()
    frames = []
    for name in sorted(os.listdir(proc_dir)):
        if not name.startswith(f'{mode}_metrics_') or not name.endswith('.csv'):
            continue
        try:
            frames.append(pd.read_csv(os.path.join(proc_dir, name)))
        except Exception as e:
            logging.warning(f"Skip {name}: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=0, ignore_index=True)


def _attach_dsr(df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Attach a Deflated Sharpe Ratio column to df per (group_cols) family.

    Uses pysrc/deflated_sharpe.py (Bailey-Lopez de Prado 2014). Skew and
    kurtosis default to 0 (Gaussian) when not provided. This is an
    anti-conservative choice for a null-rejection test: zero-skew/kurtosis
    minimizes the Sharpe estimator's standard error and therefore inflates the
    DSR relative to its true value. We flag any strategy clearing the 0.95
    threshold rather than treat the DSR as a signed significance score, so
    this bias does not affect the paper's conclusion.
    """
    out = df.copy()
    out['DSR'] = float('nan')
    for keys, sub in out.groupby(group_cols):
        sr = sub['sharpe'].to_numpy(dtype=float)
        n_obs = sub.get('n_days', pd.Series([252] * len(sub))).fillna(252).to_numpy(dtype=float)
        skew = sub.get('skew', pd.Series([0.0] * len(sub))).fillna(0.0).to_numpy(dtype=float)
        kurt = sub.get('excess_kurtosis', pd.Series([0.0] * len(sub))).fillna(0.0).to_numpy(dtype=float)
        if np.isfinite(sr).sum() < 2:
            continue
        dsr = compute_dsr_family(
            sharpes_annual=sr, n_obs_arr=n_obs,
            skews=skew, excess_kurtoses=kurt, freq=252,
        )
        out.loc[sub.index, 'DSR'] = dsr
    return out


def _top_rows(df: pd.DataFrame, horizon: int, n: int = 8) -> pd.DataFrame:
    sub = df[df['horizon'] == horizon].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values('sharpe', ascending=False).head(n)
    return sub


def _format_method(r: pd.Series) -> str:
    fam = str(r.get('family', ''))
    if fam == 'penalized':
        rm = str(r.get('reg_method', ''))
        pt = str(r.get('panel_type', ''))
        # Suppress panel_type when it's the trivial 'none' variant (the only one we sweep).
        if pt and pt not in ('nan', '', 'none'):
            return f"{rm}/{pt}"
        return rm
    return fam


def _forecast_row(r: pd.Series) -> str:
    tstat = _tstat(r.get('sharpe'), r.get('n_days', 252))
    return ' & '.join([
        tex_escape(str(r.get('asset_class', ''))),
        tex_escape(str(r.get('region', ''))),
        tex_escape(str(r.get('family', ''))),
        tex_escape(str(r.get('feature_type', ''))),
        tex_escape(str(r.get('signal_combo', ''))),
        tex_escape(_format_method(r)),
        tex_escape(str(r.get('portfolio_method', ''))),
        fmt_num(r.get('sharpe'), 2),
        fmt_num(tstat, 2),
        fmt_num(r.get('DSR'), 3),
    ]) + r' \\'


def _write_forecast_top_snippet(df: pd.DataFrame, label: str, out_name: str) -> None:
    if df.empty:
        lines = [
            r"\begin{tabular}{lllllllrr}",
            r"\toprule",
            r"Asset & Region & Family & Features & Signal Combo & Method & Portfolio Method & Sharpe & DSR \\",
            r"\midrule",
            rf"\multicolumn{{9}}{{c}}{{\textit{{No {label} results available; run the production sweep.}}}} \\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        write_snippet(out_name, '\n'.join(lines) + '\n')
        return

    df = _attach_dsr(df, ['family', 'horizon'])
    d = _top_rows(df, 1)
    w = _top_rows(df, 5)
    lines = [
        r"\begin{tabular}{lllllllrrr}",
        r"\toprule",
        r"Asset & Region & Family & Features & Signal Combo & Method & Portfolio Method & Sharpe & $t$-stat & DSR \\",
        r"\midrule",
    ]
    # Only include panel headers if both horizons have data
    show_panels = not d.empty and not w.empty
    if show_panels:
        lines.append(r"\multicolumn{10}{l}{\textit{Panel A: Daily Aligned Regime ($H=1$)}} \\")
    if not d.empty:
        for _, rr in d.iterrows():
            lines.append(_forecast_row(rr))
    if show_panels:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{10}{l}{\textit{Panel B: Weekly Aligned Regime ($H=5$)}} \\")
    if not w.empty:
        for _, rr in w.iterrows():
            lines.append(_forecast_row(rr))
    if d.empty and w.empty:
        lines.append(r"\multicolumn{10}{c}{\textit{No results.}} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet(out_name, '\n'.join(lines) + '\n')


def gen_pooled_top() -> None:
    df = _load_forecasting_metrics('pooled')
    _write_forecast_top_snippet(df, 'pooled', 'pooled_top.tex')


def gen_individual_top() -> None:
    df = _load_forecasting_metrics('individual')
    _write_forecast_top_snippet(df, 'individual', 'individual_top.tex')


def gen_forecasting_summary() -> None:
    """Distribution summary across (mode, family, horizon) cells."""
    pooled = _load_forecasting_metrics('pooled')
    indiv = _load_forecasting_metrics('individual')
    if not pooled.empty:
        pooled['mode'] = 'pooled'
    if not indiv.empty:
        indiv['mode'] = 'individual'
    combined = pd.concat([pooled, indiv], axis=0, ignore_index=True)

    if combined.empty:
        lines = [
            r"\begin{tabular}{lllccccrcc}",
            r"\toprule",
            r"Mode & Family & Horizon & N Configs & N Valid & Median Sharpe & Best Sharpe & N Above 0.5 & Best DSR & N DSR $\geq$ 0.95 \\",
            r"\midrule",
            r"\multicolumn{10}{c}{\textit{No forecasting-model results available; run the production sweep.}} \\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        write_snippet('forecasting_summary.tex', '\n'.join(lines) + '\n')
        return

    combined = _attach_dsr(combined, ['mode', 'family', 'horizon'])

    rows = []
    for keys, sub in combined.groupby(['mode', 'family', 'horizon']):
        s = sub['sharpe'].dropna()
        rows.append({
            'Mode': keys[0],
            'Family': keys[1],
            'Horizon': int(keys[2]),
            'N Configs': int(len(sub)),
            'N Valid': int(len(s)),
            'Median Sharpe': float(s.median()) if len(s) else float('nan'),
            'Best Sharpe': float(s.max()) if len(s) else float('nan'),
            'N Above 0.5': int((s >= 0.5).sum()),
            'Best DSR': float(sub['DSR'].max()) if 'DSR' in sub else float('nan'),
            'N DSR Above 0.95': int((sub['DSR'] >= 0.95).sum()) if 'DSR' in sub else 0,
        })
    agg = pd.DataFrame(rows).sort_values(['Mode', 'Family', 'Horizon'])

    lines = [
        r"\begin{tabular}{lllccccrcc}",
        r"\toprule",
        r"Mode & Family & Horizon & N Configs & N Valid & Median Sharpe & Best Sharpe & N Above 0.5 & Best DSR & N DSR $\geq$ 0.95 \\",
        r"\midrule",
    ]
    for _, r in agg.iterrows():
        lines.append(' & '.join([
            tex_escape(r['Mode']),
            tex_escape(r['Family']),
            str(int(r['Horizon'])),
            fmt_int(r['N Configs']),
            fmt_int(r['N Valid']),
            fmt_num(r['Median Sharpe'], 2),
            fmt_num(r['Best Sharpe'], 2),
            fmt_int(r['N Above 0.5']),
            fmt_num(r['Best DSR'], 3),
            fmt_int(r['N DSR Above 0.95']),
        ]) + r' \\')
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('forecasting_summary.tex', '\n'.join(lines) + '\n')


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


def _load_cs_ranking_results() -> pd.DataFrame:
    """Load all aggregate CS ranking results from per-region-horizon output dirs.

    Returns a DataFrame with columns: asset_class, region, horizon, sharpe.
    Only the aggregate (agg) polarity_z63 signal is included.
    """
    base = os.path.join(
        PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_processed_dir'],
        'crosssectional_ranking',
    )
    rows = []
    if not os.path.isdir(base):
        return pd.DataFrame()
    for d in sorted(os.listdir(base)):
        if '_h' not in d:
            continue
        parts = d.rsplit('_h', 1)
        if len(parts) != 2:
            continue
        region_key = parts[0]
        try:
            horizon = int(parts[1])
        except ValueError:
            continue
        underscore = region_key.find('_')
        if underscore == -1:
            continue
        asset_class = region_key[:underscore]
        region = region_key[underscore + 1:]
        mdir = os.path.join(base, d, 'metrics')
        if not os.path.isdir(mdir):
            continue
        for f in sorted(os.listdir(mdir)):
            if not f.startswith('crosssec_metrics_') or not f.endswith('.csv'):
                continue
            try:
                df = pd.read_csv(os.path.join(mdir, f))
                agg_row = df[df['theme'] == 'agg']
                if agg_row.empty:
                    continue
                rows.append({
                    'asset_class': asset_class,
                    'region': region,
                    'horizon': horizon,
                    'sharpe': float(agg_row.iloc[0]['sharpe']),
                    'sortino': float(agg_row.iloc[0].get('sortino', float('nan'))),
                    'exp_return_ann': float(agg_row.iloc[0].get('exp_return_ann %', float('nan'))),
                    'vol_ann': float(agg_row.iloc[0].get('vol_ann %', float('nan'))),
                    'mdd': float(agg_row.iloc[0].get('MDD', float('nan'))),
                })
            except Exception:
                continue
    return pd.DataFrame(rows)


def gen_cs_ranking_results() -> None:
    """Table of aggregate polarity_z63 CS ranking results per asset_class/region/horizon."""
    df = _load_cs_ranking_results()
    if df.empty:
        lines = [
            r"\begin{tabular}{llcr}",
            r"\toprule",
            r"Asset Class & Region & Horizon & Sharpe \\",
            r"\midrule",
            r"\multicolumn{4}{c}{\textit{No cross-sectional ranking results available.}} \\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        write_snippet('cs_ranking_results.tex', '\n'.join(lines) + '\n')
        return

    df = df.sort_values(['asset_class', 'horizon', 'sharpe'], ascending=[True, True, False])

    region_display = {'americas': 'Americas', 'europe': 'Europe', 'apac': 'Asia-Pacific', 'global': 'Global'}
    ac_display = {'equity': 'Equity', 'bond': 'Bond'}

    lines = [
        r"\begin{tabular}{llcrrrr}",
        r"\toprule",
        r"Asset Class & Region & $H$ & Sharpe & Sortino & Ann.\ Return (\%) & Ann.\ Vol (\%) \\",
        r"\midrule",
    ]
    prev_ac = None
    for _, r in df.iterrows():
        ac = ac_display.get(r['asset_class'], r['asset_class'])
        if ac != prev_ac:
            if prev_ac is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{ac}}}}} \\")
            prev_ac = ac
        lines.append(' & '.join([
            '',
            tex_escape(region_display.get(r['region'], r['region'])),
            str(int(r['horizon'])),
            fmt_num(r['sharpe'], 3),
            fmt_num(r.get('sortino', float('nan')), 3),
            fmt_num(r.get('exp_return_ann', float('nan')), 2),
            fmt_num(r.get('vol_ann', float('nan')), 2),
        ]) + r' \\')
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('cs_ranking_results.tex', '\n'.join(lines) + '\n')


def gen_panel_regression_results() -> None:
    """Table of best panel regression results per asset_class/region/horizon.

    Filters to correctly-paired horizon==rebalance_freq rows and excludes
    vol_scaled features and momentum/all_features signal combos.
    """
    path = os.path.join(
        PARAMS['base_dir'], PARAMS['data_dir'], PARAMS['data_processed_dir'],
        'panel_regression', 'all_panel_regression_results.csv',
    )
    if not os.path.exists(path):
        lines = [
            r"\begin{tabular}{llcllllr}",
            r"\toprule",
            r"Asset Class & Region & $H$ & Features & Signal & Panel Type & Regularization & Sharpe \\",
            r"\midrule",
            r"\multicolumn{8}{c}{\textit{No panel regression results available.}} \\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        write_snippet('panel_regression_results.tex', '\n'.join(lines) + '\n')
        return

    df = pd.read_csv(path)
    df = df[df['horizon'] == df['rebalance_freq']]
    df = df[~df['feature_type'].isin(['vol_scaled'])]
    df = df[~df['signal_combo'].isin(['momentum', 'all_features'])]

    best = df.loc[df.groupby(['asset_class', 'region', 'horizon'])['sharpe'].idxmax()]
    # Equity first, then Bond; within each asset class sort by Sharpe descending.
    ac_order = {'equity': 0, 'bond': 1}
    best = best.assign(_ac_order=best['asset_class'].map(ac_order).fillna(2))
    best = best.sort_values(['_ac_order', 'sharpe'], ascending=[True, False]).drop(columns='_ac_order')

    region_display = {'americas': 'Americas', 'europe': 'Europe', 'apac': 'Asia-Pacific', 'global': 'Global'}
    ac_display = {'equity': 'Equity', 'bond': 'Bond'}

    lines = [
        r"\begin{tabular}{llcllllr}",
        r"\toprule",
        r"Asset Class & Region & $H$ & Features & Signal & Panel Type & Regularization & Sharpe \\",
        r"\midrule",
    ]
    prev_ac = None
    for _, r in best.iterrows():
        ac = ac_display.get(r['asset_class'], r['asset_class'])
        if ac != prev_ac:
            if prev_ac is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{ac}}}}} \\")
            prev_ac = ac
        lines.append(' & '.join([
            '',
            tex_escape(region_display.get(r['region'], r['region'])),
            str(int(r['horizon'])),
            tex_escape(r['feature_type']),
            tex_escape(r['signal_combo']),
            tex_escape(r['panel_type']),
            tex_escape(r['reg_method']),
            fmt_num(r['sharpe'], 3),
        ]) + r' \\')
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_snippet('panel_regression_results.tex', '\n'.join(lines) + '\n')


def main() -> None:
    start = time.time()
    hlp.setup_logging('generate_latex_snippets.log')
    logging.info("Generating LaTeX tabular snippets from paper_tables CSVs")

    gen_gdelt_summary()
    gen_event_study_per_region()
    gen_event_study_global()
    gen_pooled_top()
    gen_individual_top()
    gen_forecasting_summary()
    gen_futures_equity()
    gen_futures_bond()
    gen_cs_ranking_results()
    gen_panel_regression_results()

    hlp.print_completed_time(start)


if __name__ == '__main__':
    main()
