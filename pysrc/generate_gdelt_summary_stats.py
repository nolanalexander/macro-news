"""
Generate summary statistics table describing the GDELT subnarrative dataset.

Reads the per-country snapped GDELT files (equity snap, since it has the
widest country coverage), rolls the granular GDELT themes up to the 14
paper subnarratives, and reports for each subnarrative:
  - number of underlying GDELT themes rolled up
  - number of country-day observations covered
  - median daily positive-mention volume across country-day cells
  - median daily negative-mention volume across country-day cells

Output CSV: data/processed/paper_tables/gdelt_summary.csv
Also copies to latex/macro_news/tables/gdelt_summary.csv for the LaTeX build.
"""
import glob
import logging
import os
import shutil
import time

import pandas as pd

import helpers as hlp

PARAMS = hlp.get_params()


def load_theme_to_subnarrative(params: dict) -> pd.DataFrame:
    """
    Load the theme-to-subnarrative mapping, restricted to the 14 paper
    subnarratives listed in themes_to_include.csv.

    Args:
        params: Parameters dictionary.

    Returns:
        DataFrame with columns Theme, Subnarrative for the included
        subnarratives only.
    """
    gdelt_raw_dir = os.path.join(params['base_dir'], params['data_dir'],
                                  params['data_raw_dir'], params['gdelt_subdir'])
    groupings_df = pd.read_csv(os.path.join(gdelt_raw_dir, 'theme_groupings.csv'))
    include_df = pd.read_csv(os.path.join(gdelt_raw_dir, 'themes_to_include.csv'))
    included_subnarratives_list = include_df['Subnarrative'].tolist()
    mapping_df = groupings_df[groupings_df['Subnarrative'].isin(included_subnarratives_list)][
        ['Theme', 'Subnarrative']].drop_duplicates().reset_index(drop=True)
    logging.info(f"Loaded theme->subnarrative mapping: {len(mapping_df)} theme rows "
                  f"across {mapping_df['Subnarrative'].nunique()} subnarratives")
    logging.info(f"mapping_df tail:\n{mapping_df.tail()}")
    return mapping_df


def aggregate_snapped_file(snapped_file_path: str, mapping_df: pd.DataFrame,
                            chunksize: int = 1_000_000) -> pd.DataFrame:
    """
    Stream a per-country snapped GDELT file and aggregate volumes to
    (Country, Datetime, Subnarrative) grain via the mapping.

    Args:
        snapped_file_path: Path to a per-theme snapped CSV.
        mapping_df: Theme->Subnarrative mapping.
        chunksize: Rows per pandas read chunk.

    Returns:
        DataFrame with columns Country, Datetime, Subnarrative,
        Positive_Volume, Negative_Volume aggregated to subnarrative level.
    """
    theme_to_subnarrative_dict = dict(zip(mapping_df['Theme'], mapping_df['Subnarrative']))
    logging.info(f"Streaming {snapped_file_path}")
    partial_agg_list = []
    for chunk_df in pd.read_csv(snapped_file_path, chunksize=chunksize,
                                 usecols=['Datetime', 'Country', 'Theme',
                                          'Positive_Volume', 'Negative_Volume']):
        chunk_df = chunk_df[chunk_df['Theme'].isin(theme_to_subnarrative_dict)].copy()
        if chunk_df.empty:
            continue
        chunk_df['Subnarrative'] = chunk_df['Theme'].map(theme_to_subnarrative_dict)
        agg_df = chunk_df.groupby(['Country', 'Datetime', 'Subnarrative'],
                                    observed=True)[['Positive_Volume',
                                                     'Negative_Volume']].sum().reset_index()
        partial_agg_list.append(agg_df)
    combined_df = pd.concat(partial_agg_list, ignore_index=True)
    final_df = combined_df.groupby(['Country', 'Datetime', 'Subnarrative'],
                                     observed=True)[['Positive_Volume',
                                                      'Negative_Volume']].sum().reset_index()
    logging.info(f"Aggregated to {len(final_df)} country-datetime-subnarrative rows")
    logging.info(f"final_df tail:\n{final_df.tail()}")
    return final_df


def compute_summary_stats(agg_df: pd.DataFrame, mapping_df: pd.DataFrame
                           ) -> pd.DataFrame:
    """
    Compute per-subnarrative summary statistics from aggregated data.

    Args:
        agg_df: Aggregated (Country, Datetime, Subnarrative) frame.
        mapping_df: Theme->Subnarrative mapping (for theme counts).

    Returns:
        DataFrame with columns Subnarrative, N Themes, N Country-Day Obs,
        Median Pos Vol, Median Neg Vol, sorted by Subnarrative.
    """
    themes_per_sub_srs = mapping_df.groupby('Subnarrative')['Theme'].nunique()
    grouped = agg_df.groupby('Subnarrative', observed=True)
    summary_df = pd.DataFrame({
        'N Themes': themes_per_sub_srs,
        'N Country-Day Obs': grouped.size().astype(int),
        'Median Pos Vol': grouped['Positive_Volume'].median().round(2),
        'Median Neg Vol': grouped['Negative_Volume'].median().round(2),
    }).reset_index()
    summary_df['Subnarrative'] = summary_df['Subnarrative'].str.replace('_', ' ')
    summary_df = summary_df.sort_values('Subnarrative').reset_index(drop=True)
    logging.info(f"Summary stats table:\n{summary_df.to_string(index=False)}")
    return summary_df


def main():
    """Compute and save the GDELT subnarrative summary statistics."""
    start_time = time.time()
    hlp.setup_logging('generate_gdelt_summary_stats')

    mapping_df = load_theme_to_subnarrative(PARAMS)

    snapped_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_preprocessed_dir'],
                                PARAMS['gdelt_subdir'], 'snapped_per_country')
    equity_files_list = sorted(glob.glob(os.path.join(
        snapped_dir, 'gdelt_weighted_equity_*.csv')))
    if not equity_files_list:
        raise ValueError(f"No equity snapped files found in {snapped_dir}")
    logging.info(f"Processing {len(equity_files_list)} equity snapped files")

    per_file_agg_list = []
    for f in equity_files_list:
        per_file_agg_list.append(aggregate_snapped_file(f, mapping_df))
    full_agg_df = pd.concat(per_file_agg_list, ignore_index=True)
    full_agg_df = full_agg_df.groupby(
        ['Country', 'Datetime', 'Subnarrative'], observed=True
    )[['Positive_Volume', 'Negative_Volume']].sum().reset_index()
    logging.info(f"Full aggregate: {len(full_agg_df)} country-datetime-subnarrative rows, "
                  f"{full_agg_df['Country'].nunique()} countries, "
                  f"date range {full_agg_df['Datetime'].min()} to {full_agg_df['Datetime'].max()}")

    summary_df = compute_summary_stats(full_agg_df, mapping_df)

    output_dir = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                               PARAMS['data_processed_dir'], 'paper_tables')
    hlp.mkdir(output_dir)
    output_path = os.path.join(output_dir, 'gdelt_summary.csv')
    summary_df.to_csv(output_path, index=False)
    logging.info(f"Saved summary stats to {output_path}")

    latex_dir = os.path.join(PARAMS['base_dir'], 'latex', 'macro_news', 'tables')
    hlp.mkdir(latex_dir)
    shutil.copy2(output_path, os.path.join(latex_dir, 'gdelt_summary.csv'))
    logging.info("Copied to latex/macro_news/tables/gdelt_summary.csv")

    hlp.print_completed_time(start_time)


if __name__ == '__main__':
    main()
