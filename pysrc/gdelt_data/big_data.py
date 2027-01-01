import pandas as pd
import numpy as np



def unique_dates_large_csv(filename, chunksize=1e9, date_colname='Datetime'):
    proc_dates = pd.DatetimeIndex([])
    for chunk in pd.read_csv(filename, chunksize=chunksize, usecols=[date_colname], parse_dates=[date_colname]):
        if len(chunk.index) != 0:
            unique_dates = chunk['Datetime'].dt.date.unique()
            proc_dates = proc_dates.union(unique_dates)
    return pd.to_datetime(proc_dates)

def explode(df, lst_col):
    return pd.DataFrame({
            col : np.repeat(df[col].values, df[lst_col].str.len())
            for col in df.columns.drop(lst_col)
        }).assign(**{lst_col : np.concatenate(df[lst_col].values)})[df.columns]

def explode_ix(df, lst_col):
    return pd.DataFrame({
        lst_col : np.concatenate(df[lst_col].values),
        df.index.name : np.repeat(df.index.values, df[lst_col].str.len()),
    })

def extract_country_fips_from_locations(loc_srs : pd.Series) -> pd.Series:
    """
    Extract country FIPS codes from a V2EnhancedLocations (or V2Locations) field.

    The GKG V2EnhancedLocations field is a `;`-separated list of locations. Each location
    is `#`-separated into: location_type, full_name, country_code, adm1_code, adm2_code,
    latitude, longitude, feature_id[, char_offset]. The country_code (FIPS 10-4) is at index 2.

    Args:
        loc_srs: Series of V2EnhancedLocations strings.

    Returns:
        Series of `;`-separated FIPS country codes, one per article.
    """
    def _extract(loc_str):
        if pd.isna(loc_str) or loc_str == '':
            return ''
        locations = loc_str.split(';')
        codes = []
        for loc in locations:
            fields = loc.split('#')
            if len(fields) >= 3 and fields[2] != '':
                codes.append(fields[2])
        return ';'.join(codes)
    return loc_srs.map(_extract)


def create_lookup_df(df, lst_col, sep, id_col, len_filter_func=pd.isnull,
                     remove_char_offset=False,
                     drop_digits=True, dropna=False, filter_list=[]):
    df = df.copy()
    if dropna: # will throw an int/float not iterable or count < 0 error if there are NANs
        df = df.loc[df[lst_col].dropna().index]
    df[lst_col] = df[lst_col].str.split(sep)
    lookup_df = explode_ix(df[[lst_col]], lst_col)
    lookup_df = lookup_df[len_filter_func(lookup_df[lst_col].str.len())]
    if remove_char_offset:
        lookup_df[lst_col] = lookup_df[lst_col].str.partition(',')[0]
    if drop_digits:
        lookup_df = lookup_df[~lookup_df[lst_col].str.lstrip('-+.').str.isdigit()]

    lookup_df = (lookup_df.groupby([lst_col, id_col])[[lst_col]].count().rename(columns={lst_col : 'Count'})
                 .reset_index().sort_values([lst_col, 'GKGRECORDID']))
    if len(filter_list) > 0:
        lookup_df = lookup_df[lookup_df[lst_col].isin(filter_list)]
    article_category_count_df = lookup_df.groupby(id_col)[['Count']].sum().rename(columns={'Count' : 'Total_Count'})
    lookup_df = lookup_df.merge(article_category_count_df, left_on='GKGRECORDID', right_index=True)
    lookup_df['Weight'] = lookup_df['Count'] / lookup_df['Total_Count']
    lookup_df = lookup_df.drop(columns=['Total_Count']).sort_values([lst_col, id_col])
    lookup_df.index = range(len(lookup_df))
    return lookup_df

