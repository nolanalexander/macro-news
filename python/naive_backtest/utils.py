import pandas as pd
import numpy as np
import os

'''
Utility functions used across many files
'''

def mkdir(file_path):
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    return True

def filter_zeros(x : pd.Series, drop_nans=True) -> pd.Series:
    if drop_nans:
        return x[~np.isclose(x, 0) & ~pd.isnull(x)].copy()
    return x[~np.isclose(x, 0)].copy()

'''
Converts a series or dataframe of continuos values to binary with the rule:
    if x > lb_cutoff, set to 1, if x < ub_cutoff, set to "down" value, else set to "no_cond_fill"
'''
def cont_to_binary(x : pd.Series, lb_cutoff=0, ub_cutoff=0, down=-1, no_cond_fill=0) -> pd.Series:
    down_cond = ~x.isna() & (x < lb_cutoff)
    up_cond = ~x.isna() & (x > ub_cutoff)
    x_binary = (pd.Series(0, dtype='int8', index=x.index) if len(x.shape) < 2 else 
                pd.DataFrame(0, dtype='int8', index=x.index, columns=x.columns))
    x_binary[down_cond] = down
    x_binary[up_cond] = 1
    x_binary[~down_cond & ~up_cond] = no_cond_fill
    return x_binary