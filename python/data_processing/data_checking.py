import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from naive_backtest_framework.utils.utils import mkdir


def first_nonnan_date(x):
    return x.dropna().index[0]

def plot_corr_heatmap(corr_df, title='Correlations', bottom_triangle=True, vmin=-1, vmax=1):
    plt.figure(figsize=(15,12))
    if bottom_triangle:
        mask = np.ones_like(corr_df) if bottom_triangle else None
        ax = sns.heatmap(corr_df, cmap='coolwarm', mask=mask)
        plt.title(title)
        plt.show()
        
def prop_zero(x):
    x = x[~np.isnan(x)].copy()
    if len(x) < 1:
        return np.nan
    return sum(np.isclose(x, 0))/len(x)

def multicollinearity_tables(X):
    corr_mat = round(X.corr()*100)
    corr_mat = corr_mat.where(np.triu(np.ones(corr_mat.shape)).astype(bool))
    np.fill_diagonal(corr_mat.values, np.nan)
    
    corr_df = corr_mat.stack().reset_index()
    corr_df.columns = ['Feature_1', 'Feature_2', 'Corr']
    corr_df = corr_df.sort_values('Corr', ascending=False)
    return corr_mat, corr_df

def calc_corr(X, save_filepath):
    mkdir(save_filepath+'Corr/')
    corr_mat, corr_df = multicollinearity_tables(X)
    corr_mat.to_csv(save_filepath+'Corr/'+'corr_mat.csv')
    corr_df.to_csv(save_filepath+'Corr/'+'pairwise_corr_sorted.csv')
    return corr_mat, corr_df