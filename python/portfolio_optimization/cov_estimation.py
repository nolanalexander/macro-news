from sklearn.covariance import LedoitWolf

def cov(assets_returns_df, full_upto_assets_returns_df=None):
    return assets_returns_df.cov()

def cov_shrinkage(assets_returns_df, full_upto_assets_returns_df=None):
    cov_matrix = assets_returns_df.cov()
    cov_est = LedoitWolf().fit(cov_matrix).covariance_
    return cov_est
    

    
    
