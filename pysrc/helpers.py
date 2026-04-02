import pandas as pd
import numpy as np
import os
import logging
import yaml
import time
from pathlib import Path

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

def get_params(params_file: str = 'PARAMS.yaml') -> dict:
    """
    Read and return parameters from PARAMS.yaml file

    Args:
        params_file: Path to the PARAMS.yaml file

    Returns:
        Dictionary containing all parameters
    """
    project_root = Path(__file__).parent.parent
    params_path = project_root / params_file

    if not params_path.exists():
        raise FileNotFoundError(f"PARAMS.yaml not found at {params_path}")

    with open(params_path, 'r') as f:
        params = yaml.safe_load(f)

    return params

def setup_logging(log_filename: str, log_dir: str = None) -> None:
    """
    Setup logging configuration for a script

    Args:
        log_filename: Name of the log file (e.g., 'data_collection.log')
        log_dir: Directory to save logs. If None, reads from PARAMS.yaml

    Returns:
        None
    """
    if log_dir is None:
        params = get_params()
        log_dir = os.path.join(params['base_dir'], params['log_dir'])

    mkdir(log_dir)
    log_path = os.path.join(log_dir, log_filename)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler()
        ],
        force=True
    )

    logging.info(f"Logging initialized. Log file: {log_path}")

def print_completed_time(start_time: float) -> None:
    """
    Log how long a process took to complete

    Args:
        start_time: Start time from time.time()

    Returns:
        None
    """
    elapsed_time = time.time() - start_time

    if elapsed_time < 1:
        logging.info(f"Completed in {elapsed_time:.2f} seconds")
    elif elapsed_time < 3600:
        logging.info(f"Completed in {elapsed_time / 60:.2f} minutes")
    else:
        logging.info(f"Completed in {elapsed_time / 3600:.2f} hours")