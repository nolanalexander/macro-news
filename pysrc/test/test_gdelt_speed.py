import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import time
import warnings
warnings.simplefilter("ignore")

import gdelt_data.gdelt_lib.base as gdelt

def test_gdelt_download():
    """Test GDELT download speed with ThreadPoolExecutor."""
    gd = gdelt.gdelt(version=2)

    start_time = time.time()

    results = gd.Search(['2024 Jan 15'], table='gkg', coverage=True)

    elapsed = time.time() - start_time

    print(f"Downloaded {len(results)} rows in {elapsed:.2f} seconds")
    print(f"Columns: {len(results.columns)}")
    print(f"Sample data:")
    print(results.head(2))

    return elapsed

if __name__ == '__main__':
    test_gdelt_download()
