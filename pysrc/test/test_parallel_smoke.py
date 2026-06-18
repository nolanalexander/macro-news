"""
Smoke test for the ProcessPoolExecutor handoff added to run_event_study.

Does NOT run the heavy backtest; instead verifies:
  1. ProcessPoolExecutor can spawn workers on this platform / Python.
  2. process_asset_region pickles and unpickles round-trip.
  3. PARAMS, theme_groupings_df, and the subnarratives list pickle cleanly.
"""
import os
import sys
import pickle
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'pysrc'))
os.chdir(PROJECT_ROOT)

import run_event_study as r  # noqa: E402
import helpers as hlp  # noqa: E402


def echo(payload):
    return ('worker_alive', payload)


def main():
    PARAMS = hlp.get_params()
    theme_df, subs_df = r.load_subnarrative_mappings(PARAMS)
    subs_list = subs_df['Subnarrative'].unique().tolist()
    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'event_study')
    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])

    with ProcessPoolExecutor(max_workers=2) as ex:
        fut1 = ex.submit(echo, ('bond', 'americas'))
        fut2 = ex.submit(echo, ('equity', 'apac'))
        print('Worker 1:', fut1.result(timeout=30))
        print('Worker 2:', fut2.result(timeout=30))

    payload = (r.process_asset_region, 'bond', 'americas', PARAMS, theme_df,
               subs_list, output_base, log_dir, True)
    blob = pickle.dumps(payload)
    print(f'process_asset_region call pickle size: {len(blob)} bytes')
    fn, *_ = pickle.loads(blob)
    print(f'Function round-trip OK: {fn.__name__}')

    print('SMOKE TEST PASSED')


if __name__ == '__main__':
    main()
