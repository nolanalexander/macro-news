"""
End-to-end dispatch test for process_asset_region via ProcessPoolExecutor.

Submits 2 real worker calls for (bond, americas) and (equity, americas) but
short-circuits the heavy backtest by monkeypatching run_full_event_study and
run_subnarrative_event_study to return empty results dicts. This exercises
the full pickle/spawn/dispatch path including per-worker logging setup and
the return value contract without waiting on the actual computation.

Run from project root:
    python pysrc/test/test_parallel_dispatch.py
"""
import os
import sys
import shutil
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'pysrc'))
os.chdir(PROJECT_ROOT)

import run_event_study as r  # noqa: E402
import helpers as hlp  # noqa: E402


def worker_stub(asset_class, region, params, theme_groupings_df,
                 subnarratives_to_include, output_base, log_dir):
    """
    Worker target that calls process_asset_region with the heavy bits
    monkeypatched out, so we can validate the dispatch path quickly.
    """
    import run_event_study as r_in_worker

    def _empty_full(asset_class, region, params, use_theme_data=False):
        logging.info(f"[stub-full] {asset_class} {region}")
        return {}

    def _empty_sub(asset_class, region, params, subnarrative, theme_groupings_df,
                   output_dir=None, force_rerun=False):
        logging.info(f"[stub-sub] {asset_class} {region} {subnarrative}")
        return {}

    r_in_worker.run_full_event_study = _empty_full
    r_in_worker.run_subnarrative_event_study = _empty_sub

    return r_in_worker.process_asset_region(
        asset_class, region, params, theme_groupings_df,
        subnarratives_to_include, output_base, log_dir,
        worker_log=True,
    )


def main():
    PARAMS = hlp.get_params()
    theme_df, subs_df = r.load_subnarrative_mappings(PARAMS)
    subs_list = subs_df['Subnarrative'].unique().tolist()
    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'event_study_dispatch_test')
    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])
    hlp.mkdir(output_base)
    hlp.mkdir(log_dir)

    test_combos = [('bond', 'americas'), ('equity', 'americas')]

    with ProcessPoolExecutor(max_workers=2) as ex:
        futures = {
            ex.submit(worker_stub, ac, rg, PARAMS, theme_df, subs_list,
                       output_base, log_dir): (ac, rg)
            for ac, rg in test_combos
        }
        for fut in as_completed(futures):
            ac, rg = futures[fut]
            agg, sub = fut.result(timeout=60)
            print(f"OK {ac} {rg}: agg={len(agg)}, sub={len(sub)}")

    expected_logs = [
        os.path.join(log_dir, 'run_event_study_bond_americas.log'),
        os.path.join(log_dir, 'run_event_study_equity_americas.log'),
    ]
    for path in expected_logs:
        assert os.path.exists(path), f"Missing worker log: {path}"
        size = os.path.getsize(path)
        print(f"Worker log {path}: {size} bytes")

    shutil.rmtree(output_base, ignore_errors=True)
    print('DISPATCH TEST PASSED')


if __name__ == '__main__':
    main()
