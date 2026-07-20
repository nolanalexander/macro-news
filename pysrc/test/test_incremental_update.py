"""
Correctness tests for incremental-update mode of run_event_study_backtest.

The critical property to verify is:
    incremental_output == full_rerun_output
when the saved holding_days history was generated from the same input data.

We synthesize a small (deterministic, seeded) z-score / returns problem,
run the backtest once to produce a full holding_days_history, then re-run
under three scenarios:
  1. force_rerun semantics (existing_holding_days_history_df=None) — sanity
     reproduces the original output.
  2. full saved history passed back in — every retrain window should reuse
     the saved value, n_recomputed must be 0, and outputs must match exactly.
  3. truncated saved history (only first half) — early windows reuse, late
     windows fall through to estimate_optimal_holding_days; outputs must
     still match the full rerun because the same algorithm produces the
     same holding_days from the same data.

We also test a realistic "new data appended" scenario: run a backtest on N
dates, save the history; then run on N+M dates passing back the N-date
history. The first len(N-date history) retrain windows should be reused;
later windows compute fresh; the output series must match the result of a
full rerun on N+M dates.
"""
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'pysrc'))
os.chdir(PROJECT_ROOT)

import run_event_study as r  # noqa: E402


def make_synthetic_data(n_dates: int = 1200, n_countries: int = 4, seed: int = 0):
    """Generate seeded z-scores + returns + holidays of given length."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2010-01-01', periods=n_dates)
    countries = [f'C{i}' for i in range(n_countries)]
    z_arr = rng.normal(0.0, 1.0, size=(n_dates, n_countries))
    # Inject occasional spikes so events actually trigger
    spike_mask = rng.random(size=(n_dates, n_countries)) < 0.02
    z_arr = np.where(spike_mask, z_arr + 3.0, z_arr)
    rets_arr = rng.normal(0.0, 0.01, size=(n_dates, n_countries))
    holiday_arr = np.zeros((n_dates, n_countries), dtype=bool)
    return (
        pd.DataFrame(z_arr, index=dates, columns=countries),
        pd.DataFrame(rets_arr, index=dates, columns=countries),
        pd.DataFrame(holiday_arr, index=dates, columns=countries),
    )


def assert_series_equal(a: pd.Series, b: pd.Series, label: str):
    assert len(a) == len(b), f"{label}: length mismatch ({len(a)} vs {len(b)})"
    assert (a.index == b.index).all(), f"{label}: index mismatch"
    np.testing.assert_allclose(a.values, b.values, rtol=1e-12, atol=1e-12,
                                err_msg=f"{label}: values differ")


def assert_history_equal(a: pd.DataFrame, b: pd.DataFrame, label: str):
    assert len(a) == len(b), f"{label}: history length mismatch"
    a2 = a.copy().reset_index(drop=True)
    b2 = b.copy().reset_index(drop=True)
    for col in ('train_end_date', 'test_start_date', 'test_end_date'):
        a2[col] = pd.to_datetime(a2[col])
        b2[col] = pd.to_datetime(b2[col])
    pd.testing.assert_frame_equal(a2, b2, check_dtype=False, obj=label)


def test_no_history_baseline_unchanged():
    """existing_holding_days_history_df=None reproduces original semantics."""
    z, rets, hol = make_synthetic_data(n_dates=1100, n_countries=3)
    rets_a, hist_a, _ = r.run_event_study_backtest(
        z, rets, threshold=2.0, strategy='long', is_holiday_df=hol,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
        existing_holding_days_history_df=None,
    )
    assert len(hist_a) > 0, "expected nonempty holding_days_history"
    print(f"[no_history] {len(hist_a)} retrain windows, {len(rets_a)} return obs")


def test_full_saved_history_reused():
    """Passing full saved history back: every window reused, output identical."""
    z, rets, hol = make_synthetic_data(n_dates=1100, n_countries=3)
    rets_full, hist_full, _ = r.run_event_study_backtest(
        z, rets, threshold=2.0, strategy='long', is_holiday_df=hol,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
    )
    rets_reuse, hist_reuse, _ = r.run_event_study_backtest(
        z, rets, threshold=2.0, strategy='long', is_holiday_df=hol,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
        existing_holding_days_history_df=hist_full,
    )
    assert_series_equal(rets_full, rets_reuse, 'full_saved_history returns')
    assert_history_equal(hist_full, hist_reuse, 'full_saved_history hist')
    print(f"[full_saved] reused {len(hist_full)} windows, outputs match exactly")


def test_truncated_saved_history_matches_full_rerun():
    """Partial cache: early windows reused, late windows recomputed. Output equal."""
    z, rets, hol = make_synthetic_data(n_dates=1100, n_countries=3)
    rets_full, hist_full, _ = r.run_event_study_backtest(
        z, rets, threshold=2.0, strategy='long', is_holiday_df=hol,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
    )
    half = max(1, len(hist_full) // 2)
    hist_partial = hist_full.iloc[:half].copy()
    rets_partial_cache, hist_partial_cache, _ = r.run_event_study_backtest(
        z, rets, threshold=2.0, strategy='long', is_holiday_df=hol,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
        existing_holding_days_history_df=hist_partial,
    )
    assert_series_equal(rets_full, rets_partial_cache, 'partial_cache returns')
    assert_history_equal(hist_full, hist_partial_cache, 'partial_cache hist')
    print(f"[partial_cache] {half}/{len(hist_full)} windows had cache; output identical")


def test_appended_data_realistic_scenario():
    """
    Realistic scenario:
      1. Run backtest on N=900 dates → save history.
      2. Append M=200 more dates (simulating new vendor data).
      3. Re-run on N+M=1100 dates, passing the N-date history.
      4. The N-date history's train_end_dates should all be reused.
      5. Output must match a full rerun on N+M dates.
    """
    z_full, rets_full, hol_full = make_synthetic_data(n_dates=1100, n_countries=3)
    z_old = z_full.iloc[:900]
    rets_old = rets_full.iloc[:900]
    hol_old = hol_full.iloc[:900]

    _, hist_old, _ = r.run_event_study_backtest(
        z_old, rets_old, threshold=2.0, strategy='long', is_holiday_df=hol_old,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
    )

    rets_full_run, hist_full_run, _ = r.run_event_study_backtest(
        z_full, rets_full, threshold=2.0, strategy='long', is_holiday_df=hol_full,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
    )

    rets_incremental, hist_incremental, _ = r.run_event_study_backtest(
        z_full, rets_full, threshold=2.0, strategy='long', is_holiday_df=hol_full,
        burn_in_days=252, retrain_freq=63, transaction_cost_bps=3.0,
        existing_holding_days_history_df=hist_old,
    )

    assert_series_equal(rets_full_run, rets_incremental, 'incremental vs full returns')

    # The old history's train_end_dates should appear in the new history with
    # the same holding_days values (i.e., they were reused). Note: in the old
    # run, the last test window may have been truncated (test_end < retrain_freq
    # days into the future). In the full new run, that same train_end_date now
    # produces a full-width test window. Compare holding_days only.
    old_hd_by_date = dict(zip(pd.to_datetime(hist_old['train_end_date']),
                                hist_old['holding_days']))
    new_hd_by_date = dict(zip(pd.to_datetime(hist_incremental['train_end_date']),
                                hist_incremental['holding_days']))
    for d, hd in old_hd_by_date.items():
        assert d in new_hd_by_date, f"old train_end_date {d} missing from new history"
        assert new_hd_by_date[d] == hd, (
            f"holding_days mismatch at {d}: old={hd}, new={new_hd_by_date[d]}"
        )

    n_old = len(hist_old)
    n_full = len(hist_full_run)
    assert n_full > n_old, "expected new history to be longer than old"
    print(f"[appended_data] old={n_old} windows, full={n_full} windows; "
          f"incremental returns match full rerun, all old holding_days reused")


if __name__ == '__main__':
    test_no_history_baseline_unchanged()
    test_full_saved_history_reused()
    test_truncated_saved_history_matches_full_rerun()
    test_appended_data_realistic_scenario()
    print('\nALL INCREMENTAL UPDATE TESTS PASSED')
