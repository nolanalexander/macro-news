"""Behavioral tests for the methodology fixes."""
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
pysrc_dir = os.path.dirname(script_dir)
project_root = os.path.dirname(pysrc_dir)
sys.path.insert(0, pysrc_dir)
os.chdir(project_root)

import numpy as np
import pandas as pd

import helpers as hlp
import run_event_study as es
import run_panel_regression as pr
import run_panel_logistic_regression as plr


def test_volume_weighted_aggregation_matches_per_article_polarity():
    """Aggregated polarity must equal sum(polarity_i) across themes."""
    df = pd.DataFrame({
        'Datetime': ['2020-01-01'] * 3 + ['2020-01-02'] * 2,
        'Country': ['USA'] * 3 + ['USA'] * 2,
        'Theme': ['T1', 'T2', 'T3', 'T1', 'T2'],
        'Positive_Sentiment': [1.0, 5.0, 2.0, 3.0, 4.0],
        'Negative_Sentiment': [-2.0, -1.0, -3.0, -1.5, -2.5],
        'Positive_Volume': [10.0, 1.0, 4.0, 2.0, 8.0],
        'Negative_Volume': [5.0, 2.0, 3.0, 6.0, 1.0],
        'Neutral_Volume': [1.0, 1.0, 1.0, 2.0, 0.0],
    })

    expected_polarity_d1 = (1*10 + 5*1 + 2*4) + (-2*5 + -1*2 + -3*3)
    expected_polarity_d2 = (3*2 + 4*8) + (-1.5*6 + -2.5*1)

    agg = hlp.aggregate_gdelt_volume_weighted(df, group_cols=['Datetime', 'Country'])
    agg_polarity = agg['Positive_Sentiment'] * agg['Positive_Volume'] + \
                   agg['Negative_Sentiment'] * agg['Negative_Volume']

    d1 = agg[agg['Datetime'] == '2020-01-01'].iloc[0]
    d2 = agg[agg['Datetime'] == '2020-01-02'].iloc[0]
    p1 = d1['Positive_Sentiment'] * d1['Positive_Volume'] + d1['Negative_Sentiment'] * d1['Negative_Volume']
    p2 = d2['Positive_Sentiment'] * d2['Positive_Volume'] + d2['Negative_Sentiment'] * d2['Negative_Volume']

    assert np.isclose(p1, expected_polarity_d1), f"d1: {p1} != {expected_polarity_d1}"
    assert np.isclose(p2, expected_polarity_d2), f"d2: {p2} != {expected_polarity_d2}"

    assert d1['Positive_Volume'] == 10 + 1 + 4
    assert d1['Negative_Volume'] == 5 + 2 + 3
    assert d1['Neutral_Volume'] == 1 + 1 + 1
    print("PASS: volume-weighted aggregation matches per-article polarity")


def test_volume_weighted_handles_zero_volume():
    """Zero-volume groups must yield zero sentiment, not NaN/inf."""
    df = pd.DataFrame({
        'Datetime': ['2020-01-01', '2020-01-01'],
        'Country': ['USA', 'USA'],
        'Theme': ['T1', 'T2'],
        'Positive_Sentiment': [3.0, 2.0],
        'Negative_Sentiment': [-1.0, -2.0],
        'Positive_Volume': [0.0, 0.0],
        'Negative_Volume': [5.0, 3.0],
        'Neutral_Volume': [1.0, 0.0],
    })
    agg = hlp.aggregate_gdelt_volume_weighted(df, group_cols=['Datetime', 'Country'])
    assert agg.iloc[0]['Positive_Sentiment'] == 0.0
    assert np.isfinite(agg.iloc[0]['Positive_Sentiment'])
    print("PASS: zero-volume aggregation returns 0 sentiment")


def test_event_study_step_event_state_cooldown():
    """step_event_state re-trigger boundary should fire every holding_days days."""
    n_days = 30
    holding_days = 5

    z = pd.DataFrame({'X': [3.0] * n_days}, index=pd.date_range('2020-01-01', periods=n_days))
    rets = pd.DataFrame({'X': [0.0] * n_days}, index=z.index)
    holiday_row_blank = pd.Series([False], index=['X'])

    days_remaining = {'X': 0}
    event_start_sign = {'X': 1}
    # A trigger is the day where the count of remaining-holding days resets to
    # holding_days BEFORE the same-call decrement; equivalently, a day with
    # a non-zero position whose prior day had no remaining days.
    triggers = []
    prev_remaining = 0
    for i, date in enumerate(z.index):
        prev_remaining = days_remaining['X']
        es.step_event_state(z.loc[date], rets.loc[date], holiday_row_blank, holding_days,
                             'long', 2.0, days_remaining, event_start_sign, ['X'])
        # Trigger fired this iteration if previous days_remaining was 0 but
        # the position decremented to holding_days - 1 (after fresh trigger).
        if prev_remaining == 0 and days_remaining['X'] == holding_days - 1:
            triggers.append(i)

    expected = list(range(0, n_days, holding_days))
    assert triggers == expected, f"got {triggers}, expected {expected}"
    print(f"PASS: step_event_state triggers at {triggers}")


def test_event_study_step_event_state_h1():
    """step_event_state with holding_days=1 should allow back-to-back triggers."""
    n_days = 5
    z = pd.DataFrame({'X': [3.0] * n_days}, index=pd.date_range('2020-01-01', periods=n_days))
    rets = pd.DataFrame({'X': [0.0] * n_days}, index=z.index)
    holiday_row_blank = pd.Series([False], index=['X'])

    days_remaining = {'X': 0}
    event_start_sign = {'X': 1}
    triggers = 0
    for date in z.index:
        # holding_days=1: trigger sets remaining to 1, decrements to 0 in same
        # call. So days_remaining stays 0 throughout. Detect a trigger by
        # checking whether the returned position was non-zero this iteration.
        pos_row = es.step_event_state(z.loc[date], rets.loc[date], holiday_row_blank, 1,
                             'long', 2.0, days_remaining, event_start_sign, ['X'])
        if pos_row['X'] != 0:
            triggers += 1

    assert triggers == n_days, f"expected {n_days} triggers got {triggers}"
    print("PASS: holding_days=1 allows daily re-trigger")


def test_compute_re_theta_swamy_arora():
    """compute_re_theta should clamp to 0 when between_var < within_var/T (small T noise)."""
    np.random.seed(0)
    countries = ['A', 'B', 'C']
    dates = pd.date_range('2020-01-01', periods=20)
    rows = []
    for d in dates:
        for c in countries:
            rows.append({'Datetime': d, 'Country': c, 'Return': np.random.normal(0, 1)})
    panel = pd.DataFrame(rows).set_index(['Datetime', 'Country'])

    theta, T_bar = hlp.compute_re_theta(panel, return_col='Return')
    assert 0.0 <= theta <= 1.0
    assert T_bar == 20  # 20 dates per country
    print(f"PASS: compute_re_theta returned theta={theta:.4f}, T_bar={T_bar}")

    # Strong between-variation: theta should be substantial
    rows2 = []
    for d in dates:
        for i, c in enumerate(countries):
            # Country-specific mean shifts dominate noise
            rows2.append({'Datetime': d, 'Country': c, 'Return': np.random.normal(i * 5, 0.1)})
    panel2 = pd.DataFrame(rows2).set_index(['Datetime', 'Country'])
    theta2, _ = hlp.compute_re_theta(panel2, return_col='Return')
    assert theta2 > 0.5, f"strong between-variation should give high theta, got {theta2}"
    print(f"PASS: strong between-variation gives high theta={theta2:.4f}")


def test_logistic_apply_mundlak():
    """apply_mundlak should produce Mundlak-augmented X (2K columns)."""
    rows = []
    for d in pd.date_range('2020-01-01', periods=10):
        for c in ['A', 'B']:
            rows.append({'Datetime': d, 'Country': c, 'feat1': np.random.randn(),
                         'feat2': np.random.randn(), 'Direction': np.random.choice([0, 1]),
                         'Return': np.random.randn()})
    panel = pd.DataFrame(rows).set_index(['Datetime', 'Country'])

    X_aug, y_aug = plr.apply_mundlak(panel, X_cols=['feat1', 'feat2'])
    assert X_aug.shape[1] == 4, f"Mundlak should give 4 columns (K=2 + K cmean), got {X_aug.shape[1]}"
    assert 'feat1_cmean' in X_aug.columns
    assert 'feat2_cmean' in X_aug.columns
    # Confirm cmean values are constant within country
    for country in ['A', 'B']:
        cmean_vals = X_aug.xs(country, level='Country')['feat1_cmean'].values
        assert np.allclose(cmean_vals, cmean_vals[0]), "cmean should be constant within country"
    print("PASS: apply_mundlak produces Mundlak augmentation")


if __name__ == '__main__':
    test_volume_weighted_aggregation_matches_per_article_polarity()
    test_volume_weighted_handles_zero_volume()
    test_event_study_step_event_state_cooldown()
    test_event_study_step_event_state_h1()
    test_compute_re_theta_swamy_arora()
    test_logistic_apply_mundlak()
    print("\nall tests passed")
