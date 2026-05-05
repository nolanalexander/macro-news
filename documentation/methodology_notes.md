---
# Methodology Notes and Known Limitations

## 1. Holding-Days Optimizer State Divergence (Event Study)

**File:** `pysrc/run_event_study.py` — `estimate_optimal_holding_days`

The holding-days optimizer (`estimate_optimal_holding_days`) selects the best `holding_days` value by simulating the full training window from scratch using each candidate value. This gives event state time to stabilize before the validation Sharpe is measured.

**Limitation:** At a retrain boundary the deployed backtest carries over event state that was driven by the *previous* period's holding_days, whereas the optimizer always simulates history entirely with the *candidate* holding_days. If the selected holding_days changes across retrain periods, the state at the transition point diverges between optimizer and deployment. In practice the Sharpe smoother (`smoothing_window=3`) dampens single-period swings in the selected holding_days, reducing the frequency and magnitude of this divergence.

---

## 2. Multiple Comparisons (All Models)

**Files:** `pysrc/run_event_study.py`, `pysrc/run_crosssectional_ranking.py`, `pysrc/run_panel_regression.py`, `pysrc/run_panel_logistic_regression.py`

The full sweep covers approximately:

| Model | Configurations |
|-------|---------------|
| Event study (theme-level) | ~2,884 |
| Event study (subnarrative) | ~720 |
| Cross-sectional ranking | ~288 |
| Panel regression | ~108 |
| Panel logistic regression | ~108 |

With this many configurations, some will appear profitable by chance even if the underlying signal is zero. No Bonferroni or Benjamini-Hochberg-Yekutieli (BHY) correction for multiple comparisons is applied.

**Implication:** Sharpe ratios and performance metrics reported across the full sweep should be interpreted with caution. The paper focuses on the highest-performing configurations (e.g., top 10 by Sharpe), which are subject to selection bias. The out-of-sample walk-forward structure partially mitigates this, but does not eliminate multiple-comparisons risk when selecting among hundreds of configurations after the fact. Any production deployment of a selected strategy should be validated on a completely held-out period not used for selection.

---
*Last updated: 2026-05-03*
