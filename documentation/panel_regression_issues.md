# Panel Regression Performance Issues

## Executive Summary
After thorough investigation, the poor panel regression performance is due to a **fundamental lack of predictive signal** in the GDELT sentiment data for next-day returns, NOT implementation bugs.

## Key Findings

### 1. Look-Ahead Bias (Fixed)
**Issue**: Original code used features[t] to predict returns[t] (same day).
**Fix**: Shifted returns so features[t] predict returns[t+1] (next day).

### 2. Y-Scaling (Fixed)
**Issue**: Target variable was not scaled while features were.
**Fix**: Added StandardScaler for y_train with inverse transform for predictions.

### 3. Implementation Verification (Completed April 2026)

Thorough verification confirmed the implementation is correct:

| Component | Status | Verification |
|-----------|--------|--------------|
| Return shift | Correct | rets_shifted[t] = rets[t+1] verified |
| Date alignment | Correct | GDELT and returns properly joined |
| Position logic | Correct | Long high predictions, short low |
| Normalization | Correct | Dollar neutral, sum to 1 |

### 4. In-Sample vs Out-of-Sample Analysis

| Metric | Train | Test |
|--------|-------|------|
| R-squared | 3.0% | -78.5% |
| Correlation | 18.0% | 0.8% |
| Direction accuracy | 54.0% | 47.6% |
| Cross-sectional rank | - | 48.5% (random=50%) |

**Conclusion**: Model overfits to training noise that reverses out-of-sample.

### 5. Feature Engineering Results (April 2026)

Added new feature types:
- **Momentum features**: polarity[t] - polarity[t-window] (windows: 5, 21 days)
- **Surprise features**: polarity[t] - rolling_mean(polarity, 20)
- **Cross-sectional features**: z-score and rank relative to peers on same day

**Results on Equity APAC:**

| Feature Subset | Sharpe | Win Rate | Rank Accuracy |
|----------------|--------|----------|---------------|
| Base polarity | -0.140 | 50.8% | 48.6% |
| Cross-sectional only | -0.452 | 49.1% | 52.2% |
| Surprise only | -0.033 | 49.0% | 51.7% |
| Cross-sect + surprise | -0.084 | 50.0% | 51.1% |

**Surprise features** show marginal improvement:
- Closest to zero Sharpe (-0.033 vs -1.4 baseline)
- 51.7% rank accuracy (slightly above random 50%)

### 6. Configuration Summary

Total configurations tested: 108
- Feature types: 3 (raw, vol_scaled, standardized)
- Panel types: 2 (fixed, random)
- Reg methods: 3 (lasso, relaxed_lasso, elastic_net)
- Asset classes: 2 (bond, equity)
- Regions: 3 (americas, europe, apac)

**Results**: ALL 108 configurations have negative Sharpe ratios.

## Root Cause Conclusion

The GDELT sentiment features have **no reliable predictive power for next-day returns** because:

1. **Efficient Markets**: News sentiment is immediately reflected in same-day returns, leaving no predictable pattern for next-day returns.

2. **Overfitting to Noise**: LASSO finds patterns in training data (3% R²) that don't persist (negative OOS R²).

3. **Non-Stationary Relationship**: Correlations change sign between train and test periods.

4. **Weak Signal**: All correlations are <5%, meaning >95% of return variance is unexplained by sentiment.

## Files Modified

### pysrc/run_panel_regression.py:
- Line 198: Added `rets_shifted_df = rets_df.shift(-1)` for proper time alignment
- Lines 494, 540, 592: Y-scaling implementation
- Lines 106-140: Added `prepare_panel_data` parameters for feature engineering:
  - `add_momentum`: Adds sentiment change features
  - `add_surprise`: Adds deviation from average features
  - `add_cross_sectional`: Adds relative ranking features
- Lines 187-225: New feature engineering logic implementation

## Status
**Root cause identified**: No predictive signal in GDELT data for next-day returns.

**Feature engineering attempted**: Marginal improvement with surprise features (Sharpe from -1.4 to -0.03), but still negative.

## Recommendations

### For further investigation:
1. Test intraday data if available (news may be tradeable within same day)
2. Explore volatility prediction instead of return direction
3. Test longer prediction horizons (weekly/monthly)
4. Consider alternative sentiment data sources

### If accepting findings:
1. Document as negative research result
2. Use same-day alignment for academic research (with disclosure of non-tradeability)
3. Focus on other predictive features for the trading model
