# Event Study Signal Design

## Signal Logic

### Hypothesis
Negative macro news events (bad news) precede market movements. We detect these events through:
1. **Negative polarity** - Sentiment drops (negative sentiment volume exceeds positive)
2. **Negative volume spikes** - Increase in negative news volume

### Feature Definitions

| Feature | Description | Trigger Direction |
|---------|-------------|-------------------|
| `polarity` | sentiment × volume (pos + neg) | Negative z-score (bad news) for unidirectional; both directions for bidirectional |
| `volume_chg` | % change in total news volume | Positive z-score (volume spike) |
| `neg_volume_chg` | % change in negative news volume only | Positive z-score (negative news spike) |
| `pos_volume_chg` | % change in positive news volume only | Positive z-score (positive news spike) |
| `polarity_and_volume_chg` | Combined polarity and volume signal | See below |

### Z-Score Standardization
All features are standardized using rolling z-scores:
- `window63`: 63-day (quarterly) rolling mean/std
- `window252`: 252-day (annual) rolling mean/std

### Event Triggering

**Single Features (Unidirectional):**
- Polarity: Event triggers when `polarity_z < -threshold` (implemented as `-polarity_z > threshold`)
- Volume features: Event triggers when `z > threshold`

**Single Features (Bidirectional - polarity only):**
- Event triggers when `|polarity_z| > threshold`
- Position direction determined by sign of z-score

**Combination Signal (polarity_and_volume_chg):**

*Unidirectional (long, short, momentum, reversion):*
- Requires BOTH conditions simultaneously:
  - Polarity z-score < -threshold (negative sentiment)
  - Negative volume change z-score > threshold (spike in negative news)
- Implemented as: `min(-polarity_z, neg_volume_chg_z) > threshold`

*Bidirectional (long_short, short_long):*
- Positive direction (good news): `min(polarity_z, pos_volume_chg_z) > threshold`
- Negative direction (bad news): `min(-polarity_z, neg_volume_chg_z) > threshold`
- Uses whichever signal is stronger, with sign indicating direction

### Strategies

| Strategy | Position Logic | Applies To |
|----------|----------------|------------|
| `long` | Go long when event triggers | All features |
| `short` | Go short when event triggers | All features |
| `momentum` | Go long if prior return positive, short if negative | All features |
| `reversion` | Go short if prior return positive, long if negative | All features |
| `long_short` | Go long on positive z, short on negative z | polarity, polarity_and_volume_chg only |
| `short_long` | Go short on positive z, long on negative z | polarity, polarity_and_volume_chg only |

## Configuration Naming

Format: `{feature}_{window}_zthresh{threshold}_{strategy}`

Examples:
- `polarity_window63_zthresh2_long` - Go long on 2σ negative polarity (63-day)
- `polarity_window252_zthresh2_long_short` - Long on +2σ, short on -2σ polarity (252-day)
- `neg_volume_chg_window252_zthresh1_short` - Go short on 1σ negative volume spike (252-day)
- `polarity_and_volume_chg_window63_zthresh2_momentum` - Momentum on combined signal (2σ threshold)
- `polarity_and_volume_chg_window63_zthresh2_long_short` - Bidirectional combined signal

## Rationale for Signal Design

### Why Negative Polarity Triggers
- Most market-moving news is negative (crises, policy changes, economic shocks)
- Negative news tends to have larger, faster market impact than positive news
- Triggering on negative polarity captures "bad news" events

### Why Positive Volume Change Triggers
- Volume spikes indicate increased market attention
- High negative volume = many articles about negative topics
- Volume change captures "sudden increase in coverage"

### Why Combination Signal (polarity_and_volume_chg)
- Reduces false positives from either signal alone
- Requires both sentiment AND volume confirmation
- Should produce higher conviction signals with fewer trades

### Why Bidirectional Strategies (long_short, short_long)
- Captures both positive and negative sentiment extremes
- `long_short`: Trade in direction of sentiment (long good news, short bad news)
- `short_long`: Trade against sentiment (contrarian approach)
- Only applicable to polarity-based features (not volume-only features)

## Holding Period Optimization

- Holding periods are optimized per configuration using 3-year rolling windows
- Re-optimized every 63 trading days
- Search range: 1-15 days
- Objective: Maximize Sharpe ratio on training period
