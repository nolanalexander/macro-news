# Snap Times CSV Documentation

## Overview

The snap times CSV file (`snap_times.csv`) contains the minimum UTC market open time for each combination of asset type (bond/equity) and region (Americas/Europe/APAC). This represents the earliest time at which all markets in that region/asset combination are open for trading.

## File Location

`data/preprocessed/trading/snap_times.csv`

## Generation

Created by the `create_snap_times()` function in `pysrc/process_asset_data.py`, which:
1. Reads reference data for bond and equity futures
2. Applies exclusion lists (Mexico and Norway for equities)
3. Groups by asset type and region
4. Calculates the minimum `underlying_market_open_utc` for each group

## File Structure

| Column | Type | Description |
|--------|------|-------------|
| asset_type | string | Type of asset: "bond" or "equity" |
| region | string | Geographic region: "Americas", "Europe", or "APAC" |
| snap_time_utc | string | Minimum UTC market open time in format "HH:MM:SS AM/PM" |

## Current Snap Times

### Bond Futures

| Region | Snap Time UTC | Countries Included |
|--------|---------------|-------------------|
| Americas | 01:00:00 PM | United States, Canada (2 countries) |
| Europe | 07:00:00 AM | Germany, France, Italy, UK (4 countries) |
| APAC | 12:00:00 AM | Australia, Japan, Korea (3 countries) |

**Americas Bond Explanation:**
- United States: 1:00 PM UTC
- Canada: 1:00 PM UTC
- **Minimum: 1:00 PM UTC** (both open at same time)

**Europe Bond Explanation:**
- Germany: 7:00 AM UTC
- France: 7:00 AM UTC
- Italy: 7:00 AM UTC
- UK: 8:00 AM UTC
- **Minimum: 7:00 AM UTC** (Germany, France, Italy open earliest)

**APAC Bond Explanation:**
- Australia: 12:00 AM UTC (midnight)
- Japan: 12:00 AM UTC (midnight)
- Korea: 12:00 AM UTC (midnight)
- **Minimum: 12:00 AM UTC** (all open at same time)

### Equity Futures

| Region | Snap Time UTC | Countries Included |
|--------|---------------|-------------------|
| Americas | 01:00:00 PM | Brazil, United States, Canada (3 countries) |
| Europe | 07:00:00 AM | Turkey, France, Netherlands, Germany, Spain, Poland, Sweden, Switzerland, Italy, EU, United Kingdom (11 countries) |
| APAC | 12:00:00 AM | Hong Kong, Malaysia, South Korea, Japan, Singapore, Taiwan, Australia, China, South Africa, Thailand, India (11 countries) |

**Americas Equity Explanation:**
- Brazil: 1:00 PM UTC
- United States: 2:30 PM UTC
- Canada: 2:30 PM UTC
- **Minimum: 1:00 PM UTC** (Brazil opens earliest)
- Note: Mexico (2:30 PM UTC) excluded from calculation

**Europe Equity Explanation:**
- Turkey: 7:00 AM UTC (earliest)
- Most others: 8:00 AM UTC
- **Minimum: 7:00 AM UTC** (Turkey opens earliest)
- Note: Norway excluded from calculation

**APAC Equity Explanation:**
- Australia, Japan, South Korea: 12:00 AM UTC (midnight)
- Others: Various later times (1:00 AM - 4:00 AM UTC)
- **Minimum: 12:00 AM UTC** (Australia, Japan, South Korea open earliest)

## Use Cases

1. **Data Snapshots**: Determine when to take daily snapshots of market data for each region
2. **Trading Strategy Timing**: Know the earliest time to execute strategies that require all regional markets to be open
3. **Backtesting**: Set appropriate timing constraints for historical strategy evaluation
4. **Risk Management**: Understand when full regional market data becomes available

## Exclusions

The following countries are excluded from calculations:
- **Equity Futures**: Mexico, Norway
- **Bond Futures**: None

Exclusions are applied before calculating minimum snap times.

## Reference Data Source

Snap times are derived from:
- `data/raw/trading/bond_fut_refdata.csv`
- `data/raw/trading/equity_fut_refdata.csv`

These files contain the `underlying_market_open_utc` column which specifies when each market's underlying instrument begins trading in UTC.

## Regeneration

To regenerate the snap times CSV, run:

```bash
uv run python pysrc/process_asset_data.py
```

This will process all returns data and regenerate the snap times file based on current reference data and exclusion lists.

---

## GDELT Snapping: Per-Country vs. Regional — Design Choice

The project uses **two distinct GDELT datasets** that differ in how sentiment is snapped to market times:

| Dataset | PARAMS.yaml key | Used by |
|---------|----------------|---------|
| `snapped_per_country` | `gdelt_snapped_per_country_subdir` | Event study |
| `snapped` (regional snap) | `gdelt_snapped_subdir` | Cross-sectional ranking, Panel regression, Logistic regression |

### Why two datasets?

**Event study** — processes each country's signal independently. An extreme sentiment event in Germany triggers a position only in Germany; there is no need for all countries to have their GDELT data snapped at the same UTC time. Using each country's own underlying market close time maximises signal timeliness.

**Cross-sectional ranking and panel models** — compare features across all countries simultaneously (via cross-sectional rank or panel regression). For a fair cross-sectional comparison, every country's sentiment must reflect an information set that was simultaneously available at the time of position formation. Using a single regional snap time (the minimum underlying close across all countries in the region) ensures no country contributes news that arrived after another country's market closed.

This is an intentional design choice, not a bug. See `latex/macro_news/main.tex` Section 3.1 for the full explanation.

---
*Last updated: 2026-05-03*
