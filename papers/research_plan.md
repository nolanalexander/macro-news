
## Overview
Follow the conventions of CLAUDE.md and read this document carefully twice. Make sure to be extremely carefully to avoid any sources of lookahead bias in our modeling approaches. Our primary goal is to build strategies that have the highest Sharpe ratio. All Sharpe ratios should be annualized. When calculating performance metrics, only look at the out-of-sample performance. Make sure all results are stored and nicely organized in data/processed.

We want to perform all of the following analyses independently for each of asset class (bond and equity futures) on each region (Americas, Europe, and APAC) (6 total).

## Data
    - Predictor Data (GDELT)
        - Data is snapped at the close for every market within a group, so this is assumed to avoid lookahead.
        - In data/preprocessed/gdelt/snapped/, we will test for each of two files
            - gdelt_agg_them_weighted_* is the sentiment and volume overall total across themes
            - gdelt_weighted_* is the sentiment and volume for each theme
                - For some models, themes will be tested separately, and for some like panel regression, themes will be tested together.
        - Features: there are two features we will be testing with 5 variants for each (10 total)
            - Feature 1: polarity = positive_sentiment * positive_volume + negative_sentiment * negative_volume
            - Feature 2: volume_chg = daily percentage change of total volume (sum of positive, neutral, and negative volume)
            - Variant 1: polarity and volume_chg
            - Variant 2: each of polarity and volume_chg divided by 63d volatility within country and theme
            - Variant 3: each of polarity and volume_chg divided by 252d volatility within country and theme
            - Variant 4: each of polarity and volume_chg standardized 63d, i.e. subtracted by 63d mean and divided by 63d volatility within country and theme
            - Variant 5: each of polarity and volume_chg standardized 252d, i.e. subtracted by 252d mean and divided by 252d volatility within country and theme
    - Predictand/Trading Data
        - In data/preprocessed/trading
            - Each of the equity_fut_returns_* and bond_fut_returns_*, which are the daily percentage returns for each security associated with a country

## Results Storage
    - Save results to data/processed
    - You can use hierarchical structures as you see fit like data/processed/{model_type}/{asset_class}_{region}/

## Theme Selection
    - We need to determine what subnarratives (which we will later refer to as themes) make intuitive sense to test given that we are trying to predict equities and bonds. Use your own judgement, and then I will review. Look through the subnarratives in data/raw/theme_groupings.csv, and create two csv files in data/raw/ of which subnarratives you would think should include and which ones you think we should not include. We will use the list of ones to include to subset our data to determine which we will test. From here on, we will refer to the subnarratives we selected as the themes.
    - We want to test all themes that we have reduce to in the file gdelt_processed_data_weighted.csv as well as the aggregate across themes, which is gdelt_processed_data_agg_theme_weighted.csv.
    - Create the includion/exclusion list first and the pause for my review

## Models to Test
    - ### Overview
        - We will test 3 classes of models: event studies, long-short cross-sectional ranking, panel regression
        - Assume a transaction cost of 3 basis points per trade (6bps round trip)
        - Use 3 years of data (252d/yr) as burn-in and start training with that as the minimum sample size.
    - ### Event Study
        - This model takes a position at the close of the day that an event is triggered, and then continues to hold for a certain number of days. That number of days is a parameter called holding_days. Use the is_holiday files in data/raw/holiday for holidays. Whenever there is a holding, holding for additional days so that those holiday days do not count towards the holding_days. There is an event_study.py that has some of this code implemented that you can use, but make sure to verify it for correctness.
        - Signal
            - There are 2 types of signals to test for each of the 2 features (standardized versions of polarity and volume_chg which are effectively z-scores for each of standarized with 63d and standardized with 252d):
                - (1) If the z-score is greater than positive 1 or (2) if the z-score is greater than positive 2. Don't test negative z-score as that does not make sense with the hypothesis of news spikes.
                - We need to test every subnarrative, and the overall aggregate.
                - Once an event has been triggered, it cannot be re-triggered until after the holding days is over and the positions have been sold. This ensures that a spike in Z-score for multiple days in a row from an elevated level from a certain event do not cause that event to re-trigger.
            -  The signal computed separately per (theme, country) combination, meaning each theme triggers events independently for each country.
        - Training
            - To estimate the holding_days parameter, look at the historical data and find the holding_days that would maximize the backtested Sharpe ratio with 0 risk-free rate and subtracting the numerator with the transaction cost from both directions for the buying and selling. This parameter should be estimate and stored every 63 days and applied for the next forward period in time. The training data should be updated with an expanding window. The parameters should be stored. The holding_days should be the same value across all countries within an asset class and region.
            - Search for holding_days of 1 to 15 days. Store the holding_days over time as a csv file.
        - Positioning
            - There are 4 variants of positioning to test. These determine what direction to go when there is an event trigger.
                - Long: buy and hold
                - Short: sell short and hold
                - Momentum: if on the day of the event, the security had positive return, go long and hold, otherwise if it had negative return go short and hold
                - Reversion: if on the day of the event, the security had positive return, go short and hold, otherwise if it had negative return go long and hold
            - Position size should be scaled by 63d volatility so that more volatile securities equal weighting as less volatile securities.

    - ### Long-Short Cross-sectional Ranking
        - This model is risk-neutral (meaning sum(long_weight × vol) = sum(short_weight × vol)) and takes an equal number of long positions as short positions, and positions are volatility-weighted to ensure that in terms of volatility, the net risk is 0. Use 63d volatility. This model takes a feature and ranks all securities by that feature. Then, it applies lienar interpolation weights giving the security that had the highest ranking either the highest or lowest weight, and the lowest ranking either the lowest or highest weight (opposite of what the highest ranking has). The only parameter is the direction of ranking called is_long_highest_ranking (binary variable of whether the security that was ranked highest have the highest or lowest weight).
        - Signal
            - Each of the themes we have reduce to (in gdelt_processed_data_weighted.csv) as well as the aggregate across themes (in gdelt_processed_data_agg_theme_weighted.csv)
            - Each of polarity and volume_chg (divided by 63d volatility, divided by 252d volatility, standardized with 63d mean and volatility, standardized with 252d mean and volatility) 
        - Training
            - Use the first 3 years of data to train the variable is_long_highest_ranking based on the sign of the Sharpe of the backtest for those three years as we want a positive Sharpe. Train this parameter only once and then have it fixed.
        - Positioning
            - The direction is determined by the is_long_highest_ranking. We use a linear interpolation that is volatility weighted so the portfolio is risk-neutral in terms of volatility. Scale by 63d volatility.
            - For linear interpolation weights, this is based on rank position. E.g., if there are N securities, rank 1 gets weight +1, rank N gets weight -1, with linear interpolation in between, then volatility-scaled

    - ### Panel Regression with Regularization
        - The panel is the country over time, and the features are the themes with one of either polarity or volume_chg. There are 2 types of panel regressions (fixed effects and random effects) and and 4 regularization approaches (LASSO, Relaxed LASSO, Elastic Net, SCAD). You can decide what are the best packages to use, but try to use more standard packages. Record the non-zero beta coeffients used for each retraining so we can analyze what features were more commonly chosen.
        - Signal
            - We want to run these regression on two datasets (polarity for each theme we narrowed down to and volume_chg for each theme we narrowed down to). 
            - Look at each of (1) polarity and volume_chg, (2) polarity and volume_chg each divided by their respective 63d volatilities, (3) polarity and volume_chg each standardized by demeaning by 63d mean and divided by their respective 63d volatilities. This is 6 different datasets total to look at.
        - Training
            - Use standard state-of-the-art methods to estimate coeffients and hyperparameters like rolling window time-series cross-validation. Record these values.
            - Retrain every 63 days 
        - Positioning
            - Position size should be scaled by 63d volatility so that more volatile securities equal weighting as less volatile securities. This strategy should create portfolios that are risk neutral with long and short positions for each day.
            - Position sizing should be to go long/short the top/bottom quartile of predicted returns or whatever partition could make sense to look at based on the number of available securities. We want the rule to be relatively general across the asset class and region datasets we are looking at however. If there are not enough positive or negative predictions, then put on only trades to be symmetric or no trades at all.

    - ### Order of Implementation
        Proceeed in the following order:
        1. Theme selection (create include/exclude CSVs)
        2. Event Study model
        3. Long-Short Cross-sectional Ranking model
        4. Panel Regression with Regularization model