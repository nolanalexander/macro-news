import pandas as pd
import numpy as np
import logging
import os
import time
import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
import itertools
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.exceptions import ConvergenceWarning

import helpers as hlp
import portfolio_metrics as pm
from run_panel_regression import SIGNAL_FEATURE_COMBOS, prepare_panel_data

warnings.filterwarnings('ignore', category=RuntimeWarning)

DEFAULT_N_CORES = 4
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn.linear_model._logistic')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.linear_model._logistic')
# ConvergenceWarning is a UserWarning subclass; the module-level UserWarning
# filter above would silence it. We surface it via _fit_with_convergence_log
# which captures and logs at WARNING level so genuine non-convergence is
# visible in the log file.


def _fit_with_convergence_log(model, X, y, context: str = '') -> None:
    """Fit ``model`` on (X, y), capturing any ConvergenceWarning and logging it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', category=ConvergenceWarning)
        model.fit(X, y)
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                logging.warning(f"ConvergenceWarning ({context}): {w.message}")


def load_theme_to_subnarrative_mapping(params: dict) -> pd.DataFrame:
    """
    Load theme to subnarrative mapping from theme_groupings.csv.

    Args:
        params: Parameters dictionary from PARAMS.yaml

    Returns:
        DataFrame with Theme to Subnarrative mapping
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    raw_dir = params['data_raw_dir']
    gdelt_subdir = params['gdelt_subdir']

    theme_groupings_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'theme_groupings.csv')
    theme_groupings_df = pd.read_csv(theme_groupings_path)

    return theme_groupings_df


def load_subnarratives_to_include(params: dict) -> List[str]:
    """
    Load list of subnarratives to include from themes_to_include.csv.

    Args:
        params: Parameters dictionary from PARAMS.yaml

    Returns:
        List of subnarrative names to include
    """
    base_dir = params['base_dir']
    data_dir = params['data_dir']
    raw_dir = params['data_raw_dir']
    gdelt_subdir = params['gdelt_subdir']

    subnarratives_path = os.path.join(base_dir, data_dir, raw_dir, gdelt_subdir, 'themes_to_include.csv')
    subnarratives_df = pd.read_csv(subnarratives_path)

    return subnarratives_df['Subnarrative'].tolist()


def compute_rolling_volatility(rets_df: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """
    Compute rolling volatility for each country.

    Returns are NaN on holiday/missing days; the relaxed min_periods skips
    those rather than treating them as zero-variance observations (which
    would dampen vol estimates and bias inverse-vol weighting toward
    holiday-prone assets).

    Args:
        rets_df: Returns DataFrame with date index and country columns
        window: Rolling window for volatility calculation

    Returns:
        DataFrame with rolling volatility for each country
    """
    min_periods = max(window // 2, 20)
    # .shift(1): vol used at panel-date t depends only on rets through t-1, so
    # late-closing countries whose rets[t] is not yet observed at the regional
    # snap time do not introduce subtle lookahead. Daily (non-annualized) vol is
    # used to match the convention in run_panel_regression; positions are
    # normalized to unit gross exposure so the annualization factor cancels.
    vol_df = rets_df.rolling(window=window, min_periods=min_periods).std().shift(1)
    return vol_df


def apply_mundlak(panel_df: pd.DataFrame, X_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply the Mundlak (1978) device to control for country-level heterogeneity.

    Augments X with entity (country) means as additional covariates. The
    within-transformation used for linear fixed effects is not a consistent
    estimator for logistic regression (the incidental-parameters problem), and
    GLS quasi-demeaning has no theoretical basis under a non-linear link. The
    Mundlak device sidesteps both: with unrestricted entity-mean coefficients
    it is asymptotically equivalent to a conditional fixed-effects logit for
    the within coefficient on x_it, while remaining a pooled logit fit.

    IMPORTANT: ``panel_df`` must already have the last training date excluded
    by the caller (the Direction at that date is sign(first OOS return) and
    would leak future information into the entity-mean covariates). The
    backtest enforces this; mirror the same exclusion in any new caller.

    Args:
        panel_df: Panel DataFrame with multi-index (date, country)
        X_cols: Feature column names

    Returns:
        Tuple of (X augmented with entity means, original y Series)
    """
    panel_df = panel_df.copy()

    entity_means = panel_df.groupby('Country')[X_cols].transform('mean')
    mean_df = entity_means.rename(columns={c: f'{c}_cmean' for c in X_cols})
    X_augmented = pd.concat([panel_df[X_cols], mean_df], axis=1)
    y = panel_df['Direction']

    return X_augmented, y


def time_series_cv_regularization(train_data: pd.DataFrame, X_cols: List[str],
                                   panel_type: str, reg_method: str,
                                   C_values: List[float] = None,
                                   l1_ratios: List[float] = None,
                                   n_splits: int = 5,
                                   forecast_horizon: int = 1) -> Tuple[float, float]:
    """
    Select optimal regularization strength (and l1_ratio for elastic_net) using
    time-series cross-validation.

    Splits by date to properly handle panel data structure, ensuring all observations
    for a given date are either in train or validation, never split across them.
    Panel effects and scaling are recomputed for each fold to avoid data leakage.

    Args:
        train_data: Training DataFrame with multi-index (date, country), features, and Direction
        X_cols: Feature column names
        panel_type: 'mundlak' (entity-mean augmentation) or anything else (pooled).
                    See apply_mundlak for why FE/RE are not separate options here.
        reg_method: 'lasso', 'elastic_net', or 'relaxed_lasso' (relaxed_lasso is mapped
            to 'lasso' by the caller before being passed here).
        C_values: List of C values to try (inverse of regularization strength)
        l1_ratios: List of l1_ratio values to try (elastic_net only; ignored otherwise).
            Defaults to [0.1, 0.3, 0.5, 0.7, 0.9].
        n_splits: Number of CV splits

    Returns:
        Tuple of (optimal C, optimal l1_ratio). l1_ratio is 1.0 for lasso (unused by
        the caller-remapped lasso solver but returned so the caller has a uniform interface).
    """
    if C_values is None:
        # Trimmed C grid: drops C=0.001 (strongest shrinkage) which CV kept
        # picking on weak-signal configs and collapsed all coefficients to
        # zero -> constant 0.5 probability -> no trades.
        C_values = [0.01, 0.1, 1.0, 10.0]
    if l1_ratios is None:
        l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]

    # Only elastic_net uses l1_ratio; for lasso collapse the l1_ratio dimension
    # to a single fixed value (1.0 = pure L1).
    if reg_method == 'lasso':
        l1_ratios_effective = [1.0]
    else:
        l1_ratios_effective = l1_ratios

    dates = train_data.index.get_level_values(0).values
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)

    # Always train on at least n_initial_train_folds folds before evaluating
    # the first validation fold. Mirrors the linear-panel CV setup.
    n_initial_train_folds = 3
    total_folds = n_initial_train_folds + n_splits
    if n_dates < total_folds:
        logging.warning(f"Not enough unique dates ({n_dates}) for {n_splits} CV splits "
                        f"with {n_initial_train_folds}-fold initial training, using C=0.1")
        return 0.1, (0.5 if reg_method != 'lasso' else 1.0)

    best_C = C_values[0]
    best_l1_ratio = l1_ratios_effective[0]
    best_score = -np.inf

    for l1_ratio in l1_ratios_effective:
     for C in C_values:
        # Pool validation predictions across folds and score on the pooled
        # vector. Per-fold mean log-loss is dominated by small folds; pooling
        # gives a lower-variance estimate of the C's expected calibration.
        pooled_y = []
        pooled_proba = []

        fold_size = n_dates // total_folds

        for i in range(n_splits):
            train_end_date_idx = (n_initial_train_folds + i) * fold_size
            val_end_date_idx = min(train_end_date_idx + fold_size, n_dates)

            # Exclude the last forecast_horizon training dates: each Direction[t]
            # is sign(sum(rets[t+1..t+H])), which partially overlaps the val
            # period. For H=1 this drops one date (the original behavior).
            train_dates_set = set(unique_dates[:max(1, train_end_date_idx - forecast_horizon)])
            val_dates_set = set(unique_dates[train_end_date_idx:val_end_date_idx])

            train_mask = np.array([d in train_dates_set for d in dates])
            val_mask = np.array([d in val_dates_set for d in dates])

            cv_train_data = train_data.iloc[train_mask]
            cv_val_data = train_data.iloc[val_mask]

            if len(cv_train_data) == 0 or len(cv_val_data) == 0:
                continue

            y_train_cv = cv_train_data['Direction'].values
            y_val_cv = cv_val_data['Direction'].values

            valid_train = ~np.isnan(y_train_cv)
            valid_val = ~np.isnan(y_val_cv)

            if valid_train.sum() < 50 or valid_val.sum() < 10:
                continue

            if len(np.unique(y_train_cv[valid_train])) < 2:
                continue

            cv_train_valid = cv_train_data.iloc[valid_train]
            cv_val_valid = cv_val_data.iloc[valid_val]

            if panel_type == 'mundlak':
                # Mundlak device: augment X with entity (country) means.
                # See apply_mundlak docstring for why nonlinear (logistic)
                # panel models cannot use within-transformation FE or
                # Swamy-Arora RE quasi-demeaning.
                country_means = cv_train_valid.groupby('Country')[X_cols].mean()
                overall_mean = cv_train_valid[X_cols].mean()
                train_entity_means = cv_train_valid.groupby('Country')[X_cols].transform('mean')
                X_train_aug = np.concatenate([
                    cv_train_valid[X_cols].values.astype(float),
                    train_entity_means.values.astype(float)
                ], axis=1)
                X_train_cv, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_train_aug)

                val_countries = cv_val_valid.index.get_level_values('Country')
                val_entity_means = np.full((len(cv_val_valid), len(X_cols)), np.nan)
                for idx, country in enumerate(val_countries):
                    if country in country_means.index:
                        val_entity_means[idx] = country_means.loc[country].values
                    else:
                        val_entity_means[idx] = overall_mean.values
                X_val_aug = np.concatenate([
                    cv_val_valid[X_cols].values.astype(float),
                    val_entity_means
                ], axis=1)
                X_val_cv = hlp.transform_standardize_nan_aware(X_val_aug, col_means, col_stds)

            else:
                X_train_cv, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(
                    cv_train_valid[X_cols].values.astype(float))
                X_val_cv = hlp.transform_standardize_nan_aware(
                    cv_val_valid[X_cols].values.astype(float), col_means, col_stds)

            X_train_cv = np.nan_to_num(X_train_cv, nan=0.0, posinf=0.0, neginf=0.0)
            X_val_cv = np.nan_to_num(X_val_cv, nan=0.0, posinf=0.0, neginf=0.0)

            y_train_cv = y_train_cv[valid_train]
            y_val_cv = y_val_cv[valid_val]

            model = LogisticRegression(
                penalty='elasticnet',
                C=C,
                solver='saga',
                l1_ratio=l1_ratio,
                max_iter=2000,
                random_state=0
            )

            try:
                _fit_with_convergence_log(model, X_train_cv, y_train_cv, f"cv|C={C}")
                y_pred_proba = model.predict_proba(X_val_cv)[:, 1]
                pooled_y.append(y_val_cv)
                pooled_proba.append(y_pred_proba)
            except Exception as e:
                logging.warning(f"CV fold fit failed at C={C}: {e}")

        if pooled_y:
            y_concat = np.concatenate(pooled_y)
            p_concat = np.concatenate(pooled_proba)
            # Negative log-loss: proper scoring rule rewarding calibration as
            # well as ranking. Position size = (proba - 0.5), so deployed
            # strategy is sensitive to calibration not just rank.
            if len(np.unique(y_concat)) > 1:
                score = -log_loss(y_concat, p_concat, labels=[0.0, 1.0])
            else:
                score = -np.log(2)
            if score > best_score:
                best_score = score
                best_C = C
                best_l1_ratio = l1_ratio

    if reg_method != 'lasso':
        logging.info(f"CV selected C={best_C:.4f}, l1_ratio={best_l1_ratio:.2f}, "
                     f"best neg-log-loss={best_score:.4f}")
    else:
        logging.info(f"CV selected C={best_C:.4f}, best neg-log-loss={best_score:.4f}")

    return best_C, best_l1_ratio


def run_logistic_regression_backtest(panel_df: pd.DataFrame, X_cols: List[str],
                                      vol_df: pd.DataFrame,
                                      panel_type: str, reg_method: str,
                                      burn_in_days: int = 1260,
                                      retrain_freq: int = 63,
                                      vol_window: int = 63,
                                      transaction_cost_bps: float = 3.0,
                                      is_holiday_df: pd.DataFrame = None,
                                      rebalance_frequency: int = 5,
                                      returns_calendar: pd.DatetimeIndex = None,
                                      rets_df: pd.DataFrame = None,
                                      forecast_horizon: int = 1) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Run logistic regression backtest with rolling retraining and volatility-weighted positions.

    Args:
        panel_df: Panel DataFrame with features, Return, and Direction
        X_cols: Feature column names
        vol_df: Volatility DataFrame for position sizing
        panel_type: 'mundlak' (entity-mean augmentation) or anything else (pooled).
                    See apply_mundlak for why FE/RE are not separate options here.
        reg_method: 'lasso', 'elastic_net', or 'relaxed_lasso'
        burn_in_days: Minimum training period
        retrain_freq: Days between retraining
        vol_window: Window for volatility scaling
        transaction_cost_bps: Transaction cost in basis points
        is_holiday_df: Optional holiday indicator DataFrame.
        rebalance_frequency: Rebalance every N days (default 5 = weekly, matching
            run_panel_regression_backtest so TC/Sharpe comparisons are fair).
        rets_df: Original (unshifted) returns DataFrame for full-calendar P&L.
            When provided, positions are expanded to all trading days in
            returns_calendar (forward-filling across GDELT-gap days) so that
            held positions earn returns on every calendar day.

    Returns:
        Tuple of (portfolio returns, metrics history DataFrame)
    """
    logging.info(f"Running logistic regression: panel_type={panel_type}, method={reg_method}")

    all_dates = panel_df.index.get_level_values(0).unique().sort_values()
    countries = panel_df.index.get_level_values(1).unique()

    metrics_history_list = []
    all_positions_list = []

    # Both last_positions_ser and test_date_local_idx persist across retrain
    # boundaries. Persisting last_positions_ser avoids a spurious TC on the
    # first day of a new period. Persisting test_date_local_idx keeps the
    # rebalance cadence continuous across retrain boundaries.
    last_positions_ser = pd.Series(0.0, index=countries)
    test_date_local_idx = 0

    train_end_idx = burn_in_days

    while train_end_idx < len(all_dates):
        train_end_date = all_dates[train_end_idx - 1]

        if train_end_idx + retrain_freq < len(all_dates):
            test_end_idx = train_end_idx + retrain_freq
        else:
            test_end_idx = len(all_dates)

        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[test_end_idx - 1]

        # Rolling 5-year training window: use the last burn_in_days dates.
        # Exclude the last forecast_horizon training dates: at each of those
        # dates, Direction[t] = sign(sum(rets[t+1..t+H])) uses future returns
        # that partially overlap the out-of-sample period. For H=1 this drops
        # the single last training date, matching the original behavior.
        train_start_idx = max(0, train_end_idx - forecast_horizon - burn_in_days)
        train_dates = all_dates[train_start_idx:max(0, train_end_idx - forecast_horizon)]
        train_data = panel_df.loc[panel_df.index.get_level_values(0).isin(train_dates)]

        X_train = train_data[X_cols].values.astype(float)
        y_train = train_data['Direction'].values

        valid_mask = ~np.isnan(y_train)
        X_train = X_train[valid_mask]
        y_train = y_train[valid_mask]

        if len(X_train) < 100 or len(np.unique(y_train)) < 2:
            logging.warning(f"Insufficient training data at {train_end_date}")
            train_end_idx = test_end_idx
            continue

        country_means_X = None
        col_means = None
        col_stds = None

        train_data_valid = train_data.iloc[valid_mask]

        if panel_type == 'mundlak':
            country_means_X = train_data_valid.groupby('Country')[X_cols].mean()
            X_aug, y_aug = apply_mundlak(train_data_valid, X_cols)
            X_train_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_aug.values)
            y_train = y_aug.values
        else:
            X_train_scaled, col_means, col_stds = hlp.fit_transform_standardize_nan_aware(X_train)
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        if len(X_train_scaled) < 50 or len(np.unique(y_train)) < 2:
            train_end_idx = test_end_idx
            continue

        cv_method = 'lasso' if reg_method == 'relaxed_lasso' else reg_method
        C, cv_l1_ratio = time_series_cv_regularization(train_data_valid, X_cols, panel_type, cv_method,
                                                         forecast_horizon=forecast_horizon)

        period_label = f"{test_start_date.date()}|{reg_method}"
        if reg_method == 'lasso':
            l1_ratio = 1.0
            model = LogisticRegression(
                penalty='elasticnet',
                C=C,
                solver='saga',
                l1_ratio=l1_ratio,
                max_iter=2000,
                random_state=0
            )
            _fit_with_convergence_log(model, X_train_scaled, y_train, period_label)
        elif reg_method == 'elastic_net':
            l1_ratio = cv_l1_ratio
            model = LogisticRegression(
                penalty='elasticnet',
                C=C,
                solver='saga',
                l1_ratio=l1_ratio,
                max_iter=2000,
                random_state=0
            )
            _fit_with_convergence_log(model, X_train_scaled, y_train, period_label)
        elif reg_method == 'relaxed_lasso':
            lasso_model = LogisticRegression(
                penalty='elasticnet',
                C=C,
                solver='saga',
                l1_ratio=1.0,
                max_iter=2000,
                random_state=0
            )
            _fit_with_convergence_log(lasso_model, X_train_scaled, y_train, period_label + '|lasso')
            selected_features = np.abs(lasso_model.coef_[0]) > 1e-6
            if selected_features.sum() > 0:
                X_train_selected = X_train_scaled[:, selected_features]
                model = LogisticRegression(
                    penalty='l2',
                    C=1e6,
                    solver='lbfgs',
                    max_iter=2000,
                    random_state=0
                )
                _fit_with_convergence_log(model, X_train_selected, y_train, period_label + '|relaxed_ols')
                model._selected_features = selected_features
            else:
                model = lasso_model
                model._selected_features = None

        n_nonzero = np.sum(np.abs(model.coef_) > 1e-6) if hasattr(model, 'coef_') else 0

        metrics_record = {
            'train_end_date': train_end_date,
            'test_start_date': test_start_date,
            'test_end_date': test_end_date,
            'C': C,
            'l1_ratio': cv_l1_ratio if reg_method == 'elastic_net' else np.nan,
            'n_nonzero': n_nonzero
        }
        metrics_history_list.append(metrics_record)

        if reg_method == 'elastic_net':
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                         f"C={C:.4f}, l1_ratio={cv_l1_ratio:.2f}, n_nonzero={n_nonzero}")
        else:
            logging.info(f"Period {test_start_date.date()} to {test_end_date.date()}: "
                         f"C={C:.4f}, n_nonzero={n_nonzero}")

        test_dates = all_dates[train_end_idx:test_end_idx]
        test_data = panel_df.loc[panel_df.index.get_level_values(0).isin(test_dates)]

        X_test = test_data[X_cols].values.astype(float)

        if panel_type == 'mundlak' and country_means_X is not None:
            # Mundlak device for test data: augment with training entity means
            test_countries = test_data.index.get_level_values('Country')
            country_means_X_filled = country_means_X.fillna(0)
            overall_mean_X_arr = np.nan_to_num(train_data_valid[X_cols].mean().values, nan=0.0)
            X_means_test = np.zeros((len(X_test), len(X_cols)))
            for i, country in enumerate(test_countries):
                if country in country_means_X_filled.index:
                    X_means_test[i] = np.nan_to_num(country_means_X_filled.loc[country].values, nan=0.0)
                else:
                    X_means_test[i] = overall_mean_X_arr
            X_test = np.concatenate([X_test, X_means_test], axis=1)

        X_test_scaled = hlp.transform_standardize_nan_aware(X_test, col_means, col_stds)
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        if reg_method == 'relaxed_lasso' and hasattr(model, '_selected_features') and model._selected_features is not None:
            X_test_selected = X_test_scaled[:, model._selected_features]
            predictions_proba = model.predict_proba(X_test_selected)[:, 1]
        else:
            predictions_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Surface quasi-separation: regularization keeps the model from diverging,
        # but saturated probabilities still drive miscalibrated position sizes.
        n_total = len(predictions_proba)
        if n_total > 0:
            n_saturated = int(np.sum((predictions_proba < 1e-3) | (predictions_proba > 1 - 1e-3)))
            sat_frac = n_saturated / n_total
            if sat_frac > 0.05:
                logging.warning(f"Period {test_start_date.date()}: {sat_frac:.1%} of "
                                f"predicted probabilities are saturated (<1e-3 or >1-1e-3); "
                                f"possible quasi-separation. Position sizing may be miscalibrated.")

        test_data_with_pred = test_data.copy()
        test_data_with_pred['prediction_proba'] = predictions_proba

        for date in test_dates:
            day_data = test_data_with_pred.loc[date]
            if isinstance(day_data, pd.Series):
                day_data = day_data.to_frame().T

            day_countries = day_data.index.get_level_values('Country') if hasattr(day_data.index, 'get_level_values') else day_data.index

            if date not in vol_df.index:
                raise ValueError(
                    f"run_logistic_regression_backtest: vol_df has no row for {date}. "
                    f"Verify rolling vol computation aligns with rets_df calendar."
                )

            # Build per-country holiday mask for this date so we can carry the
            # last-rebalanced position rather than computing a fresh one we
            # could not have traded.
            holiday_set = set()
            if is_holiday_df is not None and date in is_holiday_df.index:
                holiday_row_pre = is_holiday_df.loc[date]
                for c in day_countries:
                    if c in holiday_row_pre.index and bool(holiday_row_pre[c]):
                        holiday_set.add(c)

            if test_date_local_idx % rebalance_frequency == 0:
                # Collect raw signals first so we can cross-sectionally center them.
                raw_signals = {}
                for country in day_countries:
                    if country in holiday_set or country not in day_data.index:
                        continue

                    pred_proba = day_data.loc[country, 'prediction_proba']
                    if isinstance(pred_proba, pd.Series):
                        pred_proba = pred_proba.iloc[0]

                    if pd.isna(pred_proba):
                        continue

                    raw_signals[country] = pred_proba - 0.5

                # Cross-sectionally center: subtract the mean signal across active
                # countries so the portfolio has zero net exposure (market-neutral).
                if raw_signals:
                    signal_mean = np.mean(list(raw_signals.values()))
                else:
                    signal_mean = 0.0

                positions = pd.Series(0.0, index=day_countries)
                # Track countries whose position was carried-forward rather than
                # freshly sized (holiday OR no usable vol). These should not be
                # rescaled by normalization, otherwise positions_df.diff() fires
                # spurious TC on a country we did not actually trade.
                pinned_countries = set()

                for country in day_countries:
                    if country in holiday_set:
                        # Holiday: carry forward last rebalanced position so that
                        # positions_df.diff() charges 0 TC for this country (no trade).
                        positions[country] = float(last_positions_ser[country]) if country in last_positions_ser.index else 0.0
                        pinned_countries.add(country)
                        continue

                    if country not in raw_signals:
                        positions[country] = 0.0
                        continue

                    centered_signal = raw_signals[country] - signal_mean

                    if country not in vol_df.columns:
                        raise ValueError(
                            f"run_logistic_regression_backtest: missing volatility for country={country} "
                            f"on date={date}. Insufficient burn-in or upstream returns gap."
                        )
                    vol = vol_df.loc[date, country]
                    if pd.isna(vol) or vol <= 0:
                        # No usable vol: carry forward rather than zero out. Pin
                        # for the same reason as holidays (no fresh trade).
                        positions[country] = float(last_positions_ser[country]) if country in last_positions_ser.index else 0.0
                        pinned_countries.add(country)
                        continue

                    positions[country] = centered_signal / vol

                # Normalize each side independently so long side sums to +1 and
                # short side sums to -1 (gross=2, net=0, dollar-neutral by
                # construction). Pinned positions (holidays + NaN-vol) are
                # debited from their side's ±1 budget so we do not over-book
                # gross. Renormalizing pinned positions together with fresh ones
                # would rescale the pinned weight and produce a spurious "trade"
                # in TC accounting on a country we did not actually trade.
                pinned_in_positions = [c for c in positions.index if c in pinned_countries]
                pinned_long_gross = float(positions.loc[pinned_in_positions][
                    positions.loc[pinned_in_positions] > 0].sum()) if pinned_in_positions else 0.0
                pinned_short_gross = float(positions.loc[pinned_in_positions][
                    positions.loc[pinned_in_positions] < 0].sum()) if pinned_in_positions else 0.0

                fresh_mask = ~positions.index.isin(pinned_in_positions)
                fresh_positions = positions[fresh_mask]
                fresh_long_mask = fresh_mask & (positions > 0)
                fresh_short_mask = fresh_mask & (positions < 0)
                fresh_long_gross = float(positions[fresh_long_mask].sum())
                fresh_short_gross = float(-positions[fresh_short_mask].sum())

                long_budget = max(0.0, 1.0 - pinned_long_gross)
                short_budget = max(0.0, 1.0 + pinned_short_gross)  # +neg shrinks

                if fresh_long_gross > 0 and long_budget > 0:
                    positions[fresh_long_mask] = (
                        positions[fresh_long_mask] / fresh_long_gross * long_budget
                    )
                elif fresh_long_gross > 0:
                    positions[fresh_long_mask] = 0.0

                if fresh_short_gross > 0 and short_budget > 0:
                    positions[fresh_short_mask] = (
                        positions[fresh_short_mask] / fresh_short_gross * short_budget
                    )
                elif fresh_short_gross > 0:
                    positions[fresh_short_mask] = 0.0

                last_positions_ser = positions.reindex(countries).fillna(0.0)
            else:
                positions = last_positions_ser.reindex(day_countries).fillna(0.0)

            position_dict = {c: (positions[c] if c in positions.index else np.nan) for c in countries}
            all_positions_list.append({'date': date, **position_dict})
            test_date_local_idx += 1

        train_end_idx = test_end_idx

    if not all_positions_list:
        return pd.Series(dtype=float), pd.DataFrame()

    positions_df = pd.DataFrame(all_positions_list)
    positions_df = positions_df.set_index('date')

    # Carry positions for missing-country days (panel temporarily lacks a
    # country -> hold prior position rather than treating as 0/exit). After
    # ffill any leading NaN -- a country that never appeared in any day's
    # panel -- is set to 0.
    positions_df = positions_df.ffill().fillna(0.0)

    if rets_df is not None and returns_calendar is not None:
        # Expand positions to the full returns calendar so that held positions
        # earn returns on every trading day, not just on days with GDELT data.
        rc_sorted = pd.DatetimeIndex(sorted(returns_calendar))
        positions_df_full = positions_df.reindex(rc_sorted).ffill().fillna(0.0)

        rets_aligned = rets_df.reindex(rc_sorted).reindex(columns=positions_df_full.columns)
        gross_rets = (positions_df_full.shift(1) * rets_aligned).sum(axis=1)

        position_changes = positions_df_full.diff().abs()
        position_changes.iloc[0] = positions_df_full.iloc[0].abs()
        tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

        net_returns = (gross_rets - tc_cost).dropna()
        net_returns.index.name = 'date'
    else:
        # Fallback (no rets_df): one-day-ahead P&L from panel_df['Return'] only.
        # This misses returns on GDELT-gap days; pass rets_df for the full path.
        all_returns_list = []
        panel_dates_sorted = pd.Index(sorted(all_dates))
        next_date_map = dict(zip(panel_dates_sorted[:-1], panel_dates_sorted[1:]))
        if returns_calendar is not None:
            rc_sorted_fb = pd.DatetimeIndex(sorted(returns_calendar))
            next_date_map = {}
            for d in pd.DatetimeIndex(sorted(all_dates)):
                next_dates = rc_sorted_fb[rc_sorted_fb > d]
                if len(next_dates) > 0:
                    next_date_map[d] = next_dates[0]

        position_changes = positions_df.diff().abs()
        position_changes.iloc[0] = positions_df.iloc[0].abs()
        tc_cost = position_changes.sum(axis=1) * (transaction_cost_bps / 10000)

        for date in positions_df.index:
            if date in panel_df.index.get_level_values(0):
                day_data = panel_df.loc[date]
                if isinstance(day_data, pd.Series):
                    day_data = day_data.to_frame().T
                day_returns = day_data['Return']
                if isinstance(day_returns, pd.DataFrame):
                    day_returns = day_returns.iloc[:, 0]
                pos = positions_df.loc[date].reindex(day_returns.index).fillna(0.0)
                port_return = (pos * day_returns).sum()
                if pos.dropna().abs().sum() == 0:
                    port_return = np.nan
            else:
                port_return = 0.0
            all_returns_list.append({'date': date, 'return': port_return})

        returns_df = pd.DataFrame(all_returns_list).set_index('date')
        net_returns = returns_df['return'] - tc_cost

        keep_mask = [d in next_date_map for d in net_returns.index]
        net_returns = net_returns[keep_mask]
        net_returns.index = pd.Index(
            [next_date_map[d] for d in net_returns.index], name='date'
        )

    metrics_history_df = pd.DataFrame(metrics_history_list)

    return net_returns, metrics_history_df


def _load_completed_configs_logistic(metrics_file: str, id_cols: List[str]) -> set:
    """
    Load an existing per-region logistic metrics CSV and return the set of
    already-completed config tuples for checkpointing. Mirror of the panel
    regression helper.
    """
    if not os.path.exists(metrics_file):
        return set()
    try:
        existing_df = pd.read_csv(metrics_file)
    except Exception as e:
        logging.warning(f"Could not read existing metrics {metrics_file}: {e}; will recompute all")
        return set()
    missing = [c for c in id_cols if c not in existing_df.columns]
    # Legacy files pre-date newer id_cols. Auto-backfill in memory so pre-
    # existing runs still count as completed. horizon=1 and rebalance_freq=5
    # were the only implicit values before each column was introduced.
    legacy_tags_only = set(missing).issubset({'horizon', 'rebalance_freq'})
    if legacy_tags_only:
        existing_df = existing_df.copy()
        tag_summary = []
        if 'horizon' in missing:
            existing_df['horizon'] = 1
            tag_summary.append('horizon=1')
        if 'rebalance_freq' in missing:
            existing_df['rebalance_freq'] = 5
            tag_summary.append('rebalance_freq=5')
        logging.info(f"Existing {metrics_file} lacks {missing}; treating all "
                     f"{len(existing_df)} rows as {', '.join(tag_summary)} for checkpoint lookup")
    elif missing:
        logging.warning(f"Existing metrics {metrics_file} missing id_cols {missing}; "
                        f"will recompute all")
        return set()
    completed = set(tuple(row) for row in existing_df[id_cols].itertuples(index=False, name=None))
    logging.info(f"Loaded {len(completed)} already-completed configs from {metrics_file}")
    return completed


def run_full_logistic_regression(asset_class: str, region: str,
                                   params: dict,
                                   theme_groupings_df: pd.DataFrame,
                                   subnarratives_to_include: List[str],
                                   signal_feature_combos: List = None,
                                   forecast_horizons: List[int] = None,
                                   rebalance_frequencies: List[int] = None,
                                   output_dir: str = None) -> Dict:
    """
    Run complete logistic regression analysis for one asset class and region.

    Args:
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        params: Parameters dictionary from PARAMS.yaml
        theme_groupings_df: DataFrame mapping themes to subnarratives
        subnarratives_to_include: List of subnarratives to include as features
        signal_feature_combos: List of (name, kwargs) tuples for prepare_panel_data.
            Defaults to the shared SIGNAL_FEATURE_COMBOS imported from
            run_panel_regression so both panel methods sweep the SAME datasets.
        forecast_horizons: List of return-forecasting horizons to sweep (default [1, 5]).
        rebalance_frequencies: List of portfolio rebalance frequencies (days) to
            sweep (default [5], i.e. weekly).

    Returns:
        Dictionary with results for all newly-run configurations.
    """
    if signal_feature_combos is None:
        signal_feature_combos = SIGNAL_FEATURE_COMBOS
    if forecast_horizons is None:
        forecast_horizons = [1, 5]
    if rebalance_frequencies is None:
        rebalance_frequencies = [1, 5]

    if len(forecast_horizons) != len(rebalance_frequencies):
        raise ValueError(
            f"forecast_horizons and rebalance_frequencies must have the same length "
            f"(each horizon is paired with its matching rebalance frequency). "
            f"Got horizons={forecast_horizons}, rebalances={rebalance_frequencies}."
        )

    horizon_rebalance_pairs = list(zip(forecast_horizons, rebalance_frequencies))

    logging.info(f"Running logistic regression for {asset_class} {region}")
    logging.info(f"Using {len(subnarratives_to_include)} subnarratives as features")
    logging.info(f"Sweeping {len(signal_feature_combos)} signal combos x 2 feature_types "
                 f"x {len(horizon_rebalance_pairs)} (horizon, rebalance) pairs {horizon_rebalance_pairs}")

    # Checkpoint: load existing metrics file (if any) to skip already-completed
    # (feature_type, signal_combo, panel_type, reg_method, horizon, rebalance_freq) tuples.
    id_cols = ['feature_type', 'signal_combo', 'panel_type', 'reg_method',
               'horizon', 'rebalance_freq']
    completed_configs = set()
    if output_dir is not None:
        metrics_file = os.path.join(output_dir, 'metrics',
                                     f"logistic_metrics_{asset_class}_{region}.csv")
        completed_configs = _load_completed_configs_logistic(metrics_file, id_cols)

    base_dir = params['base_dir']
    data_dir = params['data_dir']
    preprocessed_dir = params['data_preprocessed_dir']

    gdelt_file = f"gdelt_weighted_{asset_class}_{region}.csv"
    gdelt_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                              params['gdelt_subdir'], params['gdelt_snapped_subdir'], gdelt_file)

    returns_file = f"{asset_class}_fut_returns_{region}.csv"
    returns_path = os.path.join(base_dir, data_dir, preprocessed_dir,
                                 params['trading_subdir'], returns_file)

    logging.info(f"Loading GDELT data from {gdelt_path}")
    gdelt_df = hlp.load_gdelt_data(gdelt_path)

    logging.info(f"Loading returns data from {returns_path}")
    rets_df = hlp.load_returns_data(returns_path)

    holidays_file = f"{asset_class}_fut_holidays.csv"
    holidays_path = os.path.join(base_dir, data_dir, params['data_raw_dir'],
                                  params['holidays_subdir'], holidays_file)
    logging.info(f"Loading holidays data from {holidays_path}")
    is_holiday_df = pd.read_csv(holidays_path, index_col=0, parse_dates=True).astype(bool)

    # Compute rolling volatility for position sizing
    vol_df = compute_rolling_volatility(rets_df, window=63)
    logging.info(f"Computed 63-day rolling volatility for position sizing")

    results = {}

    feature_types = ['raw', 'standardized']
    panel_types = ['mundlak']
    reg_methods = ['lasso', 'relaxed_lasso', 'elastic_net']
    returns_calendar = rets_df.index

    for horizon, matched_rebalance in horizon_rebalance_pairs:
        for feature_type in feature_types:
            for combo_name, combo_kwargs in signal_feature_combos:
                # Flat 3-tuple pending list: (rebalance, panel_type, reg_method).
                # panel_df is reused for the matched rebalance frequency. Each
                # horizon is paired with exactly one rebalance (h=1→r=1, h=5→r=5).
                pending_configs = [
                    (matched_rebalance, pt, rm)
                    for pt in panel_types for rm in reg_methods
                    if (feature_type, combo_name, pt, rm, horizon, matched_rebalance) not in completed_configs
                ]
                if not pending_configs:
                    logging.info(f"Skipping (horizon={horizon}, rebalance={matched_rebalance}, "
                                 f"feature_type={feature_type}, combo={combo_name}): all "
                                 f"{len(panel_types) * len(reg_methods)} "
                                 f"configs already in checkpoint")
                    continue

                logging.info(f"Preparing panel data: horizon={horizon}, "
                             f"feature_type={feature_type}, combo={combo_name}")

                try:
                    panel_df = prepare_panel_data(
                        gdelt_df, rets_df,
                        theme_groupings_df=theme_groupings_df,
                        subnarratives_to_include=subnarratives_to_include,
                        feature_type=feature_type,
                        add_direction=True,
                        forecast_horizon=horizon,
                        **combo_kwargs
                    )
                except Exception as e:
                    logging.error(f"Error preparing panel data: {str(e)}")
                    import traceback
                    logging.error(traceback.format_exc())
                    continue

                X_cols = [c for c in panel_df.columns if c not in ['Return', 'Direction']]

                logging.info(f"Panel data shape: {panel_df.shape}")
                logging.info(f"Number of features: {len(X_cols)}")
                logging.info(f"Direction distribution: {panel_df['Direction'].value_counts().to_dict()}")

                for rebalance, panel_type, reg_method in pending_configs:
                    key = f"{feature_type}_{combo_name}_{panel_type}_{reg_method}_h{horizon}_r{rebalance}"
                    logging.info(f"Running: {key}")

                    try:
                        portfolio_rets, metrics_history = run_logistic_regression_backtest(
                            panel_df, X_cols, vol_df, panel_type, reg_method,
                            burn_in_days=1260, retrain_freq=63,
                            vol_window=63, transaction_cost_bps=3.0,
                            is_holiday_df=is_holiday_df,
                            rebalance_frequency=rebalance,
                            returns_calendar=returns_calendar,
                            rets_df=rets_df,
                            forecast_horizon=horizon,
                        )

                        if len(portfolio_rets.dropna()) > 0:
                            metrics = pm.get_portfolio_metrics(portfolio_rets.dropna())
                        else:
                            metrics = pd.Series({'sharpe': np.nan})

                        results[key] = {
                            'portfolio_returns': portfolio_rets,
                            'metrics_history': metrics_history,
                            'metrics': metrics
                        }

                        logging.info(f"  OOS Sharpe: {metrics.get('sharpe', np.nan):.3f}")

                    except Exception as e:
                        logging.error(f"Error in {key}: {str(e)}")
                        import traceback
                        logging.error(traceback.format_exc())
                        results[key] = {'error': str(e)}

    return results


def save_logistic_regression_results(results: Dict, asset_class: str, region: str,
                                       output_dir: str) -> pd.DataFrame:
    """
    Save logistic regression results to files.

    Args:
        results: Results dictionary
        asset_class: 'bond' or 'equity'
        region: 'americas', 'europe', or 'apac'
        output_dir: Directory to save results

    Returns:
        DataFrame with metrics for this asset/region combination
    """
    hlp.mkdir(output_dir)

    # Key format: f"{feature_type}_{combo_name}_{panel_type}_{reg_method}_h{H}_r{R}".
    feature_type_set = {'raw', 'vol_scaled', 'standardized'}
    panel_type_set = {'mundlak', 'pooled'}
    reg_method_set = {'lasso', 'relaxed_lasso', 'elastic_net'}

    def _parse_key(key: str):
        rebalance = 5
        if '_r' in key:
            base, sep, r_suffix = key.rpartition('_r')
            if sep and r_suffix.isdigit():
                rebalance = int(r_suffix)
                key = base
        horizon = 1
        if '_h' in key:
            base, sep, h_suffix = key.rpartition('_h')
            if sep and h_suffix.isdigit():
                horizon = int(h_suffix)
                key = base
        for ft in feature_type_set:
            if key.startswith(ft + '_'):
                rest = key[len(ft) + 1:]
                for rm in reg_method_set:
                    if rest.endswith('_' + rm):
                        middle = rest[:-(len(rm) + 1)]
                        for pt in panel_type_set:
                            if middle.endswith('_' + pt):
                                combo = middle[:-(len(pt) + 1)]
                                return ft, combo, pt, rm, horizon, rebalance
        return None, None, None, None, horizon, rebalance

    metrics_list = []
    for key, result in results.items():
        if 'error' not in result:
            metrics = result['metrics'].copy()
            ft, combo, pt, rm, horizon, rebalance = _parse_key(key)
            metrics['asset_class'] = asset_class
            metrics['region'] = region
            metrics['feature_type'] = ft
            metrics['signal_combo'] = combo
            metrics['panel_type'] = pt
            metrics['reg_method'] = rm
            metrics['horizon'] = horizon
            metrics['rebalance_freq'] = rebalance
            metrics_list.append(metrics)

    metrics_dir = os.path.join(output_dir, 'metrics')
    history_dir = os.path.join(output_dir, 'metrics_history')
    returns_dir = os.path.join(output_dir, 'returns')
    hlp.mkdir(metrics_dir)
    hlp.mkdir(history_dir)
    hlp.mkdir(returns_dir)

    id_cols = ['asset_class', 'region', 'feature_type', 'signal_combo',
               'panel_type', 'reg_method', 'horizon', 'rebalance_freq']
    metrics_file = os.path.join(metrics_dir, f"logistic_metrics_{asset_class}_{region}.csv")

    metrics_df = pd.DataFrame()
    if metrics_list:
        new_metrics_df = pd.DataFrame(metrics_list)
        col_order = id_cols + [c for c in new_metrics_df.columns if c not in id_cols]
        new_metrics_df = new_metrics_df[col_order]

        if os.path.exists(metrics_file):
            try:
                existing_df = pd.read_csv(metrics_file)
                missing = [c for c in id_cols if c not in existing_df.columns]
                # Legacy files pre-date newer id_cols. Auto-tag with the
                # (only) values used before each column was introduced:
                # horizon=1, rebalance_freq=5.
                legacy_tags_only = set(missing).issubset({'horizon', 'rebalance_freq'})
                if legacy_tags_only and missing:
                    tag_summary = []
                    if 'horizon' in missing:
                        existing_df['horizon'] = 1
                        tag_summary.append('horizon=1')
                    if 'rebalance_freq' in missing:
                        existing_df['rebalance_freq'] = 5
                        tag_summary.append('rebalance_freq=5')
                    logging.info(f"Existing {metrics_file} lacks {missing}; "
                                 f"treating all {len(existing_df)} rows as "
                                 f"{', '.join(tag_summary)} for merge")
                    missing = []
                if not missing:
                    merge_keys = new_metrics_df[id_cols].apply(tuple, axis=1).tolist()
                    existing_keys = existing_df[id_cols].apply(tuple, axis=1)
                    existing_df = existing_df[~existing_keys.isin(merge_keys)]
                    metrics_df = pd.concat([existing_df, new_metrics_df], ignore_index=True)
                    logging.info(f"Appended {len(new_metrics_df)} new rows to {len(existing_df)} "
                                 f"existing rows in {metrics_file}")
                else:
                    logging.warning(f"Existing {metrics_file} missing id_cols {missing}; overwriting")
                    metrics_df = new_metrics_df
            except Exception as e:
                logging.warning(f"Could not merge with existing metrics: {e}; overwriting")
                metrics_df = new_metrics_df
        else:
            metrics_df = new_metrics_df

        col_order = id_cols + [c for c in metrics_df.columns if c not in id_cols]
        metrics_df = metrics_df[col_order]
        metrics_df.to_csv(metrics_file, index=False)
        logging.info(f"Saved metrics to {metrics_file}")
    elif os.path.exists(metrics_file):
        metrics_df = pd.read_csv(metrics_file)
        if 'horizon' not in metrics_df.columns:
            metrics_df['horizon'] = 1
        if 'rebalance_freq' not in metrics_df.columns:
            metrics_df['rebalance_freq'] = 5

    for key, result in results.items():
        if 'error' not in result and 'metrics_history' in result:
            safe_key = key.replace('.', '_')
            history_file = os.path.join(history_dir,
                                         f"metrics_history_{safe_key}_{asset_class}_{region}.csv")
            result['metrics_history'].to_csv(history_file, index=False)

            rets_file = os.path.join(returns_dir,
                                     f"returns_{safe_key}_{asset_class}_{region}.csv")
            result['portfolio_returns'].to_csv(rets_file)

    return metrics_df


def process_asset_region_logistic(asset_class: str, region: str, params: dict,
                                    theme_groupings_df: pd.DataFrame,
                                    subnarratives_to_include: List[str],
                                    output_base: str, log_dir: str,
                                    worker_log: bool = True,
                                    forecast_horizons: List[int] = None,
                                    rebalance_frequencies: List[int] = None,
                                    ) -> Optional[pd.DataFrame]:
    """
    Run the full panel logistic regression for a single (asset_class, region) combination.

    Designed to be dispatched to a ProcessPoolExecutor worker. Per-region output
    files are written here since each worker has an exclusive subdirectory
    (output_base/{asset_class}_{region}) and cannot collide with peers. Returns
    the per-region metrics DataFrame so the parent can concatenate.

    Args:
        asset_class: 'bond' or 'equity'.
        region: 'americas', 'europe', or 'apac'.
        params: Parameters dictionary from PARAMS.yaml.
        theme_groupings_df: Theme groupings DataFrame.
        subnarratives_to_include: Subnarrative names to include as features.
        output_base: Root output directory (data/processed/panel_logistic_regression).
        log_dir: Directory in which to write the worker log file.
        worker_log: If True, redirect logging to a per-worker log file. Set
            to False when running in the parent process (n_cores=1) so we
            keep the parent's existing log handler.

    Returns:
        Per-region metrics DataFrame, or None on failure.
    """
    if worker_log:
        log_filename = f"run_panel_logistic_regression_{asset_class}_{region}.log"
        hlp.setup_logging(log_filename, log_dir=log_dir)
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)

    logging.info(f"{'='*60}")
    logging.info(f"Processing {asset_class} - {region}")
    logging.info(f"{'='*60}")

    output_dir = os.path.join(output_base, f"{asset_class}_{region}")

    try:
        results = run_full_logistic_regression(
            asset_class, region, params,
            theme_groupings_df=theme_groupings_df,
            subnarratives_to_include=subnarratives_to_include,
            forecast_horizons=forecast_horizons,
            rebalance_frequencies=rebalance_frequencies,
            output_dir=output_dir,
        )
        metrics_df = save_logistic_regression_results(results, asset_class, region, output_dir)
        return metrics_df if len(metrics_df) > 0 else None
    except Exception as e:
        logging.error(f"Error processing {asset_class} {region}: {str(e)}")
        logging.error(traceback.format_exc())
        return None


def parse_args() -> argparse.Namespace:
    """Parse CLI args. --n_cores sets outer-loop parallelism; --horizons and --rebalances select what to sweep."""
    parser = argparse.ArgumentParser(description="Run panel logistic regression analysis.")
    parser.add_argument(
        '--n_cores', type=int, default=DEFAULT_N_CORES,
        help=(f"Number of worker processes to use across (asset_class, region) "
              f"combinations (default: {DEFAULT_N_CORES}). Set to 1 to run "
              f"sequentially in the parent process (useful for debugging).")
    )
    parser.add_argument(
        '--horizons', type=int, nargs='+', default=[1, 5],
        help=("Return-forecasting horizons to sweep (default: 1 5). Checkpointing "
              "skips tuples already in the per-region metrics CSV, so e.g. "
              "--horizons 5 after a completed h=1 run only computes h=5 rows.")
    )
    parser.add_argument(
        '--rebalances', type=int, nargs='+', default=[1, 5],
        help=("Portfolio rebalance frequencies paired with --horizons (default: 1 5). "
              "rebalances[i] is paired with horizons[i], so h=1 uses daily rebalance "
              "and h=5 uses weekly rebalance. Must have the same length as --horizons.")
    )
    return parser.parse_args()


def main():
    """Main function to run logistic regression for all asset/region combinations."""
    start_time = time.time()
    hlp.setup_logging('run_panel_logistic_regression.log')

    args = parse_args()
    n_cores = max(1, int(args.n_cores))
    forecast_horizons = list(args.horizons)
    rebalance_frequencies = list(args.rebalances)

    logging.info("Starting Panel Logistic Regression Analysis")
    logging.info("Predicting direction of next-day returns with volatility-weighted positions")
    logging.info(f"Worker processes: {n_cores}")
    logging.info(f"Forecast horizons: {forecast_horizons}")
    logging.info(f"Rebalance frequencies: {rebalance_frequencies}")

    PARAMS = hlp.get_params()

    theme_groupings_df = load_theme_to_subnarrative_mapping(PARAMS)
    subnarratives_to_include = load_subnarratives_to_include(PARAMS)

    logging.info(f"Loaded {len(theme_groupings_df)} theme-to-subnarrative mappings")
    logging.info(f"Including {len(subnarratives_to_include)} subnarratives as features")

    asset_classes = ['bond', 'equity']
    regions = ['americas', 'europe', 'apac']

    output_base = os.path.join(PARAMS['base_dir'], PARAMS['data_dir'],
                                PARAMS['data_processed_dir'], 'panel_logistic_regression')
    hlp.mkdir(output_base)

    log_dir = os.path.join(PARAMS['base_dir'], PARAMS['log_dir'])
    hlp.mkdir(log_dir)

    all_metrics_list = []

    combos_list = list(itertools.product(asset_classes, regions))
    effective_n_cores = min(n_cores, len(combos_list))

    if effective_n_cores <= 1:
        logging.info("Running sequentially in the parent process (n_cores<=1)")
        for asset_class, region in tqdm(combos_list,
                                         desc="Processing asset/region combinations"):
            metrics_df = process_asset_region_logistic(
                asset_class, region, PARAMS, theme_groupings_df,
                subnarratives_to_include, output_base, log_dir,
                worker_log=False,
                forecast_horizons=forecast_horizons,
                rebalance_frequencies=rebalance_frequencies,
            )
            if metrics_df is not None:
                all_metrics_list.append(metrics_df)
    else:
        logging.info(f"Dispatching {len(combos_list)} combos to {effective_n_cores} workers")
        with ProcessPoolExecutor(max_workers=effective_n_cores) as executor:
            future_to_combo_dict = {
                executor.submit(
                    process_asset_region_logistic, asset_class, region, PARAMS,
                    theme_groupings_df, subnarratives_to_include,
                    output_base, log_dir, True, forecast_horizons, rebalance_frequencies,
                ): (asset_class, region)
                for asset_class, region in combos_list
            }

            for future in tqdm(as_completed(future_to_combo_dict),
                                total=len(future_to_combo_dict),
                                desc="Processing asset/region combinations"):
                asset_class, region = future_to_combo_dict[future]
                try:
                    metrics_df = future.result()
                    if metrics_df is not None:
                        all_metrics_list.append(metrics_df)
                        logging.info(
                            f"Completed {asset_class} {region}: "
                            f"{len(metrics_df)} configs"
                        )
                except Exception as e:
                    logging.error(f"Worker failed for {asset_class} {region}: {str(e)}")
                    logging.error(traceback.format_exc())

    if all_metrics_list:
        combined_metrics_df = pd.concat(all_metrics_list, ignore_index=True)
        combined_metrics_df = combined_metrics_df.sort_values('sharpe', ascending=False)
        combined_file = os.path.join(output_base, "all_logistic_regression_results.csv")
        combined_metrics_df.to_csv(combined_file, index=False)
        logging.info(f"Saved combined results to {combined_file}")
        logging.info(f"Top 10 configurations by Sharpe ratio:")
        logging.info(combined_metrics_df.head(10).to_string())

    hlp.print_completed_time(start_time)
    logging.info("Panel Logistic Regression Analysis Complete")


if __name__ == "__main__":
    main()
