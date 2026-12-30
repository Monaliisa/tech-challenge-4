"""Strictly causal temporal feature engineering shared by training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_CONFIG, FeatureConfig

EPSILON = 1e-8


def compute_causal_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Compute a strictly causal Relative Strength Index centered in [-1, 1]."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / (avg_loss + EPSILON)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi - 50.0) / 50.0


def build_feature_frame(
    df: pd.DataFrame,
    config: FeatureConfig = FEATURE_CONFIG,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal features using only information available up to close t.

    Every feature at index `t` depends exclusively on `price[0..t]` and `date[0..t]`,
    guaranteeing zero lookahead bias when predicting `log_return[t+1]`.

    Args:
        df: Ascending DataFrame containing at least `date` and `price`.
        config: Feature engineering parameters.

    Returns:
        Tuple of (enriched_df, feature_column_names).
    """
    if df.empty:
        raise ValueError("DataFrame de entrada vazio para engenharia de atributos.")
    if not {"date", "price"}.issubset(df.columns):
        raise ValueError("DataFrame deve conter as colunas 'date' e 'price'.")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    if not work["date"].is_monotonic_increasing:
        raise ValueError("A série deve estar estritamente ordenada em ordem cronológica crescente.")

    price = work["price"].astype(float)
    log_price = np.log(price)
    ret_1d = log_price.diff()

    feature_cols: list[str] = []

    # 1. Contemporary (known at close t) and lagged daily log-returns
    work["ret_1d"] = ret_1d
    feature_cols.append("ret_1d")
    for lag in config.return_lags:
        col = f"ret_lag_{lag}"
        work[col] = ret_1d.shift(lag)
        feature_cols.append(col)

    # 2. Multi-horizon momentum (cumulative log-returns up to t)
    for window in config.momentum_windows:
        col = f"mom_{window}d"
        work[col] = log_price - log_price.shift(window)
        feature_cols.append(col)

    # 3. Trailing realized volatility & EWMA volatility regime
    for window in config.volatility_windows:
        col = f"vol_{window}d"
        work[col] = ret_1d.rolling(window=window, min_periods=window).std()
        feature_cols.append(col)

    work["ewma_vol_21d"] = ret_1d.ewm(
        span=config.ewma_span, adjust=False, min_periods=config.ewma_span
    ).std()
    feature_cols.append("ewma_vol_21d")

    work["vol_ratio_5_21"] = work["vol_5d"] / (work["vol_21d"] + EPSILON)
    work["vol_ratio_21_63"] = work["vol_21d"] / (work["vol_63d"] + EPSILON)
    feature_cols.extend(["vol_ratio_5_21", "vol_ratio_21_63"])

    # 4. Scale-invariant trend & mean-reversion ratios (stationary even across level drift)
    for window in config.ma_windows:
        sma = price.rolling(window=window, min_periods=window).mean()
        col = f"log_price_to_sma_{window}d"
        work[col] = np.log(price / (sma + EPSILON))
        feature_cols.append(col)

    ema_21 = price.ewm(span=config.ewma_span, adjust=False, min_periods=config.ewma_span).mean()
    work["log_price_to_ema_21d"] = np.log(price / (ema_21 + EPSILON))
    feature_cols.append("log_price_to_ema_21d")

    roll_mean_21 = log_price.rolling(window=21, min_periods=21).mean()
    roll_std_21 = log_price.rolling(window=21, min_periods=21).std()
    work["zscore_log_price_21d"] = (log_price - roll_mean_21) / (roll_std_21 + EPSILON)
    feature_cols.append("zscore_log_price_21d")

    work["rsi_14_centered"] = compute_causal_rsi(price, window=config.rsi_window)
    feature_cols.append("rsi_14_centered")

    # 5. Relative position within trailing 63-day price channel
    roll_high = price.rolling(window=config.range_window, min_periods=config.range_window).max()
    roll_low = price.rolling(window=config.range_window, min_periods=config.range_window).min()
    work["dist_high_63d"] = np.log(price / (roll_high + EPSILON))
    work["dist_low_63d"] = np.log(price / (roll_low + EPSILON))
    feature_cols.extend(["dist_high_63d", "dist_low_63d"])

    # 6. Calendar gap and cyclical seasonality features
    if "calendar_gap_days" in work.columns:
        gap = work["calendar_gap_days"].astype(float)
    else:
        gap = work["date"].diff().dt.days.fillna(1.0).astype(float)
    work["calendar_gap_clipped"] = gap.clip(lower=1.0, upper=7.0)

    dow = work["date"].dt.dayofweek.astype(float)
    month = work["date"].dt.month.astype(float)
    work["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    work["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    work["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    work["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    feature_cols.extend(
        ["calendar_gap_clipped", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    )

    return work, feature_cols


def build_supervised_dataset(
    df: pd.DataFrame,
    config: FeatureConfig = FEATURE_CONFIG,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct next-trading-day supervised dataset aligned for t -> t+1 prediction.

    Returns:
        Tuple of (supervised_df, feature_columns) with NaN warm-up and final unlabeled
        row removed. Columns include `date`, `price`, `target_date`, `target_price`,
        `target_return`, and all `feature_columns`.
    """
    enriched, feature_cols = build_feature_frame(df, config=config)
    enriched["target_date"] = enriched["date"].shift(-1)
    enriched["target_price"] = enriched["price"].shift(-1)
    enriched["target_return"] = np.log(enriched["target_price"] / enriched["price"])

    required = feature_cols + ["target_date", "target_price", "target_return"]
    supervised = enriched.dropna(subset=required).reset_index(drop=True)
    return supervised, feature_cols


def build_latest_feature_row(
    history_df: pd.DataFrame,
    feature_columns: list[str],
    config: FeatureConfig = FEATURE_CONFIG,
) -> pd.DataFrame:
    """Compute the single-row feature vector for the latest available close date."""
    min_required = max(config.range_window, max(config.ma_windows), max(config.volatility_windows)) + 5
    if len(history_df) < min_required:
        raise ValueError(
            f"Histórico insuficiente para inferência: recebidas {len(history_df)} linhas, "
            f"mínimo exigido {min_required}."
        )
    enriched, _ = build_feature_frame(history_df, config=config)
    latest = enriched.iloc[[-1]][feature_columns].copy()
    if latest.isna().any().any():
        missing = latest.columns[latest.isna().iloc[0]].tolist()
        raise ValueError(f"Atributos ausentes na janela de inferência: {missing}")
    return latest
