"""Temporal walk-forward validation, stationarity diagnostics, and evaluation metrics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from src.config import WALK_FORWARD_CONFIG, WalkForwardConfig


@dataclass(frozen=True)
class WalkForwardSplit:
    """Index and timestamp boundaries for a single temporal CV fold."""

    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: str
    train_end: str
    test_start: str
    test_end: str


def run_stationarity_tests(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Run ADF and KPSS tests on Brent price level and daily log-returns.

    Documents statistically why raw Brent prices are I(1) non-stationary while
    daily log-returns are stationary I(0), justifying log-return target modeling.
    """
    price_series = clean_df["price"].dropna().astype(float)
    return_series = clean_df["log_return"].dropna().astype(float)

    def _diagnose(series: pd.Series, name: str) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(series, autolag="AIC")
            kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(series, regression="c", nlags="auto")

        adf_stationary = bool(adf_p < 0.05)
        kpss_stationary = bool(kpss_p >= 0.05)
        if adf_stationary and kpss_stationary:
            verdict = "Estacionária (ADF rejeita raiz unitária; KPSS não rejeita estacionariedade)"
        elif not adf_stationary and not kpss_stationary:
            verdict = "Não estacionária I(1) (ADF não rejeita raiz unitária; KPSS rejeita estacionariedade)"
        else:
            verdict = "Estacionariedade mista / dependente de regime"

        return {
            "series": name,
            "n_obs": int(adf_nobs),
            "adf_statistic": round(float(adf_stat), 4),
            "adf_pvalue": round(float(adf_p), 6),
            "adf_lags": int(adf_lags),
            "adf_critical_5pct": round(float(adf_crit["5%"]), 4),
            "kpss_statistic": round(float(kpss_stat), 4),
            "kpss_pvalue": round(float(kpss_p), 6),
            "kpss_lags": int(kpss_lags),
            "kpss_critical_5pct": round(float(kpss_crit["5%"]), 4),
            "verdict": verdict,
        }

    return {
        "price_level": _diagnose(price_series, "Preço Brent (USD/bbl)"),
        "log_return": _diagnose(return_series, "Log-retorno diário ln(Pt / Pt-1)"),
    }


def generate_walk_forward_splits(
    supervised_df: pd.DataFrame,
    config: WalkForwardConfig = WALK_FORWARD_CONFIG,
) -> list[WalkForwardSplit]:
    """Generate strictly chronological expanding or rolling walk-forward folds.

    Each fold enforces `max(train_date) < min(test_date)` and preserves strict
    temporal ordering without shuffling.
    """
    n_rows = len(supervised_df)
    total_test_rows = config.n_splits * config.test_size
    first_test_start = n_rows - total_test_rows

    if first_test_start < config.min_train_size:
        raise ValueError(
            f"Dados insuficientes para {config.n_splits} folds de {config.test_size} observações "
            f"com treino mínimo de {config.min_train_size} (total disponível: {n_rows})."
        )

    dates = pd.to_datetime(supervised_df["date"]).reset_index(drop=True)
    splits: list[WalkForwardSplit] = []

    for fold in range(config.n_splits):
        test_start_pos = first_test_start + fold * config.test_size
        test_end_pos = test_start_pos + config.test_size

        if config.mode == "rolling":
            train_start_pos = max(0, test_start_pos - config.min_train_size)
        elif config.mode == "expanding":
            train_start_pos = 0
        else:
            raise ValueError(f"Modo walk-forward inválido: {config.mode!r}")

        train_idx = np.arange(train_start_pos, test_start_pos)
        test_idx = np.arange(test_start_pos, test_end_pos)

        train_end_dt = dates.iloc[train_idx[-1]]
        test_start_dt = dates.iloc[test_idx[0]]
        if not train_end_dt < test_start_dt:
            raise AssertionError(
                f"Violação temporal no fold {fold + 1}: train_end={train_end_dt} >= test_start={test_start_dt}"
            )

        splits.append(
            WalkForwardSplit(
                fold_id=fold + 1,
                train_idx=train_idx,
                test_idx=test_idx,
                train_start=dates.iloc[train_idx[0]].strftime("%Y-%m-%d"),
                train_end=train_end_dt.strftime("%Y-%m-%d"),
                test_start=test_start_dt.strftime("%Y-%m-%d"),
                test_end=dates.iloc[test_idx[-1]].strftime("%Y-%m-%d"),
            )
        )

    return splits


def compute_forecast_metrics(
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    prev_price: np.ndarray,
    naive_rmse: float | None = None,
) -> dict[str, float]:
    """Compute price-level and directional forecasting metrics.

    Args:
        y_true_price: Realized target prices P_{t+1}.
        y_pred_price: Predicted target prices P_hat_{t+1}.
        prev_price: Origin prices P_t used to evaluate directional changes.
        naive_rmse: Optional RMSE of Naive Random Walk on the same window for Theil's U.

    Returns:
        Dictionary containing RMSE, MAE, MAPE, Directional Accuracy, Active Signal Rate,
        Mean Bias, and Theil's U.
    """
    y_true = np.asarray(y_true_price, dtype=float)
    y_pred = np.asarray(y_pred_price, dtype=float)
    prev = np.asarray(prev_price, dtype=float)

    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    bias = float(np.mean(errors))

    true_dir = np.sign(y_true - prev)
    pred_dir = np.sign(y_pred - prev)

    non_flat_true = true_dir != 0
    active_preds = pred_dir != 0
    active_rate = float(np.mean(active_preds) * 100.0)

    eval_mask = non_flat_true & active_preds
    if np.any(eval_mask):
        dir_acc = float(np.mean(pred_dir[eval_mask] == true_dir[eval_mask]) * 100.0)
    else:
        # Pure Random Walk makes zero directional bets (50% uninformative benchmark)
        dir_acc = 50.0

    theils_u = float(rmse / naive_rmse) if (naive_rmse is not None and naive_rmse > 0) else 1.0

    return {
        "rmse_usd": round(rmse, 4),
        "mae_usd": round(mae, 4),
        "mape_pct": round(mape, 4),
        "directional_accuracy_pct": round(dir_acc, 2),
        "active_signal_rate_pct": round(active_rate, 2),
        "mean_bias_usd": round(bias, 4),
        "theils_u": round(theils_u, 4),
    }
