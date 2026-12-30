"""Validated artifact loading, recursive multi-horizon forecasting, and executive simulator."""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DEFAULT_MODEL_VERSION, FEATURE_CONFIG, MODELS_DIR
from src.features import build_feature_frame, build_latest_feature_row
from src.modeling import BaseBrentForecaster

REQUIRED_ARTIFACT_FILES = (
    "champion_model.joblib",
    "feature_window.parquet",
    "historical_series.parquet",
    "backtest_predictions.parquet",
    "metrics.json",
    "metadata.json",
)


@dataclass
class ModelBundle:
    """Loaded and validated production artifacts for a specific model version."""

    version: str
    version_dir: Path
    model: BaseBrentForecaster
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    feature_window: pd.DataFrame
    historical_series: pd.DataFrame
    backtest_predictions: pd.DataFrame


def load_model_bundle(
    version: str = DEFAULT_MODEL_VERSION,
    models_dir: Path = MODELS_DIR,
) -> ModelBundle:
    """Load and validate all versioned model artifacts from disk."""
    version_dir = Path(models_dir) / version
    if not version_dir.exists():
        raise FileNotFoundError(
            f"Diretório de artefatos não encontrado: {version_dir}. "
            "Execute `python -m src.train` para gerar o modelo versionado."
        )

    missing = [fname for fname in REQUIRED_ARTIFACT_FILES if not (version_dir / fname).exists()]
    if missing:
        raise FileNotFoundError(f"Artefatos ausentes em {version_dir}: {missing}")

    model = joblib.load(version_dir / "champion_model.joblib")
    metadata = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((version_dir / "metrics.json").read_text(encoding="utf-8"))
    feature_window = pd.read_parquet(version_dir / "feature_window.parquet")
    historical_series = pd.read_parquet(version_dir / "historical_series.parquet")
    backtest_predictions = pd.read_parquet(version_dir / "backtest_predictions.parquet")

    feature_window["date"] = pd.to_datetime(feature_window["date"])
    historical_series["date"] = pd.to_datetime(historical_series["date"])
    backtest_predictions["date"] = pd.to_datetime(backtest_predictions["date"])
    backtest_predictions["target_date"] = pd.to_datetime(backtest_predictions["target_date"])

    return ModelBundle(
        version=version,
        version_dir=version_dir,
        model=model,
        metadata=metadata,
        metrics=metrics,
        feature_window=feature_window.sort_values("date").reset_index(drop=True),
        historical_series=historical_series.sort_values("date").reset_index(drop=True),
        backtest_predictions=backtest_predictions.sort_values("date").reset_index(drop=True),
    )


def get_market_regime_snapshot(bundle: ModelBundle) -> dict[str, Any]:
    """Compute current spot, recent returns, annualized volatility, and regime classification."""
    hist = bundle.historical_series
    latest_row = hist.iloc[-1]
    prev_row = hist.iloc[-2]
    spot_price = float(latest_row["price"])
    prev_price = float(prev_row["price"])
    daily_change_pct = (spot_price / prev_price - 1.0) * 100.0

    enriched, _ = build_feature_frame(bundle.feature_window, config=FEATURE_CONFIG)
    ewma_vol_daily = float(enriched["ewma_vol_21d"].iloc[-1])
    vol_annualized_pct = ewma_vol_daily * math.sqrt(252.0) * 100.0

    # Historical annualized vol distribution for transparent regime thresholds
    hist_vol_21 = hist["log_return"].rolling(21).std().dropna() * math.sqrt(252.0) * 100.0
    p33, p66, p85 = np.quantile(hist_vol_21, [0.33, 0.66, 0.85])
    if vol_annualized_pct >= p85:
        regime = "Estresse Extremo"
    elif vol_annualized_pct >= p66:
        regime = "Alta Volatilidade"
    elif vol_annualized_pct >= p33:
        regime = "Volatilidade Moderada"
    else:
        regime = "Baixa Volatilidade"

    return {
        "last_date": pd.Timestamp(latest_row["date"]).strftime("%Y-%m-%d"),
        "spot_price_usd": round(spot_price, 2),
        "daily_change_pct": round(daily_change_pct, 2),
        "ewma_vol_daily": round(ewma_vol_daily, 5),
        "vol_annualized_pct": round(vol_annualized_pct, 2),
        "volatility_regime": regime,
        "vol_52w_high_usd": round(float(hist.tail(252)["price"].max()), 2),
        "vol_52w_low_usd": round(float(hist.tail(252)["price"].min()), 2),
    }


def forecast_multi_horizon(
    bundle: ModelBundle,
    horizon: int = 10,
    price_shock_pct: float = 0.0,
    volatility_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Produce recursive multi-horizon Brent forecasts with volatility-scaled P10..P90 bands.

    Args:
        bundle: Validated production ModelBundle.
        horizon: Number of future business days to forecast (1 to max_horizon).
        price_shock_pct: Optional exogenous immediate spot shock in % (e.g., +10.0 or -10.0).
        volatility_multiplier: Optional regime stress multiplier for uncertainty bands (> 0).

    Returns:
        DataFrame with columns: `horizon_step`, `date`, `p10_usd`, `p25_usd`, `p50_usd`,
        `p75_usd`, `p90_usd`, `naive_usd`, `delta_vs_spot_pct`, `band_width_usd`.
    """
    calibration = bundle.metadata["uncertainty_calibration"]
    max_horizon = int(calibration["max_horizon"])
    if not (1 <= horizon <= max_horizon):
        raise ValueError(f"Horizonte deve estar entre 1 e {max_horizon} dias úteis (recebido: {horizon}).")
    if not (-40.0 <= price_shock_pct <= 60.0):
        raise ValueError("Choque de preço deve estar entre -40% e +60%.")
    if not (0.5 <= volatility_multiplier <= 2.5):
        raise ValueError("Multiplicador de volatilidade deve estar entre 0.5x e 2.5x.")

    feature_cols: list[str] = bundle.metadata["feature_columns"]
    quantiles_map: dict[str, dict[str, float]] = calibration["quantiles_by_horizon"]

    working = bundle.feature_window[["date", "price", "calendar_gap_days", "log_return"]].copy()
    if abs(price_shock_pct) > 1e-9:
        shock_factor = 1.0 + price_shock_pct / 100.0
        working.loc[working.index[-1], "price"] = float(working["price"].iloc[-1]) * shock_factor
        working["log_return"] = np.log(working["price"] / working["price"].shift(1))

    base_spot = float(working["price"].iloc[-1])
    last_date = pd.Timestamp(working["date"].iloc[-1])
    future_dates = pd.bdate_range(start=last_date + datetime.timedelta(days=1), periods=horizon)

    enriched_init, _ = build_feature_frame(working, config=FEATURE_CONFIG)
    base_vol = max(float(enriched_init["ewma_vol_21d"].iloc[-1]), 0.005)
    eff_vol = base_vol * volatility_multiplier

    rows: list[dict[str, Any]] = []
    prev_date = last_date

    for step, next_date in enumerate(future_dates, start=1):
        X_latest = build_latest_feature_row(working, feature_cols, config=FEATURE_CONFIG)
        pred_ret = float(
            bundle.model.predict_return(X_latest, history_returns=working["log_return"])[0]
        )
        prev_price = float(working["price"].iloc[-1])
        p50 = prev_price * math.exp(pred_ret)

        cum_ret = math.log(p50 / base_spot)
        q_info = quantiles_map[str(step)]
        q50 = float(q_info["q50"])

        p10 = base_spot * math.exp(cum_ret + (float(q_info["q10"]) - q50) * eff_vol)
        p25 = base_spot * math.exp(cum_ret + (float(q_info["q25"]) - q50) * eff_vol)
        p75 = base_spot * math.exp(cum_ret + (float(q_info["q75"]) - q50) * eff_vol)
        p90 = base_spot * math.exp(cum_ret + (float(q_info["q90"]) - q50) * eff_vol)

        rows.append(
            {
                "horizon_step": step,
                "date": pd.Timestamp(next_date),
                "p10_usd": round(p10, 2),
                "p25_usd": round(p25, 2),
                "p50_usd": round(p50, 2),
                "p75_usd": round(p75, 2),
                "p90_usd": round(p90, 2),
                "naive_usd": round(base_spot, 2),
                "delta_vs_spot_pct": round((p50 / base_spot - 1.0) * 100.0, 2),
                "band_width_usd": round(p90 - p10, 2),
            }
        )

        # Append predicted close causally for next recursive step
        gap_days = int((next_date - prev_date).days)
        new_row = pd.DataFrame(
            {
                "date": [pd.Timestamp(next_date)],
                "price": [p50],
                "calendar_gap_days": [gap_days],
                "log_return": [pred_ret],
            }
        )
        working = pd.concat([working, new_row], ignore_index=True)
        prev_date = next_date

    return pd.DataFrame(rows)


def simulate_financial_impact(
    forecast_df: pd.DataFrame,
    volume_kbbl_day: float,
    fx_usd_brl: float,
    hedge_floor_usd: float,
    hedge_cap_usd: float,
) -> dict[str, Any]:
    """Translate Brent forecast scenarios into executive revenue and hedge risk KPIs.

    Args:
        forecast_df: Output from `forecast_multi_horizon`.
        volume_kbbl_day: Exposed production/purchasing volume in thousand barrels per day.
        fx_usd_brl: Reference USD/BRL exchange rate.
        hedge_floor_usd: Lower trigger price (USD/bbl) for downside protection.
        hedge_cap_usd: Upper trigger price (USD/bbl) for ceiling/cost cap.
    """
    if forecast_df.empty:
        raise ValueError("DataFrame de previsão vazio para simulação financeira.")
    if volume_kbbl_day <= 0 or fx_usd_brl <= 0:
        raise ValueError("Volume e câmbio devem ser estritamente positivos.")

    n_days = len(forecast_df)
    # 1 kbbl = 1,000 barrels => USD price * kbbl * 1,000 / 1,000,000 = price * kbbl / 1,000 (USD MM)
    rev_p10_usd_mm = float((forecast_df["p10_usd"] * volume_kbbl_day).sum() / 1000.0)
    rev_p50_usd_mm = float((forecast_df["p50_usd"] * volume_kbbl_day).sum() / 1000.0)
    rev_p90_usd_mm = float((forecast_df["p90_usd"] * volume_kbbl_day).sum() / 1000.0)

    downside_at_risk_usd_mm = rev_p50_usd_mm - rev_p10_usd_mm
    upside_potential_usd_mm = rev_p90_usd_mm - rev_p50_usd_mm

    days_below_floor_p10 = int((forecast_df["p10_usd"] < hedge_floor_usd).sum())
    days_above_cap_p90 = int((forecast_df["p90_usd"] > hedge_cap_usd).sum())

    # Terminal Gaussian-equivalent sigma inferred from calibrated P10..P90 (2 * 1.2816 sigma)
    last_row = forecast_df.iloc[-1]
    terminal_p50 = float(last_row["p50_usd"])
    log_sigma = max(
        (math.log(float(last_row["p90_usd"])) - math.log(float(last_row["p10_usd"]))) / (2.0 * 1.28155),
        1e-4,
    )
    z_floor = (math.log(max(hedge_floor_usd, 1e-4)) - math.log(terminal_p50)) / log_sigma
    z_cap = (math.log(max(hedge_cap_usd, 1e-4)) - math.log(terminal_p50)) / log_sigma
    prob_below_floor = 0.5 * (1.0 + math.erf(z_floor / math.sqrt(2.0))) * 100.0
    prob_above_cap = (1.0 - 0.5 * (1.0 + math.erf(z_cap / math.sqrt(2.0)))) * 100.0

    return {
        "horizon_days": n_days,
        "total_volume_kbbl": round(volume_kbbl_day * n_days, 1),
        "revenue_p10_usd_mm": round(rev_p10_usd_mm, 2),
        "revenue_p50_usd_mm": round(rev_p50_usd_mm, 2),
        "revenue_p90_usd_mm": round(rev_p90_usd_mm, 2),
        "revenue_p10_brl_mm": round(rev_p10_usd_mm * fx_usd_brl, 2),
        "revenue_p50_brl_mm": round(rev_p50_usd_mm * fx_usd_brl, 2),
        "revenue_p90_brl_mm": round(rev_p90_usd_mm * fx_usd_brl, 2),
        "downside_at_risk_usd_mm": round(downside_at_risk_usd_mm, 2),
        "downside_at_risk_brl_mm": round(downside_at_risk_usd_mm * fx_usd_brl, 2),
        "upside_potential_usd_mm": round(upside_potential_usd_mm, 2),
        "days_p10_below_floor": days_below_floor_p10,
        "days_p90_above_cap": days_above_cap_p90,
        "prob_terminal_below_floor_pct": round(prob_below_floor, 1),
        "prob_terminal_above_cap_pct": round(prob_above_cap, 1),
        "terminal_p50_usd": round(terminal_p50, 2),
        "terminal_p10_usd": round(float(last_row["p10_usd"]), 2),
        "terminal_p90_usd": round(float(last_row["p90_usd"]), 2),
    }
