"""Automated test suite for data quality, anti-leakage guarantees, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_MODEL_VERSION, FEATURE_CONFIG, MODELS_DIR, PROJECT_ROOT, RAW_DATA_PATH
from src.data_loader import load_and_clean_brent_data
from src.features import build_feature_frame, build_supervised_dataset
from src.inference import (
    forecast_multi_horizon,
    get_market_regime_snapshot,
    load_model_bundle,
    simulate_financial_impact,
)
from src.validation import (
    WalkForwardConfig,
    compute_forecast_metrics,
    generate_walk_forward_splits,
    run_stationarity_tests,
)


def test_data_loader_handles_bom_ordering_and_calendar_anomalies() -> None:
    """Verify BOM ingestion, strict chronological order, and weekend artifact removal."""
    clean_df, report = load_and_clean_brent_data(RAW_DATA_PATH)

    assert not clean_df.empty
    assert clean_df["date"].is_monotonic_increasing
    assert clean_df["date"].is_unique
    assert clean_df["price"].notna().all()
    assert (clean_df["price"] > 0).all()
    # Zero weekend observations after removing IpeaData 2002-2018 shifted-duplicate artifact
    assert (clean_df["date"].dt.dayofweek < 5).all()
    assert report.leading_nan_count > 400
    assert report.weekend_valid_rows_removed > 1000
    assert report.weekend_lag4_duplicate_rate > 0.4


def test_feature_engineering_has_zero_future_leakage() -> None:
    """Perturbing future prices must NOT change any feature computed for earlier dates."""
    clean_df, _ = load_and_clean_brent_data(RAW_DATA_PATH)
    sample = clean_df.tail(200).reset_index(drop=True)

    feats_orig, feature_cols = build_feature_frame(sample, config=FEATURE_CONFIG)

    perturbed = sample.copy()
    cutoff = 150
    perturbed.loc[cutoff:, "price"] = perturbed.loc[cutoff:, "price"] * 2.5
    feats_pert, _ = build_feature_frame(perturbed, config=FEATURE_CONFIG)

    pd.testing.assert_frame_equal(
        feats_orig.iloc[:cutoff][feature_cols].reset_index(drop=True),
        feats_pert.iloc[:cutoff][feature_cols].reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_walk_forward_splits_enforce_strict_temporal_order() -> None:
    """Every walk-forward fold must satisfy max(train_date) < min(test_date)."""
    clean_df, _ = load_and_clean_brent_data(RAW_DATA_PATH)
    supervised_df, _ = build_supervised_dataset(clean_df, config=FEATURE_CONFIG)
    splits = generate_walk_forward_splits(
        supervised_df,
        config=WalkForwardConfig(n_splits=5, test_size=252, min_train_size=2000),
    )

    assert len(splits) == 5
    for split in splits:
        assert split.train_idx[-1] < split.test_idx[0]
        assert pd.Timestamp(split.train_end) < pd.Timestamp(split.test_start)
        assert len(split.test_idx) == 252


def test_stationarity_diagnostics_confirm_i1_price_and_i0_returns() -> None:
    """ADF + KPSS must confirm log-returns are stationary while raw prices are not."""
    clean_df, _ = load_and_clean_brent_data(RAW_DATA_PATH)
    diag = run_stationarity_tests(clean_df)
    assert diag["price_level"]["adf_pvalue"] > 0.05 or diag["price_level"]["kpss_pvalue"] < 0.05
    assert diag["log_return"]["adf_pvalue"] < 0.01


def test_forecast_metrics_contract() -> None:
    """Verify metric calculation and Naive Random Walk handling."""
    prev = np.array([80.0, 82.0, 81.0, 84.0])
    y_true = np.array([82.0, 81.0, 84.0, 83.0])
    naive_metrics = compute_forecast_metrics(y_true, prev, prev)
    assert naive_metrics["rmse_usd"] > 0
    assert naive_metrics["active_signal_rate_pct"] == 0.0
    assert naive_metrics["directional_accuracy_pct"] == 50.0


def test_artifacts_and_inference_contract() -> None:
    """Validate saved v1 artifacts, monotonic bands P10<=P50<=P90, and financial simulator."""
    version_dir = Path(MODELS_DIR) / DEFAULT_MODEL_VERSION
    if not version_dir.exists():
        pytest.skip("Artefatos models/v1 ainda não gerados.")

    bundle = load_model_bundle(version=DEFAULT_MODEL_VERSION, models_dir=MODELS_DIR)
    regime = get_market_regime_snapshot(bundle)
    assert regime["spot_price_usd"] > 0
    assert regime["vol_annualized_pct"] > 0

    forecast = forecast_multi_horizon(bundle, horizon=10)
    assert len(forecast) == 10
    assert (forecast["p10_usd"] <= forecast["p25_usd"]).all()
    assert (forecast["p25_usd"] <= forecast["p50_usd"]).all()
    assert (forecast["p50_usd"] <= forecast["p75_usd"]).all()
    assert (forecast["p75_usd"] <= forecast["p90_usd"]).all()
    assert (forecast["p10_usd"] > 0).all()

    shocked = forecast_multi_horizon(bundle, horizon=10, price_shock_pct=10.0, volatility_multiplier=1.5)
    assert shocked["p50_usd"].iloc[0] > forecast["p50_usd"].iloc[0]
    assert shocked["band_width_usd"].iloc[-1] > forecast["band_width_usd"].iloc[-1]

    impact = simulate_financial_impact(
        forecast_df=forecast,
        volume_kbbl_day=100.0,
        fx_usd_brl=5.50,
        hedge_floor_usd=75.0,
        hedge_cap_usd=105.0,
    )
    assert impact["revenue_p10_usd_mm"] <= impact["revenue_p50_usd_mm"] <= impact["revenue_p90_usd_mm"]
    assert 0.0 <= impact["prob_terminal_below_floor_pct"] <= 100.0
    assert 0.0 <= impact["prob_terminal_above_cap_pct"] <= 100.0


def test_streamlit_app_renders_without_errors() -> None:
    """Headless smoke test ensuring app.py boots and renders cleanly in light and dark modes."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Exceção no app Streamlit (modo claro): {at.exception}"
    assert not at.error, f"Erro renderizado no app Streamlit (modo claro): {at.error}"

    # Switch to Dark Mode and confirm zero runtime errors
    at.sidebar.radio[0].set_value("Escuro").run()
    assert not at.exception, f"Exceção no app Streamlit (modo escuro): {at.exception}"
    assert not at.error, f"Erro renderizado no app Streamlit (modo escuro): {at.error}"

