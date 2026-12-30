"""Reproducible training CLI: walk-forward evaluation, calibration, and artifact export."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_MODEL_VERSION,
    FEATURE_CONFIG,
    MODELS_DIR,
    RAW_DATA_PATH,
    WALK_FORWARD_CONFIG,
)
from src.data_loader import load_and_clean_brent_data
from src.features import build_supervised_dataset
from src.modeling import (
    LightGBMForecaster,
    build_candidate_models,
    calibrate_horizon_uncertainty,
)
from src.validation import (
    compute_forecast_metrics,
    generate_walk_forward_splits,
    run_stationarity_tests,
)


def _slugify_model_name(name: str) -> str:
    """Create a clean column-safe identifier from a model display name."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in name)
    return "_".join(part for part in cleaned.split("_") if part)


def run_training_pipeline(
    csv_path: Path = RAW_DATA_PATH,
    version: str = DEFAULT_MODEL_VERSION,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Execute end-to-end Brent forecasting pipeline and export versioned artifacts.

    Steps:
        1. Ingest and causally clean raw IpeaData CSV.
        2. Run ADF/KPSS stationarity diagnostics on price level vs. log-returns.
        3. Construct strictly causal supervised dataset (t -> t+1).
        4. Run expanding walk-forward validation across baselines and 3+ model families.
        5. Select champion model among trained families by aggregate OOS RMSE.
        6. Calibrate heteroskedasticity-aware multi-horizon uncertainty bands OOS.
        7. Refit champion on full history and persist versioned artifacts.

    Returns:
        Summary dictionary with champion name, metrics, and artifact directory path.
    """
    clean_df, quality_report = load_and_clean_brent_data(csv_path)
    stationarity = run_stationarity_tests(clean_df)
    supervised_df, feature_cols = build_supervised_dataset(clean_df, config=FEATURE_CONFIG)
    splits = generate_walk_forward_splits(supervised_df, config=WALK_FORWARD_CONFIG)

    # Base OOS audit table aligned across all folds
    oos_frames: list[pd.DataFrame] = []
    for split in splits:
        fold_frame = supervised_df.iloc[split.test_idx][
            ["date", "target_date", "price", "target_price", "target_return", "ewma_vol_21d"]
        ].copy()
        fold_frame["fold_id"] = split.fold_id
        oos_frames.append(fold_frame)
    backtest_df = pd.concat(oos_frames, axis=0, ignore_index=True)

    # Evaluate every candidate model strictly inside each temporal fold
    prototypes = build_candidate_models()
    model_results: list[dict[str, Any]] = []
    per_fold_results: list[dict[str, Any]] = []
    naive_fold_rmse: dict[int, float] = {}
    naive_overall_rmse: float | None = None

    for proto in prototypes:
        slug = _slugify_model_name(proto.name)
        all_pred_returns: list[np.ndarray] = []
        all_pred_prices: list[np.ndarray] = []
        fold_metrics_list: list[dict[str, Any]] = []

        for split in splits:
            # Fresh model instance per fold to guarantee zero state leakage
            fresh_model = type(proto)()
            X_train = supervised_df.iloc[split.train_idx][feature_cols]
            y_train = supervised_df.iloc[split.train_idx]["target_return"]
            train_ret_series = supervised_df.iloc[split.train_idx]["ret_1d"]

            X_test = supervised_df.iloc[split.test_idx][feature_cols]
            prev_price = supervised_df.iloc[split.test_idx]["price"].to_numpy(dtype=float)
            y_true_price = supervised_df.iloc[split.test_idx]["target_price"].to_numpy(dtype=float)

            fresh_model.fit(X_train, y_train, train_returns_series=train_ret_series)
            pred_ret = fresh_model.predict_return(X_test)
            pred_price = prev_price * np.exp(pred_ret)

            all_pred_returns.append(pred_ret)
            all_pred_prices.append(pred_price)

            ref_naive_rmse = naive_fold_rmse.get(split.fold_id)
            f_metrics = compute_forecast_metrics(
                y_true_price=y_true_price,
                y_pred_price=pred_price,
                prev_price=prev_price,
                naive_rmse=ref_naive_rmse,
            )
            if proto.name == "Naive (Random Walk)":
                naive_fold_rmse[split.fold_id] = f_metrics["rmse_usd"]
                f_metrics["theils_u"] = 1.0

            fold_entry = {
                "model": proto.name,
                "family": proto.family,
                "fold_id": split.fold_id,
                "test_start": split.test_start,
                "test_end": split.test_end,
                **f_metrics,
            }
            fold_metrics_list.append(fold_entry)
            per_fold_results.append(fold_entry)

        concat_pred_ret = np.concatenate(all_pred_returns)
        concat_pred_price = np.concatenate(all_pred_prices)

        backtest_df[f"pred_ret_{slug}"] = concat_pred_ret
        backtest_df[f"pred_price_{slug}"] = concat_pred_price

        overall_metrics = compute_forecast_metrics(
            y_true_price=backtest_df["target_price"].to_numpy(dtype=float),
            y_pred_price=concat_pred_price,
            prev_price=backtest_df["price"].to_numpy(dtype=float),
            naive_rmse=naive_overall_rmse,
        )
        if proto.name == "Naive (Random Walk)":
            naive_overall_rmse = overall_metrics["rmse_usd"]
            overall_metrics["theils_u"] = 1.0

        model_results.append(
            {
                "model": proto.name,
                "slug": slug,
                "family": proto.family,
                "description": proto.description,
                **overall_metrics,
                "rmse_std_across_folds": round(
                    float(np.std([m["rmse_usd"] for m in fold_metrics_list])), 4
                ),
            }
        )

    # Select champion among trained model families (excluding pure Baselines)
    trained_candidates = [res for res in model_results if res["family"] != "Baseline"]
    trained_candidates.sort(key=lambda item: (item["rmse_usd"], item["mae_usd"]))
    champion_summary = trained_candidates[0]
    champion_name = champion_summary["model"]
    champion_slug = champion_summary["slug"]

    # Refit champion on the full cleaned supervised dataset for production inference
    champion_proto = next(m for m in prototypes if m.name == champion_name)
    champion_model = type(champion_proto)()
    champion_model.fit(
        supervised_df[feature_cols],
        supervised_df["target_return"],
        train_returns_series=supervised_df["ret_1d"],
    )

    # Also fit LightGBM on full data to provide interpretable gain feature importances
    if isinstance(champion_model, LightGBMForecaster):
        feature_importances = champion_model.get_feature_importance()
    else:
        lgb_diag = LightGBMForecaster()
        lgb_diag.fit(supervised_df[feature_cols], supervised_df["target_return"])
        feature_importances = lgb_diag.get_feature_importance()

    # Calibrate OOS volatility-scaled uncertainty bands
    uncertainty_calibration = calibrate_horizon_uncertainty(
        backtest_df=backtest_df,
        clean_df=clean_df,
        champion_col=f"pred_ret_{champion_slug}",
        max_horizon=FEATURE_CONFIG.max_horizon,
    )

    # Persist versioned artifacts
    version_dir = Path(models_dir) / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(champion_model, version_dir / "champion_model.joblib")

    feature_window_df = clean_df.tail(FEATURE_CONFIG.feature_window_rows).reset_index(drop=True)
    feature_window_df.to_parquet(version_dir / "feature_window.parquet", index=False)
    clean_df.to_parquet(version_dir / "historical_series.parquet", index=False)
    backtest_df.to_parquet(version_dir / "backtest_predictions.parquet", index=False)

    fold_boundaries = [
        {
            "fold_id": s.fold_id,
            "train_start": s.train_start,
            "train_end": s.train_end,
            "train_rows": int(len(s.train_idx)),
            "test_start": s.test_start,
            "test_end": s.test_end,
            "test_rows": int(len(s.test_idx)),
        }
        for s in splits
    ]

    metrics_payload = {
        "version": version,
        "champion_model": champion_name,
        "champion_slug": champion_slug,
        "champion_family": champion_summary["family"],
        "naive_baseline_rmse_usd": naive_overall_rmse,
        "walk_forward_config": {
            "mode": WALK_FORWARD_CONFIG.mode,
            "n_splits": WALK_FORWARD_CONFIG.n_splits,
            "test_size_trading_days": WALK_FORWARD_CONFIG.test_size,
            "total_oos_observations": int(len(backtest_df)),
        },
        "fold_boundaries": fold_boundaries,
        "model_comparison": model_results,
        "per_fold_metrics": per_fold_results,
        "stationarity_tests": stationarity,
        "data_quality_report": quality_report.to_dict(),
        "feature_importance_gain": feature_importances,
    }
    (version_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metadata_payload = {
        "version": version,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "source_file": quality_report.source_file,
        "source_sha256": quality_report.sha256,
        "train_start_date": quality_report.clean_start_date,
        "train_end_date": quality_report.clean_end_date,
        "clean_observations": quality_report.clean_rows,
        "supervised_observations": int(len(supervised_df)),
        "champion_model": champion_name,
        "champion_slug": champion_slug,
        "champion_family": champion_summary["family"],
        "champion_description": champion_summary["description"],
        "champion_hyperparameters": champion_model.get_hyperparameters(),
        "selection_criterion": (
            "Menor RMSE agregado fora da amostra (walk-forward 5 folds, 1.260 pregões OOS) "
            "entre as famílias treinadas, auditado contra Random Walk (Theil's U)."
        ),
        "feature_columns": feature_cols,
        "feature_window_rows": int(len(feature_window_df)),
        "uncertainty_calibration": uncertainty_calibration,
    }
    (version_dir / "metadata.json").write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "version_dir": str(version_dir),
        "champion_model": champion_name,
        "champion_metrics": champion_summary,
        "naive_rmse_usd": naive_overall_rmse,
        "model_comparison": model_results,
    }


def main() -> None:
    """CLI entry point for reproducible model training."""
    parser = argparse.ArgumentParser(
        description="Treina e valida modelos de previsão do petróleo Brent (IpeaData)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=RAW_DATA_PATH,
        help="Caminho para o CSV bruto do IpeaData.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=DEFAULT_MODEL_VERSION,
        help="Identificador de versão do artefato em models/.",
    )
    args = parser.parse_args()

    result = run_training_pipeline(csv_path=args.data, version=args.version)
    print(f"\n[OK] Artefatos salvos em: {result['version_dir']}")
    print(f"[OK] Modelo campeão selecionado: {result['champion_model']}")
    print("\nResumo Walk-Forward OOS (1.260 pregões, 5 folds):")
    table = pd.DataFrame(result["model_comparison"])[
        ["model", "family", "rmse_usd", "mae_usd", "mape_pct", "directional_accuracy_pct", "theils_u"]
    ]
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
