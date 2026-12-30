"""Centralized configuration for data paths, feature engineering, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_PATH: Path = PROJECT_ROOT / "serie_EIA366_PBRENT366.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_MODEL_VERSION: str = "v1"
RANDOM_SEED: int = 42


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for strictly causal temporal feature generation."""

    return_lags: tuple[int, ...] = (1, 2, 3, 5, 10)
    momentum_windows: tuple[int, ...] = (5, 10, 21, 63)
    volatility_windows: tuple[int, ...] = (5, 10, 21, 63)
    ma_windows: tuple[int, ...] = (10, 21, 63)
    ewma_span: int = 21
    rsi_window: int = 14
    range_window: int = 63
    max_horizon: int = 15
    feature_window_rows: int = 260


@dataclass(frozen=True)
class WalkForwardConfig:
    """Configuration for expanding-window temporal cross-validation."""

    n_splits: int = 5
    test_size: int = 252
    min_train_size: int = 2000
    mode: str = "expanding"


FEATURE_CONFIG = FeatureConfig()
WALK_FORWARD_CONFIG = WalkForwardConfig()
