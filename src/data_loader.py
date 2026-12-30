"""Data ingestion, quality diagnostics, and strictly causal cleaning for IpeaData Brent."""

from __future__ import annotations

import datetime
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import RAW_DATA_PATH

REQUIRED_RAW_COLUMNS = ("Data", "EIA366_PBRENT366")


@dataclass
class DataQualityReport:
    """Structured audit report capturing raw data anomalies and cleaning decisions."""

    source_file: str
    sha256: str
    raw_rows: int
    raw_start_date: str
    raw_end_date: str
    duplicate_dates: int
    first_valid_date: str
    last_valid_date: str
    leading_nan_count: int
    mid_series_weekday_nan_count: int
    mid_series_weekend_nan_count: int
    weekend_valid_rows_removed: int
    weekend_lag4_duplicate_rate: float
    non_positive_prices_removed: int
    clean_rows: int
    clean_start_date: str
    clean_end_date: str
    min_price_usd: float
    max_price_usd: float
    mean_price_usd: float
    median_price_usd: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return asdict(self)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for artifact lineage."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _estimate_weekend_lag4_duplication(valid_df: pd.DataFrame) -> float:
    """Quantify IpeaData's 2002-2018 weekend artifact where quotes repeat 4 days later."""
    if valid_df.empty:
        return 0.0
    indexed = valid_df.set_index("date")["price"]
    weekend_dates = valid_df.loc[valid_df["date"].dt.dayofweek >= 5, "date"]
    if weekend_dates.empty:
        return 0.0
    matches = 0
    comparable = 0
    for dt in weekend_dates:
        prior = dt - datetime.timedelta(days=4)
        if prior in indexed.index:
            comparable += 1
            if np.isclose(indexed.loc[dt], indexed.loc[prior], atol=1e-6):
                matches += 1
    return round(matches / comparable, 4) if comparable > 0 else 0.0


def load_raw_brent_csv(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw IpeaData Brent CSV handling UTF-8 BOM and reverse chronological order."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Colunas obrigatórias ausentes no CSV: {missing_cols}. "
            f"Encontradas: {list(df.columns)}"
        )

    parsed_dates = pd.to_datetime(df["Data"].astype(str).str.strip(), format="%d/%m/%Y", errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise ValueError(f"Foram encontradas {bad_count} datas inválidas fora do padrão DD/MM/YYYY.")

    prices = pd.to_numeric(df["EIA366_PBRENT366"], errors="coerce")
    out = pd.DataFrame({"date": parsed_dates, "price": prices})
    out = out.sort_values("date", ascending=True).reset_index(drop=True)
    return out


def load_and_clean_brent_data(
    csv_path: Path = RAW_DATA_PATH,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load, audit, and causally clean the IpeaData Brent daily series.

    Cleaning policy (strictly zero future leakage):
    1. Sort ascending by date and assert/deduplicate timestamps keeping last valid record.
    2. Trim leading NaNs prior to the first real EIA quote (1987-05-20) instead of backfilling.
    3. Remove weekend rows to eliminate IpeaData's 2002-2018 shifted-duplicate calendar bug.
    4. Drop market-holiday NaNs rather than interpolating or fabricating flat artificial closes.
    5. Retain `calendar_gap_days` so downstream models explicitly observe weekend/holiday gaps.

    Returns:
        Tuple of (clean_df, quality_report) where clean_df has columns:
        `date`, `price`, `calendar_gap_days`, `log_return`.
    """
    path = Path(csv_path)
    raw = load_raw_brent_csv(path)
    sha256 = compute_file_sha256(path)

    duplicate_dates = int(raw["date"].duplicated().sum())
    if duplicate_dates > 0:
        raw = raw.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    valid_mask = raw["price"].notna()
    if not valid_mask.any():
        raise ValueError("A série não contém cotações numéricas válidas.")

    first_valid_date = raw.loc[valid_mask, "date"].iloc[0]
    last_valid_date = raw.loc[valid_mask, "date"].iloc[-1]

    leading_nans = int((raw["date"] < first_valid_date).sum())
    in_range = raw.loc[(raw["date"] >= first_valid_date) & (raw["date"] <= last_valid_date)].copy()

    mid_nan_mask = in_range["price"].isna()
    mid_weekday_nans = int((mid_nan_mask & (in_range["date"].dt.dayofweek < 5)).sum())
    mid_weekend_nans = int((mid_nan_mask & (in_range["date"].dt.dayofweek >= 5)).sum())

    valid_in_range = in_range.loc[~mid_nan_mask].copy()
    weekend_valid_mask = valid_in_range["date"].dt.dayofweek >= 5
    weekend_valid_removed = int(weekend_valid_mask.sum())
    weekend_lag4_rate = _estimate_weekend_lag4_duplication(valid_in_range)

    clean = valid_in_range.loc[~weekend_valid_mask].copy()
    non_positive_mask = clean["price"] <= 0
    non_positive_removed = int(non_positive_mask.sum())
    clean = clean.loc[~non_positive_mask].copy()

    clean = clean.sort_values("date", ascending=True).reset_index(drop=True)
    clean["calendar_gap_days"] = clean["date"].diff().dt.days.fillna(1).astype(int)
    clean["log_return"] = np.log(clean["price"] / clean["price"].shift(1))

    report = DataQualityReport(
        source_file=path.name,
        sha256=sha256,
        raw_rows=int(len(raw)),
        raw_start_date=raw["date"].iloc[0].strftime("%Y-%m-%d"),
        raw_end_date=raw["date"].iloc[-1].strftime("%Y-%m-%d"),
        duplicate_dates=duplicate_dates,
        first_valid_date=first_valid_date.strftime("%Y-%m-%d"),
        last_valid_date=last_valid_date.strftime("%Y-%m-%d"),
        leading_nan_count=leading_nans,
        mid_series_weekday_nan_count=mid_weekday_nans,
        mid_series_weekend_nan_count=mid_weekend_nans,
        weekend_valid_rows_removed=weekend_valid_removed,
        weekend_lag4_duplicate_rate=weekend_lag4_rate,
        non_positive_prices_removed=non_positive_removed,
        clean_rows=int(len(clean)),
        clean_start_date=clean["date"].iloc[0].strftime("%Y-%m-%d"),
        clean_end_date=clean["date"].iloc[-1].strftime("%Y-%m-%d"),
        min_price_usd=round(float(clean["price"].min()), 4),
        max_price_usd=round(float(clean["price"].max()), 4),
        mean_price_usd=round(float(clean["price"].mean()), 4),
        median_price_usd=round(float(clean["price"].median()), 4),
    )

    return clean, report
