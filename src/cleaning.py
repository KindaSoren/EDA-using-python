"""Principled data cleaning and auditing pipeline for the Netflix Titles dataset.

This module corrects the methodological errors of the legacy notebook:
1. Preserves rows with structurally missing metadata (e.g., TV Show directors)
   instead of applying blanket ``dropna()`` that introduced catastrophic
   selection bias (previously deleting 94.5% of TV Shows).
2. Repairs 3 column-shift corruption rows where movie durations landed in the
   ``rating`` column (``s5542``, ``s5795``, ``s5814``).
3. Normalizes whitespace and non-breaking spaces (``\\xa0``), repairs 4
   Excel-corrupted date titles (``22-Jul``, ``15-Aug``, ``Feb-09``, ``Oct-01``),
   and removes the 4 exact ingestion duplicates missed by naive
   ``drop_duplicates()``.
4. Cleans malformed leading/trailing commas in multi-valued ``country`` fields.
5. Parses ``date_added`` into proper dates and splits ``duration`` into typed
   movie-minute and TV-season columns without mixing incompatible units.
6. Preserves authentic calendar ``release_year`` values (no invalid Gaussian
   z-score filtering of classic films and no destructive double scaling).
7. Adds transparent audit flags (re-added titles, language variants, negative
   catalog lag, and field-level missingness indicators) instead of silently
   discarding ambiguous records.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXCEL_TITLE_REPAIRS: dict[str, str] = {
    "22-Jul": "22 July",
    "15-Aug": "15 August",
    "Feb-09": "February 9",
    "Oct-01": "October 1",
}

RATING_STANDARDIZATION: dict[str, str] = {
    "UR": "NR",
    "TV-Y7-FV": "TV-Y7",
}

MATURITY_TIER_MAP: dict[str, str] = {
    "TV-MA": "Adult (17+)",
    "R": "Adult (17+)",
    "NC-17": "Adult (17+)",
    "TV-14": "Teen (13-14+)",
    "PG-13": "Teen (13-14+)",
    "TV-PG": "Older Kids / Family",
    "PG": "Older Kids / Family",
    "TV-Y7": "Older Kids / Family",
    "TV-Y7-FV": "Older Kids / Family",
    "TV-G": "General / Young Kids",
    "G": "General / Young Kids",
    "TV-Y": "General / Young Kids",
    "NR": "Unrated / Unknown",
    "UR": "Unrated / Unknown",
}

LANGUAGE_VARIANT_PATTERN = re.compile(
    r"\((?:Hindi|Tamil|Telugu|Malayalam|Spanish|English|Kannada|French|Arabic)"
    r"(?:\s+Version)?\)$",
    flags=re.IGNORECASE,
)


def _clean_comma_list(val: Any) -> Any:
    """Strip whitespace and remove empty items caused by leading/trailing commas."""
    if pd.isna(val):
        return np.nan
    parts = [item.strip() for item in str(val).split(",") if item.strip()]
    return ", ".join(parts) if parts else np.nan


def _first_item(val: Any, default: str = "Unknown") -> str:
    if pd.isna(val):
        return default
    parts = [item.strip() for item in str(val).split(",") if item.strip()]
    return parts[0] if parts else default


def _count_items(val: Any) -> int:
    if pd.isna(val):
        return 0
    return len([item.strip() for item in str(val).split(",") if item.strip()])


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw Netflix CSV without mutating it."""
    return pd.read_csv(csv_path)


def clean_netflix_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and enrich the Netflix catalog dataset without introducing selection bias.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned, typed, and enriched dataset preserving authentic catalog records.
    audit_log : dict[str, Any]
        Structured log of every repair, standardization, and deduplication action.
    """
    df = raw_df.copy(deep=True)
    audit: dict[str, Any] = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
    }

    # 1. Normalize Unicode non-breaking spaces and leading/trailing whitespace.
    whitespace_fixed: dict[str, int] = {}
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        non_null = df[col].notna()
        cleaned = (
            df.loc[non_null, col]
            .astype(str)
            .str.replace("\xa0", " ", regex=False)
            .str.strip()
        )
        changed = int((cleaned != df.loc[non_null, col].astype(str)).sum())
        if changed > 0:
            whitespace_fixed[col] = changed
        df.loc[non_null, col] = cleaned.replace("", np.nan)
    audit["whitespace_cells_fixed"] = whitespace_fixed

    # 2. Repair column-shift corruption where movie durations were placed in `rating`.
    shift_mask = df["duration"].isna() & df["rating"].astype(str).str.fullmatch(
        r"\d+\s*min", na=False
    )
    audit["duration_in_rating_repaired"] = df.loc[shift_mask, "show_id"].tolist()
    df.loc[shift_mask, "duration"] = df.loc[shift_mask, "rating"]
    df.loc[shift_mask, "rating"] = np.nan

    # 3. Repair Excel-corrupted date titles (e.g., "22-Jul" -> "22 July").
    excel_mask = df["title"].isin(EXCEL_TITLE_REPAIRS)
    audit["excel_titles_repaired"] = (
        df.loc[excel_mask, ["show_id", "title"]].to_dict(orient="records")
    )
    df["title"] = df["title"].replace(EXCEL_TITLE_REPAIRS)

    # 4. Clean malformed commas in multi-valued string columns.
    for col in ("country", "listed_in", "director", "cast"):
        before = df[col].copy()
        df[col] = df[col].apply(_clean_comma_list)
        changed = int(((before.fillna("") != df[col].fillna(""))).sum())
        audit[f"{col}_comma_cleaned"] = changed

    # 5. Parse dates cleanly into ISO datetime & calendar features.
    df["date_added"] = pd.to_datetime(
        df["date_added"], format="%B %d, %Y", errors="coerce"
    )
    df["year_added"] = df["date_added"].dt.year.astype("Int64")
    df["month_added"] = df["date_added"].dt.month.astype("Int64")
    df["day_added"] = df["date_added"].dt.day.astype("Int64")
    df["day_of_week_added"] = df["date_added"].dt.day_name()

    # 6. Deduplicate exact ingestion duplicates (same normalized title, type,
    #    release_year, date_added, duration, description). Keep the earlier show_id.
    df["_title_norm"] = df["title"].str.lower().str.strip()
    exact_dup_subset = [
        "type",
        "_title_norm",
        "release_year",
        "date_added",
        "duration",
        "description",
    ]
    exact_dup_mask = df.duplicated(subset=exact_dup_subset, keep="first")
    audit["exact_duplicates_removed"] = df.loc[
        exact_dup_mask, ["show_id", "type", "title", "release_year"]
    ].to_dict(orient="records")
    df = df.loc[~exact_dup_mask].copy()

    # 7. Flag (do not silently drop) re-added duplicate listings and language variants.
    readd_subset = ["type", "_title_norm", "release_year", "duration"]
    readd_groups = df.duplicated(subset=readd_subset, keep=False)
    df["is_readded_title"] = readd_groups
    audit["readded_title_rows_flagged"] = int(readd_groups.sum())

    df["is_language_variant"] = df["title"].str.contains(
        LANGUAGE_VARIANT_PATTERN, na=False
    )
    audit["language_variant_rows_flagged"] = int(df["is_language_variant"].sum())
    df = df.drop(columns=["_title_norm"])

    # 8. Split duration into compatible typed columns (never mix minutes & seasons).
    extracted = df["duration"].str.extract(r"^(?P<val>\d+)\s*(?P<unit>min|Seasons?)$")
    df["duration_value"] = pd.to_numeric(extracted["val"], errors="coerce").astype("Int64")
    df["duration_unit"] = extracted["unit"].replace({"Seasons": "Season"})
    df["duration_minutes"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["seasons_count"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    movie_mask = df["type"] == "Movie"
    tv_mask = df["type"] == "TV Show"
    df.loc[movie_mask, "duration_minutes"] = df.loc[movie_mask, "duration_value"]
    df.loc[tv_mask, "seasons_count"] = df.loc[tv_mask, "duration_value"]

    # 9. Standardize ratings while retaining original rating column.
    df["rating_standardized"] = (
        df["rating"].replace(RATING_STANDARDIZATION).fillna("Unknown")
    )
    df["maturity_tier"] = df["rating"].map(MATURITY_TIER_MAP).fillna("Unrated / Unknown")

    # 10. Derive catalog lag, geography, and genre features.
    df["release_year"] = df["release_year"].astype("Int64")
    df["catalog_lag_years"] = (df["year_added"] - df["release_year"]).astype("Int64")
    df["is_negative_lag"] = (df["catalog_lag_years"] < 0).fillna(False)
    audit["negative_lag_rows_flagged"] = int(df["is_negative_lag"].sum())

    df["primary_country"] = df["country"].apply(_first_item)
    df["country_count"] = df["country"].apply(_count_items).astype("Int64")
    df["is_coproduction"] = df["country_count"] > 1

    df["primary_genre"] = df["listed_in"].apply(_first_item)
    df["genre_count"] = df["listed_in"].apply(_count_items).astype("Int64")
    df["is_international_tagged"] = df["listed_in"].str.contains(
        r"International|British|Korean|Spanish-Language|Anime",
        case=False,
        na=False,
    )

    # 11. Explicit missingness audit indicators for transparency.
    df["has_missing_director"] = df["director"].isna()
    df["has_missing_cast"] = df["cast"].isna()
    df["has_missing_country"] = df["country"].isna()
    df["has_missing_date_added"] = df["date_added"].isna()

    # Format date_added back to clean ISO date string for CSV portability.
    df["date_added"] = df["date_added"].dt.strftime("%Y-%m-%d")

    df = df.reset_index(drop=True)
    audit["cleaned_rows"] = int(len(df))
    audit["cleaned_columns"] = int(df.shape[1])
    audit["retention_pct"] = round(len(df) / audit["raw_rows"] * 100.0, 2)
    return df, audit


def simulate_legacy_pipeline(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the original notebook's destructive cleaning steps for audit comparison."""
    from scipy import stats

    legacy = raw_df.copy(deep=True)
    legacy = legacy.dropna().drop_duplicates()
    z_scores = np.abs(stats.zscore(legacy["release_year"]))
    legacy = legacy.loc[z_scores < 3].copy()
    return legacy


def run_cleaning_cli(
    raw_path: str | Path = "netflix_titles.csv",
    output_path: str | Path = "cleaned_data_netflix.csv",
) -> dict[str, Any]:
    """Load raw CSV, clean it, save to output_path, and return audit log."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, audit = clean_netflix_data(raw_df)
    cleaned_df.to_csv(output_path, index=False)
    return audit


if __name__ == "__main__":
    import json

    log = run_cleaning_cli()
    print(json.dumps(log, indent=2))
