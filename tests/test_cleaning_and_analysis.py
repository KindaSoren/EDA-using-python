"""Automated data-quality, anti-bias, and statistical integrity tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis import compute_all_metrics
from src.cleaning import clean_netflix_data, load_raw_data

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = REPO_ROOT / "netflix_titles.csv"


@pytest.fixture(scope="module")
def cleaned_bundle():
    raw_df = load_raw_data(RAW_CSV)
    cleaned_df, audit = clean_netflix_data(raw_df)
    metrics = compute_all_metrics(raw_df, cleaned_df, audit)
    return raw_df, cleaned_df, audit, metrics


def test_no_catastrophic_selection_bias(cleaned_bundle):
    raw_df, cleaned_df, audit, _ = cleaned_bundle
    # Must preserve >99.9% of catalog (only 4 exact ingestion duplicates dropped)
    assert len(cleaned_df) == 8803
    assert audit["retention_pct"] > 99.9

    # TV Show share must remain authentic (~30.4%), never collapsed to ~2.8%
    raw_tv_share = (raw_df["type"] == "TV Show").mean()
    clean_tv_share = (cleaned_df["type"] == "TV Show").mean()
    assert abs(raw_tv_share - clean_tv_share) < 0.002
    assert clean_tv_share > 0.30


def test_shifted_duration_in_rating_repaired(cleaned_bundle):
    _, cleaned_df, audit, _ = cleaned_bundle
    assert set(audit["duration_in_rating_repaired"]) == {"s5542", "s5795", "s5814"}
    assert cleaned_df["duration"].isna().sum() == 0
    assert not cleaned_df["rating"].astype(str).str.contains(r"\d+\s*min", regex=True).any()


def test_exact_duplicates_and_excel_titles_fixed(cleaned_bundle):
    _, cleaned_df, audit, _ = cleaned_bundle
    removed_ids = {row["show_id"] for row in audit["exact_duplicates_removed"]}
    assert removed_ids == {"s5965", "s5966", "s5967", "s6530"}
    assert "Oct-01" not in set(cleaned_df["title"])
    assert "October 1" in set(cleaned_df["title"])
    assert not cleaned_df["title"].str.contains("\xa0", regex=False).any()


def test_release_year_unscaled_and_classics_preserved(cleaned_bundle):
    _, cleaned_df, _, _ = cleaned_bundle
    # Authentic calendar years, never scaled into [0, 1] and no z-score deletion of pre-1984 films
    assert cleaned_df["release_year"].min() == 1925
    assert cleaned_df["release_year"].max() == 2021
    assert (cleaned_df["release_year"] <= 1983).sum() > 150


def test_duration_split_by_compatible_units(cleaned_bundle):
    _, cleaned_df, _, _ = cleaned_bundle
    movies = cleaned_df[cleaned_df["type"] == "Movie"]
    tv = cleaned_df[cleaned_df["type"] == "TV Show"]
    assert movies["duration_minutes"].notna().all()
    assert movies["seasons_count"].isna().all()
    assert tv["seasons_count"].notna().all()
    assert tv["duration_minutes"].isna().all()


def test_country_commas_and_whitespace_clean(cleaned_bundle):
    _, cleaned_df, _, _ = cleaned_bundle
    countries = cleaned_df["country"].dropna()
    assert not countries.str.startswith(",").any()
    assert not countries.str.endswith(",").any()
    assert not countries.str.contains(", ,", regex=False).any()


def test_statistical_findings_invariants(cleaned_bundle):
    _, _, _, metrics = cleaned_bundle
    # Comparable Jan-Aug 2021 exceeds 2020 and 2019 (debunking the 2021 crash myth)
    assert metrics["temporal"]["yoy_2021_vs_2020_jan_aug_pct"] > 5.0
    assert metrics["temporal"]["yoy_2021_vs_2019_jan_aug_pct"] > 5.0

    # All 9 statistical tests strongly significant
    assert len(metrics["statistical_tests"]) == 9
    for test_res in metrics["statistical_tests"]:
        assert test_res["p_value"] < 1e-5
