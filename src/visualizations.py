"""Publication-quality matplotlib visualizations for the Netflix EDA & PDF reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.analysis import explode_column
from src.cleaning import simulate_legacy_pipeline

# Editorial color palette (high contrast, colorblind-friendly, print-safe)
PALETTE = {
    "crimson": "#C81D25",     # Primary Netflix-inspired accent (Movies / Alert)
    "navy": "#1B365D",        # Deep editorial navy (TV Shows / Primary)
    "teal": "#0E7C7B",        # Secondary accent (Fresh / Positive)
    "amber": "#D97706",       # Highlight / Caution
    "slate": "#475569",       # Muted neutral
    "light_gray": "#E2E8F0",  # Grid / subtle fills
    "bg": "#FFFFFF",
    "ink": "#0F172A",
}


def _apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["ink"],
            "axes.labelsize": 9.5,
            "axes.labelcolor": PALETTE["slate"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "legend.frameon": False,
            "legend.fontsize": 8.5,
        }
    )


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_legacy_bias_audit(
    raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, out_path: Path
) -> Path:
    """Figure 1: Quantifies how legacy dropna() + z-score destroyed TV Show representation."""
    _apply_editorial_style()
    legacy = simulate_legacy_pipeline(raw_df)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel A: Format share comparison
    labels = ["Cleaned Pipeline\n(n = 8,803 | 99.95% kept)", "Legacy Pipeline\n(n = 5,186 | 58.9% kept)"]
    movie_pcts = [
        (cleaned_df["type"] == "Movie").mean() * 100,
        (legacy["type"] == "Movie").mean() * 100,
    ]
    tv_pcts = [
        (cleaned_df["type"] == "TV Show").mean() * 100,
        (legacy["type"] == "TV Show").mean() * 100,
    ]
    y = np.arange(len(labels))
    bar_h = 0.52

    ax1.barh(y, movie_pcts, height=bar_h, color=PALETTE["crimson"], label="Movies")
    ax1.barh(y, tv_pcts, left=movie_pcts, height=bar_h, color=PALETTE["navy"], label="TV Shows")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9, fontweight="bold", color=PALETTE["ink"])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_xlabel("Share of Retained Catalog")
    ax1.set_title("A. Catalog Format Mix: Fixed vs. Legacy Pipeline", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    _despine(ax1)

    for i, (mp, tp) in enumerate(zip(movie_pcts, tv_pcts)):
        ax1.text(mp / 2, i, f"{mp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        if tp >= 10:
            ax1.text(mp + tp / 2, i, f"{tp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        else:
            ax1.annotate(
                f"{tp:.1f}% TV Shows\n(94.5% erased!)",
                xy=(mp + tp / 2, i - bar_h / 2),
                xytext=(84, 0.50),
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=PALETTE["crimson"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=PALETTE["crimson"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2, connectionstyle="arc3,rad=-0.15"),
            )
    ax1.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, -0.26))

    # Panel B: Structural missingness by field & content type
    fields = ["director", "country", "cast", "date_added"]
    field_labels = ["Director", "Country", "Cast", "Date Added"]
    m_na = [raw_df.loc[raw_df["type"] == "Movie", c].isna().mean() * 100 for c in fields]
    tv_na = [raw_df.loc[raw_df["type"] == "TV Show", c].isna().mean() * 100 for c in fields]
    x = np.arange(len(fields))
    w = 0.36

    b1 = ax2.bar(x - w / 2, m_na, width=w, color=PALETTE["crimson"], label="Movies")
    b2 = ax2.bar(x + w / 2, tv_na, width=w, color=PALETTE["navy"], label="TV Shows")
    ax2.set_xticks(x)
    ax2.set_xticklabels(field_labels, fontsize=9, fontweight="bold", color=PALETTE["ink"])
    ax2.set_ylim(0, 108)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Missing Values (%)")
    ax2.set_title("B. Root Cause: Structural Missingness (Non-MCAR)", loc="left", pad=10)
    ax2.grid(axis="x", visible=False)
    _despine(ax2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.3:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.8,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color=PALETTE["ink"],
                )
    ax2.legend(loc="upper right")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_growth_and_censoring(cleaned_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 2: Annual catalog additions vs. right-censoring corrected Jan-Aug pace."""
    _apply_editorial_style()
    dated = cleaned_df[cleaned_df["date_added"].notna()].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Annual stacked additions 2015-2021 + annualized 2021 cap
    yrs = list(range(2015, 2022))
    ann = (
        dated[dated["year_added"].isin(yrs)]
        .groupby(["year_added", "type"])
        .size()
        .unstack(fill_value=0)
        .reindex(yrs, fill_value=0)
    )
    x = np.arange(len(yrs))
    ax1.bar(x, ann["Movie"], color=PALETTE["crimson"], label="Movies", width=0.6)
    ax1.bar(x, ann["TV Show"], bottom=ann["Movie"], color=PALETTE["navy"], label="TV Shows", width=0.6)

    # Annualized 2021 extension (Sep 25 = day 268 of 365)
    actual_2021 = int(ann.loc[2021].sum())
    ann_2021 = round(actual_2021 * (365.0 / 268.0))
    ax1.bar(
        x[-1],
        ann_2021 - actual_2021,
        bottom=actual_2021,
        width=0.6,
        facecolor="none",
        edgecolor=PALETTE["amber"],
        hatch="///",
        linewidth=1.5,
        label="2021 Annualized Pace (~2,040)",
    )

    for i, yr in enumerate(yrs):
        tot = int(ann.loc[yr].sum())
        if yr == 2021:
            ax1.text(i, actual_2021 - 75, f"{tot:,}\n(YTD)", ha="center", va="top", color="white", fontsize=8.0, fontweight="bold")
            ax1.text(i, ann_2021 + 45, f"~{ann_2021:,}", ha="center", va="bottom", color=PALETTE["amber"], fontsize=8.8, fontweight="bold")
        else:
            ax1.text(i, tot + 40, f"{tot:,}", ha="center", va="bottom", color=PALETTE["ink"], fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(y) + ("*" if y == 2021 else "") for y in yrs], fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("*2021 snapshot ends Sept 25, 2021 (268 of 365 days)", fontsize=8.3, color=PALETTE["slate"])
    ax1.set_ylim(0, 2380)
    ax1.set_ylabel("Titles Added")
    ax1.set_title("A. Annual Additions & 2021 Cutoff Illusion", loc="left", pad=10)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", fontsize=8.2)
    _despine(ax1)

    # Panel B: Comparable Jan-Aug 8-month window (2017-2021) + TV Share line
    comp_yrs = [2017, 2018, 2019, 2020, 2021]
    sub = dated[(dated["year_added"].isin(comp_yrs)) & (dated["month_added"] <= 8)]
    piv = sub.groupby(["year_added", "type"]).size().unstack(fill_value=0).reindex(comp_yrs)
    totals = piv.sum(axis=1)
    tv_share = piv["TV Show"] / totals * 100.0
    yoy_20 = (totals.loc[2021] - totals.loc[2020]) / totals.loc[2020] * 100.0
    yoy_19 = (totals.loc[2021] - totals.loc[2019]) / totals.loc[2019] * 100.0

    xc = np.arange(len(comp_yrs))
    colors = [PALETTE["slate"]] * 4 + [PALETTE["teal"]]
    bars = ax2.bar(xc, totals, width=0.55, color=colors, alpha=0.9)
    for bar, tot in zip(bars, totals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            tot + 28,
            f"{int(tot):,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax2.annotate(
        f"+{yoy_20:.1f}% vs. 2020\n(+{yoy_19:.1f}% vs. 2019)",
        xy=(4, totals.loc[2021]),
        xytext=(2.15, 1515),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
    )

    ax2_r = ax2.twinx()
    ax2_r.plot(xc, tv_share, color=PALETTE["navy"], marker="o", linewidth=2.2, markersize=6, label="TV Show Share (%)")
    for xi, ts in zip(xc, tv_share):
        ax2_r.text(
            xi,
            ts - 3.6 if xi >= 2 else ts + 2.4,
            f"{ts:.1f}%",
            ha="center",
            va="center",
            color=PALETTE["navy"],
            fontsize=7.9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        )
    ax2_r.set_ylim(0, 50)
    ax2_r.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2_r.set_ylabel("TV Show Share (Jan–Aug)", color=PALETTE["navy"])
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    ax2.set_xticks(xc)
    ax2.set_xticklabels([str(y) for y in comp_yrs], fontweight="bold", color=PALETTE["ink"])
    ax2.set_ylim(0, 1680)
    ax2.set_ylabel("Jan–Aug Titles Added")
    ax2.set_title("B. True Growth: Jan–Aug Apples-to-Apples", loc="left", pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_release_cadence_fingerprint(cleaned_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 3: Distinct drop calendars for Fresh Originals vs. Licensed Back-Catalog."""
    _apply_editorial_style()
    dated = cleaned_df[cleaned_df["date_added"].notna()].copy()
    fresh = dated[dated["catalog_lag_years"] == 0]
    back = dated[dated["catalog_lag_years"] >= 2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))

    # Panel A: Day of month distribution
    days = np.arange(1, 32)
    f_dom = fresh["day_added"].value_counts(normalize=True).reindex(days, fill_value=0) * 100
    b_dom = back["day_added"].value_counts(normalize=True).reindex(days, fill_value=0) * 100

    ax1.plot(days, b_dom, color=PALETTE["crimson"], linewidth=2.2, marker="o", markersize=3.5, label="Back-Catalog (2+ yr lag)")
    ax1.plot(days, f_dom, color=PALETTE["teal"], linewidth=2.2, marker="s", markersize=3.5, label="Fresh Releases (Same-year)")
    ax1.fill_between(days, b_dom, alpha=0.12, color=PALETTE["crimson"])
    ax1.fill_between(days, f_dom, alpha=0.12, color=PALETTE["teal"])
    ax1.annotate(
        f"Day 1: {b_dom.loc[1]:.1f}%\n(Monthly licensing drops)",
        xy=(1, b_dom.loc[1]),
        xytext=(6.5, 33.5),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )
    ax1.annotate(
        f"Day 15: {b_dom.loc[15]:.1f}%",
        xy=(15, b_dom.loc[15]),
        xytext=(18, 17),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.1),
    )
    ax1.set_xticks([1, 5, 10, 15, 20, 25, 31])
    ax1.set_ylim(0, 43)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_xlabel("Day of Month Added")
    ax1.set_ylabel("Share of Additions")
    ax1.set_title("A. Monthly Licensing Drops (1st & 15th Spikes)", loc="left", pad=10)
    ax1.legend(loc="upper right")
    _despine(ax1)

    # Panel B: Day of week distribution
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_short = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    f_dow = fresh["day_of_week_added"].value_counts(normalize=True).reindex(dow_order, fill_value=0) * 100
    b_dow = back["day_of_week_added"].value_counts(normalize=True).reindex(dow_order, fill_value=0) * 100

    x = np.arange(len(dow_order))
    w = 0.37
    ax2.bar(x - w / 2, b_dow, width=w, color=PALETTE["crimson"], label="Back-Catalog (2+ yr lag)")
    ax2.bar(x + w / 2, f_dow, width=w, color=PALETTE["teal"], label="Fresh Releases (Same-year)")

    ax2.annotate(
        f"Friday: {f_dow.loc['Friday']:.1f}%\n(2.3x back-catalog)",
        xy=(4 + w / 2, f_dow.loc["Friday"]),
        xytext=(5.55, 36.5),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=PALETTE["teal"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(dow_short, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlim(-0.6, 6.7)
    ax2.set_ylim(0, 50)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Day of Week Added")
    ax2.set_ylabel("Share of Additions")
    ax2.set_title("B. Weekend Binge Slate (Friday Fresh Launches)", loc="left", pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left")
    _despine(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_country_specialization(cleaned_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 4: Top 12 countries by volume and Movie vs. TV Show specialization."""
    _apply_editorial_style()
    c_exp = explode_column(cleaned_df, "country", "country_item")
    top12 = c_exp["country_item"].value_counts().head(12).index
    sub = c_exp[c_exp["country_item"].isin(top12)]
    ct = pd.crosstab(sub["country_item"], sub["type"])
    ct["Total"] = ct.sum(axis=1)
    ct["TV_Pct"] = ct["TV Show"] / ct["Total"] * 100.0
    ct = ct.sort_values("Total", ascending=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 4.4), sharey=True, gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    y = np.arange(len(ct))

    # Left: Volume stacked bars
    ax1.barh(y, ct["Movie"], color=PALETTE["crimson"], label="Movies", height=0.68)
    ax1.barh(y, ct["TV Show"], left=ct["Movie"], color=PALETTE["navy"], label="TV Shows", height=0.68)
    for i, (_, row) in enumerate(ct.iterrows()):
        ax1.text(row["Total"] + 45, i, f"{int(row['Total']):,}", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["ink"])

    ax1.set_yticks(y)
    ax1.set_yticklabels(ct.index, fontsize=9, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlim(0, 4250)
    ax1.set_xlabel("Credited Titles (Multi-Country Credits Exploded)")
    ax1.set_title("A. Top 12 Producing Countries by Volume", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right")
    _despine(ax1)

    # Right: TV Show Share %
    bar_colors = [
        PALETTE["navy"] if p >= 50 else (PALETTE["teal"] if p >= 30 else PALETTE["slate"])
        for p in ct["TV_Pct"]
    ]
    ax2.barh(y, ct["TV_Pct"], color=bar_colors, height=0.68)
    ax2.axvline(30.4, color=PALETTE["amber"], linestyle="--", linewidth=1.3, label="Catalog Avg (30.4%)")
    for i, p in enumerate(ct["TV_Pct"]):
        ax2.text(p + 1.5, i, f"{p:.1f}%", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["ink"])

    ax2.set_xlim(0, 92)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("TV Show Share of Country's Catalog")
    ax2.set_title("B. Format Specialization (TV Show %)", loc="left", pad=10)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right")
    _despine(ax2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_runtime_and_seasons(cleaned_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 5: Movie runtime divergence by country & TV Show season longevity."""
    _apply_editorial_style()
    movies = cleaned_df[cleaned_df["type"] == "Movie"].copy()
    tv = cleaned_df[cleaned_df["type"] == "TV Show"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Movie Runtime Median & IQR across top 10 countries
    top10 = (
        movies.loc[movies["primary_country"] != "Unknown", "primary_country"]
        .value_counts()
        .head(10)
        .index
    )
    stats_c = (
        movies[movies["primary_country"].isin(top10)]
        .groupby("primary_country")["duration_minutes"]
        .agg(
            q25=lambda s: s.quantile(0.25),
            med="median",
            q75=lambda s: s.quantile(0.75),
            n="count",
        )
        .sort_values("med", ascending=True)
    )
    y = np.arange(len(stats_c))
    ax1.hlines(y, stats_c["q25"], stats_c["q75"], color=PALETTE["slate"], linewidth=3.0, alpha=0.65, label="IQR (25th–75th pct)")
    dot_colors = [PALETTE["crimson"] if c == "India" else (PALETTE["navy"] if c == "United States" else PALETTE["teal"]) for c in stats_c.index]
    ax1.scatter(stats_c["med"], y, color=dot_colors, s=65, zorder=4, label="Median Runtime")
    ax1.axvline(movies["duration_minutes"].median(), color=PALETTE["amber"], linestyle="--", linewidth=1.2, label=f"Global Median ({movies['duration_minutes'].median():.0f} min)")

    for i, (country, row) in enumerate(stats_c.iterrows()):
        ax1.text(row["q75"] + 2.5, i, f"{row['med']:.0f} min", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["ink"])

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(stats_c.index, stats_c["n"])], fontsize=8.5, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlim(62, 165)
    ax1.set_xlabel("Movie Duration (Minutes)")
    ax1.set_title("A. Movie Runtime by Country (Median & IQR)", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", fontsize=8.0)
    _despine(ax1)

    # Panel B: TV Show season distribution (1, 2, 3, 4, 5+)
    bins = tv["seasons_count"].apply(lambda s: "5+" if s >= 5 else str(int(s)))
    order = ["1", "2", "3", "4", "5+"]
    counts = bins.value_counts().reindex(order, fill_value=0)
    pcts = counts / len(tv) * 100.0
    x = np.arange(len(order))
    c_bars = [PALETTE["navy"], PALETTE["teal"], "#5B8FB9", "#94A3B8", PALETTE["crimson"]]
    bars = ax2.bar(x, pcts, color=c_bars, width=0.58)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 1.5,
            f"{pct:.1f}%\n({int(cnt):,})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1\nSeason", "2\nSeasons", "3\nSeasons", "4\nSeasons", "5+\nSeasons"], fontsize=8.5, fontweight="bold", color=PALETTE["ink"])
    ax2.set_ylim(0, 82)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Share of TV Shows")
    ax2.set_title("B. TV Series Longevity (67% Single-Season)", loc="left", pad=10)
    ax2.grid(axis="x", visible=False)
    _despine(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_maturity_and_missingness_bias(cleaned_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 6: Standardized maturity tiers and the 2021 missing-country international bias."""
    _apply_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Standardized Maturity Tiers by Type
    tiers = ["Adult (17+)", "Teen (13-14+)", "Older Kids / Family", "General / Young Kids", "Unrated / Unknown"]
    tier_colors = [PALETTE["crimson"], PALETTE["amber"], PALETTE["teal"], PALETTE["navy"], "#94A3B8"]
    ct = pd.crosstab(cleaned_df["type"], cleaned_df["maturity_tier"], normalize="index").reindex(
        index=["Movie", "TV Show"], columns=tiers, fill_value=0
    ) * 100.0

    x = np.arange(2)
    bottom = np.zeros(2)
    for tier, col in zip(tiers, tier_colors):
        vals = ct[tier].to_numpy()
        ax1.bar(x, vals, bottom=bottom, width=0.52, color=col, label=tier)
        for i, v in enumerate(vals):
            if v >= 7.5:
                ax1.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Movies\n(n = 6,128)", "TV Shows\n(n = 2,675)"], fontweight="bold", color=PALETTE["ink"])
    ax1.set_ylim(0, 108)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_ylabel("Share of Format")
    ax1.set_title("A. Standardized Audience Maturity Mix", loc="left", pad=10)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)
    _despine(ax1)

    # Panel B: 2021 Country Missingness Surge & International Bias (2017-2021 where n_missing >= 65)
    dated = cleaned_df[cleaned_df["year_added"].between(2017, 2021)].copy()
    yrs = list(range(2017, 2022))
    cna_pct = [dated.loc[dated["year_added"] == y, "has_missing_country"].mean() * 100 for y in yrs]
    intl_kn = [
        dated.loc[(dated["year_added"] == y) & (~dated["has_missing_country"]), "is_international_tagged"].mean() * 100
        for y in yrs
    ]
    intl_na = [
        dated.loc[(dated["year_added"] == y) & (dated["has_missing_country"]), "is_international_tagged"].mean() * 100
        for y in yrs
    ]

    x2 = np.arange(len(yrs))
    ax2.bar(x2, cna_pct, width=0.50, color=[PALETTE["light_gray"]] * 4 + [PALETTE["crimson"]], edgecolor="#94A3B8", linewidth=0.8, label="Missing Country (%)")
    for i, val in enumerate(cna_pct):
        ax2.text(i, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["crimson"] if yrs[i] == 2021 else PALETTE["slate"])

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, intl_na, color=PALETTE["navy"], marker="o", linewidth=2.0, label="Intl-Tagged % (Missing Country)")
    ax2_r.plot(x2, intl_kn, color=PALETTE["teal"], marker="s", linestyle="--", linewidth=1.8, label="Intl-Tagged % (Known Country)")
    ax2_r.set_ylim(25, 82)
    ax2_r.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2_r.set_ylabel("International-Tagged Share", color=PALETTE["navy"])
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    ax2_r.annotate(
        "58.7% vs 41.1%\n(p = 9.0e-9)",
        xy=(4, intl_na[-1]),
        xytext=(2.15, 72.5),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=PALETTE["navy"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.2),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([str(y) for y in yrs], fontweight="bold", color=PALETTE["ink"])
    ax2.set_ylim(0, 34)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Missing Country Rate", color=PALETTE["crimson"])
    ax2.set_title("B. 2021 Metadata Lag Biases Country Trends", loc="left", pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)

    # Combined compact legend below panel B
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, fontsize=7.8)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    figures_dir: str | Path = "reports/figures",
) -> dict[str, Path]:
    """Generate all 6 publication charts and return their file paths."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "legacy_bias": plot_legacy_bias_audit(raw_df, cleaned_df, out_dir / "fig1_legacy_bias_audit.png"),
        "growth_censoring": plot_growth_and_censoring(cleaned_df, out_dir / "fig2_growth_and_censoring.png"),
        "release_cadence": plot_release_cadence_fingerprint(cleaned_df, out_dir / "fig3_release_cadence_fingerprint.png"),
        "country_spec": plot_country_specialization(cleaned_df, out_dir / "fig4_country_specialization.png"),
        "runtime_seasons": plot_runtime_and_seasons(cleaned_df, out_dir / "fig5_runtime_and_seasons.png"),
        "maturity_bias": plot_maturity_and_missingness_bias(cleaned_df, out_dir / "fig6_maturity_and_missingness_bias.png"),
    }
    return paths


if __name__ == "__main__":
    from src.cleaning import clean_netflix_data, load_raw_data

    raw = load_raw_data("netflix_titles.csv")
    clean, _ = clean_netflix_data(raw)
    generated = generate_all_figures(raw, clean)
    for k, p in generated.items():
        print(f"Generated {k}: {p}")
