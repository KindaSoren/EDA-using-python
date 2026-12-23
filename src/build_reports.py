"""Generate publication-grade 1-page and 2-page PDF reports from computed metrics and figures.

Uses Playwright's headless Chromium print engine with exact US Letter (8.5in x 11in)
layout containers so each PDF hits its exact page budget with crisp typography and
embedded 300-DPI charts.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "summary_metrics.json"


def _img_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-300:
        return "< 1e-300"
    return f"{p:.1e}"


SHARED_CSS = """
@page {
  size: letter portrait;
  margin: 0;
}
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: #0F172A;
  background: #FFFFFF;
  line-height: 1.35;
}
.page {
  width: 8.5in;
  height: 11in;
  padding: 0.42in 0.48in 0.36in 0.48in;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  page-break-after: always;
  overflow: hidden;
  position: relative;
}
.page:last-child {
  page-break-after: auto;
}
.masthead {
  border-bottom: 2.5px solid #0F172A;
  padding-bottom: 8px;
  margin-bottom: 10px;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
}
.masthead-left .kicker {
  font-size: 8px;
  font-weight: 800;
  letter-spacing: 1.2px;
  text-transform: uppercase;
  color: #C81D25;
  margin-bottom: 2px;
}
.masthead-left h1 {
  font-size: 19px;
  font-weight: 800;
  color: #0F172A;
  letter-spacing: -0.3px;
  line-height: 1.12;
}
.masthead-left .subtitle {
  font-size: 9.2px;
  color: #475569;
  margin-top: 2px;
}
.masthead-right {
  text-align: right;
  font-size: 8px;
  color: #475569;
  line-height: 1.4;
}
.badge {
  display: inline-block;
  background: #0F172A;
  color: #FFFFFF;
  font-size: 7.5px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 3px;
  letter-spacing: 0.5px;
  text-transform: uppercase;
  margin-bottom: 3px;
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
  margin-bottom: 10px;
}
.kpi {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-top: 3px solid #1B365D;
  border-radius: 4px;
  padding: 6px 8px;
}
.kpi.accent-red { border-top-color: #C81D25; }
.kpi.accent-teal { border-top-color: #0E7C7B; }
.kpi.accent-amber { border-top-color: #D97706; }
.kpi .val {
  font-size: 15.5px;
  font-weight: 800;
  color: #0F172A;
  line-height: 1.15;
}
.kpi .lbl {
  font-size: 7.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.4px;
  color: #475569;
  margin-top: 2px;
}
.kpi .delta {
  font-size: 7.5px;
  color: #64748B;
  margin-top: 1px;
}
.sec-title {
  font-size: 10.5px;
  font-weight: 800;
  color: #1B365D;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  border-left: 3.5px solid #C81D25;
  padding-left: 7px;
  margin-bottom: 5px;
}
.fig-box {
  border: 1px solid #E2E8F0;
  border-radius: 4px;
  padding: 4px 6px 3px 6px;
  background: #FFFFFF;
  margin-bottom: 7px;
}
.fig-box img {
  width: 100%;
  height: auto;
  display: block;
}
.fig-cap {
  font-size: 7.4px;
  color: #475569;
  margin-top: 2px;
  line-height: 1.25;
}
.grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.card {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 4px;
  padding: 7px 9px;
}
.card h3 {
  font-size: 9px;
  font-weight: 800;
  color: #0F172A;
  margin-bottom: 4px;
}
ul.tight {
  padding-left: 13px;
  font-size: 8.1px;
  color: #1E293B;
}
ul.tight li {
  margin-bottom: 3px;
  line-height: 1.3;
}
ul.tight li:last-child {
  margin-bottom: 0;
}
.strong-red { color: #C81D25; font-weight: 700; }
.strong-navy { color: #1B365D; font-weight: 700; }
.strong-teal { color: #0E7C7B; font-weight: 700; }
table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.5px;
  margin-bottom: 7px;
}
table.data-table th {
  background: #1B365D;
  color: #FFFFFF;
  font-weight: 700;
  text-align: left;
  padding: 3.5px 5px;
  letter-spacing: 0.2px;
}
table.data-table td {
  padding: 3px 5px;
  border-bottom: 1px solid #E2E8F0;
  vertical-align: top;
  line-height: 1.25;
}
table.data-table tr:nth-child(even) td {
  background: #F8FAFC;
}
.callout {
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  border-left: 3.5px solid #D97706;
  border-radius: 4px;
  padding: 6px 8px;
  font-size: 7.9px;
  color: #1E293B;
  line-height: 1.3;
}
.footer {
  border-top: 1px solid #CBD5E1;
  padding-top: 4px;
  margin-top: 4px;
  display: flex;
  justify-content: space-between;
  font-size: 7.2px;
  color: #64748B;
}
"""


def build_one_pager_html(metrics: dict[str, Any]) -> str:
    b = metrics["bias_audit"]
    t = metrics["temporal"]
    c = metrics["cadence"]
    cp = metrics["content_profile"]
    g = metrics["geography"]

    fig1 = _img_data_uri(FIGURES_DIR / "fig1_legacy_bias_audit.png")
    fig2 = _img_data_uri(FIGURES_DIR / "fig2_growth_and_censoring.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>{SHARED_CSS}
.one-pager-fig img {{ max-height: 2.40in; object-fit: contain; margin: 0 auto; }}
</style>
</head>
<body>
<div class="page">
  <div>
    <div class="masthead">
      <div class="masthead-left">
        <div class="kicker">Executive Summary &bull; One-Page Brief</div>
        <h1>Netflix Catalog EDA: Bias Audit &amp; Strategic Findings</h1>
        <div class="subtitle">Rebuilt pipeline correcting severe selection bias, data corruption, and censoring errors in <code>netflix_titles.csv</code></div>
      </div>
      <div class="masthead-right">
        <div class="badge">Debiased Analysis</div><br/>
        Dataset: US Snapshot through Sep 25, 2021<br/>
        Scope: {b['cleaned_rows']:,} cleaned titles ({b['cleaned_retention_pct']}% retained)
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi accent-red">
        <div class="val">{b['cleaned_rows']:,} <span style="font-size:10px;color:#0E7C7B;">(99.95%)</span></div>
        <div class="lbl">Valid Titles Preserved</div>
        <div class="delta">Legacy dropped 41.1% (3,621 rows)</div>
      </div>
      <div class="kpi">
        <div class="val">{b['type_comparison']['TV Show']['cleaned_pct']:.1f}% TV</div>
        <div class="lbl">True TV Show Share</div>
        <div class="delta">Legacy collapsed to {b['type_comparison']['TV Show']['legacy_pct']:.1f}% (-94.5%)</div>
      </div>
      <div class="kpi accent-teal">
        <div class="val">+{t['yoy_2021_vs_2020_jan_aug_pct']:.1f}% YoY</div>
        <div class="lbl">2021 True Pace (Jan–Aug)</div>
        <div class="delta">~{t['annualized_2021_pace']:,} annualized vs. 1,879 (2020)</div>
      </div>
      <div class="kpi accent-amber">
        <div class="val">{c['fresh_friday_pct']:.1f}% / {c['back_day1_pct']:.1f}%</div>
        <div class="lbl">Fri Fresh vs. Day-1 Library</div>
        <div class="delta">Dual release cadence fingerprint</div>
      </div>
    </div>

    <div class="sec-title">1. Forensic Audit: Eliminating Catastrophic Pipeline Bias &amp; Data Corruption</div>
    <div class="fig-box one-pager-fig">
      <img src="{fig1}" alt="Legacy bias audit" />
      <div class="fig-cap"><strong>Figure 1:</strong> Structural (non-MCAR) missingness in <code>director</code> (91.4% missing for TV Shows vs. 3.1% for Movies; &chi;&sup2; = 6,927, p &lt; 10<sup>-300</sup>) caused the legacy <code>dropna()</code> to erase 94.5% of TV Shows, halving South Korea's share and slashing Reality/Kids TV by &gt;95%.</div>
    </div>

    <div class="grid-2" style="margin-bottom:8px;">
      <div class="card">
        <h3>Key Methodology Fixes Implemented</h3>
        <ul class="tight">
          <li><span class="strong-red">Removed blanket <code>dropna()</code>:</span> Replaced row deletion with explicit missingness audit flags, restoring TV Shows from <strong>2.8% &rarr; 30.4%</strong>.</li>
          <li><span class="strong-red">Eliminated invalid z-score &amp; scaling:</span> Preserved <strong>146 classic films (&le;1983)</strong> deleted by Gaussian z-scoring on left-skewed years (skew = -3.45), and kept integer calendar years instead of redundant <code>StandardScaler &rarr; MinMaxScaler</code>.</li>
          <li><span class="strong-red">Repaired silent raw corruption:</span> Fixed 3 duration-in-rating column shifts (<code>74/84/66 min</code>), 4 Excel-date titles (<code>22-Jul</code>, <code>15-Aug</code>, <code>Feb-09</code>, <code>Oct-01</code>), 4 exact duplicates (incl. <code>\\xa0</code>), 7 malformed country commas, and mixed <code>min</code>/<code>Season</code> units.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Key Strategic Insights</h3>
        <ul class="tight">
          <li><span class="strong-teal">No 2021 slowdown:</span> Snapshot ends Sep 25; apples-to-apples Jan–Aug 2021 grew <strong>+{t['yoy_2021_vs_2020_jan_aug_pct']:.1f}%</strong> vs. 2020 with TV share rising to <strong>33.5%</strong>.</li>
          <li><span class="strong-navy">Two release engines:</span> Back-catalog (2+ yr lag) drops on the <strong>1st of the month (37.7%)</strong>; fresh releases launch on <strong>Fridays (43.3%, 2.3&times;)</strong>.</li>
          <li><span class="strong-navy">Regional specialization:</span> South Korea (<strong>73.6% TV</strong>) &amp; Japan (<strong>62.6% TV</strong>) anchor series; India (<strong>92.0% Movie</strong>, median <strong>127 min</strong> vs. US 93 min) drives film volume across <strong>{g['unique_countries']} markets</strong>.</li>
          <li><span class="strong-navy">Short TV lifecycles &amp; adult skew:</span> <strong>{cp['tv_1_season_pct']:.0f}%</strong> of TV shows have 1 season (<strong>{cp['tv_le2_seasons_pct']:.1f}% &le;2</strong>); <strong>{cp['adult_plus_teen_pct']:.1f}%</strong> of catalog targets Teen/Adult viewers.</li>
        </ul>
      </div>
    </div>

    <div class="sec-title">2. True Catalog Trajectory: Correcting the 2021 Right-Censoring Illusion</div>
    <div class="fig-box one-pager-fig">
      <img src="{fig2}" alt="Catalog growth and censoring correction" />
      <div class="fig-cap"><strong>Figure 2:</strong> Unadjusted annual totals create a false 2021 decline. Controlling for the Sep 25 snapshot cutoff (Jan–Aug comparable window) shows 2021 outpaced both 2019 (+7.1%) and 2020 (+7.7%) while steadily shifting toward TV Series (33.5% share).</div>
    </div>

    <div class="callout">
      <strong>Analytical Guardrails &amp; Next Steps:</strong> (1) <strong>2021 Metadata Lag:</strong> Missing country jumped 3.7&times; in 2021 (23.9% vs. 6.5%) and skews international (58.7% vs. 41.1%, p = 9.0&times;10<sup>-9</sup>)—never filter missing countries when plotting regional trends. (2) <strong>Snapshot Survivorship:</strong> Data reflects titles active in the US storefront on Sep 25, 2021, excluding expired licenses. (3) <strong>Supply &ne; Demand:</strong> Pair catalog metadata with viewership/retention telemetry before guiding content spend.
    </div>
  </div>

  <div class="footer">
    <span>EDA-using-python &bull; Refactored Netflix Catalog Analysis (One-Page Executive Summary)</span>
    <span>Reproducible outputs: <code>src/cleaning.py</code>, <code>src/analysis.py</code>, <code>EDA.ipynb</code> &bull; Page 1 of 1</span>
  </div>
</div>
</body>
</html>
"""


def build_two_pager_html(metrics: dict[str, Any]) -> str:
    b = metrics["bias_audit"]
    t = metrics["temporal"]
    c = metrics["cadence"]
    cp = metrics["content_profile"]
    g = metrics["geography"]

    fig1 = _img_data_uri(FIGURES_DIR / "fig1_legacy_bias_audit.png")
    fig2 = _img_data_uri(FIGURES_DIR / "fig2_growth_and_censoring.png")
    fig3 = _img_data_uri(FIGURES_DIR / "fig3_release_cadence_fingerprint.png")
    fig4 = _img_data_uri(FIGURES_DIR / "fig4_country_specialization.png")
    fig5 = _img_data_uri(FIGURES_DIR / "fig5_runtime_and_seasons.png")
    fig6 = _img_data_uri(FIGURES_DIR / "fig6_maturity_and_missingness_bias.png")

    test_rows_html = []
    for row in metrics["statistical_tests"]:
        test_rows_html.append(
            f"<tr>"
            f"<td><strong>{row['name']}</strong></td>"
            f"<td>{row['test']}</td>"
            f"<td>{row['statistic']:,.1f}</td>"
            f"<td><code>{_fmt_p(row['p_value'])}</code></td>"
            f"<td>{row['effect_size_label']} = <strong>{row['effect_size']:.3f}</strong></td>"
            f"<td>{row['finding']}</td>"
            f"</tr>"
        )
    tests_tbody = "\n".join(test_rows_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>{SHARED_CSS}
.p1-fig img {{ max-height: 1.80in; object-fit: contain; margin: 0 auto; }}
.p2-fig img {{ max-height: 1.48in; object-fit: contain; margin: 0 auto; }}
.p2-fig-sm img {{ max-height: 1.38in; object-fit: contain; margin: 0 auto; }}
.sec-title {{ margin-top: 3px; margin-bottom: 3.5px; font-size: 9.5px; }}
.fig-box {{ padding: 3px 5px 2px 5px; margin-bottom: 4.5px; }}
.fig-cap {{ font-size: 7.1px; margin-top: 1.5px; line-height: 1.22; }}
table.data-table {{ font-size: 6.9px; margin-bottom: 4.5px; }}
table.data-table th {{ padding: 2.3px 4px; }}
table.data-table td {{ padding: 1.9px 4px; line-height: 1.2; }}
.p2-cards .card {{ padding: 5px 8px; }}
.p2-cards .card h3 {{ font-size: 8.4px; margin-bottom: 3px; }}
.p2-cards ul.tight {{ font-size: 7.35px; }}
.p2-cards ul.tight li {{ margin-bottom: 2px; line-height: 1.22; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div>
    <div class="masthead">
      <div class="masthead-left">
        <div class="kicker">Detailed Technical &amp; Strategic Report &bull; Two-Page Analysis</div>
        <h1>Netflix Catalog EDA: Forensic Audit, Methodology &amp; Insights</h1>
        <div class="subtitle">Correcting selection bias, invalid statistical assumptions, and raw corruption across 8,807 catalog records</div>
      </div>
      <div class="masthead-right">
        <div class="badge">Full Technical Findings</div><br/>
        US Catalog Snapshot: 2008-01-01 to 2021-09-25<br/>
        Cleaned Output: {b['cleaned_rows']:,} rows &times; 28 typed columns
      </div>
    </div>

    <div class="kpi-strip" style="margin-bottom:7px;">
      <div class="kpi accent-red">
        <div class="val">99.95% Kept</div>
        <div class="lbl">Data Preservation</div>
        <div class="delta">8,803 vs. 5,186 legacy rows</div>
      </div>
      <div class="kpi">
        <div class="val">30.4% TV</div>
        <div class="lbl">Restored TV Share</div>
        <div class="delta">Fixed -94.5% TV deletion bias</div>
      </div>
      <div class="kpi accent-teal">
        <div class="val">+{t['yoy_2021_vs_2020_jan_aug_pct']:.1f}% YoY</div>
        <div class="lbl">2021 Jan–Aug Growth</div>
        <div class="delta">~{t['annualized_2021_pace']:,} annualized run-rate</div>
      </div>
      <div class="kpi accent-amber">
        <div class="val">{g['unique_countries']} Markets</div>
        <div class="lbl">Global Production Footprint</div>
        <div class="delta">{g['coproduction_pct_of_known']:.1f}% multi-country co-productions</div>
      </div>
    </div>

    <div class="sec-title">1. Forensic Audit of Legacy Code, False Assumptions &amp; Structural Bias</div>
    <table class="data-table">
      <thead>
        <tr>
          <th style="width:20%;">Legacy Flaw</th>
          <th style="width:42%;">Empirical Impact &amp; False Assumption</th>
          <th style="width:38%;">Principled Fix in Refactored Pipeline</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Blanket <code>dropna()</code></strong></td>
          <td>Assumed MCAR missingness; in reality <code>director</code> is missing in <strong>91.4%</strong> of TV Shows vs. <strong>3.1%</strong> of Movies. Erased <strong>94.5%</strong> of TV Shows, 98% of Reality TV, 95% of Kids' TV, and halved South Korea's share.</td>
          <td>Retain all valid catalog rows; add boolean audit flags (<code>has_missing_*</code>) and compute every metric on its unbiased denominator.</td>
        </tr>
        <tr>
          <td><strong>Gaussian Z-Score Clipping</strong></td>
          <td>Applied <code>|z| &lt; 3</code> to heavily left-skewed <code>release_year</code> (skew = -3.45, kurtosis = 16.23), deleting <strong>146 legitimate classic films (&le;1983)</strong> such as <em>Jaws</em> and <em>Blade Runner</em>.</td>
          <td>Preserve full authentic historical range (1925–2021); use non-parametric quantiles (median/IQR) and Mann–Whitney tests.</td>
        </tr>
        <tr>
          <td><strong>Double Feature Scaling</strong></td>
          <td>Applied <code>StandardScaler</code> then overwrote with <code>MinMaxScaler</code> on <code>release_year</code>—mathematically redundant and turned calendar years into meaningless <code>[0, 1]</code> floats in exported CSV.</td>
          <td>Preserve authentic integer calendar years (<code>Int64</code>); reserve scaling exclusively for specific distance/gradient ML pipelines.</td>
        </tr>
        <tr>
          <td><strong>Unrepaired Raw Corruption</strong></td>
          <td>Missed 3 duration-in-rating column shifts (<code>s5542</code>, <code>s5795</code>, <code>s5814</code>), 4 Excel-date titles (<code>22-Jul</code>, <code>15-Aug</code>, <code>Feb-09</code>, <code>Oct-01</code>), 4 exact duplicates (incl. <code>\\xa0</code>), 7 malformed commas, and 89 padded strings.</td>
          <td>Repair shifted durations, Excel titles, commas, and whitespace; remove only 4 exact ingestion duplicates; flag 6 re-added &amp; {metrics['cleaning_audit']['language_variant_rows_flagged']} dubbed SKUs.</td>
        </tr>
        <tr>
          <td><strong>Mixed Units &amp; Code Bugs</strong></td>
          <td><code>duration</code> mixed minutes &amp; seasons; <code>date_added</code> stayed unparsed; <code>print(data.info)</code> omitted <code>()</code>; unused toy <code>read_csv</code> skipped rows; inline <code>!pip install</code>; unlabeled overlapping charts.</td>
          <td>Split <code>duration_minutes</code> vs. <code>seasons_count</code>, parse ISO dates, explode multi-valued fields, modularize <code>src/</code>, add 7 automated <code>pytest</code> checks.</td>
        </tr>
      </tbody>
    </table>

    <div class="fig-box p1-fig">
      <img src="{fig1}" alt="Legacy pipeline bias" />
      <div class="fig-cap"><strong>Figure 1:</strong> Legacy listwise deletion collapsed TV Shows from 30.4% to 2.8% because episodic television structurally omits a single credited film director.</div>
    </div>

    <div class="sec-title">2. Catalog Expansion: Correcting Right-Censoring Bias in 2021</div>
    <div class="fig-box p1-fig">
      <img src="{fig2}" alt="Temporal growth and censoring" />
      <div class="fig-cap"><strong>Figure 2:</strong> Naive annual counts misread the Sep 25, 2021 cutoff (268 days) as a contraction. Comparable Jan–Aug volume climbed to 1,315 (+7.7% vs. 2020; +7.1% vs. 2019), tracking ~2,040 annualized, while TV Show share expanded from 22.8% (2018) to 33.5% (2021).</div>
    </div>

    <div class="sec-title">3. Operational Fingerprints: Two Distinct Content Acquisition Engines</div>
    <div class="fig-box p1-fig">
      <img src="{fig3}" alt="Release cadence fingerprint" />
      <div class="fig-cap"><strong>Figure 3:</strong> Segmenting by <code>catalog_lag_years = year_added - release_year</code> exposes two operational cadences: back-catalog licensing (2+ yr lag) clusters on the <strong>1st (37.7%)</strong> &amp; <strong>15th (9.0%)</strong> of the month, whereas fresh same-year releases launch on <strong>Fridays (43.3%, 2.3&times; back-catalog)</strong>. TV Shows arrive significantly fresher (median lag 0 yr vs. 2 yr for Movies).</div>
    </div>
  </div>

  <div class="footer">
    <span>EDA-using-python &bull; Netflix Catalog Detailed Findings Report (2-Page Edition)</span>
    <span>Page 1 of 2</span>
  </div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <div>
    <div class="masthead" style="margin-bottom:5px; padding-bottom:4px;">
      <div class="masthead-left">
        <div class="kicker">Detailed Technical &amp; Strategic Report &bull; Continued</div>
        <h1 style="font-size:15px;">Global Specialization, Content Structure &amp; Statistical Evidence</h1>
      </div>
      <div class="masthead-right">
        9 Hypothesis Tests &bull; All p &lt; 10<sup>-8</sup><br/>
        Verified via <code>tests/test_cleaning_and_analysis.py</code>
      </div>
    </div>

    <div class="sec-title">4. Global Production Footprint &amp; Regional Format Specialization</div>
    <div class="fig-box p2-fig">
      <img src="{fig4}" alt="Country specialization" />
      <div class="fig-cap"><strong>Figure 4:</strong> Exploding multi-country credits across <strong>{g['unique_countries']} nations</strong> reveals sharp regional specialization: <strong>South Korea (73.6% TV)</strong> and <strong>Japan (62.6% TV)</strong> are series powerhouses, while <strong>India (92.0% Movie)</strong> is film-dominant (&chi;&sup2; = 505.8, p = 5.2&times;10<sup>-112</sup>)—explaining why legacy <code>dropna()</code> systematically penalized East Asian catalogs while inflating India (+5.6 pp).</div>
    </div>

    <div class="sec-title">5. Content Architecture: Runtime Divergence, Series Longevity &amp; 2021 Metadata Lag</div>
    <div class="fig-box p2-fig-sm">
      <img src="{fig5}" alt="Runtime and seasons" />
      <div class="fig-cap"><strong>Figure 5:</strong> Global median movie runtime is <strong>98 min</strong> (IQR 87–114), but <strong>Indian films run 34 min longer</strong> at median (<strong>127 vs. 93 min</strong> US; Mann–Whitney |r| = 0.703). Among TV shows, <strong>67.0%</strong> have only 1 season (<strong>82.9% &le;2</strong>; only 6.1% reach 5+), reflecting limited series and steep early-season attrition.</div>
    </div>

    <div class="fig-box p2-fig-sm">
      <img src="{fig6}" alt="Maturity and 2021 metadata bias" />
      <div class="fig-cap"><strong>Figure 6:</strong> <strong>{cp['adult_plus_teen_pct']:.1f}%</strong> of titles target Teen (13–14+) or Adult (17+) audiences, while TV Shows over-index in Kids/Family (<strong>29.5% vs. 20.7%</strong>). Right panel uncovers a hidden dataset bias: <code>country</code> missingness spiked 3.7&times; in 2021 (<strong>23.9% vs. 6.5%</strong>) and disproportionately omits <strong>international-tagged titles (58.7% vs. 41.1%)</strong>, creating a false "US rebound" if nulls are dropped.</div>
    </div>

    <div class="sec-title">6. Formal Statistical Verification (Non-Parametric &amp; Contingency Tests)</div>
    <table class="data-table">
      <thead>
        <tr>
          <th style="width:24%;">Hypothesis / Relationship</th>
          <th style="width:13%;">Method</th>
          <th style="width:8%;">Stat</th>
          <th style="width:9%;">p-value</th>
          <th style="width:14%;">Effect Size</th>
          <th style="width:32%;">Key Interpretation</th>
        </tr>
      </thead>
      <tbody>
        {tests_tbody}
      </tbody>
    </table>

    <div class="sec-title">7. Inherent Dataset Limitations &amp; Strategic Recommendations</div>
    <div class="grid-2 p2-cards">
      <div class="card">
        <h3>Inherent Dataset Biases to Keep in Mind</h3>
        <ul class="tight">
          <li><strong>Snapshot Survivorship Bias:</strong> Captures titles active on US Netflix on Sep 25, 2021; expired licensed titles from earlier years are absent, understating pre-2016 licensing volume.</li>
          <li><strong>US Storefront Scope:</strong> Regional catalogs outside the US differ materially due to territory-specific licensing agreements.</li>
          <li><strong>Supply Without Demand:</strong> Catalog counts measure inventory, not watch hours, completion rates, or subscriber acquisition efficiency.</li>
          <li><strong>SKU vs. Work Counting:</strong> {metrics['cleaning_audit']['language_variant_rows_flagged']} dubbed language variants (e.g., <em>Boomika</em> &times;4), 6 re-added rows, and 14 multi-season negative-lag titles are flagged explicitly for downstream filtering.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Recommended Next Steps</h3>
        <ul class="tight">
          <li><strong>Enrich Before Modeling:</strong> Join IMDb/TMDb ratings, original-vs-licensed flags, and Netflix Top 10 engagement data to separate catalog volume from viewer impact.</li>
          <li><strong>Backfill 2021 Country Metadata:</strong> Resolve the 358 missing-country 2021 titles via TMDb API before reporting regional market share shifts.</li>
          <li><strong>Track Cohort Renewal Rates:</strong> Combine season counts with launch dates to distinguish intentional limited series from cancelled multi-season pilots.</li>
          <li><strong>Enforce Automated Data Gates:</strong> Keep <code>pytest</code> checks (<code>tests/test_cleaning_and_analysis.py</code>) in CI so selection bias or unit conflation never re-enters future EDA runs.</li>
        </ul>
      </div>
    </div>
  </div>

  <div class="footer">
    <span>EDA-using-python &bull; Netflix Catalog Detailed Findings Report (2-Page Edition)</span>
    <span>Page 2 of 2</span>
  </div>
</div>

</body>
</html>
"""


def render_pdf(html: str, pdf_path: Path) -> Path:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(
            path=str(pdf_path),
            format="Letter",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()
    return pdf_path


def build_all_reports() -> dict[str, Path]:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    one_pager_path = REPORTS_DIR / "Netflix_EDA_Executive_One_Pager.pdf"
    two_pager_path = REPORTS_DIR / "Netflix_EDA_Detailed_Findings_Two_Pager.pdf"

    render_pdf(build_one_pager_html(metrics), one_pager_path)
    render_pdf(build_two_pager_html(metrics), two_pager_path)

    return {
        "one_pager": one_pager_path,
        "two_pager": two_pager_path,
    }


if __name__ == "__main__":
    out = build_all_reports()
    for name, path in out.items():
        print(f"Built {name}: {path}")
