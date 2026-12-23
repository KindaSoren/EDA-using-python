# Netflix Catalog Exploratory Data Analysis (Refactored & Debiased)

A reproducible, bias-audited exploratory data analysis of the Netflix catalog (`netflix_titles.csv`, US storefront snapshot through September 25, 2021).

This repository replaces an earlier prototype notebook that suffered from catastrophic selection bias, invalid statistical assumptions, unrepaired raw corruption, and destructive feature scaling.

---

## Executive Reports

- **One-Page Executive Brief:** [`reports/Netflix_EDA_Executive_One_Pager.pdf`](reports/Netflix_EDA_Executive_One_Pager.pdf)
- **Two-Page Detailed Technical & Strategic Report:** [`reports/Netflix_EDA_Detailed_Findings_Two_Pager.pdf`](reports/Netflix_EDA_Detailed_Findings_Two_Pager.pdf)
- **Full Executed Notebook:** [`EDA.ipynb`](EDA.ipynb)

---

## Summary of Fixes to Legacy Mistakes & Biases

| Legacy Issue | Root Cause & Impact | Resolution |
|---|---|---|
| Blanket `dropna()` | `director` is structurally missing in **91.4% of TV Shows** vs. **3.1% of Movies** (non-MCAR; $\chi^2 = 6{,}927, p < 10^{-300}$). Blanket deletion erased **94.5% of TV Shows** (collapsing TV share from **30.4% → 2.8%**), slashed Reality/Kids TV by >95%, and halved South Korea's share. | Preserve all valid records (**8,803 / 8,807 = 99.95% retained**); add explicit boolean missingness flags (`has_missing_*`) and compute every metric on its unbiased denominator. |
| Gaussian `|z| < 3` on `release_year` | `release_year` is severely left-skewed (`skew = -3.45`, `kurtosis = 16.23`). Z-score filtering deleted **146 legitimate classic films ($\le 1983$)** such as *Jaws* and *Blade Runner*. | Preserve full authentic calendar range (1925–2021); use non-parametric statistics (median/IQR, Mann–Whitney $U$). |
| `StandardScaler` → `MinMaxScaler` on `release_year` | Mathematically redundant and destroyed interpretable calendar years into `[0, 1]` floats in `cleaned_data_netflix.csv`. | Keep authentic integer calendar years (`Int64`). |
| Unrepaired raw data corruption | Missed 3 column-shift rows (`74 min`, `84 min`, `66 min` inside `rating`), 4 Excel-corrupted date titles (`22-Jul`, `15-Aug`, `Feb-09`, `Oct-01`), 4 exact ingestion duplicates (including a trailing non-breaking space `\xa0`), 7 malformed `country` commas, and 89 whitespace-padded cells. | Repair column shifts, Excel titles, commas, and whitespace; remove only the 4 unambiguous exact ingestion duplicates; explicitly flag 6 re-added rows, 33 language variants, and 14 negative-lag rows. |
| Mixed units & unparsed fields | `duration` combined movie minutes and TV seasons in one string column; `date_added` remained unparsed; multi-valued `country`/`listed_in` were unsplit; `print(data.info)` omitted `()`. | Parse ISO dates, split `duration_minutes` vs. `seasons_count`, explode multi-valued fields safely, modularize under `src/`, and verify invariants with `pytest`. |

---

## Key Analytical Findings

1. **No 2021 Slowdown (Right-Censoring Correction):** The apparent 2021 dip (`1,498` vs. `1,879` in 2020) is an artifact of the **September 25, 2021** snapshot cutoff (268 of 365 days). In the apples-to-apples **Jan–Aug window**, 2021 grew **+7.7% vs. 2020** (`1,315` vs. `1,221`) and **+7.1% vs. 2019** (`1,228`), tracking **~2,040 annualized**, while TV Show share climbed from **22.8% (2018)** to **33.5% (2021)**.
2. **Two Distinct Release Engines:** Back-catalog acquisitions (lag $\ge 2$ years) cluster on the **1st of the month (37.7%)** and **15th (9.0%)** (monthly licensing contracts), whereas fresh same-year releases launch on **Fridays (43.3%, 2.3× back-catalog)** for weekend viewing ($\chi^2 = 774.3$ and $513.4$, $p < 10^{-112}$).
3. **Regional Format Specialization (122 Markets):** **South Korea (73.6% TV)** and **Japan (62.6% TV)** are series-led, whereas **India (92.0% Movie)** is film-led ($\chi^2 = 505.8, p = 5.2 \times 10^{-112}$). Indian movies are also **34 minutes longer at median** than US movies (**127 vs. 93 min**; Mann–Whitney $|r| = 0.703$).
4. **Short TV Series Lifecycles & Adult Skew:** **67.0%** of TV Shows have only **1 season** (**82.9% $\le 2$**, only **6.1% $\ge 5$**). **75.6%** of the catalog targets Teen (13–14+) or Adult (17+) viewers, though TV Shows carry a higher Kids/Family share (**29.5% vs. 20.7%**).
5. **Hidden 2021 Metadata Lag Bias:** Missing `country` surged **3.7× in 2021 (23.9% vs. 6.5% in 2015–2020)** and disproportionately affects **international-tagged titles (58.7% vs. 41.1%, $p = 9.0 \times 10^{-9}$)**—meaning naive `country.notna()` filters falsely manufacture a 2021 "US rebound."

---

## Repository Structure

```text
.
├── netflix_titles.csv              # Original untouched raw dataset (8,807 rows)
├── cleaned_data_netflix.csv        # Debiased, typed cleaned dataset (8,803 rows x 28 cols)
├── EDA.ipynb                       # Rebuilt, fully executed narrative EDA notebook
├── src/
│   ├── cleaning.py                 # Non-destructive cleaning, repairs, and audit flags
│   ├── analysis.py                 # Metrics, bias audits, and 9 hypothesis tests
│   ├── visualizations.py           # 6 publication-grade 300-DPI matplotlib figures
│   └── build_reports.py            # Generates the 1-page and 2-page PDF reports
├── tests/
│   └── test_cleaning_and_analysis.py  # Automated data-quality & anti-bias pytest suite
├── reports/
│   ├── Netflix_EDA_Executive_One_Pager.pdf
│   ├── Netflix_EDA_Detailed_Findings_Two_Pager.pdf
│   ├── summary_metrics.json
│   └── figures/                    # High-DPI PNG figures
├── pyproject.toml
└── requirements.txt
```

---

## Reproducing the Pipeline

```bash
pip install -r requirements.txt

# 1. Clean data, compute metrics, and regenerate cleaned_data_netflix.csv
python3 -m src.analysis

# 2. Generate all 6 publication figures
python3 -m src.visualizations

# 3. Rebuild the 1-page and 2-page PDF reports
python3 -m src.build_reports

# 4. Run automated data-quality and anti-bias tests
pytest -v
```
