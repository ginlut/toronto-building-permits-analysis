# Toronto Building Permits — Volume vs. Approval Time Analysis

An end-to-end analytics case study (SQL + Python) investigating how the **daily volume of building-permit applications** relates to **daily average approval times** in Toronto, and how that relationship shifts **across the seasons**.

## Research question

> How does daily application volume influence the daily average approval time for Toronto building permits, and how is this relationship affected across the seasons of the year?

![Volume vs approval days by season](assets/volume-vs-approval-by-season.png)
*log(Volume) vs. log(Approval Days) with per-season regression lines. The slopes are positive but shallow — a real but weak relationship, slightly steeper in Fall.*

## Hypotheses

- **H1 — Volume ↔ approval time:** higher daily volumes are associated with longer approval times.
- **H2 — Seasonal moderation:** the strength of that relationship differs across seasons (stronger in peak construction seasons).

## Data

Sourced from Toronto's open building-permit records, queried and aggregated with SQL:

| File | Contents |
|------|----------|
| `data/volume_daily.csv` | Daily aggregates (volume, average approval days, season) — 6,354 rows |
| `data/individual_permits.csv` | Permit-level records — 28,623 rows |

## Methodology

1. **Data collection (SQL)** — extraction, verification, and daily aggregation (`sql/TorontoBuildingPermits_Analysis.sql`).
2. **Data understanding** — cleaning, descriptive statistics, outlier detection (IQR).
3. **EDA & visualization** — distributions, seasonal boxplots, scatter plots, normality checks.
4. **Feature engineering & modeling** — log-log regression and seasonal models.
5. **Hypothesis testing** — Spearman correlation and regression, globally and per season.

## Key findings

- **H1 confirmed (weak, significant):** a positive but weak relationship — Spearman's ρ ≈ 0.17, p ≈ 5.3×10⁻³⁰; log-log slope β₁ ≈ 0.33.
- **H2 validated:** the relationship varies by season — **Fall strongest** (ρ ≈ 0.21, β₁ ≈ 0.41), **Summer weakest** (ρ ≈ 0.17, β₁ ≈ 0.31).
- **Low R² (~0–5%):** volume alone explains little of the variance in approval times; most variation is driven by unobserved factors (work type, incomplete applications, hold/review periods). Models were consistent across train/test — robust, not overfit.

**Recommendation:** authorities should use seasonal volume patterns (Summer/Spring peak) for staff scheduling and resource allocation, and collect richer daily-level predictors to improve modeling.

![Monthly mean approval days over time](assets/approval-days-timeseries.png)
*Monthly mean approval days (1985–2025). High early-period volatility settles over time, with recurring spikes that motivate the seasonal analysis.*

## Repository structure

```
toronto-building-permits-analysis/
├── assets/                          # Figures used in this README
├── src/
│   ├── main.py                      # Analysis entry point
│   └── permit_analysis/             # Reusable analysis package
│       ├── load_data.py
│       ├── understand_data.py
│       ├── visualizations.py
│       └── regression_daily.py
├── sql/
│   └── TorontoBuildingPermits_Analysis.sql
├── data/
│   ├── volume_daily.csv
│   └── individual_permits.csv
├── outputs/
│   ├── analysis_report.html         # Generated report
│   └── analysis_plots/              # 22 generated figures
├── report/
│   └── Toronto_building_Permits_Report.pdf   # 48-page case study
├── presentation/
│   └── Toronto_building_permits_Presentation.pptx
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd src
python main.py
```

The pipeline loads the data from `../data`, runs cleaning, EDA, and the regression models, and regenerates figures under `outputs/analysis_plots/`.

## Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · matplotlib · seaborn · SQL

## Context

Academic case study — University of Niagara Falls Canada · *DAMO-501 Data Analysis, Modeling & Optimization* (Dec 2025).
Team: Isabel Chauca, Carlos Dos Anjos Freitas, Lady Gomez Forero, Gina Lutfallah.
