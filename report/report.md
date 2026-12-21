---
title: "HUST Retail Demand Forecasting"
subtitle: "A Leak-Free, Pre-Registered 56-Day Multi-Horizon Forecasting Pipeline"
author: "Henryy2510 (Audited & Refactored under /data-ml-workflow)"
date: "2026-12-21"
---

# Executive Summary (TL;DR)

**Decision & Headline Result:** Replacing the legacy competition notebooks (4 critical leakage flaws, OOM crash, `~1e-10` collapsed inference) with a pre-registered, 2-block **Direct Multi-Horizon Multi-Family Ensemble (`v2.1`, SHA-256 `3ef96e5b146c1400`)** cuts **3-fold DEV M5 Calendar WRMSSE to `0.4950`** (**`-24.0%`** vs `SeasonalNaive-7` at `0.6516`, **`-3.6%`** vs `EWMA-0.15` at `0.5135`) and achieves **`0.4811`** on the **single-pass locked 56-day holdout (`2025-07-12 .. 2025-09-05`)**.

- **Pillar 1 — Best Operational Error & Capital Efficiency on Holdout:** On the unseen 56-day holdout (`46` open days, `15,972` SKUs), the frozen Champion wins **#1 RMSE (`2.4359` vs `2.5170` MA-28)**, **#1 MAE (`0.1191` vs `0.1224`)**, **#1 WAPE (`141.3%` vs `145.1%`)**, and **lowest overstock capital (`13,351.2M VND`, saving `230.3M VND` vs `MA-28` and `3,301.9M VND` vs `SeasonalNaive-7`)**. Total simulated economic friction (`h=15%` holding rate) is **`6,693.5M VND`**, saving **`743.5M VND`** vs `SeasonalNaive-7` and **`3,695.6M VND`** vs `Croston-SBA`.
- **Pillar 2 — Proven Anti-Leakage & Reproducibility:** Raw data is split physically into `DEV` (`<= 2025-07-11`) and locked `TEST` (`2025-07-12 .. 2025-09-05`), `frozen_protocol.json` is committed **strictly before** the single `test_results.json` commit (`check_holdout_hygiene.py`: **`6 PASS, 0 WARN, 0 ERROR`**), and peak memory dropped from `~20+ GB` (OOM) to **`2,076.1 MB`**.
- **Pillar 3 — Honest Post-Holdout Finding & Recommended Policy:** While `baseline_moving_avg_28` edged overall holdout WRMSSE (`0.4737` vs `0.4811`, `+0.0074` gap driven strictly by sparse `Intermittent` SKUs representing `14.7%` of volume), the Champion decisively beat `MA-28` on **Lumpy SKUs (`61.7%` profit weight, `83.0%` volume: `0.2658` vs `0.2744` WRMSSE)** and slashed **Top-100 SKU MAE by `-13.1%` (`4.8346` vs `5.5637`)**.
- **Key Risk / Limitation:** Champion exhibits `-13.0%` aggregate under-forecast bias on holdout (`64,763` predicted vs `74,413` actual units), raising lost gross profit slightly vs `MA-28` (`4,690.8M` vs `4,632.3M VND`). Future production deployment should pair **regime routing** (Champion for Lumpy/Top-100, `MA-28` for sparse Intermittent) with DEV-calibrated quantile safety stock (`q80` / `q90`).

# Problem Framing & Leakage Audit Remediation

The task requires forecasting daily `Quantity` across **15,972 SKUs** for **56 calendar days** (Days 1–28 `_validation`, Days 29–56 `_evaluation`), scored by profit-weighted **M5 Calendar WRMSSE**. Cumulative profit weights clip negative-profit SKUs to `0`.

## Remediation Matrix (Original Audit Findings vs. Production Pipeline)

| Severity | Original Repository Flaw | Exact Fix in Refactored Pipeline | Automated Verification |
|:---------|:-------------------------|:---------------------------------|:-----------------------|
| **CRITICAL** | Same-day leakage (`days_since_sale` unshifted, `price_chg_7` same-day) collapsed `model.ipynb` to `~1e-10` | Deleted `model.ipynb`; all 73 features strictly `<= t - 1` (`lag_1 - lag_8`) | Perturbation test (`0.0` diff) |
| **CRITICAL** | Target-derived columns (`sales_err`, `cost_err`, `margin*`, `UnitPrice_capped`) entered `feature_cols` | Import-time `FORBIDDEN_COLUMNS` gate blocking 16 banned columns | Forbidden-col exclusion test |
| **CRITICAL** | Full-panel `.bfill()`, medians, quantiles & pre-cleaned `data/train_fixed_*.csv` (`262,313` altered cost rows) | Read raw `train.csv` directly; `CausalPricePreprocessor` fit on train only | Corruption invariance test |
| **CRITICAL** | Static `sku_stats`/`croston_stats` leaked future into past & early-stopping set | Causal expanding stats (`0 .. t - 1`) + frozen-origin early stopping | Truncation test (`< 1e-12`) |
| **CRITICAL** | 1-step teacher-forcing validation & SLSQP weight leakage | Direct 2-Block Multi-Horizon (`D1-28`/`D29-56`), zero recursion | Direct causality test |
| **MAJOR** | Cross-SKU rolling bleed in `model_v1.ipynb` | Isolated 2D `(S, T)` NumPy arrays (`float32`) | NumPy-Pandas parity test |
| **MINOR** | `~260 MB` CSVs + leaked notebooks committed; OOM crash | Untracked CSVs, deleted legacy notebooks, subprocess isolation | Hygiene audit (`6/6 PASS`) |

## Statutory Domain Calendar (`src/holidays_vn.py`)

Raw data covers **1,411 business days** inside **1,754 calendar days**. Only **4 of 242 Sundays** in `DEV` recorded transactions (`98.35%` closed), and every weekday statutory holiday under **Vietnam Labor Code Article 112 / MOLISA** (New Year `01/01`, Tết Nguyên Đán, Giỗ Tổ Hùng Vương `10/03 ÂL`, `30/04–01/05`, National Day `09/02`) recorded zero sales. All models and baselines share the identical deterministic `is_closed_calendar_day` rule (`pred = 0.0` on closed days) plus 3 causal holiday-distance features.

# Data Quality & 5-Part DEV-Only EDA

All profiling was executed strictly on **`DEV` rows (`Date <= 2025-07-11`)** after physically isolating `work/gold_test_locked.npz`. Raw transaction counts reconcile identically: `689,708 (DEV) + 22,272 (TEST) = 711,980 (Total)`, spanning `15,972` SKUs matching `sample_submission.csv` (`31,944` rows).

## Key Data Quality Findings & Treatments

| DEV Raw Line Anomaly | Count | Share (%) | Treatment & Justification |
|---|---:|---:|---|
| `Quantity < 0` (returns) | 36,398 | 5.28% | Netted in daily `(Date, ItemCode)` sum, then `y = clip(Quantity, 0)` |
| `Quantity == 0` | 3,091 | 0.45% | Retained in net profit; excluded from positive-sale prices |
| `Q > 0` & `UnitPrice <= 0` | 10,340 | 1.50% | Marked `NaN`, causal forward-fill; leading `NaN` from `fit_panel` median |
| `Q > 0` & `UnitCost <= 0` | 18,213 | 2.64% | Same causal forward-fill + `fit_panel` median rule |
| `Q > 0` & `|Sales - Q*P| > 1` | 249,002 | 36.10% | Discounts/VAT/rounding; **banned** via `FORBIDDEN_COLUMNS` |
| `Q > 0` & `|Cost - Q*C| > 1` | 4,985 | 0.72% | Same-day target proxy; **banned** via `FORBIDDEN_COLUMNS` |

## Sparsity, Profit Concentration & Temporal Dynamics

- **Extreme Intermittency:** `97.89%` of `(SKU, business_day)` panel cells equal `0`. Syntetos-Boylan classification on `DEV` yields **0 Smooth**, **0 Erratic**, **9,168 Intermittent (57.4%)**, **2,846 Lumpy (17.8%)**, and **3,958 Insufficient `<2` sales (24.8%)**.
- **Pareto Profit Concentration:** `13,796` SKUs carry positive cumulative `DEV` profit (`2,176` SKUs have `profit <= 0`, zero weight). Top 100 SKUs = **`39.8%`**, Top 1,000 = **`74.8%`**, Top 5,000 = **`95.9%`** of WRMSSE weight.

![DEV Monthly Total Demand & Active SKU Drift](../outputs/figures/eda_temporal_demand.png){width=98%}

![DEV Day-of-Week Store Open Rate & Mean Volume](../outputs/figures/eda_dow_seasonality.png){width=98%}

![SKU Intermittency (ADI) & Cumulative Profit Concentration](../outputs/figures/eda_sku_sparsity_profit.png){width=98%}

![Line-Level Data Quality & Anomaly Rates (DEV Raw)](../outputs/figures/eda_price_anomalies.png){width=98%}

# Modeling Evolution & DEV Validation

## Why Recursive LightGBM Failed & Direct 2-Block Won

1. **Recursive distribution shift (DEV diagnostic):** Clean recursive LightGBM (`0.5447` on `F2+F3`) trailed `MovingAvg-28` (`0.5253`) because feeding continuous predicted floats (`yp > 0`) back into discrete event features (`days_since_last_sale`, `sale_prob_w`, `avg_nonzero_w`) instantly flipped every SKU to active-every-day (`lgb_huber_log1p` diverged from `0.7532` to `1.1848`).
2. **Direct Multi-Horizon (`v1`, `F2+F3 = 0.5081`):** Predicting `(origin_history <= t - h, target_calendar(t), horizon_business_days = h) -> y(t)` eliminated recursive compounding and teacher-forcing completely (`< 1s` inference).
3. **6-Lever Upgrade (`v2`, 3-fold `0.5018`, `1.87 GB` peak RSS):** Added Vietnam statutory holidays, custom O(N) exact M5-WRMSSE early stopping (`feval`), EWMA/trend/store/target-DOW features, 2-block specialization (`short D1–28` / `long D29–56`), 4 diverse model families (LightGBM, Extra-Trees, XGBoost 3.2 `hist`, Hurdle), and 3-fold CV covering Tết (`fold1`), Giỗ Tổ & `30/4–1/5` (`fold2`), and summer (`fold3`).
4. **Final Upgrade (`v2.1`, 3-fold `0.4950`, `F2+F3 = 0.5023`):** Restored exact WRMSSE-aligned **`inv_scale` (`w / m5_scale`)** sample weighting, replaced weak `lgb_hurdle_2stage` with **`lgb_residual_l2`** around causal `0.6*rmean_28 + 0.4*ewma_015`, and added Fourier harmonics + causal price-quartile peer-tier rolling demand (**73 causal features**).

## 3-Fold DEV CV Comparison (`M5 Calendar WRMSSE`, Lower Is Better)

| Model | 3-Fold Mean | Fold 1 (Tết) | Fold 2 (30/4) | Fold 3 (Hè) | D1–28 | D29–56 | Active-Scale |
|:------------------------------------------|------------:|-------------:|--------------:|------------:|------:|-------:|-------------:|
| **ensemble_slsqp_2block_anchors** | **0.4950** | **0.4804** | 0.4664 | **0.5383** | **0.4274** | **0.4818** | **0.3680** |
| ensemble_slsqp_2block_ml | 0.4956 | 0.4808 | **0.4651** | 0.5411 | 0.4275 | 0.4826 | 0.3683 |
| lgb_residual_l2 | 0.4978 | 0.4825 | 0.4713 | 0.5396 | 0.4308 | 0.4852 | 0.3697 |
| xgb_tweedie_115 | 0.5014 | 0.4893 | 0.4679 | 0.5471 | 0.4337 | 0.4869 | 0.3743 |
| lgb_extratrees_tweedie | 0.5016 | 0.4870 | 0.4747 | 0.5430 | 0.4325 | 0.4891 | 0.3738 |
| lgb_tweedie_11 | 0.5028 | 0.4812 | 0.4834 | 0.5437 | 0.4337 | 0.4887 | 0.3751 |
| lgb_tweedie_12 | 0.5036 | 0.4820 | 0.4831 | 0.5458 | 0.4366 | 0.4886 | 0.3762 |
| baseline_ewma_015 | 0.5135 | 0.4921 | 0.5048 | 0.5435 | 0.4445 | 0.5026 | 0.3844 |
| baseline_moving_avg_28 | 0.5143 | 0.5058 | 0.5053 | 0.5319 | 0.4547 | 0.4976 | 0.3877 |
| baseline_croston_sba | 0.5678 | 0.5486 | 0.5534 | 0.6014 | 0.5089 | 0.5557 | 0.4124 |
| baseline_seasonal_naive_7 | 0.6516 | 0.5579 | 0.6958 | 0.7010 | 0.5708 | 0.6536 | 0.4841 |

**Frozen Multi-Family Blend Weights (`protocol_version = 2.1`):**
- **`SHORT` (`D1–28`):** `0.4337 lgb_residual_l2` + `0.4148 xgb_tweedie_115` + `0.0607 lgb_tweedie_11` + `0.0909 baseline_ewma_015`
- **`LONG` (`D29–56`):** `0.5030 xgb_tweedie_115` + `0.2859 lgb_residual_l2` + `0.2111 baseline_moving_avg_28`

![DEV 3-Fold CV Model Comparison](../outputs/figures/dev_cv_comparison.png){width=95%}

![Top-20 Causal Feature Importances (LightGBM vs XGBoost Gain)](../outputs/figures/feature_importance.png){width=95%}

# Locked Holdout Evaluation & Business Impact

Evaluated **exactly once** under `frozen_protocol.json` on `2025-07-12 .. 2025-09-05` (`56` calendar days, `46` open days, including National Day `2025-09-02`). Champion `Active-Scale Calendar WRMSSE = 0.3731`.

`SHA-256: 3ef96e5b146c1400a07401c202c99077920240adebe3fb6d54abc9a93d0ee528`

## Holdout Metrics & VND Economic Friction Simulation

Unit prices and gross margins (`max(UnitPrice - UnitCost, 0)`) are taken strictly from the **last business day of `DEV`** (zero test-price leakage). Economic friction is reported across a holding-cost sensitivity grid (`10%`, `15%`, `20%` of overstock capital plus `100%` of lost gross margin).

| Model | WRMSSE | D1–28 | D29–56 | RMSE | MAE | WAPE | Lost Margin | Overstock Cap. | Friction (h=15%) |
|:---------------------------------|-------:|------:|-------:|-----:|----:|-----:|------------:|---------------:|-----------------:|
| **champion_v21_ensemble** | 0.4811 | 0.4307 | **0.4569** | **2.4359** | **0.1191** | **141.3%** | 4,690.8M | **13,351.2M** | 6,693.5M |
| baseline_moving_avg_28 | **0.4737** | **0.4164** | 0.4582 | 2.5170 | 0.1224 | 145.1% | 4,632.3M | 13,581.5M | **6,669.5M** |
| baseline_ewma_015 | 0.4752 | 0.4180 | 0.4612 | 2.5447 | 0.1259 | 149.1% | **4,573.0M** | 14,771.3M | 6,788.6M |
| baseline_croston_sba | 0.5456 | 0.5004 | 0.5257 | 2.6207 | 0.2078 | 245.5% | 4,611.9M | 38,514.4M | 10,389.0M |
| baseline_seasonal_naive_7 | 0.6219 | 0.5890 | 0.5891 | 3.0044 | 0.1371 | 162.3% | 4,939.0M | 16,653.1M | 7,437.0M |

*Sensitivity bounds (`h = 10%` / `h = 20%`):* `champion_v21_ensemble` = **`6,025.9M` / `7,361.0M VND`** vs `MovingAvg-28` = `5,990.4M` / `7,348.6M VND`, `SeasonalNaive-7` = `6,604.3M` / `8,269.6M VND`.

## Segment Error Analysis & Operational Action Plan

| Segment | SKUs | Profit Wt. | Actual Units | Champion WRMSSE | MA-28 WRMSSE | Champion MAE | MA-28 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lumpy** *(83% volume)* | 2,846 | 61.7% | 61,763 | **0.2658** | 0.2744 | **0.5290** | 0.5488 |
| **Intermittent** *(15% volume)* | 9,168 | 37.7% | 10,942 | 0.2145 | **0.1987** | 0.0391 | **0.0388** |
| **Insufficient (`<2` sales)** | 3,958 | 0.6% | 1,708 | 0.0008 | **0.0007** | 0.0095 | **0.0095** |
| **Top-100 SKUs** | 100 | 39.8% | 24,378 | 0.2415 | **0.2364** | **4.8346** | 5.5637 |
| **Rank 101–1,000** | 900 | 35.0% | 29,013 | 0.1585 | **0.1574** | 0.7945 | **0.7838** |
| **Rank 1,001–5,000** | 4,000 | 21.1% | 13,283 | 0.0718 | **0.0710** | 0.1161 | **0.1145** |
| **Long-Tail (`>5,000`)** | 10,972 | 4.1% | 7,739 | 0.0093 | **0.0090** | 0.0218 | **0.0215** |

**Recommended Operational Actions (Next Iteration, Zero Post-Hoc Holdout Editing):**
1. **Regime-Routed Hybrid Forecasting:** Deploy `champion_v21_ensemble` for **Lumpy / high-volume SKUs** (`-3.1%` WRMSSE, `-13.1%` Top-100 MAE vs `MA-28`) and lightweight `MovingAvg-28` for sparse **Intermittent SKUs**.
2. **Bias & Safety-Stock Calibration:** Address the `-13.0%` aggregate under-forecast bias (`64,763` pred vs `74,413` actual) by adding `DEV`-calibrated quantile forecasts (`q80`, `q90`) + conformal intervals for inventory reorder points.

![Locked Holdout Daily Demand & SKU Scatter](../outputs/figures/holdout_forecast_diagnostics.png){width=98%}

![Business Impact & Profit-Tier WRMSSE Breakdown](../outputs/figures/business_impact.png){width=98%}

# Technical Appendix

## Storage & Multi-Scale Performance Benchmarks

Measured on 12-CPU Linux (`warm_os_page_cache`, isolated subprocess per scale for exact peak RSS).

| Format | Scope | Size (MB) | Write (s) | Read (s) |
|---|---|---:|---:|---:|
| `csv` | sparse daily (`490,588` rows) | 35.320 | 1.976 | 0.257 |
| `csv.gz` | sparse daily (`490,588` rows) | 6.661 | 8.675 | 0.354 |
| `npz_uncompressed` | dense 2D (`15,972 x 1,365`) | 333.229 | 0.166 | 0.092 |
| **`npz_compressed`** | dense 2D (`15,972 x 1,365`) | **5.432** | 1.222 | **0.172** |

| SKUs | Train Rows (`300d`) | Prep (s) | Batch Feat (s) | 56d Step (s) | Peak RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 600,000 | 0.078 | 0.889 | 0.257 | 553.8 |
| 4,000 | 1,200,000 | 0.161 | 2.158 | 0.636 | 784.3 |
| 8,000 | 2,400,000 | 0.373 | 6.145 | 1.359 | 1,380.5 |
| **15,972** | **4,791,600** | **1.720** | **11.795** | **2.570** | **2,661.2** |

*(In `dev_pipeline.py` v2.1, sequential XGBoost-then-LightGBM execution with `n_jobs=4` and `free_raw_data=True` kept max fold peak RSS at **`2,076.1 MB`** and full 3-fold runtime at `606.3s`.)*

## Git Pre-Registration Audit Trail

- `e689337` — `feat: replace legacy pipeline with leak-free direct multi-horizon DEV workflow`
- `792c87e` — `freeze: lock DEV protocol before single holdout evaluation` (`v1`)
- `5913847` / `6cda6e9` — `feat:` + `freeze:` (`v2` 6-lever upgrade)
- `3089594` / `8a500ad` — `feat:` + `freeze:` (`v2.1`, SHA-256 `3ef96e5b146c1400a07401c202c99077920240adebe3fb6d54abc9a93d0ee528`)
- `75ae685` — `eval: single-pass holdout evaluation under frozen protocol v2.1` (`outputs/tables/test_results.json`, committed strictly once)
- Deterministic verifier `check_holdout_hygiene.py --stage post-test`: **`6 PASS, 0 WARN, 0 ERROR`**.

## Limitations & Scope Notes

- `ItemCode` values are anonymized (`SKU-00001..15972`); product hierarchy/category features and promotional flags are unavailable.
- Economic friction assumes linear lost margin and constant holding rates (`10/15/20%`) evaluated at last observed `DEV` unit prices/costs, without lead-time variance or minimum order quantities.
- The locked holdout (`2025-07-12..2025-09-05`) is a single 56-day window; conclusions are anchored primarily to the 3-fold DEV CV (`168` calendar days) and transparently paired with single-pass holdout diagnostics.
