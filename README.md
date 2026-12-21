# HUST Retail Demand Forecasting — Leak-Free 56-Day Pipeline

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Anti-Leakage Tests](https://img.shields.io/badge/Unit_Tests-19_passing-brightgreen)
![Holdout Hygiene](https://img.shields.io/badge/Holdout_Hygiene-6%2F6_PASS-success)
![Peak RSS](https://img.shields.io/badge/Peak_RSS-2.08_GB-informational)
![Forecast Strategy](https://img.shields.io/badge/Strategy-2--Block_Direct_Multi--Horizon-orange)

**Production-grade, pre-registered demand forecasting pipeline** for **15,972 SKUs** over a **56-day calendar horizon** (`97.9%` zero-inflated panel, 0% smooth SKUs, Vietnamese retail calendar). Rebuilt from scratch after a rigorous code & statistical audit uncovered **4 critical target/look-ahead leakage bugs** and **OOM crashes** in the original competition notebooks.

> **Headline Results (Pre-Registered Protocol `v2.1`, SHA-256 `3ef96e5b146c1400`):**
> - **DEV 3-Fold Rolling CV (`3 × 56` calendar days):** **`0.4950`** M5 Calendar WRMSSE (beats every single ML model & baseline; **`-24.0%`** vs `SeasonalNaive-7`, **`-3.6%`** vs `EWMA-0.15`, **`-3.8%`** vs `MovingAvg-28`).
> - **Locked 56-Day Holdout (`2025-07-12 .. 2025-09-05`, evaluated ONCE):** **`0.4811`** M5 Calendar WRMSSE (`D1–28`: **`0.4307`**, `D29–56`: **`0.4569`**, `Active-Scale`: **`0.3731`**), **#1 overall RMSE (`2.4359`)**, **#1 MAE (`0.1191`)**, **#1 WAPE (`141.3%`)**, and **lowest overstock capital (`13,351.2M VND`)** — saving **`743.5M VND`** economic friction vs `SeasonalNaive-7` and **`3,695.6M VND`** vs `Croston-SBA` over 56 days.
> - **Honest Holdout Trade-Off (zero post-hoc tuning):** On this single late-summer holdout, VN-holiday-aware `MovingAvg-28` edged overall WRMSSE (`0.4737` vs `0.4811`) strictly on sparse `Intermittent` SKUs (`14.7%` of units), while the Champion beat `MovingAvg-28` on **Lumpy SKUs (`61.7%` profit, `83.0%` volume: `0.2658` vs `0.2744` WRMSSE)** and slashed **Top-100 SKU MAE by `-13.1%` (`4.8346` vs `5.5637`)**.

---

## 1. Before vs. After: Audit Remediation

| Severity | Original Repo Flaw | Production Fix Implemented | Automated Gate |
|---|---|---|---|
| **CRITICAL** | Same-day target leakage (`days_since_sale` unshifted, `price_chg_7` same-day) collapsed predictions to `~1e-10` | Removed `model.ipynb`; all 73 features strictly `<= t - 1` (`UnitPrice_chg_7 = lag_1 - lag_8`) | `test_same_day_perturbation_invariance` |
| **CRITICAL** | `sales_err`, `cost_err`, `margin*`, `UnitPrice_capped` leaked into `feature_cols` | Hard import-time `FORBIDDEN_COLUMNS` gate (16 banned columns) | `test_forbidden_columns_excluded` |
| **CRITICAL** | Full-panel `.bfill()`, medians, quantiles & pre-cleaned `data/train_fixed_*.csv` (`262k` modified cost rows) | Ingest raw `train.csv` directly; `CausalPricePreprocessor` fit on train split only, zero `.bfill()` | `test_test_corruption_invariance`, `test_no_bfill_leading_price_uses_train_median` |
| **CRITICAL** | Static `sku_stats`/`croston_stats` leaked future into past & early-stopping set | Causal expanding stats (`0 .. t - 1`) + frozen-origin early stopping | `test_truncation_lookahead_invariance`, `test_direct_eval_origin_ignores_es_history` |
| **CRITICAL** | 1-step teacher-forcing validation & blend-weight leakage | Direct 2-Block Multi-Horizon (`D1–28` / `D29–56`) with zero recursion & exact M5-WRMSSE `feval` | `test_direct_horizon_strict_causality` |
| **MAJOR** | Cross-SKU rolling leakage (`shifted.rolling(w)` without groupby) | Isolated 2D `(S, T)` NumPy arrays (`float32`), zero cross-row bleed | `test_numpy_vs_pandas_feature_parity` |
| **MINOR** | `~260 MB` of CSVs & leaked notebooks (`eda1.ipynb`, `edaa.ipynb`) tracked in git + OOM crash | Untracked large CSVs, deleted legacy notebooks, chunked + subprocess-isolated (`2,076.1 MB` peak RSS) | `check_holdout_hygiene.py` (`6/6 PASS`) |

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    A["Raw train.csv<br/>(711,980 lines, 15,972 SKUs)"] --> B["DEV/TEST Physical Split<br/>(src/data.py)"]
    B --> C["work/dev_panel.npz<br/>(<= 2025-07-11)"]
    B --> D["work/gold_test_locked.npz<br/>(56d Holdout, Locked)"]
    C --> E["5-Part DEV EDA & DQ Report<br/>(src/eda_dev.py)"]
    C --> F["Causal Preprocessor & 73 Features<br/>(VN Holidays, Fourier, Peer Tiers)"]
    F --> G["DEV 3-Fold 2-Block CV<br/>(LGB Tweedie, ExtraTrees, Residual L2, XGB)"]
    G --> H["frozen_protocol.json<br/>(SHA-256 Pre-Registered)"]
    H --> I["Single-Pass Holdout Eval<br/>(src/eval_test_once.py --evaluate-test)"]
    D --> I
    I --> J["test_results.json<br/>(1 Commit, Verified)"]
    J --> K["Business VND & Segment Audit<br/>(src/business_diagnostics.py)"]
    H --> L["Submission Generator<br/>(scripts/generate_submission.py)"]
```

---

## 3. Benchmark Results

### A. DEV 3-Fold Rolling CV (`3 × 56` calendar days, `M5 Calendar WRMSSE` lower is better)

| Model | 3-Fold Mean | Fold 1 (Tết) | Fold 2 (30/4) | Fold 3 (Hè) | D1–28 | D29–56 | Active-Scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ensemble_slsqp_2block_anchors` (v2.1)** | **0.4950** | **0.4804** | 0.4664 | **0.5383** | **0.4274** | **0.4818** | **0.3680** |
| `ensemble_slsqp_2block_ml` | 0.4956 | 0.4808 | **0.4651** | 0.5411 | 0.4275 | 0.4826 | 0.3683 |
| `lgb_residual_l2` *(residual around MA-28/EWMA)* | 0.4978 | 0.4825 | 0.4713 | 0.5396 | 0.4308 | 0.4852 | 0.3697 |
| `xgb_tweedie_115` *(XGBoost 3.2 hist)* | 0.5014 | 0.4893 | 0.4679 | 0.5471 | 0.4337 | 0.4869 | 0.3743 |
| `lgb_extratrees_tweedie` | 0.5016 | 0.4870 | 0.4747 | 0.5430 | 0.4325 | 0.4891 | 0.3738 |
| `lgb_tweedie_11` | 0.5028 | 0.4812 | 0.4834 | 0.5437 | 0.4337 | 0.4887 | 0.3751 |
| `lgb_tweedie_12` | 0.5036 | 0.4820 | 0.4831 | 0.5458 | 0.4366 | 0.4886 | 0.3762 |
| `baseline_ewma_015` *(CN + VN holidays = 0)* | 0.5135 | 0.4921 | 0.5048 | 0.5435 | 0.4445 | 0.5026 | 0.3844 |
| `baseline_moving_avg_28` *(CN + VN holidays = 0)* | 0.5143 | 0.5058 | 0.5053 | 0.5319 | 0.4547 | 0.4976 | 0.3877 |
| `baseline_croston_sba` | 0.5678 | 0.5486 | 0.5534 | 0.6014 | 0.5089 | 0.5557 | 0.4124 |
| `baseline_seasonal_naive_7` | 0.6516 | 0.5579 | 0.6958 | 0.7010 | 0.5708 | 0.6536 | 0.4841 |

*Pipeline evolution on comparable `F2+F3` window:* Clean Recursive LGB (`0.5447`) → Direct v1 (`0.5081`) → Direct v2 (`0.5104`, 3-fold `0.5018`) → **Direct v2.1 (`0.5023`, 3-fold `0.4950`)**.

### B. Single-Pass Locked Holdout (`2025-07-12 .. 2025-09-05`, 46 open days) & Business Impact (VND)

| Model | M5-WRMSSE | D1–28 | D29–56 | RMSE | MAE | WAPE (%) | Lost Margin (M VND) | Overstock Cap. (M VND) | Friction `h=15%` (M VND) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`champion_v21_ensemble`** | 0.4811 | 0.4307 | **0.4569** | **2.4359** | **0.1191** | **141.3%** | 4,690.8 | **13,351.2** | 6,693.5 |
| `baseline_moving_avg_28` | **0.4737** | **0.4164** | 0.4582 | 2.5170 | 0.1224 | 145.1% | 4,632.3 | 13,581.5 | **6,669.5** |
| `baseline_ewma_015` | 0.4752 | 0.4180 | 0.4612 | 2.5447 | 0.1259 | 149.1% | **4,573.0** | 14,771.3 | 6,788.6 |
| `baseline_croston_sba` | 0.5456 | 0.5004 | 0.5257 | 2.6207 | 0.2078 | 245.5% | 4,611.9 | 38,514.4 | 10,389.0 |
| `baseline_seasonal_naive_7` | 0.6219 | 0.5890 | 0.5891 | 3.0044 | 0.1371 | 162.3% | 4,939.0 | 16,653.1 | 7,437.0 |

*Recommended production routing (future work, not retroactively tuned on holdout):* Route **Lumpy & Top-100 SKUs** (`61.7%` profit, `83.0%` volume) to `champion_v21_ensemble` (WRMSSE `0.2658` vs `0.2744` MA-28; Top-100 MAE `4.8346` vs `5.5637`), and sparse **Intermittent SKUs** (`14.7%` volume) to `MovingAvg-28` (`0.1987` vs `0.2145`).

---

## 4. Visual Diagnostics

![DEV 3-Fold CV Comparison](outputs/figures/dev_cv_comparison.png)
![Locked Holdout Diagnostics](outputs/figures/holdout_forecast_diagnostics.png)
![Top-20 Feature Importance](outputs/figures/feature_importance.png)
![Business Impact & Profit Tier Breakdown](outputs/figures/business_impact.png)

---

## 5. Repository Structure

```text
hust-hbaac/
├── config.yaml                         # Split boundaries, block configs, LGB/XGB hyperparameters
├── src/
│   ├── config.py                       # YAML loader & FORBIDDEN_COLUMNS import-time gate
│   ├── data.py                         # Raw ingestion, dense 2D PanelData, isolated DEV/TEST .npz
│   ├── holidays_vn.py                  # Vietnam Labor Code Art. 112 statutory holiday calendar
│   ├── preprocess.py                   # CausalPricePreprocessor (train-only medians/caps/quartiles)
│   ├── metrics.py                      # Exact M5 Calendar WRMSSE, active-scale, fast feval, ID parser
│   ├── features.py                     # 73 causal features (chunked 2D NumPy, peer tiers, Fourier)
│   ├── models.py                       # LGBM Tweedie/ExtraTrees/Residual/Hurdle, XGBoost, anchors
│   ├── eda_dev.py                      # Phase 1: DEV-only 5-part EDA, manifest & storage benchmark
│   ├── dev_pipeline.py                 # Phase 3: Subprocess-isolated 3-fold 2-block CV & freeze
│   ├── eval_test_once.py               # Phase 4: Single-pass locked holdout (--evaluate-test)
│   └── business_diagnostics.py         # Phase 5: VND business impact & segment error analysis
├── scripts/
│   ├── benchmark_scaling.py            # Per-scale wall-clock & peak RSS benchmark
│   ├── generate_submission.py          # Full-history refit producing Kaggle submission CSV
│   ├── run_all.sh / run_all.ps1        # Cross-platform end-to-end runners
├── tests/
│   ├── test_anti_leakage.py            # 8 strict point-in-time & zero-leakage tests
│   ├── test_parity_and_metrics.py      # 8 parity, metric, holiday & model smoke tests
│   └── test_report_consistency.py      # Report-to-JSON/CSV numeric consistency & PDF gate
├── docs/                               # GLOSSARY.md, spec_checklist.md, data_quality_report.md, handover_notes.md
├── outputs/                            # Committed CV/holdout/business CSVs, JSONs & 200-DPI figures
├── report/report.pdf                   # Publication-grade XeLaTeX technical & executive report
└── .github/workflows/ci.yml            # GitHub Actions CI running full unittest suite
```

---

## 6. Reproduce in 3 Commands

Place `train.csv` and `sample_submission.csv` at the repository root (excluded from git via `.gitignore`).

```bash
# 1. Install environment & run all anti-leakage / parity / consistency tests
uv sync && .venv/bin/python -m unittest discover -s tests -v

# 2. Run DEV-only EDA, scaling benchmark & 3-fold 2-block CV (writes frozen_protocol.json)
./scripts/run_all.sh

# 3. Generate final 56-day Kaggle submission (outputs_dev/submission_v21.csv)
.venv/bin/python -m scripts.generate_submission
```

*(Full technical narrative, EDA figures, storage/scaling benchmarks, and limitations are compiled in [report/report.pdf](report/report.pdf).)*
