# HUST Retail Demand Forecasting

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Unit Tests](https://img.shields.io/badge/tests-19_passing-brightgreen)

Daily demand forecasting pipeline for 15,972 SKUs over a 56-day calendar horizon. The dataset is heavily zero-inflated (97.9% zero cells, no smooth SKUs) and follows the Vietnamese retail calendar. Models are trained with a 2-block direct multi-horizon strategy, strict point-in-time feature causality, and a single-pass holdout evaluation. Peak memory stays at 2.08 GB on a 12-CPU machine.

## Summary (Protocol v2.1)

- **3-fold DEV CV (3 × 56 days):** 0.4950 M5 Calendar WRMSSE (-24.0% vs SeasonalNaive-7, -3.6% vs EWMA-0.15, -3.8% vs MovingAvg-28), outperforming all individual models and baselines.
- **Locked 56-day holdout (2025-07-12 to 2025-09-05):** 0.4811 WRMSSE (D1–28: 0.4307, D29–56: 0.4569, active-scale: 0.3731) with the lowest RMSE (2.4359), MAE (0.1191), WAPE (141.3%), and overstock capital (13,351.2M VND). At a 15% holding rate, estimated economic friction is 743.5M VND lower than SeasonalNaive-7 and 3,695.6M VND lower than Croston-SBA.
- **Error breakdown:** On this single late-summer holdout, MovingAvg-28 slightly edged overall WRMSSE (0.4737 vs 0.4811) on sparse intermittent SKUs (14.7% of volume), whereas the ensemble performed better on lumpy SKUs (61.7% of profit, 83.0% of volume: 0.2658 vs 0.2744 WRMSSE) and reduced Top-100 SKU MAE by 13.1% (4.8346 vs 5.5637).

The holdout evaluation was run once against the locked protocol (`outputs/tables/frozen_protocol.json`, SHA-256 `3ef96e5b146c1400`).

---

## 1. Data Design & Tests

| Area                              | Implementation                                                                                                                                                | Test                                                                                       |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Causal features                   | All 73 lag, rolling, EWMA, recency, expanding, and price-change (`UnitPrice_chg_7 = lag_1 - lag_8`) features use history `<= t - 1`                           | `test_same_day_perturbation_invariance`                                                    |
| Excluded columns                  | Import-time `FORBIDDEN_COLUMNS` check blocks 16 same-day target, revenue, cost, margin, and error columns                                                     | `test_forbidden_columns_excluded`                                                          |
| Train-only preprocessing          | Reads raw `train.csv`; `CausalPricePreprocessor` fits on each training fold with forward-fill, train-median fallback, and train quantile caps (no `.bfill()`) | `test_test_corruption_invariance`, `test_no_bfill_leading_price_uses_train_median`         |
| Expanding priors & early stopping | Expanding SKU and Croston SBA statistics use `0 .. t - 1`; early stopping evaluates from a frozen historical origin                                           | `test_truncation_lookahead_invariance`, `test_direct_eval_origin_ignores_es_history`       |
| Direct 2-block horizon            | Separate D1–28 and D29–56 direct models with no recursive teacher-forcing and exact M5-WRMSSE `feval`                                                         | `test_direct_horizon_strict_causality`                                                     |
| Isolated 2D NumPy ops             | Vectorized `(S, T)` `float32` arrays prevent cross-SKU bleeding and match the Pandas reference                                                                | `test_numpy_vs_pandas_feature_parity`, `test_chunked_training_matrix_matches_batch_tensor` |
| Reproducible repo state           | Chunked matrices, subprocess-isolated CV folds (2,076.1 MB peak RSS), committed protocol lock, no raw CSVs in git                                             | `test_repo_hygiene_no_root_notebooks_or_tracked_csvs`                                      |

---

## 2. Project Architecture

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
    I --> J["test_results.json<br/>(Locked Output)"]
    J --> K["Business VND & Segment Diagnostics<br/>(src/business_diagnostics.py)"]
    H --> L["Submission Generator<br/>(scripts/generate_submission.py)"]
```

---

## 3. Results

### A. DEV 3-Fold Rolling CV (M5 Calendar WRMSSE, lower is better)

Each fold spans 56 calendar days across Tết (Fold 1), Giỗ Tổ & 30/4–1/5 (Fold 2), and summer (Fold 3).

| Model                                    | 3-Fold Mean | Fold 1 (Tết) | Fold 2 (30/4) | Fold 3 (Hè) |      D1–28 |     D29–56 | Active-Scale |
| ---------------------------------------- | ----------: | -----------: | ------------: | ----------: | ---------: | ---------: | -----------: |
| **ensemble_slsqp_2block_anchors (v2.1)** |  **0.4950** |   **0.4804** |        0.4664 |  **0.5383** | **0.4274** | **0.4818** |   **0.3680** |
| ensemble_slsqp_2block_ml                 |      0.4956 |       0.4808 |    **0.4651** |      0.5411 |     0.4275 |     0.4826 |       0.3683 |
| lgb_residual_l2 (residual on MA-28/EWMA) |      0.4978 |       0.4825 |        0.4713 |      0.5396 |     0.4308 |     0.4852 |       0.3697 |
| xgb_tweedie_115 (XGBoost 3.2 hist)       |      0.5014 |       0.4893 |        0.4679 |      0.5471 |     0.4337 |     0.4869 |       0.3743 |
| lgb_extratrees_tweedie                   |      0.5016 |       0.4870 |        0.4747 |      0.5430 |     0.4325 |     0.4891 |       0.3738 |
| lgb_tweedie_11                           |      0.5028 |       0.4812 |        0.4834 |      0.5437 |     0.4337 |     0.4887 |       0.3751 |
| lgb_tweedie_12                           |      0.5036 |       0.4820 |        0.4831 |      0.5458 |     0.4366 |     0.4886 |       0.3762 |
| baseline_ewma_015 (closed days = 0)      |      0.5135 |       0.4921 |        0.5048 |      0.5435 |     0.4445 |     0.5026 |       0.3844 |
| baseline_moving_avg_28 (closed days = 0) |      0.5143 |       0.5058 |        0.5053 |      0.5319 |     0.4547 |     0.4976 |       0.3877 |
| baseline_croston_sba                     |      0.5678 |       0.5486 |        0.5534 |      0.6014 |     0.5089 |     0.5557 |       0.4124 |
| baseline_seasonal_naive_7                |      0.6516 |       0.5579 |        0.6958 |      0.7010 |     0.5708 |     0.6536 |       0.4841 |

On the shared F2+F3 DEV window: recursive LGB (0.5447), direct v1 (0.5081), direct v2 (0.5104, 3-fold 0.5018), direct v2.1 (0.5023, 3-fold 0.4950).

### B. Locked Holdout (2025-07-12 to 2025-09-05, 46 open days) & Cost Simulation

Unit prices and gross margins are taken from the last business day of DEV.

| Model                     |  M5-WRMSSE |      D1–28 |     D29–56 |       RMSE |        MAE |       WAPE | Lost Margin (M VND) | Overstock Cap. (M VND) | Friction h=15% (M VND) |
| ------------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ------------------: | ---------------------: | ---------------------: |
| **champion_v21_ensemble** |     0.4811 |     0.4307 | **0.4569** | **2.4359** | **0.1191** | **141.3%** |             4,690.8 |           **13,351.2** |                6,693.5 |
| baseline_moving_avg_28    | **0.4737** | **0.4164** |     0.4582 |     2.5170 |     0.1224 |     145.1% |             4,632.3 |               13,581.5 |            **6,669.5** |
| baseline_ewma_015         |     0.4752 |     0.4180 |     0.4612 |     2.5447 |     0.1259 |     149.1% |         **4,573.0** |               14,771.3 |                6,788.6 |
| baseline_croston_sba      |     0.5456 |     0.5004 |     0.5257 |     2.6207 |     0.2078 |     245.5% |             4,611.9 |               38,514.4 |               10,389.0 |
| baseline_seasonal_naive_7 |     0.6219 |     0.5890 |     0.5891 |     3.0044 |     0.1371 |     162.3% |             4,939.0 |               16,653.1 |                7,437.0 |

---

## 4. Charts

![DEV 3-Fold CV Comparison](outputs/figures/dev_cv_comparison.png)
![Locked Holdout Diagnostics](outputs/figures/holdout_forecast_diagnostics.png)
![Top-20 Feature Importance](outputs/figures/feature_importance.png)
![Business Impact & Profit Tier Breakdown](outputs/figures/business_impact.png)

---

## 5. Repository Architect Summarize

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
│   ├── eda_dev.py                      # DEV-only EDA, manifest & storage benchmark
│   ├── dev_pipeline.py                 # Subprocess-isolated 3-fold 2-block CV & protocol freeze
│   ├── eval_test_once.py               # Single-pass locked holdout (--evaluate-test)
│   └── business_diagnostics.py         # VND cost simulation & segment error breakdown
├── scripts/
│   ├── benchmark_scaling.py            # Per-scale wall-clock & peak RSS benchmark
│   ├── generate_submission.py          # Full-history refit producing submission CSV
│   └── run_all.sh / run_all.ps1        # Cross-platform end-to-end runners
├── tests/
│   ├── test_anti_leakage.py            # 8 point-in-time & zero-leakage tests
│   ├── test_parity_and_metrics.py      # 8 parity, metric, holiday & model smoke tests
│   └── test_report_consistency.py      # Report/output consistency, repo hygiene & PDF checks
├── docs/                               # GLOSSARY.md, spec_checklist.md, data_quality_report.md
├── outputs/                            # CV/holdout/business tables & figures
├── report/report.pdf                   # Technical & executive PDF report (XeLaTeX)
└── .github/workflows/ci.yml            # GitHub Actions running the unittest suite
```

---

## 6. Reproduce method

```bash
# 1. Install dependencies and run tests
uv sync && .venv/bin/python -m unittest discover -s tests -v

# 2. Run All
./scripts/run_all.sh

# 3. Run results (outputs_dev/submission_v21.csv)
.venv/bin/python -m scripts.generate_submission
```

Full EDA plots, benchmarks, methodology notes, and limitations are in [report/report.pdf](report/report.pdf).
