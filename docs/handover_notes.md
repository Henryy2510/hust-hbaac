# Handover Notes (`hust-hbaac`)

## Gate 0 — Environment Fix, Repo Cleanup & Governance (2026-12-20)
- **Completed Skills:** `data-ml-workflow`, `git-guardrails`
- **Inputs Verified:** Raw `train.csv` (711,980 rows, 15,972 SKUs, `2020-11-17` .. `2025-09-05`, 1,411 business days / 1,754 calendar days); `sample_submission.csv` (31,944 rows, exact SKU match, 0 underscores); `.venv/bin/python` repaired (Python 3.11.15, pandas 3.0.3, lightgbm 4.6.0, sklearn 1.8.0).
- **Artifacts Written:** `.agents/hooks.json`, `.agents/hooks/block-dangerous-git.sh`, `.gitignore`, `config.yaml`, `docs/spec_checklist.md`, `docs/GLOSSARY.md`, `docs/handover_notes.md`.
- **Repo Cleanup:** Removed buggy tracked models (`model.ipynb`, `model_v1.ipynb`, `model_v5_lgb_1.py`, `model_v6_lgb_1.py`); untracked large CSVs while preserving local files on disk.
- **Hygiene Check:** Hook tested — `git push origin main` returned `decision: deny`.
- **Decisions & Proxies:** Binary isolated splits stored as `.npz` in `work/` (since `pyarrow` is not installed); tests run via `unittest` (since `pytest` is not installed); `purge_days = 0` documented for 1-day end-of-day target; `Sunday = 0` closed-day rule applied.
- **Open Risks / User Sign-Off Needed:** None for Gate 0; proceed to Phase 1 (DEV-only EDA).

## Gate 1 — Data Manifest, Storage Benchmark & DEV-Only 5-Part EDA (2026-12-20)
- **Completed Skills:** `exploratory-data-analysis`
- **Inputs Verified:** Raw `train.csv` reconciled exactly (`689,708 DEV + 22,272 TEST = 711,980`); `15,972` SKUs match `sample_submission.csv` (`31,944` rows); `max_date <= 2025-07-11` asserted in `load_dev_panel` and `eda_dev.py`.
- **Artifacts Written:** `work/dev_panel.npz`, `work/gold_test_locked.npz` (isolated, untracked), `outputs/tables/data_manifest.json`, `outputs/tables/storage_benchmark.csv`, `outputs/tables/dev_eda_summary.json`, `docs/data_quality_report.md`, and 4 figures in `outputs/figures/eda_*.png`.
- **Storage Benchmark Highlights:** `npz_compressed` compresses dense 2D `(15,972 x 1,365)` from `333.23 MB` to `5.43 MB` (`0.172s` read, warm OS cache).
- **Decisions & Proxies:** Legacy `data/train_fixed_*.csv` dropped due to confirmed full-span look-ahead edits; `sales_err`/`cost_err` placed in `FORBIDDEN_COLUMNS`.
- **Open Risks / User Sign-Off Needed:** None; proceed to Phase 2 (TDD anti-leakage tests + 2D NumPy feature pipeline).

## Gate 2 — TDD Anti-Leakage Suite, Causal 2D NumPy Feature Engine & Scaling Benchmark (2026-12-20)
- **Completed Skills:** `tdd`, `feature-engineering`
- **Inputs Verified:** 10/10 `unittest` checks pass in `0.092s` (forbidden-column exclusion, same-day perturbation invariance `0.0`, truncation look-ahead invariance `< 1e-12`, test-corruption invariance, no-`.bfill()` leading price test, recursive-step vs batch parity, chunked-matrix parity, NumPy-vs-Pandas feature parity, exact WRMSSE hand calculation, underscore-safe submission ID parsing).
- **Artifacts Written:** `src/preprocess.py`, `src/metrics.py`, `src/features.py`, `tests/test_anti_leakage.py`, `tests/test_parity_and_metrics.py`, `scripts/benchmark_scaling.py`, `outputs/tables/scaling_benchmark.csv`.
- **Scaling Benchmark (isolated per-scale subprocesses, `train_window_days=300`, 52 causal features, warm OS cache):**
  - `2,000 SKUs` (`600k` rows): `prep=0.078s`, `batch=0.889s`, `rec56d=0.257s`, `peak_rss=553.8 MB`
  - `4,000 SKUs` (`1.2M` rows): `prep=0.161s`, `batch=2.158s`, `rec56d=0.636s`, `peak_rss=784.3 MB`
  - `8,000 SKUs` (`2.4M` rows): `prep=0.373s`, `batch=6.145s`, `rec56d=1.359s`, `peak_rss=1380.5 MB`
  - `15,972 SKUs` (`4.79M` rows): `prep=1.720s`, `batch=11.795s`, `rec56d=2.570s`, `peak_rss=2661.2 MB`
- **Decisions & Proxies:** Chunked `build_training_matrix` (`sku_chunk_size=1024`), reduced `train_window_business_days` from `500` to `300`, and switched `LGBMWrapper` to native `lgb.train` with pre-constructed `lgb.Dataset(free_raw_data=True)` reuse across raw-target models then `set_label(log1p(y))`.
- **Open Risks / User Sign-Off Needed:** None; proceed to Phase 3 (`src/dev_pipeline.py`).

## Gate 3 — Direct Multi-Horizon DEV Modeling, Pre-Freeze Audit & Protocol Lock (2026-12-20)
- **Completed Skills:** `systematic-debugging`, `analyst-peer-reviewer`, `code-review` (self-audit against `docs/spec_checklist.md`)
- **Inputs Verified:** Isolated `work/dev_panel.npz` (`max_date = 2025-07-11`); 12/12 `unittest` checks PASS (`0.133s`); `src/dev_pipeline.py` has zero references to `gold_test_locked` / `test_results` / `--evaluate-test`; `src/eval_test_once.py --help` exits `0`.
- **Modeling Pivot (from DEV diagnostics only):**
  1. Initial recursive LightGBM run trailed `baseline_moving_avg_28` (`0.5253`) because feeding continuous predicted floats (`yp > 0`) back into sparse binary-indicator features (`days_since_last_sale`, `rnz_w`, `sale_prob_w`, `avg_nonzero_w`) collapsed every SKU to active-every-day (`lgb_huber_log1p` exploded `0.7532 -> 1.1848`).
  2. Switching to **Direct Multi-Horizon LightGBM** (frozen-origin causal history `<= t - h`, target calendar at `t`, `horizon_business_days = h`, `leads = [3, 14, 28, 42]`, `stride = 4`) eliminated recursive shift and cut Fold 1–2 WRMSSE below every baseline.
  3. Initial `direct_lgb_poisson` suffered unbounded log-link divergence (`1.4990` WRMSSE); replaced with `direct_lgb_tweedie_11` (`p = 1.1`) which converged cleanly (`0.5087` mean M5-WRMSSE). Added `< 0.02` SLSQP weight pruning to block spurious noise weights.
- **DEV CV Summary (2 x 56-Day Calendar Folds, Lower is Better):**
  - `ensemble_slsqp_direct` (champion): `0.508144` (`d1-28=0.4893`, `d29-56=0.4610`, `active_scale=0.3832`, `RMSE=3.8552`, `MAE=0.1339`)
  - `direct_lgb_tweedie_11`: `0.508708` (`iters=105/111`, frozen `108`)
  - `direct_lgb_tweedie_12`: `0.509180` (`iters=94/97`, frozen `96`)
  - `ensemble_equal_direct`: `0.509414`
  - `direct_lgb_l2`: `0.515973` (`iters=175/64`, frozen `120`)
  - `baseline_moving_avg_28`: `0.525313`
  - `direct_lgb_tweedie_13`: `0.526446` (`iters=84/84`, frozen `84`)
  - `baseline_croston_sba`: `0.584859`
  - `baseline_seasonal_naive_7`: `0.703339`
- **Frozen Protocol:** `outputs/tables/frozen_protocol.json`
  - `champion_model`: `ensemble_slsqp_direct`
  - `blend_weights`: `direct_lgb_tweedie_11 = 0.5465`, `direct_lgb_tweedie_12 = 0.4274`, `direct_lgb_l2 = 0.0261`, `direct_lgb_tweedie_13 = 0.0`
  - `protocol_sha256`: `3b0202e8440bad2b51a4fb47e0a7a2f316df17ef09609502e9a091772baa1666`
  - `runtime`: `wall=292.7s`, `peak_rss=3722.9 MB` (completed cleanly with zero OOM)
- **Peer-Review & Code-Review Audit Sign-Off:**
  - All 6 prior audit flaws (C1–C5, M1, m1–m2) resolved and covered by automated unit tests or hygiene checks. Zero `Critical` findings remain.
  - Known minor limitation: `peak_rss=3,722.9 MB` on `3.6–3.85M x 53` training matrix during Dataset construction (documented; runs cleanly in < 5 min on 12-core machine).
- **Hygiene Check:** Pending `check_holdout_hygiene.py --stage pre-freeze` after freeze commit.
- **Open Risks / User Sign-Off Needed:** **HARD STOP GATE 3** — awaiting explicit user approval before running `eval_test_once.py --evaluate-test` (Phase 4) and generating `scripts/generate_submission.py`, `README.md`, and `report/report.pdf` (Phase 5).

## Gate 3 (v2 Upgrade) — 6-Lever Multi-Family 2-Block 3-Fold DEV CV (2026-12-20)
- **Completed Improvements (DEV-only, zero holdout access):**
  1. Vietnam statutory holiday calendar (`src/holidays_vn.py`: `Sunday + VN holiday = 0` + 3 holiday-distance features).
  2. Custom exact M5-WRMSSE early-stopping `feval`/`custom_metric` (`fast_wrmsse_on_flat_eval`) + `inv_sqrt_scale` weights.
  3. 67 strictly causal features (EWMA `0.05/0.15/0.30`, trend ratios, store-level context, target-DOW seasonality).
  4. 2-block horizon split (`short`: D1–28, `long`: D29–56) + per-block SLSQP blend with statistical anchors (`baseline_ewma_015`, `baseline_moving_avg_28`).
  5. Diverse families: LightGBM Tweedie `1.1/1.2`, LightGBM Extra-Trees Tweedie `1.15`, XGBoost 3.2 `hist` Tweedie `1.15`, and LightGBM 2-Stage Hurdle.
  6. 3-fold DEV CV (`fold1` Tết, `fold2` Giỗ Tổ/30-4/1-5, `fold3` summer) with isolated subprocess per fold, checkpointing, and sequential XGBoost → free → LightGBM lifecycle (`max_fold_peak_rss = 1,865.1 MB`, down >50% from v1's `3,722.9 MB`).
- **Tests Verified:** 15/15 `unittest` checks PASS (`0.473s`). `src/eval_test_once.py --help` exits `0`. Zero holdout references in `src/dev_pipeline.py`.
- **3-Fold DEV CV Summary (`M5 Calendar WRMSSE`, lower is better):**
  - `ensemble_slsqp_2block_anchors` (champion): **`0.501837`** (`fold1=0.4848`, `fold2=0.4794`, `fold3=0.5413`; `d1-28=0.4358`, `d29-56=0.4891`, `active_scale=0.3720`, `RMSE=3.6210`, `MAE=0.1450`, `F2+F3=0.5104`)
  - `ensemble_slsqp_2block_ml`: `0.508371` (`fold1=0.4910`, `fold2=0.4843`, `fold3=0.5499`)
  - `lgb_tweedie_11`: `0.512965`
  - `baseline_ewma_015`: `0.513459`
  - `lgb_extratrees_tweedie`: `0.513772`
  - `baseline_moving_avg_28`: `0.514327`
  - `lgb_tweedie_12`: `0.515070`
  - `xgb_tweedie_115`: `0.530671`
  - `lgb_hurdle_2stage`: `0.541715`
  - `baseline_croston_sba`: `0.567814`
  - `baseline_seasonal_naive_7`: `0.651574`
- **Frozen Protocol v2:** `outputs/tables/frozen_protocol.json`
  - `SHORT (D1–28)`: `0.2546 lgb_tweedie_11 + 0.2799 xgb_tweedie_115 + 0.4656 baseline_ewma_015`
  - `LONG  (D29–56)`: `0.2618 lgb_tweedie_11 + 0.3436 lgb_extratrees_tweedie + 0.1074 baseline_moving_avg_28 + 0.2872 baseline_ewma_015`
  - `protocol_sha256`: `6f54bc9b1214b96121e1d557ec019582f622568bfb9537de2dec4458237e39ac`
- **Note on v1 vs v2 comparison on `F2+F3`:** `v2` improved Fold 2 (`0.4828 -> 0.4794`), cut `active_scale` to `0.3720`, and halved peak RSS (`3,723 MB -> 1,865 MB`), while `F2+F3` mean (`0.5104`) sits `+0.0022` above v1 (`0.5081`) because v2 weights are regularized across 3 folds (including Tết Fold 1) and trained at low-RAM `stride=8/6`, `max_bin=63/127`.
- **Open Risks / User Sign-Off Needed:** **HARD STOP GATE 3** — awaiting explicit user approval before running `eval_test_once.py --evaluate-test` (Phase 4) and generating `scripts/generate_submission.py`, `README.md`, and `report/report.pdf` (Phase 5).

## Gate 3 (v2.1 Upgrade) — `inv_scale` + Residual L2 + 73 Features + Top-20 Gain Importance (2026-12-21)
- **Upgrades Applied (DEV-only, zero holdout access):** `sample_weight_mode=inv_scale`, `LGBMResidualWrapper` around causal `0.6*rmean_28 + 0.4*ewma_015`, 4 Fourier harmonics + 2 causal price-quartile peer-tier features (`73` total), Top-20 LightGBM vs XGBoost gain importance (`outputs/tables/feature_importance_dev.csv`, `outputs/figures/feature_importance.png`).
- **Tests Verified:** 16/16 `unittest` checks PASS (`0.421s`), including `price_quartile_edges_` corruption invariance and `LGBMResidualWrapper` smoke test.
- **3-Fold DEV v2.1 CV Summary (`M5 Calendar WRMSSE`, lower is better):**
  - `ensemble_slsqp_2block_anchors` (champion): **`0.495006`** (`fold1=0.4804`, `fold2=0.4664`, `fold3=0.5383`; `d1-28=0.4274`, `d29-56=0.4818`, `active_scale=0.3680`, **`F2+F3=0.5023`** — beats v1 `0.5081`, v2 `0.5104`, and every baseline!)
  - `ensemble_slsqp_2block_ml`: `0.495644`
  - `lgb_residual_l2`: `0.497779` (#1 single model!)
  - `xgb_tweedie_115`: `0.501431`
  - `lgb_extratrees_tweedie`: `0.501595`
  - `lgb_tweedie_11`: `0.502754`
  - `lgb_tweedie_12`: `0.503642`
  - `baseline_ewma_015`: `0.513459`
  - `baseline_moving_avg_28`: `0.514327`
  - `baseline_croston_sba`: `0.567814`
  - `baseline_seasonal_naive_7`: `0.651574`
- **Frozen Protocol v2.1:** `outputs/tables/frozen_protocol.json`
  - `SHORT (D1–28)`: `0.4337 lgb_residual_l2 + 0.4148 xgb_tweedie_115 + 0.0607 lgb_tweedie_11 + 0.0909 baseline_ewma_015`
  - `LONG  (D29–56)`: `0.5030 xgb_tweedie_115 + 0.2859 lgb_residual_l2 + 0.2111 baseline_moving_avg_28`
  - `protocol_sha256`: `3ef96e5b146c1400a07401c202c99077920240adebe3fb6d54abc9a93d0ee528`
  - `runtime`: `wall=606.3s`, `max_fold_peak_rss=2076.1 MB`
- **Open Risks / User Sign-Off Needed:** **HARD STOP GATE 3** — awaiting explicit user approval to run **Phase 4** (`eval_test_once.py --evaluate-test` once) + **Full WOW Phase 5** (Business Impact VND simulation, Error Analysis, CI, remove legacy `eda*.ipynb`, `scripts/generate_submission.py`, Staff-grade `README.md`, and `report/report.pdf`).

## Gate 4 — Single-Pass Locked Holdout Evaluation (2026-12-21)
- **Single Holdout Commit:** `75ae685` (`outputs/tables/test_results.json`, `outputs/figures/holdout_forecast_diagnostics.png`), strictly after `frozen_protocol.json` (`8a500ad`, SHA-256 `3ef96e5b146c1400...`).
- **Locked Window:** `2025-07-12 .. 2025-09-05` (`56` calendar days, `46` open days, `15,972` SKUs, includes National Day `2025-09-02`).
- **Single-Pass Results (`champion_v21_ensemble`):**
  - `m5_calendar_wrmsse`: `0.481120` (`d1-28=0.430680`, `d29-56=0.456902`, `active_scale=0.373132`)
  - `calendar_rmse`: **`2.435943`** (best across all models & baselines!)
  - `calendar_mae`: **`0.119083`** (best across all models & baselines!)
  - Reference baselines (same VN-holiday rule): `moving_avg_28=0.473749` (`RMSE=2.5170`, `MAE=0.1224`, `d29-56=0.4582`), `ewma_015=0.475176`, `croston_sba=0.545552`, `seasonal_naive_7=0.621878`.
  - **Honest Post-Holdout Finding:** Champion won on `RMSE` (`-3.2%`), `MAE` (`-2.7%`), and `D29–56` WRMSSE (`0.4569` vs `0.4582`), and beat `Croston-SBA` and `SeasonalNaive-7` decisively, while `baseline_moving_avg_28` edged overall `M5-WRMSSE` by `-0.0074` (`D1–28`). Diagnostics also show `-13.0%` aggregate under-forecast bias (`64,763` pred vs `74,413` actual units) — documented transparently in Limitations rather than refitting or tuning on TEST.
- **Hygiene Check:** `check_holdout_hygiene.py --stage post-test` -> **`Summary: 6 PASS, 0 WARN, 0 ERROR`** (exit `0`).

## Gate 5 — Reporting, Business Diagnostics, CI & Final Verification (2026-12-21)
- **Completed Skills:** `show-me`, `present-analysis`, `pdf-writer`, `verification-before-completion`, `release-prep`
- **Artifacts Written:** `src/business_diagnostics.py`, `outputs/tables/business_impact.csv`, `outputs/tables/segment_error_analysis.csv`, `outputs/figures/business_impact.png`, `scripts/generate_submission.py`, `scripts/run_all.sh`, `scripts/run_all.ps1`, `.github/workflows/ci.yml`, `tests/test_report_consistency.py`, `README.md`, `report/header.tex`, `report/report.md`, `report/report.pdf` (`11` pages, `1.17 MB`, embedded Unicode fonts `NotoSans` + `DejaVuSansMono`).
- **Legacy Cleanup Complete:** Deleted `eda1.ipynb` and `edaa.ipynb` (in addition to `model.ipynb`, `model_v1.ipynb`, `model_v5_lgb_1.py`, `model_v6_lgb_1.py`).
- **Submission Verified:** `outputs_dev/submission_v21.csv` (`31944x29`, `2025-09-06..2025-10-31`, `q50=0.0026`, `q90=0.0865`, `q99=1.3322`, `total_units=67,919.9`, all finite & `>= 0`).
- **Visual Verification:** Inspected rendered pages 4, 7, 8, 9, and 10 via `pdftoppm` + `read_file`; zero clipped tables, overflow, or missing Vietnamese glyphs.
- **Final Verification:** All `19/19` unit & consistency tests PASS; `check_holdout_hygiene.py --stage final` pending post-commit verification.
