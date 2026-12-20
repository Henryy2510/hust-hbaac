# Data Quality & 5-Part EDA Report (DEV Only)

> **Holdout Isolation Assertion:** All EDA statistics, quantiles, and figures below were computed strictly on `DEV` rows (`Date <= 2025-07-11`). Locked `TEST` (`2025-07-12 .. 2025-09-05`) was **never inspected** during EDA.

## 1. Inventory, Grain & Primary-Key Completeness
- **Raw source (`train.csv`):** `711,980` line-level transactions, SHA-256 `268f5b6f185fb53d...`
- **DEV split:** `689,708` raw rows, `1365` business days inside `1698` calendar days (`2020-11-17` to `2025-07-11`).
- **Locked TEST split (isolated in `work/gold_test_locked.npz`):** `22,272` raw rows, `56` calendar days (`46` open business days).
- **Reconciliation:** `689,708 + 22,272 = 711,980` (exact match); `15,972` unique SKUs match `sample_submission.csv` (`31,944` rows, 0 underscore collisions).
- **Sunday closure:** Only `4` of `242` Sundays in DEV had any transaction (`98.35%` closed). Treatment: forecast `0.0` on Sundays and exclude closed days from the business-day lag state.

## 2. Structural vs Informative Missingness & Return/Error Audit
| Anomaly (DEV raw lines) | Count | Share (%) | Treatment & Justification |
|---|---:|---:|---|
| `Quantity < 0` (returns) | 36,398 | 5.28% | Netted inside daily `(Date, ItemCode)` sum, then `y = clip(sum(Quantity), 0)`; prices extracted from `Quantity > 0` lines only. |
| `Quantity == 0` | 3,091 | 0.45% | Retained in net revenue/cost profit sums; excluded from positive-sale price extraction. |
| `Q > 0 & UnitPrice <= 0` | 10,340 | 1.50% | Treated as missing (`NaN`) and causally forward-filled; leading `NaN`s imputed with `fit_panel` median (never `.bfill()`). |
| `Q > 0 & UnitCost <= 0` | 18,213 | 2.64% | Same causal forward-fill + `fit_panel` median rule as `UnitPrice`. |
| `Q > 0 & |Sales - Q*P| > 1` | 249,002 | 36.10% | Discounts/VAT/rounding discrepancies. **Excluded from features** (`sales_err` is 0 on non-sale days and leaks `y > 0`!). |
| `Q > 0 & |Cost - Q*C| > 1` | 4,985 | 0.72% | Same-day target proxy. **Excluded from features** via `FORBIDDEN_COLUMNS`. |

### Why legacy pre-cleaned CSVs (`data/train_fixed_*.csv`) were dropped
- Comparing `data/train_fixed_ffill.csv` against raw `train.csv` showed **22,221 modified `UnitPrice` rows** and **262,313 modified `Unit Cost` rows** computed across the entire 2020–2025 span *before* train/validation splitting (classic look-ahead leakage). Our pipeline ingests raw `train.csv` directly and runs `CausalPricePreprocessor` strictly inside each fold.

## 3. Distributions, Outliers & Profit Weight Concentration (DEV)
- **Dense panel sparsity:** `97.89%` of `(SKU, business_day)` cells have `y = 0`.
- **Profit weights:** `13,796` SKUs have positive cumulative DEV profit; `2,176` SKUs have `profit <= 0` (zero weight, forecast `0.0`).
- **Pareto concentration:** Top 100 SKUs = `39.8%`, Top 1,000 = `74.8%`, Top 5,000 = `95.9%` of total WRMSSE weight.
- **DEV `UnitPrice` (positive sales):** p0.1 = `8,000.0`, median = `330,000.0`, p99.9 = `10,500,000.0`.
- **DEV `UnitCost` (positive sales):** p0.1 = `190.0`, median = `240,630.1`, p99.9 = `7,689,961.0`.
- Outlier winsorization bounds (`p0.1` / `p99.9`) are fitted strictly inside `CausalPricePreprocessor.fit(fit_panel)`.

## 4. Temporal Regime Drift & Seasonality
- Daily total demand across active SKUs averages `1,772.3` units/business day (median `1,716.0`).
- See `outputs/figures/eda_temporal_demand.png` and `outputs/figures/eda_dow_seasonality.png`.

## 5. Intermittency Regimes (Syntetos-Boylan) & Modeling Hand-Off
| Regime | SKU Count | Share (%) | Implication |
|---|---:|---:|---|
| Smooth (`ADI < 1.32, CV^2 < 0.49`) | 0 | 0.00% | Standard lag/rolling signals effective. |
| Erratic (`ADI < 1.32, CV^2 >= 0.49`) | 0 | 0.00% | High variance; Huber/log1p + Tweedie help stabilize. |
| Intermittent (`ADI >= 1.32, CV^2 < 0.49`) | 9,168 | 57.40% | Zero-inflated; Tweedie/Poisson + causal Croston SBA features. |
| Lumpy (`ADI >= 1.32, CV^2 >= 0.49`) | 2,846 | 17.82% | Hardest regime; sample-weighting prevents over-chasing low-profit spikes. |
| Insufficient (`< 2` active days in DEV) | 3,958 | 24.78% | Dominated by low/zero profit weight; causal expanding priors fallback safely. |

## Storage Benchmark (DEV)
| Format | Scope | Size (MB) | Write (s) | Read (s) | Cache State |
|---|---|---:|---:|---:|---|
| `csv` | sparse_daily (490,588 rows) | 35.320 | 1.976 | 0.257 | warm_os_page_cache |
| `csv.gz` | sparse_daily (490,588 rows) | 6.661 | 8.675 | 0.354 | warm_os_page_cache |
| `npz_uncompressed` | dense_2d (15972x1365) | 333.229 | 0.166 | 0.092 | warm_os_page_cache |
| `npz_compressed` | dense_2d (15972x1365) | 5.432 | 1.222 | 0.172 | warm_os_page_cache |

## Figures Generated
- `outputs/figures/eda_temporal_demand.png`
- `outputs/figures/eda_dow_seasonality.png`
- `outputs/figures/eda_sku_sparsity_profit.png`
- `outputs/figures/eda_price_anomalies.png`
