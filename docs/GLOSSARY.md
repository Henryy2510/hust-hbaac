# Domain Glossary & Modeling Decisions (`hust-hbaac`)

## 1. Entities & Grain
- **SKU (`ItemCode`):** Unique product identifier (15,972 SKUs present identically in `train.csv` and `sample_submission.csv`; zero underscores in raw codes, parser still uses suffix stripping safely).
- **Transaction line:** Raw row in `train.csv` (711,980 rows across `2020-11-17` .. `2025-09-05`). Decimal separator for `UnitPrice` and `Unit Cost` is comma (`,`).
- **Business day vs. Calendar day:** Raw transactions span **1,411 business days** inside **1,754 calendar days**. Only **4 Sundays** out of 250 in ~5 years had any transaction (246 Sundays closed).
- **Sunday closure rule:** On forecast calendar days where `dayofweek == 6` (Sunday), predicted demand is `0.0` and the closed day is **not** appended into the business-day lag state (so Mon–Sat lag alignments stay consistent with business-day history).

## 2. Target & Return Handling
- **Returns:** Line rows with `Quantity < 0` represent returns/adjustments.
- **Daily net target (`y`):** `y_{s,t} = max(sum(Quantity_{s,t}), 0)`. Clipping is applied *after* daily SKU aggregation so same-day returns offset same-day sales without producing negative demand targets.
- **Daily profit (`profit`):** `sum(SalesAmount) - sum(Cost Amount)` on raw net lines (including returns), matching `Agent.md`.

## 3. Split & Purge Rationale
- **Chronological split:**
  - `DEV`: `2020-11-17` to `2025-07-11` (1,365 business days; used for EDA, feature design, CV, early stopping, and blend optimization).
  - `TEST` (Locked Holdout): `2025-07-12` to `2025-09-05` (exactly 56 calendar days, mirroring the competition horizon).
- **DEV rolling CV folds (2 × 56-calendar-day recursive folds):**
  - `fold1`: validate `2025-03-22` .. `2025-05-16` (train strictly `< 2025-03-22`, early stop on last 56 business days before `2025-03-22`).
  - `fold2`: validate `2025-05-17` .. `2025-07-11` (train strictly `< 2025-05-17`, early stop on last 56 business days before `2025-05-17`).
- **`purge_days = 0`:** Daily sales labels are realized at end-of-day (1-day label horizon, no multi-month overlapping forward-label window), and all features at day `t` strictly use information from days `<= t - 1`. Therefore zero purge gap is required between train end and forecast start; recursive rollout naturally consumes predicted `y` from day `t` onward.

## 4. Evaluation Metrics
- **Profit weights (`w_s`):** For SKU `s`, `P_s = max(sum_{t in train} profit_{s,t}, 0)` and `w_s = P_s / sum_j P_j`. SKUs with `P_s <= 0` have `w_s = 0` (zero-weight SKUs contribute `0` to WRMSSE and are forecast as `0.0`).
- **Primary Metric — M5 Calendar WRMSSE:**
  - Naive 1-step scale `scale_s` computed on the **full calendar grid** starting from SKU `s`'s first active sale day in the training window (`mean((y_t - y_{t-1})^2)`, fallback `1.0` if constant/inactive).
  - Evaluated across all **56 calendar days** (closed days have `y_true = 0`, `y_pred = 0`).
  - `WRMSSE = sum_s w_s * sqrt(MSE_s / scale_s)`.
  - Also reported decomposed into `D1–D28` (`_validation` half) and `D29–D56` (`_evaluation` half).
- **Secondary Metric — Active-Scale Calendar WRMSSE:** Uses `active_scale_s` computed only over positive-sale days (`y > 0`) for cross-reference against legacy `v6` diagnostics (note: legacy `v6` numbers are NOT comparable directly because of leakage).
- **Sample weights for LightGBM:** `row_weight_s = (w_s / m5_scale_s)` normalized so `mean(row_weight[active]) == 1.0` for gradient numerical stability while keeping exact relative WRMSSE alignment.

## 5. Leakage Taxonomy (`FORBIDDEN_COLUMNS`)
Never allowed in `FEATURE_NAMES`:
`Date`, `ItemCode`, `Quantity`, `SalesAmount`, `CostAmount`, `UnitPrice`, `UnitCost`, `UnitPrice_capped`, `UnitCost_capped`, `margin`, `margin_pct`, `margin_capped`, `sales_err`, `cost_err`, `profit`, `y`.

All price/margin/demand/recency/expanding/Croston features at business day index `t` are computed strictly from indices `<= t - 1`. Leading `NaN` prices/costs are imputed using `train_medians` fitted strictly on the fit split (never `.bfill()`).

## 6. Direct Multi-Horizon Strategy (Why Recursive Feedback Was Replaced)
- **Recursive shift problem observed on DEV Fold 1:** Recursive 1-step-ahead LightGBM models trailed `baseline_moving_avg_28` (`0.5187`) because feeding continuous predicted floats (`yp > 0`) back into sparse binary-indicator features (`days_since_last_sale`, `rnz_w`, `sale_prob_w`, `avg_nonzero_w`) instantly flipped every SKU from intermittent (`0` / `>0`) to active-every-day (`days_since_last_sale = 1`, `sale_prob_w = 1.0`), causing distribution shift and compounding explosion (`lgb_huber_log1p` jumped `0.75 -> 1.18` from D1–28 to D29–56).
- **Direct Multi-Horizon solution:** Train models on strictly causal `(origin_history <= t - h, target_calendar(t), horizon_business_days = h) -> y(t)` pairs across `leads = [3, 14, 28, 42]` (`stride = 3`). Early stopping evaluates strictly from a frozen origin (`origin_end_idx`, zero `es_panel` history). At inference, all 56 calendar days are predicted directly from the frozen cutoff history (`Sunday = 0`, closed days excluded from `horizon_business_days`). Ensembles are strictly linear (zero coupling discrepancy), inference runs in `< 1s`, and DEV Fold 1 dropped to `0.4840` (`direct_l2`) / `0.4960` (`direct_poisson`).

## 7. DEV v2 Upgrade (All 6 Combined Improvements)
1. **Vietnam statutory holiday calendar (`src/holidays_vn.py`):** Deterministic closed-day mask (Labor Code Article 112 / MOLISA: New Year, Tết, Giỗ Tổ Hùng Vương, 30/4–1/5, 2/9) plus causal `is_vn_holiday`, `days_since_prev_holiday`, and `days_to_next_holiday` features.
2. **Exact M5-WRMSSE custom `feval` & `inv_sqrt_scale` sample weights:** Early stopping uses vectorized O(N) `fast_wrmsse_on_flat_eval` directly on the frozen-origin ES slice (`short`: `[0, 24]`, `long`: `[24, 56]`); training weights use `weights / sqrt(m5_scale)` normalized to mean `1.0` on active SKUs.
3. **67 causal features (`DIRECT_FEATURE_NAMES`):** Added causal EWMA (`0.05, 0.15, 0.30`), trend ratios (`7/28, 28/84, 28/365`), store-level context (`store_rmean_7`, `store_rmean_28`, `sku_share_of_store_28`), and causal target-DOW seasonality (`sku_target_dow_rmean`, `sku_target_dow_ratio`).
4. **2-block horizon specialization + anchor shrinkage:** Separate `short` (`D1–28`, leads `[3, 14, 26]`, stride `8`) and `long` (`D29–56`, leads `[30, 42]`, stride `6`) blocks with per-block SLSQP optimization including statistical anchors (`baseline_ewma_015`, `baseline_moving_avg_28`).
5. **Diverse model families:** `LightGBM Tweedie (p=1.1, 1.2)`, `LightGBM Extra-Trees Tweedie (p=1.15)`, `XGBoost 3.2 hist Tweedie (p=1.15)`, and `LightGBM 2-Stage Hurdle (binary × positive regression)`.
6. **3-fold DEV CV (`3 × 56 = 168` calendar days):** `fold1` (`2025-01-25..2025-03-21`, Tết), `fold2` (`2025-03-22..2025-05-16`, Giỗ Tổ & 30/4–1/5), `fold3` (`2025-05-17..2025-07-11`, summer), each run in an isolated subprocess with checkpointing (`work/cv_ckpt/`) and sequential XGBoost → free → LightGBM dataset lifecycle (`max_fold_peak_rss = 1,865.1 MB`).

## 8. DEV v2.1 Upgrade (`inv_scale` + Residual L2 + Fourier + Causal Peer Tiers)
- **Why `inv_scale` (`weights / m5_scale`) outperformed `inv_sqrt_scale`:** Diagnostic on DEV Fold 3 (`d1-28`) showed `inv_scale` directly aligns tree splits with WRMSSE's exact high-margin / low-variance SKU sensitivity (`0.5286 -> 0.5082`), lifting EVERY individual ML model (`0.4978–0.5036`) above every baseline (`0.5135+`).
- **Residual L2 around causal anchor (`0.6 * rmean_28 + 0.4 * ewma_015`):** Reuses the pre-binned `dtrain_lgb` dataset with `set_label(y - anchor)`, early-stopping on exact M5-WRMSSE of `anchor + delta`. Became the **#1 single model** (`0.4978` 3-fold mean) and carried `43.4%` (`SHORT`) / `28.6%` (`LONG`) weight in the champion ensemble!
- **73 causal features:** Added Fourier calendar harmonics (`dow_sin/cos`, `woy_sin/cos`) and causal price-quartile peer-tier rolling demand (`peer_price_tier_rmean_28`, `sku_vs_peer_28`) using quartile edges fitted strictly on `fit_panel` and lagged `UnitPrice_lag_1`.
