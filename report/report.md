---
pagetitle: "Direct Multi-Horizon Demand Forecasting for Intermittent Retail Panels: Evidence from Vietnam"
author-meta: "Henryy2510"
date-meta: "December 2026"
---

```{=latex}
\thispagestyle{plain}
\begin{center}
  {\footnotesize\textsc{\color{muted}Working Paper \enspace|\enspace Quantitative Retail Analytics}}\\[8pt]
  {\LARGE\bfseries\color{accent} Direct Multi-Horizon Demand Forecasting for Intermittent Retail Panels: Evidence from Vietnam}\\[10pt]
  {\large Henryy2510}\\[3pt]
  {\small\itshape December 2026}
\end{center}

\begin{journalabstract}
\textbf{Purpose --} This study investigates daily multi-horizon demand forecasting across a large-scale, highly intermittent Vietnamese retail assortment in which extreme zero inflation, skewed profit concentration, and statutory lunar calendar closures pose severe challenges to conventional forecasting methods.

\textbf{Design/methodology/approach --} Using 711,980 transaction-level records covering 15,972 stock-keeping units (SKUs) from November 2020 to September 2025, we evaluate classical statistical benchmarks, recursive gradient boosting, and a two-block direct multi-horizon ensemble combining LightGBM Residual L2, Tweedie, Extra-Trees, and XGBoost learners with statistical anchor shrinkage. All transformations and covariates are strictly causal, and model selection relies on a three-fold rolling cross-validation design covering Lunar New Year (Tết), national holidays, and summer demand prior to a single-pass 56-day out-of-sample holdout.

\textbf{Findings --} Across the three rolling validation folds, the two-block direct ensemble attains an M5 Calendar WRMSSE of 0.4950, outperforming every individual learner and reducing error by 24.0\% relative to a seasonal naive benchmark (0.6516) and by 3.8\% relative to a 28-day moving average (0.5143). On the locked 56-day holdout (July 12 to September 5, 2025), the ensemble achieves the lowest RMSE (2.4359), MAE (0.1191), WAPE (141.3\%), long-horizon D29--56 WRMSSE (0.4569), and overstock capital (13,351.2M VND), while regime decomposition reveals a 13.1\% MAE reduction on Top-100 SKUs and stronger accuracy on lumpy SKUs (0.2658 vs. 0.2744 WRMSSE). By contrast, a holiday-aware 28-day moving average slightly edges overall holdout WRMSSE (0.4737 vs. 0.4811) purely through sparse intermittent items.

\textbf{Originality/value --} This paper documents how recursive covariate feedback induces distribution shift in sparse retail panels, demonstrates that inverse-scale residual boosting over direct horizon blocks substantially improves accuracy under profit-weighted loss, and translates statistical forecast errors into monetary inventory friction in Vietnamese Dong.

\vspace{2pt}
\textbf{Keywords:} Demand forecasting; Intermittent demand; Direct multi-horizon forecasting; Gradient boosting; Retail inventory; Vietnam
\end{journalabstract}
```

# 1. Introduction

Accurate SKU-level demand forecasting is a foundational input to retail replenishment, working-capital allocation, and service-level management. Over a two-month ordering horizon, forecast errors translate asymmetrically into economic losses: under-forecasting depletes high-margin items and foregoes realized gross profit, whereas over-forecasting ties up working capital in slow-moving inventory and exposes firms to holding and obsolescence costs. These challenges intensify dramatically when retailers manage tens of thousands of slow-moving SKUs characterized by sporadic demand arrivals, irregular order sizes, and stark Pareto concentration in profitability.

The Vietnamese retail setting analyzed in this paper exhibits three structural features that distinguish it from canonical Western grocery benchmarks. First, sparsity is extreme: across 15,972 SKUs observed over 1,365 development business days, 97.89% of SKU-day cells record zero sales, and not a single SKU qualifies as "smooth" under the Syntetos and Boylan (2005) taxonomy. Second, economic relevance is highly concentrated, with the top 100 SKUs accounting for 39.8% of total profit weight and the top 1,000 accounting for 74.8%, while 2,176 SKUs generate non-positive cumulative profit. Third, retail activity is punctuated by near-complete Sunday closures (98.35% closed in the development sample) and weekday statutory holidays governed by the Vietnam Labor Code (Article 112), including the lunar Tết Nguyên Đán, Giỗ Tổ Hùng Vương (10th day of the third lunar month), Reunification and Labor Days (April 30–May 1), and National Day (September 2), during which sales drop deterministically to zero.

Against this backdrop, designing a reliable 56-day forecasting pipeline requires resolving two core methodological tensions. The first concerns multi-step forecasting strategy: standard recursive one-step-ahead machine learning models feed predicted quantities back into lag and recency features at inference time. In zero-inflated panels, however, replacing binary historical sale indicators with strictly positive floating-point forecasts induces rapid covariate distribution shift, collapsing "days since last sale" features and degrading long-horizon accuracy below simple moving averages. The second concerns objective alignment: unweighted error measures such as RMSE and MAE reward smoothing low-value SKUs, whereas retail decision-making depends on profit-weighted scaled errors analogous to the M5 Weighted Root Mean Squared Scaled Error (WRMSSE).

We address both tensions by formulating a strictly causal, two-block direct multi-horizon forecasting framework. Separating the 56-day calendar horizon into short-term (Days 1–28) and long-term (Days 29–56) estimation blocks eliminates recursive feedback entirely and allows heterogeneous model families to specialize by forecast lead. Combining exact inverse-scale WRMSSE sample weights with residual gradient boosting around a causal moving-average/EWMA anchor aligns model training directly with economic loss. To ensure unbiased out-of-sample inference, all parameters, winsorization bounds, peer-tier thresholds, and blend weights are finalized across three chronological cross-validation folds inside the development sample prior to a single locked evaluation on the final 56 calendar days.

Empirically, all five direct machine learning models surpass every statistical benchmark across the three rolling cross-validation folds (0.4978 to 0.5036 versus 0.5135 and above). LightGBM Residual L2 ranks first among individual learners (0.4978), while the two-block convex ensemble incorporating statistical anchor shrinkage achieves an overall M5 Calendar WRMSSE of 0.4950—a 24.0% reduction relative to seasonal naive forecasts (0.6516) and a 3.8% reduction relative to a 28-day moving average (0.5143). On the single-pass 56-day holdout, the locked ensemble delivers the lowest RMSE (2.4359), MAE (0.1191), WAPE (141.3%), long-horizon D29–56 WRMSSE (0.4569), and overstock capital (13,351.2 million VND), lowering estimated economic friction by 743.5 million VND relative to seasonal naive forecasts and by 3,695.6 million VND relative to Croston-SBA at a 15% holding-cost rate. Sub-sample decomposition highlights an informative economic trade-off: although the 28-day moving average slightly edges overall holdout WRMSSE (0.4737 vs. 0.4811) on sparse intermittent SKUs representing 14.7% of volume, the ensemble outperforms on lumpy SKUs (61.7% of profit weight and 83.0% of volume: 0.2658 vs. 0.2744 WRMSSE) and reduces Top-100 SKU MAE by 13.1% (4.8346 vs. 5.5637).

This paper makes three main contributions. First, it provides large-scale empirical evidence on intermittent daily retail demand forecasting in Vietnam, explicitly modeling lunar and statutory calendar closures within a 15,972-SKU panel. Second, it diagnoses recursive distribution shift in intermittent gradient boosting and demonstrates that two-block direct multi-horizon residual learning with exact WRMSSE-aligned weighting and early stopping systematically outperforms both recursive trees and classical intermittent-demand estimators. Third, it bridges statistical evaluation and inventory economics by translating out-of-sample forecast errors into lost gross profit and overstock capital across demand regimes, informing a practical regime-routed replenishment policy.

The remainder of this paper is organized as follows. Section 2 reviews the relevant literature on intermittent demand, multi-step forecasting strategies, and gradient boosting. Section 3 describes the dataset, evaluation metrics, feature design, and modeling architecture. Section 4 reports the rolling cross-validation and locked holdout results. Section 5 presents regime heterogeneity, inventory cost simulations, and computational scalability analyses. Section 6 concludes with managerial implications and directions for future research.

# 2. Literature Review

Classical research on intermittent demand originated with Croston (1972), who separated sporadic time series into two distinct components—non-zero demand size and inter-arrival interval—and smoothed each independently via exponential smoothing. Subsequent theoretical analysis revealed that Croston's estimator carries a positive inversion bias proportional to the smoothing parameter. Syntetos and Boylan (2001, 2005) derived the widely adopted Syntetos–Boylan Approximation (SBA) to correct this bias, and Syntetos, Boylan, and Croston (2005) formalized the two-dimensional classification framework based on Average Demand Interval ($\text{ADI}$) and squared Coefficient of Variation ($CV^2$) of non-zero demand sizes, partitioning series into smooth, erratic, intermittent, and lumpy regimes. Although parametric SBA methods remain strong parsimonious benchmarks for ultra-sparse series, they cannot readily incorporate calendar discontinuities, price movements, cross-sectional peer signals, or asymmetric profit weights.

A second strand of literature examines how multi-step-ahead forecasts should be constructed. Marcellino, Stock, and Watson (2006) conducted an extensive empirical comparison between iterated (recursive) and direct multi-step forecasts across macroeconomic series, highlighting the bias–variance trade-off: iterated forecasts gain efficiency when the one-step model is correctly specified, whereas direct forecasts avoid compounding specification errors across horizons. Extending this investigation to nonlinear machine learning predictors, Taieb, Bontempi, Atiya, and Sorjamaa (2012) systematically compared recursive, direct, DirRec, and multi-input multi-output strategies in the NN5 competition, finding that direct and hybrid strategies often mitigate error accumulation when historical dynamics are noisy or non-stationary. In intermittent retail panels, recursive feedback faces an additional structural failure mode because continuous positive predictions corrupt binary event-history features, motivating direct horizon-specific formulations.

Third, the past decade has established gradient-boosted decision trees as the dominant tabular modeling paradigm for large-scale demand forecasting. Friedman (2001) introduced gradient boosting machines as additive stage-wise optimization over arbitrary differentiable loss functions. Because retail demand combines an exact point mass at zero with a right-skewed continuous-positive tail, Smyth and Jørgensen (2002) demonstrated the suitability of the Tweedie compound Poisson–Gamma distribution ($1 < p < 2$) for modeling zero-inflated, heavy-tailed claims and counts within a single generalized linear framework. Scalable histogram-based implementations—XGBoost (Chen and Guestrin, 2016) and LightGBM (Ke et al., 2017)—extended these objectives to millions of panel observations. In the landmark M5 Accuracy competition, Makridakis, Spiliotis, and Assimakopoulos (2022) showed that global gradient-boosted tree ensembles trained on cross-sectional lags, calendar indicators, and price features decisively outperformed classical univariate baselines under the profit-weighted WRMSSE criterion.

Despite these advances, relatively little empirical evidence links direct multi-horizon boosting, statutory emerging-market holiday calendars, regime-level heterogeneity, and monetary inventory friction in a single unified study. Existing retail competitions typically feature Western retail calendars without lunar statutory closures, rarely examine the economic interaction between volume under-forecast bias and holding-cost capital across profit tiers, and seldom enforce strict out-of-sample protocol locking prior to holdout evaluation. This study contributes to filling these gaps using a multi-year Vietnamese retail transaction panel.

# 3. Data and Methodology

## 3.1 Data sample and descriptive characteristics

The empirical dataset consists of 711,980 line-level retail transaction records spanning 15,972 anonymized SKUs (`SKU-00001` through `SKU-15972`) over the period from November 17, 2020, to September 5, 2025. These transactions occupy 1,411 active business days within a continuous 1,754-day calendar window. To eliminate look-ahead bias during exploratory analysis, preprocessing calibration, feature selection, and hyperparameter tuning, the raw panel is partitioned chronologically into a development sample (DEV) running through July 11, 2025 (689,708 transaction lines; 1,365 business days inside 1,698 calendar days) and a locked out-of-sample holdout sample (TEST) covering exactly 56 calendar days from July 12 to September 5, 2025 (22,272 transaction lines; 46 open business days, including National Day on September 2).

Transaction lines are aggregated to the daily SKU level. Return adjustments recorded as negative quantities are netted directly within each SKU-day sum before applying non-negative truncation, $y_{s,t} = \max(\sum Q_{s,t}, 0)$, while daily profit $\pi_{s,t}$ retains full net revenue minus cost (`SalesAmount` minus `Cost Amount`). Price and unit-cost observations are extracted exclusively from positive-quantity sale lines; zero or negative prices/costs are recoded as missing and imputed causally using forward-fill only, with leading missing values filled from the training-split median and outliers winsorized at the in-sample 0.1st and 99.9th percentiles. No backward-fill operations or full-span imputations are performed across split boundaries. Table 1 summarizes transaction-level data anomalies observed in the development sample.

\Needspace{15\baselineskip}
\noindent\textbf{Table 1.} Transaction-level data anomalies and preprocessing treatments (DEV sample, $N = 689{,}708$ rows)\nopagebreak

| Line-level anomaly | Count | Share (%) | Treatment and rationale |
|:-------------------------------|------:|---------:|:--------------------------------------------------------|
| `Quantity < 0` (returns) | 36,398 | 5.28 | Netted within daily SKU sum prior to clipping target at zero |
| `Quantity == 0` | 3,091 | 0.45 | Retained in net profit; excluded from unit-price extraction |
| `Q > 0` and `UnitPrice <= 0` | 10,340 | 1.50 | Marked missing; causal forward-fill with training-split median fallback |
| `Q > 0` and `UnitCost <= 0` | 18,213 | 2.64 | Marked missing; causal forward-fill with training-split median fallback |
| `Q > 0` and `|Sales - Q*P| > 1` | 249,002 | 36.10 | Discounts/VAT/rounding discrepancies; excluded from model covariates |
| `Q > 0` and `|Cost - Q*C| > 1` | 4,985 | 0.72 | Contemporaneous transaction-level error; excluded from model covariates |

\noindent{\scriptsize\textit{Notes:} Statistics are computed exclusively on raw transaction lines dated on or before July 11, 2025. Contemporaneous sales, cost, margin, and discrepancy fields equal zero on non-sale days and are strictly excluded from all predictive feature matrices to prevent same-day target leakage. \textit{Source:} Author's calculations.}

Across the dense `(15,972 × 1,365)` development business-day panel, 97.89% of SKU-day observations equal zero, while aggregate daily volume averages 1,772.3 units (median 1,716.0). Positive-sale `UnitPrice` spans from 8,000 VND (p0.1) to 10,500,000 VND (p99.9) with a median of 330,000 VND, and `UnitCost` ranges from 190 VND (p0.1) to 7,689,961 VND (p99.9) with a median of 240,630 VND. Table 2 reports the Syntetos–Boylan demand classification alongside cumulative profit concentration. Not a single SKU exhibits smooth or erratic demand; instead, 57.40% are intermittent, 17.82% are lumpy, and 24.78% record fewer than two positive-sale days in the entire development history. Regarding profitability, 13,796 SKUs earn positive cumulative profit while 2,176 SKUs carry non-positive profit and therefore zero WRMSSE weight.

\Needspace{18\baselineskip}
\noindent\textbf{Table 2.} Demand regime classification and profit concentration (DEV sample, 15,972 SKUs)\nopagebreak

| Category | SKU count | Share (%) | Empirical implication |
|:------------------------------------------|---------:|---------:|:--------------------------------------------------|
| **Panel A: Syntetos–Boylan taxonomy** | | | |
| Smooth ($\text{ADI} < 1.32$, $CV^2 < 0.49$) | 0 | 0.00 | Absent from assortment |
| Erratic ($\text{ADI} < 1.32$, $CV^2 \ge 0.49$) | 0 | 0.00 | Absent from assortment |
| Intermittent ($\text{ADI} \ge 1.32$, $CV^2 < 0.49$) | 9,168 | 57.40 | Highly sparse arrival times; favors regularized estimators |
| Lumpy ($\text{ADI} \ge 1.32$, $CV^2 \ge 0.49$) | 2,846 | 17.82 | Sparse and volatile order sizes; primary driver of volume and profit |
| Insufficient ($< 2$ positive-sale days) | 3,958 | 24.78 | Low/zero profit share; relies on heavily shrunk causal priors |
| **Panel B: Profit-weight concentration** | | | |
| Top 100 SKUs | 100 | 0.63 | 39.8% of total WRMSSE profit weight |
| Top 1,000 SKUs | 1,000 | 6.26 | 74.8% of total WRMSSE profit weight |
| Top 5,000 SKUs | 5,000 | 31.30 | 95.9% of total WRMSSE profit weight |
| Non-positive profit SKUs | 2,176 | 13.62 | Assigned zero WRMSSE weight (forecasted as 0.0) |

\noindent{\scriptsize\textit{Notes:} $\text{ADI}$ denotes the average inter-demand interval and $CV^2$ the squared coefficient of variation of non-zero daily quantities. \textit{Source:} Author's calculations.}

Store-opening patterns reflect statutory Vietnamese calendar structure. Only 4 of 242 Sundays in the development period recorded any transaction (98.35% closed), and all weekday statutory holidays under Vietnam Labor Code Article 112 and Ministry of Labour, Invalids and Social Affairs (MOLISA) schedules recorded zero sales. Figures 1 through 4 illustrate the monthly demand evolution, day-of-week closure seasonality, SKU sparsity and Pareto profit concentration, and transaction-level anomaly rates in the development sample.

![Monthly total demand volume and active SKU count in the development sample (November 2020 to July 2025).](../outputs/figures/eda_temporal_demand.png){width=84%}

![Day-of-week store open rate and mean daily transaction volume across the development sample.](../outputs/figures/eda_dow_seasonality.png){width=84%}

![SKU-level demand intermittency (ADI) and cumulative profit-weight concentration (DEV sample).](../outputs/figures/eda_sku_sparsity_profit.png){width=84%}

![Transaction-level data quality and anomaly rates across raw development lines.](../outputs/figures/eda_price_anomalies.png){width=84%}

## 3.2 Evaluation metrics and profit weighting

Following the M5 hierarchical forecasting protocol (Makridakis et al., 2022), primary model performance is assessed using profit-weighted Calendar WRMSSE over the $H = 56$ calendar days following each forecast origin $T$. For each SKU $s \in \{1, \dots, M\}$, profit weights $w_s$ are derived strictly from the training window $\mathcal{T}_{\text{train}}$ with non-positive profit SKUs clipped to zero, and the naive one-step in-sample scale $S_s$ is computed across the full calendar grid starting from the SKU's first positive-sale day $t_0(s)$:

$$w_s = \frac{\max\!\left(\sum_{t \in \mathcal{T}_{\text{train}}} \pi_{s,t},\, 0\right)}{\sum_{j=1}^{M} \max\!\left(\sum_{t \in \mathcal{T}_{\text{train}}} \pi_{j,t},\, 0\right)}, \qquad S_s = \frac{1}{T - t_0(s)} \sum_{t = t_0(s)+1}^{T} (y_{s,t} - y_{s,t-1})^2$$

with a fallback value $S_s = 1.0$ if a series is constant or inactive. Aggregate Calendar WRMSSE is then defined as:

$$\text{WRMSSE} = \sum_{s=1}^{M} w_s \sqrt{\frac{\frac{1}{H}\sum_{h=1}^{H} \left(y_{s,T+h} - \hat{y}_{s,T+h}\right)^2}{S_s}}$$

Lower values indicate superior forecast accuracy. Consistent with standard two-stage retail planning horizons, WRMSSE is also decomposed separately into Days 1–28 (short block) and Days 29–56 (long block). As secondary diagnostic metrics, we report active-scale Calendar WRMSSE (computing the denominator exclusively over positive-sale days), calendar RMSE, calendar MAE, and Weighted Absolute Percentage Error ($\text{WAPE} = \sum |y - \hat{y}| / \sum y$). Because closed calendar days deterministically record zero sales, all statistical benchmarks and machine learning models share an identical statutory closure mask ($\hat{y}_{s,t} = 0$ on Sundays and Vietnam statutory holidays) so that performance differences isolate genuine predictive skill.

## 3.3 Feature engineering and temporal causality

We construct 73 point-in-time covariates strictly from historical information available at forecast origin $t - h$ together with deterministic calendar attributes of the target date $t$. Every lag, rolling moment, exponentially weighted average, recency counter, expanding statistic, and price indicator is vectorized over isolated two-dimensional `(SKU, business_day)` tensors to guarantee zero cross-SKU contamination and strict temporal causality.

The feature set spans six economically motivated groups. First, calendar and holiday descriptors capture day-of-week, week-of-year Fourier harmonics ($\sin/\cos$ terms), and three Vietnam statutory holiday indicators (holiday status, days elapsed since the previous holiday, and days until the next holiday). Second, multi-horizon demand history incorporates lagged values, rolling means, standard deviations, and non-zero sale fractions over windows of 7, 28, 84, and 365 business days, alongside exponentially weighted moving averages (EWMA with smoothing parameters 0.05, 0.15, and 0.30) and short-to-long trend ratios (7/28, 28/84, and 28/365). Third, intermittent-demand descriptors track days since last observed sale, causal expanding mean demand, expanding active-day probability, and causal Croston-SBA arrival-rate priors computed strictly over $0, \dots, t - h$. Fourth, pricing covariates include lagged `UnitPrice`, `UnitCost`, gross margin, and 7-day lagged price changes computed strictly as `lag_1 - lag_8`. Fifth, cross-sectional peer context groups SKUs into price quartiles calibrated exclusively within each training fold and computes the rolling 28-day mean demand of each peer tier together with each SKU's ratio relative to its tier. Sixth, store-level demand averages, SKU share of store volume, and target-day-of-week historical means capture aggregate traffic and weekly shopping cycles. Contemporaneous sales amounts, costs, margins, and transaction discrepancy fields are excluded from all feature matrices.

## 3.4 Forecasting models and direct two-block architecture

Preliminary rolling diagnostics in the development sample reveal why recursive one-step-ahead gradient boosting struggles on intermittent demand. On the comparable F2+F3 validation window, recursive LightGBM yields a WRMSSE of 0.5447—substantially worse than the simple 28-day moving average (0.5253). When positive continuous forecasts replace sparse realized zeros inside the recursive loop, event-history features collapse instantaneously (`days_since_last_sale` becomes 1 and rolling sale probability approaches 1.0), triggering compounding drift across the 56-day horizon.

To eliminate recursive feedback completely, we adopt a **direct multi-horizon** formulation that learns a mapping directly from historical origin state $\mathbf{x}_{s,t-h}$, target calendar features $\mathbf{c}_t$, and business-day horizon $h$ to realized demand $y_{s,t}$:

$$\hat{y}_{s,t} = f_b\!\left(\mathbf{x}_{s,t-h},\, \mathbf{c}_t,\, h\right), \qquad b \in \{\text{short: D1--28},\; \text{long: D29--56}\}$$

Specializing separate models across the short block ($h \in [1, 28]$) and long block ($h \in [29, 56]$) allows tree splits to emphasize recent momentum and day-of-week patterns at near leads while relying on stable long-window means and calendar seasonality at distant leads. Each training observation receives an inverse-scale sample weight proportional to $w_s / S_s$ (normalized to unit mean across active SKUs), directly aligning gradient steps with WRMSSE's high-profit, low-variance sensitivity. Early stopping uses a custom vectorized M5-WRMSSE evaluation metric assessed strictly from a frozen historical origin so that no future demand enters the early-stopping covariate vector.

Within each horizon block, we train five diverse gradient-boosted tree learners:

1. **LightGBM Residual L2**, which models the residual target $r_{s,t} = y_{s,t} - \tilde{y}_{s,t-h}$ around a causal statistical anchor $\tilde{y}_{s,t-h} = 0.6\,\text{MA}_{28} + 0.4\,\text{EWMA}_{0.15}$, allowing trees to focus exclusively on systematic calendar, trend, and pricing adjustments rather than rediscovering level baselines.
2. **XGBoost Histogram Tweedie ($p = 1.15$)**, trained via `hist` tree construction under a compound Poisson–Gamma deviance objective tailored to exact-zero mass and skewed positive quantities.
3. **LightGBM Extra-Trees Tweedie ($p = 1.15$)**, introducing randomized split thresholds to reduce variance on noisy lumpy SKUs.
4. **LightGBM Tweedie ($p = 1.1$)** and **LightGBM Tweedie ($p = 1.2$)**, capturing slightly different mean–variance power relationships closer to Poisson ($p \to 1$) and Gamma tails.

Models are benchmarked against four classical statistical baselines—EWMA ($\alpha = 0.15$), 28-day moving average, Croston-SBA, and 7-day seasonal naive—all enforcing the identical statutory holiday closure mask. Within each horizon block, non-negative convex ensemble weights summing to unity are estimated via Sequential Least Squares Programming (SLSQP) over out-of-fold validation predictions, evaluating both a pure machine-learning blend and an anchor-regularized blend that permits weight on EWMA-0.15 and MovingAvg-28. To preserve strict temporal separation, all cross-validation folds execute in isolated processes with sequential memory release (XGBoost followed by LightGBM).

# 4. Empirical Results

## 4.1 Rolling cross-validation results

Model selection and ensemble calibration are performed across three chronological 56-calendar-day folds inside the development sample: Fold 1 (January 25 to March 21, 2025, encompassing the Tết Nguyên Đán shutdown and post-holiday rebound), Fold 2 (March 22 to May 16, 2025, covering Giỗ Tổ Hùng Vương and the April 30–May 1 holidays), and Fold 3 (May 17 to July 11, 2025, representing regular summer demand). Table 3 reports M5 Calendar WRMSSE across all three folds, horizon sub-blocks, and the alternative active-scale diagnostic.

\Needspace{19\baselineskip}
\noindent\textbf{Table 3.} Three-fold rolling cross-validation performance (DEV sample, 3 × 56 calendar days)\nopagebreak

| Model | 3-Fold mean | Fold 1 (Tết) | Fold 2 (30/4) | Fold 3 (Hè) | D1–28 | D29–56 | Active-scale |
|:----------------------------------------|-----------:|------------:|-------------:|-----------:|-----:|------:|-----------:|
| **Ensemble (2-block + anchors, v2.1)** | **0.4950** | **0.4804** | 0.4664 | **0.5383** | **0.4274** | **0.4818** | **0.3680** |
| Ensemble (2-block ML only) | 0.4956 | 0.4808 | **0.4651** | 0.5411 | 0.4275 | 0.4826 | 0.3683 |
| LightGBM Residual L2 | 0.4978 | 0.4825 | 0.4713 | 0.5396 | 0.4308 | 0.4852 | 0.3697 |
| XGBoost Tweedie ($p=1.15$) | 0.5014 | 0.4893 | 0.4679 | 0.5471 | 0.4337 | 0.4869 | 0.3743 |
| LightGBM Extra-Trees Tweedie ($p=1.15$) | 0.5016 | 0.4870 | 0.4747 | 0.5430 | 0.4325 | 0.4891 | 0.3738 |
| LightGBM Tweedie ($p=1.1$) | 0.5028 | 0.4812 | 0.4834 | 0.5437 | 0.4337 | 0.4887 | 0.3751 |
| LightGBM Tweedie ($p=1.2$) | 0.5036 | 0.4820 | 0.4831 | 0.5458 | 0.4366 | 0.4886 | 0.3762 |
| Baseline: EWMA ($\alpha=0.15$) | 0.5135 | 0.4921 | 0.5048 | 0.5435 | 0.4445 | 0.5026 | 0.3844 |
| Baseline: MovingAvg-28 | 0.5143 | 0.5058 | 0.5053 | 0.5319 | 0.4547 | 0.4976 | 0.3877 |
| Baseline: Croston-SBA | 0.5678 | 0.5486 | 0.5534 | 0.6014 | 0.5089 | 0.5557 | 0.4124 |
| Baseline: SeasonalNaive-7 | 0.6516 | 0.5579 | 0.6958 | 0.7010 | 0.5708 | 0.6536 | 0.4841 |

\noindent{\scriptsize\textit{Notes:} Lower values indicate superior accuracy. All models and baselines apply the identical deterministic Sunday and Vietnam statutory holiday closure mask. Bold figures highlight the best result in each column. \textit{Source:} Author's calculations.}

Three empirical patterns stand out. First, every individual direct machine learning model outperforms every classical statistical baseline on the three-fold mean (0.4978–0.5036 vs. 0.5135 for EWMA-0.15 and 0.5143 for MovingAvg-28). Second, predicting residuals around the causal statistical anchor yields the strongest single learner: LightGBM Residual L2 attains 0.4978 overall, improving upon standard LightGBM Tweedie ($p=1.1$) by 0.0050 WRMSSE points and demonstrating lower variance across holiday transitions. Third, combining heterogeneous tree families with mild statistical anchor shrinkage yields the lowest overall error (0.4950), ranking first on Fold 1 (Tết: 0.4804), Fold 3 (summer: 0.5383), both horizon blocks (D1–28: 0.4274; D29–56: 0.4818), and active-scale WRMSSE (0.3680). Relative to the comparable F2+F3 window, performance progressed cleanly from recursive LightGBM (0.5447) to direct single-block v1 (0.5081), two-block v2 (0.5104; three-fold 0.5018), and inverse-scale residual v2.1 (0.5023; three-fold 0.4950).

The resulting locked convex ensemble weights reflect intuitive horizon specialization. In the short block (Days 1–28), optimal weight concentrates on responsive residual and gradient-boosted learners: 0.4337 LightGBM Residual L2, 0.4148 XGBoost Tweedie, 0.0607 LightGBM Tweedie ($p=1.1$), and 0.0909 EWMA-0.15. In the long block (Days 29–56), shrinkage toward stable smoothing increases naturally: 0.5030 XGBoost Tweedie, 0.2859 LightGBM Residual L2, and 0.2111 MovingAvg-28. Figure 5 displays the cross-validation comparison graphically, and Figure 6 compares the top 20 gain-based feature importances averaged across LightGBM and XGBoost. Long- and medium-horizon rolling levels dominate predictive power—`rmean_365` (24.7% mean gain), `rmean_84` (19.9%), `exp_y_mean` (11.6%), `ewma_005` (9.3%), and `rmean_28` (4.8%)—followed by volatility (`rstd_365`, 3.5%), non-zero frequency (`rnz_365`, 2.2%), Croston arrival rate (`exp_croston_rate`, 1.5%), target-DOW historical demand (`sku_target_dow_rmean`, 1.0%), and lagged unit price (`UnitPrice_lag_1`, 0.9%).

![Three-fold rolling cross-validation M5 Calendar WRMSSE comparison across model families and baselines.](../outputs/figures/dev_cv_comparison.png){width=84%}

![Top 20 causal feature importances by normalized gain across LightGBM Tweedie and XGBoost Tweedie models.](../outputs/figures/feature_importance.png){width=76%}

## 4.2 Out-of-sample holdout evaluation

Following protocol lock on the development sample, the frozen two-block ensemble was evaluated exactly once on the unseen 56-day holdout spanning July 12 to September 5, 2025 (46 open business days, including the National Day closure on September 2). Table 4 juxtaposes statistical error metrics with the simulated Vietnamese Dong inventory friction metrics detailed in Section 5.2.

\vspace{4pt}
\noindent\textbf{Table 4.} Single-pass out-of-sample holdout accuracy and inventory cost simulation (July 12 to September 5, 2025)\nopagebreak

| Model | WRMSSE | D1–28 | D29–56 | RMSE | MAE | WAPE | Lost margin | Overstock cap. | Friction ($h=15\%$) |
|:---------------------|-------:|------:|-------:|-------:|-------:|-------:|-----------:|------------:|-------------:|
| **Champion v2.1 ensemble** | 0.4811 | 0.4307 | **0.4569** | **2.4359** | **0.1191** | **141.3%** | 4,690.8 | **13,351.2** | 6,693.5 |
| MovingAvg-28 | **0.4737** | **0.4164** | 0.4582 | 2.5170 | 0.1224 | 145.1% | 4,632.3 | 13,581.5 | **6,669.5** |
| EWMA-0.15 | 0.4752 | 0.4180 | 0.4612 | 2.5447 | 0.1259 | 149.1% | **4,573.0** | 14,771.3 | 6,788.6 |
| Croston-SBA | 0.5456 | 0.5004 | 0.5257 | 2.6207 | 0.2078 | 245.5% | 4,611.9 | 38,514.4 | 10,389.0 |
| SeasonalNaive-7 | 0.6219 | 0.5890 | 0.5891 | 3.0044 | 0.1371 | 162.3% | 4,939.0 | 16,653.1 | 7,437.0 |

\noindent{\scriptsize\textit{Notes:} All monetary values are in million VND. Results reflect a single out-of-sample evaluation executed under pre-registered protocol v2.1 (SHA-256 prefix \texttt{3ef96e5b146c1400}). Champion active-scale Calendar WRMSSE equals 0.3731. Monetary cost figures value stockouts and excess units using last-observed development-sample unit prices and margins. \textit{Source:} Author's calculations.}

The out-of-sample evidence confirms strong generalization alongside a nuanced horizon trade-off. The frozen ensemble achieves an overall M5 Calendar WRMSSE of 0.4811 (active-scale WRMSSE of 0.3731), comfortably outperforming Croston-SBA (0.5456, -11.8%) and SeasonalNaive-7 (0.6219, -22.6%). Across standard operational error measures, the ensemble ranks first on every metric: RMSE declines to 2.4359 (-3.2% vs. MovingAvg-28 at 2.5170), MAE falls to 0.1191 (-2.7% vs. 0.1224), and WAPE drops to 141.3% (vs. 145.1%). It also achieves the lowest long-horizon error over Days 29–56 (0.4569 vs. 0.4582 for MovingAvg-28 and 0.4612 for EWMA-0.15). However, on this single late-summer window, MovingAvg-28 edges the ensemble on overall WRMSSE by 0.0074 points (0.4737 vs. 0.4811), driven strictly by the short D1–28 horizon (0.4164 vs. 0.4307). Section 5.1 isolates the exact SKU segments responsible for this divergence. Figure 7 illustrates daily actual versus predicted aggregate volume alongside the SKU-level scatter over the holdout window.

\clearpage

![Out-of-sample holdout daily aggregate demand trajectory and SKU-level forecast diagnostics (July 12 to September 5, 2025).](../outputs/figures/holdout_forecast_diagnostics.png){width=86%}

# 5. Robustness Checks and Economic Impact Analysis

## 5.1 Heterogeneity across demand regimes and profit tiers

To understand why the frozen ensemble wins on RMSE, MAE, WAPE, and D29–56 WRMSSE while trailing MovingAvg-28 narrowly on overall holdout WRMSSE, Table 5 decomposes holdout errors simultaneously by Syntetos–Boylan demand regime (Panel A) and by development-sample profit rank tier (Panel B).

\Needspace{17\baselineskip}
\noindent\textbf{Table 5.} Holdout error decomposition by demand regime and profit-rank tier\nopagebreak

| Segment | SKUs | Profit wt. (%) | Actual units | Champion WRMSSE | MA-28 WRMSSE | Champion MAE | MA-28 MAE |
|:------------------------------|------:|-------------:|-----------:|---------------:|------------:|------------:|---------:|
| **Panel A: Demand regime** | | | | | | | |
| Lumpy (83.0% of volume) | 2,846 | 61.7 | 61,763 | **0.2658** | 0.2744 | **0.5290** | 0.5488 |
| Intermittent (14.7% of volume) | 9,168 | 37.7 | 10,942 | 0.2145 | **0.1987** | 0.0391 | **0.0388** |
| Insufficient ($< 2$ sales) | 3,958 | 0.6 | 1,708 | 0.0008 | **0.0007** | 0.0095 | **0.0095** |
| **Panel B: Profit-rank tier** | | | | | | | |
| Top-100 SKUs | 100 | 39.8 | 24,378 | 0.2415 | **0.2364** | **4.8346** | 5.5637 |
| Rank 101–1,000 | 900 | 35.0 | 29,013 | 0.1585 | **0.1574** | 0.7945 | **0.7838** |
| Rank 1,001–5,000 | 4,000 | 21.1 | 13,283 | 0.0718 | **0.0710** | 0.1161 | **0.1145** |
| Long-Tail ($> 5{,}000$) | 10,972 | 4.1 | 7,739 | 0.0093 | **0.0090** | 0.0218 | **0.0215** |

\noindent{\scriptsize\textit{Notes:} WRMSSE contributions sum directly to total holdout WRMSSE (0.4811 for Champion v2.1 ensemble; 0.4737 for MovingAvg-28). Actual units sum to 74,413 across the 56-day holdout. \textit{Source:} Author's calculations.}

The decomposition yields a sharp structural insight. On **lumpy SKUs**—which account for 61.7% of total profit weight and 83.0% of unit volume (61,763 of 74,413 units)—the ensemble decisively outperforms MovingAvg-28 on both WRMSSE (0.2658 vs. 0.2744, a 3.1% improvement) and MAE (0.5290 vs. 0.5488). Conversely, the entire 0.0074 overall WRMSSE disadvantage originates in sparse **intermittent SKUs** (9,168 SKUs representing only 14.7% of volume), where MovingAvg-28 achieves 0.1987 compared with 0.2145 for the ensemble. This pattern reflects a classic bias–variance effect under extreme sparsity: when positive transactions are separated by weeks or months, complex multivariate trees carry higher estimation variance than an unweighted moving average.

Examining the profit-tier breakdown reinforces the ensemble's economic value at the top of the assortment. For the Top-100 SKUs (39.8% of total profit weight), the ensemble reduces daily MAE by 13.1% (4.8346 vs. 5.5637) and curbs the sharp over-prediction exhibited by MovingAvg-28 (20,616 predicted vs. 28,782 for MA-28 against 24,378 actual units). Across the full assortment, however, the ensemble exhibits an aggregate under-forecast bias of -10,991.5 units (-13.0%: 64,763 predicted vs. 74,413 actual units), concentrated in lumpy items and middle-rank SKUs (Rank 101–1,000: 22,563 predicted vs. 29,013 actual), consistent with asymmetric squared-error penalties under Tweedie loss ($1 < p < 2$) when evaluated on skewed demand spikes.

## 5.2 Inventory cost simulation and holding-cost sensitivity

Because statistical metrics weight squared and absolute errors differently from balance-sheet cash flows, we evaluate holdout forecasts through an explicit monetary economic-friction model anchored strictly to unit selling prices and unit costs observed on the final business day of the development sample (zero test-price leakage). Defining positive unit gross margin $m_s = \max(P_s - C_s, 0)$ and unit cost $c_s$, total simulated 56-day economic friction under holding-cost rate $h$ equals:

$$\text{Friction}(h) = \sum_{s=1}^{M}\sum_{t=1}^{H} m_s \max\!\left(y_{s,t} - \hat{y}_{s,t},\, 0\right) \;+\; h \sum_{s=1}^{M}\sum_{t=1}^{H} c_s \max\!\left(\hat{y}_{s,t} - y_{s,t},\, 0\right)$$

The first term measures foregone gross profit from under-forecasting (stockouts), while the second multiplies excess inventory capital by a sensitivity grid of $h \in \{10\%, 15\%, 20\%\}$. As summarized in Table 4 and visualized in Figure 8, the locked ensemble ties up the **lowest overstock capital** of any evaluated method at 13,351.2 million VND—saving 230.3 million VND against MovingAvg-28 (13,581.5M VND), 1,420.1 million VND against EWMA-0.15 (14,771.3M VND), 3,301.9 million VND against SeasonalNaive-7 (16,653.1M VND), and over 25 billion VND against Croston-SBA (38,514.4M VND).

At the central 15% holding-cost rate, total economic friction is 6,693.5 million VND for the ensemble, saving 743.5 million VND relative to SeasonalNaive-7 (7,437.0M VND) and 3,695.6 million VND relative to Croston-SBA (10,389.0M VND). Relative to MovingAvg-28 (6,669.5M VND), the ensemble trades 58.5 million VND of slightly higher lost gross margin (4,690.8M vs. 4,632.3M VND, reflecting its -13.0% aggregate under-forecast bias) for 230.3 million VND in freed working capital. Across the sensitivity grid, ensemble friction ranges from 6,025.9 million VND ($h = 10\%$) to 7,361.0 million VND ($h = 20\%$), compared with 5,990.4M–7,348.6M VND for MovingAvg-28 and 6,604.3M–8,269.6M VND for SeasonalNaive-7.

![Simulated 56-day inventory friction across holding-cost rates and profit-tier WRMSSE contributions.](../outputs/figures/business_impact.png){width=86%}

\FloatBarrier

## 5.3 Computational scalability and storage efficiency

Operational viability requires tractable memory and runtime footprints across the full 15,972-SKU assortment. Table 6 reports serialization benchmarks across storage formats (Panel A) and isolated subprocess wall-clock and peak resident set size (RSS) scaling from 2,000 to 15,972 SKUs (Panel B) measured on a 12-CPU Linux workstation.

\Needspace{20\baselineskip}
\noindent\textbf{Table 6.} Storage serialization and computational scaling benchmarks\nopagebreak

| Panel A: Storage format | Scope | Size (MB) | Write (s) | Read (s) |
|:---|:---|---:|---:|---:|
| `csv` | Sparse daily (490,588 rows) | 35.320 | 1.976 | 0.257 |
| `csv.gz` | Sparse daily (490,588 rows) | 6.661 | 8.675 | 0.354 |
| `npz_uncompressed` | Dense 2D (15,972 × 1,365) | 333.229 | 0.166 | 0.092 |
| **`npz_compressed`** | Dense 2D (15,972 × 1,365) | **5.432** | 1.222 | **0.172** |

| Panel B: Assortment scale (SKUs) | Train rows (300d) | Prep (s) | Batch feat. (s) | 56d step (s) | Peak RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 600,000 | 0.078 | 0.889 | 0.257 | 553.8 |
| 4,000 | 1,200,000 | 0.161 | 2.158 | 0.636 | 784.3 |
| 8,000 | 2,400,000 | 0.373 | 6.145 | 1.359 | 1,380.5 |
| **15,972** | **4,791,600** | **1.720** | **11.795** | **2.570** | **2,661.2** |

\noindent{\scriptsize\textit{Notes:} Benchmarks execute under warm OS page cache with isolated subprocesses per assortment scale to capture exact peak RSS. During full three-fold cross-validation, sequential XGBoost-then-LightGBM execution with chunked feature generation keeps peak per-fold RSS at 2,076.1 MB and total three-fold wall-clock time at 606.3 s. \textit{Source:} Author's calculations.}

Compressing the dense two-dimensional numerical panel shrinks disk storage by 98.4% relative to uncompressed arrays (333.229 MB to 5.432 MB) while reading in just 0.172 seconds. Full-scale feature generation over 4.79 million training rows completes in 11.8 seconds, and chunked sequential model training maintains peak memory near 2 GB—demonstrating that multi-family direct ensembles are readily deployable on modest commodity infrastructure without distributed clusters.

# 6. Conclusion

This study examined 56-day daily demand forecasting across a large-scale, highly intermittent Vietnamese retail panel comprising 15,972 SKUs and 711,980 transaction records. By explicitly encoding Vietnam's statutory lunar and Sunday closures, enforcing strict point-in-time causality across 73 covariates, and replacing recursive one-step feedback with a two-block direct multi-horizon architecture, the study demonstrates systematic accuracy gains during rolling cross-validation. Every direct gradient-boosted model surpasses all statistical benchmarks across the three validation folds covering Tết, national holidays, and summer trading, with LightGBM Residual L2 emerging as the strongest single learner (0.4978 WRMSSE) and the anchor-regularized two-block ensemble reaching 0.4950—reducing error by 24.0% relative to seasonal naive forecasts and by 3.8% relative to a 28-day moving average.

On the single-pass 56-day out-of-sample holdout, the locked ensemble confirms strong operational performance, attaining the lowest RMSE (2.4359), MAE (0.1191), WAPE (141.3%), long-horizon D29–56 WRMSSE (0.4569), and overstock capital (13,351.2 million VND), while cutting economic friction by 743.5 million VND relative to seasonal naive forecasts and 3,695.6 million VND relative to Croston-SBA at a 15% holding-cost rate. Importantly, regime-level decomposition illuminates the boundary between machine learning and parsimonious smoothing in sparse panels: the ensemble outperforms MovingAvg-28 on lumpy SKUs (61.7% of profit weight, 83.0% of volume) and reduces Top-100 SKU MAE by 13.1%, whereas MovingAvg-28 slightly edges overall holdout WRMSSE (0.4737 vs. 0.4811) solely on sparse intermittent items representing 14.7% of volume.

These findings carry two practical implications for retail inventory managers. First, rather than deploying a single monolithic model across an entire skewed assortment, retailers should adopt a **regime-routed hybrid policy** that assigns direct multi-family boosting ensembles to high-volume lumpy and Top-100 SKUs while applying parsimonious holiday-aware moving averages to ultra-sparse intermittent items. Second, because point-forecast Tweedie and residual models exhibit a -13.0% aggregate under-forecast bias on holdout spikes, replenishment reorder points should pair mean forecasts with in-sample calibrated quantile safety stocks (`q80` or `q90`) or conformal prediction intervals to protect high-margin service levels. Several scope limitations warrant further research. Product identifiers are anonymized without category hierarchies or promotional flags, preventing explicit modeling of substitution or markdown elasticity; economic friction relies on a linear holding-cost approximation without supplier lead-time variance or minimum order quantities; and the locked holdout represents a single 56-day late-summer window. Future studies incorporating hierarchical reconciliation, probabilistic distributional forecasts, and multi-season out-of-sample panels would further strengthen evidence on optimal intermittent retail replenishment in emerging markets.

\Needspace{10\baselineskip}
# References

```{=latex}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt}
\everypar={\hangindent=1.5em\hangafter=1}
\small
```

Chen, T. and Guestrin, C. (2016), "XGBoost: A scalable tree boosting system", *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785–794.

Croston, J.D. (1972), "Forecasting and stock control for intermittent demands", *Operational Research Quarterly*, Vol. 23 No. 3, pp. 289–303.

Friedman, J.H. (2001), "Greedy function approximation: A gradient boosting machine", *Annals of Statistics*, Vol. 29 No. 5, pp. 1189–1232.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017), "LightGBM: A highly efficient gradient boosting decision tree", *Advances in Neural Information Processing Systems*, Vol. 30, pp. 3146–3154.

Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2022), "M5 accuracy competition: Results, findings, and conclusions", *International Journal of Forecasting*, Vol. 38 No. 4, pp. 1346–1364.

Marcellino, M., Stock, J.H. and Watson, M.W. (2006), "A comparison of direct and iterated multistep AR methods for forecasting macroeconomic time series", *Journal of Econometrics*, Vol. 135 No. 1–2, pp. 499–526.

Smyth, G.K. and Jørgensen, B. (2002), "Fitting Tweedie's compound Poisson model to insurance claims data: Dispersion modelling", *ASTIN Bulletin*, Vol. 32 No. 1, pp. 143–157.

Syntetos, A.A. and Boylan, J.E. (2001), "On the bias of intermittent demand estimates", *International Journal of Production Economics*, Vol. 71 No. 1–3, pp. 457–466.

Syntetos, A.A. and Boylan, J.E. (2005), "The accuracy of intermittent demand estimates", *International Journal of Forecasting*, Vol. 21 No. 2, pp. 303–314.

Syntetos, A.A., Boylan, J.E. and Croston, J.D. (2005), "On the categorization of demand patterns", *Journal of the Operational Research Society*, Vol. 56 No. 5, pp. 495–503.

Taieb, S.B., Bontempi, G., Atiya, A.F. and Sorjamaa, A. (2012), "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition", *Expert Systems with Applications*, Vol. 39 No. 8, pp. 7067–7083.
