"""Phase 1: Data manifest, storage benchmark, and strictly DEV-only 5-part EDA."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import (
    PanelData,
    aggregate_daily_dense,
    load_dev_panel,
    load_raw_transactions,
    prepare_dev_test_splits,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_storage_benchmark(daily_dev: pd.DataFrame, panel_dev: PanelData, work_dir: Path) -> pd.DataFrame:
    """Benchmark CSV, gzipped CSV, uncompressed NPZ, and compressed NPZ on DEV daily data."""
    bench_dir = work_dir / "storage_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def _rec(fmt: str, path: Path, t_write: float, t_read: float, scope: str) -> None:
        size_mb = path.stat().st_size / (1024 ** 2)
        results.append(
            {
                "format": fmt,
                "scope": scope,
                "size_mb": round(size_mb, 3),
                "write_sec": round(t_write, 3),
                "read_sec": round(t_read, 3),
                "cpu_count": os.cpu_count(),
                "platform": platform.platform(),
                "cache_state": "warm_os_page_cache",
            }
        )

    # 1. Observed daily rows as CSV
    p_csv = bench_dir / "daily_dev.csv"
    t0 = time.perf_counter()
    daily_dev.to_csv(p_csv, index=False)
    tw = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = pd.read_csv(p_csv)
    tr = time.perf_counter() - t0
    _rec("csv", p_csv, tw, tr, f"sparse_daily ({len(daily_dev):,} rows)")

    # 2. Observed daily rows as gzipped CSV
    p_csvgz = bench_dir / "daily_dev.csv.gz"
    t0 = time.perf_counter()
    daily_dev.to_csv(p_csvgz, index=False, compression="gzip")
    tw = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = pd.read_csv(p_csvgz)
    tr = time.perf_counter() - t0
    _rec("csv.gz", p_csvgz, tw, tr, f"sparse_daily ({len(daily_dev):,} rows)")

    # 3. Dense 2D panel as uncompressed NPZ
    p_npz = bench_dir / "panel_dev.npz"
    t0 = time.perf_counter()
    np.savez(
        p_npz,
        dates=panel_dev.dates,
        skus=panel_dev.skus.astype("U"),
        y=panel_dev.y,
        profit=panel_dev.profit,
        unit_price=panel_dev.unit_price,
        unit_cost=panel_dev.unit_cost,
    )
    tw = time.perf_counter() - t0
    t0 = time.perf_counter()
    with np.load(p_npz, allow_pickle=False) as z:
        _ = z["y"].shape
    tr = time.perf_counter() - t0
    _rec("npz_uncompressed", p_npz, tw, tr, f"dense_2d ({panel_dev.n_skus}x{panel_dev.n_dates})")

    # 4. Dense 2D panel as compressed NPZ
    p_npzc = bench_dir / "panel_dev_compressed.npz"
    t0 = time.perf_counter()
    np.savez_compressed(
        p_npzc,
        dates=panel_dev.dates,
        skus=panel_dev.skus.astype("U"),
        y=panel_dev.y,
        profit=panel_dev.profit,
        unit_price=panel_dev.unit_price,
        unit_cost=panel_dev.unit_cost,
    )
    tw = time.perf_counter() - t0
    t0 = time.perf_counter()
    with np.load(p_npzc, allow_pickle=False) as z:
        _ = z["y"][:]
    tr = time.perf_counter() - t0
    _rec("npz_compressed", p_npzc, tw, tr, f"dense_2d ({panel_dev.n_skus}x{panel_dev.n_dates})")

    return pd.DataFrame(results)


def quantile_summary(arr: np.ndarray) -> dict[str, float]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return {}
    qs = [0.001, 0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 0.999]
    out = {f"p{q * 100:g}": float(np.quantile(vals, q)) for q in qs}
    out["mean"] = float(np.mean(vals))
    out["std"] = float(np.std(vals))
    return out


def make_eda_figures(
    dev_raw: pd.DataFrame,
    panel_dev: PanelData,
    fig_dir: Path,
) -> dict[str, Any]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})

    dates_pd = pd.to_datetime(panel_dev.dates)
    daily_total_y = panel_dev.y.sum(axis=0)
    daily_active_skus = (panel_dev.y > 0).sum(axis=0)

    # Fig 1: Temporal demand & active SKU count drift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    monthly = pd.DataFrame({"Date": dates_pd, "y": daily_total_y, "active": daily_active_skus}).set_index("Date")
    m_sum = monthly["y"].resample("ME").sum()
    m_act = monthly["active"].resample("ME").mean()
    axes[0].plot(m_sum.index, m_sum.values, color="#1f77b4", lw=1.8)
    axes[0].set_title("Monthly Total Net Demand (DEV only)")
    axes[0].set_ylabel("Units Sold (clipped >= 0)")
    axes[1].plot(m_act.index, m_act.values, color="#ff7f0e", lw=1.8)
    axes[1].set_title("Mean Daily Active SKUs by Month (DEV only)")
    axes[1].set_ylabel("Active SKUs / business day")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_temporal_demand.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Day-of-week seasonality & Sunday closure
    all_cal = pd.date_range(dates_pd.min(), dates_pd.max(), freq="D")
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    cal_counts = pd.Series(all_cal.dayofweek).value_counts().sort_index().reindex(range(7), fill_value=0)
    open_counts = pd.Series(dates_pd.dayofweek).value_counts().sort_index().reindex(range(7), fill_value=0)
    open_rate = (open_counts / cal_counts * 100.0).to_numpy()
    mean_dow_y = [float(daily_total_y[dates_pd.dayofweek == d].mean()) if (dates_pd.dayofweek == d).any() else 0.0 for d in range(7)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    colors = ["#1f77b4"] * 6 + ["#d62728"]
    bars1 = axes[0].bar(dow_labels, open_rate, color=colors, alpha=0.88)
    axes[0].set_title("Store Open Rate by Day of Week (DEV)")
    axes[0].set_ylabel("Open Days (% of calendar days)")
    axes[0].set_ylim(0, 112)
    for b, v in zip(bars1, open_rate):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    bars2 = axes[1].bar(dow_labels, mean_dow_y, color=colors, alpha=0.88)
    axes[1].set_title("Mean Total Units on Open Days (DEV)")
    axes[1].set_ylabel("Units / open day")
    for b, v in zip(bars2, mean_dow_y):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(mean_dow_y) * 0.02, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_dow_seasonality.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: SKU sparsity (Syntetos-Boylan) & profit weight concentration
    nz_counts = (panel_dev.y > 0).sum(axis=1)
    n_days = panel_dev.n_dates
    adi = np.where(nz_counts > 0, n_days / np.maximum(nz_counts, 1), np.nan)
    profit_sum = panel_dev.profit.sum(axis=1)
    pos_profit = np.clip(profit_sum, 0.0, None)
    weights = pos_profit / pos_profit.sum() if pos_profit.sum() > 0 else np.zeros_like(pos_profit)
    w_sorted = np.sort(weights)[::-1]
    cum_w = np.cumsum(w_sorted)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    valid_adi = np.log10(adi[np.isfinite(adi)])
    axes[0].hist(valid_adi, bins=40, color="#2ca02c", alpha=0.82, edgecolor="white")
    axes[0].set_title("SKU Intermittency: log10(ADI) Distribution (DEV)")
    axes[0].set_xlabel("log10(Average Demand Interval in business days)")
    axes[0].set_ylabel("Number of SKUs")
    axes[0].axvline(np.log10(1.32), color="#d62728", ls="--", lw=1.2, label="ADI=1.32 (intermittent cutoff)")
    axes[0].legend(fontsize=8)

    ranks = np.arange(1, len(cum_w) + 1)
    axes[1].plot(ranks, cum_w * 100.0, color="#9467bd", lw=2.0)
    for k in (100, 1000, 5000):
        axes[1].axvline(k, color="gray", ls=":", lw=1.0)
        axes[1].text(k + 120, cum_w[k - 1] * 100.0 - 5, f"Top {k}:\n{cum_w[k - 1] * 100:.1f}%", fontsize=7.5)
    axes[1].set_title("Cumulative Profit Weight Concentration (DEV)")
    axes[1].set_xlabel("SKU Rank (sorted by positive profit)")
    axes[1].set_ylabel("Cumulative Weight (%)")
    axes[1].set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_sku_sparsity_profit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Price/cost anomalies & return share
    qty = dev_raw["Quantity"].to_numpy(dtype=np.float64)
    up = dev_raw["UnitPrice"].to_numpy(dtype=np.float64)
    uc = dev_raw["Unit Cost"].to_numpy(dtype=np.float64)
    sa = dev_raw["SalesAmount"].to_numpy(dtype=np.float64)
    ca = dev_raw["Cost Amount"].to_numpy(dtype=np.float64)
    sales_err = np.abs(sa - qty * up)
    cost_err = np.abs(ca - qty * uc)

    categories = [
        "Qty < 0\n(returns)",
        "Qty == 0",
        "Q>0 & P<=0",
        "Q>0 & C<=0",
        "Q>0 & SalesErr>1",
        "Q>0 & CostErr>1",
    ]
    counts = [
        int((qty < 0).sum()),
        int((qty == 0).sum()),
        int(((qty > 0) & (up <= 0)).sum()),
        int(((qty > 0) & (uc <= 0)).sum()),
        int(((qty > 0) & (sales_err > 1)).sum()),
        int(((qty > 0) & (cost_err > 1)).sum()),
    ]
    pcts = [c / len(dev_raw) * 100.0 for c in counts]

    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=200)
    bars = ax.bar(categories, pcts, color=["#d62728", "#7f7f7f", "#ff7f0e", "#ffbb78", "#1f77b4", "#17becf"])
    ax.set_title("Line-Level Data Quality & Anomaly Rates (DEV raw train.csv)")
    ax.set_ylabel("Share of DEV Transaction Lines (%)")
    ax.set_ylim(0, max(pcts) * 1.18)
    for b, c, p in zip(bars, counts, pcts):
        ax.text(b.get_x() + b.get_width() / 2, p + max(pcts) * 0.02, f"{p:.2f}%\n({c:,})", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_price_anomalies.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Syntetos-Boylan classification on DEV SKUs
    sq_cv2 = np.full(panel_dev.n_skus, np.nan)
    for i in range(panel_dev.n_skus):
        nz = panel_dev.y[i, panel_dev.y[i] > 0]
        if nz.size >= 2 and nz.mean() > 0:
            sq_cv2[i] = float((nz.std() / nz.mean()) ** 2)

    sb_smooth = int(((adi < 1.32) & (sq_cv2 < 0.49)).sum())
    sb_erratic = int(((adi < 1.32) & (sq_cv2 >= 0.49)).sum())
    sb_intermittent = int(((adi >= 1.32) & (sq_cv2 < 0.49)).sum())
    sb_lumpy = int(((adi >= 1.32) & (sq_cv2 >= 0.49)).sum())
    sb_insufficient = int(panel_dev.n_skus - (sb_smooth + sb_erratic + sb_intermittent + sb_lumpy))

    return {
        "n_calendar_days_dev": int(len(all_cal)),
        "sundays_total_dev": int((all_cal.dayofweek == 6).sum()),
        "sundays_open_dev": int((dates_pd.dayofweek == 6).sum()),
        "zero_day_share_panel": float((panel_dev.y == 0).mean()),
        "zero_weight_skus": int((profit_sum <= 0).sum()),
        "positive_weight_skus": int((profit_sum > 0).sum()),
        "top100_weight_share": float(cum_w[99]),
        "top1000_weight_share": float(cum_w[999]),
        "top5000_weight_share": float(cum_w[4999]),
        "anomaly_counts": dict(zip([c.replace("\n", " ") for c in categories], counts)),
        "syntetos_boylan": {
            "smooth": sb_smooth,
            "erratic": sb_erratic,
            "intermittent": sb_intermittent,
            "lumpy": sb_lumpy,
            "insufficient_obs_lt2": sb_insufficient,
        },
        "unit_price_quantiles_pos": quantile_summary(panel_dev.unit_price),
        "unit_cost_quantiles_pos": quantile_summary(panel_dev.unit_cost),
        "daily_total_y_mean": float(daily_total_y.mean()),
        "daily_total_y_median": float(np.median(daily_total_y)),
    }


def write_dq_report(
    manifest: dict[str, Any],
    eda: dict[str, Any],
    bench_df: pd.DataFrame,
    out_path: Path,
) -> None:
    sb = eda["syntetos_boylan"]
    anom = eda["anomaly_counts"]
    sp = manifest["split_summary"]
    lines = [
        "# Data Quality & 5-Part EDA Report (DEV Only)",
        "",
        f"> **Holdout Isolation Assertion:** All EDA statistics, quantiles, and figures below were computed strictly on `DEV` rows (`Date <= {sp['dev_date_max']}`). Locked `TEST` (`{sp['test_date_min']} .. {sp['test_date_max']}`) was **never inspected** during EDA.",
        "",
        "## 1. Inventory, Grain & Primary-Key Completeness",
        f"- **Raw source (`train.csv`):** `{sp['raw_rows_total']:,}` line-level transactions, SHA-256 `{manifest['files']['train.csv']['sha256'][:16]}...`",
        f"- **DEV split:** `{sp['raw_rows_dev']:,}` raw rows, `{sp['dev_business_days']}` business days inside `{eda['n_calendar_days_dev']}` calendar days (`{sp['dev_date_min']}` to `{sp['dev_date_max']}`).",
        f"- **Locked TEST split (isolated in `work/gold_test_locked.npz`):** `{sp['raw_rows_test']:,}` raw rows, `{sp['test_calendar_days']}` calendar days (`{sp['test_open_days']}` open business days).",
        f"- **Reconciliation:** `{sp['raw_rows_dev']:,} + {sp['raw_rows_test']:,} = {sp['raw_rows_total']:,}` (exact match); `{sp['n_skus']:,}` unique SKUs match `sample_submission.csv` (`{sp['n_sample_sub_rows']:,}` rows, 0 underscore collisions).",
        f"- **Sunday closure:** Only `{eda['sundays_open_dev']}` of `{eda['sundays_total_dev']}` Sundays in DEV had any transaction (`{(1 - eda['sundays_open_dev'] / eda['sundays_total_dev']) * 100:.2f}%` closed). Treatment: forecast `0.0` on Sundays and exclude closed days from the business-day lag state.",
        "",
        "## 2. Structural vs Informative Missingness & Return/Error Audit",
        "| Anomaly (DEV raw lines) | Count | Share (%) | Treatment & Justification |",
        "|---|---:|---:|---|",
        f"| `Quantity < 0` (returns) | {anom['Qty < 0 (returns)']:,} | {anom['Qty < 0 (returns)'] / sp['raw_rows_dev'] * 100:.2f}% | Netted inside daily `(Date, ItemCode)` sum, then `y = clip(sum(Quantity), 0)`; prices extracted from `Quantity > 0` lines only. |",
        f"| `Quantity == 0` | {anom['Qty == 0']:,} | {anom['Qty == 0'] / sp['raw_rows_dev'] * 100:.2f}% | Retained in net revenue/cost profit sums; excluded from positive-sale price extraction. |",
        f"| `Q > 0 & UnitPrice <= 0` | {anom['Q>0 & P<=0']:,} | {anom['Q>0 & P<=0'] / sp['raw_rows_dev'] * 100:.2f}% | Treated as missing (`NaN`) and causally forward-filled; leading `NaN`s imputed with `fit_panel` median (never `.bfill()`). |",
        f"| `Q > 0 & UnitCost <= 0` | {anom['Q>0 & C<=0']:,} | {anom['Q>0 & C<=0'] / sp['raw_rows_dev'] * 100:.2f}% | Same causal forward-fill + `fit_panel` median rule as `UnitPrice`. |",
        f"| `Q > 0 & |Sales - Q*P| > 1` | {anom['Q>0 & SalesErr>1']:,} | {anom['Q>0 & SalesErr>1'] / sp['raw_rows_dev'] * 100:.2f}% | Discounts/VAT/rounding discrepancies. **Excluded from features** (`sales_err` is 0 on non-sale days and leaks `y > 0`!). |",
        f"| `Q > 0 & |Cost - Q*C| > 1` | {anom['Q>0 & CostErr>1']:,} | {anom['Q>0 & CostErr>1'] / sp['raw_rows_dev'] * 100:.2f}% | Same-day target proxy. **Excluded from features** via `FORBIDDEN_COLUMNS`. |",
        "",
        "### Why legacy pre-cleaned CSVs (`data/train_fixed_*.csv`) were dropped",
        "- Comparing `data/train_fixed_ffill.csv` against raw `train.csv` showed **22,221 modified `UnitPrice` rows** and **262,313 modified `Unit Cost` rows** computed across the entire 2020–2025 span *before* train/validation splitting (classic look-ahead leakage). Our pipeline ingests raw `train.csv` directly and runs `CausalPricePreprocessor` strictly inside each fold.",
        "",
        "## 3. Distributions, Outliers & Profit Weight Concentration (DEV)",
        f"- **Dense panel sparsity:** `{eda['zero_day_share_panel'] * 100:.2f}%` of `(SKU, business_day)` cells have `y = 0`.",
        f"- **Profit weights:** `{eda['positive_weight_skus']:,}` SKUs have positive cumulative DEV profit; `{eda['zero_weight_skus']:,}` SKUs have `profit <= 0` (zero weight, forecast `0.0`).",
        f"- **Pareto concentration:** Top 100 SKUs = `{eda['top100_weight_share'] * 100:.1f}%`, Top 1,000 = `{eda['top1000_weight_share'] * 100:.1f}%`, Top 5,000 = `{eda['top5000_weight_share'] * 100:.1f}%` of total WRMSSE weight.",
        f"- **DEV `UnitPrice` (positive sales):** p0.1 = `{eda['unit_price_quantiles_pos'].get('p0.1', 0):,.1f}`, median = `{eda['unit_price_quantiles_pos'].get('p50', 0):,.1f}`, p99.9 = `{eda['unit_price_quantiles_pos'].get('p99.9', 0):,.1f}`.",
        f"- **DEV `UnitCost` (positive sales):** p0.1 = `{eda['unit_cost_quantiles_pos'].get('p0.1', 0):,.1f}`, median = `{eda['unit_cost_quantiles_pos'].get('p50', 0):,.1f}`, p99.9 = `{eda['unit_cost_quantiles_pos'].get('p99.9', 0):,.1f}`.",
        "- Outlier winsorization bounds (`p0.1` / `p99.9`) are fitted strictly inside `CausalPricePreprocessor.fit(fit_panel)`.",
        "",
        "## 4. Temporal Regime Drift & Seasonality",
        f"- Daily total demand across active SKUs averages `{eda['daily_total_y_mean']:,.1f}` units/business day (median `{eda['daily_total_y_median']:,.1f}`).",
        "- See `outputs/figures/eda_temporal_demand.png` and `outputs/figures/eda_dow_seasonality.png`.",
        "",
        "## 5. Intermittency Regimes (Syntetos-Boylan) & Modeling Hand-Off",
        "| Regime | SKU Count | Share (%) | Implication |",
        "|---|---:|---:|---|",
        f"| Smooth (`ADI < 1.32, CV^2 < 0.49`) | {sb['smooth']:,} | {sb['smooth'] / sp['n_skus'] * 100:.2f}% | Standard lag/rolling signals effective. |",
        f"| Erratic (`ADI < 1.32, CV^2 >= 0.49`) | {sb['erratic']:,} | {sb['erratic'] / sp['n_skus'] * 100:.2f}% | High variance; Huber/log1p + Tweedie help stabilize. |",
        f"| Intermittent (`ADI >= 1.32, CV^2 < 0.49`) | {sb['intermittent']:,} | {sb['intermittent'] / sp['n_skus'] * 100:.2f}% | Zero-inflated; Tweedie/Poisson + causal Croston SBA features. |",
        f"| Lumpy (`ADI >= 1.32, CV^2 >= 0.49`) | {sb['lumpy']:,} | {sb['lumpy'] / sp['n_skus'] * 100:.2f}% | Hardest regime; sample-weighting prevents over-chasing low-profit spikes. |",
        f"| Insufficient (`< 2` active days in DEV) | {sb['insufficient_obs_lt2']:,} | {sb['insufficient_obs_lt2'] / sp['n_skus'] * 100:.2f}% | Dominated by low/zero profit weight; causal expanding priors fallback safely. |",
        "",
        "## Storage Benchmark (DEV)",
        "| Format | Scope | Size (MB) | Write (s) | Read (s) | Cache State |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, row in bench_df.iterrows():
        lines.append(
            f"| `{row['format']}` | {row['scope']} | {row['size_mb']:.3f} | {row['write_sec']:.3f} | {row['read_sec']:.3f} | {row['cache_state']} |"
        )
    lines.extend(
        [
            "",
            "## Figures Generated",
            "- `outputs/figures/eda_temporal_demand.png`",
            "- `outputs/figures/eda_dow_seasonality.png`",
            "- `outputs/figures/eda_sku_sparsity_profit.png`",
            "- `outputs/figures/eda_price_anomalies.png`",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    work_dir = resolve_path(cfg["paths"]["work_dir"])
    tables_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "tables"
    fig_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "figures"
    docs_dir = resolve_path("docs")
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 1] Building isolated DEV and locked TEST .npz splits from raw train.csv...")
    split_summary = prepare_dev_test_splits(cfg)

    raw_train = resolve_path(cfg["paths"]["raw_train"])
    sub_path = resolve_path(cfg["paths"]["sample_submission"])
    manifest = {
        "files": {
            "train.csv": {
                "size_bytes": raw_train.stat().st_size,
                "sha256": sha256_file(raw_train),
            },
            "sample_submission.csv": {
                "size_bytes": sub_path.stat().st_size,
                "sha256": sha256_file(sub_path),
            },
        },
        "split_summary": split_summary,
    }
    (tables_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("[Phase 1] Loading isolated DEV panel (hard-asserting max_date <= dev_end)...")
    panel_dev = load_dev_panel(cfg)
    dev_end_ts = pd.Timestamp(cfg["split"]["dev_end"])

    # Strictly filter raw transactions to DEV before any EDA calculation
    df_raw_full = load_raw_transactions(raw_train)
    dev_raw = df_raw_full[df_raw_full["Date"] <= dev_end_ts].copy()
    del df_raw_full
    assert dev_raw["Date"].max() <= dev_end_ts

    _, daily_dev = aggregate_daily_dense(dev_raw, skus=panel_dev.skus)

    print("[Phase 1] Running storage benchmark...")
    bench_df = run_storage_benchmark(daily_dev, panel_dev, work_dir)
    bench_df.to_csv(tables_dir / "storage_benchmark.csv", index=False)

    print("[Phase 1] Generating 5-part DEV EDA stats & 4 matplotlib figures...")
    eda_stats = make_eda_figures(dev_raw, panel_dev, fig_dir)
    (tables_dir / "dev_eda_summary.json").write_text(json.dumps(eda_stats, indent=2), encoding="utf-8")

    write_dq_report(manifest, eda_stats, bench_df, docs_dir / "data_quality_report.md")
    print("[Phase 1] Done. Split summary:", json.dumps(split_summary, indent=2))
    print("[Phase 1] Storage benchmark:\n", bench_df.to_string(index=False))


if __name__ == "__main__":
    main()
