"""Phase 5A: Locked-holdout segment error analysis & data-driven VND business impact simulation.

Reads `work/dev_panel.npz`, `work/test_predictions_locked.npz`, and `outputs/tables/test_results.json`
(strictly read-only; never modifies `test_results.json`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_dev_panel
from src.metrics import build_wrmsse_artifacts


def classify_syntetos_boylan(y_dev: np.ndarray) -> np.ndarray:
    """Classify SKUs strictly using DEV history (Intermittent / Lumpy / Insufficient <2 obs)."""
    n_skus, n_days = y_dev.shape
    nz_counts = (y_dev > 0.0).sum(axis=1)
    labels = np.full(n_skus, "Insufficient (<2 sales)", dtype=object)
    for i in range(n_skus):
        if nz_counts[i] < 2:
            continue
        adi = n_days / float(nz_counts[i])
        nz_vals = y_dev[i, y_dev[i] > 0.0]
        cv2 = float((nz_vals.std() / nz_vals.mean()) ** 2) if nz_vals.mean() > 0.0 else 0.0
        if adi < 1.32 and cv2 < 0.49:
            labels[i] = "Smooth"
        elif adi < 1.32 and cv2 >= 0.49:
            labels[i] = "Erratic"
        elif adi >= 1.32 and cv2 < 0.49:
            labels[i] = "Intermittent"
        else:
            labels[i] = "Lumpy"
    return labels


def classify_profit_tier(weights: np.ndarray) -> np.ndarray:
    order = np.argsort(-weights)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(weights) + 1)
    tiers = np.full(len(weights), "Long-Tail (>5,000)", dtype=object)
    tiers[ranks <= 5000] = "Rank 1,001-5,000"
    tiers[ranks <= 1000] = "Rank 101-1,000"
    tiers[ranks <= 100] = "Top-100 SKUs"
    return tiers


def main() -> None:
    cfg = load_config()
    panel_dev = load_dev_panel(cfg)
    art_dev = build_wrmsse_artifacts(panel_dev)
    tables_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "tables"
    fig_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    diag_npz = resolve_path(cfg["paths"]["work_dir"]) / "test_predictions_locked.npz"
    with np.load(diag_npz, allow_pickle=False) as z:
        y_true = z["y_test_cal"].astype(np.float64)
        open_mask = z["open_mask"].astype(bool)
        price = np.clip(z["last_unit_price"].astype(np.float64), 0.0, None)
        cost = np.clip(z["last_unit_cost"].astype(np.float64), 0.0, None)
        preds = {
            "champion_v21_ensemble": np.clip(z["pred_champion"].astype(np.float64), 0.0, None),
            "baseline_moving_avg_28": np.clip(z["pred_baseline_moving_avg_28"].astype(np.float64), 0.0, None),
            "baseline_ewma_015": np.clip(z["pred_baseline_ewma_015"].astype(np.float64), 0.0, None),
            "baseline_croston_sba": np.clip(z["pred_baseline_croston_sba"].astype(np.float64), 0.0, None),
            "baseline_seasonal_naive_7": np.clip(z["pred_baseline_seasonal_naive_7"].astype(np.float64), 0.0, None),
        }

    # Empirical gross margin per unit strictly from last DEV business day
    margin_unit = np.clip(price - cost, 0.0, None)
    y_open = y_true[:, open_mask]
    total_actual_units = float(y_open.sum())

    # 1. Business Impact Simulation (VND) across empirical holding-cost sensitivity grid (10/15/20%)
    biz_rows = []
    for name, pred in preds.items():
        p_open = pred[:, open_mask]
        unmet = np.clip(y_open - p_open, 0.0, None)
        excess = np.clip(p_open - y_open, 0.0, None)
        fulfilled = np.minimum(y_open, p_open)

        lost_margin_vnd = float(np.sum(unmet * margin_unit[:, None]))
        overstock_capital_vnd = float(np.sum(excess * cost[:, None]))
        fill_rate_pct = float(fulfilled.sum() / max(total_actual_units, 1.0) * 100.0)
        wape_pct = float(np.abs(y_open - p_open).sum() / max(total_actual_units, 1.0) * 100.0)
        bias_units = float((p_open - y_open).sum())
        mse = np.mean((y_true - pred) ** 2, axis=1)
        rmsse = np.sqrt(np.clip(mse / art_dev.m5_scale, 0.0, None))
        wrmsse = float(np.sum(rmsse * art_dev.weights))

        biz_rows.append(
            {
                "model": name,
                "m5_calendar_wrmsse": wrmsse,
                "wape_pct": wape_pct,
                "volume_fill_rate_pct": fill_rate_pct,
                "total_bias_units": bias_units,
                "lost_gross_profit_vnd_m": lost_margin_vnd / 1e6,
                "overstock_capital_vnd_m": overstock_capital_vnd / 1e6,
                "econ_friction_h10_vnd_m": (lost_margin_vnd + 0.10 * overstock_capital_vnd) / 1e6,
                "econ_friction_h15_vnd_m": (lost_margin_vnd + 0.15 * overstock_capital_vnd) / 1e6,
                "econ_friction_h20_vnd_m": (lost_margin_vnd + 0.20 * overstock_capital_vnd) / 1e6,
            }
        )

    df_biz = pd.DataFrame(biz_rows).sort_values("m5_calendar_wrmsse", ascending=True).reset_index(drop=True)
    df_biz.to_csv(tables_dir / "business_impact.csv", index=False)

    # 2. Segment Error Analysis (Profit Tier + Syntetos-Boylan Demand Regime)
    sb_labels = classify_syntetos_boylan(panel_dev.y)
    pt_labels = classify_profit_tier(art_dev.weights)

    seg_rows = []
    for axis_name, axis_vals in [("profit_tier", pt_labels), ("demand_regime", sb_labels)]:
        for seg in sorted(set(axis_vals.tolist())):
            mask = axis_vals == seg
            w_seg = art_dev.weights[mask]
            for mname in ["champion_v21_ensemble", "baseline_moving_avg_28", "baseline_seasonal_naive_7"]:
                pred = preds[mname]
                mse_s = np.mean((y_true[mask] - pred[mask]) ** 2, axis=1)
                rmsse_s = np.sqrt(np.clip(mse_s / art_dev.m5_scale[mask], 0.0, None))
                wrmsse_contrib = float(np.sum(rmsse_s * w_seg))
                mae_s = float(np.mean(np.abs(y_true[mask] - pred[mask])))
                bias_s = float(np.mean(pred[mask] - y_true[mask]))
                seg_rows.append(
                    {
                        "axis": axis_name,
                        "segment": seg,
                        "n_skus": int(mask.sum()),
                        "profit_weight_share_pct": float(w_seg.sum() * 100.0),
                        "model": mname,
                        "wrmsse_contribution": wrmsse_contrib,
                        "calendar_mae": mae_s,
                        "calendar_bias": bias_s,
                        "actual_units": float(y_true[mask].sum()),
                        "pred_units": float(pred[mask].sum()),
                    }
                )

    df_seg = pd.DataFrame(seg_rows)
    df_seg.to_csv(tables_dir / "segment_error_analysis.csv", index=False)

    # 3. Clean 2-Panel Executive Figure
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # Panel A: Total Economic Friction (h=15% sensitivity baseline) in Million VND
    order_models = [
        "champion_v21_ensemble",
        "baseline_moving_avg_28",
        "baseline_ewma_015",
        "baseline_croston_sba",
        "baseline_seasonal_naive_7",
    ]
    labels_short = ["Champion\nv2.1", "MA-28", "EWMA\n(0.15)", "Croston\nSBA", "Seasonal\nNaive-7"]
    dfb = df_biz.set_index("model").loc[order_models]
    colors_a = ["#2ca02c", "#1f77b4", "#17becf", "#ff7f0e", "#d62728"]
    bars = axes[0].bar(labels_short, dfb["econ_friction_h15_vnd_m"], color=colors_a, alpha=0.9)
    axes[0].set_title("56-Day Holdout Economic Friction (h=15% Holding Rate)")
    axes[0].set_ylabel("Million VND (Lost Margin + 15% Overstock Capital)")
    max_f = float(dfb["econ_friction_h15_vnd_m"].max())
    axes[0].set_ylim(0, max_f * 1.18)
    for b, v, wape in zip(bars, dfb["econ_friction_h15_vnd_m"], dfb["wape_pct"]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            v + max_f * 0.02,
            f"{v:,.0f}M\n(WAPE {wape:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    # Panel B: WRMSSE Contribution by Profit Tier
    tier_order = ["Top-100 SKUs", "Rank 101-1,000", "Rank 1,001-5,000", "Long-Tail (>5,000)"]
    dfp = df_seg[df_seg["axis"] == "profit_tier"]
    x = np.arange(len(tier_order))
    bw = 0.26
    for idx, (mkey, mlab, col) in enumerate(
        [
            ("champion_v21_ensemble", "Champion v2.1", "#2ca02c"),
            ("baseline_moving_avg_28", "MA-28", "#1f77b4"),
            ("baseline_seasonal_naive_7", "Seasonal Naive-7", "#d62728"),
        ]
    ):
        vals = [float(dfp[(dfp["segment"] == t) & (dfp["model"] == mkey)]["wrmsse_contribution"].iloc[0]) for t in tier_order]
        axes[1].bar(x + (idx - 1) * bw, vals, width=bw, color=col, alpha=0.9, label=mlab)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Top-100\n(39.8% wt)", "101-1k\n(35.0% wt)", "1k-5k\n(21.1% wt)", "Long-Tail\n(4.1% wt)"], fontsize=8)
    axes[1].set_ylabel("WRMSSE Contribution (lower is better)")
    axes[1].set_title("Locked Holdout WRMSSE Breakdown by Profit Tier")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "business_impact.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Cross-check champion WRMSSE matches committed test_results.json
    test_res = json.loads((tables_dir / "test_results.json").read_text(encoding="utf-8"))
    ref_wr = float(test_res["champion_metrics"]["m5_calendar_wrmsse"])
    got_wr = float(df_biz[df_biz["model"] == "champion_v21_ensemble"]["m5_calendar_wrmsse"].iloc[0])
    assert abs(ref_wr - got_wr) < 1e-5, f"Mismatch vs test_results.json: {got_wr} vs {ref_wr}"

    print("[Business Diagnostics] Saved business_impact.csv, segment_error_analysis.csv, business_impact.png")
    print(df_biz.to_string(index=False))


if __name__ == "__main__":
    main()
