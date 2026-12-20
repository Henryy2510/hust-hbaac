"""Phase 4: Single-pass locked holdout evaluation entrypoint (run ONCE after Gate 3 approval)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_dev_panel
from src.features import build_direct_training_matrix, extract_origin_history_features
from src.metrics import build_wrmsse_artifacts, evaluate_calendar_predictions
from src.models import (
    build_candidate_models,
    direct_forecast_calendar,
    forecast_croston_sba,
    forecast_moving_avg_28,
    forecast_seasonal_naive_7,
)
from src.preprocess import CausalPricePreprocessor


def canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def plot_holdout_diagnostics(
    cal_dates: np.ndarray,
    y_true_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    dt = pd.to_datetime(cal_dates)
    tot_true = y_true_cal.sum(axis=0)
    tot_pred = y_pred_cal.sum(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    axes[0].plot(dt, tot_true, label="Actual Total Units", color="#1f77b4", lw=1.8)
    axes[0].plot(dt, tot_pred, label="Frozen Forecast Total", color="#ff7f0e", lw=1.8, ls="--")
    axes[0].axvline(dt[27], color="gray", ls=":", lw=1.1, label="D28 / D29 boundary")
    axes[0].set_title("Locked Holdout Total Daily Demand (56 Days)")
    axes[0].set_ylabel("Units")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)

    sku_true_sum = y_true_cal.sum(axis=1)
    sku_pred_sum = y_pred_cal.sum(axis=1)
    mask = (sku_true_sum > 0) | (sku_pred_sum > 0)
    axes[1].scatter(
        np.log1p(sku_true_sum[mask]),
        np.log1p(sku_pred_sum[mask]),
        s=5,
        alpha=0.25,
        color="#2ca02c",
    )
    lim = max(float(np.log1p(sku_true_sum[mask]).max()), float(np.log1p(sku_pred_sum[mask]).max()), 1.0)
    axes[1].plot([0, lim], [0, lim], color="#d62728", ls="--", lw=1.2)
    axes[1].set_title("SKU-Level 56-Day Sum: log1p(Actual) vs log1p(Pred)")
    axes[1].set_xlabel("log1p(Actual 56-day sum)")
    axes[1].set_ylabel("log1p(Predicted 56-day sum)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-pass locked holdout evaluation under frozen_protocol.json.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Required explicit confirmation flag to unlock the single holdout evaluation.",
    )
    args = parser.parse_args()
    if not args.evaluate_test:
        raise SystemExit("Refusing to read locked TEST without explicit --evaluate-test flag.")

    cfg = load_config()
    proto_path = resolve_path(cfg["paths"]["frozen_protocol"])
    out_path = resolve_path(cfg["paths"]["test_results"])
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing {out_path}. Holdout evaluation may only run once.")

    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    expected_sha = canonical_sha256(protocol)
    if protocol.get("protocol_sha256") != expected_sha:
        raise SystemExit("frozen_protocol.json SHA-256 verification failed!")

    panel_dev = load_dev_panel(cfg)
    test_path = resolve_path(cfg["paths"]["test_locked"])
    with np.load(test_path, allow_pickle=False) as z:
        cal_dates = z["dates"].astype("datetime64[D]")
        test_skus = z["skus"].astype(str)
        y_test_cal = z["y_cal"].astype(np.float32)
        open_mask = z["open_mask"].astype(bool)

    assert np.array_equal(panel_dev.skus, test_skus), "SKU alignment mismatch between DEV and locked TEST."
    assert cal_dates.shape[0] == int(protocol["split"]["horizon_days"])

    t0 = time.perf_counter()
    art_dev = build_wrmsse_artifacts(panel_dev)
    lo_q, hi_q = protocol["outlier_quantiles"]
    prep_dev = CausalPricePreprocessor(low_q=lo_q, high_q=hi_q).fit(panel_dev)
    proc_dev = prep_dev.transform(panel_dev)

    train_window = int(protocol["train_window_business_days"])
    direct_leads = [int(h) for h in protocol["direct_train_leads"]]
    direct_stride = int(protocol["direct_train_stride"])
    history_keep = int(protocol["history_keep"])
    sunday_closed = bool(protocol["sunday_closed_rule"])
    croston_alpha = float(cfg["pipeline"]["croston_alpha"])

    active_mask = ~art_dev.zero_weight_mask
    fit_start = max(max(direct_leads), proc_dev.n_dates - train_window)
    X_dev, y_dev, sku_dev = build_direct_training_matrix(
        proc_dev,
        fit_start,
        proc_dev.n_dates,
        leads=direct_leads,
        stride=direct_stride,
        active_sku_mask=active_mask,
        sku_chunk_size=1024,
    )
    sw_dev = art_dev.row_weight[sku_dev]
    dtrain = lgb.Dataset(X_dev, label=y_dev, weight=sw_dev, free_raw_data=True).construct()
    del X_dev, sku_dev
    gc.collect()

    model_names: list[str] = list(protocol["candidate_models"])
    blend_weights_map: dict[str, float] = dict(protocol["blend_weights"])
    best_iters: dict[str, int] = dict(protocol["best_iterations"])
    w_vec = np.array([blend_weights_map.get(n, 0.0) for n in model_names], dtype=np.float64)

    trained: dict[str, Any] = {}
    for wrapper in build_candidate_models(cfg, best_iterations=best_iters):
        if w_vec[model_names.index(wrapper.name)] <= 1e-12:
            continue
        print(f"[TEST Eval] Refitting {wrapper.name} on full DEV (num_boost_round={best_iters[wrapper.name]})...")
        wrapper.fit_dataset(dtrain)
        trained[wrapper.name] = wrapper

    del dtrain, y_dev, sw_dev
    gc.collect()

    active_names = [n for n in model_names if n in trained]
    active_w = np.array([blend_weights_map[n] for n in active_names], dtype=np.float64)
    origin_hist = extract_origin_history_features(proc_dev, history_keep=history_keep)

    print("[TEST Eval] Executing single 56-day Direct Multi-Horizon calendar forecast...")
    pred_cal = direct_forecast_calendar(
        trained,
        active_names,
        active_w,
        origin_hist,
        cal_dates,
        art_dev.zero_weight_mask,
        sunday_closed=sunday_closed,
    )
    cham_metrics = evaluate_calendar_predictions(y_test_cal, pred_cal, art_dev)

    baseline_metrics = {
        "baseline_seasonal_naive_7": evaluate_calendar_predictions(
            y_test_cal,
            forecast_seasonal_naive_7(panel_dev.y, cal_dates, art_dev.zero_weight_mask, sunday_closed),
            art_dev,
        ),
        "baseline_moving_avg_28": evaluate_calendar_predictions(
            y_test_cal,
            forecast_moving_avg_28(panel_dev.y, cal_dates, art_dev.zero_weight_mask, sunday_closed),
            art_dev,
        ),
        "baseline_croston_sba": evaluate_calendar_predictions(
            y_test_cal,
            forecast_croston_sba(panel_dev.y, cal_dates, art_dev.zero_weight_mask, croston_alpha, sunday_closed),
            art_dev,
        ),
    }

    fig_path = resolve_path(cfg["paths"]["outputs_dir"]) / "figures" / "holdout_forecast_diagnostics.png"
    plot_holdout_diagnostics(cal_dates, y_test_cal, pred_cal, fig_path)

    qs = [0.0, 0.5, 0.9, 0.99]
    results = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": protocol["protocol_sha256"],
        "forecast_strategy": "direct_multi_horizon",
        "champion_model": protocol["champion_model"],
        "blend_weights": blend_weights_map,
        "best_iterations": best_iters,
        "test_window": {
            "start": str(cal_dates.min()),
            "end": str(cal_dates.max()),
            "calendar_days": int(cal_dates.shape[0]),
            "open_days": int(open_mask.sum()),
            "n_skus": int(test_skus.shape[0]),
        },
        "champion_metrics": cham_metrics,
        "baseline_metrics": baseline_metrics,
        "prediction_diagnostics": {
            "quantiles": {str(q): float(np.quantile(pred_cal, q)) for q in qs},
            "near_zero_share": float((pred_cal < 1e-6).mean()),
            "total_actual_units": float(y_test_cal.sum()),
            "total_predicted_units": float(pred_cal.sum()),
            "open_days_actual_mean": float(y_test_cal[:, open_mask].sum(axis=0).mean()),
            "open_days_predicted_mean": float(pred_cal[:, open_mask].sum(axis=0).mean()),
            "all_finite": bool(np.isfinite(pred_cal).all()),
            "all_non_negative": bool((pred_cal >= 0.0).all()),
        },
        "wall_sec": round(time.perf_counter() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[TEST Eval] Saved single-pass holdout result to {out_path}")
    print(json.dumps(cham_metrics, indent=2))


if __name__ == "__main__":
    main()
