"""Phase 4 (v2): Single-pass locked holdout evaluation under frozen_protocol.json (run ONCE after Gate 3)."""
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
import xgboost as xgb

from src.config import load_config, resolve_path
from src.data import load_dev_panel
from src.features import build_direct_training_matrix, extract_origin_history_and_dow
from src.metrics import build_wrmsse_artifacts, evaluate_calendar_predictions
from src.models import (
    LGBM2StageHurdle,
    LGBMResidualWrapper,
    LGBMWrapper,
    XGBWrapper,
    compute_causal_anchor,
    direct_forecast_calendar_block,
    forecast_croston_sba,
    forecast_ewma,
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
    axes[0].plot(dt, tot_pred, label="Frozen v2.1 Forecast", color="#ff7f0e", lw=1.8, ls="--")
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
    if protocol.get("protocol_sha256") != canonical_sha256(protocol):
        raise SystemExit("frozen_protocol.json SHA-256 verification failed!")

    panel_dev = load_dev_panel(cfg)
    test_path = resolve_path(cfg["paths"]["test_locked"])
    with np.load(test_path, allow_pickle=False) as z:
        cal_dates = z["dates"].astype("datetime64[D]")
        test_skus = z["skus"].astype(str)
        y_test_cal = z["y_cal"].astype(np.float32)
        open_mask = z["open_mask"].astype(bool)

    assert np.array_equal(panel_dev.skus, test_skus)
    assert cal_dates.shape[0] == int(protocol["split"]["horizon_days"])

    t0 = time.perf_counter()
    art_dev = build_wrmsse_artifacts(panel_dev)
    sw_mode = str(protocol["sample_weight_mode"])
    rw_all = art_dev.row_weight_sqrt if sw_mode == "inv_sqrt_scale" else art_dev.row_weight
    active_mask = ~art_dev.zero_weight_mask

    lo_q, hi_q = protocol["outlier_quantiles"]
    prep_dev = CausalPricePreprocessor(low_q=lo_q, high_q=hi_q).fit(panel_dev)
    proc_dev = prep_dev.transform(panel_dev)
    origin_hist, origin_dow_means = extract_origin_history_and_dow(proc_dev, history_keep=int(protocol["history_keep"]))

    sunday_closed = bool(protocol["sunday_closed_rule"])
    vn_hol_closed = bool(protocol["vn_holiday_closed_rule"])
    train_window = int(protocol["train_window_business_days"])
    ewma_alpha = float(protocol["ewma_anchor_alpha"])
    croston_alpha = float(cfg["pipeline"]["croston_alpha"])
    base_seed = int(protocol["seed"])
    blocks_cfg: dict[str, dict[str, Any]] = protocol["blocks"]
    candidates_map = {c["name"]: c for c in protocol["candidate_models"]}
    iters_map: dict[str, dict[str, Any]] = protocol["best_iterations_by_block"]
    max_bin = int(protocol["shared_lgb_params"].get("max_bin", 127))
    xgb_max_bin = int(protocol["shared_xgb_params"].get("max_bin", 127))

    baseline_preds = {
        "baseline_seasonal_naive_7": forecast_seasonal_naive_7(panel_dev.y, cal_dates, art_dev.zero_weight_mask, sunday_closed, vn_hol_closed),
        "baseline_moving_avg_28": forecast_moving_avg_28(panel_dev.y, cal_dates, art_dev.zero_weight_mask, sunday_closed, vn_hol_closed),
        "baseline_ewma_015": forecast_ewma(panel_dev.y, cal_dates, art_dev.zero_weight_mask, ewma_alpha, sunday_closed, vn_hol_closed),
        "baseline_croston_sba": forecast_croston_sba(panel_dev.y, cal_dates, art_dev.zero_weight_mask, croston_alpha, sunday_closed, vn_hol_closed),
    }

    bw_by_blk = {"short": protocol["blend_weights_short"], "long": protocol["blend_weights_long"]}
    pred_cal = np.zeros((panel_dev.n_skus, 56), dtype=np.float64)

    for blk_name, bcfg in blocks_cfg.items():
        d0, d1 = int(bcfg["day_slice"][0]), int(bcfg["day_slice"][1])
        weights_blk: dict[str, float] = {k: float(v) for k, v in bw_by_blk[blk_name].items() if float(v) > 0}

        # Add statistical anchor shares directly
        ml_needed = [n for n in weights_blk if n in candidates_map]
        for n, w in weights_blk.items():
            if n in baseline_preds:
                pred_cal[:, d0:d1] += w * baseline_preds[n][:, d0:d1]

        if not ml_needed:
            continue

        leads = [int(h) for h in bcfg["leads"]]
        stride = int(bcfg["stride"])
        fit_start = max(max(leads), proc_dev.n_dates - train_window)
        X_dev, y_dev, sku_dev = build_direct_training_matrix(
            proc_dev, fit_start, proc_dev.n_dates, leads, stride, active_mask, sku_chunk_size=1024
        )
        sw_dev = rw_all[sku_dev]
        pos_dev = y_dev > 0.0
        lgb_ds_params = {"max_bin": max_bin, "feature_pre_filter": False}

        need_lgb = any(candidates_map[n]["family"] in ("lgb", "residual_lgb", "hurdle") for n in ml_needed)
        need_residual = any(candidates_map[n]["family"] == "residual_lgb" for n in ml_needed)
        need_hurdle = any(candidates_map[n]["family"] == "hurdle" for n in ml_needed)
        need_xgb = any(candidates_map[n]["family"] == "xgb" for n in ml_needed)

        anc_dev = compute_causal_anchor(X_dev) if need_residual else None

        # Phase A: XGBoost alone (free immediately before constructing LightGBM datasets)
        if need_xgb:
            dtrain_xgb = xgb.QuantileDMatrix(X_dev, label=y_dev, weight=sw_dev, max_bin=xgb_max_bin)
            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "xgb":
                    continue
                w = weights_blk[name]
                params = dict(protocol["shared_xgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["seed"] = base_seed + int(spec.get("seed_offset", 0))
                if "tweedie_variance_power" in spec:
                    params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
                print(f"[TEST Eval] Refitting {name} [{blk_name}] rounds={params['n_estimators']} weight={w:.4f}")
                model_x = XGBWrapper(name, params).fit_dmatrix(dtrain_xgb)
                pred_cal[:, d0:d1] += w * direct_forecast_calendar_block(
                    model_x, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_dev.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del model_x
            del dtrain_xgb
            gc.collect()

        # Phase B: LightGBM & Hurdle (immediately free raw float32 X_dev before fitting)
        if need_lgb:
            dtrain_pos = (
                lgb.Dataset(X_dev[pos_dev], label=y_dev[pos_dev], weight=sw_dev[pos_dev], params=lgb_ds_params, free_raw_data=True).construct()
                if need_hurdle
                else None
            )
            dtrain_lgb = lgb.Dataset(X_dev, label=y_dev, weight=sw_dev, params=lgb_ds_params, free_raw_data=True).construct()
            del X_dev, sku_dev
            gc.collect()

            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "lgb":
                    continue
                w = weights_blk[name]
                params = dict(protocol["shared_lgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
                if "tweedie_variance_power" in spec:
                    params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
                if spec.get("extra_trees"):
                    params["extra_trees"] = True
                print(f"[TEST Eval] Refitting {name} [{blk_name}] rounds={params['n_estimators']} weight={w:.4f}")
                model = LGBMWrapper(name, params).fit_dataset(dtrain_lgb)
                pred_cal[:, d0:d1] += w * direct_forecast_calendar_block(
                    model, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_dev.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del model

            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "residual_lgb":
                    continue
                w = weights_blk[name]
                params = dict(protocol["residual_lgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
                dtrain_lgb.set_label(y_dev - anc_dev)
                print(f"[TEST Eval] Refitting {name} [{blk_name}] rounds={params['n_estimators']} weight={w:.4f}")
                model_r = LGBMResidualWrapper(name, params).fit_dataset(dtrain_lgb)
                pred_cal[:, d0:d1] += w * direct_forecast_calendar_block(
                    model_r, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_dev.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del model_r

            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "hurdle":
                    continue
                w = weights_blk[name]
                bi = iters_map[blk_name][name]
                dtrain_lgb.set_label(pos_dev.astype(np.float32))
                print(f"[TEST Eval] Refitting {name} [{blk_name}] rounds=({bi['clf']},{bi['reg']}) weight={w:.4f}")
                hurdle = LGBM2StageHurdle(
                    name, protocol["shared_lgb_params"], seed=base_seed + int(spec.get("seed_offset", 0))
                ).fit_datasets(dtrain_lgb, dtrain_pos, clf_round_override=int(bi["clf"]), reg_round_override=int(bi["reg"]))
                pred_cal[:, d0:d1] += w * direct_forecast_calendar_block(
                    hurdle, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_dev.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del hurdle

            del dtrain_lgb, dtrain_pos
            gc.collect()
        else:
            del X_dev, sku_dev
            gc.collect()

        del y_dev, sw_dev, pos_dev
        gc.collect()

    pred_cal32 = np.clip(pred_cal.astype(np.float32), 0.0, None)
    cham_metrics = evaluate_calendar_predictions(y_test_cal, pred_cal32, art_dev)
    baseline_metrics = {
        bname: evaluate_calendar_predictions(y_test_cal, bpred, art_dev)
        for bname, bpred in baseline_preds.items()
    }

    fig_path = resolve_path(cfg["paths"]["outputs_dir"]) / "figures" / "holdout_forecast_diagnostics.png"
    plot_holdout_diagnostics(cal_dates, y_test_cal, pred_cal32, fig_path)

    # Save locked predictions + DEV-only last price/cost for Phase 5 diagnostics (never overwrites test_results.json)
    diag_npz = resolve_path(cfg["paths"]["work_dir"]) / "test_predictions_locked.npz"
    diag_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        diag_npz,
        cal_dates=cal_dates.astype("datetime64[D]"),
        y_test_cal=y_test_cal.astype(np.float32),
        open_mask=open_mask,
        pred_champion=pred_cal32,
        last_unit_price=proc_dev.unit_price[:, -1].astype(np.float32),
        last_unit_cost=proc_dev.unit_cost[:, -1].astype(np.float32),
        **{f"pred_{k}": v.astype(np.float32) for k, v in baseline_preds.items()},
    )

    qs = [0.0, 0.5, 0.9, 0.99]
    results = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["protocol_sha256"],
        "forecast_strategy": protocol["forecast_strategy"],
        "champion_model": protocol["champion_model"],
        "blend_weights_short": protocol["blend_weights_short"],
        "blend_weights_long": protocol["blend_weights_long"],
        "best_iterations_by_block": iters_map,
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
            "quantiles": {str(q): float(np.quantile(pred_cal32, q)) for q in qs},
            "near_zero_share": float((pred_cal32 < 1e-6).mean()),
            "total_actual_units": float(y_test_cal.sum()),
            "total_predicted_units": float(pred_cal32.sum()),
            "open_days_actual_mean": float(y_test_cal[:, open_mask].sum(axis=0).mean()),
            "open_days_predicted_mean": float(pred_cal32[:, open_mask].sum(axis=0).mean()),
            "all_finite": bool(np.isfinite(pred_cal32).all()),
            "all_non_negative": bool((pred_cal32 >= 0.0).all()),
        },
        "wall_sec": round(time.perf_counter() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[TEST Eval] Saved single-pass holdout result to {out_path}")
    print(json.dumps(cham_metrics, indent=2))


if __name__ == "__main__":
    main()
