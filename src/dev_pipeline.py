"""Phase 3 (v2.1): DEV-only 3-fold 2-block multi-family pipeline with inv_scale, residual L2, Fourier, peer tiers, and gain importance.

IRON LAW: This entrypoint MUST ONLY read `work/dev_panel.npz` and MUST hard-assert
max_date <= dev_end. It contains zero code paths touching the locked holdout split.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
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
from scipy.optimize import minimize

from src.config import FORBIDDEN_COLUMNS, load_config, resolve_path
from src.data import build_calendar_target_matrix, load_dev_panel
from src.features import (
    DIRECT_FEATURE_NAMES,
    build_direct_eval_from_origin,
    build_direct_training_matrix,
    extract_origin_history_and_dow,
)
from src.metrics import (
    WrmsseArtifacts,
    build_wrmsse_artifacts,
    evaluate_calendar_predictions,
    fast_wrmsse_on_flat_eval,
)
from src.models import (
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
from src.preprocess import CausalPricePreprocessor, ProcessedPanel


def canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def select_row_weights(art: WrmsseArtifacts, mode: str) -> np.ndarray:
    if mode == "inv_sqrt_scale":
        return art.row_weight_sqrt
    if mode == "inv_scale":
        return art.row_weight
    raise ValueError(f"Unknown sample_weight_mode: {mode!r}")


def optimize_block_slsqp(
    cand_names: list[str],
    oof_preds: dict[str, list[np.ndarray]],
    fold_truths: list[np.ndarray],
    fold_artifacts: list[WrmsseArtifacts],
    day_slice: tuple[int, int],
    prune_threshold: float = 0.02,
) -> np.ndarray:
    d0, d1 = int(day_slice[0]), int(day_slice[1])
    n_cands = len(cand_names)
    n_folds = len(fold_truths)

    def obj(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, None)
        s = w.sum()
        w = w / s if s > 0 else np.full(n_cands, 1.0 / n_cands)
        losses = []
        for f in range(n_folds):
            yt = fold_truths[f][:, d0:d1]
            blend = np.zeros_like(yt, dtype=np.float64)
            for name, weight in zip(cand_names, w):
                blend += float(weight) * oof_preds[name][f][:, d0:d1]
            art = fold_artifacts[f]
            mse = np.mean((yt - np.clip(blend, 0.0, None)) ** 2, axis=1)
            rmsse = np.sqrt(np.clip(mse / art.m5_scale, 0.0, None))
            losses.append(float(np.sum(rmsse * art.weights)))
        return float(np.mean(losses))

    x0 = np.full(n_cands, 1.0 / n_cands, dtype=np.float64)
    res = minimize(
        obj,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_cands,
        constraints=({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},),
        options={"maxiter": 250, "ftol": 1e-8},
    )
    w_opt = np.clip(res.x if res.success else x0, 0.0, None)
    w_opt = np.where(w_opt < prune_threshold, 0.0, w_opt)
    w_opt = w_opt / w_opt.sum() if w_opt.sum() > 0 else x0
    return w_opt


def plot_cv_comparison(df_summary: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    dfp = df_summary.sort_values("mean_m5_calendar_wrmsse", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=200)
    colors = [
        "#2ca02c" if "ensemble" in m else ("#7f7f7f" if m.startswith("baseline_") else "#1f77b4")
        for m in dfp["model"]
    ]
    bars = ax.barh(dfp["model"], dfp["mean_m5_calendar_wrmsse"], color=colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean 56-Day Direct Calendar M5-WRMSSE (lower is better)")
    ax.set_title("DEV v2.1 3-Fold Rolling CV (inv_scale + Residual L2 + Fourier + Peer Tiers)")
    max_v = float(dfp["mean_m5_calendar_wrmsse"].max())
    for b, v in zip(bars, dfp["mean_m5_calendar_wrmsse"]):
        ax.text(v + max_v * 0.01, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max_v * 1.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(df_imp: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    top = df_imp.head(20).iloc[::-1]
    y = np.arange(len(top))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=200)
    ax.barh(y + h / 2, top["lgb_tweedie_11_gain"] * 100.0, height=h, color="#1f77b4", label="LightGBM Tweedie (p=1.1)")
    ax.barh(y - h / 2, top["xgb_tweedie_115_gain"] * 100.0, height=h, color="#ff7f0e", label="XGBoost hist Tweedie (p=1.15)")
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"], fontsize=8.5)
    ax.set_xlabel("Mean Normalized Gain Importance (%) — DEV 3-Fold x 2-Block")
    ax.set_title("Top-20 Causal Feature Importances (LightGBM vs XGBoost Gain)")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_single_fold(fold_name: str, cfg: dict[str, Any]) -> None:
    t_fold = time.perf_counter()
    folds = {str(f["name"]): f for f in cfg["split"]["dev_cv_folds"]}
    fold = folds[fold_name]

    panel_dev = load_dev_panel(cfg)  # hard-asserts max_date <= dev_end
    dev_end = np.datetime64(cfg["split"]["dev_end"], "D")
    val_start = np.datetime64(fold["val_start"], "D")
    val_end = np.datetime64(fold["val_end"], "D")
    assert panel_dev.dates.max() <= dev_end and val_end <= dev_end

    print(f"\n=== [DEV CV v2.1 {fold_name}] val={val_start}..{val_end} ===")
    fold_train = panel_dev.mask_dates(panel_dev.dates < val_start)
    cal_dates, y_val_cal, val_open_mask = build_calendar_target_matrix(panel_dev, val_start, val_end)
    n_skus_total = panel_dev.n_skus
    del panel_dev
    gc.collect()

    es_days = int(cfg["pipeline"]["early_stop_business_days"])
    train_window = int(cfg["pipeline"]["train_window_business_days"])
    history_keep = int(cfg["pipeline"]["history_keep"])
    es_rounds = int(cfg["pipeline"]["early_stopping_rounds"])
    sunday_closed = bool(cfg["pipeline"]["sunday_closed_rule"])
    vn_hol_closed = bool(cfg["pipeline"]["vn_holiday_closed_rule"])
    sw_mode = str(cfg["pipeline"]["sample_weight_mode"])
    croston_alpha = float(cfg["pipeline"]["croston_alpha"])
    ewma_alpha = float(cfg["pipeline"]["ewma_anchor_alpha"])
    lo_q, hi_q = cfg["pipeline"]["outlier_quantiles"]
    base_seed = int(cfg["pipeline"]["seed"])
    blocks_cfg: dict[str, dict[str, Any]] = cfg["pipeline"]["blocks"]
    candidates_cfg: list[dict[str, Any]] = cfg["models"]["candidates"]
    ml_names = [c["name"] for c in candidates_cfg]
    max_bin = int(cfg["models"]["shared_lgb_params"].get("max_bin", 127))
    xgb_max_bin = int(cfg["models"]["shared_xgb_params"].get("max_bin", 63))

    art_fold = build_wrmsse_artifacts(fold_train)
    fold_records: list[dict[str, Any]] = []
    saved_preds: dict[str, np.ndarray] = {}

    b_preds = {
        "baseline_seasonal_naive_7": forecast_seasonal_naive_7(
            fold_train.y, cal_dates, art_fold.zero_weight_mask, sunday_closed, vn_hol_closed
        ),
        "baseline_moving_avg_28": forecast_moving_avg_28(
            fold_train.y, cal_dates, art_fold.zero_weight_mask, sunday_closed, vn_hol_closed
        ),
        "baseline_ewma_015": forecast_ewma(
            fold_train.y, cal_dates, art_fold.zero_weight_mask, ewma_alpha, sunday_closed, vn_hol_closed
        ),
        "baseline_croston_sba": forecast_croston_sba(
            fold_train.y, cal_dates, art_fold.zero_weight_mask, croston_alpha, sunday_closed, vn_hol_closed
        ),
    }
    for bname, bpred in b_preds.items():
        m = evaluate_calendar_predictions(y_val_cal, bpred, art_fold)
        fold_records.append({"fold": fold_name, "model": bname, **m})
        if bname in ("baseline_moving_avg_28", "baseline_ewma_015"):
            saved_preds[bname] = bpred.astype(np.float32)
        print(
            f"  {bname:28s} M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
            f"(d1-28={m['m5_wrmsse_d1_28']:.4f}, d29-56={m['m5_wrmsse_d29_56']:.4f})"
        )

    n_ft = fold_train.n_dates
    es_split_idx = n_ft - es_days
    fit_panel = fold_train.slice_dates(0, es_split_idx)
    es_panel = fold_train.slice_dates(es_split_idx, n_ft)
    del fold_train
    gc.collect()

    prep_fit = CausalPricePreprocessor(low_q=lo_q, high_q=hi_q).fit(fit_panel)
    art_fit = build_wrmsse_artifacts(fit_panel)
    rw_fit_all = select_row_weights(art_fit, sw_mode)
    active_fit_mask = ~art_fit.zero_weight_mask
    active_fit_idx = np.flatnonzero(active_fit_mask).astype(np.int32)
    n_act = int(active_fit_idx.shape[0])

    sku_global_to_local = np.full(n_skus_total, -1, dtype=np.int32)
    sku_global_to_local[active_fit_idx] = np.arange(n_act, dtype=np.int32)
    m5_scale_act = art_fit.m5_scale[active_fit_idx]
    w_act = art_fit.weights[active_fit_idx]

    proc_fit = prep_fit.transform(fit_panel)
    proc_es = prep_fit.transform(
        es_panel,
        init_last_price=fit_panel.unit_price[:, -1],
        init_last_cost=fit_panel.unit_cost[:, -1],
    )
    proc_all_fold = ProcessedPanel(
        dates=np.concatenate([proc_fit.dates, proc_es.dates]),
        skus=proc_fit.skus,
        y=np.concatenate([proc_fit.y, proc_es.y], axis=1),
        profit=np.concatenate([proc_fit.profit, proc_es.profit], axis=1),
        unit_price=np.concatenate([proc_fit.unit_price, proc_es.unit_price], axis=1),
        unit_cost=np.concatenate([proc_fit.unit_cost, proc_es.unit_cost], axis=1),
        margin_pct=np.concatenate([proc_fit.margin_pct, proc_es.margin_pct], axis=1),
        price_quartile_edges=prep_fit.price_quartile_edges_,
    )
    del proc_fit, proc_es, fit_panel, es_panel
    gc.collect()

    origin_hist, origin_dow_means = extract_origin_history_and_dow(proc_all_fold, history_keep=history_keep)
    for mname in ml_names:
        saved_preds[mname] = np.zeros((n_skus_total, 56), dtype=np.float32)
    best_iters_fold: dict[str, dict[str, Any]] = {blk: {} for blk in blocks_cfg}
    imp_fold: dict[str, list[dict[str, float]]] = {"lgb_tweedie_11": [], "xgb_tweedie_115": []}

    for blk_name, bcfg in blocks_cfg.items():
        d0, d1 = int(bcfg["day_slice"][0]), int(bcfg["day_slice"][1])
        leads = [int(h) for h in bcfg["leads"]]
        stride = int(bcfg["stride"])
        es_s0, es_s1 = int(bcfg["es_slice"][0]), int(bcfg["es_slice"][1])
        n_h_es = es_s1 - es_s0
        fit_start = max(max(leads), es_split_idx - train_window)

        t_blk = time.perf_counter()
        X_fit, y_fit, sku_fit = build_direct_training_matrix(
            proc_all_fold, fit_start, es_split_idx, leads, stride, active_fit_mask, sku_chunk_size=1024
        )
        sw_fit = rw_fit_all[sku_fit]
        anc_fit = compute_causal_anchor(X_fit)
        X_es, y_es, sku_es = build_direct_eval_from_origin(
            proc_all_fold, es_split_idx, n_ft, active_fit_mask, sku_chunk_size=1024, es_slice=(es_s0, es_s1)
        )
        sw_es = rw_fit_all[sku_es]
        anc_es = compute_causal_anchor(X_es)
        sku_es_local = sku_global_to_local[sku_es]
        n_fit_r, n_es_r = X_fit.shape[0], X_es.shape[0]
        print(
            f"  [block={blk_name} d{d0+1}-d{d1}] fit={n_fit_r:,}, es={n_es_r:,}, "
            f"feats={X_fit.shape[1]}, build={time.perf_counter()-t_blk:.1f}s"
        )

        # ---- Phase A: XGBoost alone (build -> fit -> importance -> predict -> FREE) ----
        for spec in candidates_cfg:
            if spec["family"] != "xgb":
                continue
            dtrain_xgb = xgb.QuantileDMatrix(X_fit, label=y_fit, weight=sw_fit, max_bin=xgb_max_bin)
            dval_xgb = xgb.QuantileDMatrix(X_es, label=y_es, weight=sw_es, ref=dtrain_xgb, max_bin=xgb_max_bin)

            def _xgb_wrmsse_metric(preds: np.ndarray, dmat: xgb.DMatrix) -> tuple[str, float]:
                return (
                    "m5_wrmsse",
                    fast_wrmsse_on_flat_eval(y_es, preds, sku_es_local, n_act, n_h_es, m5_scale_act, w_act),
                )

            params = dict(cfg["models"]["shared_xgb_params"])
            params["objective"] = spec["objective"]
            params["seed"] = base_seed + int(spec.get("seed_offset", 0))
            if "tweedie_variance_power" in spec:
                params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])

            t0 = time.perf_counter()
            model_x = XGBWrapper(spec["name"], params).fit_dmatrix(
                dtrain_xgb, dval=dval_xgb, custom_metric=_xgb_wrmsse_metric, early_stopping_rounds=es_rounds
            )
            if spec["name"] == "xgb_tweedie_115":
                imp_fold["xgb_tweedie_115"].append(model_x.feature_importance_gain())
            pred_blk = direct_forecast_calendar_block(
                model_x, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_fold.zero_weight_mask, sunday_closed, vn_hol_closed
            )
            saved_preds[spec["name"]][:, d0:d1] = pred_blk
            best_iters_fold[blk_name][spec["name"]] = model_x.best_iteration_
            blk_w = evaluate_calendar_predictions(y_val_cal[:, d0:d1], pred_blk, art_fold)["m5_calendar_wrmsse"]
            print(f"    {spec['name']:26s} blk_WRMSSE={blk_w:.4f} iter={model_x.best_iteration_:4d} ({time.perf_counter()-t0:.1f}s)")
            del dtrain_xgb, dval_xgb, model_x
            gc.collect()

        # ---- Phase B: LightGBM datasets (immediately free raw X_fit / X_es!) ----
        lgb_ds_params = {"max_bin": max_bin, "feature_pre_filter": False}
        dtrain_lgb = lgb.Dataset(X_fit, label=y_fit, weight=sw_fit, params=lgb_ds_params, free_raw_data=True).construct()
        dval_lgb = lgb.Dataset(X_es, label=y_es, weight=sw_es, reference=dtrain_lgb, params=lgb_ds_params, free_raw_data=True).construct()
        del X_fit, X_es, sku_fit, sku_es
        gc.collect()

        def _lgb_wrmsse_feval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
            return (
                "m5_wrmsse",
                fast_wrmsse_on_flat_eval(y_es, preds, sku_es_local, n_act, n_h_es, m5_scale_act, w_act),
                False,
            )

        for spec in candidates_cfg:
            if spec["family"] != "lgb":
                continue
            params = dict(cfg["models"]["shared_lgb_params"])
            params["objective"] = spec["objective"]
            params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
            if "tweedie_variance_power" in spec:
                params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
            if spec.get("extra_trees"):
                params["extra_trees"] = True

            t0 = time.perf_counter()
            model = LGBMWrapper(spec["name"], params).fit_dataset(
                dtrain_lgb, dval=dval_lgb, feval=_lgb_wrmsse_feval, early_stopping_rounds=es_rounds
            )
            if spec["name"] == "lgb_tweedie_11":
                imp_fold["lgb_tweedie_11"].append(model.feature_importance_gain())
            pred_blk = direct_forecast_calendar_block(
                model, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_fold.zero_weight_mask, sunday_closed, vn_hol_closed
            )
            saved_preds[spec["name"]][:, d0:d1] = pred_blk
            best_iters_fold[blk_name][spec["name"]] = model.best_iteration_
            blk_w = evaluate_calendar_predictions(y_val_cal[:, d0:d1], pred_blk, art_fold)["m5_calendar_wrmsse"]
            print(f"    {spec['name']:26s} blk_WRMSSE={blk_w:.4f} iter={model.best_iteration_:4d} ({time.perf_counter()-t0:.1f}s)")
            del model

        # ---- Phase C: Residual L2 around causal anchor (reuses exact same dtrain_lgb!) ----
        for spec in candidates_cfg:
            if spec["family"] != "residual_lgb":
                continue
            dtrain_lgb.set_label(y_fit - anc_fit)
            dval_lgb.set_label(y_es - anc_es)

            def _lgb_res_feval(preds_delta: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
                return (
                    "m5_wrmsse",
                    fast_wrmsse_on_flat_eval(y_es, anc_es + preds_delta, sku_es_local, n_act, n_h_es, m5_scale_act, w_act),
                    False,
                )

            params = dict(cfg["models"]["residual_lgb_params"])
            params["objective"] = spec["objective"]
            params["random_state"] = base_seed + int(spec.get("seed_offset", 0))

            t0 = time.perf_counter()
            model_r = LGBMResidualWrapper(spec["name"], params).fit_dataset(
                dtrain_lgb, dval=dval_lgb, feval=_lgb_res_feval, early_stopping_rounds=es_rounds
            )
            pred_blk = direct_forecast_calendar_block(
                model_r, origin_hist, origin_dow_means, cal_dates, (d0, d1), art_fold.zero_weight_mask, sunday_closed, vn_hol_closed
            )
            saved_preds[spec["name"]][:, d0:d1] = pred_blk
            best_iters_fold[blk_name][spec["name"]] = model_r.best_iteration_
            blk_w = evaluate_calendar_predictions(y_val_cal[:, d0:d1], pred_blk, art_fold)["m5_calendar_wrmsse"]
            print(f"    {spec['name']:26s} blk_WRMSSE={blk_w:.4f} iter={model_r.best_iteration_:4d} ({time.perf_counter()-t0:.1f}s)")
            del model_r

        del dtrain_lgb, dval_lgb, y_fit, y_es, sw_fit, sw_es, anc_fit, anc_es, sku_es_local
        gc.collect()

    print(f"  -- Full 56-day ({int(val_open_mask.sum())} open days) --")
    for name in ml_names:
        m = evaluate_calendar_predictions(y_val_cal, saved_preds[name], art_fold)
        fold_records.append({"fold": fold_name, "model": name, **m})
        print(
            f"  {name:28s} M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
            f"(d1-28={m['m5_wrmsse_d1_28']:.4f}, d29-56={m['m5_wrmsse_d29_56']:.4f})"
        )

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    wall_sec = time.perf_counter() - t_fold

    ckpt_dir = resolve_path(cfg["paths"]["work_dir"]) / "cv_ckpt_v21"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt_dir / f"{fold_name}.npz",
        y_val_cal=y_val_cal.astype(np.float32),
        m5_scale=art_fold.m5_scale.astype(np.float64),
        active_scale=art_fold.active_scale.astype(np.float64),
        weights=art_fold.weights.astype(np.float64),
        zero_weight_mask=art_fold.zero_weight_mask,
        **{f"pred__{k}": v for k, v in saved_preds.items()},
    )
    meta = {
        "fold": fold_name,
        "records": fold_records,
        "best_iters": best_iters_fold,
        "feature_importance": imp_fold,
        "peak_rss_mb": round(peak_rss_mb, 1),
        "wall_sec": round(wall_sec, 1),
    }
    (ckpt_dir / f"{fold_name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  [ckpt saved] {fold_name} wall={wall_sec:.1f}s, peak_rss={peak_rss_mb:.1f} MB")


def aggregate_and_freeze(cfg: dict[str, Any], total_wall_sec: float) -> None:
    ckpt_dir = resolve_path(cfg["paths"]["work_dir"]) / "cv_ckpt_v21"
    tables_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "tables"
    fig_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    blocks_cfg: dict[str, dict[str, Any]] = cfg["pipeline"]["blocks"]
    candidates_cfg: list[dict[str, Any]] = cfg["models"]["candidates"]
    ml_names = [c["name"] for c in candidates_cfg]
    anchor_names = ["baseline_moving_avg_28", "baseline_ewma_015"]
    all_oof_names = ml_names + anchor_names

    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in all_oof_names}
    fold_records: list[dict[str, Any]] = []
    fold_truths: list[np.ndarray] = []
    fold_artifacts: list[WrmsseArtifacts] = []
    fold_names: list[str] = []
    best_iters_by_block: dict[str, dict[str, list[Any]]] = {blk: {m: [] for m in ml_names} for blk in blocks_cfg}
    lgb_imps: list[dict[str, float]] = []
    xgb_imps: list[dict[str, float]] = []
    max_rss_mb = 0.0

    for fold in cfg["split"]["dev_cv_folds"]:
        fname = str(fold["name"])
        fold_names.append(fname)
        meta = json.loads((ckpt_dir / f"{fname}.json").read_text(encoding="utf-8"))
        fold_records.extend(meta["records"])
        max_rss_mb = max(max_rss_mb, float(meta["peak_rss_mb"]))
        for blk in blocks_cfg:
            for m in ml_names:
                best_iters_by_block[blk][m].append(meta["best_iters"][blk][m])
        lgb_imps.extend(meta.get("feature_importance", {}).get("lgb_tweedie_11", []))
        xgb_imps.extend(meta.get("feature_importance", {}).get("xgb_tweedie_115", []))

        with np.load(ckpt_dir / f"{fname}.npz", allow_pickle=False) as z:
            fold_truths.append(z["y_val_cal"].astype(np.float64))
            zeros = np.zeros_like(z["m5_scale"], dtype=np.float32)
            fold_artifacts.append(
                WrmsseArtifacts(
                    m5_scale=z["m5_scale"].astype(np.float64),
                    active_scale=z["active_scale"].astype(np.float64),
                    weights=z["weights"].astype(np.float64),
                    zero_weight_mask=z["zero_weight_mask"].astype(bool),
                    row_weight=zeros,
                    row_weight_sqrt=zeros,
                )
            )
            for name in all_oof_names:
                oof_preds[name].append(z[f"pred__{name}"].astype(np.float64))

    # Aggregate DEV Top-20 Feature Importance (LightGBM + XGBoost normalized gain)
    imp_rows = []
    for f in DIRECT_FEATURE_NAMES:
        lgb_v = float(np.mean([d.get(f, 0.0) for d in lgb_imps])) if lgb_imps else 0.0
        xgb_v = float(np.mean([d.get(f, 0.0) for d in xgb_imps])) if xgb_imps else 0.0
        imp_rows.append(
            {
                "feature": f,
                "lgb_tweedie_11_gain": lgb_v,
                "xgb_tweedie_115_gain": xgb_v,
                "mean_gain": 0.5 * (lgb_v + xgb_v),
            }
        )
    df_imp = pd.DataFrame(imp_rows).sort_values("mean_gain", ascending=False).reset_index(drop=True)
    df_imp.to_csv(tables_dir / "feature_importance_dev.csv", index=False)
    plot_feature_importance(df_imp, fig_dir / "feature_importance.png")

    w_ml_short = optimize_block_slsqp(ml_names, oof_preds, fold_truths, fold_artifacts, (0, 28))
    w_ml_long = optimize_block_slsqp(ml_names, oof_preds, fold_truths, fold_artifacts, (28, 56))
    w_anc_short = optimize_block_slsqp(all_oof_names, oof_preds, fold_truths, fold_artifacts, (0, 28))
    w_anc_long = optimize_block_slsqp(all_oof_names, oof_preds, fold_truths, fold_artifacts, (28, 56))

    ens_specs = [
        ("ensemble_slsqp_2block_ml", ml_names, w_ml_short, w_ml_long),
        ("ensemble_slsqp_2block_anchors", all_oof_names, w_anc_short, w_anc_long),
    ]
    print("\n[DEV v2.1 2-Block Blend Weights]")
    for ename, cnames, ws, wl in ens_specs:
        print(f"  {ename} SHORT:", {n: round(float(w), 4) for n, w in zip(cnames, ws) if w > 0})
        print(f"  {ename} LONG :", {n: round(float(w), 4) for n, w in zip(cnames, wl) if w > 0})
        for f_idx, fname in enumerate(fold_names):
            yt = fold_truths[f_idx]
            blend = np.zeros_like(yt, dtype=np.float64)
            for n, w in zip(cnames, ws):
                blend[:, :28] += float(w) * oof_preds[n][f_idx][:, :28]
            for n, w in zip(cnames, wl):
                blend[:, 28:56] += float(w) * oof_preds[n][f_idx][:, 28:56]
            m = evaluate_calendar_predictions(yt, blend, fold_artifacts[f_idx])
            fold_records.append({"fold": fname, "model": ename, **m})
            print(
                f"  {ename:30s} [{fname}] M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
                f"(d1-28={m['m5_wrmsse_d1_28']:.4f}, d29-56={m['m5_wrmsse_d29_56']:.4f})"
            )

    df_folds = pd.DataFrame(fold_records)
    df_folds.to_csv(tables_dir / "cv_fold_details.csv", index=False)

    df_summary = (
        df_folds.groupby("model", as_index=False)
        .agg(
            mean_m5_calendar_wrmsse=("m5_calendar_wrmsse", "mean"),
            std_m5_calendar_wrmsse=("m5_calendar_wrmsse", "std"),
            mean_m5_wrmsse_d1_28=("m5_wrmsse_d1_28", "mean"),
            mean_m5_wrmsse_d29_56=("m5_wrmsse_d29_56", "mean"),
            mean_active_scale_wrmsse=("active_scale_calendar_wrmsse", "mean"),
            mean_calendar_rmse=("calendar_rmse", "mean"),
            mean_calendar_mae=("calendar_mae", "mean"),
        )
        .sort_values("mean_m5_calendar_wrmsse", ascending=True)
        .reset_index(drop=True)
    )
    f23 = (
        df_folds[df_folds["fold"].isin(["fold2", "fold3"])]
        .groupby("model", as_index=False)["m5_calendar_wrmsse"]
        .mean()
        .rename(columns={"m5_calendar_wrmsse": "mean_f23_m5_wrmsse"})
    )
    df_summary = df_summary.merge(f23, on="model", how="left")
    df_summary.to_csv(tables_dir / "cv_model_comparison.csv", index=False)
    plot_cv_comparison(df_summary, fig_dir / "dev_cv_comparison.png")

    champion_row = df_summary.iloc[0]
    champion_name = str(champion_row["model"])
    if champion_name == "ensemble_slsqp_2block_anchors":
        bw_short = {n: float(w) for n, w in zip(all_oof_names, w_anc_short) if w > 0}
        bw_long = {n: float(w) for n, w in zip(all_oof_names, w_anc_long) if w > 0}
    elif champion_name == "ensemble_slsqp_2block_ml":
        bw_short = {n: float(w) for n, w in zip(ml_names, w_ml_short) if w > 0}
        bw_long = {n: float(w) for n, w in zip(ml_names, w_ml_long) if w > 0}
    else:
        bw_short = {champion_name: 1.0}
        bw_long = {champion_name: 1.0}

    frozen_iters: dict[str, dict[str, int]] = {}
    for blk in blocks_cfg:
        frozen_iters[blk] = {
            m: max(1, int(round(float(np.mean(best_iters_by_block[blk][m]))))) for m in ml_names
        }

    lo_q, hi_q = cfg["pipeline"]["outlier_quantiles"]
    protocol: dict[str, Any] = {
        "protocol_version": "2.1",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(cfg["pipeline"]["seed"]),
        "forecast_strategy": str(cfg["pipeline"]["forecast_strategy"]),
        "split": {
            "dev_end": cfg["split"]["dev_end"],
            "purge_days": int(cfg["split"]["purge_days"]),
            "test_start": cfg["split"]["test_start"],
            "test_end": cfg["split"]["test_end"],
            "horizon_days": int(cfg["split"]["horizon_days"]),
            "cv_blocks": cfg["split"]["dev_cv_folds"],
        },
        "feature_columns": list(DIRECT_FEATURE_NAMES),
        "forbidden_feature_columns": sorted(FORBIDDEN_COLUMNS),
        "sunday_closed_rule": bool(cfg["pipeline"]["sunday_closed_rule"]),
        "vn_holiday_closed_rule": bool(cfg["pipeline"]["vn_holiday_closed_rule"]),
        "sample_weight_mode": str(cfg["pipeline"]["sample_weight_mode"]),
        "train_window_business_days": int(cfg["pipeline"]["train_window_business_days"]),
        "history_keep": int(cfg["pipeline"]["history_keep"]),
        "ewma_anchor_alpha": float(cfg["pipeline"]["ewma_anchor_alpha"]),
        "outlier_quantiles": [float(lo_q), float(hi_q)],
        "blocks": blocks_cfg,
        "candidate_models": candidates_cfg,
        "shared_lgb_params": cfg["models"]["shared_lgb_params"],
        "residual_lgb_params": cfg["models"]["residual_lgb_params"],
        "shared_xgb_params": cfg["models"]["shared_xgb_params"],
        "best_iterations_by_block": frozen_iters,
        "champion_model": champion_name,
        "champion_selection_metric": "DEV 3-fold mean 56-day M5 Calendar WRMSSE (v2.1 2-block direct)",
        "blend_weights_short": bw_short,
        "blend_weights_long": bw_long,
        "dev_cv_summary": {
            "champion_3fold_mean_m5_wrmsse": float(champion_row["mean_m5_calendar_wrmsse"]),
            "champion_f23_mean_m5_wrmsse": float(champion_row["mean_f23_m5_wrmsse"]),
            "champion_d1_28_wrmsse": float(champion_row["mean_m5_wrmsse_d1_28"]),
            "champion_d29_56_wrmsse": float(champion_row["mean_m5_wrmsse_d29_56"]),
            "best_baseline_name": str(
                df_summary[df_summary["model"].str.startswith("baseline_")].iloc[0]["model"]
            ),
            "best_baseline_3fold_mean_m5_wrmsse": float(
                df_summary[df_summary["model"].str.startswith("baseline_")].iloc[0]["mean_m5_calendar_wrmsse"]
            ),
            "v2_champion_3fold_m5_wrmsse": 0.501837,
            "v1_comparable_champion_f23_m5_wrmsse": 0.508144,
        },
        "runtime": {
            "wall_sec": round(total_wall_sec, 1),
            "max_fold_peak_rss_mb": round(max_rss_mb, 1),
        },
    }
    protocol["protocol_sha256"] = canonical_sha256(protocol)

    proto_path = resolve_path(cfg["paths"]["frozen_protocol"])
    proto_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print("\n=== DEV v2.1 3-Fold CV Summary ===")
    print(df_summary.to_string(index=False))
    print(f"\n[Freeze v2.1] Saved {proto_path} (sha256={protocol['protocol_sha256'][:16]}...)")
    print(f"[Runtime] wall={total_wall_sec:.1f}s, max_fold_peak_rss={max_rss_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-fold", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    if args.single_fold is not None:
        run_single_fold(args.single_fold, cfg)
        return

    t0 = time.perf_counter()
    ckpt_dir = resolve_path(cfg["paths"]["work_dir"]) / "cv_ckpt_v21"
    for fold in cfg["split"]["dev_cv_folds"]:
        fname = str(fold["name"])
        if not args.force and (ckpt_dir / f"{fname}.npz").exists() and (ckpt_dir / f"{fname}.json").exists():
            print(f"[Skip] Using existing checkpoint for {fname}")
            continue
        subprocess.run(
            [sys.executable, "-u", "-m", "src.dev_pipeline", "--single-fold", fname],
            check=True,
        )
    aggregate_and_freeze(cfg, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
