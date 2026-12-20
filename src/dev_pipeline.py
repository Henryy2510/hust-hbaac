"""Phase 3: DEV-only rolling CV, direct-OOF blend optimization, and protocol freeze.

IRON LAW: This entrypoint MUST ONLY read `work/dev_panel.npz` and MUST hard-assert
max_date <= dev_end. It contains zero code paths touching the locked holdout split.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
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
from scipy.optimize import minimize

from src.config import FORBIDDEN_COLUMNS, load_config, resolve_path
from src.data import build_calendar_target_matrix, load_dev_panel
from src.features import (
    DIRECT_FEATURE_NAMES,
    build_direct_eval_from_origin,
    build_direct_training_matrix,
    extract_origin_history_features,
)
from src.metrics import WrmsseArtifacts, build_wrmsse_artifacts, evaluate_calendar_predictions
from src.models import (
    build_candidate_models,
    direct_forecast_calendar,
    forecast_croston_sba,
    forecast_moving_avg_28,
    forecast_seasonal_naive_7,
)
from src.preprocess import CausalPricePreprocessor, ProcessedPanel


def canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def optimize_direct_oof_blend(
    model_names: list[str],
    oof_preds: dict[str, list[np.ndarray]],
    fold_truths: list[np.ndarray],
    fold_artifacts: list[WrmsseArtifacts],
) -> tuple[np.ndarray, float]:
    """Optimize non-negative simplex weights minimizing mean M5 Calendar WRMSSE on direct OOF.

    Direct multi-horizon ensembles are strictly linear, so the optimized OOF WRMSSE equals
    the true ensemble WRMSSE with zero teacher-forcing or coupling discrepancy.
    """
    n_models = len(model_names)
    n_folds = len(fold_truths)

    def obj(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, None)
        s = w.sum()
        w = w / s if s > 0 else np.full(n_models, 1.0 / n_models)
        losses = []
        for f in range(n_folds):
            blend = np.zeros_like(fold_truths[f], dtype=np.float64)
            for name, weight in zip(model_names, w):
                blend += float(weight) * oof_preds[name][f]
            art = fold_artifacts[f]
            mse = np.mean((fold_truths[f] - np.clip(blend, 0.0, None)) ** 2, axis=1)
            rmsse = np.sqrt(np.clip(mse / art.m5_scale, 0.0, None))
            losses.append(float(np.sum(rmsse * art.weights)))
        return float(np.mean(losses))

    x0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    res = minimize(
        obj,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},),
        options={"maxiter": 200, "ftol": 1e-8},
    )
    w_opt = np.clip(res.x if res.success else x0, 0.0, None)
    # Prune numerical noise weights < 0.02 so tiny spurious weights are never frozen.
    w_opt = np.where(w_opt < 0.02, 0.0, w_opt)
    w_opt = w_opt / w_opt.sum() if w_opt.sum() > 0 else x0
    return w_opt, obj(w_opt)


def plot_cv_comparison(df_summary: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    dfp = df_summary.sort_values("mean_m5_calendar_wrmsse", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    colors = [
        "#2ca02c" if "ensemble" in m else ("#1f77b4" if m.startswith("direct_") else "#7f7f7f")
        for m in dfp["model"]
    ]
    bars = ax.barh(dfp["model"], dfp["mean_m5_calendar_wrmsse"], color=colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean 56-Day Direct Calendar M5-WRMSSE (lower is better)")
    ax.set_title("DEV Rolling CV (2 x 56-Day Calendar Folds) — Direct Multi-Horizon, Zero Recursion")
    max_v = float(dfp["mean_m5_calendar_wrmsse"].max())
    for b, v in zip(bars, dfp["mean_m5_calendar_wrmsse"]):
        ax.text(v + max_v * 0.01, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max_v * 1.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    cfg = load_config()
    panel_dev = load_dev_panel(cfg)  # hard-asserts max_date <= dev_end
    dev_end = np.datetime64(cfg["split"]["dev_end"], "D")
    assert panel_dev.dates.max() <= dev_end

    tables_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "tables"
    fig_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    es_days = int(cfg["pipeline"]["early_stop_business_days"])
    train_window = int(cfg["pipeline"]["train_window_business_days"])
    direct_leads = [int(h) for h in cfg["pipeline"]["direct_train_leads"]]
    direct_stride = int(cfg["pipeline"]["direct_train_stride"])
    history_keep = int(cfg["pipeline"]["history_keep"])
    es_rounds = int(cfg["pipeline"]["early_stopping_rounds"])
    sunday_closed = bool(cfg["pipeline"]["sunday_closed_rule"])
    croston_alpha = float(cfg["pipeline"]["croston_alpha"])
    lo_q, hi_q = cfg["pipeline"]["outlier_quantiles"]
    model_names = [spec["name"] for spec in cfg["models"]["candidates"]]

    fold_records: list[dict[str, Any]] = []
    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    fold_truths: list[np.ndarray] = []
    fold_artifacts: list[WrmsseArtifacts] = []
    fold_best_iters: dict[str, list[int]] = {m: [] for m in model_names}

    for fold in cfg["split"]["dev_cv_folds"]:
        fname = fold["name"]
        val_start = np.datetime64(fold["val_start"], "D")
        val_end = np.datetime64(fold["val_end"], "D")
        assert val_end <= dev_end, f"Fold {fname} extends past dev_end"

        print(f"\n=== [DEV CV {fname}] val={val_start}..{val_end} ===")
        train_mask = panel_dev.dates < val_start
        fold_train = panel_dev.mask_dates(train_mask)
        cal_dates, y_val_cal, val_open_mask = build_calendar_target_matrix(panel_dev, val_start, val_end)
        assert cal_dates.shape[0] == int(cfg["split"]["horizon_days"])

        art_fold = build_wrmsse_artifacts(fold_train)
        fold_truths.append(y_val_cal.astype(np.float64))
        fold_artifacts.append(art_fold)

        # ---- Baselines ----
        for bname, bpred in [
            (
                "baseline_seasonal_naive_7",
                forecast_seasonal_naive_7(fold_train.y, cal_dates, art_fold.zero_weight_mask, sunday_closed),
            ),
            (
                "baseline_moving_avg_28",
                forecast_moving_avg_28(fold_train.y, cal_dates, art_fold.zero_weight_mask, sunday_closed),
            ),
            (
                "baseline_croston_sba",
                forecast_croston_sba(fold_train.y, cal_dates, art_fold.zero_weight_mask, croston_alpha, sunday_closed),
            ),
        ]:
            m = evaluate_calendar_predictions(y_val_cal, bpred, art_fold)
            fold_records.append({"fold": fname, "model": bname, "best_iteration": 0, **m})
            print(
                f"  {bname:28s} M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
                f"(d1-28={m['m5_wrmsse_d1_28']:.4f}, d29-56={m['m5_wrmsse_d29_56']:.4f})"
            )

        # ---- Strict inner fit / early-stopping split inside fold_train ----
        n_ft = fold_train.n_dates
        es_split_idx = n_ft - es_days
        fit_panel = fold_train.slice_dates(0, es_split_idx)
        es_panel = fold_train.slice_dates(es_split_idx, n_ft)

        # Fit price preprocessor & row weights ONLY on fit_panel (zero ES leakage!)
        prep_fit = CausalPricePreprocessor(low_q=lo_q, high_q=hi_q).fit(fit_panel)
        art_fit = build_wrmsse_artifacts(fit_panel)
        active_fit_mask = ~art_fit.zero_weight_mask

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
        )
        del proc_fit, proc_es

        fit_start = max(max(direct_leads), es_split_idx - train_window)
        t_build = time.perf_counter()
        X_fit, y_fit, sku_fit = build_direct_training_matrix(
            proc_all_fold,
            fit_start,
            es_split_idx,
            leads=direct_leads,
            stride=direct_stride,
            active_sku_mask=active_fit_mask,
            sku_chunk_size=1024,
        )
        sw_fit = art_fit.row_weight[sku_fit]
        n_fit_rows, n_feat = X_fit.shape

        X_es, y_es, sku_es = build_direct_eval_from_origin(
            proc_all_fold,
            es_split_idx,
            n_ft,
            active_sku_mask=active_fit_mask,
            sku_chunk_size=1024,
        )
        sw_es = art_fit.row_weight[sku_es]
        n_es_rows = X_es.shape[0]
        print(
            f"  fit rows={n_fit_rows:,}, es rows={n_es_rows:,}, features={n_feat}, "
            f"open_val_days={int(val_open_mask.sum())}, matrix_sec={time.perf_counter() - t_build:.1f}s"
        )

        # Compact pre-binned Datasets; immediately free raw float32 arrays
        dtrain = lgb.Dataset(X_fit, label=y_fit, weight=sw_fit, free_raw_data=True).construct()
        dval = lgb.Dataset(X_es, label=y_es, weight=sw_es, reference=dtrain, free_raw_data=True).construct()
        del X_fit, X_es, sku_fit, sku_es
        gc.collect()

        origin_hist = extract_origin_history_features(proc_all_fold, history_keep=history_keep)

        trained: dict[str, Any] = {}
        for wrapper in build_candidate_models(cfg):
            t0 = time.perf_counter()
            wrapper.fit_dataset(dtrain, dval=dval, early_stopping_rounds=es_rounds)
            dt_fit = time.perf_counter() - t0
            trained[wrapper.name] = wrapper
            fold_best_iters[wrapper.name].append(wrapper.best_iteration_)

            t0 = time.perf_counter()
            pred_cal = direct_forecast_calendar(
                trained,
                [wrapper.name],
                np.array([1.0]),
                origin_hist,
                cal_dates,
                art_fold.zero_weight_mask,
                sunday_closed=sunday_closed,
            )
            dt_pred = time.perf_counter() - t0
            oof_preds[wrapper.name].append(pred_cal.astype(np.float64))

            m = evaluate_calendar_predictions(y_val_cal, pred_cal, art_fold)
            fold_records.append({"fold": fname, "model": wrapper.name, "best_iteration": wrapper.best_iteration_, **m})
            print(
                f"  {wrapper.name:28s} M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
                f"(d1-28={m['m5_wrmsse_d1_28']:.4f}, d29-56={m['m5_wrmsse_d29_56']:.4f}) "
                f"iter={wrapper.best_iteration_:4d} fit={dt_fit:.1f}s pred={dt_pred:.1f}s"
            )

        del trained, dtrain, dval, y_fit, y_es, sw_fit, sw_es, proc_all_fold, fit_panel, es_panel, fold_train, origin_hist
        gc.collect()

    # ---- Optimize SLSQP blend weights on Direct OOF predictions (exact linear ensemble) ----
    w_opt, _ = optimize_direct_oof_blend(model_names, oof_preds, fold_truths, fold_artifacts)
    w_eq = np.full(len(model_names), 1.0 / len(model_names), dtype=np.float64)
    print("\n[DEV Blend] Direct-OOF SLSQP weights:", dict(zip(model_names, [round(float(x), 4) for x in w_opt])))

    for ens_name, w_vec in [("ensemble_slsqp_direct", w_opt), ("ensemble_equal_direct", w_eq)]:
        for f_idx, fold in enumerate(cfg["split"]["dev_cv_folds"]):
            blend = np.zeros_like(fold_truths[f_idx], dtype=np.float64)
            for name, weight in zip(model_names, w_vec):
                blend += float(weight) * oof_preds[name][f_idx]
            m = evaluate_calendar_predictions(fold_truths[f_idx], blend, fold_artifacts[f_idx])
            fold_records.append({"fold": fold["name"], "model": ens_name, "best_iteration": 0, **m})
            print(
                f"  {ens_name:28s} [{fold['name']}] M5-WRMSSE={m['m5_calendar_wrmsse']:.4f} "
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
    df_summary.to_csv(tables_dir / "cv_model_comparison.csv", index=False)
    plot_cv_comparison(df_summary, fig_dir / "dev_cv_comparison.png")

    champion_row = df_summary.iloc[0]
    champion_name = str(champion_row["model"])
    if champion_name == "ensemble_slsqp_direct":
        frozen_weights = {n: float(w) for n, w in zip(model_names, w_opt)}
    elif champion_name == "ensemble_equal_direct":
        frozen_weights = {n: float(w) for n, w in zip(model_names, w_eq)}
    else:
        frozen_weights = {n: (1.0 if n == champion_name else 0.0) for n in model_names}

    best_iters_frozen = {m: max(1, int(round(float(np.mean(fold_best_iters[m]))))) for m in model_names}
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_sec = time.perf_counter() - t_start

    protocol: dict[str, Any] = {
        "protocol_version": "1.0",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(cfg["pipeline"]["seed"]),
        "forecast_strategy": "direct_multi_horizon",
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
        "sunday_closed_rule": sunday_closed,
        "train_window_business_days": train_window,
        "direct_train_leads": direct_leads,
        "direct_train_stride": direct_stride,
        "history_keep": history_keep,
        "outlier_quantiles": [float(lo_q), float(hi_q)],
        "candidate_models": model_names,
        "shared_lgb_params": cfg["models"]["shared_lgb_params"],
        "best_iterations": best_iters_frozen,
        "champion_model": champion_name,
        "champion_selection_metric": "DEV mean 56-day Direct Multi-Horizon M5 Calendar WRMSSE",
        "blend_weights": frozen_weights,
        "dev_cv_summary": {
            "champion_mean_m5_wrmsse": float(champion_row["mean_m5_calendar_wrmsse"]),
            "champion_d1_28_wrmsse": float(champion_row["mean_m5_wrmsse_d1_28"]),
            "champion_d29_56_wrmsse": float(champion_row["mean_m5_wrmsse_d29_56"]),
            "best_baseline_name": str(
                df_summary[df_summary["model"].str.startswith("baseline_")].iloc[0]["model"]
            ),
            "best_baseline_mean_m5_wrmsse": float(
                df_summary[df_summary["model"].str.startswith("baseline_")].iloc[0]["mean_m5_calendar_wrmsse"]
            ),
        },
        "runtime": {
            "wall_sec": round(total_sec, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
    }
    protocol["protocol_sha256"] = canonical_sha256(protocol)

    proto_path = resolve_path(cfg["paths"]["frozen_protocol"])
    proto_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print("\n=== DEV CV Summary ===")
    print(df_summary.to_string(index=False))
    print(f"\n[Freeze] Saved {proto_path} (sha256={protocol['protocol_sha256'][:16]}...)")
    print(f"[Runtime] wall={total_sec:.1f}s, peak_rss={peak_rss_mb:.1f} MB")


if __name__ == "__main__":
    main()
