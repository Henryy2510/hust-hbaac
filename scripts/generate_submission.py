"""Generate final Kaggle-format 56-day submission by refitting frozen protocol v2.1 on full train.csv."""
from __future__ import annotations

import gc
import hashlib
import json
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import load_config, resolve_path
from src.data import aggregate_daily_dense, load_raw_transactions
from src.features import build_direct_training_matrix, extract_origin_history_and_dow
from src.metrics import build_wrmsse_artifacts, parse_submission_id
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
from src.preprocess import CausalPricePreprocessor


def canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def main() -> None:
    cfg = load_config()
    proto_path = resolve_path(cfg["paths"]["frozen_protocol"])
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_sha256") != canonical_sha256(protocol):
        raise SystemExit("frozen_protocol.json SHA-256 verification failed!")

    sub_path = resolve_path(cfg["paths"]["sample_submission"])
    raw_path = resolve_path(cfg["paths"]["raw_train"])
    out_path = resolve_path("outputs_dev/submission_v21.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(sub_path)
    sub_skus = sorted({parse_submission_id(rid)[0] for rid in sample["id"].astype(str)})
    df_raw = load_raw_transactions(raw_path)
    all_skus = np.array(sorted(set(df_raw["ItemCode"].astype(str).unique()) | set(sub_skus)), dtype=str)
    full_panel, _ = aggregate_daily_dense(df_raw, skus=all_skus)
    del df_raw
    gc.collect()

    horizon = int(protocol["split"]["horizon_days"])
    last_date = pd.Timestamp(full_panel.dates.max())
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D").to_numpy(dtype="datetime64[D]")

    art_full = build_wrmsse_artifacts(full_panel)
    rw_all = art_full.row_weight_sqrt if protocol["sample_weight_mode"] == "inv_sqrt_scale" else art_full.row_weight
    active_mask = ~art_full.zero_weight_mask

    lo_q, hi_q = protocol["outlier_quantiles"]
    proc_full = CausalPricePreprocessor(low_q=lo_q, high_q=hi_q).fit(full_panel).transform(full_panel)
    origin_hist, origin_dow_means = extract_origin_history_and_dow(proc_full, history_keep=int(protocol["history_keep"]))

    sunday_closed = bool(protocol["sunday_closed_rule"])
    vn_hol_closed = bool(protocol["vn_holiday_closed_rule"])
    train_window = int(protocol["train_window_business_days"])
    ewma_alpha = float(protocol["ewma_anchor_alpha"])
    croston_alpha = float(cfg["pipeline"]["croston_alpha"])
    base_seed = int(protocol["seed"])
    candidates_map = {c["name"]: c for c in protocol["candidate_models"]}
    iters_map = protocol["best_iterations_by_block"]
    max_bin = int(protocol["shared_lgb_params"].get("max_bin", 127))
    xgb_max_bin = int(protocol["shared_xgb_params"].get("max_bin", 63))

    anchors = {
        "baseline_moving_avg_28": forecast_moving_avg_28(full_panel.y, future_dates, art_full.zero_weight_mask, sunday_closed, vn_hol_closed),
        "baseline_ewma_015": forecast_ewma(full_panel.y, future_dates, art_full.zero_weight_mask, ewma_alpha, sunday_closed, vn_hol_closed),
        "baseline_croston_sba": forecast_croston_sba(full_panel.y, future_dates, art_full.zero_weight_mask, croston_alpha, sunday_closed, vn_hol_closed),
        "baseline_seasonal_naive_7": forecast_seasonal_naive_7(full_panel.y, future_dates, art_full.zero_weight_mask, sunday_closed, vn_hol_closed),
    }

    bw_by_blk = {"short": protocol["blend_weights_short"], "long": protocol["blend_weights_long"]}
    pred_56 = np.zeros((full_panel.n_skus, horizon), dtype=np.float64)

    for blk_name, bcfg in protocol["blocks"].items():
        d0, d1 = int(bcfg["day_slice"][0]), int(bcfg["day_slice"][1])
        weights_blk = {k: float(v) for k, v in bw_by_blk[blk_name].items() if float(v) > 0}
        for n, w in weights_blk.items():
            if n in anchors:
                pred_56[:, d0:d1] += w * anchors[n][:, d0:d1]
        ml_needed = [n for n in weights_blk if n in candidates_map]
        if not ml_needed:
            continue

        leads = [int(h) for h in bcfg["leads"]]
        fit_start = max(max(leads), proc_full.n_dates - train_window)
        X_full, y_full, sku_full = build_direct_training_matrix(
            proc_full, fit_start, proc_full.n_dates, leads, int(bcfg["stride"]), active_mask, sku_chunk_size=1024
        )
        sw_full = rw_all[sku_full]
        need_xgb = any(candidates_map[n]["family"] == "xgb" for n in ml_needed)
        need_lgb = any(candidates_map[n]["family"] in ("lgb", "residual_lgb") for n in ml_needed)
        anc_full = compute_causal_anchor(X_full) if any(candidates_map[n]["family"] == "residual_lgb" for n in ml_needed) else None

        if need_xgb:
            dtrain_xgb = xgb.QuantileDMatrix(X_full, label=y_full, weight=sw_full, max_bin=xgb_max_bin)
            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "xgb":
                    continue
                params = dict(protocol["shared_xgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["seed"] = base_seed + int(spec.get("seed_offset", 0))
                if "tweedie_variance_power" in spec:
                    params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
                m_x = XGBWrapper(name, params).fit_dmatrix(dtrain_xgb)
                pred_56[:, d0:d1] += weights_blk[name] * direct_forecast_calendar_block(
                    m_x, origin_hist, origin_dow_means, future_dates, (d0, d1), art_full.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del m_x
            del dtrain_xgb
            gc.collect()

        if need_lgb:
            dtrain_lgb = lgb.Dataset(
                X_full, label=y_full, weight=sw_full, params={"max_bin": max_bin, "feature_pre_filter": False}, free_raw_data=True
            ).construct()
            del X_full, sku_full
            gc.collect()

            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "lgb":
                    continue
                params = dict(protocol["shared_lgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
                if "tweedie_variance_power" in spec:
                    params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
                if spec.get("extra_trees"):
                    params["extra_trees"] = True
                m_l = LGBMWrapper(name, params).fit_dataset(dtrain_lgb)
                pred_56[:, d0:d1] += weights_blk[name] * direct_forecast_calendar_block(
                    m_l, origin_hist, origin_dow_means, future_dates, (d0, d1), art_full.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del m_l

            for name in ml_needed:
                spec = candidates_map[name]
                if spec["family"] != "residual_lgb":
                    continue
                params = dict(protocol["residual_lgb_params"])
                params["n_estimators"] = int(iters_map[blk_name][name])
                params["objective"] = spec["objective"]
                params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
                dtrain_lgb.set_label(y_full - anc_full)
                m_r = LGBMResidualWrapper(name, params).fit_dataset(dtrain_lgb)
                pred_56[:, d0:d1] += weights_blk[name] * direct_forecast_calendar_block(
                    m_r, origin_hist, origin_dow_means, future_dates, (d0, d1), art_full.zero_weight_mask, sunday_closed, vn_hol_closed
                )
                del m_r
            del dtrain_lgb
            gc.collect()
        else:
            del X_full, sku_full
            gc.collect()
        del y_full, sw_full, anc_full
        gc.collect()

    pred_56 = np.clip(pred_56.astype(np.float32), 0.0, None)
    sku_to_row = {sku: i for i, sku in enumerate(full_panel.skus.tolist())}
    fcols = [f"F{i}" for i in range(1, 29)]
    rows = []
    for rid in sample["id"].astype(str):
        sku, part = parse_submission_id(rid)
        r_idx = sku_to_row[sku]
        vals = pred_56[r_idx, :28] if part == "validation" else pred_56[r_idx, 28:56]
        rows.append([rid] + [float(max(0.0, v)) for v in vals])

    sub = pd.DataFrame(rows, columns=["id"] + fcols)
    assert sub.shape == sample.shape
    assert sub["id"].is_unique and set(sub["id"]) == set(sample["id"])
    arr = sub[fcols].to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all() and (arr >= 0.0).all()
    assert float(np.quantile(arr, 0.99)) > 1e-3, "Submission collapsed near zero!"
    sub.to_csv(out_path, index=False)

    print(f"[Submission] Saved {out_path} ({sub.shape[0]}x{sub.shape[1]})")
    print(
        f"[Diagnostics] forecast_window={str(future_dates[0])}..{str(future_dates[-1])} "
        f"q50={np.quantile(arr, 0.5):.4f} q90={np.quantile(arr, 0.9):.4f} q99={np.quantile(arr, 0.99):.4f} "
        f"total_units={arr.sum():,.1f}"
    )


if __name__ == "__main__":
    main()
