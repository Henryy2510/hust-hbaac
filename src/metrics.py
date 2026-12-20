"""WRMSSE metric computation (M5 calendar primary, active-scale secondary, fast feval) and safe ID parsing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data import PanelData


@dataclass
class WrmsseArtifacts:
    m5_scale: np.ndarray  # float64, shape (S,)
    active_scale: np.ndarray  # float64, shape (S,)
    weights: np.ndarray  # float64, shape (S,)
    zero_weight_mask: np.ndarray  # bool, shape (S,)
    row_weight: np.ndarray  # float32, shape (S,), w / scale normalized mean=1 on active SKUs
    row_weight_sqrt: np.ndarray  # float32, shape (S,), w / sqrt(scale) normalized mean=1 on active SKUs


def _compute_m5_calendar_scale(dates: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact M5 naive 1-step MSE denominator on full calendar grid from first active sale day."""
    n_skus, n_dates = y.shape
    if n_dates <= 1:
        return np.ones(n_skus, dtype=np.float64)

    cal_idx = (dates.astype("datetime64[D]") - dates[0].astype("datetime64[D]")).astype(np.int64)
    cal_end = int(cal_idx[-1])
    gaps = np.diff(cal_idx)

    scale = np.ones(n_skus, dtype=np.float64)
    y64 = y.astype(np.float64)

    pos = y64 > 0.0
    has_pos = pos.any(axis=1)
    first_pos = np.argmax(pos, axis=1)

    for s in np.flatnonzero(has_pos):
        fp = int(first_pos[s])
        if fp >= n_dates - 1:
            scale[s] = 1.0
            continue
        n_cal_diffs = cal_end - int(cal_idx[fp])
        if n_cal_diffs <= 0:
            scale[s] = 1.0
            continue
        ys = y64[s, fp:]
        gs = gaps[fp:]
        y_prev = ys[:-1]
        y_next = ys[1:]
        sq = np.where(gs == 1, (y_next - y_prev) ** 2, y_prev ** 2 + y_next ** 2)
        val = float(sq.sum() / n_cal_diffs)
        scale[s] = val if np.isfinite(val) and val > 0.0 else 1.0

    return scale


def _compute_active_scale(y: np.ndarray) -> np.ndarray:
    """Legacy v6-comparable scale computed over positive-sale days only."""
    n_skus = y.shape[0]
    scale = np.ones(n_skus, dtype=np.float64)
    y64 = y.astype(np.float64)
    for s in range(n_skus):
        active = y64[s, y64[s] > 0.0]
        if active.size > 1:
            d = np.diff(active)
            val = float(np.mean(d ** 2))
            scale[s] = val if np.isfinite(val) and val > 0.0 else 1.0
        else:
            scale[s] = 1.0
    return scale


def _normalize_row_weights(raw_rw: np.ndarray) -> np.ndarray:
    rw = np.where(np.isfinite(raw_rw), raw_rw, 0.0)
    active = rw > 0.0
    if active.any():
        rw = rw / float(np.mean(rw[active]))
    return rw.astype(np.float32)


def build_wrmsse_artifacts(train_panel: PanelData) -> WrmsseArtifacts:
    """Compute profit-share weights and RMSSE denominators strictly on train_panel."""
    m5_scale = _compute_m5_calendar_scale(train_panel.dates, train_panel.y)
    active_scale = _compute_active_scale(train_panel.y)

    profit_sum = train_panel.profit.astype(np.float64).sum(axis=1)
    profit_pos = np.clip(profit_sum, 0.0, None)
    total_profit = float(profit_pos.sum())
    if total_profit > 0.0:
        weights = profit_pos / total_profit
    else:
        weights = np.full(train_panel.n_skus, 1.0 / max(train_panel.n_skus, 1), dtype=np.float64)

    zero_weight_mask = weights <= 0.0
    raw_rw = np.where((weights > 0.0) & (m5_scale > 0.0), weights / m5_scale, 0.0)
    raw_rw_sqrt = np.where((weights > 0.0) & (m5_scale > 0.0), weights / np.sqrt(m5_scale), 0.0)

    return WrmsseArtifacts(
        m5_scale=m5_scale,
        active_scale=active_scale,
        weights=weights,
        zero_weight_mask=zero_weight_mask,
        row_weight=_normalize_row_weights(raw_rw),
        row_weight_sqrt=_normalize_row_weights(raw_rw_sqrt),
    )


def _wrmsse_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scale: np.ndarray,
    weights: np.ndarray,
) -> float:
    mse = np.mean((y_true.astype(np.float64) - y_pred.astype(np.float64)) ** 2, axis=1)
    rmsse = np.sqrt(np.clip(mse / scale, 0.0, None))
    return float(np.sum(rmsse * weights))


def fast_wrmsse_on_flat_eval(
    y_true_flat: np.ndarray,
    y_pred_flat: np.ndarray,
    sku_local_idx: np.ndarray,
    n_skus_act: int,
    n_h: int,
    m5_scale_act: np.ndarray,
    weights_act: np.ndarray,
) -> float:
    """Exact O(N) M5 WRMSSE for custom LightGBM/XGBoost early-stopping callbacks."""
    sq_err = (y_true_flat.astype(np.float64) - np.clip(y_pred_flat.astype(np.float64), 0.0, None)) ** 2
    sum_sq = np.bincount(sku_local_idx, weights=sq_err, minlength=n_skus_act)
    mse = sum_sq / max(float(n_h), 1.0)
    rmsse = np.sqrt(np.clip(mse / m5_scale_act, 0.0, None))
    return float(np.sum(rmsse * weights_act))


def evaluate_calendar_predictions(
    y_true_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    artifacts: WrmsseArtifacts,
) -> dict[str, float]:
    """Evaluate 2D calendar predictions (S, H) against ground truth (S, H)."""
    yt = y_true_cal.astype(np.float64)
    yp = np.clip(y_pred_cal.astype(np.float64), 0.0, None)
    diff = yt - yp

    out: dict[str, float] = {
        "m5_calendar_wrmsse": _wrmsse_from_arrays(yt, yp, artifacts.m5_scale, artifacts.weights),
        "active_scale_calendar_wrmsse": _wrmsse_from_arrays(yt, yp, artifacts.active_scale, artifacts.weights),
        "calendar_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "calendar_mae": float(np.mean(np.abs(diff))),
    }
    if yt.shape[1] >= 56:
        out["m5_wrmsse_d1_28"] = _wrmsse_from_arrays(yt[:, :28], yp[:, :28], artifacts.m5_scale, artifacts.weights)
        out["m5_wrmsse_d29_56"] = _wrmsse_from_arrays(yt[:, 28:56], yp[:, 28:56], artifacts.m5_scale, artifacts.weights)
    return out


def parse_submission_id(rid: str) -> tuple[str, str]:
    """Safely parse '{ItemCode}_validation' or '{ItemCode}_evaluation' even with underscores in ItemCode."""
    if rid.endswith("_validation"):
        return rid[: -len("_validation")], "validation"
    if rid.endswith("_evaluation"):
        return rid[: -len("_evaluation")], "evaluation"
    raise ValueError(f"Invalid submission id suffix: {rid!r}")
