"""Strictly causal 2D NumPy feature engine (v2.1: 73 features with Fourier & causal peer tiers)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import FORBIDDEN_COLUMNS
from src.holidays_vn import holiday_calendar_features
from src.preprocess import ProcessedPanel

LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28, 56, 84, 182, 364)
ROLL_WINDOWS: tuple[int, ...] = (7, 28, 84, 365)
EWMA_ALPHAS: tuple[tuple[str, float], ...] = (
    ("ewma_005", 0.05),
    ("ewma_015", 0.15),
    ("ewma_030", 0.30),
)

CALENDAR_FEATURES: tuple[str, ...] = (
    "dow",
    "dom",
    "month",
    "quarter",
    "woy",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_vn_holiday",
    "days_since_prev_holiday",
    "days_to_next_holiday",
    "dow_sin",
    "dow_cos",
    "woy_sin",
    "woy_cos",
)
LAG_FEATURES: tuple[str, ...] = tuple(f"lag_{k}" for k in LAGS)
ROLL_FEATURES: tuple[str, ...] = tuple(
    name
    for w in ROLL_WINDOWS
    for name in (f"rmean_{w}", f"rstd_{w}", f"rnz_{w}", f"sale_prob_{w}", f"avg_nonzero_{w}")
)
RECENCY_FEATURES: tuple[str, ...] = ("days_since_last_sale", "last_nonzero_qty")
EXPANDING_FEATURES: tuple[str, ...] = (
    "exp_y_mean",
    "exp_active_ratio",
    "exp_croston_size",
    "exp_croston_interval",
    "exp_croston_rate",
)
PRICE_FEATURES: tuple[str, ...] = (
    "UnitPrice_lag_1",
    "UnitPrice_lag_7",
    "UnitPrice_chg_7",
    "UnitPrice_rmean_28",
    "margin_pct_lag_1",
    "margin_pct_rmean_28",
)
EWMA_FEATURES: tuple[str, ...] = tuple(name for name, _ in EWMA_ALPHAS)
TREND_FEATURES: tuple[str, ...] = ("trend_7_28", "trend_28_84", "trend_28_365")
STORE_FEATURES: tuple[str, ...] = (
    "store_rmean_7",
    "store_rmean_28",
    "sku_share_of_store_28",
    "peer_price_tier_rmean_28",
    "sku_vs_peer_28",
)
DOW_TARGET_FEATURES: tuple[str, ...] = ("sku_target_dow_rmean", "sku_target_dow_ratio")

# 70 base causal features
FEATURE_NAMES: tuple[str, ...] = (
    CALENDAR_FEATURES
    + LAG_FEATURES
    + ROLL_FEATURES
    + RECENCY_FEATURES
    + EXPANDING_FEATURES
    + PRICE_FEATURES
    + EWMA_FEATURES
    + TREND_FEATURES
    + STORE_FEATURES
)

# 73 direct multi-horizon causal features
DIRECT_FEATURE_NAMES: tuple[str, ...] = (
    FEATURE_NAMES + DOW_TARGET_FEATURES + ("horizon_business_days",)
)

EXP_Y_MEAN_COL_IDX: int = FEATURE_NAMES.index("exp_y_mean")
RMEAN_28_COL_IDX: int = DIRECT_FEATURE_NAMES.index("rmean_28")
EWMA_015_COL_IDX: int = DIRECT_FEATURE_NAMES.index("ewma_015")

assert set(FEATURE_NAMES).isdisjoint(FORBIDDEN_COLUMNS), (
    f"Leakage gate violated: {set(FEATURE_NAMES).intersection(FORBIDDEN_COLUMNS)}"
)
assert set(DIRECT_FEATURE_NAMES).isdisjoint(FORBIDDEN_COLUMNS), (
    f"Leakage gate violated: {set(DIRECT_FEATURE_NAMES).intersection(FORBIDDEN_COLUMNS)}"
)


def _calendar_matrix(dates: np.ndarray) -> np.ndarray:
    """Return calendar + Vietnam statutory holiday + Fourier features of shape (T, 15) in float32."""
    dt = pd.to_datetime(dates)
    dow = dt.dayofweek.to_numpy(dtype=np.float32)
    dom = dt.day.to_numpy(dtype=np.float32)
    month = dt.month.to_numpy(dtype=np.float32)
    quarter = dt.quarter.to_numpy(dtype=np.float32)
    woy = dt.isocalendar().week.to_numpy(dtype=np.float32)
    is_weekend = (dow >= 5).astype(np.float32)
    is_month_start = dt.is_month_start.astype(np.float32)
    is_month_end = dt.is_month_end.astype(np.float32)
    hol_feats = holiday_calendar_features(dates)  # (T, 3)

    dow_ang = (2.0 * np.pi * dow / 7.0).astype(np.float32)
    woy_ang = (2.0 * np.pi * woy / 52.1775).astype(np.float32)
    fourier = np.column_stack([np.sin(dow_ang), np.cos(dow_ang), np.sin(woy_ang), np.cos(woy_ang)]).astype(np.float32)

    base = np.column_stack([dow, dom, month, quarter, woy, is_weekend, is_month_start, is_month_end]).astype(np.float32)
    return np.concatenate([base, hol_feats, fourier], axis=1).astype(np.float32)


def _shift_right(arr: np.ndarray, k: int, fill: float = 0.0) -> np.ndarray:
    out = np.full(arr.shape, fill, dtype=np.float32)
    if k < arr.shape[1]:
        out[:, k:] = arr[:, :-k]
    return out


def _window_sums_from_cumsum(cs: np.ndarray, w: int) -> np.ndarray:
    t_len = cs.shape[1] - 1
    out = cs[:, :t_len].copy()
    if w < t_len:
        out[:, w:] = cs[:, w:t_len] - cs[:, : t_len - w]
    return out


def _compute_causal_ewma(y: np.ndarray, alpha: float) -> np.ndarray:
    s_len, t_len = y.shape
    out = np.zeros((s_len, t_len), dtype=np.float32)
    one_m = np.float32(1.0 - alpha)
    a = np.float32(alpha)
    cur = np.zeros(s_len, dtype=np.float32)
    for t in range(1, t_len):
        cur = a * y[:, t - 1] + one_m * cur
        out[:, t] = cur
    return out


def _compute_causal_store_roll(store_total_y: np.ndarray, w: int) -> np.ndarray:
    t_len = store_total_y.shape[0]
    s64 = store_total_y.astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(s64)])
    wsum = cs[:t_len].copy()
    if w < t_len:
        wsum[w:] = cs[w:t_len] - cs[: t_len - w]
    t_arange = np.arange(t_len, dtype=np.float64)
    denom = np.clip(np.minimum(t_arange, float(w)), 1.0, None)
    return (wsum / denom).astype(np.float32)


def _compute_causal_tier_rmean28(
    y_full: np.ndarray,
    unit_price_full: np.ndarray,
    edges: tuple[float, float, float],
) -> np.ndarray:
    """Return (4, T) float32 causal 28-day rolling mean demand per price-quartile tier.

    At column t, tier k holds the rolling mean over indices max(0, t-28)..t-1 of the
    per-SKU average demand among SKUs belonging to tier k on each past day j.
    Strictly causal (uses ONLY <= t - 1).
    """
    _, t_len = y_full.shape
    tier_daily_mean = np.zeros((4, t_len), dtype=np.float64)
    if t_len > 0:
        edges_arr = np.asarray(edges, dtype=np.float32)
        for t in range(t_len):
            tiers = np.searchsorted(edges_arr, unit_price_full[:, t], side="right")  # 0..3
            y_col = y_full[:, t].astype(np.float64)
            cnt = np.bincount(tiers, minlength=4).astype(np.float64)
            sm = np.bincount(tiers, weights=y_col, minlength=4)
            tier_daily_mean[:, t] = np.where(cnt > 0.0, sm / np.maximum(cnt, 1.0), 0.0)

    out = np.zeros((4, t_len), dtype=np.float32)
    t_arange = np.arange(t_len, dtype=np.float64)
    denom = np.clip(np.minimum(t_arange, 28.0), 1.0, None)
    for k in range(4):
        cs = np.concatenate([[0.0], np.cumsum(tier_daily_mean[k])])
        wsum = cs[:t_len].copy()
        if 28 < t_len:
            wsum[28:] = cs[28:t_len] - cs[: t_len - 28]
        out[k] = (wsum / denom).astype(np.float32)
    return out


def _compute_causal_dow_means(dates: np.ndarray, y: np.ndarray) -> np.ndarray:
    s_len, t_len = y.shape
    dows = pd.to_datetime(dates).dayofweek.to_numpy()
    out = np.zeros((s_len, t_len, 6), dtype=np.float32)
    y64 = y.astype(np.float64)
    zeros_col = np.zeros((s_len, 1), dtype=np.float64)
    for d in range(6):
        mask = (dows == d).astype(np.float64)
        cnt_cs = np.concatenate([[0.0], np.cumsum(mask)])[:t_len]
        sum_cs = np.concatenate([zeros_col, np.cumsum(y64 * mask[None, :], axis=1)], axis=1)[:, :t_len]
        mean_d = np.where(cnt_cs[None, :] > 0.0, sum_cs / np.maximum(cnt_cs[None, :], 1.0), 0.0)
        out[:, :, d] = mean_d.astype(np.float32)
    return out


def _populate_features(
    out_2d: np.ndarray,
    dates: np.ndarray,
    y: np.ndarray,
    unit_price: np.ndarray,
    margin_pct: np.ndarray,
    start_idx: int,
    end_idx: int,
    price_quartile_edges: tuple[float, float, float] = (0.0, 0.0, 0.0),
    store_total_y: np.ndarray | None = None,
    tier_rmean28_table: np.ndarray | None = None,
) -> None:
    """Compute strictly causal 70 base features for [start_idx, end_idx) into out_2d."""
    s_len, t_len = y.shape
    slice_t = end_idx - start_idx
    assert out_2d.shape == (s_len * slice_t, len(FEATURE_NAMES))

    def _write_col(col_idx: int, mat_st: np.ndarray) -> None:
        out_2d[:, col_idx] = mat_st[:, start_idx:end_idx].reshape(-1)

    c = 0
    # 1. Calendar + Vietnam holidays + Fourier (15)
    cal = _calendar_matrix(dates)[start_idx:end_idx, :]
    for j in range(cal.shape[1]):
        out_2d[:, c] = np.tile(cal[:, j], s_len)
        c += 1

    # 2. Demand lags (11)
    for lag in LAGS:
        _write_col(c, _shift_right(y, lag, fill=0.0))
        c += 1

    # 3. Causal rolling stats on y.shift(1) (20)
    y64 = y.astype(np.float64)
    zeros_col = np.zeros((s_len, 1), dtype=np.float64)
    cs_y = np.concatenate([zeros_col, np.cumsum(y64, axis=1)], axis=1)
    cs_y2 = np.concatenate([zeros_col, np.cumsum(y64 * y64, axis=1)], axis=1)
    nz_ind = (y64 > 0.0).astype(np.float64)
    cs_nz = np.concatenate([zeros_col, np.cumsum(nz_ind, axis=1)], axis=1)

    t_arange = np.arange(t_len, dtype=np.float64)
    rmean_cache: dict[int, np.ndarray] = {}
    for w in ROLL_WINDOWS:
        denom = np.clip(np.minimum(t_arange, float(w)), 1.0, None)[None, :]
        wsum = _window_sums_from_cumsum(cs_y, w)
        wsum2 = _window_sums_from_cumsum(cs_y2, w)
        wnz = _window_sums_from_cumsum(cs_nz, w)

        rmean = wsum / denom
        rmean32 = rmean.astype(np.float32)
        rmean_cache[w] = rmean32
        var = np.clip(wsum2 / denom - rmean * rmean, 0.0, None)
        rstd = np.where(np.minimum(t_arange, float(w))[None, :] >= 2.0, np.sqrt(var), 0.0)
        sale_prob = wnz / denom
        avg_nz = np.where(wnz > 0.0, wsum / np.maximum(wnz, 1.0), 0.0)

        _write_col(c, rmean32)
        _write_col(c + 1, rstd.astype(np.float32))
        _write_col(c + 2, wnz.astype(np.float32))
        _write_col(c + 3, sale_prob.astype(np.float32))
        _write_col(c + 4, avg_nz.astype(np.float32))
        c += 5

    # 4. Causal recency (2)
    pos = y > 0.0
    col_idx_2d = np.arange(t_len, dtype=np.int32)[None, :]
    last_pos_incl = np.maximum.accumulate(np.where(pos, col_idx_2d, -1), axis=1)
    last_pos_prev = np.full((s_len, t_len), -1, dtype=np.int32)
    last_pos_prev[:, 1:] = last_pos_incl[:, :-1]

    days_since = np.where(last_pos_prev >= 0, col_idx_2d - last_pos_prev, 9999)
    days_since = np.clip(days_since, 0, 9999).astype(np.float32)

    row_idx = np.arange(s_len, dtype=np.int32)[:, None]
    last_nz_qty = np.where(last_pos_prev >= 0, y[row_idx, np.clip(last_pos_prev, 0, t_len - 1)], 0.0).astype(np.float32)

    _write_col(c, days_since)
    _write_col(c + 1, last_nz_qty)
    c += 2

    # 5. Causal expanding SKU & Croston stats (5)
    exp_denom = np.clip(t_arange, 1.0, None)[None, :]
    exp_sum = cs_y[:, :t_len]
    exp_nz = cs_nz[:, :t_len]
    exp_mean = (exp_sum / exp_denom).astype(np.float32)
    exp_act = (exp_nz / exp_denom).astype(np.float32)

    first_pos_incl = np.minimum.accumulate(np.where(pos, col_idx_2d, t_len), axis=1)
    first_pos_prev = np.full((s_len, t_len), t_len, dtype=np.int32)
    first_pos_prev[:, 1:] = first_pos_incl[:, :-1]

    croston_size = np.where(exp_nz > 0.0, exp_sum / np.maximum(exp_nz, 1.0), 0.0).astype(np.float32)
    croston_interval = np.where(
        exp_nz >= 2.0,
        (last_pos_prev - first_pos_prev).astype(np.float64) / np.maximum(exp_nz - 1.0, 1.0),
        9999.0,
    ).astype(np.float32)
    croston_rate = np.where(
        exp_nz >= 2.0,
        croston_size / np.maximum(croston_interval, 1e-6),
        0.0,
    ).astype(np.float32)

    _write_col(c, exp_mean)
    _write_col(c + 1, exp_act)
    _write_col(c + 2, croston_size)
    _write_col(c + 3, croston_interval)
    _write_col(c + 4, croston_rate)
    c += 5

    # 6. Causal price/margin features (6)
    p_lag1 = _shift_right(unit_price, 1, fill=0.0)
    p_lag7 = _shift_right(unit_price, 7, fill=0.0)
    p_lag8 = _shift_right(unit_price, 8, fill=0.0)
    p_chg7 = np.zeros_like(unit_price, dtype=np.float32)
    if t_len > 8:
        p_chg7[:, 8:] = p_lag1[:, 8:] - p_lag8[:, 8:]

    cs_p = np.concatenate([zeros_col, np.cumsum(unit_price.astype(np.float64), axis=1)], axis=1)
    p_denom28 = np.clip(np.minimum(t_arange, 28.0), 1.0, None)[None, :]
    p_rmean28 = (_window_sums_from_cumsum(cs_p, 28) / p_denom28).astype(np.float32)

    m_lag1 = _shift_right(margin_pct, 1, fill=0.0)
    cs_m = np.concatenate([zeros_col, np.cumsum(margin_pct.astype(np.float64), axis=1)], axis=1)
    m_rmean28 = (_window_sums_from_cumsum(cs_m, 28) / p_denom28).astype(np.float32)

    _write_col(c, p_lag1)
    _write_col(c + 1, p_lag7)
    _write_col(c + 2, p_chg7)
    _write_col(c + 3, p_rmean28)
    _write_col(c + 4, m_lag1)
    _write_col(c + 5, m_rmean28)
    c += 6

    # 7. Causal EWMA features (3)
    for _, alpha in EWMA_ALPHAS:
        _write_col(c, _compute_causal_ewma(y, alpha))
        c += 1

    # 8. Causal trend / momentum ratios (3)
    eps = np.float32(1e-3)
    tr_7_28 = np.clip(rmean_cache[7] / (rmean_cache[28] + eps), 0.0, 20.0).astype(np.float32)
    tr_28_84 = np.clip(rmean_cache[28] / (rmean_cache[84] + eps), 0.0, 20.0).astype(np.float32)
    tr_28_365 = np.clip(rmean_cache[28] / (rmean_cache[365] + eps), 0.0, 20.0).astype(np.float32)
    _write_col(c, tr_7_28)
    _write_col(c + 1, tr_28_84)
    _write_col(c + 2, tr_28_365)
    c += 3

    # 9. Causal store + peer-group price-tier context (5)
    st_tot = store_total_y if store_total_y is not None else y.sum(axis=0, dtype=np.float64)
    st_r7 = _compute_causal_store_roll(st_tot, 7)[start_idx:end_idx]
    st_r28_full = _compute_causal_store_roll(st_tot, 28)
    st_r28 = st_r28_full[start_idx:end_idx]
    sku_share = (rmean_cache[28] / (st_r28_full[None, :] + eps)).astype(np.float32)

    tier_tbl = (
        tier_rmean28_table
        if tier_rmean28_table is not None
        else _compute_causal_tier_rmean28(y, unit_price, price_quartile_edges)
    )
    edges_arr = np.asarray(price_quartile_edges, dtype=np.float32)
    lag_tiers = np.searchsorted(edges_arr, p_lag1[:, start_idx:end_idx], side="right")
    t_rel_cols = np.arange(start_idx, end_idx, dtype=np.int32)[None, :]
    peer_r28_slice = tier_tbl[lag_tiers, t_rel_cols].astype(np.float32)
    sku_vs_peer = np.clip(rmean_cache[28][:, start_idx:end_idx] / (peer_r28_slice + eps), 0.0, 20.0).astype(np.float32)

    out_2d[:, c] = np.tile(st_r7, s_len)
    out_2d[:, c + 1] = np.tile(st_r28, s_len)
    _write_col(c + 2, sku_share)
    out_2d[:, c + 3] = peer_r28_slice.reshape(-1)
    out_2d[:, c + 4] = sku_vs_peer.reshape(-1)
    c += 5

    assert c == len(FEATURE_NAMES)


def build_feature_tensor(proc_panel: ProcessedPanel) -> np.ndarray:
    """Build full 3D causal feature tensor (S, T, 70) in float32 (for tests & small panels)."""
    s_len, t_len = proc_panel.n_skus, proc_panel.n_dates
    store_total_y = proc_panel.y.sum(axis=0, dtype=np.float64)
    tier_tbl = _compute_causal_tier_rmean28(proc_panel.y, proc_panel.unit_price, proc_panel.price_quartile_edges)
    out_2d = np.empty((s_len * t_len, len(FEATURE_NAMES)), dtype=np.float32)
    _populate_features(
        out_2d,
        proc_panel.dates,
        proc_panel.y,
        proc_panel.unit_price,
        proc_panel.margin_pct,
        0,
        t_len,
        price_quartile_edges=proc_panel.price_quartile_edges,
        store_total_y=store_total_y,
        tier_rmean28_table=tier_tbl,
    )
    return out_2d.reshape(s_len, t_len, len(FEATURE_NAMES))


def build_training_matrix(
    proc_panel: ProcessedPanel,
    start_idx: int,
    end_idx: int,
    active_sku_mask: np.ndarray | None = None,
    sku_chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if active_sku_mask is None:
        sku_idx = np.arange(proc_panel.n_skus, dtype=np.int32)
    else:
        sku_idx = np.flatnonzero(active_sku_mask).astype(np.int32)

    slice_t = end_idx - start_idx
    n_rows = sku_idx.shape[0] * slice_t
    d_sub = proc_panel.dates[:end_idx]
    store_total_y = proc_panel.y[:, :end_idx].sum(axis=0, dtype=np.float64)
    tier_tbl = _compute_causal_tier_rmean28(
        proc_panel.y[:, :end_idx], proc_panel.unit_price[:, :end_idx], proc_panel.price_quartile_edges
    )

    X = np.empty((n_rows, len(FEATURE_NAMES)), dtype=np.float32)
    y_target = np.empty(n_rows, dtype=np.float32)

    for c0 in range(0, sku_idx.shape[0], sku_chunk_size):
        c1 = min(c0 + sku_chunk_size, sku_idx.shape[0])
        chunk_skus = sku_idx[c0:c1]
        r0 = c0 * slice_t
        r1 = c1 * slice_t

        y_sub = proc_panel.y[chunk_skus, :end_idx]
        p_sub = proc_panel.unit_price[chunk_skus, :end_idx]
        m_sub = proc_panel.margin_pct[chunk_skus, :end_idx]

        _populate_features(
            X[r0:r1, :],
            d_sub,
            y_sub,
            p_sub,
            m_sub,
            start_idx,
            end_idx,
            price_quartile_edges=proc_panel.price_quartile_edges,
            store_total_y=store_total_y,
            tier_rmean28_table=tier_tbl,
        )
        y_target[r0:r1] = y_sub[:, start_idx:end_idx].reshape(-1)

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    sku_ids = np.repeat(sku_idx, slice_t)
    return X, y_target, sku_ids


def build_direct_training_matrix(
    proc_panel: ProcessedPanel,
    target_start_idx: int,
    target_end_idx: int,
    leads: tuple[int, ...] | list[int],
    stride: int = 6,
    active_sku_mask: np.ndarray | None = None,
    sku_chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build chunked, strictly causal 73-feature Direct Multi-Horizon training pairs."""
    leads_tuple = tuple(int(h) for h in leads)
    if not leads_tuple or min(leads_tuple) < 1:
        raise ValueError("All direct leads must be >= 1.")
    max_lead = max(leads_tuple)
    slice_start = target_start_idx - max_lead + 1
    if slice_start < 1:
        raise ValueError(
            f"target_start_idx={target_start_idx} too small for max_lead={max_lead} (need slice_start >= 1)."
        )

    if active_sku_mask is None:
        sku_idx = np.arange(proc_panel.n_skus, dtype=np.int32)
    else:
        sku_idx = np.flatnonzero(active_sku_mask).astype(np.int32)

    target_indices = np.arange(target_start_idx, target_end_idx, int(stride), dtype=np.int32)
    target_dows = np.minimum(pd.to_datetime(proc_panel.dates[target_indices]).dayofweek.to_numpy(), 5)
    n_targets = int(target_indices.shape[0])
    n_leads = len(leads_tuple)
    n_skus_act = int(sku_idx.shape[0])
    n_feat_base = len(FEATURE_NAMES)
    n_feat_dir = len(DIRECT_FEATURE_NAMES)
    n_cal = len(CALENDAR_FEATURES)
    n_pairs = n_targets * n_leads
    n_rows = n_skus_act * n_pairs

    X = np.empty((n_rows, n_feat_dir), dtype=np.float32)
    y_out = np.empty(n_rows, dtype=np.float32)
    sku_ids = np.empty(n_rows, dtype=np.int32)

    d_sub = proc_panel.dates[:target_end_idx]
    slice_t = target_end_idx - slice_start
    store_total_y = proc_panel.y[:, :target_end_idx].sum(axis=0, dtype=np.float64)
    tier_tbl = _compute_causal_tier_rmean28(
        proc_panel.y[:, :target_end_idx], proc_panel.unit_price[:, :target_end_idx], proc_panel.price_quartile_edges
    )
    eps = np.float32(1e-3)

    for c0 in range(0, n_skus_act, sku_chunk_size):
        c1 = min(c0 + sku_chunk_size, n_skus_act)
        chunk_skus = sku_idx[c0:c1]
        k = int(chunk_skus.shape[0])

        y_sub = proc_panel.y[chunk_skus, :target_end_idx]
        p_sub = proc_panel.unit_price[chunk_skus, :target_end_idx]
        m_sub = proc_panel.margin_pct[chunk_skus, :target_end_idx]

        buf = np.empty((k * slice_t, n_feat_base), dtype=np.float32)
        _populate_features(
            buf,
            d_sub,
            y_sub,
            p_sub,
            m_sub,
            slice_start,
            target_end_idx,
            price_quartile_edges=proc_panel.price_quartile_edges,
            store_total_y=store_total_y,
            tier_rmean28_table=tier_tbl,
        )
        buf3 = buf.reshape(k, slice_t, n_feat_base)
        dow_means = _compute_causal_dow_means(d_sub, y_sub)

        row_base = c0 * n_pairs
        for p_idx, h in enumerate(leads_tuple):
            for ti, t in enumerate(target_indices):
                pair_pos = p_idx * n_targets + ti
                r0 = row_base + pair_pos * k
                r1 = r0 + k
                t_rel = int(t) - slice_start
                h_abs = int(t) - h + 1
                h_rel = h_abs - slice_start
                tdow = int(target_dows[ti])

                X[r0:r1, :n_cal] = buf3[:, t_rel, :n_cal]
                X[r0:r1, n_cal:n_feat_base] = buf3[:, h_rel, n_cal:]
                dm = dow_means[:, h_abs, tdow]
                exp_mean = buf3[:, h_rel, EXP_Y_MEAN_COL_IDX]
                X[r0:r1, n_feat_base] = dm
                X[r0:r1, n_feat_base + 1] = np.clip(dm / (exp_mean + eps), 0.0, 20.0)
                X[r0:r1, n_feat_base + 2] = float(h)

                y_out[r0:r1] = y_sub[:, int(t)]
                sku_ids[r0:r1] = chunk_skus

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y_out, sku_ids


def build_direct_eval_from_origin(
    proc_panel: ProcessedPanel,
    origin_end_idx: int,
    target_end_idx: int,
    active_sku_mask: np.ndarray | None = None,
    sku_chunk_size: int = 1024,
    es_slice: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen-origin multi-horizon early-stopping matrix (ZERO history from >= origin_end_idx)."""
    if active_sku_mask is None:
        sku_idx = np.arange(proc_panel.n_skus, dtype=np.int32)
    else:
        sku_idx = np.flatnonzero(active_sku_mask).astype(np.int32)

    total_h = target_end_idx - origin_end_idx
    s0, s1 = (0, total_h) if es_slice is None else (max(0, int(es_slice[0])), min(total_h, int(es_slice[1])))
    rel_offsets = np.arange(s0, s1, dtype=np.int32)
    n_h = int(rel_offsets.shape[0])

    n_skus_act = int(sku_idx.shape[0])
    n_feat_base = len(FEATURE_NAMES)
    n_feat_dir = len(DIRECT_FEATURE_NAMES)
    n_cal = len(CALENDAR_FEATURES)
    n_rows = n_skus_act * n_h

    cal_mat = _calendar_matrix(proc_panel.dates)[origin_end_idx + s0 : origin_end_idx + s1, :]
    target_dows = np.minimum(
        pd.to_datetime(proc_panel.dates[origin_end_idx + s0 : origin_end_idx + s1]).dayofweek.to_numpy(), 5
    )

    X = np.empty((n_rows, n_feat_dir), dtype=np.float32)
    y_out = np.empty(n_rows, dtype=np.float32)
    sku_ids = np.empty(n_rows, dtype=np.int32)

    d_origin = proc_panel.dates[: origin_end_idx + 1]
    store_tot_origin = np.concatenate(
        [proc_panel.y[:, :origin_end_idx].sum(axis=0, dtype=np.float64), [0.0]]
    )
    tier_tbl_origin = _compute_causal_tier_rmean28(
        np.concatenate([proc_panel.y[:, :origin_end_idx], np.zeros((proc_panel.n_skus, 1), dtype=np.float32)], axis=1),
        np.concatenate([proc_panel.unit_price[:, :origin_end_idx], np.zeros((proc_panel.n_skus, 1), dtype=np.float32)], axis=1),
        proc_panel.price_quartile_edges,
    )
    eps = np.float32(1e-3)

    for c0 in range(0, n_skus_act, sku_chunk_size):
        c1 = min(c0 + sku_chunk_size, n_skus_act)
        chunk_skus = sku_idx[c0:c1]
        k = int(chunk_skus.shape[0])

        y_orig = np.concatenate(
            [proc_panel.y[chunk_skus, :origin_end_idx], np.zeros((k, 1), dtype=np.float32)], axis=1
        )
        p_orig = np.concatenate(
            [proc_panel.unit_price[chunk_skus, :origin_end_idx], np.zeros((k, 1), dtype=np.float32)], axis=1
        )
        m_orig = np.concatenate(
            [proc_panel.margin_pct[chunk_skus, :origin_end_idx], np.zeros((k, 1), dtype=np.float32)], axis=1
        )

        hist_slot = np.empty((k, n_feat_base), dtype=np.float32)
        _populate_features(
            hist_slot,
            d_origin,
            y_orig,
            p_orig,
            m_orig,
            origin_end_idx,
            origin_end_idx + 1,
            price_quartile_edges=proc_panel.price_quartile_edges,
            store_total_y=store_tot_origin,
            tier_rmean28_table=tier_tbl_origin,
        )
        hist_part = hist_slot[:, n_cal:]
        exp_mean = hist_slot[:, EXP_Y_MEAN_COL_IDX]
        dow_means_orig = _compute_causal_dow_means(d_origin, y_orig)[:, origin_end_idx, :]

        row_base = c0 * n_h
        for j, offset in enumerate(rel_offsets):
            r0 = row_base + j * k
            r1 = r0 + k
            tdow = int(target_dows[j])
            for ci in range(n_cal):
                X[r0:r1, ci] = cal_mat[j, ci]
            X[r0:r1, n_cal:n_feat_base] = hist_part
            dm = dow_means_orig[:, tdow]
            X[r0:r1, n_feat_base] = dm
            X[r0:r1, n_feat_base + 1] = np.clip(dm / (exp_mean + eps), 0.0, 20.0)
            X[r0:r1, n_feat_base + 2] = float(offset + 1)

            y_out[r0:r1] = proc_panel.y[chunk_skus, origin_end_idx + int(offset)]
            sku_ids[r0:r1] = chunk_skus

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y_out, sku_ids


@dataclass
class RecursiveFeatureState:
    """Fast O(S) causal state supporting all 70 base features."""

    y_buf: np.ndarray
    price_buf: np.ndarray
    margin_buf: np.ndarray
    store_buf: np.ndarray
    tier_daily_buf: np.ndarray  # float64, shape (4, K)
    price_quartile_edges: tuple[float, float, float]
    last_price: np.ndarray
    last_margin: np.ndarray
    step_abs_idx: int
    exp_sum: np.ndarray
    exp_nz: np.ndarray
    first_pos_idx: np.ndarray
    last_pos_idx: np.ndarray
    last_nz_qty: np.ndarray
    ewma_state: np.ndarray
    history_keep: int

    @classmethod
    def from_processed_panel(cls, proc_panel: ProcessedPanel, history_keep: int = 400) -> "RecursiveFeatureState":
        if history_keep < 365:
            raise ValueError("history_keep must be >= 365 to support lag_364 and rmean_365.")
        s_len, t_len = proc_panel.n_skus, proc_panel.n_dates
        y64 = proc_panel.y.astype(np.float64)
        exp_sum = y64.sum(axis=1)
        pos = proc_panel.y > 0.0
        exp_nz = pos.sum(axis=1).astype(np.float64)

        col_idx = np.arange(t_len, dtype=np.int32)[None, :]
        sentinel = 10 ** 9
        first_pos = np.where(pos, col_idx, sentinel).min(axis=1).astype(np.int32)
        last_pos = np.where(pos, col_idx, -1).max(axis=1).astype(np.int32)
        row_idx = np.arange(s_len, dtype=np.int32)
        last_nz_qty = np.where(
            last_pos >= 0, proc_panel.y[row_idx, np.clip(last_pos, 0, max(t_len - 1, 0))], 0.0
        ).astype(np.float32)

        ewma_state = np.zeros((len(EWMA_ALPHAS), s_len), dtype=np.float32)
        for ai, (_, alpha) in enumerate(EWMA_ALPHAS):
            cur = np.zeros(s_len, dtype=np.float32)
            a = np.float32(alpha)
            om = np.float32(1.0 - alpha)
            for t in range(t_len):
                cur = a * proc_panel.y[:, t] + om * cur
            ewma_state[ai] = cur

        edges = proc_panel.price_quartile_edges
        edges_arr = np.asarray(edges, dtype=np.float32)
        keep = min(history_keep, t_len)
        tier_daily_buf = np.zeros((4, keep), dtype=np.float64)
        for j, t in enumerate(range(t_len - keep, t_len)):
            tiers = np.searchsorted(edges_arr, proc_panel.unit_price[:, t], side="right")
            y_col = proc_panel.y[:, t].astype(np.float64)
            cnt = np.bincount(tiers, minlength=4).astype(np.float64)
            sm = np.bincount(tiers, weights=y_col, minlength=4)
            tier_daily_buf[:, j] = np.where(cnt > 0.0, sm / np.maximum(cnt, 1.0), 0.0)

        store_total = proc_panel.y.sum(axis=0, dtype=np.float64)
        return cls(
            y_buf=proc_panel.y[:, -keep:].astype(np.float32, copy=True),
            price_buf=proc_panel.unit_price[:, -keep:].astype(np.float32, copy=True),
            margin_buf=proc_panel.margin_pct[:, -keep:].astype(np.float32, copy=True),
            store_buf=store_total[-keep:].astype(np.float64, copy=True),
            tier_daily_buf=tier_daily_buf,
            price_quartile_edges=edges,
            last_price=proc_panel.unit_price[:, -1].astype(np.float32, copy=True),
            last_margin=proc_panel.margin_pct[:, -1].astype(np.float32, copy=True),
            step_abs_idx=int(t_len),
            exp_sum=exp_sum,
            exp_nz=exp_nz,
            first_pos_idx=first_pos,
            last_pos_idx=last_pos,
            last_nz_qty=last_nz_qty,
            ewma_state=ewma_state,
            history_keep=int(history_keep),
        )

    def copy(self) -> "RecursiveFeatureState":
        return RecursiveFeatureState(
            y_buf=self.y_buf.copy(),
            price_buf=self.price_buf.copy(),
            margin_buf=self.margin_buf.copy(),
            store_buf=self.store_buf.copy(),
            tier_daily_buf=self.tier_daily_buf.copy(),
            price_quartile_edges=self.price_quartile_edges,
            last_price=self.last_price.copy(),
            last_margin=self.last_margin.copy(),
            step_abs_idx=int(self.step_abs_idx),
            exp_sum=self.exp_sum.copy(),
            exp_nz=self.exp_nz.copy(),
            first_pos_idx=self.first_pos_idx.copy(),
            last_pos_idx=self.last_pos_idx.copy(),
            last_nz_qty=self.last_nz_qty.copy(),
            ewma_state=self.ewma_state.copy(),
            history_keep=int(self.history_keep),
        )

    def extract_step_features(self, step_date: np.datetime64 | pd.Timestamp) -> np.ndarray:
        s_len, k_len = self.y_buf.shape
        X = np.empty((s_len, len(FEATURE_NAMES)), dtype=np.float32)
        c = 0

        cal_row = _calendar_matrix(np.array([np.datetime64(pd.Timestamp(step_date).normalize(), "D")]))[0]
        for v in cal_row:
            X[:, c] = v
            c += 1

        for lag in LAGS:
            X[:, c] = self.y_buf[:, -lag] if lag <= k_len else 0.0
            c += 1

        rmean_cache: dict[int, np.ndarray] = {}
        for w in ROLL_WINDOWS:
            eff_w = min(w, k_len)
            sub = self.y_buf[:, -eff_w:].astype(np.float64)
            wsum = sub.sum(axis=1)
            wsum2 = (sub * sub).sum(axis=1)
            wnz = (sub > 0.0).sum(axis=1).astype(np.float64)
            denom = max(float(eff_w), 1.0)
            rmean = wsum / denom
            rmean32 = rmean.astype(np.float32)
            rmean_cache[w] = rmean32
            var = np.clip(wsum2 / denom - rmean * rmean, 0.0, None)
            rstd = np.sqrt(var) if eff_w >= 2 else np.zeros(s_len, dtype=np.float64)
            sale_prob = wnz / denom
            avg_nz = np.where(wnz > 0.0, wsum / np.maximum(wnz, 1.0), 0.0)

            X[:, c] = rmean32
            X[:, c + 1] = rstd.astype(np.float32)
            X[:, c + 2] = wnz.astype(np.float32)
            X[:, c + 3] = sale_prob.astype(np.float32)
            X[:, c + 4] = avg_nz.astype(np.float32)
            c += 5

        days_since = np.where(self.last_pos_idx >= 0, self.step_abs_idx - self.last_pos_idx, 9999)
        X[:, c] = np.clip(days_since, 0, 9999).astype(np.float32)
        X[:, c + 1] = self.last_nz_qty
        c += 2

        exp_denom = max(float(self.step_abs_idx), 1.0)
        X[:, c] = (self.exp_sum / exp_denom).astype(np.float32)
        X[:, c + 1] = (self.exp_nz / exp_denom).astype(np.float32)
        cr_size = np.where(self.exp_nz > 0.0, self.exp_sum / np.maximum(self.exp_nz, 1.0), 0.0).astype(np.float32)
        cr_int = np.where(
            self.exp_nz >= 2.0,
            (self.last_pos_idx - self.first_pos_idx).astype(np.float64) / np.maximum(self.exp_nz - 1.0, 1.0),
            9999.0,
        ).astype(np.float32)
        cr_rate = np.where(self.exp_nz >= 2.0, cr_size / np.maximum(cr_int, 1e-6), 0.0).astype(np.float32)
        X[:, c + 2] = cr_size
        X[:, c + 3] = cr_int
        X[:, c + 4] = cr_rate
        c += 5

        p_lag1 = self.price_buf[:, -1] if k_len >= 1 else np.zeros(s_len, dtype=np.float32)
        p_lag7 = self.price_buf[:, -7] if k_len >= 7 else np.zeros(s_len, dtype=np.float32)
        p_lag8 = self.price_buf[:, -8] if k_len >= 8 else np.zeros(s_len, dtype=np.float32)
        p_chg7 = (p_lag1 - p_lag8) if self.step_abs_idx > 8 else np.zeros(s_len, dtype=np.float32)
        eff_28 = min(28, k_len)
        p_rmean28 = self.price_buf[:, -eff_28:].astype(np.float64).mean(axis=1).astype(np.float32)
        m_lag1 = self.margin_buf[:, -1] if k_len >= 1 else np.zeros(s_len, dtype=np.float32)
        m_rmean28 = self.margin_buf[:, -eff_28:].astype(np.float64).mean(axis=1).astype(np.float32)
        X[:, c] = p_lag1
        X[:, c + 1] = p_lag7
        X[:, c + 2] = p_chg7
        X[:, c + 3] = p_rmean28
        X[:, c + 4] = m_lag1
        X[:, c + 5] = m_rmean28
        c += 6

        for ai in range(len(EWMA_ALPHAS)):
            X[:, c] = self.ewma_state[ai]
            c += 1

        eps = np.float32(1e-3)
        X[:, c] = np.clip(rmean_cache[7] / (rmean_cache[28] + eps), 0.0, 20.0).astype(np.float32)
        X[:, c + 1] = np.clip(rmean_cache[28] / (rmean_cache[84] + eps), 0.0, 20.0).astype(np.float32)
        X[:, c + 2] = np.clip(rmean_cache[28] / (rmean_cache[365] + eps), 0.0, 20.0).astype(np.float32)
        c += 3

        eff_7 = min(7, k_len)
        st_r7 = float(self.store_buf[-eff_7:].mean())
        st_r28 = float(self.store_buf[-eff_28:].mean())
        tier_r28 = self.tier_daily_buf[:, -eff_28:].mean(axis=1).astype(np.float32)
        lag_tiers = np.searchsorted(np.asarray(self.price_quartile_edges, dtype=np.float32), p_lag1, side="right")
        peer_r28 = tier_r28[lag_tiers]

        X[:, c] = st_r7
        X[:, c + 1] = st_r28
        X[:, c + 2] = (rmean_cache[28] / (np.float32(st_r28) + eps)).astype(np.float32)
        X[:, c + 3] = peer_r28
        X[:, c + 4] = np.clip(rmean_cache[28] / (peer_r28 + eps), 0.0, 20.0).astype(np.float32)
        c += 5

        assert c == len(FEATURE_NAMES)
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    def append_prediction(self, y_pred: np.ndarray) -> None:
        yp = np.clip(y_pred.astype(np.float32), 0.0, None)
        self.y_buf = np.concatenate([self.y_buf, yp[:, None]], axis=1)[:, -self.history_keep :]
        self.price_buf = np.concatenate([self.price_buf, self.last_price[:, None]], axis=1)[:, -self.history_keep :]
        self.margin_buf = np.concatenate([self.margin_buf, self.last_margin[:, None]], axis=1)[:, -self.history_keep :]
        self.store_buf = np.concatenate([self.store_buf, [float(yp.astype(np.float64).sum())]])[-self.history_keep :]

        tiers = np.searchsorted(np.asarray(self.price_quartile_edges, dtype=np.float32), self.last_price, side="right")
        cnt = np.bincount(tiers, minlength=4).astype(np.float64)
        sm = np.bincount(tiers, weights=yp.astype(np.float64), minlength=4)
        new_tier_col = np.where(cnt > 0.0, sm / np.maximum(cnt, 1.0), 0.0)[:, None]
        self.tier_daily_buf = np.concatenate([self.tier_daily_buf, new_tier_col], axis=1)[:, -self.history_keep :]

        for ai, (_, alpha) in enumerate(EWMA_ALPHAS):
            self.ewma_state[ai] = np.float32(alpha) * yp + np.float32(1.0 - alpha) * self.ewma_state[ai]

        idx = self.step_abs_idx
        self.exp_sum += yp.astype(np.float64)
        pos = yp > 0.0
        self.exp_nz += pos.astype(np.float64)
        self.first_pos_idx = np.where(pos & (self.first_pos_idx > idx), idx, self.first_pos_idx)
        self.last_pos_idx = np.where(pos, idx, self.last_pos_idx)
        self.last_nz_qty = np.where(pos, yp, self.last_nz_qty)
        self.step_abs_idx += 1


def extract_origin_history_and_dow(
    proc_panel: ProcessedPanel,
    history_keep: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frozen-origin (origin_hist [S, 55], origin_dow_means [S, 6]) strictly from proc_panel."""
    state = RecursiveFeatureState.from_processed_panel(proc_panel, history_keep=history_keep)
    dummy_date = proc_panel.dates[-1] + np.timedelta64(1, "D")
    origin_hist = state.extract_step_features(dummy_date)[:, len(CALENDAR_FEATURES) :].copy()

    dows = pd.to_datetime(proc_panel.dates).dayofweek.to_numpy()
    s_len = proc_panel.n_skus
    dow_means = np.zeros((s_len, 6), dtype=np.float32)
    y64 = proc_panel.y.astype(np.float64)
    for d in range(6):
        mask = dows == d
        if mask.any():
            dow_means[:, d] = y64[:, mask].mean(axis=1).astype(np.float32)
    return origin_hist, dow_means
