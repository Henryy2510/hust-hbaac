"""Strictly causal price/cost preprocessing (fit on train only, zero .bfill())."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data import PanelData


@dataclass
class ProcessedPanel:
    dates: np.ndarray  # datetime64[D], shape (T,)
    skus: np.ndarray  # str, shape (S,)
    y: np.ndarray  # float32, shape (S, T)
    profit: np.ndarray  # float32, shape (S, T)
    unit_price: np.ndarray  # float32, shape (S, T), finite & capped
    unit_cost: np.ndarray  # float32, shape (S, T), finite & capped
    margin_pct: np.ndarray  # float32, shape (S, T), finite & clipped
    price_quartile_edges: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def n_skus(self) -> int:
        return int(self.skus.shape[0])

    @property
    def n_dates(self) -> int:
        return int(self.dates.shape[0])

    def slice_dates(self, start_idx: int, end_idx: int) -> "ProcessedPanel":
        return ProcessedPanel(
            dates=self.dates[start_idx:end_idx].copy(),
            skus=self.skus.copy(),
            y=self.y[:, start_idx:end_idx].copy(),
            profit=self.profit[:, start_idx:end_idx].copy(),
            unit_price=self.unit_price[:, start_idx:end_idx].copy(),
            unit_cost=self.unit_cost[:, start_idx:end_idx].copy(),
            margin_pct=self.margin_pct[:, start_idx:end_idx].copy(),
            price_quartile_edges=self.price_quartile_edges,
        )


def _forward_fill_2d(arr: np.ndarray, init_last: np.ndarray | None, fallback: float) -> np.ndarray:
    """Strictly causal left-to-right forward-fill along axis 1 (no bfill ever)."""
    s_len, t_len = arr.shape
    out = arr.astype(np.float32, copy=True)
    out[out <= 0.0] = np.nan

    if t_len == 0:
        return out

    seed = np.full(s_len, np.float32(fallback), dtype=np.float32)
    if init_last is not None:
        valid_init = np.isfinite(init_last) & (init_last > 0.0)
        seed[valid_init] = init_last[valid_init].astype(np.float32)

    valid = np.isfinite(out)
    col_idx = np.arange(t_len, dtype=np.int32)[None, :]
    last_valid_idx = np.maximum.accumulate(np.where(valid, col_idx, -1), axis=1)

    has_prev = last_valid_idx >= 0
    row_idx = np.arange(s_len, dtype=np.int32)[:, None]
    filled = np.where(has_prev, out[row_idx, np.clip(last_valid_idx, 0, t_len - 1)], seed[:, None])
    return filled.astype(np.float32)


class CausalPricePreprocessor:
    """Fits medians, outlier caps, and price-tier quartiles strictly on train_panel."""

    def __init__(self, low_q: float = 0.001, high_q: float = 0.999) -> None:
        self.low_q = float(low_q)
        self.high_q = float(high_q)
        self.price_median_: float = 0.0
        self.cost_median_: float = 0.0
        self.price_lo_: float = 0.0
        self.price_hi_: float = 0.0
        self.cost_lo_: float = 0.0
        self.cost_hi_: float = 0.0
        self.price_quartile_edges_: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._fitted: bool = False

    def fit(self, train_panel: PanelData) -> "CausalPricePreprocessor":
        p_vals = train_panel.unit_price
        p_pos = p_vals[np.isfinite(p_vals) & (p_vals > 0.0)]
        c_vals = train_panel.unit_cost
        c_pos = c_vals[np.isfinite(c_vals) & (c_vals > 0.0)]

        if p_pos.size == 0:
            self.price_median_ = 0.0
            self.price_lo_ = 0.0
            self.price_hi_ = 0.0
            self.price_quartile_edges_ = (0.0, 0.0, 0.0)
        else:
            self.price_median_ = float(np.median(p_pos))
            self.price_lo_ = float(np.quantile(p_pos, self.low_q))
            self.price_hi_ = float(np.quantile(p_pos, self.high_q))
            q25, q50, q75 = np.quantile(p_pos, [0.25, 0.50, 0.75])
            self.price_quartile_edges_ = (float(q25), float(q50), float(q75))

        if c_pos.size == 0:
            self.cost_median_ = 0.0
            self.cost_lo_ = 0.0
            self.cost_hi_ = 0.0
        else:
            self.cost_median_ = float(np.median(c_pos))
            self.cost_lo_ = float(np.quantile(c_pos, self.low_q))
            self.cost_hi_ = float(np.quantile(c_pos, self.high_q))

        self._fitted = True
        return self

    def transform(
        self,
        panel: PanelData,
        init_last_price: np.ndarray | None = None,
        init_last_cost: np.ndarray | None = None,
    ) -> ProcessedPanel:
        if not self._fitted:
            raise RuntimeError("CausalPricePreprocessor must be fitted before calling transform().")

        price_ff = _forward_fill_2d(panel.unit_price, init_last_price, self.price_median_)
        cost_ff = _forward_fill_2d(panel.unit_cost, init_last_cost, self.cost_median_)

        price_cap = np.clip(price_ff, self.price_lo_, self.price_hi_).astype(np.float32)
        cost_cap = np.clip(cost_ff, self.cost_lo_, self.cost_hi_).astype(np.float32)

        denom = np.where(price_cap > 0.0, price_cap, np.nan)
        margin_pct = np.nan_to_num((price_cap - cost_cap) / denom, nan=0.0, posinf=0.0, neginf=0.0)
        margin_pct = np.clip(margin_pct, -5.0, 1.0).astype(np.float32)

        return ProcessedPanel(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.astype(np.float32, copy=True),
            profit=panel.profit.astype(np.float32, copy=True),
            unit_price=price_cap,
            unit_cost=cost_cap,
            margin_pct=margin_pct,
            price_quartile_edges=self.price_quartile_edges_,
        )
