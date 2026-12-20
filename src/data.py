"""Raw transaction ingestion, dense 2D panel construction, and DEV/TEST split isolation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path

RAW_FLOAT_COLS = ["Quantity", "UnitPrice", "SalesAmount", "Unit Cost", "Cost Amount"]
RAW_USECOLS = ["Date", "ItemCode"] + RAW_FLOAT_COLS


@dataclass
class PanelData:
    """Compact 2D SKU-by-business-day panel.

    All 2D arrays have shape (n_skus, n_dates) in float32.
    unit_price and unit_cost contain NaN on days without a positive-price/cost sale.
    """

    dates: np.ndarray  # datetime64[D], shape (T,)
    skus: np.ndarray  # str object/unicode array, shape (S,)
    y: np.ndarray  # float32, shape (S, T), clipped >= 0
    profit: np.ndarray  # float32, shape (S, T), net SalesAmount - CostAmount
    unit_price: np.ndarray  # float32, shape (S, T), NaN if unavailable/non-positive
    unit_cost: np.ndarray  # float32, shape (S, T), NaN if unavailable/non-positive

    @property
    def n_skus(self) -> int:
        return int(self.skus.shape[0])

    @property
    def n_dates(self) -> int:
        return int(self.dates.shape[0])

    def slice_dates(self, start_idx: int, end_idx: int) -> "PanelData":
        return PanelData(
            dates=self.dates[start_idx:end_idx].copy(),
            skus=self.skus.copy(),
            y=self.y[:, start_idx:end_idx].copy(),
            profit=self.profit[:, start_idx:end_idx].copy(),
            unit_price=self.unit_price[:, start_idx:end_idx].copy(),
            unit_cost=self.unit_cost[:, start_idx:end_idx].copy(),
        )

    def slice_skus(self, indices: np.ndarray) -> "PanelData":
        return PanelData(
            dates=self.dates.copy(),
            skus=self.skus[indices].copy(),
            y=self.y[indices].copy(),
            profit=self.profit[indices].copy(),
            unit_price=self.unit_price[indices].copy(),
            unit_cost=self.unit_cost[indices].copy(),
        )

    def mask_dates(self, mask: np.ndarray) -> "PanelData":
        return PanelData(
            dates=self.dates[mask].copy(),
            skus=self.skus.copy(),
            y=self.y[:, mask].copy(),
            profit=self.profit[:, mask].copy(),
            unit_price=self.unit_price[:, mask].copy(),
            unit_cost=self.unit_cost[:, mask].copy(),
        )


def parse_comma_float(series: pd.Series) -> np.ndarray:
    """Convert comma-decimal strings (e.g. '131818,1818') to float32."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
        .astype("float32")
        .to_numpy()
    )


def load_raw_transactions(path: str | Path) -> pd.DataFrame:
    """Load raw train.csv directly and parse comma-decimal numeric columns."""
    p = Path(path)
    df = pd.read_csv(
        p,
        usecols=RAW_USECOLS,
        dtype={"ItemCode": str},
        parse_dates=["Date"],
        low_memory=False,
    )
    df["Date"] = df["Date"].dt.normalize()
    for col in RAW_FLOAT_COLS:
        df[col] = parse_comma_float(df[col])
    return df


def aggregate_daily_dense(
    df_raw: pd.DataFrame,
    skus: np.ndarray | None = None,
) -> tuple[PanelData, pd.DataFrame]:
    """Aggregate raw line-level transactions into a dense 2D business-day PanelData.

    Returns (panel, daily_df) where daily_df contains only observed (Date, ItemCode) rows.
    """
    work = df_raw[["Date", "ItemCode", "Quantity", "UnitPrice", "SalesAmount", "Unit Cost", "Cost Amount"]].copy()
    qty = work["Quantity"].to_numpy(dtype=np.float32)
    up_abs = np.abs(work["UnitPrice"].to_numpy(dtype=np.float32))
    uc_abs = np.abs(work["Unit Cost"].to_numpy(dtype=np.float32))

    # Extract positive-sale unit price & cost only; returns affect net Qty/Sales/Cost sums.
    work["UnitPrice_pos"] = np.where((qty > 0) & (up_abs > 0), up_abs, np.nan).astype(np.float32)
    work["UnitCost_pos"] = np.where((qty > 0) & (uc_abs > 0), uc_abs, np.nan).astype(np.float32)

    daily = (
        work.groupby(["Date", "ItemCode"], observed=True, as_index=False)
        .agg(
            Quantity=("Quantity", "sum"),
            SalesAmount=("SalesAmount", "sum"),
            CostAmount=("Cost Amount", "sum"),
            UnitPrice=("UnitPrice_pos", "mean"),
            UnitCost=("UnitCost_pos", "mean"),
        )
        .sort_values(["ItemCode", "Date"])
        .reset_index(drop=True)
    )
    daily["y"] = daily["Quantity"].clip(lower=0.0).astype(np.float32)
    daily["profit"] = (daily["SalesAmount"] - daily["CostAmount"]).astype(np.float32)

    if skus is None:
        sku_arr = np.sort(daily["ItemCode"].astype(str).unique())
    else:
        sku_arr = np.asarray(skus, dtype=str)

    date_arr = np.sort(daily["Date"].to_numpy(dtype="datetime64[D]"))
    date_arr = np.unique(date_arr)

    n_skus = sku_arr.shape[0]
    n_dates = date_arr.shape[0]

    sku_to_idx = pd.Index(sku_arr)
    date_to_idx = pd.Index(date_arr)

    s_idx = sku_to_idx.get_indexer(daily["ItemCode"].astype(str))
    d_idx = date_to_idx.get_indexer(daily["Date"].to_numpy(dtype="datetime64[D]"))
    valid = (s_idx >= 0) & (d_idx >= 0)
    s_idx = s_idx[valid]
    d_idx = d_idx[valid]

    y = np.zeros((n_skus, n_dates), dtype=np.float32)
    profit = np.zeros((n_skus, n_dates), dtype=np.float32)
    unit_price = np.full((n_skus, n_dates), np.nan, dtype=np.float32)
    unit_cost = np.full((n_skus, n_dates), np.nan, dtype=np.float32)

    y[s_idx, d_idx] = daily["y"].to_numpy(dtype=np.float32)[valid]
    profit[s_idx, d_idx] = daily["profit"].to_numpy(dtype=np.float32)[valid]
    unit_price[s_idx, d_idx] = daily["UnitPrice"].to_numpy(dtype=np.float32)[valid]
    unit_cost[s_idx, d_idx] = daily["UnitCost"].to_numpy(dtype=np.float32)[valid]

    panel = PanelData(
        dates=date_arr,
        skus=sku_arr,
        y=y,
        profit=profit,
        unit_price=unit_price,
        unit_cost=unit_cost,
    )
    return panel, daily


def build_calendar_target_matrix(
    panel: PanelData,
    start_date: str | np.datetime64,
    end_date: str | np.datetime64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cal_dates, y_cal, open_mask) over every calendar day in [start_date, end_date]."""
    cal_dates = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="D").to_numpy(dtype="datetime64[D]")
    n_skus = panel.n_skus
    n_cal = cal_dates.shape[0]
    y_cal = np.zeros((n_skus, n_cal), dtype=np.float32)
    open_mask = np.zeros(n_cal, dtype=bool)

    panel_idx = pd.Index(panel.dates)
    pos = panel_idx.get_indexer(cal_dates)
    present = pos >= 0
    open_mask[present] = True
    y_cal[:, present] = panel.y[:, pos[present]]
    return cal_dates, y_cal, open_mask


def save_panel_npz(panel: PanelData, path: str | Path, compressed: bool = False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    saver(
        p,
        dates=panel.dates.astype("datetime64[D]"),
        skus=panel.skus.astype("U"),
        y=panel.y.astype(np.float32),
        profit=panel.profit.astype(np.float32),
        unit_price=panel.unit_price.astype(np.float32),
        unit_cost=panel.unit_cost.astype(np.float32),
    )


def load_panel_npz(path: str | Path) -> PanelData:
    with np.load(Path(path), allow_pickle=False) as z:
        return PanelData(
            dates=z["dates"].astype("datetime64[D]"),
            skus=z["skus"].astype(str),
            y=z["y"].astype(np.float32),
            profit=z["profit"].astype(np.float32),
            unit_price=z["unit_price"].astype(np.float32),
            unit_cost=z["unit_cost"].astype(np.float32),
        )


def prepare_dev_test_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read raw train.csv once and physically isolate DEV vs locked TEST `.npz` artifacts."""
    raw_path = resolve_path(cfg["paths"]["raw_train"])
    dev_path = resolve_path(cfg["paths"]["dev_panel"])
    test_path = resolve_path(cfg["paths"]["test_locked"])
    sub_path = resolve_path(cfg["paths"]["sample_submission"])

    dev_end = np.datetime64(cfg["split"]["dev_end"], "D")
    test_start = np.datetime64(cfg["split"]["test_start"], "D")
    test_end = np.datetime64(cfg["split"]["test_end"], "D")

    df_raw = load_raw_transactions(raw_path)
    sample_sub = pd.read_csv(sub_path, usecols=["id"])
    # Safe suffix stripping even if SKUs contained underscores.
    sub_skus = sorted(
        {
            rid[: -len("_validation")] if rid.endswith("_validation") else rid[: -len("_evaluation")]
            for rid in sample_sub["id"].astype(str)
        }
    )
    all_skus = np.array(sorted(set(df_raw["ItemCode"].astype(str).unique()) | set(sub_skus)), dtype=str)

    full_panel, _ = aggregate_daily_dense(df_raw, skus=all_skus)

    dev_mask = full_panel.dates <= dev_end
    dev_panel = full_panel.mask_dates(dev_mask)
    assert dev_panel.dates.max() <= dev_end, "DEV panel leaked past dev_end"

    cal_dates, y_test_cal, test_open_mask = build_calendar_target_matrix(full_panel, test_start, test_end)
    assert cal_dates.shape[0] == int(cfg["split"]["horizon_days"])

    save_panel_npz(dev_panel, dev_path, compressed=False)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        test_path,
        dates=cal_dates.astype("datetime64[D]"),
        skus=full_panel.skus.astype("U"),
        y_cal=y_test_cal.astype(np.float32),
        open_mask=test_open_mask,
    )

    n_raw_dev = int((df_raw["Date"].to_numpy(dtype="datetime64[D]") <= dev_end).sum())
    n_raw_test = int((df_raw["Date"].to_numpy(dtype="datetime64[D]") >= test_start).sum())
    assert n_raw_dev + n_raw_test == len(df_raw), "Split row count mismatch"

    return {
        "raw_rows_total": int(len(df_raw)),
        "raw_rows_dev": n_raw_dev,
        "raw_rows_test": n_raw_test,
        "n_skus": int(all_skus.shape[0]),
        "n_sample_sub_rows": int(len(sample_sub)),
        "dev_business_days": int(dev_panel.n_dates),
        "dev_date_min": str(dev_panel.dates.min()),
        "dev_date_max": str(dev_panel.dates.max()),
        "test_calendar_days": int(cal_dates.shape[0]),
        "test_open_days": int(test_open_mask.sum()),
        "test_date_min": str(cal_dates.min()),
        "test_date_max": str(cal_dates.max()),
    }


def load_dev_panel(cfg: dict[str, Any]) -> PanelData:
    """Load isolated DEV panel and hard-assert max_date <= dev_end."""
    dev_path = resolve_path(cfg["paths"]["dev_panel"])
    if not dev_path.exists():
        raise FileNotFoundError(f"DEV panel missing at {dev_path}. Run `python -m src.eda_dev` first.")
    panel = load_panel_npz(dev_path)
    dev_end = np.datetime64(cfg["split"]["dev_end"], "D")
    assert panel.dates.max() <= dev_end, (
        f"Holdout leakage detected in DEV panel: max_date={panel.dates.max()} > dev_end={dev_end}"
    )
    return panel
