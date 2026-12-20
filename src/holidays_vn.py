"""Deterministic Vietnam statutory public holiday calendar (Labor Code Article 112 / MOLISA)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Exact statutory closed dates across 2021-2026 (no ad-hoc closures).
_HOLIDAY_STRINGS: tuple[str, ...] = (
    # New Year's Day (01/01)
    "2021-01-01",
    "2022-01-01",
    "2023-01-01",
    "2024-01-01",
    "2025-01-01",
    "2026-01-01",
    # Tet Nguyen Dan core statutory breaks
    "2021-02-10", "2021-02-11", "2021-02-12", "2021-02-13", "2021-02-14", "2021-02-15", "2021-02-16",
    "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03", "2022-02-04", "2022-02-05",
    "2023-01-20", "2023-01-21", "2023-01-22", "2023-01-23", "2023-01-24", "2023-01-25", "2023-01-26",
    "2024-02-08", "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12", "2024-02-13", "2024-02-14",
    "2025-01-25", "2025-01-26", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31", "2025-02-01", "2025-02-02",
    "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-21", "2026-02-22",
    # Hung Kings' Commemoration Day (10/3 Lunar + Monday comp if Sunday)
    "2021-04-21",
    "2022-04-10", "2022-04-11",
    "2023-04-29",
    "2024-04-18",
    "2025-04-07",
    "2026-04-26", "2026-04-27",
    # Reunification Day (04/30) & International Labor Day (05/01) + comp days
    "2021-04-30", "2021-05-01",
    "2022-04-30", "2022-05-01", "2022-05-02",
    "2023-04-30", "2023-05-01", "2023-05-02",
    "2024-04-30", "2024-05-01",
    "2025-04-30", "2025-05-01",
    "2026-04-30", "2026-05-01",
    # National Day (09/02) — conservative core day only
    "2021-09-02",
    "2022-09-02",
    "2023-09-02",
    "2024-09-02",
    "2025-09-02",
    "2026-09-02",
)

VN_STATUTORY_CLOSED_DATES: np.ndarray = np.sort(
    np.unique(np.array(_HOLIDAY_STRINGS, dtype="datetime64[D]"))
)
VN_STATUTORY_CLOSED_SET: frozenset[str] = frozenset(_HOLIDAY_STRINGS)


def is_closed_calendar_day(
    dates: np.ndarray | pd.DatetimeIndex | pd.Timestamp | np.datetime64 | str,
    sunday_closed: bool = True,
    vn_holiday_closed: bool = True,
) -> np.ndarray:
    """Return boolean mask indicating closed days (Sunday and/or VN statutory holidays)."""
    arr = np.atleast_1d(np.asarray(pd.to_datetime(dates).to_numpy(dtype="datetime64[D]")))
    closed = np.zeros(arr.shape[0], dtype=bool)
    if sunday_closed:
        closed |= pd.to_datetime(arr).dayofweek.to_numpy() == 6
    if vn_holiday_closed:
        closed |= np.isin(arr, VN_STATUTORY_CLOSED_DATES)
    return closed


def holiday_calendar_features(dates: np.ndarray) -> np.ndarray:
    """Return (T, 3) float32 array: [is_vn_holiday, days_since_prev_holiday, days_to_next_holiday]."""
    arr = np.asarray(pd.to_datetime(dates).to_numpy(dtype="datetime64[D]"))
    hol = VN_STATUTORY_CLOSED_DATES

    is_hol = np.isin(arr, hol).astype(np.float32)

    # Vectorized searchsorted for exact distance to previous and next statutory holiday
    arr_i = arr.astype(np.int64)
    hol_i = hol.astype(np.int64)

    # Previous holiday <= d
    idx_prev = np.searchsorted(hol_i, arr_i, side="right") - 1
    has_prev = idx_prev >= 0
    days_since = np.where(has_prev, arr_i - hol_i[np.clip(idx_prev, 0, len(hol_i) - 1)], 60)
    days_since = np.clip(days_since, 0, 60).astype(np.float32)

    # Next holiday >= d
    idx_next = np.searchsorted(hol_i, arr_i, side="left")
    has_next = idx_next < len(hol_i)
    days_to = np.where(has_next, hol_i[np.clip(idx_next, 0, len(hol_i) - 1)] - arr_i, 60)
    days_to = np.clip(days_to, 0, 60).astype(np.float32)

    return np.column_stack([is_hol, days_since, days_to]).astype(np.float32)
