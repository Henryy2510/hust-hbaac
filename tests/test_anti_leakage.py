"""Unit tests for strict point-in-time causality and zero data leakage."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.config import FORBIDDEN_COLUMNS
from src.data import PanelData
from src.features import (
    FEATURE_NAMES,
    RecursiveFeatureState,
    build_direct_eval_from_origin,
    build_direct_training_matrix,
    build_feature_tensor,
)
from src.preprocess import CausalPricePreprocessor


def _make_synthetic_panel(n_skus: int = 8, n_days: int = 120, seed: int = 7) -> PanelData:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B").to_numpy(dtype="datetime64[D]")
    skus = np.array([f"SKU_{i:03d}" for i in range(n_skus)], dtype=str)
    active = rng.random((n_skus, n_days)) < 0.35
    y = np.where(active, rng.integers(1, 20, size=(n_skus, n_days)).astype(np.float32), 0.0).astype(np.float32)
    unit_price = np.where(active, rng.uniform(50.0, 200.0, size=(n_skus, n_days)).astype(np.float32), np.nan).astype(np.float32)
    unit_cost = np.where(active, unit_price * rng.uniform(0.4, 0.8, size=(n_skus, n_days)).astype(np.float32), np.nan).astype(np.float32)
    profit = (y * np.nan_to_num(unit_price - unit_cost, nan=0.0)).astype(np.float32)
    return PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=unit_price, unit_cost=unit_cost)


class TestAntiLeakage(unittest.TestCase):
    def test_forbidden_columns_excluded(self) -> None:
        overlap = set(FEATURE_NAMES).intersection(FORBIDDEN_COLUMNS)
        self.assertEqual(overlap, set(), f"Forbidden columns leaked into FEATURE_NAMES: {overlap}")

    def test_same_day_perturbation_invariance(self) -> None:
        panel = _make_synthetic_panel(n_skus=6, n_days=100, seed=11)
        prep = CausalPricePreprocessor().fit(panel)
        proc_base = prep.transform(panel)
        feats_base = build_feature_tensor(proc_base)

        t_target = 65
        panel_mut = PanelData(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.copy(),
            profit=panel.profit.copy(),
            unit_price=panel.unit_price.copy(),
            unit_cost=panel.unit_cost.copy(),
        )
        panel_mut.y[:, t_target] += 1e6
        panel_mut.profit[:, t_target] += 1e6
        panel_mut.unit_price[:, t_target] = 1e6
        panel_mut.unit_cost[:, t_target] = 5e5

        proc_mut = prep.transform(panel_mut)
        feats_mut = build_feature_tensor(proc_mut)

        diff = np.abs(feats_base[:, t_target, :] - feats_mut[:, t_target, :])
        self.assertEqual(float(np.max(diff)), 0.0)

    def test_truncation_lookahead_invariance(self) -> None:
        panel = _make_synthetic_panel(n_skus=8, n_days=130, seed=23)
        cutoff = 90
        prep = CausalPricePreprocessor().fit(panel.slice_dates(0, cutoff))
        proc_full = prep.transform(panel)
        proc_trunc = prep.transform(panel.slice_dates(0, cutoff))

        feats_full = build_feature_tensor(proc_full)[:, :cutoff, :]
        feats_trunc = build_feature_tensor(proc_trunc)

        max_diff = float(np.max(np.abs(feats_full - feats_trunc)))
        self.assertLess(max_diff, 1e-12)

    def test_test_corruption_invariance(self) -> None:
        panel = _make_synthetic_panel(n_skus=8, n_days=120, seed=31)
        split_t = 80

        panel_corrupt = PanelData(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.copy(),
            profit=panel.profit.copy(),
            unit_price=panel.unit_price.copy(),
            unit_cost=panel.unit_cost.copy(),
        )
        panel_corrupt.y[:, split_t:] = 1e9
        panel_corrupt.unit_price[:, split_t:] = 1e9
        panel_corrupt.unit_cost[:, split_t:] = 1e9

        prep_clean = CausalPricePreprocessor().fit(panel.slice_dates(0, split_t))
        prep_corrupt = CausalPricePreprocessor().fit(panel_corrupt.slice_dates(0, split_t))

        self.assertEqual(prep_clean.price_median_, prep_corrupt.price_median_)
        self.assertEqual(prep_clean.cost_median_, prep_corrupt.cost_median_)
        self.assertEqual(prep_clean.price_lo_, prep_corrupt.price_lo_)
        self.assertEqual(prep_clean.price_hi_, prep_corrupt.price_hi_)
        self.assertEqual(prep_clean.cost_lo_, prep_corrupt.cost_lo_)
        self.assertEqual(prep_clean.cost_hi_, prep_corrupt.cost_hi_)
        self.assertEqual(prep_clean.price_quartile_edges_, prep_corrupt.price_quartile_edges_)

        feats_clean = build_feature_tensor(prep_clean.transform(panel.slice_dates(0, split_t)))
        feats_corrupt = build_feature_tensor(prep_corrupt.transform(panel_corrupt.slice_dates(0, split_t)))
        np.testing.assert_array_equal(feats_clean, feats_corrupt)

    def test_no_bfill_leading_price_uses_train_median(self) -> None:
        dates = pd.date_range("2024-01-01", periods=10, freq="D").to_numpy(dtype="datetime64[D]")
        skus = np.array(["A", "B"], dtype=str)
        y = np.ones((2, 10), dtype=np.float32)
        profit = np.ones((2, 10), dtype=np.float32)
        unit_price = np.array(
            [
                [np.nan, np.nan, np.nan, np.nan, np.nan, 500.0, 510.0, 520.0, 530.0, 540.0],
                [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            ],
            dtype=np.float32,
        )
        unit_cost = unit_price * 0.5
        panel = PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=unit_price, unit_cost=unit_cost)
        prep = CausalPricePreprocessor().fit(panel)
        proc = prep.transform(panel)

        # Leading NaNs for SKU A must equal train median (100.0), NEVER future 500.0.
        np.testing.assert_allclose(proc.unit_price[0, :5], prep.price_median_, rtol=0, atol=1e-5)
        self.assertFalse(np.any(np.isclose(proc.unit_price[0, :5], 500.0)))
        self.assertAlmostEqual(float(proc.unit_price[0, 5]), 500.0, places=3)

    def test_recursive_step_matches_batch_features(self) -> None:
        panel = _make_synthetic_panel(n_skus=6, n_days=410, seed=42)
        cutoff = 395
        prep = CausalPricePreprocessor().fit(panel.slice_dates(0, cutoff))
        proc_full = prep.transform(panel)
        # Recursive state uses frozen last-known prices from cutoff (future prices unknown during forecast).
        # Verify with constant prices after cutoff so comparison isolates feature parity cleanly.
        panel_const_p = PanelData(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.copy(),
            profit=panel.profit.copy(),
            unit_price=panel.unit_price.copy(),
            unit_cost=panel.unit_cost.copy(),
        )
        panel_const_p.unit_price[:, cutoff:] = np.nan
        panel_const_p.unit_cost[:, cutoff:] = np.nan
        proc_batch = prep.transform(panel_const_p)
        batch_feats = build_feature_tensor(proc_batch)

        state = RecursiveFeatureState.from_processed_panel(proc_batch.slice_dates(0, cutoff), history_keep=400)
        for step_offset in range(panel.n_dates - cutoff):
            t_idx = cutoff + step_offset
            step_date = panel.dates[t_idx]
            X_step = state.extract_step_features(step_date)
            np.testing.assert_allclose(X_step, batch_feats[:, t_idx, :], rtol=1e-4, atol=1e-4)
            state.append_prediction(panel.y[:, t_idx])

    def test_direct_horizon_strict_causality(self) -> None:
        panel = _make_synthetic_panel(n_skus=6, n_days=120, seed=55)
        prep = CausalPricePreprocessor().fit(panel.slice_dates(0, 80))
        proc_base = prep.transform(panel)

        leads = (5, 15)
        t_start, t_end = 50, 90
        X_base, y_base, _ = build_direct_training_matrix(
            proc_base, t_start, t_end, leads=leads, stride=20, sku_chunk_size=3
        )
        # Check target t=70, lead h=15 -> max allowed history index is 70 - 15 = 55
        # Corrupt panel strictly at index >= 56 (including target day 70 itself!)
        panel_mut = PanelData(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.copy(),
            profit=panel.profit.copy(),
            unit_price=panel.unit_price.copy(),
            unit_cost=panel.unit_cost.copy(),
        )
        panel_mut.y[:, 56:] += 1e5
        panel_mut.unit_price[:, 56:] = 1e6
        panel_mut.unit_cost[:, 56:] = 5e5
        proc_mut = prep.transform(panel_mut)
        X_mut, _, _ = build_direct_training_matrix(
            proc_mut, t_start, t_end, leads=leads, stride=20, sku_chunk_size=3
        )

        # Pair layout inside each chunk of k=3 SKUs: target_indices=[50, 70] -> lead=15 (p_idx=1), ti=1 (t=70) -> pair_pos=3
        n_targets = 2
        n_leads = 2
        n_pairs = n_targets * n_leads
        for c0 in (0, 3):
            r0 = c0 * n_pairs + (1 * n_targets + 1) * 3
            r1 = r0 + 3
            np.testing.assert_array_equal(X_base[r0:r1], X_mut[r0:r1])
            self.assertEqual(float(X_base[r0, -1]), 15.0)
        # Sanity: check horizon column matches 15.0 (last col) and base label array stays finite
        self.assertTrue(np.isfinite(y_base).all())

    def test_direct_eval_origin_ignores_es_history(self) -> None:
        panel = _make_synthetic_panel(n_skus=6, n_days=100, seed=66)
        origin = 75
        prep = CausalPricePreprocessor().fit(panel.slice_dates(0, origin))
        proc_base = prep.transform(panel)

        panel_mut = PanelData(
            dates=panel.dates.copy(),
            skus=panel.skus.copy(),
            y=panel.y.copy(),
            profit=panel.profit.copy(),
            unit_price=panel.unit_price.copy(),
            unit_cost=panel.unit_cost.copy(),
        )
        panel_mut.y[:, origin:] += 1e6
        panel_mut.unit_price[:, origin:] = 1e6
        panel_mut.unit_cost[:, origin:] = 5e5
        proc_mut = prep.transform(panel_mut)

        X_es_base, _, _ = build_direct_eval_from_origin(proc_base, origin, 100, sku_chunk_size=3)
        X_es_mut, _, _ = build_direct_eval_from_origin(proc_mut, origin, 100, sku_chunk_size=3)
        np.testing.assert_array_equal(X_es_base, X_es_mut)


if __name__ == "__main__":
    unittest.main()
