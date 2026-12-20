"""Unit tests for NumPy-vs-Pandas feature parity, WRMSSE math, and safe submission ID parsing."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data import PanelData
from src.features import FEATURE_NAMES, build_feature_tensor, build_training_matrix
from src.metrics import (
    build_wrmsse_artifacts,
    evaluate_calendar_predictions,
    parse_submission_id,
)
from src.preprocess import CausalPricePreprocessor


class TestParityAndMetrics(unittest.TestCase):
    def test_numpy_vs_pandas_feature_parity(self) -> None:
        rng = np.random.default_rng(123)
        n_skus = 12
        n_days = 420
        dates = pd.date_range("2023-01-02", periods=n_days, freq="B").to_numpy(dtype="datetime64[D]")
        skus = np.array([f"SKU_{i:02d}" for i in range(n_skus)], dtype=str)
        active = rng.random((n_skus, n_days)) < 0.25
        y = np.where(active, rng.integers(1, 15, size=(n_skus, n_days)).astype(np.float32), 0.0).astype(np.float32)
        unit_price = np.where(active, rng.uniform(10.0, 500.0, size=(n_skus, n_days)).astype(np.float32), np.nan).astype(np.float32)
        unit_cost = np.where(active, unit_price * 0.6, np.nan).astype(np.float32)
        profit = (y * np.nan_to_num(unit_price - unit_cost, nan=0.0)).astype(np.float32)

        panel = PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=unit_price, unit_cost=unit_cost)
        prep = CausalPricePreprocessor().fit(panel)
        proc = prep.transform(panel)
        feats = build_feature_tensor(proc)
        feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

        # Independent Pandas reference for each SKU at test indices
        test_t = [1, 10, 56, 85, 365, 419]
        for s in range(n_skus):
            df = pd.DataFrame(
                {
                    "y": proc.y[s].astype(np.float64),
                    "p": proc.unit_price[s].astype(np.float64),
                    "m": proc.margin_pct[s].astype(np.float64),
                }
            )
            s1 = df["y"].shift(1)
            ref_lag1 = df["y"].shift(1).fillna(0.0)
            ref_lag7 = df["y"].shift(7).fillna(0.0)
            ref_lag28 = df["y"].shift(28).fillna(0.0)
            ref_lag364 = df["y"].shift(364).fillna(0.0)
            ref_rmean7 = s1.rolling(7, min_periods=1).mean().fillna(0.0)
            ref_rmean28 = s1.rolling(28, min_periods=1).mean().fillna(0.0)
            ref_rstd28 = s1.rolling(28, min_periods=2).std(ddof=0).fillna(0.0)
            ref_rnz28 = (s1 > 0).rolling(28, min_periods=1).sum().fillna(0.0)
            ref_sale_prob28 = ref_rnz28 / np.minimum(np.arange(n_days), 28).clip(min=1)
            ref_rsum28 = s1.rolling(28, min_periods=1).sum().fillna(0.0)
            ref_avg_nz28 = np.where(ref_rnz28 > 0, ref_rsum28 / np.maximum(ref_rnz28, 1.0), 0.0)
            ref_p_chg7 = (df["p"].shift(1) - df["p"].shift(8)).fillna(0.0)
            ref_p_rmean28 = df["p"].shift(1).rolling(28, min_periods=1).mean().fillna(0.0)
            ref_m_rmean28 = df["m"].shift(1).rolling(28, min_periods=1).mean().fillna(0.0)

            # Causal recency & expanding stats
            idx = pd.Series(np.arange(n_days, dtype=np.float64))
            sale = df["y"] > 0
            last_sale_idx = idx.where(sale).ffill().shift(1)
            ref_days_since = (idx - last_sale_idx).fillna(9999.0).clip(0.0, 9999.0)
            ref_last_nz = df["y"].where(sale).ffill().shift(1).fillna(0.0)
            ref_exp_mean = s1.expanding(min_periods=1).mean().fillna(0.0)
            ref_exp_act = (s1 > 0).astype(float).where(s1.notna(), np.nan).expanding(min_periods=1).mean().fillna(0.0)

            for t in test_t:
                self.assertAlmostEqual(float(feats[s, t, feat_idx["lag_1"]]), float(ref_lag1.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["lag_7"]]), float(ref_lag7.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["lag_28"]]), float(ref_lag28.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["lag_364"]]), float(ref_lag364.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["rmean_7"]]), float(ref_rmean7.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["rmean_28"]]), float(ref_rmean28.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["rstd_28"]]), float(ref_rstd28.iloc[t]), places=3)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["rnz_28"]]), float(ref_rnz28.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["sale_prob_28"]]), float(ref_sale_prob28.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["avg_nonzero_28"]]), float(ref_avg_nz28[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["UnitPrice_chg_7"]]), float(ref_p_chg7.iloc[t]), places=3)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["UnitPrice_rmean_28"]]), float(ref_p_rmean28.iloc[t]), places=3)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["margin_pct_rmean_28"]]), float(ref_m_rmean28.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["days_since_last_sale"]]), float(ref_days_since.iloc[t]), places=3)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["last_nonzero_qty"]]), float(ref_last_nz.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["exp_y_mean"]]), float(ref_exp_mean.iloc[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["exp_active_ratio"]]), float(ref_exp_act.iloc[t]), places=4)

    def test_wrmsse_exact_hand_calculation(self) -> None:
        # 3 SKUs over 4 consecutive calendar days
        dates = pd.date_range("2025-01-01", periods=4, freq="D").to_numpy(dtype="datetime64[D]")
        skus = np.array(["S1", "S2", "S3"], dtype=str)
        # S1: leading zero trimmed -> [2, 4, 2] -> diffs [2, -2] -> scale = (4+4)/2 = 4.0
        # S2: [1, 1, 4, 4] -> diffs [0, 3, 0] -> scale = (0+9+0)/3 = 3.0
        # S3: negative profit -> weight = 0
        y = np.array(
            [
                [0.0, 2.0, 4.0, 2.0],
                [1.0, 1.0, 4.0, 4.0],
                [5.0, 5.0, 5.0, 5.0],
            ],
            dtype=np.float32,
        )
        profit = np.array(
            [
                [0.0, 0.0, 0.0, 30.0],  # sum = 30 -> w = 0.75
                [0.0, 0.0, 0.0, 10.0],  # sum = 10 -> w = 0.25
                [0.0, 0.0, 0.0, -5.0],  # clipped to 0 -> w = 0.0
            ],
            dtype=np.float32,
        )
        panel = PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=y + 1, unit_cost=y)
        art = build_wrmsse_artifacts(panel)

        np.testing.assert_allclose(art.weights, [0.75, 0.25, 0.0], atol=1e-6)
        np.testing.assert_allclose(art.m5_scale[:2], [4.0, 3.0], atol=1e-6)
        self.assertTrue(bool(art.zero_weight_mask[2]))

        # Predictions over 2 days:
        # S1 error = [2, 2] -> MSE = 4.0 -> RMSSE = sqrt(4/4) = 1.0
        # S2 error = [0, sqrt(12)] -> MSE = 6.0 -> RMSSE = sqrt(6/3) = sqrt(2)
        # S3 huge error -> must contribute 0!
        y_true = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        y_pred = np.array([[2.0, 2.0], [0.0, np.sqrt(12.0)], [999.0, 999.0]], dtype=np.float32)
        res = evaluate_calendar_predictions(y_true, y_pred, art)
        expected = 0.75 * 1.0 + 0.25 * np.sqrt(2.0)
        self.assertAlmostEqual(res["m5_calendar_wrmsse"], expected, places=5)

    def test_chunked_training_matrix_matches_batch_tensor(self) -> None:
        rng = np.random.default_rng(77)
        n_skus, n_days = 11, 100
        dates = pd.date_range("2024-01-01", periods=n_days, freq="B").to_numpy(dtype="datetime64[D]")
        skus = np.array([f"S_{i}" for i in range(n_skus)], dtype=str)
        active = rng.random((n_skus, n_days)) < 0.3
        y = np.where(active, rng.integers(1, 10, size=(n_skus, n_days)).astype(np.float32), 0.0).astype(np.float32)
        up = np.where(active, rng.uniform(20.0, 100.0, size=(n_skus, n_days)).astype(np.float32), np.nan).astype(np.float32)
        uc = np.where(active, up * 0.5, np.nan).astype(np.float32)
        panel = PanelData(dates=dates, skus=skus, y=y, profit=y, unit_price=up, unit_cost=uc)
        proc = CausalPricePreprocessor().fit(panel).transform(panel)

        tensor = build_feature_tensor(proc)
        mask = np.array([i % 2 == 0 for i in range(n_skus)], dtype=bool)
        start_idx, end_idx = 40, 85
        X_chunk, y_chunk, sku_chunk = build_training_matrix(proc, start_idx, end_idx, active_sku_mask=mask, sku_chunk_size=3)

        expected_X = tensor[mask, start_idx:end_idx, :].reshape(-1, len(FEATURE_NAMES))
        expected_y = proc.y[mask, start_idx:end_idx].reshape(-1)
        expected_sku = np.repeat(np.flatnonzero(mask), end_idx - start_idx)
        np.testing.assert_array_equal(X_chunk, expected_X)
        np.testing.assert_array_equal(y_chunk, expected_y)
        np.testing.assert_array_equal(sku_chunk, expected_sku)

    def test_submission_id_parsing_with_underscores(self) -> None:
        sku, part = parse_submission_id("ITEM_ABC_123_validation")
        self.assertEqual(sku, "ITEM_ABC_123")
        self.assertEqual(part, "validation")

        sku2, part2 = parse_submission_id("ITEM_XYZ_99_evaluation")
        self.assertEqual(sku2, "ITEM_XYZ_99")
        self.assertEqual(part2, "evaluation")

        with self.assertRaises(ValueError):
            parse_submission_id("ITEM_BAD_SUFFIX")


if __name__ == "__main__":
    unittest.main()
