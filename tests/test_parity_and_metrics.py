"""Unit tests for NumPy-vs-Pandas parity (v2 features), WRMSSE math, VN holidays, and model wrappers."""
from __future__ import annotations

import unittest

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data import PanelData
from src.features import FEATURE_NAMES, build_feature_tensor, build_training_matrix
from src.holidays_vn import is_closed_calendar_day
from src.metrics import (
    build_wrmsse_artifacts,
    evaluate_calendar_predictions,
    fast_wrmsse_on_flat_eval,
    parse_submission_id,
)
from src.models import LGBM2StageHurdle, LGBMResidualWrapper, XGBWrapper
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

        store_s = pd.Series(proc.y.sum(axis=0, dtype=np.float64)).shift(1)
        ref_store_r7 = store_s.rolling(7, min_periods=1).mean().fillna(0.0)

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
            ref_lag1 = s1.fillna(0.0)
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

            # Causal EWMA (seeded with 0.0 at t=0 matching _compute_causal_ewma)
            ref_ewma = np.zeros(n_days, dtype=np.float64)
            for tt in range(1, n_days):
                ref_ewma[tt] = 0.15 * float(proc.y[s, tt - 1]) + 0.85 * ref_ewma[tt - 1]
            ref_trend = np.clip(ref_rmean7 / (ref_rmean28 + 1e-3), 0.0, 20.0)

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
                self.assertAlmostEqual(float(feats[s, t, feat_idx["ewma_015"]]), float(ref_ewma[t]), places=4)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["trend_7_28"]]), float(ref_trend.iloc[t]), places=3)
                self.assertAlmostEqual(float(feats[s, t, feat_idx["store_rmean_7"]]), float(ref_store_r7.iloc[t]), places=3)

    def test_wrmsse_exact_hand_calculation(self) -> None:
        dates = pd.date_range("2025-01-01", periods=4, freq="D").to_numpy(dtype="datetime64[D]")
        skus = np.array(["S1", "S2", "S3"], dtype=str)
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
                [0.0, 0.0, 0.0, 30.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, 0.0, -5.0],
            ],
            dtype=np.float32,
        )
        panel = PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=y + 1, unit_cost=y)
        art = build_wrmsse_artifacts(panel)

        np.testing.assert_allclose(art.weights, [0.75, 0.25, 0.0], atol=1e-6)
        np.testing.assert_allclose(art.m5_scale[:2], [4.0, 3.0], atol=1e-6)
        self.assertTrue(bool(art.zero_weight_mask[2]))

        y_true = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        y_pred = np.array([[2.0, 2.0], [0.0, np.sqrt(12.0)], [999.0, 999.0]], dtype=np.float32)
        res = evaluate_calendar_predictions(y_true, y_pred, art)
        expected = 0.75 * 1.0 + 0.25 * np.sqrt(2.0)
        self.assertAlmostEqual(res["m5_calendar_wrmsse"], expected, places=5)

    def test_fast_wrmsse_eval_matches_reference(self) -> None:
        rng = np.random.default_rng(9)
        dates = pd.date_range("2025-01-01", periods=10, freq="D").to_numpy(dtype="datetime64[D]")
        skus = np.array([f"S{i}" for i in range(5)], dtype=str)
        y = rng.integers(0, 6, size=(5, 10)).astype(np.float32)
        profit = np.full((5, 10), 10.0, dtype=np.float32)
        panel = PanelData(dates=dates, skus=skus, y=y, profit=profit, unit_price=y + 1, unit_cost=y)
        art = build_wrmsse_artifacts(panel)

        yt = rng.integers(0, 6, size=(5, 4)).astype(np.float32)
        yp = rng.uniform(0.0, 5.0, size=(5, 4)).astype(np.float32)
        ref = evaluate_calendar_predictions(yt, yp, art)["m5_calendar_wrmsse"]

        sku_flat = np.repeat(np.arange(5, dtype=np.int32), 4)
        fast = fast_wrmsse_on_flat_eval(
            yt.reshape(-1), yp.reshape(-1), sku_flat, 5, 4, art.m5_scale, art.weights
        )
        self.assertAlmostEqual(fast, ref, places=6)

    def test_vn_holiday_calendar_closed_days(self) -> None:
        closed_samples = ["2025-01-01", "2025-01-29", "2025-04-07", "2025-04-30", "2025-05-01", "2025-09-02", "2025-06-08"]
        open_samples = ["2025-06-10", "2025-06-11", "2025-08-15", "2025-09-03"]
        self.assertTrue(bool(is_closed_calendar_day(closed_samples).all()))
        self.assertFalse(bool(is_closed_calendar_day(open_samples).any()))

    def test_hurdle_and_xgb_wrappers_smoke(self) -> None:
        rng = np.random.default_rng(17)
        X_tr = rng.standard_normal((300, 12)).astype(np.float32)
        y_tr = np.where(rng.random(300) < 0.3, rng.uniform(1.0, 8.0, 300), 0.0).astype(np.float32)
        w_tr = np.ones(300, dtype=np.float32)
        X_val = rng.standard_normal((100, 12)).astype(np.float32)
        y_val = np.where(rng.random(100) < 0.3, rng.uniform(1.0, 8.0, 100), 0.0).astype(np.float32)
        w_val = np.ones(100, dtype=np.float32)

        # Hurdle 2-stage
        pos_tr = y_tr > 0
        pos_val = y_val > 0
        dtr_b = lgb.Dataset(X_tr, label=pos_tr.astype(np.float32), weight=w_tr, params={"feature_pre_filter": False}, free_raw_data=True).construct()
        dva_b = lgb.Dataset(X_val, label=pos_val.astype(np.float32), weight=w_val, reference=dtr_b, params={"feature_pre_filter": False}, free_raw_data=True).construct()
        dtr_p = lgb.Dataset(X_tr[pos_tr], label=y_tr[pos_tr], weight=w_tr[pos_tr], params={"feature_pre_filter": False}, free_raw_data=True).construct()
        dva_p = lgb.Dataset(X_val[pos_val], label=y_val[pos_val], weight=w_val[pos_val], reference=dtr_p, params={"feature_pre_filter": False}, free_raw_data=True).construct()
        hurdle = LGBM2StageHurdle("hurdle", {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5, "verbosity": -1}, seed=1)
        hurdle.fit_datasets(dtr_b, dtr_p, dval_bin=dva_b, dval_pos=dva_p, early_stopping_rounds=5)
        ph = hurdle.predict(X_val)
        self.assertEqual(ph.shape, (100,))
        self.assertTrue(np.isfinite(ph).all() and (ph >= 0.0).all())

        # XGBoost hist Tweedie with custom metric
        dtr_x = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, max_bin=64)
        dva_x = xgb.QuantileDMatrix(X_val, label=y_val, weight=w_val, ref=dtr_x, max_bin=64)

        def _cm(preds: np.ndarray, dmat: xgb.DMatrix) -> tuple[str, float]:
            lbl = dmat.get_label()
            return "mse_custom", float(np.mean((lbl - np.clip(preds, 0.0, None)) ** 2))

        xgbm = XGBWrapper(
            "xgb",
            {"n_estimators": 20, "learning_rate": 0.1, "max_depth": 4, "max_bin": 64, "tree_method": "hist", "objective": "reg:tweedie", "tweedie_variance_power": 1.15, "verbosity": 0},
        )
        xgbm.fit_dmatrix(dtr_x, dval=dva_x, custom_metric=_cm, early_stopping_rounds=5)
        px = xgbm.predict(X_val)
        self.assertEqual(px.shape, (100,))
        self.assertTrue(np.isfinite(px).all() and (px >= 0.0).all())

    def test_residual_wrapper_smoke(self) -> None:
        from src.features import DIRECT_FEATURE_NAMES
        from src.models import compute_causal_anchor

        rng = np.random.default_rng(29)
        n_f = len(DIRECT_FEATURE_NAMES)
        X_tr = np.abs(rng.standard_normal((240, n_f))).astype(np.float32)
        X_val = np.abs(rng.standard_normal((80, n_f))).astype(np.float32)
        anc_tr = compute_causal_anchor(X_tr)
        anc_val = compute_causal_anchor(X_val)
        y_tr = np.clip(anc_tr + 0.3 * X_tr[:, 0] - 0.1, 0.0, None).astype(np.float32)
        y_val = np.clip(anc_val + 0.3 * X_val[:, 0] - 0.1, 0.0, None).astype(np.float32)
        w_tr = np.ones(240, dtype=np.float32)
        w_val = np.ones(80, dtype=np.float32)

        dtr = lgb.Dataset(X_tr, label=y_tr - anc_tr, weight=w_tr, params={"feature_pre_filter": False}, free_raw_data=True).construct()
        dva = lgb.Dataset(X_val, label=y_val - anc_val, weight=w_val, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=True).construct()
        res_m = LGBMResidualWrapper(
            "res_l2",
            {"n_estimators": 25, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5, "objective": "regression", "verbosity": -1},
        ).fit_dataset(dtr, dval=dva, early_stopping_rounds=5)
        pr = res_m.predict(X_val)
        self.assertEqual(pr.shape, (80,))
        self.assertTrue(np.isfinite(pr).all() and (pr >= 0.0).all())
        self.assertGreater(len(res_m.feature_importance_gain()), 0)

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
