"""Baseline forecasters, LightGBM Dataset-reusing wrapper, and 56-day calendar recursive forecaster."""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import RecursiveFeatureState


def _to_lgb_train_params(sklearn_params: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Translate sklearn-style LightGBM params to native `lgb.train` params + num_boost_round."""
    p = dict(sklearn_params)
    num_boost_round = int(p.pop("n_estimators", 1000))
    rename = {
        "n_jobs": "num_threads",
        "random_state": "seed",
        "subsample": "bagging_fraction",
        "subsample_freq": "bagging_freq",
        "colsample_bytree": "feature_fraction",
        "min_child_samples": "min_data_in_leaf",
        "reg_alpha": "lambda_l1",
        "reg_lambda": "lambda_l2",
    }
    out: dict[str, Any] = {"force_col_wise": True}
    for k, v in p.items():
        out[rename.get(k, k)] = v
    if out.get("num_threads") == -1:
        out["num_threads"] = 0  # LightGBM native: 0 uses all threads
    return out, num_boost_round


class LGBMWrapper:
    """Memory-safe LightGBM wrapper using native `lgb.train` on pre-constructed `lgb.Dataset`."""

    def __init__(self, name: str, params: dict[str, Any], log_target: bool = False) -> None:
        self.name = name
        self.raw_params = dict(params)
        self.lgb_params, self.num_boost_round = _to_lgb_train_params(params)
        self.log_target = bool(log_target)
        self.booster: lgb.Booster | None = None
        self.best_iteration_: int = self.num_boost_round

    def fit_dataset(
        self,
        dtrain: lgb.Dataset,
        dval: lgb.Dataset | None = None,
        early_stopping_rounds: int = 80,
    ) -> "LGBMWrapper":
        kwargs: dict[str, Any] = {
            "params": self.lgb_params,
            "train_set": dtrain,
            "num_boost_round": self.num_boost_round,
        }
        if dval is not None:
            kwargs["valid_sets"] = [dval]
            kwargs["valid_names"] = ["val"]
            kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]

        self.booster = lgb.train(**kwargs)
        bi = int(self.booster.best_iteration or 0)
        self.best_iteration_ = bi if bi > 0 else int(self.booster.current_iteration() or self.num_boost_round)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError(f"Model {self.name} must be fitted before calling predict().")
        p = self.booster.predict(X, num_iteration=self.best_iteration_)
        if self.log_target:
            p = np.expm1(np.clip(p, -20.0, 20.0))
        return np.clip(np.asarray(p, dtype=np.float32), 0.0, None)


def build_candidate_models(
    cfg: dict[str, Any],
    best_iterations: dict[str, int] | None = None,
) -> list[LGBMWrapper]:
    shared = dict(cfg["models"]["shared_lgb_params"])
    base_seed = int(cfg["pipeline"]["seed"])
    out: list[LGBMWrapper] = []
    for spec in cfg["models"]["candidates"]:
        name = spec["name"]
        params = dict(shared)
        params["objective"] = spec["objective"]
        params["random_state"] = base_seed + int(spec.get("seed_offset", 0))
        if "tweedie_variance_power" in spec:
            params["tweedie_variance_power"] = float(spec["tweedie_variance_power"])
        if "alpha" in spec:
            params["alpha"] = float(spec["alpha"])
        if best_iterations is not None and name in best_iterations and best_iterations[name] > 0:
            params["n_estimators"] = int(best_iterations[name])
        out.append(LGBMWrapper(name=name, params=params, log_target=bool(spec.get("log_target", False))))
    return out


def forecast_seasonal_naive_7(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
) -> np.ndarray:
    """Seasonal naive 7-day baseline (last 6 open business days cycled, Sunday=0)."""
    s_len = y_train.shape[0]
    h_len = forecast_dates.shape[0]
    preds = np.zeros((s_len, h_len), dtype=np.float32)
    buf = y_train[:, -min(6, y_train.shape[1]) :].astype(np.float32, copy=True)

    for j, d in enumerate(forecast_dates):
        if sunday_closed and pd.Timestamp(d).dayofweek == 6:
            continue
        p = np.clip(buf[:, 0], 0.0, None).copy()
        p[zero_weight_mask] = 0.0
        preds[:, j] = p
        buf = np.roll(buf, -1, axis=1)
        buf[:, -1] = p
    return preds


def forecast_moving_avg_28(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
) -> np.ndarray:
    """Causal 28-business-day moving average held constant on open days (Sunday=0)."""
    s_len = y_train.shape[0]
    h_len = forecast_dates.shape[0]
    w = min(28, y_train.shape[1])
    level = np.clip(y_train[:, -w:].mean(axis=1).astype(np.float32), 0.0, None)
    level[zero_weight_mask] = 0.0

    preds = np.zeros((s_len, h_len), dtype=np.float32)
    for j, d in enumerate(forecast_dates):
        if sunday_closed and pd.Timestamp(d).dayofweek == 6:
            continue
        preds[:, j] = level
    return preds


def forecast_croston_sba(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    alpha: float = 0.1,
    sunday_closed: bool = True,
) -> np.ndarray:
    """Causal Syntetos-Boylan Approximation (Croston SBA) fitted strictly on y_train."""
    s_len, t_len = y_train.shape
    h_len = forecast_dates.shape[0]
    rate = np.zeros(s_len, dtype=np.float32)

    for s in range(s_len):
        if zero_weight_mask[s]:
            continue
        vals = y_train[s]
        nz_idx = np.flatnonzero(vals > 0.0)
        if nz_idx.size == 0:
            continue
        if nz_idx.size == 1:
            rate[s] = float(vals[nz_idx[0]]) / max(float(t_len - nz_idx[0]), 1.0)
            continue
        z = float(vals[nz_idx[0]])
        p = float(np.mean(np.diff(nz_idx)))
        for k in range(1, nz_idx.size):
            q = float(nz_idx[k] - nz_idx[k - 1])
            z = alpha * float(vals[nz_idx[k]]) + (1.0 - alpha) * z
            p = alpha * q + (1.0 - alpha) * p
        rate[s] = (1.0 - alpha / 2.0) * (z / max(p, 1.0))

    rate = np.clip(rate, 0.0, None)
    preds = np.zeros((s_len, h_len), dtype=np.float32)
    for j, d in enumerate(forecast_dates):
        if sunday_closed and pd.Timestamp(d).dayofweek == 6:
            continue
        preds[:, j] = rate
    return preds


def recursive_forecast_calendar(
    models: dict[str, LGBMWrapper],
    model_names: list[str],
    blend_weights: np.ndarray,
    init_state: RecursiveFeatureState,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
) -> np.ndarray:
    """Run true multi-step calendar recursive forecasting without modifying init_state.

    Returns array of shape (n_skus, len(forecast_dates)) in float32.
    """
    state = init_state.copy()
    w = np.asarray(blend_weights, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(len(model_names), 1.0 / len(model_names))

    s_len = state.y_buf.shape[0]
    h_len = forecast_dates.shape[0]
    preds = np.zeros((s_len, h_len), dtype=np.float32)
    active_idx = np.flatnonzero(~zero_weight_mask)

    for j, d in enumerate(forecast_dates):
        if sunday_closed and pd.Timestamp(d).dayofweek == 6:
            continue

        X_step = state.extract_step_features(d)
        step_pred = np.zeros(s_len, dtype=np.float32)
        if active_idx.size > 0:
            X_act = X_step[active_idx]
            blended = np.zeros(active_idx.shape[0], dtype=np.float64)
            for name, weight in zip(model_names, w):
                if weight <= 1e-12:
                    continue
                blended += float(weight) * models[name].predict(X_act).astype(np.float64)
            step_pred[active_idx] = np.clip(blended.astype(np.float32), 0.0, None)

        preds[:, j] = step_pred
        state.append_prediction(step_pred)

    return preds


def direct_forecast_calendar(
    models: dict[str, LGBMWrapper],
    model_names: list[str],
    blend_weights: np.ndarray,
    origin_hist: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
) -> np.ndarray:
    """Zero-recursion Direct Multi-Horizon forecast across calendar dates (S, H)."""
    w = np.asarray(blend_weights, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(len(model_names), 1.0 / len(model_names))

    s_len = origin_hist.shape[0]
    h_hist = origin_hist.shape[1]
    h_len = forecast_dates.shape[0]
    preds = np.zeros((s_len, h_len), dtype=np.float32)
    active_idx = np.flatnonzero(~zero_weight_mask)
    if active_idx.size == 0:
        return preds

    X_act = np.empty((active_idx.shape[0], 8 + h_hist + 1), dtype=np.float32)
    X_act[:, 8 : 8 + h_hist] = origin_hist[active_idx]

    b_step = 0
    for j, d in enumerate(forecast_dates):
        ts = pd.Timestamp(d)
        if sunday_closed and ts.dayofweek == 6:
            continue
        b_step += 1
        cal_v = (
            float(ts.dayofweek),
            float(ts.day),
            float(ts.month),
            float(ts.quarter),
            float(ts.isocalendar().week),
            1.0 if ts.dayofweek >= 5 else 0.0,
            1.0 if ts.is_month_start else 0.0,
            1.0 if ts.is_month_end else 0.0,
        )
        for ci, cv in enumerate(cal_v):
            X_act[:, ci] = cv
        X_act[:, -1] = float(b_step)

        blended = np.zeros(active_idx.shape[0], dtype=np.float64)
        for name, weight in zip(model_names, w):
            if weight <= 1e-12:
                continue
            blended += float(weight) * models[name].predict(X_act).astype(np.float64)
        preds[active_idx, j] = np.clip(blended.astype(np.float32), 0.0, None)

    return preds
