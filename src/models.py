"""Diverse model families (LGBM Tweedie, ExtraTrees, Residual L2, 2-Stage Hurdle, XGBoost), M5-WRMSSE feval, and anchors."""
from __future__ import annotations

from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import (
    CALENDAR_FEATURES,
    DIRECT_FEATURE_NAMES,
    EWMA_015_COL_IDX,
    EXP_Y_MEAN_COL_IDX,
    RMEAN_28_COL_IDX,
    _calendar_matrix,
)
from src.holidays_vn import is_closed_calendar_day


def compute_causal_anchor(X: np.ndarray) -> np.ndarray:
    """Strictly causal baseline anchor extracted directly from X: 0.6 * rmean_28 + 0.4 * ewma_015."""
    return (0.6 * X[:, RMEAN_28_COL_IDX] + 0.4 * X[:, EWMA_015_COL_IDX]).astype(np.float32)


def _to_lgb_train_params(sklearn_params: dict[str, Any]) -> tuple[dict[str, Any], int]:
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
        out["num_threads"] = 0
    return out, num_boost_round


class LGBMWrapper:
    """Native `lgb.train` wrapper with optional exact M5-WRMSSE early stopping."""

    def __init__(self, name: str, params: dict[str, Any]) -> None:
        self.name = name
        self.lgb_params, self.num_boost_round = _to_lgb_train_params(params)
        self.booster: lgb.Booster | None = None
        self.best_iteration_: int = self.num_boost_round

    def fit_dataset(
        self,
        dtrain: lgb.Dataset,
        dval: lgb.Dataset | None = None,
        feval: Callable[[np.ndarray, lgb.Dataset], tuple[str, float, bool]] | None = None,
        early_stopping_rounds: int = 40,
    ) -> "LGBMWrapper":
        params = dict(self.lgb_params)
        kwargs: dict[str, Any] = {
            "params": params,
            "train_set": dtrain,
            "num_boost_round": self.num_boost_round,
        }
        if dval is not None:
            kwargs["valid_sets"] = [dval]
            kwargs["valid_names"] = ["val"]
            if feval is not None:
                params["metric"] = "None"
                kwargs["feval"] = feval
            kwargs["callbacks"] = [
                lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)
            ]

        self.booster = lgb.train(**kwargs)
        bi = int(self.booster.best_iteration or 0)
        self.best_iteration_ = bi if bi > 0 else int(self.booster.current_iteration() or self.num_boost_round)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        p = self.booster.predict(X, num_iteration=self.best_iteration_)
        return np.clip(np.asarray(p, dtype=np.float32), 0.0, None)

    def feature_importance_gain(self, feature_names: tuple[str, ...] = DIRECT_FEATURE_NAMES) -> dict[str, float]:
        if self.booster is None:
            return {}
        imp = self.booster.feature_importance(importance_type="gain")
        total = float(np.sum(imp))
        if total <= 0.0:
            return {n: 0.0 for n in feature_names}
        return {n: float(v / total) for n, v in zip(feature_names, imp)}


class LGBMResidualWrapper(LGBMWrapper):
    """Learns causal residual `y - anchor(X)` and adds `anchor(X)` back at inference."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        delta = self.booster.predict(X, num_iteration=self.best_iteration_)
        return np.clip((compute_causal_anchor(X) + np.asarray(delta, dtype=np.float32)), 0.0, None)


class LGBM2StageHurdle:
    """Two-stage Hurdle forecaster: P(y > 0 | X) * E[y | y > 0, X]."""

    def __init__(self, name: str, shared_lgb_params: dict[str, Any], seed: int) -> None:
        self.name = name
        base_clf = dict(shared_lgb_params)
        base_clf["objective"] = "binary"
        base_clf["metric"] = "binary_logloss"
        base_clf["random_state"] = seed
        self.clf_params, self.clf_rounds = _to_lgb_train_params(base_clf)

        base_reg = dict(shared_lgb_params)
        base_reg["objective"] = "regression"
        base_reg["metric"] = "rmse"
        base_reg["random_state"] = seed + 100
        self.reg_params, self.reg_rounds = _to_lgb_train_params(base_reg)

        self.clf_booster: lgb.Booster | None = None
        self.reg_booster: lgb.Booster | None = None
        self.clf_best_iter_: int = self.clf_rounds
        self.reg_best_iter_: int = self.reg_rounds

    def fit_datasets(
        self,
        dtrain_bin: lgb.Dataset,
        dtrain_pos: lgb.Dataset,
        dval_bin: lgb.Dataset | None = None,
        dval_pos: lgb.Dataset | None = None,
        early_stopping_rounds: int = 40,
        clf_round_override: int | None = None,
        reg_round_override: int | None = None,
    ) -> "LGBM2StageHurdle":
        clf_kw: dict[str, Any] = {
            "params": self.clf_params,
            "train_set": dtrain_bin,
            "num_boost_round": int(clf_round_override) if clf_round_override else self.clf_rounds,
        }
        if dval_bin is not None:
            clf_kw["valid_sets"] = [dval_bin]
            clf_kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self.clf_booster = lgb.train(**clf_kw)
        bi_c = int(self.clf_booster.best_iteration or 0)
        self.clf_best_iter_ = bi_c if bi_c > 0 else int(self.clf_booster.current_iteration() or clf_kw["num_boost_round"])

        reg_kw: dict[str, Any] = {
            "params": self.reg_params,
            "train_set": dtrain_pos,
            "num_boost_round": int(reg_round_override) if reg_round_override else self.reg_rounds,
        }
        if dval_pos is not None:
            reg_kw["valid_sets"] = [dval_pos]
            reg_kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self.reg_booster = lgb.train(**reg_kw)
        bi_r = int(self.reg_booster.best_iteration or 0)
        self.reg_best_iter_ = bi_r if bi_r > 0 else int(self.reg_booster.current_iteration() or reg_kw["num_boost_round"])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.clf_booster is None or self.reg_booster is None:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        p_pos = np.clip(self.clf_booster.predict(X, num_iteration=self.clf_best_iter_), 0.0, 1.0)
        y_cond = np.clip(self.reg_booster.predict(X, num_iteration=self.reg_best_iter_), 0.0, None)
        return np.clip((p_pos * y_cond).astype(np.float32), 0.0, None)


class XGBWrapper:
    """XGBoost 3.x histogram Tweedie wrapper with custom M5-WRMSSE early stopping."""

    def __init__(self, name: str, params: dict[str, Any]) -> None:
        self.name = name
        p = dict(params)
        self.num_boost_round = int(p.pop("n_estimators", 500))
        self.xgb_params = p
        self.booster: xgb.Booster | None = None
        self.best_iteration_: int = self.num_boost_round

    def fit_dmatrix(
        self,
        dtrain: xgb.DMatrix,
        dval: xgb.DMatrix | None = None,
        custom_metric: Callable[[np.ndarray, xgb.DMatrix], tuple[str, float]] | None = None,
        early_stopping_rounds: int = 40,
    ) -> "XGBWrapper":
        params = dict(self.xgb_params)
        kwargs: dict[str, Any] = {
            "params": params,
            "dtrain": dtrain,
            "num_boost_round": self.num_boost_round,
            "verbose_eval": False,
        }
        if dval is not None:
            kwargs["evals"] = [(dval, "val")]
            if custom_metric is not None:
                params["disable_default_eval_metric"] = 1
                kwargs["custom_metric"] = custom_metric
            kwargs["early_stopping_rounds"] = early_stopping_rounds
            kwargs["maximize"] = False

        self.booster = xgb.train(**kwargs)
        bi = int(getattr(self.booster, "best_iteration", -1))
        self.best_iteration_ = (bi + 1) if bi >= 0 else self.num_boost_round
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        p = self.booster.inplace_predict(X, iteration_range=(0, self.best_iteration_))
        return np.clip(np.asarray(p, dtype=np.float32), 0.0, None)

    def feature_importance_gain(self, feature_names: tuple[str, ...] = DIRECT_FEATURE_NAMES) -> dict[str, float]:
        if self.booster is None:
            return {}
        raw = self.booster.get_score(importance_type="gain")
        vals = np.array([float(raw.get(f"f{i}", 0.0)) for i in range(len(feature_names))], dtype=np.float64)
        total = float(vals.sum())
        if total <= 0.0:
            return {n: 0.0 for n in feature_names}
        return {n: float(v / total) for n, v in zip(feature_names, vals)}


def _apply_closed_mask(
    preds: np.ndarray,
    forecast_dates: np.ndarray,
    sunday_closed: bool,
    vn_holiday_closed: bool,
) -> np.ndarray:
    closed = is_closed_calendar_day(forecast_dates, sunday_closed=sunday_closed, vn_holiday_closed=vn_holiday_closed)
    preds[:, closed] = 0.0
    return preds


def forecast_seasonal_naive_7(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
    vn_holiday_closed: bool = True,
) -> np.ndarray:
    s_len = y_train.shape[0]
    h_len = forecast_dates.shape[0]
    preds = np.zeros((s_len, h_len), dtype=np.float32)
    closed = is_closed_calendar_day(forecast_dates, sunday_closed=sunday_closed, vn_holiday_closed=vn_holiday_closed)
    buf = y_train[:, -min(6, y_train.shape[1]) :].astype(np.float32, copy=True)
    for j in range(h_len):
        if closed[j]:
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
    vn_holiday_closed: bool = True,
) -> np.ndarray:
    h_len = forecast_dates.shape[0]
    w = min(28, y_train.shape[1])
    level = np.clip(y_train[:, -w:].mean(axis=1).astype(np.float32), 0.0, None)
    level[zero_weight_mask] = 0.0
    preds = np.repeat(level[:, None], h_len, axis=1)
    return _apply_closed_mask(preds, forecast_dates, sunday_closed, vn_holiday_closed)


def forecast_ewma(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    alpha: float = 0.15,
    sunday_closed: bool = True,
    vn_holiday_closed: bool = True,
) -> np.ndarray:
    s_len, t_len = y_train.shape
    h_len = forecast_dates.shape[0]
    cur = np.zeros(s_len, dtype=np.float32)
    a = np.float32(alpha)
    om = np.float32(1.0 - alpha)
    start_t = max(0, t_len - 200)
    for t in range(start_t, t_len):
        cur = a * y_train[:, t] + om * cur
    cur = np.clip(cur, 0.0, None)
    cur[zero_weight_mask] = 0.0
    preds = np.repeat(cur[:, None], h_len, axis=1)
    return _apply_closed_mask(preds, forecast_dates, sunday_closed, vn_holiday_closed)


def forecast_croston_sba(
    y_train: np.ndarray,
    forecast_dates: np.ndarray,
    zero_weight_mask: np.ndarray,
    alpha: float = 0.1,
    sunday_closed: bool = True,
    vn_holiday_closed: bool = True,
) -> np.ndarray:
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
    preds = np.repeat(rate[:, None], h_len, axis=1)
    return _apply_closed_mask(preds, forecast_dates, sunday_closed, vn_holiday_closed)


def direct_forecast_calendar_block(
    model: LGBMWrapper | LGBMResidualWrapper | LGBM2StageHurdle | XGBWrapper,
    origin_hist: np.ndarray,
    origin_dow_means: np.ndarray,
    all_forecast_dates: np.ndarray,
    day_slice: tuple[int, int],
    zero_weight_mask: np.ndarray,
    sunday_closed: bool = True,
    vn_holiday_closed: bool = True,
) -> np.ndarray:
    """Predict a calendar day slice [d0, d1) using 73 causal direct features."""
    d0, d1 = int(day_slice[0]), int(day_slice[1])
    s_len = origin_hist.shape[0]
    h_hist = origin_hist.shape[1]
    n_cal = len(CALENDAR_FEATURES)
    preds = np.zeros((s_len, d1 - d0), dtype=np.float32)

    active_idx = np.flatnonzero(~zero_weight_mask)
    if active_idx.size == 0:
        return preds

    closed_all = is_closed_calendar_day(
        all_forecast_dates, sunday_closed=sunday_closed, vn_holiday_closed=vn_holiday_closed
    )
    cal_all = _calendar_matrix(all_forecast_dates)
    dows_all = np.minimum(pd.to_datetime(all_forecast_dates).dayofweek.to_numpy(), 5)

    exp_mean_col_in_hist = EXP_Y_MEAN_COL_IDX - n_cal
    exp_mean_act = origin_hist[active_idx, exp_mean_col_in_hist]
    eps = np.float32(1e-3)

    X_act = np.empty((active_idx.shape[0], n_cal + h_hist + 3), dtype=np.float32)
    X_act[:, n_cal : n_cal + h_hist] = origin_hist[active_idx]

    b_step = 0
    for j in range(d1):
        if closed_all[j]:
            continue
        b_step += 1
        if j < d0:
            continue
        for ci in range(n_cal):
            X_act[:, ci] = cal_all[j, ci]
        tdow = int(dows_all[j])
        dm = origin_dow_means[active_idx, tdow]
        X_act[:, n_cal + h_hist] = dm
        X_act[:, n_cal + h_hist + 1] = np.clip(dm / (exp_mean_act + eps), 0.0, 20.0)
        X_act[:, n_cal + h_hist + 2] = float(b_step)
        preds[active_idx, j - d0] = model.predict(X_act)

    return preds
