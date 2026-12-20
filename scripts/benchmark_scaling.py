"""Phase 2: Isolated per-scale timing and peak RSS memory benchmark on DEV subsets."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_dev_panel
from src.features import RecursiveFeatureState, build_training_matrix
from src.preprocess import CausalPricePreprocessor


def run_single_scale(n_skus: int) -> dict[str, object]:
    cfg = load_config()
    panel_dev = load_dev_panel(cfg)
    train_window = int(cfg["pipeline"]["train_window_business_days"])
    history_keep = int(cfg["pipeline"]["history_keep"])
    future_dates = pd.date_range("2025-07-12", periods=56, freq="D").to_numpy(dtype="datetime64[D]")

    sub = panel_dev.slice_skus(np.arange(min(n_skus, panel_dev.n_skus)))
    del panel_dev
    gc.collect()

    t0 = time.perf_counter()
    prep = CausalPricePreprocessor().fit(sub)
    proc = prep.transform(sub)
    t_prep = time.perf_counter() - t0
    del sub
    gc.collect()

    start_idx = max(0, proc.n_dates - train_window)
    t0 = time.perf_counter()
    X, y, _ = build_training_matrix(proc, start_idx, proc.n_dates, sku_chunk_size=1024)
    t_feat = time.perf_counter() - t0
    n_rows, n_cols = X.shape
    del X, y
    gc.collect()

    t0 = time.perf_counter()
    state = RecursiveFeatureState.from_processed_panel(proc, history_keep=history_keep)
    for d in future_dates:
        if pd.Timestamp(d).dayofweek == 6:
            continue
        X_step = state.extract_step_features(d)
        state.append_prediction(X_step[:, 8])
    t_rec = time.perf_counter() - t0

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "n_skus": int(proc.n_skus),
        "n_train_rows": int(n_rows),
        "n_features": int(n_cols),
        "train_window_days": int(train_window),
        "prep_sec": round(t_prep, 3),
        "batch_feat_sec": round(t_feat, 3),
        "recursive_56d_step_sec": round(t_rec, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "cache_state": "warm_os_page_cache",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-scale", type=int, default=None)
    args = parser.parse_args()

    if args.single_scale is not None:
        print(json.dumps(run_single_scale(args.single_scale)))
        return

    cfg = load_config()
    panel_dev = load_dev_panel(cfg)
    n_total = panel_dev.n_skus
    del panel_dev
    out_csv = resolve_path(cfg["paths"]["outputs_dir"]) / "tables" / "scaling_benchmark.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for n_skus in [2000, 4000, 8000, n_total]:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.benchmark_scaling", "--single-scale", str(n_skus)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[Benchmark] Saved {out_csv}")


if __name__ == "__main__":
    main()
