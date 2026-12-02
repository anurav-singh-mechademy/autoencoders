#!/usr/bin/env python
"""CLI: ablation-2 'zscore_scoring' arm -- replace mean-per-row-MSE + P95
-over-rows scoring with per-sensor standardized residuals, on top of an
already-trained autoencoder.

Inference-only: reuses a baseline run's already-trained model + its already
-scaled/cleaned val/test window arrays (val_windows.npy, test_windows.npy,
saved by main.py's step_clean) -- the score doc's change is entirely about
how reconstruction error is turned into a window score, not about how the
model itself is trained, so no new model is needed.

Pipeline (design choices noted where the source doc under-specifies):
    1. mu[s], sigma[s]: per-sensor mean/std of the raw (signed) residual
       (x - x_hat), computed over every row of the VAL split (already
       outlier-cleaned -- the doc's "clean validation month"; this base
       config isn't month-split, so "the clean validation split" is the
       closest equivalent).
    2. Per test row: z[s] = (residual[s] - mu[s]) / sigma[s].
    3. maxz_med (PRIMARY score): window median (over its 120 rows) of
       max_s |z[s]|. This is what thresholds are calibrated against and
       zones are classified from -- the doc lists maxz_med first and
       describes it as replacing the old P95-of-row-MSE score outright.
    4. mean_z2: mean over rows & sensors of z^2 -- reported as an auxiliary
       diagnostic column, not used for thresholding (the doc doesn't say
       how multiple scores combine into one decision; only maxz_med is
       described as a direct P95-score replacement).
    5. mahalanobis: Mahalanobis distance (LedoitWolf-shrunk covariance,
       fit on val row-level residuals) of each window's MEAN residual
       vector -- aggregated per-window rather than per-row for tractability
       (n_sensors up to ~220, hundreds of thousands of val rows) -- also
       reported as an auxiliary diagnostic column.
    6. EWMA(lambda=0.5): smooths the maxz_med sequence across CONSECUTIVE
       windows in chronological order: smoothed[t] = 0.5*raw[t] +
       0.5*smoothed[t-1]. Thresholds are calibrated on the val split's own
       EWMA-smoothed sequence, for consistency with what's actually
       thresholded at test time.
    7. Persistence: simplified to a literal "2 consecutive windows at
       yellow-or-worse" rule for THIS arm only (replacing the richer
       default apply_persistence scheme), per the doc's "2-window
       persistence".

Usage:
    python scripts/ablation2_zscore_scoring.py \\
        --baseline-dir output_ablation2_5K512B_baseline \\
        --event-labels data/5K512B/5K512B_event_labels_long.parquet \\
        --equipment-tag 5K512B \\
        --output output_ablation2_5K512B_zscore_scoring
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf

from autoencoder.logging_config import setup_logging
from autoencoder.artefacts.serialisation import load_artefacts
from autoencoder.alerting.thresholds import compute_thresholds
from autoencoder.evaluation import slug_metrics as sm
from autoencoder.data.ingestion import read_parquet_robust, load_data

setup_logging()
logger = logging.getLogger(__name__)

ZONE_SEVERITY = {"green": 0, "yellow": 1, "red": 2}


def build_node_spans(event_labels_parquet_path: str, equipment_tag: str | None = None) -> pd.DataFrame:
    """Duplicated from scripts/ablation2_extra_metrics.py -- see that file's note."""
    events = read_parquet_robust(event_labels_parquet_path)
    if equipment_tag is not None and "equipment_tag" in events.columns:
        events = events[events["equipment_tag"] == equipment_tag]
    if events.empty:
        return pd.DataFrame(columns=["node_id", "start_time", "end_time"])
    return (
        events.groupby("node_id")
        .agg(start_time=("start_time", "min"), end_time=("end_time", "max"))
        .reset_index()
    )


def residuals_for(model, windows: np.ndarray, device) -> np.ndarray:
    """Signed per-row residuals (x - x_hat), shape (n_windows, 120, n_sensors)."""
    model.eval()
    out = np.empty_like(windows, dtype=np.float32)
    with torch.no_grad():
        for i in range(len(windows)):
            x = torch.tensor(windows[i], dtype=torch.float32, device=device)
            x_hat = model(x)
            out[i] = (x - x_hat).cpu().numpy()
    return out


def two_window_persistence(zones: list[str]) -> list[str]:
    """Alert level = zone's own severity if this window AND the previous one
    are both >= yellow; else green. A literal '2 consecutive windows'
    persistence rule, replacing alerting.persistence.apply_persistence's
    richer scheme for this arm only."""
    sev = [ZONE_SEVERITY[z] for z in zones]
    levels = []
    for i, s in enumerate(sev):
        if s >= 1 and i > 0 and sev[i - 1] >= 1:
            levels.append(zones[i])
        else:
            levels.append("green")
    return levels


def classify(scores: np.ndarray, thresholds: dict) -> list[str]:
    out = []
    for s in scores:
        if s >= thresholds["yellow_red"]:
            out.append("red")
        elif s >= thresholds["green_yellow"]:
            out.append("yellow")
        else:
            out.append("green")
    return out


def ewma(series: np.ndarray, lam: float = 0.5) -> np.ndarray:
    out = np.empty_like(series, dtype=np.float64)
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = lam * series[i] + (1 - lam) * out[i - 1]
    return out


def main():
    parser = argparse.ArgumentParser(description="Ablation-2 zscore_scoring arm.")
    parser.add_argument("--baseline-dir", required=True, help="An ablation-2 run's output dir (needs artefacts/, val_windows.npy, test_windows.npy)")
    parser.add_argument("--event-labels", required=True)
    parser.add_argument("--equipment-tag", default=None)
    parser.add_argument("--ewma-lambda", type=float, default=0.5)
    parser.add_argument("--green-yellow-pct", type=float, default=90)
    parser.add_argument("--yellow-red-pct", type=float, default=99)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    model, scaler, _thresholds, metadata, _training_errors, _sensor_baselines = load_artefacts(baseline_dir / "artefacts")
    device = torch.device("cpu")

    val_windows = np.load(baseline_dir / "val_windows.npy")
    test_windows = np.load(baseline_dir / "test_windows.npy")
    with open(baseline_dir / "artefacts" / "split_window_ids.json") as f:
        split_ids = json.load(f)
    test_ids = split_ids["test"]
    window_rows = split_ids["window_size"]
    logger.info("Loaded %d val / %d test windows.", len(val_windows), len(test_windows))

    # ── mu/sigma from val residuals ──
    val_residuals = residuals_for(model, val_windows, device)
    flat_val = val_residuals.reshape(-1, val_residuals.shape[-1])
    mu = flat_val.mean(axis=0)
    sigma = flat_val.std(axis=0)
    sigma = np.where(sigma > 1e-12, sigma, 1e-12)

    def score_windows(residuals: np.ndarray):
        z = (residuals - mu[None, None, :]) / sigma[None, None, :]
        max_abs_z_per_row = np.max(np.abs(z), axis=2)          # (n_windows, 120)
        maxz_med = np.median(max_abs_z_per_row, axis=1)        # (n_windows,)
        mean_z2 = np.mean(z ** 2, axis=(1, 2))                 # (n_windows,)
        return z, maxz_med, mean_z2

    val_z, val_maxz_med, val_mean_z2 = score_windows(val_residuals)

    # ── Mahalanobis on per-window mean residual vectors (val-fit) ──
    val_window_mean_resid = val_residuals.mean(axis=1)  # (n_val, n_sensors)
    lw = LedoitWolf().fit(val_window_mean_resid)
    precision = lw.precision_
    resid_mean_centered = val_window_mean_resid - lw.location_
    val_mahal = np.sqrt(np.einsum("ij,jk,ik->i", resid_mean_centered, precision, resid_mean_centered))

    # ── EWMA-smooth val's maxz_med (chronological -- val windows are already
    # time-ordered within the split) and calibrate thresholds on THAT. ──
    val_smoothed = ewma(val_maxz_med, lam=args.ewma_lambda)
    thresholds = compute_thresholds(
        val_smoothed, green_yellow_percentile=args.green_yellow_pct,
        yellow_red_percentile=args.yellow_red_pct, method="gpd_tail",
    )
    logger.info("zscore_scoring thresholds (on EWMA-smoothed val maxz_med): green_yellow=%.3f yellow_red=%.3f",
                thresholds["green_yellow"], thresholds["yellow_red"])

    # ── Score test ──
    test_residuals = residuals_for(model, test_windows, device)
    test_z, test_maxz_med, test_mean_z2 = score_windows(test_residuals)
    test_window_mean_resid = test_residuals.mean(axis=1)
    resid_mean_centered_test = test_window_mean_resid - lw.location_
    test_mahal = np.sqrt(np.einsum("ij,jk,ik->i", resid_mean_centered_test, precision, resid_mean_centered_test))

    test_smoothed = ewma(test_maxz_med, lam=args.ewma_lambda)
    raw_zones = classify(test_smoothed, thresholds)
    alert_levels = two_window_persistence(raw_zones)

    # ── Ground truth + window timestamps (need the raw combined file's
    # window_start/end -- reconstruct from construct_windows_with_metadata's
    # convention using test_ids + window_rows, matching score_full_timeline.py). ──
    combined_data_glob = list(Path("data").glob(f"*/{args.equipment_tag}_combined_with_events.parquet")) if args.equipment_tag else []
    if not combined_data_glob:
        raise FileNotFoundError(
            f"Could not find data/*/{args.equipment_tag}_combined_with_events.parquet -- pass --equipment-tag "
            "matching the data/<EQUIPMENT>/ directory layout."
        )
    df = load_data(str(combined_data_glob[0]))
    starts = np.array([df["timestamp"].iloc[wid * window_rows] for wid in test_ids])
    ends = np.array([df["timestamp"].iloc[wid * window_rows + window_rows - 1] for wid in test_ids])

    node_spans = build_node_spans(args.event_labels, equipment_tag=args.equipment_tag)
    node_starts = pd.to_datetime(node_spans["start_time"]).to_numpy()
    node_ends = pd.to_datetime(node_spans["end_time"]).to_numpy()
    any_slug = np.array([bool(((node_starts <= e) & (node_ends >= s)).any()) for s, e in zip(starts, ends)])
    usable = np.ones(len(test_windows), dtype=bool)  # no missing-data quality gate in this arm's inference path

    metrics_raw = sm.pointwise_metrics(any_slug, np.array(raw_zones), test_smoothed, usable=usable)
    metrics_persisted = sm.pointwise_metrics(any_slug, np.array(alert_levels), test_smoothed, usable=usable)

    output_dir = Path(args.output)
    (output_dir / "evaluation").mkdir(parents=True, exist_ok=True)

    out = pd.DataFrame({
        "window_id": test_ids,
        "window_start": starts,
        "window_end": ends,
        "maxz_med_raw": test_maxz_med,
        "maxz_med_smoothed": test_smoothed,
        "mean_z2": test_mean_z2,
        "mahalanobis": test_mahal,
        "zone_raw": raw_zones,
        "zone": alert_levels,  # post-2-window-persistence, primary column
        "anomaly_score": test_smoothed,
        "usable": usable,
    })
    out.to_parquet(output_dir / "evaluation" / "window_scores.parquet")

    result = {
        "thresholds": thresholds,
        "ewma_lambda": args.ewma_lambda,
        "metrics_before_persistence": metrics_raw,
        "metrics_after_2window_persistence": metrics_persisted,
    }
    with open(output_dir / "evaluation" / "zscore_scoring_results.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    logger.info("Wrote %s", output_dir / "evaluation" / "zscore_scoring_results.json")
    logger.info(
        "Before persistence: precision=%.3f recall=%.3f  |  After 2-window persistence: precision=%.3f recall=%.3f",
        metrics_raw["precision"], metrics_raw["recall"], metrics_persisted["precision"], metrics_persisted["recall"],
    )


if __name__ == "__main__":
    main()
