#!/usr/bin/env python
"""CLI: ablation-2 'ensemble_qa' arm -- run a PCA reconstruction score and a
per-sensor static limit check ALONGSIDE an already-trained autoencoder at
inference time, and report how the combined (escalated) zone classification
compares to the AE alone.

Inference-only: reuses a baseline run's already-trained model + its already
-scaled/cleaned train/val/test window arrays (train_windows.npy etc, saved
by main.py's step_clean) rather than retraining -- the ablation-2 doc's
"PCA reconstruction and a no-model per-sensor limit check are always run
alongside" claim is about what happens at SCORING time, not a change to how
the AE itself is trained, so no new model is needed.

Combination rule (my design choice, since the source doc doesn't specify
one): a window's final zone is the MOST SEVERE of (AE zone, PCA zone), and a
limit-check breach forces the zone to at least "yellow" regardless of either
model's score -- i.e. the PCA + limit-check layer can only ESCALATE a
window the AE called green, never downgrade one it called red. This treats
the extra layer as a second-opinion QA check meant to catch what the AE
alone misses, not a competing primary detector.

Usage:
    python scripts/ablation2_ensemble_qa.py \\
        --baseline-dir output_ablation2_5K512B_baseline \\
        --event-labels data/5K512B/5K512B_event_labels_long.parquet \\
        --equipment-tag 5K512B \\
        --output output_ablation2_5K512B_ensemble_qa
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from autoencoder.logging_config import setup_logging
from autoencoder.alerting.thresholds import compute_thresholds
from autoencoder.alerting.zones import classify_batch
from autoencoder.evaluation import slug_metrics as sm
from autoencoder.data.ingestion import read_parquet_robust

setup_logging()
logger = logging.getLogger(__name__)


def build_node_spans(event_labels_parquet_path: str, equipment_tag: str | None = None) -> pd.DataFrame:
    """One row per distinct node_id: its own [start_time, end_time] span.

    Duplicated (not cross-imported) from scripts/ablation2_extra_metrics.py
    -- scripts/ isn't an installed package, so `python scripts/foo.py` can't
    import a sibling script by module path.
    """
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

ZONE_SEVERITY = {"green": 0, "yellow": 1, "red": 2}
SEVERITY_ZONE = {v: k for k, v in ZONE_SEVERITY.items()}


def fit_pca_qa(train_windows: np.ndarray, variance_threshold: float = 0.95):
    """Fit PCA on per-window mean sensor vectors (same representation
    autoencoder.cleaning.pca.clean_pca uses for its outlier check)."""
    window_means = train_windows.mean(axis=1)  # (n_windows, n_sensors)
    pca_full = PCA().fit(window_means)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, variance_threshold) + 1)
    n_components = min(n_components, window_means.shape[1])
    pca = PCA(n_components=n_components).fit(window_means)
    logger.info("Ensemble QA PCA: n_components=%d (variance_threshold=%.2f)", n_components, variance_threshold)
    return pca


def pca_scores(pca: PCA, windows: np.ndarray) -> np.ndarray:
    window_means = windows.mean(axis=1)
    reconstructed = pca.inverse_transform(pca.transform(window_means))
    return np.mean((window_means - reconstructed) ** 2, axis=1)


def fit_sensor_limits(train_windows: np.ndarray, margin_frac: float = 0.2):
    """Per-sensor [low, high] limits from train (already-scaled) data' own
    observed MIN/MAX, with a margin beyond that -- a static, no-model sanity
    check meant to model a DCS/SIS-style rare hard limit, not a routine
    statistical outlier test (that's what PCA/AE are for). Deliberately NOT
    percentile-based: with 146+ sensors x 120 rows x thousands of windows,
    even a tight (e.g. P0.5/P99.5) percentile band gets breached by SOME
    cell in almost every window by chance alone (verified: a P0.5/99.5 band
    breached 93% of test windows) -- min/max is the widest, least noise
    -sensitive band the train split's own history actually supports."""
    flat = train_windows.reshape(-1, train_windows.shape[-1])
    lo = np.nanmin(flat, axis=0)
    hi = np.nanmax(flat, axis=0)
    margin = (hi - lo) * margin_frac
    return lo - margin, hi + margin


def limit_breach_any_sensor(windows: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_breaching_rows: int = 5) -> np.ndarray:
    """Per-window bool: True if ANY sensor breaches its static limit in AT
    LEAST min_breaching_rows of the window's 120 rows -- a single-row spike
    (sensor noise, a brief real but harmless transient) shouldn't trip a
    hard-limit check meant to catch a sustained out-of-bounds condition."""
    breach = (windows < lo[None, None, :]) | (windows > hi[None, None, :])
    rows_breaching = breach.any(axis=2)  # (n_windows, 120) -- any sensor breaching that row
    return rows_breaching.sum(axis=1) >= min_breaching_rows


def escalate(ae_zones: np.ndarray, pca_zones: np.ndarray, limit_breach: np.ndarray) -> np.ndarray:
    ae_sev = np.array([ZONE_SEVERITY[z] for z in ae_zones])
    pca_sev = np.array([ZONE_SEVERITY[z] for z in pca_zones])
    combined_sev = np.maximum(ae_sev, pca_sev)
    combined_sev = np.where(limit_breach, np.maximum(combined_sev, ZONE_SEVERITY["yellow"]), combined_sev)
    return np.array([SEVERITY_ZONE[s] for s in combined_sev])


def main():
    parser = argparse.ArgumentParser(description="Ablation-2 ensemble_qa arm: PCA + limit-check alongside a trained AE.")
    parser.add_argument("--baseline-dir", required=True, help="An ablation-2 run's output dir (needs train/val/test_windows.npy and evaluation/window_scores.parquet)")
    parser.add_argument("--event-labels", required=True)
    parser.add_argument("--equipment-tag", default=None)
    parser.add_argument("--pca-variance-threshold", type=float, default=0.95)
    parser.add_argument("--pca-green-yellow-pct", type=float, default=90)
    parser.add_argument("--pca-yellow-red-pct", type=float, default=99)
    parser.add_argument("--output", required=True, help="Output dir for ensemble_qa's own evaluation/ report")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    train_windows = np.load(baseline_dir / "train_windows.npy")
    val_windows = np.load(baseline_dir / "val_windows.npy")
    test_windows = np.load(baseline_dir / "test_windows.npy")
    window_scores = pd.read_parquet(baseline_dir / "evaluation" / "window_scores.parquet")
    logger.info("Loaded %d train / %d val / %d test windows, %d scored (baseline AE).",
                len(train_windows), len(val_windows), len(test_windows), len(window_scores))

    if len(test_windows) != len(window_scores):
        logger.warning(
            "test_windows.npy has %d windows but window_scores.parquet has %d -- "
            "window_scores should come from scripts/score_full_timeline.py run against "
            "THIS SAME baseline-dir's test split. Proceeding by position, but verify.",
            len(test_windows), len(window_scores),
        )

    # PCA layer -- fit on train, calibrate thresholds on val (same
    # train-fit/val-calibrate discipline as the AE itself).
    pca = fit_pca_qa(train_windows, variance_threshold=args.pca_variance_threshold)
    pca_val_scores = pca_scores(pca, val_windows)
    pca_thresholds = compute_thresholds(
        pca_val_scores,
        green_yellow_percentile=args.pca_green_yellow_pct,
        yellow_red_percentile=args.pca_yellow_red_pct,
        method="gpd_tail",
    )
    pca_test_scores = pca_scores(pca, test_windows)
    pca_test_zones = classify_batch(pca_test_scores.tolist(), pca_thresholds)

    # Limit-check layer -- fit on train only.
    lo, hi = fit_sensor_limits(train_windows)
    limit_breach = limit_breach_any_sensor(test_windows, lo, hi)

    ae_zones = window_scores["zone"].fillna("green").to_numpy()
    combined_zones = escalate(ae_zones, np.asarray(pca_test_zones), limit_breach)

    n_escalated = int(np.sum(combined_zones != ae_zones))
    logger.info(
        "Ensemble QA: PCA flagged %d/%d test windows yellow+, limit-check breached %d/%d -- "
        "escalated %d/%d windows beyond the AE's own zone.",
        int(np.sum(np.array(pca_test_zones) != "green")), len(test_windows),
        int(limit_breach.sum()), len(test_windows), n_escalated, len(test_windows),
    )

    # Ground truth (any_slug) at the window level, for a direct AE-alone vs ensemble comparison.
    starts = pd.to_datetime(window_scores["window_start"]).to_numpy()
    ends = pd.to_datetime(window_scores["window_end"]).to_numpy()
    node_spans = build_node_spans(args.event_labels, equipment_tag=args.equipment_tag)
    node_starts = pd.to_datetime(node_spans["start_time"]).to_numpy()
    node_ends = pd.to_datetime(node_spans["end_time"]).to_numpy()
    any_slug = np.array([bool(((node_starts <= e) & (node_ends >= s)).any()) for s, e in zip(starts, ends)])
    usable = window_scores["usable"].to_numpy(dtype=bool)

    ae_metrics = sm.pointwise_metrics(any_slug, ae_zones, window_scores["anomaly_score"].to_numpy(), usable=usable)
    combined_metrics = sm.pointwise_metrics(any_slug, combined_zones, window_scores["anomaly_score"].to_numpy(), usable=usable)

    output_dir = Path(args.output)
    (output_dir / "evaluation").mkdir(parents=True, exist_ok=True)

    out_scores = window_scores.copy()
    out_scores["pca_score"] = pca_test_scores
    out_scores["pca_zone"] = pca_test_zones
    out_scores["limit_breach"] = limit_breach
    out_scores["zone_ae_only"] = ae_zones
    out_scores["zone"] = combined_zones  # combined becomes the primary "zone" column downstream
    out_scores.to_parquet(output_dir / "evaluation" / "window_scores.parquet")

    result = {
        "pca_n_components": int(pca.n_components_),
        "pca_thresholds": pca_thresholds,
        "n_pca_flagged": int(np.sum(np.array(pca_test_zones) != "green")),
        "n_limit_breach": int(limit_breach.sum()),
        "n_escalated_by_qa_layer": n_escalated,
        "ae_only_window_metrics": ae_metrics,
        "combined_window_metrics": combined_metrics,
    }
    with open(output_dir / "evaluation" / "ensemble_qa_comparison.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    logger.info("Wrote %s", output_dir / "evaluation" / "ensemble_qa_comparison.json")
    logger.info(
        "AE-only precision=%.3f recall=%.3f  ->  Combined precision=%.3f recall=%.3f",
        ae_metrics["precision"], ae_metrics["recall"], combined_metrics["precision"], combined_metrics["recall"],
    )


if __name__ == "__main__":
    main()
