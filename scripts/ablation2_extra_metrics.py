#!/usr/bin/env python
"""CLI: Compute the ablation-2 "2.6 change" metrics (node-level recall,
window precision, alarm-episode precision, false episodes/day, composite F1)
on top of an already-scored test split.

This is an ADDITIVE report -- it doesn't replace scripts/evaluate_against_labels.py
(per-slug precision/recall/PR-AUC, sensor attribution, severity correlation),
it adds the specific metrics named in the ablation-2 flaw doc's 2.6 section
that evaluate_against_labels.py doesn't already compute:
    - node_recall: fraction of ground-truth event nodes overlapped by >=1
      model alert episode (reuses scripts/recalibrate_prevalence_thresholds.py's
      episode_precision_recall/build_node_spans -- same "overlap-based"
      definition, not a literal +/-30min tolerance window).
    - window_precision: TP/(TP+FP) of (zone != green) against any_slug,
      at the raw per-window level (same number evaluate_against_labels.py's
      any_slug row reports as "precision" -- recomputed here directly so
      this script has no dependency on that one's output).
    - alarm_episode_precision: fraction of the model's own persistence
      -suppressed alert episodes that overlap >=1 real event node.
    - false_episodes_per_day: count of model episodes with NO overlapping
      event node, divided by the test split's wall-clock span in days.
    - composite_f1: harmonic mean of node_recall and window_precision.

Every ablation-2 run (baseline and every arm, across all 4 equipment) gets
this report, per the agreed plan -- these are a strictly better evaluation
regardless of which pipeline variant produced the scores, not specific to
the rolling_origin_eval arm.

Usage:
    python scripts/ablation2_extra_metrics.py \\
        --window-scores output_ablation2_5K512B_baseline/evaluation/window_scores.parquet \\
        --event-labels data/5K512B/5K512B_event_labels_long.parquet \\
        --equipment-tag 5K512B \\
        --output output_ablation2_5K512B_baseline/evaluation/extra_metrics.json
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from autoencoder.logging_config import setup_logging
from autoencoder.alerting.episodes import extract_episodes
from autoencoder.alerting.persistence import compute_alert_level_timeline
from autoencoder.evaluation import slug_metrics as sm

setup_logging()
logger = logging.getLogger(__name__)


def build_node_spans(event_labels_parquet_path: str, equipment_tag: str | None = None) -> pd.DataFrame:
    """One row per distinct node_id: its own [start_time, end_time] span.

    Duplicated (not imported) from scripts/recalibrate_prevalence_thresholds.py
    deliberately -- that script is a CLI entry point, not a library module,
    and importing across scripts/ would couple two independent tools' CLIs.
    """
    from autoencoder.data.ingestion import read_parquet_robust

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


def episode_precision_recall(episodes, node_spans: pd.DataFrame) -> dict:
    """Episode-level precision (episodes overlapping >=1 node) / recall (nodes caught by >=1 episode)."""
    n_episodes = len(episodes)
    n_nodes = len(node_spans)

    node_starts = pd.to_datetime(node_spans["start_time"]).to_numpy()
    node_ends = pd.to_datetime(node_spans["end_time"]).to_numpy()
    ep_starts = pd.to_datetime([ep.start for ep in episodes]).to_numpy() if n_episodes else np.array([], dtype="datetime64[ns]")
    ep_ends = pd.to_datetime([ep.end for ep in episodes]).to_numpy() if n_episodes else np.array([], dtype="datetime64[ns]")

    tp_episodes = 0
    false_episode_idx = []
    for i, (e_start, e_end) in enumerate(zip(ep_starts, ep_ends)):
        overlap = ((node_starts <= e_end) & (node_ends >= e_start)).any()
        if overlap:
            tp_episodes += 1
        else:
            false_episode_idx.append(i)
    precision = tp_episodes / n_episodes if n_episodes else float("nan")

    caught_nodes = 0
    for n_start, n_end in zip(node_starts, node_ends):
        overlap = ((ep_starts <= n_end) & (ep_ends >= n_start)).any() if n_episodes else False
        if overlap:
            caught_nodes += 1
    recall = caught_nodes / n_nodes if n_nodes else float("nan")

    return {
        "n_model_episodes": n_episodes,
        "n_relevant_nodes": n_nodes,
        "alarm_episode_precision": precision,
        "node_recall": recall,
        "n_episodes_matched": tp_episodes,
        "n_nodes_caught": caught_nodes,
        "n_false_episodes": len(false_episode_idx),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute node-recall / window-precision / episode-precision / false-episodes-per-day / composite-F1.")
    parser.add_argument("--window-scores", required=True, help="Output of scripts/score_full_timeline.py (test split)")
    parser.add_argument("--event-labels", required=True, help="*_event_labels_long.parquet")
    parser.add_argument("--equipment-tag", default=None)
    parser.add_argument("--window-rows", type=int, default=120)
    parser.add_argument("--red-to-yellow-alert", type=int, default=2)
    parser.add_argument("--red-to-red-alert", type=int, default=3)
    parser.add_argument("--yellow-consecutive", type=int, default=4)
    parser.add_argument("--mixed-window-hours", type=float, default=2)
    parser.add_argument("--window-minutes", type=float, default=30)
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()

    window_scores = pd.read_parquet(args.window_scores) if args.window_scores.endswith(".parquet") else pd.read_csv(args.window_scores)
    logger.info("Loaded %d scored windows from %s", len(window_scores), args.window_scores)

    zones = window_scores["zone"].fillna("green").to_numpy()
    usable = window_scores["usable"].to_numpy(dtype=bool)
    scores = window_scores["anomaly_score"].to_numpy()

    # load_window_ground_truth needs the combined-data path too, which this
    # script deliberately doesn't take (window_scores already carries the
    # per-window fields it needs: window_start/end, zone, usable). any_slug
    # presence is instead derived straight from the event-labels file's node
    # spans against each window's [start, end).
    starts = pd.to_datetime(window_scores["window_start"]).to_numpy()
    ends = pd.to_datetime(window_scores["window_end"]).to_numpy()

    node_spans = build_node_spans(args.event_labels, equipment_tag=args.equipment_tag)
    node_starts = pd.to_datetime(node_spans["start_time"]).to_numpy()
    node_ends = pd.to_datetime(node_spans["end_time"]).to_numpy()
    any_slug = np.array([
        bool(((node_starts <= e) & (node_ends >= s)).any())
        for s, e in zip(starts, ends)
    ])

    window_metrics = sm.pointwise_metrics(any_slug, zones, scores, usable=usable)

    alert_levels = compute_alert_level_timeline(
        zones.tolist(),
        red_to_yellow_alert=args.red_to_yellow_alert, red_to_red_alert=args.red_to_red_alert,
        yellow_consecutive=args.yellow_consecutive, mixed_window_hours=args.mixed_window_hours,
        window_minutes=args.window_minutes,
    )
    model_episodes = extract_episodes(alert_levels, starts.tolist(), ends.tolist())
    episode_metrics = episode_precision_recall(model_episodes, node_spans)

    test_span_days = (starts.max() - starts.min()).astype("timedelta64[s]").astype(float) / 86400.0 if len(starts) else 0.0
    false_episodes_per_day = episode_metrics["n_false_episodes"] / test_span_days if test_span_days > 0 else float("nan")

    node_recall = episode_metrics["node_recall"]
    window_precision = window_metrics["precision"]
    if node_recall and window_precision and (node_recall + window_precision) > 0 and not (np.isnan(node_recall) or np.isnan(window_precision)):
        composite_f1 = 2 * node_recall * window_precision / (node_recall + window_precision)
    else:
        composite_f1 = float("nan")

    result = {
        "window_precision": window_precision,
        "window_recall": window_metrics["recall"],
        "window_pr_auc": window_metrics["pr_auc"],
        "node_recall": node_recall,
        "n_relevant_nodes": episode_metrics["n_relevant_nodes"],
        "n_nodes_caught": episode_metrics["n_nodes_caught"],
        "alarm_episode_precision": episode_metrics["alarm_episode_precision"],
        "n_model_episodes": episode_metrics["n_model_episodes"],
        "n_episodes_matched": episode_metrics["n_episodes_matched"],
        "n_false_episodes": episode_metrics["n_false_episodes"],
        "test_span_days": test_span_days,
        "false_episodes_per_day": false_episodes_per_day,
        "composite_f1": composite_f1,
    }

    logger.info(
        "node_recall=%.3f window_precision=%.3f alarm_episode_precision=%.3f "
        "false_episodes_per_day=%.3f composite_f1=%.3f",
        node_recall or float("nan"), window_precision or float("nan"),
        episode_metrics["alarm_episode_precision"] or float("nan"),
        false_episodes_per_day, composite_f1,
    )

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, default=float)
    logger.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
