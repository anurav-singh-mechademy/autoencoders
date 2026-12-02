#!/usr/bin/env python
"""CUSUM + hysteresis events for component runs, vs. the fixed-N scheme.

For each run directory (main.py --output):
  1. Calibration windows = artefacts/split_window_ids.json["val"] with
     scores from artefacts/training_error_distribution.npy (same order;
     main.py's step_train computes them on exactly those windows) and
     times from window_index.parquet.
  2. h = smallest trigger level giving <= --events-per-week events on the
     calibration windows (autoencoder.alerting.episodes.calibrate_cusum_h).
     Label-free.
  3. Test events = extract_cusum_events on inference/test_windows.csv.
  4. Only then, for reporting: rule firings caught (same relevance rule as
     scripts/event_length_sweep.py) vs. the current every-block-is-an-event
     scheme (fixed N=1) and fixed N=2/3.

Writes <output>/<run>_cusum_events.csv and <output>/cusum_summary.csv.

Usage:
    python scripts/cusum_events.py --runs output_components/* --output output_components/cusum_events
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from autoencoder.logging_config import setup_logging
from autoencoder.alerting.episodes import calibrate_cusum_h, extract_cusum_events

from event_length_sweep import any_inside, load_firings

setup_logging()
logger = logging.getLogger(__name__)


def caught_firings(firings: dict, events: pd.DataFrame) -> set[int]:
    if events.empty:
        return set()
    starts, ends = pd.to_datetime(events["start"]).to_numpy(), pd.to_datetime(events["end"]).to_numpy()
    return {nid for nid, f in firings.items() if any_inside(f["timestamps"], starts, ends)}


def run_component(run_dir: Path, events_per_week: float, merge_gap_windows: int, min_sensor_share: float,
                  min_red_windows: float):
    art = run_dir / "artefacts"
    metadata = json.loads((art / "training_metadata.json").read_text())
    thresholds = json.loads((art / "thresholds.json").read_text())
    gy, yr = thresholds["green_yellow"], thresholds["yellow_red"]
    window_hours = metadata.get("window_rows", 120) * metadata.get("frequency_seconds", 15) / 3600
    max_gap = pd.Timedelta(hours=window_hours)

    index = pd.read_parquet(run_dir / "window_index.parquet")
    val_ids = json.loads((art / "split_window_ids.json").read_text())["val"]
    cal_scores = np.load(art / "training_error_distribution.npy")
    assert len(val_ids) == len(cal_scores), f"{run_dir}: calibration ids/scores length mismatch"
    calibration = pd.DataFrame({"window_id": val_ids, "anomaly_score": cal_scores}).merge(index, on="window_id")

    h, n_cal_events = calibrate_cusum_h(
        calibration, gy, yr, events_per_day=events_per_week / 7, window_hours=window_hours,
        merge_gap_windows=merge_gap_windows, max_gap=max_gap, min_red_windows=min_red_windows,
    )

    test = pd.read_csv(run_dir / "inference" / "test_windows.csv", parse_dates=["window_start", "window_end"])
    test["top_sensors"] = test["top_sensors"].fillna("").map(lambda s: [x for x in s.split(",") if x])
    events = extract_cusum_events(test, gy, yr, h, merge_gap_windows=merge_gap_windows, max_gap=max_gap)
    fixed = pd.read_csv(run_dir / "inference" / "test_events.csv", parse_dates=["start", "end"])

    # Labels -- evaluation only, after h is fixed.
    equipment = run_dir.name.split("_c")[0]
    firings = load_firings(Path("data") / equipment / f"{equipment}_event_labels_long.parquet",
                           set(metadata["sensor_columns"]), min_sensor_share)
    w_starts, w_ends = test["window_start"].to_numpy(), test["window_end"].to_numpy()
    in_test = {nid: f for nid, f in firings.items() if any_inside(f["timestamps"], w_starts, w_ends)}
    base = caught_firings(in_test, fixed)

    nongreen = int(test["zone"].isin(["yellow", "red"]).sum())
    row = {
        "component": run_dir.name,
        "h": round(h, 3),
        "h_floor": round(min_red_windows * float(np.log(yr / gy)), 3),
        "h_in_red_windows": round(h / float(np.log(yr / gy)), 2),
        "calibration_days": round(len(calibration) * window_hours / 24, 1),
        "calibration_events": n_cal_events,
        "test_windows": len(test),
        "test_days": round(len(test) * window_hours / 24, 1),
        "nongreen_windows": nongreen,
        "events_fixed_N1": len(fixed),
        "events_fixed_N2": int((fixed["n_windows"] >= 2).sum()),
        "events_fixed_N3": int((fixed["n_windows"] >= 3).sum()),
        "events_cusum": len(events),
        "nongreen_windows_in_cusum_events": int(events["n_nongreen"].sum()) if len(events) else 0,
        "events_cusum_single_window": int((events["n_windows"] == 1).sum()) if len(events) else 0,
        "firings_in_test": len(in_test),
        "firings_caught_N1": len(base),
        "firings_caught_N2": len(caught_firings(in_test, fixed[fixed["n_windows"] >= 2])),
        "firings_caught_N3": len(caught_firings(in_test, fixed[fixed["n_windows"] >= 3])),
        "firings_caught_cusum": len(caught_firings(in_test, events)),
        "firings_lost_cusum_vs_N1": len(base - caught_firings(in_test, events)),
    }
    return row, events


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--events-per-week", type=float, default=3.0,
                        help="False-event budget on the calibration split -- the one tuning knob (label-free).")
    parser.add_argument("--merge-gap-windows", type=int, default=2, help="Hysteresis: merge events this close.")
    parser.add_argument("--min-sensor-share", type=float, default=0.5)
    parser.add_argument("--min-red-windows", type=float, default=0.25,
                        help="Floor on h, in red-window equivalents of evidence (label-free).")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        row, events = run_component(Path(run), args.events_per_week, args.merge_gap_windows, args.min_sensor_share,
                                    args.min_red_windows)
        rows.append(row)
        events.assign(top_sensors=events["top_sensors"].map(",".join)).to_csv(out / f"{row['component']}_cusum_events.csv", index=False)
        logger.info("%s: h=%.3f, %d non-green windows -> %d CUSUM events (fixed N=1: %d)",
                    row["component"], row["h"], row["nongreen_windows"], row["events_cusum"], row["events_fixed_N1"])
    pd.DataFrame(rows).to_csv(out / "cusum_summary.csv", index=False)


if __name__ == "__main__":
    main()
