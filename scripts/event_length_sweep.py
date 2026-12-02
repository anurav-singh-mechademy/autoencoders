#!/usr/bin/env python
"""Sweep the minimum event length N and measure what survives.

An event is a block of consecutive non-green test windows (see
autoencoder.alerting.episodes.extract_nongreen_events). Requiring an event
to span at least N windows suppresses short blips -- this script measures,
for each component run and each N:

  * events surviving: events with n_windows >= N;
  * rule firings caught: known rule firings (event_labels_long nodes) that
    are relevant to the component (>= --min-sensor-share of the rule's
    sensors are among the component's own sensors -- a single shared
    context tag like STGA-MW doesn't make a rule relevant), that are active
    during the test split, and that have >= 1 active timestamp inside a
    surviving event;
  * rule firings lost: caught at N=1 (all events kept) but not at N.

Inputs per component: <run>/inference/test_events.csv and test_windows.csv
(written by main.py's step_infer) and <run>/artefacts/training_metadata.json.

Usage:
    python scripts/event_length_sweep.py \\
        --runs output_components/5ST901A_c464 output_components/5P921A_c479 ... \\
        --output output_components/event_length_sweep
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from autoencoder.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def load_firings(labels_path: Path, sensors: set[str], min_sensor_share: float) -> dict[int, dict]:
    """node_id -> {rule, sensors, timestamps} for firings where at least
    min_sensor_share of the rule's sensors are in `sensors`."""
    labels = pd.read_parquet(labels_path)
    firings = {}
    for node_id, g in labels.groupby("node_id"):
        node_sensors = set(g["sensors"].iloc[0])
        if len(node_sensors & sensors) < min_sensor_share * len(node_sensors):
            continue
        firings[int(node_id)] = {
            "rule": g["rule_slug"].iloc[0],
            "sensors": sorted(node_sensors),
            "timestamps": np.sort(pd.to_datetime(g["timestamp"]).to_numpy()),
        }
    return firings


def any_inside(timestamps: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> bool:
    """True if any timestamp falls inside any [start, end] interval."""
    for s, e in zip(starts, ends):
        i = np.searchsorted(timestamps, s, side="left")
        if i < len(timestamps) and timestamps[i] <= e:
            return True
    return False


def sweep_component(run_dir: Path, n_values: list[int], min_sensor_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = json.loads((run_dir / "artefacts" / "training_metadata.json").read_text())
    sensors = set(metadata["sensor_columns"])
    equipment = run_dir.name.split("_c")[0]
    firings = load_firings(Path("data") / equipment / f"{equipment}_event_labels_long.parquet", sensors, min_sensor_share)

    windows = pd.read_csv(run_dir / "inference" / "test_windows.csv", parse_dates=["window_start", "window_end"])
    events = pd.read_csv(run_dir / "inference" / "test_events.csv", parse_dates=["start", "end"])

    # Firings active during the test split at all -- the denominator.
    w_starts, w_ends = windows["window_start"].to_numpy(), windows["window_end"].to_numpy()
    in_test = {nid: f for nid, f in firings.items() if any_inside(f["timestamps"], w_starts, w_ends)}

    caught = {}
    for n in n_values:
        kept = events[events["n_windows"] >= n]
        e_starts, e_ends = kept["start"].to_numpy(), kept["end"].to_numpy()
        caught[n] = {nid for nid, f in in_test.items() if any_inside(f["timestamps"], e_starts, e_ends)}

    base = caught[min(n_values)]
    rows = []
    for n in n_values:
        rows.append({
            "component": run_dir.name,
            "N": n,
            "events_surviving": int((events["n_windows"] >= n).sum()),
            "nongreen_windows_in_surviving_events": int(events.loc[events["n_windows"] >= n, "n_windows"].sum()),
            "firings_in_test": len(in_test),
            "firings_caught": len(caught[n]),
            "firings_lost": len(base - caught[n]),
        })
    detail = pd.DataFrame([
        {"component": run_dir.name, "node_id": nid, "rule": f["rule"], "sensors": ",".join(f["sensors"]),
         "first_active": pd.Timestamp(f["timestamps"][0]), "last_active": pd.Timestamp(f["timestamps"][-1]),
         **{f"caught_N{n}": nid in caught[n] for n in n_values}}
        for nid, f in in_test.items()
    ])
    return pd.DataFrame(rows), detail


def plot_component(ax, df: pd.DataFrame, title: str):
    n = df["N"].to_numpy()
    ax.bar(n, df["events_surviving"], color="#4C78A8", alpha=0.85, label="events surviving")
    for x, y in zip(n, df["events_surviving"]):
        ax.text(x, y, str(y), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("min event length N (windows of 30 min)")
    ax.set_ylabel("events surviving", color="#4C78A8")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{x}\n(all)" if x == 1 else str(x) for x in n])

    ax2 = ax.twinx()
    total = int(df["firings_in_test"].iloc[0])
    ax2.plot(n, df["firings_lost"], "o-", color="#E45756", label="rule firings lost")
    ax2.plot(n, df["firings_caught"], "s--", color="#54A24B", label="rule firings caught")
    ax2.set_ylabel(f"rule firings (of {total} in test)")
    ax2.set_ylim(-0.5, max(total, 1) + 0.5)
    if total == 0:
        ax2.text(0.5, 0.92, "no relevant rule firings in test split", transform=ax.transAxes,
                 ha="center", fontsize=8, color="#666666")
    ax2.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title(title, fontsize=9)
    return ax2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Component run directories (main.py --output)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-min", type=int, default=2)
    parser.add_argument("--n-max", type=int, default=6)
    parser.add_argument("--min-sensor-share", type=float, default=0.5,
                        help="A rule firing counts for a component when at least this share of the rule's sensors "
                             "are among the component's sensors.")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # N=1 (every event) is always included as the baseline "lost" is measured against.
    n_values = sorted({1, *range(args.n_min, args.n_max + 1)})

    results, details = [], []
    for run in args.runs:
        df, detail = sweep_component(Path(run), n_values, args.min_sensor_share)
        results.append(df)
        details.append(detail)
        logger.info("%s: %s", Path(run).name, df[["N", "events_surviving", "firings_caught", "firings_lost"]].to_dict("list"))

    all_df = pd.concat(results, ignore_index=True)
    all_df.to_csv(out / "event_length_sweep.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(out / "rule_firings_by_N.csv", index=False)

    for df in results:
        name = df["component"].iloc[0]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax2 = plot_component(ax, df, name)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)

    ncols = 2
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.4 * nrows), squeeze=False)
    for ax, df in zip(axes.flat, results):
        ax2 = plot_component(ax, df, df["component"].iloc[0])
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    h1, l1 = axes.flat[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "all_components.png", dpi=110)
    plt.close(fig)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
