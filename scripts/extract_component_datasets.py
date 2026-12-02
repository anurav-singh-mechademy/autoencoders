#!/usr/bin/env python
"""Extract per-component sensor datasets from an equipment's source parquet.

Reads a component -> sensor map (platform export: equipment_tag, component_id,
component_name, related_sensors[internal_tag, name, unit, variable_role]) and,
for each component, writes the timestamp + that component's sensor columns
from the equipment's source file: data/<equipment_name>.parquet by default
(e.g. "data/Steam Turbine Generator A.parquet"), or whatever --source
EQ=PATH overrides it with.

Sensor columns keep their historian tag names (not every sensor in the map
has a variable_role, and the same tag can play different roles in different
components); the event bookkeeping columns (n_active_nodes,
active_node_ids) are carried through when the source has them. Rows off the
--freq-seconds grid on which every one of the component's sensors is null
are dropped (some exports interleave other tags' faster samples as extra,
otherwise-empty timestamps); off-grid rows carrying any value are kept. A
sidecar <name>.meta.json records the sensor_id/name/unit/variable_role (where
known) behind every column.

Usage:
    python scripts/extract_component_datasets.py \\
        --map data/components/component_sensor_map.json \\
        --output data/components_running \\
        --run-status 5ST901A=ST901A-STNO-RS-OP --run-status 5P921A=P921A-PUCE-RS-OP
"""

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from autoencoder.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

EVENT_COLUMNS = ["n_active_nodes", "active_node_ids"]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def dataset_name(component: dict) -> str:
    """e.g. 5ST901A_c87_control_valve_a"""
    return f"{component['equipment_tag']}_c{component['component_id']}_{slugify(component['component_name'])}"


def extract_component(
    component: dict, source: Path, output_dir: Path, freq_seconds: int, run_status_tag: str | None = None,
) -> Path:
    """run_status_tag: when given, keep only rows where that 0/1 column == 1
    (null status counts as not running) and carry it as a `run_status` column."""
    eq = component["equipment_tag"]
    sensors = component["related_sensors"]

    tags = [s["internal_tag"] for s in sensors]
    if len(set(tags)) != len(tags):
        raise ValueError(f"Duplicate internal_tag in component {component['component_id']}: {tags}")

    available = set(pq.read_schema(source).names)
    missing = [s["internal_tag"] for s in sensors if s["internal_tag"] not in available]
    if run_status_tag and run_status_tag not in available:
        missing.append(run_status_tag)
    if missing:
        raise KeyError(f"{source} is missing tag(s) {missing} for component {component['component_id']}")

    event_cols = [c for c in EVENT_COLUMNS if c in available]
    status_cols = [run_status_tag] if run_status_tag and run_status_tag not in tags else []
    df = pq.read_table(source, columns=["timestamp", *tags, *status_cols, *event_cols]).to_pandas()
    if run_status_tag:
        df["run_status"] = df[run_status_tag]
        df = df.drop(columns=status_cols)

    ts = df["timestamp"]
    off_grid = (ts - ts.dt.floor(f"{freq_seconds}s")) != pd.Timedelta(0)
    empty_off_grid = off_grid & df[tags].isna().all(axis=1)
    n_kept_off_grid = int((off_grid & ~empty_off_grid).sum())
    df = df[~empty_off_grid].reset_index(drop=True)
    if empty_off_grid.any():
        logger.info("Dropped %d empty off-grid row(s) from %s", int(empty_off_grid.sum()), source)
    if n_kept_off_grid:
        logger.warning("Kept %d off-grid row(s) with data for component %s", n_kept_off_grid, component["component_id"])

    run_filter = None
    if run_status_tag:
        status = df["run_status"]
        running = status == 1
        run_filter = {
            "run_status_tag": run_status_tag,
            "rows_before": len(df),
            "rows_not_running": int((status == 0).sum()),
            "rows_null_status": int(status.isna().sum()),
        }
        df = df[running].reset_index(drop=True)
        logger.info(
            "Run-status filter %s: kept %d / %d rows (%d stopped, %d null status)",
            run_status_tag, len(df), run_filter["rows_before"],
            run_filter["rows_not_running"], run_filter["rows_null_status"],
        )

    name = dataset_name(component)
    out_dir = output_dir / eq
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.parquet"
    df.to_parquet(out_path, index=False)

    meta = {
        **{k: v for k, v in component.items() if k != "related_sensors"},
        "source_file": str(source),
        "n_rows": len(df),
        "n_empty_off_grid_rows_dropped": int(empty_off_grid.sum()),
        "run_status_filter": run_filter,
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "event_columns": event_cols,
        "columns": {
            s["internal_tag"]: {
                "sensor_id": s["sensor_id"],
                "name": s.get("name"),
                "unit": s.get("unit"),
                "variable_role": s.get("variable_role"),
                "null_pct": round(float(df[s["internal_tag"]].isna().mean() * 100), 2),
            }
            for s in sensors
        },
    }
    with open(out_dir / f"{name}.meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Wrote %s (%d rows, %d sensors)", out_path, len(df), len(sensors))
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", required=True, help="Component -> sensor map JSON (list of components)")
    parser.add_argument("--data-dir", default="data", help="Directory holding <equipment_name>.parquet source files")
    parser.add_argument(
        "--source", action="append", default=[], metavar="EQ=PATH",
        help="Override an equipment's source file, e.g. 5ST901A=data/5ST901A/5ST901A_combined_with_events.parquet",
    )
    parser.add_argument("--output", default="data/components", help="Output directory")
    parser.add_argument("--freq-seconds", type=int, default=15, help="Sampling grid; empty off-grid rows are dropped")
    parser.add_argument(
        "--run-status", action="append", default=[], metavar="EQ=TAG",
        help="Keep only rows where TAG == 1 for that equipment, e.g. 5P921A=P921A-PUCE-RS-OP",
    )
    args = parser.parse_args()

    overrides = dict(s.split("=", 1) for s in args.source)
    run_status = dict(s.split("=", 1) for s in args.run_status)
    with open(args.map) as f:
        components = json.load(f)
    for component in components:
        eq = component["equipment_tag"]
        source = Path(overrides.get(eq, Path(args.data_dir) / f"{component['equipment_name']}.parquet"))
        extract_component(component, source, Path(args.output), args.freq_seconds, run_status.get(eq))


if __name__ == "__main__":
    main()
