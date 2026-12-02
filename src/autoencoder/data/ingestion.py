"""Data ingestion -- load sensor data from local files, S3, or DataFrames."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def read_parquet_robust(path: str | Path) -> pd.DataFrame:
    """Read a parquet file, working around a pyarrow limitation where a wide
    table containing large list<...> columns can fail to convert to pandas
    in one shot with:

        ArrowNotImplementedError: Nested data conversions not implemented
        for chunked array outputs

    Observed on a real export with list<string> columns (concurrent
    rule-slug/sensor unions per row) that grew large enough per-row (up to
    ~1,884 concurrent entries on one equipment) to force pyarrow to store
    the column across multiple internal chunks -- converting a *table*
    containing such a column hits this unimplemented path, even though
    converting each chunk of that column *alone* works fine. Plain
    pd.read_parquet() -- used for every other file in this pipeline --
    never hits this because none of them carry list-typed columns this
    large.

    Reads scalar/non-nested columns the normal (fast) way, and any list-typed
    columns separately, chunk by chunk, then reassembles one DataFrame.
    Behaves identically to pd.read_parquet(path) when there are no list
    columns or none large enough to trigger the bug.
    """
    schema = pq.read_schema(path)
    list_columns = [f.name for f in schema if pa.types.is_list(f.type) or pa.types.is_large_list(f.type)]
    scalar_columns = [name for name in schema.names if name not in list_columns]

    df = pd.read_parquet(path, columns=scalar_columns) if scalar_columns else pd.DataFrame(index=range(pq.ParquetFile(path).metadata.num_rows))

    for col in list_columns:
        table = pq.read_table(path, columns=[col])
        chunked = table.column(col)
        values = []
        for chunk in chunked.chunks:
            values.extend(chunk.to_pylist())
        df[col] = values

    return df


def load_data(path: str | Path, timestamp_column: str = "timestamp") -> pd.DataFrame:
    """Load sensor data from CSV or Parquet (local path or S3 URI).

    Auto-detects format from extension. Parses timestamp column and sorts by it.
    """
    path_str = str(path)
    logger.info("Loading data from: %s", path_str)

    if path_str.endswith(".parquet"):
        df = pd.read_parquet(path_str)
    else:
        df = pd.read_csv(path_str)

    if timestamp_column in df.columns:
        df[timestamp_column] = pd.to_datetime(df[timestamp_column])
        df = df.sort_values(timestamp_column).reset_index(drop=True)

    logger.info("Loaded %d rows, %d columns.", len(df), len(df.columns))
    return df


def detect_sensor_columns(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    exclude_columns: Optional[list[str]] = None,
) -> list[str]:
    """Auto-detect sensor columns -- all numeric columns except timestamp and exclusions."""
    exclude = {timestamp_column}
    if exclude_columns:
        exclude.update(exclude_columns)

    sensor_cols = [
        col for col in df.columns
        if col not in exclude and pd.api.types.is_numeric_dtype(df[col])
    ]
    logger.info("Detected %d sensor columns.", len(sensor_cols))
    return sorted(sensor_cols)


DEFAULT_TAG_TYPE_EXCLUDE_PATTERNS = ("-MLO-", "-MLD-", "5HS", "5XI")


def filter_tag_type_excluded_sensors(
    sensor_columns: list[str],
    patterns: tuple[str, ...] = DEFAULT_TAG_TYPE_EXCLUDE_PATTERNS,
) -> list[str]:
    """Drop sensor columns whose name matches a platform/non-process tag
    pattern -- an alternative to restrict_to_event_sensors
    (autoencoder.evaluation.ground_truth) that narrows the sensor set
    WITHOUT looking at any labels: '-MLO-'/'-MLD-' are platform ML-output/
    -deviation tags (the model's own upstream outputs, not raw process
    signal -- training on these would mean the model partly reconstructs
    another model's opinion), '5HS*' are hand switches and '5XI*' are
    status/alarm bits (both discrete operator/logic signals, not continuous
    process behaviour the reconstruction-error approach is built for).

    A tag matches if any pattern is a substring of its name (for '5HS'/'5XI')
    or appears anywhere in it (for '-MLO-'/'-MLD-', which are typically
    embedded mid-name, e.g. '5K501M-MLO-5TI-5809A').
    """
    kept = [c for c in sensor_columns if not any(p in c for p in patterns)]
    removed = [c for c in sensor_columns if c not in kept]
    logger.info(
        "Tag-type filter: removed %d / %d columns matching %s. Removed: %s",
        len(removed), len(sensor_columns), patterns, removed,
    )
    return kept


def validate_dataframe(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    expected_sensors: Optional[list[str]] = None,
) -> list[str]:
    """Validate a DataFrame. Returns list of error strings (empty = valid)."""
    errors: list[str] = []

    if timestamp_column not in df.columns:
        errors.append(f"Missing timestamp column: '{timestamp_column}'")

    if expected_sensors:
        missing = set(expected_sensors) - set(df.columns)
        if missing:
            errors.append(f"Missing sensor columns: {sorted(missing)}")

    sensor_cols = expected_sensors or [
        c for c in df.columns if c != timestamp_column
    ]
    non_numeric = [
        c for c in sensor_cols
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        errors.append(f"Non-numeric sensor columns: {non_numeric}")

    return errors


def resolve_run_status_config(data_cfg: dict) -> dict | None:
    """Read data.run_status from a config's `data` section.

    The run-status filter is mandatory: every dataset must either name its
    run-status column or opt out explicitly, so a forgotten setting can't
    silently train on stopped-equipment rows. Accepted shapes:

        run_status:
          column: "ST901A-STNO-RS-OP"   # 0/1 historian status tag
          running_value: 1              # optional, default 1

        run_status:
          enabled: false                # explicit opt-out (no status tag exists)

    Returns {"column", "running_value"}, or None when explicitly disabled.
    Raises ValueError when the key is missing or malformed.
    """
    run_cfg = data_cfg.get("run_status")
    if run_cfg is None:
        raise ValueError(
            "config data.run_status is not set -- every dataset must pass through the run-status "
            "filter before cleaning. Set data.run_status.column to the 0/1 run-status tag, or "
            "data.run_status.enabled: false to opt out explicitly."
        )
    if not run_cfg.get("enabled", True):
        return None
    column = run_cfg.get("column")
    if not column:
        raise ValueError("data.run_status is enabled but data.run_status.column is not set.")
    return {"column": column, "running_value": run_cfg.get("running_value", 1)}


def apply_run_status_filter(
    df: pd.DataFrame,
    run_status: dict | None,
) -> tuple[pd.DataFrame, dict]:
    """Keep only rows where the run-status column equals running_value.

    Null status counts as not running. Runs on the raw, time-sorted frame
    before any column filtering, scaling, windowing or cleaning, so every
    downstream step (and every consumer that re-derives window ids from the
    same file -- score_full_timeline, ground_truth) sees the same row set.

    Returns (filtered_df, summary). With run_status=None the frame is
    returned unchanged and summary["enabled"] is False.
    """
    if run_status is None:
        logger.warning("Run-status filter explicitly disabled -- all %d rows kept.", len(df))
        return df, {"enabled": False, "rows_before": len(df), "rows_after": len(df)}

    column = run_status["column"]
    if column not in df.columns:
        raise KeyError(f"Run-status column {column!r} not found in data.")
    status = df[column]
    running = status == run_status["running_value"]
    summary = {
        "enabled": True,
        "column": column,
        "running_value": run_status["running_value"],
        "rows_before": len(df),
        "rows_after": int(running.sum()),
        "rows_not_running": int((status.notna() & ~running).sum()),
        "rows_null_status": int(status.isna().sum()),
    }
    logger.info(
        "Run-status filter on %s == %s: kept %d / %d rows (%d not running, %d null status).",
        column, run_status["running_value"], summary["rows_after"], summary["rows_before"],
        summary["rows_not_running"], summary["rows_null_status"],
    )
    return df[running].reset_index(drop=True), summary
