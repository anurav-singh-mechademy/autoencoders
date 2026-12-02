"""Robust scaling and window construction for sensor data."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)

WINDOW_ROWS = 120  # 30 minutes at 15-second intervals


@dataclass
class ColumnFilterResult:
    """Result of low-variance / constant column removal."""

    kept_columns: list[str]
    removed_columns: list[str]
    variances: dict[str, float]


def compute_spread_steps(
    values: np.ndarray,
    spread_percentiles: tuple[float, float] = (0.5, 99.5),
) -> float:
    """How many of its own resolution steps a sensor's bulk range spans.

    spread     = P_hi - P_lo of the sensor's values (NaN ignored);
    resolution = median gap between consecutive DISTINCT values inside
                 [P_lo, P_hi] -- the sensor's effective quantisation step
                 (0.254 for a 0.254-step vibration probe, ~1e-6 or smaller
                 for an analogue signal);
    steps      = spread / resolution.

    Both spread and resolution are in the sensor's own units, so the ratio
    is unit-free: a flow logged in m^3/s and the same flow in m^3/h give
    the same answer. Constant (or constant-in-bulk) sensors give 0, a 0/1
    status bit gives 1, an analogue signal gives a very large number.
    Percentiles (not min/max) keep a single glitch from making a dead
    sensor look alive; widen them to keep sensors whose only movement is
    rare excursions.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    lo, hi = np.percentile(x, spread_percentiles)
    spread = hi - lo
    if spread <= 0:
        return 0.0
    levels = np.unique(x[(x >= lo) & (x <= hi)])
    gaps = np.diff(levels)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return 0.0
    return float(spread / np.median(gaps))


def remove_low_spread_columns(
    df: pd.DataFrame,
    sensor_columns: list[str],
    min_spread_steps: float = 2.0,
    spread_percentiles: tuple[float, float] = (0.5, 99.5),
) -> ColumnFilterResult:
    """Remove sensor columns whose bulk range spans fewer than
    min_spread_steps of their own resolution (see compute_spread_steps).

    Unit-independent replacement for remove_low_variance_columns: an
    absolute variance cutoff depends on the units a tag is logged in
    (verified: feed flow 5FIT9401A in m^3/s has variance 8.5e-6 and was
    dropped by the 1e-5 cutoff despite varying ~5% around its median,
    while the same flow in m^3/h would have variance ~110). This instead
    asks whether the sensor moves by more than its own measurement
    resolution. Default min_spread_steps=2 drops constant / constant-in
    -bulk sensors (0 steps) and two-level status bits (1 step), and keeps
    anything with three or more levels in its bulk range.

    The returned ColumnFilterResult's `variances` field holds the per
    -column step counts.
    """
    steps = {c: compute_spread_steps(df[c].to_numpy(), spread_percentiles) for c in sensor_columns}
    low = [c for c in sensor_columns if steps[c] < min_spread_steps]
    kept = [c for c in sensor_columns if c not in low]

    logger.info(
        "Low-spread filter: removed %d / %d columns (bulk P%g-P%g range < %g resolution steps). Removed: %s",
        len(low), len(sensor_columns), spread_percentiles[0], spread_percentiles[1], min_spread_steps,
        {c: round(steps[c], 2) for c in low},
    )

    return ColumnFilterResult(kept_columns=kept, removed_columns=low, variances=steps)


def remove_low_variance_columns(
    df: pd.DataFrame,
    sensor_columns: list[str],
    variance_threshold: float = 1e-5,
) -> ColumnFilterResult:
    """Remove sensor columns with variance below a threshold.

    Constant or near-constant sensors (e.g. boolean run-status, stuck
    sensors) add noise to the autoencoder without useful signal. This
    step drops them before training.

    Args:
        df: Input DataFrame.
        sensor_columns: List of sensor column names to evaluate.
        variance_threshold: Columns with variance <= this are removed.

    Returns:
        ColumnFilterResult with kept/removed lists and per-column variances.
    """
    variances = df[sensor_columns].var(numeric_only=True)

    low_var = variances[variances <= variance_threshold].index.tolist()
    kept = [c for c in sensor_columns if c not in low_var]

    logger.info(
        "Low-variance filter: removed %d / %d columns (threshold=%.1e). "
        "Removed: %s",
        len(low_var), len(sensor_columns), variance_threshold, low_var,
    )

    return ColumnFilterResult(
        kept_columns=kept,
        removed_columns=low_var,
        variances={str(k): float(v) for k, v in variances.items()},
    )


@dataclass
class NullOrStuckFilterResult:
    """Result of the per-window null-or-stuck column filter."""

    kept_columns: list[str]
    removed_columns: list[str]
    null_pct: dict[str, float]   # % of fixed-size windows each column was null in
    stuck_pct: dict[str, float]  # % of fixed-size windows each column was flat in


def remove_null_or_stuck_columns(
    df: pd.DataFrame,
    sensor_columns: list[str],
    window_size: int = WINDOW_ROWS,
    max_null_pct: float = 50.0,
    max_stuck_pct: float = 100.0,
    stuck_atol: float = 1e-9,
) -> NullOrStuckFilterResult:
    """Remove sensor columns that are null in more than max_null_pct, or
    flat ("stuck") in more than max_stuck_pct, of the file's fixed-size
    windows.

    remove_low_variance_columns() can't catch a sensor that's null/flat MOST
    of the time but has a few genuine excursions spread across a long
    series -- those are enough to give it healthy-looking whole-file
    variance, even though it's dead at the window granularity the model
    actually trains on.

    Null and stuck are scored and thresholded SEPARATELY, deliberately: a
    null sensor is missing data, unambiguously a data-quality problem: a
    flat/stuck sensor is frequently just deadband-/compression-logging, or a
    real steady operating state -- genuine signal, not a fault. The default
    max_stuck_pct=100.0 means a window-fraction can never exceed it (100% is
    the ceiling, and this checks "greater than"), so by default this
    function drops a column ONLY for being null-dominated, never merely for
    being stuck -- a sensor that's flat in every single window still trains
    fine (the model just learns to reconstruct a constant). A truly
    always-constant-since-the-dawn-of-time sensor is caught anyway, by
    remove_low_variance_columns()'s independent whole-file check. Lower
    max_stuck_pct explicitly if you do want to cull frequently-stuck sensors.

    Args:
        df: Input DataFrame (raw, unscaled -- run this before fit_robust_scaler
            so a column dropped here never influences the scaler).
        sensor_columns: List of sensor column names to evaluate.
        window_size: Rows per window -- must match construct_windows(_with_metadata)'s
            window_size for "per window" to mean the same thing downstream.
        max_null_pct: Columns null in more than this % of windows are removed.
        max_stuck_pct: Columns flat in more than this % of windows are removed.
        stuck_atol: Absolute tolerance for "flat" within a window -- matches
            sensor_dropout's historical default (sensor_dropout itself no
            longer checks "stuck" at all -- see its module docstring).

    Returns:
        NullOrStuckFilterResult with kept/removed lists and per-column %.
    """
    values = df[sensor_columns].to_numpy(dtype=float)
    n_rows = len(values)
    n_windows = n_rows // window_size

    null_counts = np.zeros(len(sensor_columns))
    stuck_counts = np.zeros(len(sensor_columns))
    for i in range(n_windows):
        w = values[i * window_size:(i + 1) * window_size]
        is_null = np.isnan(w).any(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            spread = np.nanmax(w, axis=0) - np.nanmin(w, axis=0)
        is_stuck = np.nan_to_num(spread, nan=0.0) <= stuck_atol
        null_counts += is_null
        stuck_counts += is_stuck

    if n_windows:
        null_pct_arr = null_counts / n_windows * 100
        stuck_pct_arr = stuck_counts / n_windows * 100
    else:
        null_pct_arr = np.zeros(len(sensor_columns))
        stuck_pct_arr = np.zeros(len(sensor_columns))
    null_pct = {c: float(p) for c, p in zip(sensor_columns, null_pct_arr)}
    stuck_pct = {c: float(p) for c, p in zip(sensor_columns, stuck_pct_arr)}

    removed = [
        c for c in sensor_columns
        if null_pct[c] > max_null_pct or stuck_pct[c] > max_stuck_pct
    ]
    kept = [c for c in sensor_columns if c not in removed]

    logger.info(
        "Null-or-stuck filter: removed %d / %d columns (max_null_pct=%.0f%%, max_stuck_pct=%.0f%% "
        "of %d windows). Removed: %s",
        len(removed), len(sensor_columns), max_null_pct, max_stuck_pct, n_windows, removed,
    )

    return NullOrStuckFilterResult(
        kept_columns=kept,
        removed_columns=removed,
        null_pct=null_pct,
        stuck_pct=stuck_pct,
    )


@dataclass
class ScalerResult:
    """Container for a fitted scaler and its metadata."""

    scaler: RobustScaler
    sensor_columns: list[str]
    n_sensors: int
    medians: np.ndarray
    iqrs: np.ndarray


def fit_robust_scaler(
    df: pd.DataFrame,
    sensor_columns: list[str],
) -> ScalerResult:
    """Fit a RobustScaler on the training data.

    Formula: X_scaled = (X - median) / IQR
    The scaler is fit ONLY on training data and reused at inference. Never refit on live data.
    """
    scaler = RobustScaler()
    scaler.fit(df[sensor_columns].values)

    return ScalerResult(
        scaler=scaler,
        sensor_columns=sensor_columns,
        n_sensors=len(sensor_columns),
        medians=scaler.center_,
        iqrs=scaler.scale_,
    )


def fit_robust_scaler_winsorized(
    df: pd.DataFrame,
    sensor_columns: list[str],
    winsor_percentiles: tuple[float, float] = (1.0, 99.0),
) -> ScalerResult:
    """Fit a RobustScaler on training data, then floor its per-column scale_
    at the column's winsorised standard deviation.

    Formula: X_scaled = (X - median) / max(IQR, winsorised_std(P1, P99))

    Plain RobustScaler's IQR can be near-zero for a dead-band-logged tag
    (long flat stretches, occasional real excursions) -- dividing by that
    tiny IQR blows even a normal-range excursion up to an enormous z-score,
    letting a handful of degenerate columns dominate the loss (see
    apply_tail_compression's docstring for the same failure mode addressed
    a different way). Winsorising at P1/P99 before taking std() caps the
    influence of the extreme tail itself, so a column's winsorised std is a
    stable estimate of its "normal" spread even when its IQR is degenerate;
    flooring IQR at that value (never lowering it -- max(), not replace)
    only kicks in for exactly the degenerate columns, leaving well-behaved
    columns' scaling untouched.

    The scaler is fit ONLY on training data and reused at inference. Never refit on live data.
    """
    scaler = RobustScaler()
    scaler.fit(df[sensor_columns].values)

    values = df[sensor_columns].to_numpy(dtype=float)
    lo_pct, hi_pct = winsor_percentiles
    # NaN-aware throughout -- sklearn's RobustScaler.fit() already tolerates
    # NaN (nanpercentile-based internally), so a column with a real gap
    # (comms dropout, sensor swap) still gets a valid scaler.scale_; plain
    # np.percentile/.std() propagate a single NaN to the WHOLE column's
    # result, which silently fell through to this function's "degenerate
    # column" fallback (floored_scale <= 0 -> 1.0) for every column with
    # even one missing value -- verified this happened for several 5K512B
    # columns with ~1-2% NaN rows, corrupting their scale to 1.0 against a
    # true range in the hundreds of thousands and blowing up train/val loss.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo, hi = np.nanpercentile(values, [lo_pct, hi_pct], axis=0)
        winsorized = np.clip(values, lo, hi)
        winsor_std = np.nanstd(winsorized, axis=0, ddof=1)

    floored_scale = np.maximum(scaler.scale_, winsor_std)
    # Guard against a column that's degenerate under BOTH measures (e.g. a
    # near-constant sensor that slipped past the upstream variance filters)
    # -- dividing by zero would produce inf/NaN rather than a merely large
    # z-score.
    floored_scale = np.where(floored_scale > 0, floored_scale, 1.0)
    scaler.scale_ = floored_scale

    return ScalerResult(
        scaler=scaler,
        sensor_columns=sensor_columns,
        n_sensors=len(sensor_columns),
        medians=scaler.center_,
        iqrs=scaler.scale_,
    )


def apply_scaling(
    df: pd.DataFrame,
    scaler_result: ScalerResult,
    tail_compression_scale: Optional[float] = None,
) -> pd.DataFrame:
    """Apply a fitted RobustScaler to a DataFrame.

    Args:
        tail_compression_scale: If set (call it c), apply the generalized
            inverse hyperbolic sine transform c * asinh(z / c) to the
            RobustScaler output z, where z = (x - median) / IQR.

            RobustScaler divides by the interquartile range, which is
            near-zero for tags that sit in a narrow band almost all the
            time (deadband-logged sensors, gas-composition fractions,
            analyzer-fault readings). A glitch reading on such a tag --
            confirmed on real historian data as a correlated event, tens of
            tags spiking together at one timestamp, not independent per-tag
            noise -- then rescales to a z-score in the thousands or more,
            which swamps the MSE loss and prevents the autoencoder from
            learning anything from the other (well-behaved) sensors.

            asinh(x) behaves like x for |x| << c (so normal-range readings,
            and genuine large-but-real excursions up to roughly c, pass
            through close to unchanged) and like sign(x)*c*log(2|x|/c) for
            |x| >> c (so a 2e9 z-score compresses to roughly 20*log(4e9) =
            ~440, not the ~20 a hard clip would give, and stays strictly
            larger than a milder 100-sigma glitch -- relative severity, and
            the gradient, are preserved instead of saturating to a flat
            zero-gradient plateau). This is the generalized/inverse
            hyperbolic sine (IHS) transform (Johnson 1949; Burbidge, Magee
            & Robb 1988) -- a standard variance-stabilizing alternative to
            log() for data that (unlike a log-transform target) can be zero
            or negative, used for exactly this "narrow normal band + rare
            extreme excursion" distribution shape in econometrics and
            high-dynamic-range instrument data (e.g. flow cytometry).
            Unlike dropping the offending rows/windows, every reading stays
            in the series -- important for a monitoring pipeline where a
            timestamp can't simply be discarded from a live equipment feed.

            c sets where the transform bends from linear to logarithmic;
            pick it around the largest *genuine* excursion the sensor set
            shows (see configs/40_data.yaml for how that was estimated).
            None (default) preserves the original untransformed behaviour.

    Returns a new DataFrame with scaled sensor values and non-sensor columns preserved.
    """
    scaled_values = scaler_result.scaler.transform(
        df[scaler_result.sensor_columns].values
    )
    scaled_values = apply_tail_compression(scaled_values, tail_compression_scale)
    result = df.copy()
    result[scaler_result.sensor_columns] = scaled_values
    return result


def apply_tail_compression(
    scaled_values: np.ndarray,
    tail_compression_scale: Optional[float],
) -> np.ndarray:
    """c*asinh(z/c) tail compression on already-RobustScaler-transformed values.

    Split out of apply_scaling() so any other caller that scales data outside
    a DataFrame (e.g. a single raw inference window, already run through
    scaler.transform()) can apply the identical transform a model was
    calibrated with -- see apply_scaling()'s docstring for the full
    rationale. A no-op when tail_compression_scale is None.
    """
    if tail_compression_scale is None:
        return scaled_values
    c = tail_compression_scale
    return c * np.arcsinh(scaled_values / c)


def construct_windows(
    df: pd.DataFrame,
    window_size: int = WINDOW_ROWS,
    timestamp_column: str = "timestamp",
    sensor_columns: Optional[list[str]] = None,
    drop_incomplete: bool = True,
) -> list[np.ndarray]:
    """Segment a time-sorted DataFrame into fixed-size windows.

    Args:
        df: Input DataFrame, must be sorted by timestamp.
        window_size: Number of rows per window (default 120).
        timestamp_column: Name of the timestamp column.
        sensor_columns: Sensor columns to include. If None, uses all numeric columns.
        drop_incomplete: If True, discard the last window if it has fewer than window_size rows.

    Returns:
        List of numpy arrays, each of shape (window_size, n_sensors).
    """
    if sensor_columns is None:
        sensor_columns = [
            c for c in df.columns
            if c != timestamp_column and pd.api.types.is_numeric_dtype(df[c])
        ]

    values = df[sensor_columns].values
    n_rows = len(values)
    n_windows = n_rows // window_size

    windows = []
    for i in range(n_windows):
        start = i * window_size
        end = start + window_size
        windows.append(values[start:end])

    if not drop_incomplete and n_rows % window_size > 0:
        windows.append(values[n_windows * window_size:])

    logger.info(
        "Constructed %d complete windows of size %d from %d rows.",
        len(windows), window_size, n_rows,
    )
    return windows


def construct_windows_with_metadata(
    df: pd.DataFrame,
    window_size: int = WINDOW_ROWS,
    timestamp_column: str = "timestamp",
    sensor_columns: Optional[list[str]] = None,
) -> list[dict]:
    """Construct windows with associated metadata (start/end timestamps, index range).

    Returns:
        List of dicts: 'data' (ndarray), 'start_time', 'end_time',
        'start_idx', 'end_idx', 'window_id'.
    """
    if sensor_columns is None:
        sensor_columns = [
            c for c in df.columns
            if c != timestamp_column and pd.api.types.is_numeric_dtype(df[c])
        ]

    n_rows = len(df)
    n_windows = n_rows // window_size
    windows = []

    for i in range(n_windows):
        start = i * window_size
        end = start + window_size
        chunk = df.iloc[start:end]

        windows.append({
            "data": chunk[sensor_columns].values,
            "start_time": chunk[timestamp_column].iloc[0] if timestamp_column in chunk.columns else None,
            "end_time": chunk[timestamp_column].iloc[-1] if timestamp_column in chunk.columns else None,
            "start_idx": start,
            "end_idx": end,
            "window_id": i,
        })

    logger.info("Constructed %d windows with metadata.", len(windows))
    return windows


def compute_running_mask_exclusions(
    df: pd.DataFrame,
    running_columns: list[str],
    running_thresholds: list[float],
    mode: str = "and",
    window_size: int = WINDOW_ROWS,
    timestamp_column: str = "timestamp",
    min_running_pct: float = 100.0,
    exclude_after_start_hours: float = 1.0,
) -> np.ndarray:
    """Boolean array, one entry per window (same windowing convention as
    construct_windows_with_metadata / compute_event_touched_windows), True
    if the window should be EXCLUDED because the equipment wasn't (fully)
    running throughout it, or it falls within exclude_after_start_hours of a
    running-state start transition.

    Args:
        df: Raw (unscaled) DataFrame -- running_thresholds are physical
            values (e.g. Hz, RPM, amps), meaningless against scaled data.
        running_columns: Sensor column(s) whose value indicates run state
            (e.g. a speed or motor-current tag).
        running_thresholds: Per-column threshold; a row counts as "running"
            on that column when its value >= the threshold.
        mode: "and" (every configured column must indicate running -- e.g.
            two independent compressor strings both need to be up) or "or"
            (any one suffices).
        min_running_pct: A window is excluded unless at least this % of its
            rows are running. 100.0 (default) requires EVERY row running --
            "fully-running windows only".
        exclude_after_start_hours: Windows within this many hours AFTER a
            not-running -> running transition are excluded too, even if
            100% running themselves -- a fresh start hasn't reached thermal/
            mechanical steady-state yet, so "running" alone doesn't mean
            "representative of normal operation" the way it does once
            settled. 0 disables this check.

    Returns:
        Boolean array, one entry per window, True = exclude.
    """
    values = df[running_columns].to_numpy(dtype=float)
    thresholds = np.asarray(running_thresholds, dtype=float)
    above = values >= thresholds[None, :]
    if mode == "and":
        running = above.all(axis=1)
    elif mode == "or":
        running = above.any(axis=1)
    else:
        raise ValueError(f"Unknown mode={mode!r} -- expected 'and' or 'or'.")

    n_windows = len(running) // window_size
    trimmed = running[: n_windows * window_size].reshape(n_windows, window_size)
    running_pct = trimmed.mean(axis=1) * 100.0
    window_not_fully_running = running_pct < min_running_pct

    if exclude_after_start_hours > 0:
        starts = np.zeros(len(running), dtype=bool)
        starts[1:] = (~running[:-1]) & running[1:]
        if starts.any():
            start_flags = pd.Series(
                starts.astype(np.int8), index=pd.DatetimeIndex(df[timestamp_column]),
            )
            # Forward-only dilation -- only the period AFTER a start is
            # excluded, unlike compute_event_touched_windows' buffer_hours
            # which dilates both directions.
            near_start = start_flags.rolling(pd.Timedelta(hours=exclude_after_start_hours), min_periods=1).max().to_numpy() > 0
        else:
            near_start = np.zeros(len(running), dtype=bool)
        near_start_trimmed = near_start[: n_windows * window_size].reshape(n_windows, window_size)
        window_near_start = near_start_trimmed.any(axis=1)
    else:
        window_near_start = np.zeros(n_windows, dtype=bool)

    logger.info(
        "Running-mask: %d / %d windows not fully running (>=%.0f%% required), %d additionally "
        "within %.1fh of a start -- %d excluded total.",
        int(window_not_fully_running.sum()), n_windows, min_running_pct,
        int((window_near_start & ~window_not_fully_running).sum()), exclude_after_start_hours,
        int((window_not_fully_running | window_near_start).sum()),
    )
    return window_not_fully_running | window_near_start


def compute_event_touched_windows(
    df: pd.DataFrame,
    window_size: int = WINDOW_ROWS,
    active_nodes_column: str = "n_active_nodes",
    timestamp_column: str = "timestamp",
    buffer_hours: float = 0.0,
) -> np.ndarray:
    """Boolean array, one entry per window, True if that window was touched
    by >=1 labeled ground-truth event node.

    Uses the SAME windowing convention as construct_windows_with_metadata
    (window i covers rows [i*window_size, (i+1)*window_size), trailing
    incomplete window dropped), so the returned array can be indexed
    directly by the window_id construct_windows_with_metadata assigns.

    Args:
        df: A DataFrame carrying the ground-truth bookkeeping column (e.g. a
            *_combined_with_events.parquet file's own n_active_nodes column
            -- excluded from sensor_columns via data.exclude_columns, but
            still present in the DataFrame itself; apply_scaling() preserves
            non-sensor columns, so this works on either the raw or scaled df).
        active_nodes_column: Name of the per-row active-node-count column.
        timestamp_column: Name of the timestamp column -- only read when
            buffer_hours > 0 (needed to dilate by wall-clock time rather
            than row count, since a row-count buffer would silently mean
            something different across equipment sampled at different rates
            or with comms gaps).
        buffer_hours: If > 0, a row counts as "event-touched" if it falls
            within this many hours of ANY row with active_nodes_column > 0
            (before or after -- e.g. 2.0 excludes the 2h leading up to an
            event and the 2h after it decays), not just rows during the
            event itself. This targets the same failure mode
            exclude_event_touched_windows(buffer_hours=0) doesn't: a fault
            often has a build-up/wind-down period the discrete rule-trigger
            span misses, so windows just outside it still look anomalous
            relative to true "normal" even though no rule was active yet.
            0.0 (default) preserves the original exact-overlap behaviour.

    Raises:
        KeyError if active_nodes_column isn't in df -- silently treating
        "no ground truth available" as "nothing is event-touched" would let
        every window through unfiltered with no warning.
    """
    if active_nodes_column not in df.columns:
        raise KeyError(
            f"'{active_nodes_column}' not found in the input data -- can't determine which "
            "windows are event-touched without it."
        )
    values = df[active_nodes_column].to_numpy()

    if buffer_hours > 0:
        if timestamp_column not in df.columns:
            raise KeyError(
                f"'{timestamp_column}' not found in the input data -- can't dilate by wall-clock "
                "time without it. Pass buffer_hours=0 to skip dilation."
            )
        active = pd.Series(
            (values > 0).astype(np.int8),
            index=pd.DatetimeIndex(df[timestamp_column]),
        )
        # Dilate both directions: a plain rolling() window only looks
        # backward from each timestamp (covers the "after an event" decay),
        # so the same rolling max is applied to the time-reversed series to
        # also cover "before an event" build-up, then the two are combined.
        forward_reach = active.rolling(pd.Timedelta(hours=buffer_hours), min_periods=1).max()
        backward_reach = active.iloc[::-1].rolling(pd.Timedelta(hours=buffer_hours), min_periods=1).max().iloc[::-1]
        dilated = np.maximum(forward_reach.to_numpy(), backward_reach.to_numpy())
        values = dilated

    n_windows = len(values) // window_size
    trimmed = values[: n_windows * window_size].reshape(n_windows, window_size)
    return (trimmed > 0).any(axis=1)


def compute_window_max_row_gap_seconds(
    df: pd.DataFrame,
    window_size: int = WINDOW_ROWS,
    timestamp_column: str = "timestamp",
) -> np.ndarray:
    """Per window (construct_windows_with_metadata's convention): the longest
    time gap between two consecutive rows inside it, in seconds."""
    n_windows = len(df) // window_size
    if window_size < 2 or n_windows == 0:
        return np.zeros(n_windows)
    ts = pd.to_datetime(df[timestamp_column]).to_numpy()[: n_windows * window_size]
    gaps = np.diff(ts.reshape(n_windows, window_size), axis=1)
    return gaps.max(axis=1) / np.timedelta64(1, "s")


def compute_gap_straddling_windows(
    df: pd.DataFrame,
    window_size: int = WINDOW_ROWS,
    timestamp_column: str = "timestamp",
    max_gap_minutes: float = 30.0,
) -> np.ndarray:
    """Boolean array, one entry per window (construct_windows_with_metadata's
    convention), True if the window contains a row-to-row time gap longer
    than max_gap_minutes.

    Windows are cut by row count, so once the run-status filter has removed
    stopped rows a window can start before a stop and end after the restart
    -- one "30-minute" window spanning hours or weeks, mixing pre-stop and
    post-restart data. Such a window isn't a contiguous observation and is
    excluded from every split, the same way null-dominated windows are.
    """
    straddles = compute_window_max_row_gap_seconds(df, window_size, timestamp_column) > max_gap_minutes * 60
    logger.info(
        "Gap check: %d / %d windows contain a time gap > %.0f min.",
        int(straddles.sum()), len(straddles), max_gap_minutes,
    )
    return straddles
