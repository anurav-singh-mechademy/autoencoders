"""Collapse a per-window alert-level timeline into episode records.

apply_persistence() (see persistence.py) gives a running alert LEVEL --
this module turns that per-window timeline into (start, end, peak_level,
n_windows) records, the actual client-facing alert unit referenced
throughout the evaluation plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_SEVERITY = {"green": 0, "yellow": 1, "red": 2}


@dataclass
class Episode:
    """A contiguous run of non-"green" alert windows."""

    start_window_idx: int
    end_window_idx: int
    start: object   # window_start of the first window in the episode
    end: object     # window_end of the last window in the episode
    peak_level: str  # "yellow" or "red" -- the most severe level reached
    n_windows: int


def extract_episodes(
    alert_levels: list[str],
    window_starts: list,
    window_ends: list,
) -> list[Episode]:
    """Collapse a per-window alert-level timeline into episode records.

    An episode is a maximal contiguous run of non-"green" windows. Returns
    an empty list if there are no non-green windows at all (a slug/unit
    that never alerts is a valid, clean result, not an error).

    Args:
        alert_levels: Per-window alert level ("green"/"yellow"/"red"),
            already computed by apply_persistence (or equivalent).
        window_starts: Per-window start timestamp/value, same length/order.
        window_ends: Per-window end timestamp/value, same length/order.
    """
    if not (len(alert_levels) == len(window_starts) == len(window_ends)):
        raise ValueError("alert_levels, window_starts, window_ends must be the same length")

    episodes: list[Episode] = []
    n = len(alert_levels)
    i = 0
    while i < n:
        if alert_levels[i] == "green":
            i += 1
            continue
        start_i = i
        peak = alert_levels[i]
        while i < n and alert_levels[i] != "green":
            if _SEVERITY.get(alert_levels[i], 0) > _SEVERITY.get(peak, 0):
                peak = alert_levels[i]
            i += 1
        end_i = i - 1
        episodes.append(Episode(
            start_window_idx=start_i,
            end_window_idx=end_i,
            start=window_starts[start_i],
            end=window_ends[end_i],
            peak_level=peak,
            n_windows=end_i - start_i + 1,
        ))
    return episodes


def extract_nongreen_events(windows: "pd.DataFrame", max_gap=None) -> "pd.DataFrame":
    """Group scored windows into events: maximal blocks of consecutive
    non-green windows.

    Unlike extract_episodes (which walks a persistence alert-level timeline
    in list order), this works on raw per-window zones and decides
    "consecutive" from the windows themselves, so it is safe on a split
    whose windows aren't contiguous or chronologically ordered (e.g. the
    regime-stratified test split):

      * windows are sorted by window_id;
      * two non-green windows belong to the same event only if their
        window_ids are adjacent (no window in between, green, unscored, or
        outside the split) AND, when max_gap is given, the time between
        one window's end and the next one's start is <= max_gap (adjacent
        ids can still be hours apart once stopped rows have been filtered
        out by the run-status filter).

    Args:
        windows: One row per scored window with columns window_id,
            window_start, window_end, zone ("green"/"yellow"/"red"/None),
            anomaly_score, and optionally top_sensors (list of names).
        max_gap: pd.Timedelta; None disables the time-gap check.

    Returns:
        DataFrame, one row per event: event_id, start, end, duration_hours,
        n_windows, n_yellow, n_red, peak_zone, peak_score, mean_score,
        first_window_id, last_window_id, top_sensors (most frequent top
        contributors across the event's windows).
    """
    import pandas as pd

    columns = [
        "event_id", "start", "end", "duration_hours", "n_windows", "n_yellow", "n_red",
        "peak_zone", "peak_score", "mean_score", "first_window_id", "last_window_id", "top_sensors",
    ]
    w = windows.sort_values("window_id").reset_index(drop=True)
    nongreen = w["zone"].isin(["yellow", "red"]).to_numpy()
    if not nongreen.any():
        return pd.DataFrame(columns=columns)

    ids = w["window_id"].to_numpy()
    starts = pd.to_datetime(w["window_start"])
    ends = pd.to_datetime(w["window_end"])

    # Event boundary before row i: row i is non-green and is not a
    # continuation of a non-green row i-1.
    continues = [False] * len(w)
    for i in range(1, len(w)):
        if not (nongreen[i] and nongreen[i - 1] and ids[i] == ids[i - 1] + 1):
            continue
        if max_gap is not None and starts.iloc[i] - ends.iloc[i - 1] > max_gap:
            continue
        continues[i] = True

    records = []
    i = 0
    while i < len(w):
        if not nongreen[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(w) and continues[j + 1]:
            j += 1
        block = w.iloc[i:j + 1]
        zones = block["zone"].tolist()
        sensor_counts: dict[str, int] = {}
        if "top_sensors" in block.columns:
            for names in block["top_sensors"]:
                for name in (names if isinstance(names, (list, tuple)) else []):
                    sensor_counts[name] = sensor_counts.get(name, 0) + 1
        records.append({
            "event_id": len(records),
            "start": starts.iloc[i],
            "end": ends.iloc[j],
            "duration_hours": (ends.iloc[j] - starts.iloc[i]).total_seconds() / 3600,
            "n_windows": len(block),
            "n_yellow": zones.count("yellow"),
            "n_red": zones.count("red"),
            "peak_zone": "red" if "red" in zones else "yellow",
            "peak_score": float(block["anomaly_score"].max()),
            "mean_score": float(block["anomaly_score"].mean()),
            "first_window_id": int(ids[i]),
            "last_window_id": int(ids[j]),
            "top_sensors": sorted(sensor_counts, key=lambda s: -sensor_counts[s])[:5],
        })
        i = j + 1
    return pd.DataFrame(records, columns=columns)


def _cusum_segments(windows: "pd.DataFrame", green_yellow: float, yellow_red: float, max_gap) -> list[dict]:
    """Per contiguous stretch of positive cumulative evidence: its peak S and
    the window_ids of its non-green (x > 0) windows. Shared by
    extract_cusum_events and calibrate_cusum_h so both see identical S."""
    import pandas as pd

    w = windows.sort_values("window_id").reset_index(drop=True)
    cap = float(np.log(yellow_red / green_yellow))
    scores = w["anomaly_score"].to_numpy(dtype=float)
    ids = w["window_id"].to_numpy()
    usable = np.isfinite(scores) & (scores > 0)
    if "usable" in w.columns:
        usable &= w["usable"].fillna(False).to_numpy(dtype=bool)
    x = np.zeros(len(w))
    x[usable] = np.clip(np.log(scores[usable] / green_yellow), -cap, cap)
    has_times = "window_start" in w.columns and w["window_start"].notna().all()
    starts = pd.to_datetime(w["window_start"]) if has_times else None
    ends = pd.to_datetime(w["window_end"]) if has_times else None

    segments, s, current = [], 0.0, None
    for i in range(len(w)):
        contiguous = i > 0 and ids[i] == ids[i - 1] + 1 and usable[i] and usable[i - 1]
        if contiguous and has_times and max_gap is not None:
            contiguous = starts.iloc[i] - ends.iloc[i - 1] <= max_gap
        if not contiguous or not usable[i]:
            s = 0.0
            if current is not None:
                segments.append(current)
                current = None
            if not usable[i]:
                continue
        s = max(0.0, s + x[i])
        if s > 0:
            if current is None:
                current = {"peak": 0.0, "positive_idx": [], "first_idx": i}
            current["peak"] = max(current["peak"], s)
            if x[i] > 0:
                current["positive_idx"].append(i)
            current["last_idx"] = i
        elif current is not None:
            segments.append(current)
            current = None
    if current is not None:
        segments.append(current)
    for seg in segments:
        seg["frame"] = w
    return segments


def _merge_events(seg_list: list[dict], w, merge_gap_windows: int, max_gap) -> list[list[int]]:
    """Hysteresis: merge triggered segments separated by <= merge_gap_windows
    contiguous windows (no id jump / time gap in between). Returns lists of
    row positions of each merged event's non-green windows."""
    import pandas as pd

    ids = w["window_id"].to_numpy()
    merged: list[list[int]] = []
    for seg in seg_list:
        rows = seg["positive_idx"]
        if merged:
            prev_last = merged[-1][-1]
            first = rows[0]
            gap_ok = ids[first] - ids[prev_last] - 1 <= merge_gap_windows
            # Every window between the two must be present and contiguous.
            between = range(prev_last, first)
            contiguous = all(ids[j + 1] == ids[j] + 1 for j in between)
            if contiguous and max_gap is not None and "window_start" in w.columns:
                st, en = pd.to_datetime(w["window_start"]), pd.to_datetime(w["window_end"])
                contiguous = all(st.iloc[j + 1] - en.iloc[j] <= max_gap for j in between)
            if gap_ok and contiguous:
                merged[-1].extend(rows)
                continue
        merged.append(list(rows))
    return merged


def extract_cusum_events(
    windows: "pd.DataFrame",
    green_yellow: float,
    yellow_red: float,
    h: float,
    merge_gap_windows: int = 2,
    max_gap=None,
    split_on_green: bool = False,
    max_row_gap=None,
) -> "pd.DataFrame":
    """Events from cumulative evidence (CUSUM) plus hysteresis, instead of a
    fixed minimum run length.

    Per window, evidence x = log(score / green_yellow), clipped to
    +/-log(yellow_red / green_yellow): 0 at the green/yellow threshold,
    +cap at red, negative for green windows. Running S = max(0, S + x),
    reset at any discontinuity (non-adjacent window_id, time gap > max_gap,
    unusable window). Each stretch of S > 0 whose peak reaches h is an
    event, spanning its first to last non-green window -- so one red window
    can trigger on its own while marginal yellows need to persist, and
    isolated blips decay away. Triggered events separated by <=
    merge_gap_windows contiguous windows are merged (hysteresis).

    windows: window_id, anomaly_score, [usable, zone, window_start,
    window_end, top_sensors, max_row_gap_s]. Returns the same columns as
    extract_nongreen_events plus peak_evidence.

    Splitting rules (applied after triggering; h decides WHETHER there is an
    event, these decide its boundaries):
      * split_on_green: any green window inside an event splits it in two
        (hysteresis merging is then not applied -- it would contradict this);
      * max_row_gap (pd.Timedelta): any time discontinuity between two
        consecutive rows longer than this splits the event -- between
        windows (next window_start - previous window_end) or inside a window
        (its max_row_gap_s, from window_index.parquet). Windows are the
        smallest unit, so a gap inside a window ends the piece at the
        previous window and that window starts the next piece.
    Each piece is reported as its own event, with its parent's peak_evidence.
    """
    import pandas as pd

    columns = [
        "event_id", "start", "end", "duration_hours", "n_windows", "n_nongreen", "n_yellow", "n_red",
        "peak_zone", "peak_score", "mean_score", "peak_evidence", "first_window_id", "last_window_id", "top_sensors",
    ]
    segments = _cusum_segments(windows, green_yellow, yellow_red, max_gap)
    if not segments:
        return pd.DataFrame(columns=columns)
    w = segments[0]["frame"]
    triggered = [seg for seg in segments if seg["peak"] >= h and seg["positive_idx"]]
    has_times = "window_start" in w.columns and w["window_start"].notna().all()

    if split_on_green:
        groups = [(list(seg["positive_idx"]), seg["peak"]) for seg in triggered]
    else:
        peak_of = {r: seg["peak"] for seg in triggered for r in seg["positive_idx"]}
        groups = [(rows, max(peak_of[r] for r in rows)) for rows in _merge_events(triggered, w, merge_gap_windows, max_gap)]
    if split_on_green or max_row_gap is not None:
        groups = [(piece, peak) for rows, peak in groups
                  for piece in _split_rows(rows, w, split_on_green, max_row_gap, has_times)]

    records = []
    for rows, peak in groups:
        block = w.iloc[rows[0]:rows[-1] + 1]
        nongreen = w.iloc[rows]
        zones = nongreen["zone"].tolist() if "zone" in w.columns else []
        sensor_counts: dict[str, int] = {}
        if "top_sensors" in w.columns:
            for names in nongreen["top_sensors"]:
                for name in (names if isinstance(names, (list, tuple)) else []):
                    sensor_counts[name] = sensor_counts.get(name, 0) + 1
        start = pd.to_datetime(block["window_start"].iloc[0]) if has_times else None
        end = pd.to_datetime(block["window_end"].iloc[-1]) if has_times else None
        records.append({
            "event_id": len(records),
            "start": start,
            "end": end,
            "duration_hours": (end - start).total_seconds() / 3600 if has_times else np.nan,
            "n_windows": len(block),
            "n_nongreen": len(rows),
            "n_yellow": zones.count("yellow"),
            "n_red": zones.count("red"),
            "peak_zone": "red" if "red" in zones else ("yellow" if zones else None),
            "peak_score": float(nongreen["anomaly_score"].max()),
            "mean_score": float(block["anomaly_score"].mean()),
            "peak_evidence": peak,
            "first_window_id": int(block["window_id"].iloc[0]),
            "last_window_id": int(block["window_id"].iloc[-1]),
            "top_sensors": sorted(sensor_counts, key=lambda s: -sensor_counts[s])[:5],
        })
    return pd.DataFrame(records, columns=columns)


def _split_rows(rows: list[int], w, split_on_green: bool, max_row_gap, has_times: bool) -> list[list[int]]:
    """Cut one event's non-green row positions at green windows and/or time
    discontinuities longer than max_row_gap (see extract_cusum_events)."""
    import pandas as pd

    gap_s = max_row_gap.total_seconds() if max_row_gap is not None else None
    internal = w["max_row_gap_s"].to_numpy() if gap_s is not None and "max_row_gap_s" in w.columns else None
    starts = pd.to_datetime(w["window_start"]) if has_times else None
    ends = pd.to_datetime(w["window_end"]) if has_times else None
    pieces, current = [], [rows[0]]
    for prev, r in zip(rows, rows[1:]):
        cut = split_on_green and r != prev + 1  # a green window lies between them
        if not cut and gap_s is not None:
            if has_times and any((starts.iloc[j + 1] - ends.iloc[j]).total_seconds() > gap_s for j in range(prev, r)):
                cut = True
            elif internal is not None and np.nanmax(internal[prev + 1:r + 1]) > gap_s:
                cut = True
        if cut:
            pieces.append(current)
            current = [r]
        else:
            current.append(r)
    pieces.append(current)
    return pieces


def calibrate_cusum_h(
    calibration: "pd.DataFrame",
    green_yellow: float,
    yellow_red: float,
    events_per_day: float,
    window_hours: float,
    merge_gap_windows: int = 2,
    max_gap=None,
    min_red_windows: float = 0.25,
) -> tuple[float, int]:
    """Smallest trigger level h giving <= events_per_day events on the
    calibration windows (label-free: the budget is an event rate on the
    calibration period). Returns (h, n_calibration_events).

    h never goes below min_red_windows x the per-window evidence cap
    (log(yellow_red / green_yellow), i.e. one red-level window's worth):
    on a quiet calibration period the budget alone would push h to ~0,
    turning every single non-green window into an event."""
    segments = _cusum_segments(calibration, green_yellow, yellow_red, max_gap)
    days = len(calibration) * window_hours / 24
    budget = events_per_day * days
    w = segments[0]["frame"] if segments else None
    min_h = min_red_windows * float(np.log(yellow_red / green_yellow))
    candidates = sorted({round(seg["peak"], 6) for seg in segments if seg["positive_idx"] and seg["peak"] > min_h})
    for h in [min_h, *candidates]:
        triggered = [seg for seg in segments if seg["peak"] >= h and seg["positive_idx"]]
        n = len(_merge_events(triggered, w, merge_gap_windows, max_gap)) if triggered else 0
        if n <= budget:
            return float(h), n
    return float("inf"), 0
