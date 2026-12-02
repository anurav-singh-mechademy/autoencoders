"""Deterministic evidence packs for event review.

Everything numeric an event reviewer needs is computed here, in code --
onset order, magnitudes, signal-quality checks, operating context --
so the LLM interprets facts instead of reading them off raw series.

Per event (one row of inference/test_cusum_events.csv):
  * baseline  = the BASELINE_HOURS before the event (extended to 24 h if the
                run-status filter left too little running data there);
  * per sensor: robust z-score of 5-min means against the baseline, onset
                (first ONSET_BINS consecutive bins with |z| >= ONSET_Z, from
                PRE_ONSET_HOURS before the event start), direction, peak,
                delta in stored units, recovery after the event;
  * quality:    missing data, flatline, isolated spikes, single-sample
                steps, out-of-historical-range, loss of correlation with a
                normally-correlated sister sensor;
  * context:    load/flow/speed trend, hours since last start, plant flags
                (condenser fans, test mode), concurrent events on sibling
                components;
  * model:      per-window scores/zones and how often each sensor was a top
                reconstruction-error contributor.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASELINE_HOURS = 6.0
MIN_BASELINE_BINS = 12
POST_HOURS = 2.0
PRE_ONSET_HOURS = 2.0
BIN = "5min"
ONSET_Z = 3.0
ONSET_BINS = 3

# Stored (SI) units by ISA-5.1 measured-variable letter -- the platform's
# metadata units are display units; the historian export is SI.
TAG_TYPES = [
    (r"^STGA-MW$", "generator active power", "kW (despite the tag name)"),
    (r"^STGA-SPEED$", "turbine/generator speed", "Hz"),
    (r"FO_M_EST$", "estimated valve mass flow (calculated)", "kg/s"),
    (r"-JO_OUT$", "motor output power (calculated)", "kW"),
    (r"-JRO$", "motor load percentage (calculated)", "%"),
    (r"-SRO$", "motor slip (calculated)", "% (likely; values ~0.2-0.35)"),
    # Named overrides (platform names): VT/VE tags that are not radial vibration.
    (r"^5VT-6750[01]A$", "axial shaft position", "um"),
    (r"^5VT-67504A[12]$", "rotor/casing differential expansion", "mm"),
    (r"^5VE940[23]A$", "axial vibration / displacement",
     "um (unconfirmed: platform shows mm, but values ~240-575 only make sense as um)"),
    (r"^5?PDI?T", "differential pressure", "Pa"),
    (r"^5?PI?T", "pressure", "Pa"),
    (r"^5?T[EIT]", "temperature", "K"),
    (r"^5?FI?T", "volumetric flow", "m^3/s"),
    (r"^5?LI?T", "level", "m"),
    (r"^5?V[ET]", "vibration / displacement", "um"),
    (r"^5?ZT", "valve position", "%"),
    (r"^5?ST", "speed", "Hz"),
    (r"KW$", "electrical power", "kW"),
    (r"-I[ABC]$", "phase current", "A"),
    (r"-V$", "voltage", "V"),
    (r"-Pf$", "power factor", "%"),
]

CONTEXT_TAGS = {
    "5ST901A": {"load": ["STGA-MW", "STGA-SPEED"], "fans": [f"5XI-9420{c}-2" for c in "ABCDEFGH"],
                "flags": {"5XI-9446A-2": "test/mode flag", "5XI-9445A-2": "steam available"}},
    "5P921A": {"load": ["5HS9401A-KW", "5FIT9401A", "5ST9402A", "STGA-MW"], "fans": [], "flags": {}},
}


def describe_tag(tag: str) -> tuple[str, str]:
    for pattern, kind, unit in TAG_TYPES:
        if re.search(pattern, tag):
            return kind, unit
    return "unknown", "unknown"


def _robust_sd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _sigfig(x: np.ndarray, sig: int = 6) -> np.ndarray:
    """Round to `sig` significant figures. float32 storage splits one logged
    level into several nearly-equal values (1.0160000 vs 1.0160001), which
    would otherwise read as a 1e-7 quantisation step."""
    out = np.asarray(x, dtype=float).copy()
    nz = np.isfinite(out) & (out != 0)
    e = np.floor(np.log10(np.abs(out[nz])))
    out[nz] = np.round(out[nz] / 10 ** e, sig - 1) * 10 ** e
    return out


def _resolution(x: np.ndarray, coarse_share: float = 0.01, fine_share: float = 0.002,
                min_fine_coverage: float = 0.02) -> float:
    """Quantisation step of a coarsely-logged tag, else 0.

    Values (rounded to 6 significant figures) that hold a large share of all
    readings are treated as quantisation levels. Two estimates, the larger wins:
      * few levels: values holding >= coarse_share each; the step is the
        smallest gap between them (power factor in whole percent, 82% of
        readings at 91 or 92 -> 1.0; a probe flicking 0.762/1.016 -> 0.254);
      * many levels: values holding >= fine_share each, together covering
        >= min_fine_coverage; the step is the most common gap between adjacent
        levels (voltage in whole volts spread over ~40 levels -> 1.0), which
        ignores the odd interpolated value sitting between two levels.
    An analogue signal has no value holding that share of readings, so it
    gives 0 and the other spread floors apply."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    counts = pd.Series(_sigfig(x)).value_counts()

    coarse = np.sort(counts.index[counts >= coarse_share * x.size].to_numpy())
    gaps = np.diff(coarse)
    gaps = gaps[gaps > 0]
    step_coarse = float(gaps.min()) if gaps.size else 0.0

    step_fine = 0.0
    fine = counts[counts >= fine_share * x.size]
    if len(fine) >= 2 and fine.sum() >= min_fine_coverage * x.size:
        gaps = _sigfig(np.diff(np.sort(fine.index.to_numpy())))
        gaps = pd.Series(gaps[gaps > 0]).value_counts()
        if len(gaps):
            step_fine = float(gaps[gaps == gaps.max()].index.min())
    return max(step_coarse, step_fine)


def _near_zero(value: float, lo: float, hi: float, frac: float = 0.05) -> bool:
    """True when a baseline sits so close to zero, relative to the signal's
    normal range, that a % change from it is meaningless (a closed valve at
    0.13%, a stopped generator's ~0 kW)."""
    return bool(np.isfinite(value) and np.isfinite(hi - lo) and abs(value) < frac * (hi - lo))


def _round(v, n=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return float(round(v, n)) if isinstance(v, (float, np.floating)) else v


@dataclass
class ComponentData:
    """Everything loaded once per component run."""

    run_dir: Path
    equipment: str
    component_name: str
    meta: dict
    sensors: list[str]
    raw: pd.DataFrame            # component parquet (running rows), timestamp index
    history_sd: dict             # whole-history robust sd per sensor (sd floor)
    resolution: dict             # per-sensor quantisation step (sd floor for coarse/integer tags)
    history_range: dict          # whole-history (P0.1, P99.9) per sensor
    context: pd.DataFrame        # source-file context tags incl. run status (unfiltered), timestamp index
    context_range: dict          # whole-history running (P0.1, P99.9) per load/context tag
    run_status_tag: str
    windows: pd.DataFrame        # inference/test_windows.csv
    thresholds: dict
    sibling_events: dict = field(default_factory=dict)   # component -> cusum events df
    context_sd: dict = field(default_factory=dict)       # whole-history running robust sd per load tag (sd floor)


def load_component(run_dir: Path, components_dir: Path = Path("data/components_running")) -> ComponentData:
    run_dir = Path(run_dir)
    equipment, cid = run_dir.name.split("_c")
    data_file = next((components_dir / equipment).glob(f"{equipment}_c{cid}_*.parquet"))
    meta = json.loads(data_file.with_suffix(".meta.json").read_text())
    training_meta = json.loads((run_dir / "artefacts" / "training_metadata.json").read_text())
    sensors = training_meta["sensor_columns"]

    raw = pd.read_parquet(data_file, columns=["timestamp", *sensors]).set_index("timestamp").sort_index()
    history_sd = {s: _robust_sd(raw[s].to_numpy()) for s in sensors}
    resolution = {s: _resolution(raw[s].to_numpy()) for s in sensors}
    history_range = {s: tuple(np.nanpercentile(raw[s].to_numpy(dtype=float), [0.1, 99.9])) for s in sensors}

    ctx_cfg = CONTEXT_TAGS.get(equipment, {"load": [], "fans": [], "flags": {}})
    rs_tag = meta["run_status_filter"]["run_status_tag"]
    available = set(pq.read_schema(meta["source_file"]).names)
    ctx_cols = [c for c in [rs_tag, *ctx_cfg["load"], *ctx_cfg["fans"], *ctx_cfg["flags"]] if c in available]
    context = pd.read_parquet(meta["source_file"], columns=["timestamp", *ctx_cols]).set_index("timestamp").sort_index()
    context = context[~context.index.duplicated()]
    ctx_running = context[context[rs_tag] == 1]
    context_range = {t: tuple(np.nanpercentile(ctx_running[t].to_numpy(dtype=float), [0.1, 99.9]))
                     for t in ctx_cfg["load"] if t in ctx_running.columns}
    context_sd = {t: _robust_sd(ctx_running[t].to_numpy(dtype=float)) for t in ctx_cfg["load"] if t in ctx_running.columns}

    windows = pd.read_csv(run_dir / "inference" / "test_windows.csv", parse_dates=["window_start", "window_end"])
    thresholds = json.loads((run_dir / "artefacts" / "thresholds.json").read_text())

    siblings = {}
    for other in run_dir.parent.glob(f"{equipment}_c*"):
        f = other / "inference" / "test_cusum_events.csv"
        if other != run_dir and f.exists():
            siblings[other.name] = pd.read_csv(f, parse_dates=["start", "end"])

    return ComponentData(
        run_dir=run_dir, equipment=equipment, component_name=meta["component_name"], meta=meta, sensors=sensors,
        raw=raw, history_sd=history_sd, resolution=resolution, history_range=history_range, context=context,
        context_range=context_range, run_status_tag=rs_tag,
        windows=windows, thresholds=thresholds, sibling_events=siblings, context_sd=context_sd,
    )


def _sensor_table(cd: ComponentData) -> list[dict]:
    rows = []
    for s in cd.sensors:
        col = cd.meta["columns"].get(s, {})
        kind, unit = describe_tag(s)
        role = col.get("variable_role")
        rows.append({
            "tag": s,
            "name": col.get("name") or f"(no platform name) {kind}",
            "measured_variable": kind,
            "stored_unit": unit,
            "platform_display_unit": col.get("unit"),
            "role": role or "unknown",
            "kind": "condition" if s in CONTEXT_TAGS.get(cd.equipment, {}).get("load", []) else "monitored",
        })
    return rows


MAX_SCORE_ENTRIES = 48


def _score_history(w: pd.DataFrame, green_yellow: float) -> list[dict]:
    """Per-window scores for the WHOLE event. Up to MAX_SCORE_ENTRIES windows
    are listed one by one; longer events are grouped into consecutive chunks
    of ceil(n / MAX_SCORE_ENTRIES) windows (max score, zone counts), so a
    7-day event is summarised end to end instead of truncated."""
    if len(w) == 0:
        return []
    size = int(np.ceil(len(w) / MAX_SCORE_ENTRIES))
    out = []
    for i in range(0, len(w), size):
        c = w.iloc[i:i + size]
        zones = c["zone"].fillna("?")
        out.append({
            "start": str(c["window_start"].iloc[0]),
            "n_windows": len(c),
            "score_vs_green_yellow": _round(float(c["anomaly_score"].max() / green_yellow), 2),
            "zone": "red" if (zones == "red").any() else "yellow" if (zones == "yellow").any() else zones.iloc[0],
            "n_red": int((zones == "red").sum()),
        })
    return out


def _longest_constant_run_minutes(x: pd.Series) -> float:
    v = x.dropna()
    if len(v) < 2:
        return 0.0
    change = v.ne(v.shift()).cumsum()
    runs = v.groupby(change).agg(lambda g: (g.index[-1] - g.index[0]).total_seconds() / 60)
    return float(runs.max())


def build_evidence(cd: ComponentData, event: pd.Series) -> tuple[dict, dict]:
    """Returns (evidence pack, plot data)."""
    start, end = pd.Timestamp(event["start"]), pd.Timestamp(event["end"])
    raw = cd.raw
    # Baseline = the last BASELINE_HOURS of RUNNING data before the event,
    # however far back that reaches (raw only holds running rows). Right
    # after a restart that is the pre-stop period, not the start-up itself.
    before = raw.loc[:start - pd.Timedelta(seconds=1)]
    n_rows = int(BASELINE_HOURS * 3600 / 15)
    baseline_raw = before.iloc[-n_rows:]
    base_start = baseline_raw.index.min() if len(baseline_raw) else start - pd.Timedelta(hours=BASELINE_HOURS)
    span_hours = (start - base_start).total_seconds() / 3600 if len(baseline_raw) else 0
    baseline_note = (f"last {BASELINE_HOURS:g} h of running data before the event: {base_start} -> "
                     f"{baseline_raw.index.max() if len(baseline_raw) else None}")
    if span_hours > BASELINE_HOURS * 1.5:
        baseline_note += (f" (spans {span_hours:.0f} h of calendar time -- the equipment was stopped in between, "
                          "so the baseline is pre-stop running, not the period immediately before the event)")
    span_raw = raw.loc[start - pd.Timedelta(hours=PRE_ONSET_HOURS):end + pd.Timedelta(hours=POST_HOURS)]
    event_raw = raw.loc[start:end]
    post_raw = raw.loc[end + pd.Timedelta(seconds=1):end + pd.Timedelta(hours=POST_HOURS)]

    bins_base = baseline_raw.resample(BIN).mean()
    bins_span = span_raw.resample(BIN).mean()
    bins_event = event_raw.resample(BIN).mean()

    sensors_out, plot_z = [], {}
    for s in cd.sensors:
        b = bins_base[s].to_numpy(dtype=float)
        med = float(np.nanmedian(b)) if np.isfinite(b).any() else np.nan
        # Floor the spread at the sensor's own resolution: a tag logged in whole
        # percent (e.g. power factor 91 <-> 92) can be flat for the whole baseline
        # AND have zero whole-history MAD, which otherwise turns a one-step
        # flicker into z ~ 1e9 and reads as a broken instrument.
        sd_without_step = np.nanmax([_robust_sd(b), 0.25 * cd.history_sd[s], 1e-9])
        sd = max(sd_without_step, cd.resolution[s])
        spread_note = (f"spread floored at this sensor's quantisation step ({cd.resolution[s]:.6g} in stored units): "
                       "readings are logged in steps of this size") if cd.resolution[s] > sd_without_step else None
        z_span = (bins_span[s] - med) / sd
        plot_z[s] = z_span

        onset = None
        zz = z_span.to_numpy(dtype=float)
        for i in range(len(zz) - ONSET_BINS + 1):
            w = zz[i:i + ONSET_BINS]
            if np.all(np.abs(w) >= ONSET_Z) and (np.all(w > 0) or np.all(w < 0)):
                onset = z_span.index[i]
                break
        if onset is not None and onset > end:
            onset = None

        z_event = ((bins_event[s] - med) / sd).dropna()
        if len(z_event):
            peak_t = z_event.abs().idxmax()
            peak_z = float(z_event.loc[peak_t])
            peak_v = float(bins_event[s].loc[peak_t])
        else:
            peak_t, peak_z, peak_v = None, np.nan, np.nan

        post_z = ((post_raw[s].resample(BIN).mean() - med) / sd).dropna()
        recovery = None
        if len(post_z) >= 3:
            recovery = "recovered (|z| < 2 in last 30 min after event)" if float(post_z.iloc[-6:].abs().mean()) < 2 \
                else "not recovered within 2 h after event"

        ev = event_raw[s]
        # Spikes and single-sample steps are judged against the spread of
        # individual readings, not of 5-min means: raw 15-s noise is several
        # times wider, and would otherwise flag every noisy tag as spiky.
        sd_reading = np.nanmax([_robust_sd(baseline_raw[s].to_numpy(dtype=float)),
                                0.25 * cd.history_sd[s], cd.resolution[s], 1e-9])
        raw_z = ((ev - med) / sd_reading).abs()
        bin_z = ((bins_event[s] - med) / sd).abs()
        spikes = int(((raw_z >= 8) & (bin_z.reindex(raw_z.index, method="ffill") < 3)).sum())
        steps = ev.diff().abs() / sd_reading
        lo, hi = cd.history_range[s]
        lo_r, hi_r = lo - cd.resolution[s], hi + cd.resolution[s]  # one quantisation step is not out of range
        base_run = _longest_constant_run_minutes(baseline_raw[s])
        ev_run = _longest_constant_run_minutes(ev)
        quality = {
            "missing_pct": _round(float(ev.isna().mean() * 100), 1),
            "flatline": bool(ev_run >= 30 and base_run < 10),
            "longest_constant_run_min": _round(ev_run, 1),
            "isolated_spikes": spikes,
            "max_single_sample_step_sd": _round(float(steps.max()) if steps.notna().any() else np.nan, 1),
            "pct_outside_historical_P0.1_P99.9": _round(float(((ev < lo_r) | (ev > hi_r)).mean() * 100), 1),
        }
        sensors_out.append({
            "tag": s,
            "moved": onset is not None,
            "onset": str(onset) if onset is not None else None,
            "onset_relative_to_event_start_min": _round((onset - start).total_seconds() / 60, 0) if onset is not None else None,
            "direction": ("up" if peak_z > 0 else "down") if np.isfinite(peak_z) else None,
            "peak_z": _round(peak_z, 1),
            "peak_time": str(peak_t) if peak_t is not None else None,
            "baseline_median": _round(med, 4),
            "peak_value": _round(peak_v, 4),
            "delta_stored_units": _round(peak_v - med, 4),
            "delta_pct_of_baseline": _round((peak_v - med) / abs(med) * 100, 2) if med and not _near_zero(med, lo, hi) else None,
            "recovery": recovery,
            **({"spread_note": spread_note} if spread_note else {}),
            "quality": quality,
        })

    moved = sorted([x for x in sensors_out if x["moved"]], key=lambda x: (x["onset"], -abs(x["peak_z"] or 0)))
    for i, x in enumerate(moved, 1):
        x["order"] = i

    # Sister-sensor decorrelation: normally-correlated pairs that stop moving together.
    decorrelated = []
    if len(bins_base.dropna()) >= MIN_BASELINE_BINS and len(bins_event.dropna()) >= 6:
        cb, ce = bins_base.corr(), bins_event.corr()
        for i, a in enumerate(cd.sensors):
            for b_ in cd.sensors[i + 1:]:
                rb, re_ = cb.loc[a, b_], ce.loc[a, b_]
                if np.isfinite(rb) and np.isfinite(re_) and abs(rb) >= 0.8 and abs(re_) < abs(rb) - 0.5:
                    decorrelated.append({"pair": [a, b_], "baseline_corr": _round(rb, 2), "event_corr": _round(re_, 2)})

    # Model view.
    w = cd.windows[(cd.windows["window_start"] >= start) & (cd.windows["window_end"] <= end)]
    counts: dict[str, int] = {}
    for names in w["top_sensors"].fillna(""):
        for n in [x for x in names.split(",") if x]:
            counts[n] = counts.get(n, 0) + 1
    model = {
        "n_windows": len(w),
        "zones": w["zone"].value_counts().to_dict(),
        "peak_score_vs_green_yellow": _round(float(w["anomaly_score"].max() / cd.thresholds["green_yellow"]), 2) if len(w) else None,
        "top_contributor_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "window_scores": _score_history(w, cd.thresholds["green_yellow"]),
    }

    # Operating context.
    ctx_cfg = CONTEXT_TAGS.get(cd.equipment, {"load": [], "fans": [], "flags": {}})
    ctx = cd.context
    status = ctx[cd.run_status_tag]
    running = (status == 1).to_numpy()
    # A null status is "unknown", not "stopped": some source files interleave
    # a second timestamp grid that carries no data at all.
    stopped = (status.notna() & (status != 1)).to_numpy()
    ctx_running = ctx[running]
    ctx_span = ctx_running.loc[base_start:end + pd.Timedelta(hours=POST_HOURS)]
    stopped_before = ctx.index[(ctx.index < start) & stopped]
    stopped_after = ctx.index[(ctx.index > end) & stopped]
    context = {
        "hours_since_last_stop": _round((start - stopped_before[-1]).total_seconds() / 3600, 1) if len(stopped_before) else None,
        "hours_until_next_stop": _round((stopped_after[0] - end).total_seconds() / 3600, 1) if len(stopped_after) else None,
        "load_signals": {},
    }
    for tag in ctx_cfg["load"]:
        if tag not in ctx_span.columns:
            continue
        sb, se = ctx_span.loc[:start - pd.Timedelta(seconds=1), tag], ctx_running.loc[start:end, tag]
        kind, unit = describe_tag(tag)
        span_bins = ctx_span[tag].resample(BIN).mean()
        lo, hi = cd.context_range.get(tag, (np.nan, np.nan))
        base_near_zero = _near_zero(float(sb.mean()), lo, hi)
        context["load_signals"][tag] = {
            "measured_variable": kind, "stored_unit": unit,
            "baseline_mean": _round(float(sb.mean()), 4), "event_mean": _round(float(se.mean()), 4),
            "event_min": _round(float(se.min()), 4), "event_max": _round(float(se.max()), 4),
            "change_pct_baseline_to_event": _round(float((se.mean() - sb.mean()) / abs(sb.mean()) * 100), 2) if sb.mean() and not base_near_zero else None,
            "max_30min_change_pct_around_event": _round(float(span_bins.loc[start - pd.Timedelta(hours=PRE_ONSET_HOURS):end].diff(6).abs().max() / abs(span_bins.median()) * 100), 2) if span_bins.median() and not _near_zero(float(span_bins.median()), lo, hi) else None,
            **({"note": "baseline is near zero relative to this signal's normal range (P0.1-P99.9 "
                        f"{_round(lo, 4)} to {_round(hi, 4)}); % changes omitted, compare the absolute means"}
               if base_near_zero else {}),
        }
    if ctx_cfg["fans"]:
        fans = [c for c in ctx_cfg["fans"] if c in ctx.columns]
        n_on = ctx_span[fans].sum(axis=1, min_count=1)
        context["condenser_fans_on"] = {
            "baseline_mean": _round(float(n_on.loc[:start - pd.Timedelta(seconds=1)].mean()), 1), "event_mean": _round(float(n_on.loc[start:end].mean()), 1),
            "note": "count of 5XI-9420A..H on; null for some months",
        }
    for tag, desc in ctx_cfg["flags"].items():
        if tag in ctx.columns:
            context[f"flag {tag} ({desc})"] = {"max_during_event": _round(float(ctx.loc[start:end, tag].max()), 0)}

    concurrent = []
    for name, ev_df in cd.sibling_events.items():
        hit = ev_df[(ev_df["start"] <= end + pd.Timedelta(hours=1)) & (ev_df["end"] >= start - pd.Timedelta(hours=1))]
        for r in hit.itertuples():
            concurrent.append({"component_run": name, "start": str(r.start), "end": str(r.end),
                               "top_sensors": str(r.top_sensors).split(",")[:3]})

    evidence = {
        "equipment": f"{cd.equipment} ({cd.meta['equipment_name']})",
        "component": f"c{cd.meta['component_id']} {cd.component_name} ({cd.meta['asset_type']})",
        "event": {
            "id": int(event["event_id"]), "start": str(start), "end": str(end),
            "duration_hours": _round(float(event["duration_hours"]), 2),
            "n_windows": int(event["n_windows"]), "n_nongreen_windows": int(event["n_nongreen"]),
            "n_red_windows": int(event["n_red"]), "peak_zone": event["peak_zone"],
        },
        "method_notes": {
            "baseline": baseline_note,
            "z_scores": "robust z of 5-min means vs the baseline (median / 1.4826*MAD, floored at 0.25x the sensor's whole-history spread)",
            "onset": f"first {ONSET_BINS} consecutive 5-min bins with |z| >= {ONSET_Z:g}, searched from {PRE_ONSET_HOURS:g} h before the event start",
            "quality": "spikes and single-sample steps are measured against the spread of individual 15-s readings "
                       "in the baseline; delta_pct_of_baseline is null when the baseline is near zero for that signal",
            "data": "only rows where the equipment run-status tag reports running are present",
        },
        "sensors": _sensor_table(cd),
        "movement": sensors_out,
        "moved_in_order": [{"order": x["order"], "tag": x["tag"], "onset": x["onset"], "direction": x["direction"], "peak_z": x["peak_z"]} for x in moved],
        "decorrelated_sister_pairs": decorrelated,
        "model": model,
        "operating_context": context,
        "concurrent_events_on_other_components": concurrent,
    }
    plot = {"z": pd.DataFrame(plot_z), "start": start, "end": end, "moved": [x["tag"] for x in moved],
            "windows": w, "context": ctx_span, "load_tags": [t for t in ctx_cfg["load"] if t in ctx_span.columns]}
    return evidence, plot


TOGETHER_MIN = 10  # onsets within this many minutes count as simultaneous (two 5-min bins)


def _onset(z: pd.Series, end: pd.Timestamp):
    """First ONSET_BINS consecutive bins with |z| >= ONSET_Z, same sign, starting no later than end."""
    zz = z.to_numpy(dtype=float)
    for i in range(len(zz) - ONSET_BINS + 1):
        w = zz[i:i + ONSET_BINS]
        if np.all(np.abs(w) >= ONSET_Z) and (np.all(w > 0) or np.all(w < 0)):
            return (z.index[i], "up" if w[0] > 0 else "down") if z.index[i] <= end else (None, None)
    return None, None


def operating_precedence(cd: ComponentData, event: pd.Series, evidence: dict) -> dict:
    """Which moved first: the operating condition (load / flow / speed signals)
    or the equipment's own sensors. The operating signals get the same onset
    rule as the sensors in build_evidence: robust z of 5-min means against the
    last BASELINE_HOURS of running data, ONSET_BINS bins at |z| >= ONSET_Z,
    searched from PRE_ONSET_HOURS before the event start to its end. The sd is
    floored at 0.25x the signal's whole-history running spread, so normal
    load wander at a very steady baseline does not count as a change."""
    start, end = pd.Timestamp(event["start"]), pd.Timestamp(event["end"])
    load_tags = [t for t in CONTEXT_TAGS.get(cd.equipment, {"load": []})["load"] if t in cd.context.columns]
    ctx_running = cd.context[(cd.context[cd.run_status_tag] == 1).to_numpy()]
    base = ctx_running.loc[:start - pd.Timedelta(seconds=1)].iloc[-int(BASELINE_HOURS * 3600 / 15):]
    span = ctx_running.loc[start - pd.Timedelta(hours=PRE_ONSET_HOURS):end + pd.Timedelta(hours=POST_HOURS)]
    bins_base, bins_span = base.resample(BIN).mean(), span.resample(BIN).mean()

    signals = {}
    for tag in load_tags:
        b = bins_base[tag].to_numpy(dtype=float)
        if not np.isfinite(b).any():
            continue
        sd = np.nanmax([_robust_sd(b), 0.25 * cd.context_sd.get(tag, 0), 1e-9])
        z = (bins_span[tag] - np.nanmedian(b)) / sd
        onset, direction = _onset(z, end)
        z_to_end = z.loc[:end].dropna()
        signals[tag] = {"onset": str(onset) if onset is not None else None, "direction": direction,
                        "peak_abs_z_to_event_end": _round(float(z_to_end.abs().max()), 1) if len(z_to_end) else None}

    equipment_moved = [m for m in evidence["moved_in_order"] if m["tag"] not in load_tags]
    op_moved = sorted(((v["onset"], t) for t, v in signals.items() if v["onset"]))
    first_op = {"tag": op_moved[0][1], "onset": op_moved[0][0]} if op_moved else None
    first_eq = {"tag": equipment_moved[0]["tag"], "onset": equipment_moved[0]["onset"]} if equipment_moved else None
    lead = None
    if first_op and first_eq:
        lead = (pd.Timestamp(first_eq["onset"]) - pd.Timestamp(first_op["onset"])).total_seconds() / 60
        order = ("together" if abs(lead) <= TOGETHER_MIN else "operation_first" if lead > 0 else "equipment_first")
    else:
        order = {(True, False): "only_operation_moved", (False, True): "only_equipment_moved",
                 (False, False): "neither_moved"}[(bool(first_op), bool(first_eq))]
    return {
        "order": order,
        "operation_lead_minutes": _round(lead, 0),
        "first_operating_change": first_op,
        "first_equipment_sensor": first_eq,
        "operating_signals": signals,
        "rule": (f"same onset rule as movement[] ({ONSET_BINS} consecutive 5-min bins with |z| >= {ONSET_Z:g} vs the "
                 f"{BASELINE_HOURS:g} h running baseline, searched from {PRE_ONSET_HOURS:g} h before the event start to its "
                 f"end); onsets within {TOGETHER_MIN} min count as together; operation_lead_minutes > 0 means the "
                 "operating signal moved first"),
    }


def render_plot(cd: ComponentData, plot: dict, path: Path, labels: dict | None = None, title: str | None = None,
                dpi: int = 70) -> None:
    """labels maps tag -> display name for the legends (default: the tags, as the reviewer model sees them)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, end = plot["start"], plot["end"]
    z = plot["z"]
    name = (lambda t: labels.get(t, t)) if labels else (lambda t: t)
    shown = plot["moved"][:8]
    for s in plot["windows"]["top_sensors"].fillna("").str.split(",").explode().value_counts().index:
        if len(shown) >= 10:
            break
        if s and s in z.columns and s not in shown:
            shown.append(s)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [1, 1, 2.4]})
    w = cd.windows[(cd.windows["window_start"] >= z.index.min()) & (cd.windows["window_end"] <= z.index.max() + pd.Timedelta(minutes=30))]
    gy, yr = cd.thresholds["green_yellow"], cd.thresholds["yellow_red"]
    axes[0].step(w["window_start"], w["anomaly_score"] / gy, where="post", color="black", lw=1)
    axes[0].axhline(1, color="#E8A33D", ls="--", lw=0.8, label="yellow")
    axes[0].axhline(yr / gy, color="#D6403A", ls="--", lw=0.8, label="red")
    axes[0].set_ylabel("score /\ngreen-yellow")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7, loc="upper left")

    ctx = plot["context"].loc[z.index.min():z.index.max()].resample(BIN).mean()
    for tag in plot["load_tags"][:2]:
        series = ctx[tag]
        axes[1].plot(series.index, series / series.median() * 100, lw=1, label=f"{name(tag)} (% of median)")
    axes[1].set_ylabel("operating\ncontext")
    axes[1].legend(fontsize=7, loc="upper left")

    for s in shown:
        axes[2].plot(z.index, z[s].clip(-25, 25), lw=1.1, label=name(s))
    axes[2].axhline(ONSET_Z, color="grey", ls=":", lw=0.7)
    axes[2].axhline(-ONSET_Z, color="grey", ls=":", lw=0.7)
    axes[2].set_ylabel("robust z vs baseline\n(clipped ±25)")
    axes[2].legend(fontsize=7, ncol=2, loc="upper left")
    for ax in axes:
        ax.axvspan(start, end, color="#D6403A", alpha=0.08)
    axes[0].set_title(f"{title or cd.run_dir.name} — event {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}", fontsize=10)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)  # default 11x8.5 in at 70 dpi -> ~770x595 px: one 768-px image tile for Gemini, fewer image tokens for Claude
    plt.close(fig)
