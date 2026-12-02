#!/usr/bin/env python
"""Compile the LLM event reviews of several component runs into one HTML report.

Reads <run>/review/event_reviews.jsonl (written by scripts/review_events.py),
<run>/inference/test_windows.csv and test_cusum_events.csv, the run's
training metadata, and the component .meta.json files (equipment, component
and sensor names). Makes no model calls.

Sections: the test data and the events raised on it (equipment, components,
hours of test data, window zones, how many events came from how many
non-green windows), then what the reviewer said how many times (overall, per
component, per equipment, by month, by event length, by confidence),
most-cited first movers, and every possible-equipment-issue / sensor-fault
event with its reasoning and recommended check.

Usage:
    python scripts/review_report.py --runs output_components/5* --output output_components/review_report.html
"""

import argparse
import glob
import html
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

CLASSES = ["possible_equipment_issue", "sensor_fault", "operational_transient", "nothing_coherent"]
LABEL = {"possible_equipment_issue": "Possible equipment issue", "sensor_fault": "Sensor fault",
         "operational_transient": "Operational transient", "nothing_coherent": "Nothing coherent",
         "not_reviewed": "Not reviewed"}
COLOUR = {"possible_equipment_issue": "#c2410c", "sensor_fault": "#7c3aed",
          "operational_transient": "#2563eb", "nothing_coherent": "#6b7280", "not_reviewed": "#d1d5db"}


def load_reviews(run_dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for run in run_dirs:
        f = run / "review" / "event_reviews.jsonl"
        if not f.exists():
            continue
        df = pd.DataFrame([json.loads(line) for line in f.open()])
        df["component"] = run.name
        df["equipment"] = run.name.split("_c")[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    if "classification" not in df:
        df["classification"] = None
    df["classification"] = df["classification"].fillna("not_reviewed")
    df["length"] = pd.cut(df["n_windows"], [0, 1, 5, 23, 10**6],
                          labels=["1 window (30 min)", "2-5 windows", "6-23 windows", ">= 24 windows (12 h+)"])
    df["month"] = df["start"].dt.strftime("%Y-%m")
    return df


def _shared_prefix(names: list[str], min_share: float = 0.8) -> str:
    """Leading words most names of one equipment share ('Boiler Feed Water Pump A'), minus
    the last two, which name the unit itself ('Pump A') and stay in."""
    words, keep = [], list(names)
    while keep:
        pos = len(words)
        nxt = Counter(n.split(" ")[pos] for n in keep if len(n.split(" ")) > pos + 1).most_common(1)
        if not nxt or nxt[0][1] < min_share * len(names):
            break
        words.append(nxt[0][0])
        keep = [n for n in keep if n.split(" ")[pos] == nxt[0][0]]
    return " ".join(words[:-2]) + " " if len(words) >= 3 else ""


def sensor_names() -> dict[str, str]:
    """tag -> platform name, shortened by the words every sensor of its equipment repeats."""
    per_eq: dict[str, dict[str, str]] = {}
    for f in glob.glob("data/components_running/*/*.meta.json"):
        eq = Path(f).parent.name
        for tag, col in json.loads(Path(f).read_text())["columns"].items():
            if col.get("name"):
                per_eq.setdefault(eq, {})[tag] = col["name"]
    names = {}
    for eq, tags in per_eq.items():
        prefix = _shared_prefix(list(tags.values()))
        for tag, n in tags.items():
            names.setdefault(tag, n[len(prefix):] if prefix and n.startswith(prefix) else n)
    return names


def with_names(text: str, names: dict[str, str]) -> str:
    """HTML-escaped text with every known tag replaced by its name (tag kept as a tooltip)."""
    if not names:
        return html.escape(text)
    # Longest tags first, so 5VT-67500A1 is not read as 5VT-67500A; a hyphen may join two tags ("5VE9408A-5VE9411A").
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in sorted(names, key=len, reverse=True)) + r")(?!\w)")
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        out.append(f'<span class=sn title="{html.escape(m.group(1))}">{html.escape(names[m.group(1)])}</span>')
        last = m.end()
    return "".join(out) + html.escape(text[last:])


def count_table(df: pd.DataFrame, by: str, order=None) -> str:
    cols = [c for c in CLASSES + ["not_reviewed"] if c in set(df["classification"])]
    ct = pd.crosstab(df[by], df["classification"]).reindex(columns=cols, fill_value=0)
    if order is not None:
        ct = ct.reindex([o for o in order if o in ct.index])
    rows = []
    for idx, r in ct.iterrows():
        total = int(r.sum())
        bar = "".join(f'<span style="display:inline-block;height:10px;width:{100 * r[c] / max(total, 1):.1f}%;'
                      f'background:{COLOUR[c]}" title="{LABEL[c]}: {r[c]}"></span>' for c in cols)
        cells = "".join(f"<td class=n>{r[c]}</td>" for c in cols)
        rows.append(f"<tr><th>{html.escape(str(idx))}</th><td class=n>{total}</td>{cells}"
                    f'<td style="min-width:160px"><div class=bar>{bar}</div></td></tr>')
    tot = ct.sum()
    rows.append("<tr class=total><th>Total</th>" + f"<td class=n>{int(tot.sum())}</td>"
                + "".join(f"<td class=n>{int(tot[c])}</td>" for c in cols) + "<td></td></tr>")
    head = "".join(f'<th class=n><span class=dot style="background:{COLOUR[c]}"></span>{LABEL[c]}</th>' for c in cols)
    return f"<table><tr><th>{html.escape(by.title())}</th><th class=n>Events</th>{head}<th></th></tr>{''.join(rows)}</table>"


def confidence_table(df: pd.DataFrame) -> str:
    r = df[df["classification"] != "not_reviewed"].copy()
    r["band"] = pd.cut(r["confidence"], [0, 0.6, 0.8, 0.9, 1.0001], labels=["< 0.6", "0.6-0.8", "0.8-0.9", ">= 0.9"], right=False)
    ct = pd.crosstab(r["classification"], r["band"]).reindex([c for c in CLASSES if c in set(r["classification"])])
    head = "".join(f"<th class=n>{b}</th>" for b in ct.columns)
    rows = "".join(f"<tr><th>{LABEL[c]}</th>" + "".join(f"<td class=n>{v}</td>" for v in row)
                   + f"<td class=n>{r.loc[r.classification == c, 'confidence'].mean():.2f}</td></tr>" for c, row in ct.iterrows())
    return f"<table><tr><th>Classification</th>{head}<th class=n>Mean</th></tr>{rows}</table>"


def first_movers(df: pd.DataFrame, names: dict) -> str:
    out = []
    for c in [c for c in CLASSES if c in set(df["classification"])]:
        counts: dict[str, int] = {}
        for sm in df.loc[df.classification == c, "sensors_moved"].dropna():
            if isinstance(sm, list) and sm:
                first = min(sm, key=lambda m: m.get("order", 99))
                counts[first["tag"]] = counts.get(first["tag"], 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
        items = "".join(f"<li><b>{html.escape(names.get(t, t))}</b> <small class=tag>{html.escape(t)}</small> — {n}</li>"
                        for t, n in top) or "<li>—</li>"
        out.append(f'<div class=card><h4><span class=dot style="background:{COLOUR[c]}"></span>{LABEL[c]}</h4><ol>{items}</ol></div>')
    return f"<div class=grid>{''.join(out)}</div>"


def flagged_events(df: pd.DataFrame, names: dict) -> str:
    parts = []
    for c in ["possible_equipment_issue", "sensor_fault"]:
        sub = df[df.classification == c].sort_values(["component", "start"])
        rows = []
        for r in sub.itertuples():
            moved = "<br>".join(f"{html.escape(names.get(m['tag'], m['tag']))} <span class=tag>{html.escape(m['tag'])}</span>"
                                for m in sorted(r.sensors_moved or [], key=lambda m: m.get("order", 99))[:5]) \
                if isinstance(r.sensors_moved, list) else ""
            rows.append(
                f"<tr><td>{r.component}<br><small>#{r.event_id}</small></td>"
                f"<td>{r.start:%Y-%m-%d %H:%M}<br><small>{r.n_windows} win, peak {r.peak_zone}</small></td>"
                f"<td class=n>{r.confidence:.2f}</td><td><small>{moved}</small></td>"
                f"<td>{with_names(str(r.reasoning), names)}<br><small><b>Check:</b> "
                f"{with_names(str(getattr(r, 'recommended_check', '') or '—'), names)}</small></td></tr>")
        parts.append(f'<h3><span class=dot style="background:{COLOUR[c]}"></span>{LABEL[c]} ({len(sub)})</h3>'
                     + ("<table class=wide><tr><th>Component</th><th>Start</th><th class=n>Conf.</th><th>First movers</th>"
                        "<th>Reasoning and recommended check</th></tr>" + "".join(rows) + "</table>" if rows else "<p>None.</p>"))
    return "".join(parts)


def test_data(run_dirs: list[Path]) -> pd.DataFrame:
    """One row per component: what test data it was scored on and what events came out."""
    rows = []
    for run in run_dirs:
        eq, cid = run.name.split("_c")
        meta = json.loads(next(Path("data/components_running", eq).glob(f"{eq}_c{cid}_*.meta.json")).read_text())
        tm = json.loads((run / "artefacts" / "training_metadata.json").read_text())
        w = pd.read_csv(run / "inference" / "test_windows.csv", parse_dates=["window_start", "window_end"])
        ev = pd.read_csv(run / "inference" / "test_cusum_events.csv")
        window_hours = tm["window_rows"] * tm["frequency_seconds"] / 3600
        hours = len(w) * window_hours
        n_nongreen = int((w.zone != "green").sum())
        rows.append({
            "equipment": eq, "equipment_name": meta["equipment_name"], "component": run.name,
            "component_name": meta["component_name"], "n_sensors": len(tm["sensor_columns"]),
            "first": w.window_start.min(), "last": w.window_end.max(),
            "windows": len(w), "hours": hours, "window_minutes": window_hours * 60,
            "yellow": int((w.zone == "yellow").sum()), "red": int((w.zone == "red").sum()), "nongreen": n_nongreen,
            "events": len(ev), "nongreen_in_events": int(ev.n_nongreen.sum()),
            "single_window_events": int((ev.n_windows == 1).sum()),
            "median_event_h": float(ev.duration_hours.median()) if len(ev) else 0.0,
            "longest_event_h": float(ev.duration_hours.max()) if len(ev) else 0.0,
        })
    return pd.DataFrame(rows)


def test_data_table(td: pd.DataFrame) -> str:
    def cells(r, label: str, sub: str = "") -> str:
        pct = 100 * r["nongreen"] / max(r["windows"], 1)
        per_week = r["events"] / max(r["hours"] / 168, 1e-9)
        return (f"<th>{label}<br><small>{html.escape(sub)}</small></th>"
                f"<td class=n>{r['n_sensors']}</td><td><small>{r['first']:%Y-%m-%d} →<br>{r['last']:%Y-%m-%d}</small></td>"
                f"<td class=n>{r['windows']:,}</td><td class=n>{r['hours']:,.0f}</td>"
                f"<td class=n>{r['yellow']:,}</td><td class=n>{r['red']:,}</td><td class=n>{r['nongreen']:,} <small>({pct:.0f}%)</small></td>"
                f"<td class=n>{r['events']:,}</td><td class=n>{r['nongreen_in_events']:,}</td>"
                f"<td class=n>{r['nongreen'] - r['nongreen_in_events']:,}</td><td class=n>{r['single_window_events']:,}</td>"
                f"<td class=n>{r['median_event_h']:.1f}</td><td class=n>{r['longest_event_h']:.1f}</td><td class=n>{per_week:.1f}</td>")

    head = ("<tr><th>Component</th><th class=n>Sensors</th><th>Test period</th><th class=n>Test windows</th>"
            "<th class=n>Hours of data</th><th class=n>Yellow</th><th class=n>Red</th><th class=n>Non-green</th>"
            "<th class=n>Events</th><th class=n>Non-green windows in events</th><th class=n>Non-green windows in no event</th>"
            "<th class=n>1-window events</th><th class=n>Median event (h)</th><th class=n>Longest event (h)</th>"
            "<th class=n>Events / week of data</th></tr>")
    body = []
    sums = ["windows", "hours", "yellow", "red", "nongreen", "events", "nongreen_in_events", "single_window_events"]
    for eq, g in td.groupby("equipment", sort=True):
        body.append(f"<tr class=group><th colspan=15>{html.escape(eq)} — {html.escape(g.equipment_name.iloc[0])}</th></tr>")
        for _, r in g.iterrows():
            body.append(f"<tr>{cells(r, r['component'], r['component_name'])}</tr>")
        tot = {**{k: (float(v) if k == "hours" else int(v)) for k, v in g[sums].sum().items()}, "n_sensors": "", "first": g["first"].min(), "last": g["last"].max(),
               "median_event_h": float("nan"), "longest_event_h": g.longest_event_h.max()}
        body.append(f"<tr class=total>{cells(tot, f'{eq} total', f'{len(g)} components')}</tr>"
                    .replace("<td class=n>nan</td>", "<td class=n>—</td>"))
    return f"<table class=wide>{head}{''.join(body)}</table>"


CSS = """
:root{--bg:#ffffff;--fg:#111827;--muted:#6b7280;--line:#e5e7eb;--card:#f9fafb}
@media (prefers-color-scheme:dark){:root{--bg:#0b0f17;--fg:#e5e7eb;--muted:#9ca3af;--line:#1f2937;--card:#111827}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;padding:24px 16px;max-width:1200px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:15px;margin:20px 0 6px}h4{margin:0 0 6px;font-size:13px}.meta{color:var(--muted)}
table{border-collapse:collapse;margin:6px 0 12px;width:100%;overflow-x:auto;display:block}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
.n{text-align:right;font-variant-numeric:tabular-nums}.total th,.total td{font-weight:600}
.bar{display:flex;width:100%;border-radius:3px;overflow:hidden;background:var(--line)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
.pill{display:inline-block;color:#fff;border-radius:9px;padding:0 7px;margin:1px;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
.card ol{margin:0;padding-left:18px}small{color:var(--muted)}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.kpi{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 14px}
.kpi b{display:block;font-size:20px}
.group th{background:var(--card);font-weight:600}
.tag{font-family:ui-monospace,Menlo,monospace;font-size:11px;color:var(--muted)}.sn{border-bottom:1px dotted var(--muted)}ul.meta{padding-left:18px}ul.meta li{margin:3px 0}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    run_dirs = sorted(Path(r) for r in args.runs if (Path(r) / "review" / "event_reviews.jsonl").exists())
    df = load_reviews(run_dirs)
    names = sensor_names()
    reviewed = df[df.classification != "not_reviewed"]
    models = sorted({json.loads(Path(p).read_text()).get("model", "?")
                     for run in run_dirs for p in glob.glob(str(run / "review" / "events" / "*" / "review.json"))})

    td = test_data(run_dirs)
    window_min = td.window_minutes.iloc[0]
    data_kpis = "".join(f"<div class=kpi>{k}<b>{v}</b></div>" for k, v in [
        ("Equipment", td.equipment.nunique()), ("Components", len(td)), ("Hours of test data", f"{td.hours.sum():,.0f}"),
        ("Test windows", f"{td.windows.sum():,}"), ("Non-green windows", f"{td.nongreen.sum():,}"), ("Events", f"{td.events.sum():,}")])
    kpis = "".join(f'<div class=kpi><span class=dot style="background:{COLOUR[c]}"></span>{LABEL[c]}<b>{int((df.classification == c).sum())}</b></div>'
                   for c in CLASSES + ["not_reviewed"] if (df.classification == c).any())
    body = f"""
<h1>Event review report</h1>
<div class=meta>{len(run_dirs)} components on {td.equipment.nunique()} equipment
({html.escape(', '.join(f'{e} {n}' for e, n in td.groupby('equipment').equipment_name.first().items()))}).
Generated {datetime.now():%Y-%m-%d %H:%M}.</div>

<h2>Test data and events</h2>
<div class=kpis>{data_kpis}</div>
<ul class=meta>
<li><b>Test windows</b>: each component's test period is the last 15% of every operating regime, in time order, never used for
training or threshold calibration. Only rows where the equipment's run-status tag reports running are kept; the data is cut
into non-overlapping windows of {window_min:.0f} min of running data, and windows that straddle a gap of more than 30 min are dropped.
<b>Hours of data</b> = test windows × {window_min:.0f} min.</li>
<li><b>Zones</b>: each window's anomaly score is compared with thresholds calibrated on the component's calibration split
(green / yellow / red).</li>
<li><b>Events</b>: non-green windows are accumulated with a CUSUM detector (evidence builds while windows stay non-green,
decays otherwise; its trigger level is calibrated on the calibration split to about 3 events per week). An event is split at
any green window and at any time gap, so every event is a run of consecutive non-green windows.
<b>Non-green windows in no event</b> are isolated or weak non-green windows that never built enough evidence to trigger.</li>
</ul>
{test_data_table(td)}

<h2>Review results ({html.escape(', '.join(models))})</h2>
<div class=meta>{len(reviewed)} of {len(df)} events reviewed. Each event's deterministic evidence pack (sensor movement, onset
order, signal-quality checks, operating context) and plot were sent to the model, which classified it as one of four classes.</div>
<div class=kpis><div class=kpi>Events<b>{len(df)}</b></div>{kpis}</div>

<h2>By component</h2>{count_table(df, "component")}
<h2>By equipment</h2>{count_table(df, "equipment")}
<h2>By month (event start)</h2>{count_table(df, "month")}
<h2>By event length</h2>{count_table(df, "length", order=["1 window (30 min)", "2-5 windows", "6-23 windows", ">= 24 windows (12 h+)"])}
<h2>Confidence</h2><p class=meta>Reviewer's stated confidence that its classification is right.</p>{confidence_table(df)}
<h2>Most-cited first movers</h2><p class=meta>Sensor the reviewer listed first (earliest onset) in its sensors_moved, per classification.</p>{first_movers(df, names)}
<h2>Events flagged for attention</h2>{flagged_events(df, names)}
"""
    out = Path(args.output)
    out.write_text(f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                   f"<title>Event Review Report</title><style>{CSS}</style></head><body>{body}</body></html>")
    df.drop(columns=["sensors_moved", "key_evidence", "moved_in_order"], errors="ignore").to_csv(out.with_suffix(".csv"), index=False)
    print(f"Wrote {out} and {out.with_suffix('.csv')} ({len(df)} events, {len(reviewed)} reviewed)")


if __name__ == "__main__":
    main()
