#!/usr/bin/env python
"""Summarise the stage-1 causal-direction experiment.

Compares, per event:
  old  original v5 reviews (snapshot, no seed)         all 705
  A    v5 prompt again, seed 42                         sample
  B    + causal direction, no timing check, seed 42     sample
  C    + causal direction + timing check, seed 42       all 705
  C2   C repeated identically                           determinism set

and checks the stated direction against the deterministic timing check
(which B never saw), against the classification, and near stops.
Writes summary.md next to the sample file.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

OP = "operation_to_equipment"


def load(runs: list[Path], subdir: str, root: Path | None = None) -> pd.DataFrame:
    rows = []
    for r in runs:
        f = (root / r.name if root else r / subdir) / "event_reviews.jsonl"
        if f.exists():
            rows += [{**json.loads(line), "component": r.name} for line in f.read_text().splitlines() if line.strip()]
    d = pd.DataFrame(rows)
    return d[d.classification.notna()].set_index(["component", "event_id"]) if len(d) else d


def context(runs: list[Path]) -> pd.DataFrame:
    rows = []
    for r in runs:
        for edir in sorted((r / "review" / "events").iterdir()):
            t = json.loads((edir / "timing.json").read_text())
            oc = json.loads((edir / "evidence.json").read_text())["operating_context"]
            near = [h for h in (oc.get("hours_since_last_stop"), oc.get("hours_until_next_stop")) if h is not None]
            rows.append({"component": r.name, "event_id": int(edir.name), "timing": t["order"],
                         "near_stop_6h": bool(near) and min(near) < 6})
    return pd.DataFrame(rows).set_index(["component", "event_id"])


def mdt(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the tabulate dependency."""
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pct(x) -> str:
    return f"{100 * x:.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--snapshot", default="output_components/_snapshots/v5_baseline_2026-11-17")
    ap.add_argument("--out", default="output_components/experiments/direction")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs if (Path(r) / "inference").is_dir()]
    old = load(runs, "", Path(args.snapshot))
    A, B = load(runs, "review_v5_seed42"), load(runs, "review_v6_direction")
    C, C2 = load(runs, "review_v6_direction_timing"), load(runs, "review_v6_direction_timing_rep2")
    ctx = context(runs)
    md = ["# Stage-1 causal-direction experiment", ""]

    # 1. Class counts, all events
    md += ["## Class counts, all events: original vs C (direction + timing check)", ""]
    t = pd.DataFrame({"original": old.classification.value_counts(), "C": C.classification.value_counts()}).fillna(0).astype(int)
    t["change"] = t.C - t.original
    md += [mdt(t), "", "Transitions (rows: original, columns: C):", "",
           mdt(pd.crosstab(old.classification, C.classification.reindex(old.index), margins=True)), ""]

    # 2. Agreement with the original classification on the sample
    md += ["## Same class as the original, on the sample", "",
           "A is the original prompt re-run with a seed, so A vs original is the noise floor; B and C add the direction "
           "question. A change above the noise floor is caused by the new question.", ""]
    idx = A.index
    rows = []
    for name, d in (("A: original prompt, seeded", A), ("B: + direction", B), ("C: + direction + timing", C.reindex(idx))):
        same = d.classification.reindex(idx) == old.classification.reindex(idx)
        rows.append({"run": name, "n": int(d.classification.reindex(idx).notna().sum()), "same class as original": pct(same.mean()),
                     **{f"same, {c}": pct(same[old.classification.reindex(idx) == c].mean())
                        for c in sorted(old.classification.reindex(idx).unique())}})
    md += [mdt(pd.DataFrame(rows), index=False), ""]

    # 3. Determinism
    if len(C2):
        j = C2.index
        md += ["## Determinism: C run twice with identical settings (temperature 0, seed 42)", "",
               f"- events: {len(j)}",
               f"- same class: {pct((C2.classification == C.classification.reindex(j)).mean())}",
               f"- same direction: {pct((C2.causal_direction == C.causal_direction.reindex(j)).mean())}",
               f"- same confidence: {pct((C2.confidence == C.confidence.reindex(j)).mean())}",
               f"- word-for-word identical reasoning: {pct((C2.reasoning == C.reasoning.reindex(j)).mean())}", ""]

    # 4-6. Direction vs class, vs timing, near stops
    expect = {"operational_transient": OP, "sensor_fault": "instrument", "possible_equipment_issue": "equipment_internal"}
    for name, d in (("B (never saw the timing check)", B), ("C (saw the timing check)", C)):
        d = d.join(ctx, how="left")
        md += [f"## Direction: {name}, {len(d)} events", "",
               "Direction by class:", "", mdt(pd.crosstab(d.classification, d.causal_direction, margins=True)), ""]
        has = d[d.classification.isin(expect)]
        consistent = has.apply(lambda r: r.causal_direction == expect[r.classification], axis=1)
        md += [f"Direction matches the class's natural direction (transient → operation, sensor fault → instrument, "
               f"equipment issue → equipment internal): {pct(consistent.mean())} of {len(has)}", "",
               "Direction by computed timing order:", "", mdt(pd.crosstab(d.timing, d.causal_direction, margins=True)), ""]
        opf = d[d.timing == "operation_first"]
        eqf = d[d.timing.isin(["equipment_first", "only_equipment_moved"])]
        md += [f"- operation moved first ({len(opf)}): called operation-driven {pct((opf.causal_direction == OP).mean()) if len(opf) else 'n/a'}",
               f"- equipment moved first or alone ({len(eqf)}): called operation-driven {pct((eqf.causal_direction == OP).mean()) if len(eqf) else 'n/a'}", ""]
        ns = d[d.near_stop_6h]
        md += [f"- within 6 h of a stop ({len(ns)}): called operation-driven {pct((ns.causal_direction == OP).mean()) if len(ns) else 'n/a'}", ""]

    out = Path(args.out) / "summary.md"
    out.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
