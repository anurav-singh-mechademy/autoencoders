#!/usr/bin/env python
"""Build the SME review page for one reviewed event: the evidence and plot the
reviewer model saw (sensor names in place of tags), a four-option classification
and an optional note. Gemini's review, and the causal analysis for possible
equipment issues (scripts/causal_analysis.py), are shown in a section at the
bottom, with an agree / partly / disagree lever for each. Nothing is saved.

By default the page shows the current judgements: the first review with causal
direction (<run>/review_v6_direction_timing/) and the blind causal analysis
(scripts/causal_blind_experiment.py, read from its cache). --review-subdir review
--causal original shows the earlier v5 review and the verdict-aware causal.json.

Usage (from the repo root):
    python scripts/build_sme_review_page.py output_components/5P921A_c479 54 out/sme_c479_054.html
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from autoencoder.review.causal import causal_cache_key  # noqa: E402
from autoencoder.review.evidence import build_evidence, load_component, render_plot  # noqa: E402
from autoencoder.review.prompt import compact_evidence  # noqa: E402

TEMPLATE = Path(__file__).with_name("sme_review_template.html")


def common_prefix(strings: list[str]) -> str:
    """Shared leading words to drop, keeping the last two (the unit, e.g. 'Pump A'), so
    'Boiler Feed Water Pump A DE Bearing...' -> 'Pump A DE Bearing...' and the pump's own
    bearing is not confused with the motor's."""
    words = [s.split(" ") for s in strings]
    out = []
    for group in zip(*words):
        if len(set(group)) != 1:
            break
        out.append(group[0])
    return " ".join(out[:-2]) + " " if len(out) >= 3 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("event_id", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--review-subdir", default="review_v6_direction_timing")
    ap.add_argument("--causal", default="blind", choices=["blind", "original"])
    ap.add_argument("--causal-model", default="gemini:gemini-3.8-flash:think2048:seed42",
                    help="Cache namespace of the blind causal analysis")
    ap.add_argument("--causal-cache", type=Path, default=Path("output_components/.causal_cache"))
    args = ap.parse_args()
    run_dir, event_id, out = args.run_dir, args.event_id, args.out

    names, components = {}, {}
    for f in Path("data/components_running").glob("*/*.meta.json"):
        m = json.loads(f.read_text())
        components[f"{m['equipment_tag']}_c{m['component_id']}"] = m["component_name"]
        for tag, col in m["columns"].items():
            if col.get("name"):
                names[tag] = col["name"]

    edir = run_dir / "review" / "events" / f"{event_id:03d}"
    evidence = compact_evidence(json.loads((edir / "evidence.json").read_text()))

    # The equipment is in the page header, so drop the prefix this component's own sensor names share.
    prefix = common_prefix([s["name"] for s in evidence["sensors"] if not s["name"].startswith("(no platform name)")])
    short = {t: (n[len(prefix):] if prefix and n.startswith(prefix) else n) for t, n in names.items()}
    short_components = {r: (n[len(prefix):] if prefix and n.startswith(prefix) and n != prefix.strip() else n)
                        for r, n in components.items()}

    # Same plot as the reviewer saw, with names in the legends and at a sharper resolution.
    cd = load_component(run_dir)
    event = pd.read_csv(run_dir / "inference" / "test_cusum_events.csv", parse_dates=["start", "end"]).set_index("event_id").loc[event_id]
    event["event_id"] = event_id
    _, plot = build_evidence(cd, event)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out.with_suffix(".png")
    render_plot(cd, plot, plot_path, labels=short, title=short_components.get(run_dir.name, run_dir.name), dpi=110)

    review = json.loads((run_dir / args.review_subdir / "events" / f"{event_id:03d}" / "review.json").read_text())["review"]
    causal = None
    if args.causal == "original" and (edir / "causal.json").exists():
        causal = json.loads((edir / "causal.json").read_text())["analysis"]
    elif args.causal == "blind":
        timing = json.loads((edir / "timing.json").read_text())
        key = causal_cache_key(json.loads((edir / "evidence.json").read_text()), None, edir / "plot.png",
                               args.causal_model, blind=True, timing=timing)
        f = args.causal_cache / f"{key}.json"
        causal = json.loads(f.read_text())["analysis"] if f.exists() else None
    ai_text = json.dumps([review, causal])
    used = {s["tag"] for s in evidence["sensors"]} | set(evidence["operating_context"]["load_signals"]) \
        | set(evidence["model"]["top_contributor_counts"]) | {t for t in short if t in ai_text}
    j = lambda o: json.dumps(o, default=str).replace("</", "<\\/")
    page = (TEMPLATE.read_text()
            .replace("__EVIDENCE__", j(evidence))
            .replace("__NAMES__", j({t: short[t] for t in used if t in short}))
            .replace("__COMPONENTS__", j(short_components))
            .replace("__GEMINI__", j(review))
            .replace("__CAUSAL__", j(causal))
            .replace("__PLOT__", base64.b64encode(plot_path.read_bytes()).decode()))
    out.write_text(page)
    print(f"Wrote {out} | prefix dropped: {prefix!r} | tags without a name: {sorted(used - set(short))}")


if __name__ == "__main__":
    main()
