#!/usr/bin/env python
"""Second-stage causal analysis of events the first reviewer (review_events.py)
classified as possible_equipment_issue.

Runs only once the first stage has completely finished for every run given:
each run's review/event_reviews.jsonl must cover every event in
inference/test_cusum_events.csv, every event must have a review or be listed as
deliberately not reviewed, every review must have its review.json, and the
reviews must be newer than the events file. Otherwise it stops and says why.

Per flagged event the judge sees the same plot and compact evidence pack as the
first reviewer, plus the first reviewer's judgement, and returns ranked fault
hypotheses (autoencoder.review.causal).

Modes (--mode; nothing calls the API unless asked):
  dry-run   check the first stage is complete, write the exact prompts only (default)
  gemini    analyse every flagged event without a cached analysis

Analyses are cached by a hash of (prompt version, model, prompt, schema,
evidence, first review, plot) under --cache-dir, so a re-run never pays twice.

Outputs:
  <run>/review/events/<event_id>/causal_prompt.md   (always)
  <run>/review/events/<event_id>/causal.json        (once analysed)
  <run>/review/causal_analyses.jsonl
  --output .csv and .md: one row / section per flagged event across all runs

Typical use:
  python scripts/causal_analysis.py --runs output_components/5* --mode dry-run
  python scripts/causal_analysis.py --runs output_components/5* --mode gemini --gemini-model gemini-3.8-flash
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from autoencoder.logging_config import setup_logging
from autoencoder.review.causal import (
    CAUSAL_SYSTEM_PROMPT, call_gemini_causal, causal_cache_key, causal_user_text,
)
from autoencoder.review.prompt import gemini_client

setup_logging()
logger = logging.getLogger(__name__)

TARGET_CLASS = "possible_equipment_issue"


@dataclass
class Item:
    run: str
    row: dict
    edir: Path
    evidence: dict
    review: dict
    key: str

    @property
    def custom_id(self) -> str:
        return f"{self.run}-{self.row['event_id']:03d}"


def first_stage_problems(run_dir: Path, subdir: str = "review") -> list[str]:
    """Reasons the first-stage review of this run (in <run>/<subdir>/) is not complete; empty when it is."""
    events_csv = run_dir / "inference" / "test_cusum_events.csv"
    reviews = run_dir / subdir / "event_reviews.jsonl"
    if not events_csv.exists():
        return [f"{events_csv} missing"]
    if not reviews.exists():
        return [f"{reviews} missing -- run review_events.py first"]
    if reviews.stat().st_mtime < events_csv.stat().st_mtime:
        return [f"{reviews.name} is older than {events_csv.name} -- events changed after the review"]
    events = set(pd.read_csv(events_csv)["event_id"].astype(int))
    rows = [json.loads(line) for line in reviews.read_text().splitlines() if line.strip()]
    problems = []
    if events != {r["event_id"] for r in rows}:
        problems.append(f"reviews cover {len(rows)} events, the events file has {len(events)}")
    pending = [r["event_id"] for r in rows if "classification" not in r and "review_status" not in r]
    if pending:
        problems.append(f"{len(pending)} events without a review, e.g. {pending[:5]}")
    no_file = [r["event_id"] for r in rows if "classification" in r
               and not (run_dir / subdir / "events" / f"{r['event_id']:03d}" / "review.json").exists()]
    if no_file:
        problems.append(f"{len(no_file)} reviewed events without review.json, e.g. {no_file[:5]}")
    return problems


def prepare(run_dirs: list[Path], model: str) -> list[Item]:
    items = []
    for run_dir in run_dirs:
        rows = [json.loads(line) for line in (run_dir / "review" / "event_reviews.jsonl").read_text().splitlines() if line.strip()]
        for row in rows:
            if row.get("classification") != TARGET_CLASS:
                continue
            edir = run_dir / "review" / "events" / f"{row['event_id']:03d}"
            evidence = json.loads((edir / "evidence.json").read_text())
            review = json.loads((edir / "review.json").read_text())["review"]
            (edir / "causal_prompt.md").write_text(
                f"# System prompt ({model})\n\n{CAUSAL_SYSTEM_PROMPT}\n\n# User message\n\n[image: plot.png]\n\n"
                f"{causal_user_text(evidence, review)}\n")
            items.append(Item(run_dir.name, row, edir, evidence, review,
                              causal_cache_key(evidence, review, edir / "plot.png", model)))
        logger.info("%s: %d events flagged %s", run_dir.name, sum(it.run == run_dir.name for it in items), TARGET_CLASS)
    return items


def cached(item: Item, cache_dir: Path) -> dict | None:
    f = cache_dir / f"{item.key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def store(item: Item, result: dict, model: str, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{item.key}.json").write_text(json.dumps({**result, "model": model, "cache_key": item.key}, indent=1))


def write_outputs(items: list[Item], cache_dir: Path, output: Path) -> None:
    by_run: dict[str, list[Item]] = {}
    for it in items:
        by_run.setdefault(it.run, []).append(it)
    table, md = [], ["# Causal analysis of possible equipment issues", "",
                     "Plausible causes inferred from the evidence pack and the first review only. "
                     "Hypotheses, not diagnoses.", ""]
    for run, its in by_run.items():
        rows = []
        for it in its:
            result = cached(it, cache_dir)
            causal_file = it.edir / "causal.json"
            if not result:
                causal_file.unlink(missing_ok=True)  # analysis of an older evidence/review/prompt version
                continue
            causal_file.write_text(json.dumps(result, indent=1))
            a = result["analysis"]
            rows.append({"component": run, "event_id": it.row["event_id"], "start": it.row["start"],
                         "end": it.row["end"], **a})
            table.append({
                "component": run, "event_id": it.row["event_id"], "start": it.row["start"], "end": it.row["end"],
                "first_review_confidence": it.review.get("confidence"),
                "affected_subsystem": a["affected_subsystem"], "fault_type": a["fault_type"],
                "most_likely_cause": a["most_likely_cause"], "urgency": a["urgency"],
                "first_review_agreement": a["first_review_agreement"],
                "alternatives": " | ".join(f"{h['cause']} ({h['fault_type']}, {h['plausibility']})"
                                           for h in sorted(a["hypotheses"], key=lambda h: h["rank"])[1:]),
                "confirmatory_checks": " | ".join(a["confirmatory_checks"]),
            })
            md += [f"## {run} event {it.row['event_id']}: {it.row['start']} to {it.row['end']}", "",
                   f"**{a['affected_subsystem']}**: {a['most_likely_cause']}", "",
                   f"Fault type: {a['fault_type']} · urgency: {a['urgency']} · "
                   f"first review: {a['first_review_agreement']}", "",
                   "Causal chain: " + " → ".join(a["causal_chain"]), "", "Hypotheses:", ""]
            for h in sorted(a["hypotheses"], key=lambda h: h["rank"]):
                md.append(f"{h['rank']}. {h['cause']} ({h['fault_type']}, {h['plausibility']}): {h['mechanism']}")
            md += ["", a["reasoning"], "", f"Cannot be determined: {a['cannot_be_determined']}", "", "Checks:", ""]
            md += [f"- {c}" for c in a["confirmatory_checks"]] + [""]
        out = its[0].edir.parent.parent / "causal_analyses.jsonl"
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        logger.info("%s: %d / %d flagged events analysed", run, len(rows), len(its))
    if table:
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table).to_csv(output.with_suffix(".csv"), index=False)
        output.with_suffix(".md").write_text("\n".join(md))
        logger.info("Wrote %s and %s", output.with_suffix(".csv"), output.with_suffix(".md"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Component run directories (main.py --output)")
    parser.add_argument("--mode", default="dry-run", choices=["dry-run", "gemini"])
    parser.add_argument("--gemini-model", default=None, help="e.g. gemini-3.8-flash")
    parser.add_argument("--thinking-budget", type=int, default=2048, help="Gemini thinking tokens per analysis")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache-dir", default="output_components/.causal_cache")
    parser.add_argument("--output", default="output_components/causal_analysis",
                        help="Path stem for the combined .csv and .md")
    args = parser.parse_args()

    run_dirs = [Path(r) for r in args.runs if (Path(r) / "inference").is_dir()]
    problems = {r.name: p for r in run_dirs if (p := first_stage_problems(r))}
    if problems:
        for run, p in problems.items():
            logger.error("%s: first-stage review not complete: %s", run, "; ".join(p))
        sys.exit("Stopping: the causal analysis runs only after the first review has finished for every run.")

    if args.mode == "gemini" and not args.gemini_model:
        parser.error("--gemini-model is required for --mode gemini")
    model = f"gemini:{args.gemini_model}:think{args.thinking_budget}" if args.mode == "gemini" else "dry-run"
    items = prepare(run_dirs, model)
    cache_dir = Path(args.cache_dir)
    todo = [it for it in items if cached(it, cache_dir) is None]
    logger.info("%d flagged events across %d runs: %d already analysed, %d to analyse",
                len(items), len(run_dirs), len(items) - len(todo), len(todo))

    if args.mode == "gemini" and todo:
        client = gemini_client()
        done, failed = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(call_gemini_causal, it.evidence, it.review, it.edir / "plot.png", args.gemini_model,
                                   args.thinking_budget, client): it for it in todo}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:  # keep going; failed events stay uncached and are retried next run
                    failed.append(it.custom_id)
                    logger.warning("%s failed: %s", it.custom_id, e)
                    continue
                store(it, result, model, cache_dir)
                done.append(result)
                a, u = result["analysis"], result["usage"]
                logger.info("%s: %s / %s (%s) -- in %d, out %d, thinking %d", it.custom_id, a["fault_type"],
                            a["affected_subsystem"], a["urgency"], u["input_tokens"], u["output_tokens"], u["thinking_tokens"])
        if done:
            u = pd.DataFrame([r["usage"] for r in done])
            logger.info("Done: %d analysed, %d failed. Totals: input %d, output %d, thinking %d.",
                        len(done), len(failed), u.input_tokens.sum(), u.output_tokens.sum(), u.thinking_tokens.sum())

    if args.mode != "dry-run":
        write_outputs(items, cache_dir, Path(args.output))


if __name__ == "__main__":
    main()
