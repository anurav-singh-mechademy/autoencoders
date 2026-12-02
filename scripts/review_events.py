#!/usr/bin/env python
"""Claude review of every CUSUM event in component runs' test periods.

Per event (inference/test_cusum_events.csv, written by main.py): build a
deterministic evidence pack + plot (autoencoder.review.evidence), then ask
Claude for classification / confidence / sensors moved in order / reasoning
(autoencoder.review.prompt). Labels (rule firings) are never shown to the model.

Modes (--mode; nothing calls the API unless asked):
  dry-run        evidence packs, plots and exact prompts only (default)
  sample         normal Messages API on --sample-size events spread across the
                 runs; prints real token usage and a projection for the rest
  batch-submit   every event without a cached review, as ONE Message Batch
                 (half price, async); saves the batch manifest
  batch-collect  fetch a finished batch (--batch-id), cache the reviews, and
                 write the per-run outputs
  live           normal Messages API for every uncached event (full price)
  gemini-models  list the Gemini models your key can call (no review)
  gemini         every uncached event through the Gemini API (key from
                 GEMINI_API_KEY or a gitignored .env); --sample-size limits it
                 to a spread sample, --workers runs calls in parallel
  claude-cli     every uncached event through the Claude Code CLI in headless
                 mode (`claude -p`), on the logged-in Claude subscription --
                 no API key; draws on plan usage limits. --sample-size limits
                 it to a spread sample; --workers runs reviews in parallel

Reviews are cached by a hash of (prompt version, model, prompt, plot) under
--cache-dir, so every mode reuses earlier results and never pays twice.

Experiments (Gemini mode): --variant picks the prompt (v5 = the original;
direction = adds a causal-direction question; direction-timing = also sends the
deterministic operating-vs-equipment timing check), --seed fixes Gemini's
sampling seed, --replicate N re-runs an identical configuration under a
separate cache namespace (determinism check), --events-file restricts to a CSV
of (component, event_id), and --out-subdir writes the reviews somewhere other
than <run>/review/ (evidence and plots always live in <run>/review/events/).

Outputs, under <run>/review/:
  events/<event_id>/evidence.json, plot.png, prompt.md  (always)
  events/<event_id>/review.json                         (once reviewed)
  event_reviews.jsonl, index.md

Typical sequence:
  python scripts/review_events.py --runs output_components/5* --mode sample --sample-size 10
  python scripts/review_events.py --runs output_components/5* --mode batch-submit
  python scripts/review_events.py --runs output_components/5* --mode batch-collect --batch-id msgbatch_...
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from autoencoder.logging_config import setup_logging
from autoencoder.review.evidence import build_evidence, load_component, operating_precedence, render_plot
from autoencoder.review.prompt import (
    DEFAULT_MODEL, V5, VARIANTS, Variant, batch_results, batch_status, build_request, cache_key, call_claude,
    call_claude_cli, call_gemini, gemini_client, list_gemini_models, submit_batch, user_text,
)

setup_logging()
logger = logging.getLogger(__name__)


@dataclass
class Item:
    run: str
    event: pd.Series
    edir: Path        # evidence + plot (shared by every variant)
    odir: Path        # this variant's prompt + review
    evidence: dict
    timing: dict
    key: str

    @property
    def custom_id(self) -> str:
        return f"{self.run}-{int(self.event['event_id']):03d}"


def prepare(run_dirs: list[Path], model: str, max_events: int | None, variant: Variant = V5,
            out_subdir: str = "review", only: set[tuple[str, int]] | None = None) -> list[Item]:
    """Evidence pack + plot + timing check + prompt for every event (no API)."""
    items = []
    for run_dir in run_dirs:
        events = pd.read_csv(run_dir / "inference" / "test_cusum_events.csv", parse_dates=["start", "end"])
        if max_events:
            events = events.head(max_events)
        if only is not None:
            events = events[[(run_dir.name, int(e)) in only for e in events["event_id"]]]
        if events.empty:
            continue
        cd = load_component(run_dir)
        for _, event in events.iterrows():
            eid = f"{int(event['event_id']):03d}"
            edir, odir = run_dir / "review" / "events" / eid, run_dir / out_subdir / "events" / eid
            edir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)
            evidence, plot = build_evidence(cd, event)
            timing = operating_precedence(cd, event, evidence)
            (edir / "evidence.json").write_text(json.dumps(evidence, indent=1, default=str))
            (edir / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
            render_plot(cd, plot, edir / "plot.png")
            (odir / "prompt.md").write_text(
                f"# System prompt ({model}, {variant.version})\n\n{variant.system}\n\n# User message\n\n[image: plot.png]\n\n"
                f"{user_text(evidence, timing if variant.timing else None)}\n"
            )
            items.append(Item(run_dir.name, event, edir, odir, evidence, timing,
                              cache_key(evidence, edir / "plot.png", model, variant, timing)))
        logger.info("%s: %d events prepared", run_dir.name, len(events))
    return items


def cached(item: Item, cache_dir: Path) -> dict | None:
    f = cache_dir / f"{item.key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def store(item: Item, result: dict, model: str, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = {**result, "model": model, "cache_key": item.key}
    (cache_dir / f"{item.key}.json").write_text(json.dumps(result, indent=1))


def pick_sample(items: list[Item], n: int) -> list[Item]:
    """Spread n events across runs: per run take longest, shortest, median, ... round-robin."""
    by_run: dict[str, list[Item]] = {}
    for it in items:
        by_run.setdefault(it.run, []).append(it)
    queues = []
    for its in by_run.values():
        its = sorted(its, key=lambda i: -int(i.event["n_windows"]))
        order, lo, hi = [], 0, len(its) - 1
        while lo <= hi:
            order.append(its[lo]); lo += 1
            if lo <= hi:
                order.append(its[hi]); hi -= 1
        queues.append(order)
    picked = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return picked


def write_outputs(items: list[Item], cache_dir: Path, dry_run: bool, min_windows: int = 1) -> None:
    by_run: dict[str, list[Item]] = {}
    for it in items:
        by_run.setdefault(it.run, []).append(it)
    for run, its in by_run.items():
        out = its[0].odir.parent.parent
        rows = []
        for it in its:
            row = {"component": run, "event_id": int(it.event["event_id"]), "start": str(it.event["start"]),
                   "end": str(it.event["end"]), "n_windows": int(it.event["n_windows"]), "peak_zone": it.event["peak_zone"],
                   "moved_in_order": [m["tag"] for m in it.evidence["moved_in_order"]]}
            result = None if dry_run else cached(it, cache_dir)
            if int(it.event["n_windows"]) < min_windows:
                row["review_status"] = f"not reviewed (shorter than {min_windows} windows)"
            row["timing_order"] = it.timing["order"]
            if result:
                (it.odir / "review.json").write_text(json.dumps(result, indent=1))
                row.update(result["review"])
            elif (it.odir / "review.json").exists() and not dry_run:
                (it.odir / "review.json").unlink()  # review of an older evidence/prompt version
            rows.append(row)
        with open(out / "event_reviews.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        write_index(out, rows)
        logger.info("%s: %d / %d events have reviews", run, sum("classification" in r for r in rows), len(rows))


def write_index(out: Path, rows: list[dict]) -> None:
    lines = [f"# Event reviews — {rows[0]['component'] if rows else ''}", ""]
    n_reviewed = sum("classification" in r for r in rows)
    lines += [f"{n_reviewed} of {len(rows)} events reviewed.", ""]
    for r in rows:
        eid = f"{r['event_id']:03d}"
        lines.append(f"## Event {r['event_id']}: {r['start']} → {r['end']} ({r['n_windows']} windows, peak {r['peak_zone']})")
        if "classification" in r:
            lines += [f"**{r['classification']}** (confidence {r['confidence']:.2f})", "", r["reasoning"]]
        elif "review_status" in r:
            lines += [f"_{r['review_status']}_"]
        lines += ["", f"Moved in order: {', '.join(r['moved_in_order']) or '(none above onset threshold)'}", "",
                  f"![plot](events/{eid}/plot.png)  [evidence](events/{eid}/evidence.json) · [prompt](events/{eid}/prompt.md)", ""]
    (out / "index.md").write_text("\n".join(lines))


def report_usage(results: list[dict], n_remaining: int, price_in: float | None, price_out: float | None) -> None:
    u = pd.DataFrame([r["usage"] for r in results])
    per = u.mean()
    logger.info("Sample of %d calls -- tokens per event: input %.0f (+ cache write %.0f, cache read %.0f), output %.0f",
                len(u), per["input_tokens"], per["cache_creation_input_tokens"], per["cache_read_input_tokens"], per["output_tokens"])
    tot_in = per[["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]].sum() * n_remaining
    tot_out = per["output_tokens"] * n_remaining
    logger.info("Projection for the %d remaining events: ~%.2fM input tokens, ~%.2fM output tokens",
                n_remaining, tot_in / 1e6, tot_out / 1e6)
    if price_in and price_out:
        cost = tot_in / 1e6 * price_in + tot_out / 1e6 * price_out
        logger.info("At $%.2f / $%.2f per M input/output tokens: ~$%.2f normal API, ~$%.2f as a batch (50%%), "
                    "before prompt-cache discounts", price_in, price_out, cost, cost / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Component run directories (main.py --output)")
    parser.add_argument("--mode", default="dry-run",
                        choices=["dry-run", "sample", "batch-submit", "batch-collect", "live", "claude-cli",
                                 "gemini-models", "gemini"])
    parser.add_argument("--gemini-model", default=None, help="e.g. gemini-2.5-flash (see --mode gemini-models)")
    parser.add_argument("--thinking-budget", type=int, default=512, help="Gemini thinking tokens per review")
    parser.add_argument("--min-windows", type=int, default=2,
                        help="Only review events at least this long; shorter ones are listed as not reviewed")
    parser.add_argument("--cli-model", default="sonnet", help="Model alias for --mode claude-cli")
    parser.add_argument("--cli-effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--workers", type=int, default=3, help="Parallel reviews for --mode claude-cli")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--batch-id", help="For --mode batch-collect")
    parser.add_argument("--max-events", type=int, default=None, help="Only the first N events per component")
    parser.add_argument("--cache-dir", default="output_components/.review_cache")
    parser.add_argument("--batch-dir", default="output_components/.review_batches")
    parser.add_argument("--price-in", type=float, default=None, help="$ per M input tokens, for the sample projection")
    parser.add_argument("--price-out", type=float, default=None, help="$ per M output tokens, for the sample projection")
    parser.add_argument("--variant", default="v5", choices=list(VARIANTS), help="Prompt variant (Gemini mode)")
    parser.add_argument("--seed", type=int, default=None, help="Gemini sampling seed (best-effort determinism)")
    parser.add_argument("--replicate", type=int, default=None,
                        help="Re-run an identical configuration under a separate cache namespace")
    parser.add_argument("--events-file", default=None, help="CSV with component,event_id: review only these events")
    parser.add_argument("--out-subdir", default="review", help="Where reviews go under each run (default review/)")
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    if args.mode != "gemini" and (variant is not V5 or args.seed is not None or args.replicate):
        parser.error("--variant, --seed and --replicate are only implemented for --mode gemini")
    only = None
    if args.events_file:
        ev = pd.read_csv(args.events_file)
        only = {(c, int(e)) for c, e in zip(ev["component"], ev["event_id"])}

    cache_dir, batch_dir = Path(args.cache_dir), Path(args.batch_dir)
    if args.mode == "gemini-models":
        for name in list_gemini_models():
            print(name)
        return
    if args.mode == "gemini":
        if not args.gemini_model:
            parser.error("--gemini-model is required for --mode gemini (see --mode gemini-models)")
        args.model = (f"gemini:{args.gemini_model}:think{args.thinking_budget}"
                      + (f":seed{args.seed}" if args.seed is not None else "")
                      + (f":rep{args.replicate}" if args.replicate else ""))
    if args.mode == "claude-cli":
        args.model = f"claude-cli:{args.cli_model}:{args.cli_effort}"  # separate cache namespace from API reviews
    items = prepare([Path(r) for r in args.runs if (Path(r) / "inference").is_dir()], args.model, args.max_events,
                    variant, args.out_subdir, only)
    short = [it for it in items if int(it.event["n_windows"]) < args.min_windows]
    todo = [it for it in items if cached(it, cache_dir) is None and int(it.event["n_windows"]) >= args.min_windows]
    logger.info("%d events total: %d shorter than %d windows (listed, not reviewed), %d already reviewed, %d to review",
                len(items), len(short), args.min_windows, len(items) - len(short) - len(todo), len(todo))

    if args.mode == "sample":
        sample = pick_sample(todo, args.sample_size)
        results = []
        for it in sample:
            result = call_claude(build_request(it.evidence, it.edir / "plot.png", model=args.model))
            store(it, result, args.model, cache_dir)
            results.append(result)
            logger.info("%s: %s (%.2f)", it.custom_id, result["review"]["classification"], result["review"]["confidence"])
        if results:
            report_usage(results, len(todo) - len(results), args.price_in, args.price_out)

    elif args.mode == "gemini":
        from concurrent.futures import ThreadPoolExecutor, as_completed

        targets = pick_sample(todo, args.sample_size) if args.sample_size and args.sample_size < len(todo) else todo
        logger.info("Reviewing %d events via Gemini (%s, thinking budget %d, %d workers)",
                    len(targets), args.gemini_model, args.thinking_budget, args.workers)
        client = gemini_client()
        results, failed = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(call_gemini, it.evidence, it.edir / "plot.png", args.gemini_model,
                                   args.thinking_budget, client, variant=variant, timing=it.timing, seed=args.seed): it
                       for it in targets}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:  # keep going; failed events stay uncached and are retried next run
                    failed.append(it.custom_id)
                    logger.warning("%s failed: %s", it.custom_id, e)
                    continue
                store(it, result, args.model, cache_dir)
                results.append(result)
                u = result["usage"]
                logger.info("%s: %s (%.2f) -- in %d (cached %d), out %d, thinking %d", it.custom_id,
                            result["review"]["classification"], result["review"]["confidence"],
                            u["input_tokens"], u["cached_input_tokens"], u["output_tokens"], u["thinking_tokens"])
        if results:
            u = pd.DataFrame([r["usage"] for r in results])
            n_left = len(todo) - len(results)
            logger.info("Done: %d reviewed, %d failed. Mean tokens per event: input %.0f (cached %.0f), output %.0f, "
                        "thinking %.0f. Totals so far: input %d, output+thinking %d. Remaining: %d events.",
                        len(results), len(failed), u.input_tokens.mean(), u.cached_input_tokens.mean(),
                        u.output_tokens.mean(), u.thinking_tokens.mean(), u.input_tokens.sum(),
                        u.output_tokens.sum() + u.thinking_tokens.sum(), n_left)

    elif args.mode == "claude-cli":
        from concurrent.futures import ThreadPoolExecutor, as_completed

        targets = pick_sample(todo, args.sample_size) if args.sample_size and args.sample_size < len(todo) else todo
        logger.info("Reviewing %d events via the Claude Code CLI (%s, effort %s, %d workers)",
                    len(targets), args.cli_model, args.cli_effort, args.workers)
        results, failed = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(call_claude_cli, it.evidence, it.edir / "plot.png", args.cli_model, args.cli_effort): it
                       for it in targets}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:  # keep going; failed events stay uncached and are retried next run
                    failed.append(it.custom_id)
                    logger.warning("%s failed: %s", it.custom_id, e)
                    continue
                store(it, result, args.model, cache_dir)
                results.append(result)
                logger.info("%s: %s (%.2f) -- %.0fs, ~$%.3f list-equivalent", it.custom_id,
                            result["review"]["classification"], result["review"]["confidence"],
                            result["usage"]["duration_s"], result["usage"]["list_price_equivalent_usd"] or 0)
        if results:
            u = pd.DataFrame([r["usage"] for r in results])
            n_left = len(todo) - len(results)
            logger.info("Done: %d reviewed, %d failed. Per event: %.0fs, %.0f output tokens, ~$%.3f list-equivalent. "
                        "Remaining %d events: ~$%.2f list-equivalent of plan usage.",
                        len(results), len(failed), u["duration_s"].mean(), u["output_tokens"].mean(),
                        u["list_price_equivalent_usd"].mean(), n_left, u["list_price_equivalent_usd"].mean() * n_left)

    elif args.mode == "live":
        for it in todo:
            store(it, call_claude(build_request(it.evidence, it.edir / "plot.png", model=args.model)), args.model, cache_dir)

    elif args.mode == "batch-submit":
        if not todo:
            logger.info("Nothing to submit -- every event already has a cached review.")
        else:
            requests = {it.custom_id: build_request(it.evidence, it.edir / "plot.png", model=args.model) for it in todo}
            batch_id = submit_batch(requests)
            batch_dir.mkdir(parents=True, exist_ok=True)
            (batch_dir / f"{batch_id}.json").write_text(json.dumps(
                {"model": args.model, "runs": args.runs, "items": {it.custom_id: it.key for it in todo}}, indent=1))
            logger.info("Submitted batch %s with %d requests. Collect with --mode batch-collect --batch-id %s",
                        batch_id, len(todo), batch_id)

    elif args.mode == "batch-collect":
        if not args.batch_id:
            parser.error("--batch-id is required for batch-collect")
        status = batch_status(args.batch_id)
        if status.processing_status != "ended":
            logger.info("Batch %s is still %s: %s", args.batch_id, status.processing_status, status.request_counts)
            return
        manifest = json.loads((batch_dir / f"{args.batch_id}.json").read_text())
        by_id = {it.custom_id: it for it in items}
        n_ok, errors = 0, {}
        for cid, result in batch_results(args.batch_id).items():
            if "error" in result:
                errors[cid] = result["error"]
            elif cid in by_id and by_id[cid].key == manifest["items"].get(cid):
                store(by_id[cid], result, manifest["model"], cache_dir)
                n_ok += 1
            else:
                errors[cid] = "evidence changed since submission (cache key mismatch) -- resubmit"
        logger.info("Batch %s: %d reviews stored, %d errors%s", args.batch_id, n_ok, len(errors),
                    f": {errors}" if errors else "")

    write_outputs(items, cache_dir, dry_run=args.mode == "dry-run", min_windows=args.min_windows)
    if args.mode != "dry-run":
        logger.info("Review cache namespace: %s", args.model)


if __name__ == "__main__":
    main()
