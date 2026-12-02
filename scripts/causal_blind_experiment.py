#!/usr/bin/env python
"""Does the causal judge treat 'serious' and benign events differently?

Arms (picked from a finished first-stage review, --source-subdir):
  serious  every event the first reviewer called possible_equipment_issue
  benign   the same number of other events, matched one-to-one: same component,
           closest length in windows, ties broken at random (fixed seed),
           without replacement; falls back to the same equipment if a
           component runs out

Both arms go through the BLIND causal judge (autoencoder.review.causal,
blind=True): neutral framing, no first-review verdict, timing check included,
and fault-type / urgency options that allow "no equipment fault". The
selection is written to selection.csv before any call and reused on later
runs, so it cannot drift after outputs are seen. A replicate of --noise-n
events (half per arm) under a separate cache namespace measures how much the
judge disagrees with itself.

Typical use:
  python scripts/causal_blind_experiment.py --runs output_components/5* --mode dry-run
  python scripts/causal_blind_experiment.py --runs output_components/5* --mode gemini --gemini-model gemini-3.8-flash
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from autoencoder.logging_config import setup_logging
from autoencoder.review.causal import (
    CAUSAL_BLIND_SYSTEM_PROMPT, NO_FAULT_TYPES, URGENCY, call_gemini_causal, causal_cache_key, causal_user_text,
)
from autoencoder.review.prompt import gemini_client

sys.path.insert(0, str(Path(__file__).parent))
from causal_analysis import first_stage_problems  # noqa: E402

setup_logging()
logger = logging.getLogger(__name__)

SERIOUS = "possible_equipment_issue"


def load_rows(run_dirs: list[Path], subdir: str) -> pd.DataFrame:
    rows = []
    for r in run_dirs:
        for line in (r / subdir / "event_reviews.jsonl").read_text().splitlines():
            if line.strip():
                x = json.loads(line)
                rows.append({"component": r.name, "equipment": r.name.split("_")[0], "event_id": x["event_id"],
                             "n_windows": x["n_windows"], "classification": x.get("classification")})
    return pd.DataFrame(rows)


def select(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    serious = rows[rows.classification == SERIOUS].sort_values(["component", "event_id"])
    pool = rows[rows.classification.notna() & (rows.classification != SERIOUS)].copy()
    picked = []
    for s in serious.itertuples():
        for scope in ("component", "equipment"):
            cand = pool[pool[scope] == getattr(s, scope)]
            if len(cand):
                break
        gap = (cand.n_windows - s.n_windows).abs()
        best = cand[gap == gap.min()]
        b = best.iloc[rng.integers(len(best))]
        picked.append({**b.to_dict(), "matched_to": f"{s.component}-{s.event_id:03d}", "match_scope": scope})
        pool = pool.drop(b.name)
    out = pd.concat([serious.assign(arm="serious", matched_to="", match_scope=""), pd.DataFrame(picked).assign(arm="benign")])
    return out[["arm", "component", "event_id", "classification", "n_windows", "matched_to", "match_scope"]]


def summarise(res: pd.DataFrame, noise: pd.DataFrame | None) -> dict:
    out = {}
    for arm, g in res.groupby("arm"):
        top_plaus = g.hypotheses.map(lambda h: sorted(h, key=lambda x: x["rank"])[0]["plausibility"])
        n_against = g.hypotheses.map(lambda h: len(sorted(h, key=lambda x: x["rank"])[0]["contradicting_evidence"]))
        out[arm] = {
            "n": len(g),
            "names_an_equipment_fault_pct": round(100 * (~g.fault_type.isin(NO_FAULT_TYPES + ["instrumentation"])).mean(), 1),
            "fault_type": g.fault_type.value_counts().to_dict(),
            "urgency": g.urgency.value_counts().reindex(URGENCY, fill_value=0).to_dict(),
            "causal_direction": g.causal_direction.value_counts().to_dict(),
            "top_hypothesis_plausibility": top_plaus.value_counts().to_dict(),
            "mean_items_against_top_hypothesis": round(float(n_against.mean()), 2),
        }
    # How well single outputs separate the arms (AUC: 0.5 = no difference, 1 = perfect)
    y = (res.arm == "serious").to_numpy()

    def auc(score):
        s = np.asarray(score, dtype=float)
        pos, neg = s[y], s[~y]
        return round(float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())), 3)
    out["auc_serious_vs_benign"] = {
        "urgency_rank": auc(res.urgency.map(URGENCY.index)),
        "names_an_equipment_fault": auc(~res.fault_type.isin(NO_FAULT_TYPES + ["instrumentation"])),
        "direction_equipment_internal": auc(res.causal_direction == "equipment_internal"),
    }
    if noise is not None and len(noise):
        m = noise.merge(res, on=["component", "event_id"], suffixes=("_rep", ""))
        out["noise_floor"] = {
            "n": len(m),
            "same_fault_type_pct": round(100 * (m.fault_type == m.fault_type_rep).mean(), 1),
            "same_urgency_pct": round(100 * (m.urgency == m.urgency_rep).mean(), 1),
            "same_direction_pct": round(100 * (m.causal_direction == m.causal_direction_rep).mean(), 1),
            "identical_output_pct": round(100 * (m.raw == m.raw_rep).mean(), 1),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--source-subdir", default="review_v6_direction_timing",
                        help="First-stage reviews to select from (must be complete)")
    parser.add_argument("--out", default="output_components/experiments/causal_blind")
    parser.add_argument("--mode", default="dry-run", choices=["dry-run", "gemini"])
    parser.add_argument("--gemini-model", default=None)
    parser.add_argument("--thinking-budget", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42, help="Selection seed and Gemini sampling seed")
    parser.add_argument("--noise-n", type=int, default=10, help="Events re-run identically to measure self-agreement")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-dir", default="output_components/.causal_cache")
    args = parser.parse_args()

    run_dirs = [Path(r) for r in args.runs if (Path(r) / "inference").is_dir()]
    problems = {r.name: p for r in run_dirs if (p := first_stage_problems(r, args.source_subdir))}
    if problems:
        for run, p in problems.items():
            logger.error("%s: first-stage review (%s) not complete: %s", run, args.source_subdir, "; ".join(p))
        sys.exit("Stopping: the blind causal experiment runs only after the first stage has finished for every run.")
    if args.mode == "gemini" and not args.gemini_model:
        parser.error("--gemini-model is required for --mode gemini")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel_file = out / "selection.csv"
    if sel_file.exists():
        sel = pd.read_csv(sel_file)
        logger.info("Reusing the locked selection in %s", sel_file)
    else:
        sel = select(load_rows(run_dirs, args.source_subdir), args.seed)
        sel.to_csv(sel_file, index=False)
        logger.info("Selection locked in %s", sel_file)
    logger.info("Arms: %s; benign classes: %s", sel.arm.value_counts().to_dict(),
                sel[sel.arm == "benign"].classification.value_counts().to_dict())
    rng = np.random.default_rng(args.seed)
    noise_sel = pd.concat([g.sample(min(len(g), args.noise_n // 2), random_state=args.seed) for _, g in sel.groupby("arm")])

    base_model = f"gemini:{args.gemini_model}:think{args.thinking_budget}:seed{args.seed}" if args.gemini_model else "dry-run"
    jobs = []
    for rep, frame in (("", sel), (":rep2", noise_sel)):
        for s in frame.sample(frac=1, random_state=int(rng.integers(1 << 31))).itertuples():  # shuffled, arms interleaved
            edir = Path("output_components") / s.component / "review" / "events" / f"{s.event_id:03d}"
            evidence = json.loads((edir / "evidence.json").read_text())
            timing = json.loads((edir / "timing.json").read_text())
            model = base_model + rep
            key = causal_cache_key(evidence, None, edir / "plot.png", model, blind=True, timing=timing)
            jobs.append({"component": s.component, "event_id": s.event_id, "arm": s.arm, "rep": rep, "edir": edir,
                         "evidence": evidence, "timing": timing, "model": model, "key": key})
    example = jobs[0]
    (out / "prompt_example.md").write_text(f"# System prompt\n\n{CAUSAL_BLIND_SYSTEM_PROMPT}\n\n# User message "
                                           f"({example['component']} #{example['event_id']})\n\n[image: plot.png]\n\n"
                                           f"{causal_user_text(example['evidence'], None, example['timing'])}\n")
    cache_dir = Path(args.cache_dir)
    todo = [j for j in jobs if not (cache_dir / f"{j['key']}.json").exists()]
    logger.info("%d analyses (%d main + %d noise replicate): %d cached, %d to run",
                len(jobs), len(sel), len(noise_sel), len(jobs) - len(todo), len(todo))
    if args.mode == "dry-run":
        return

    client = gemini_client()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(call_gemini_causal, j["evidence"], None, j["edir"] / "plot.png", args.gemini_model,
                               args.thinking_budget, client, blind=True, timing=j["timing"], seed=args.seed): j
                   for j in todo}
        for fut in as_completed(futures):
            j = futures[fut]
            try:
                result = fut.result()
            except Exception as e:  # stays uncached; retried on the next run
                logger.warning("%s-%03d%s failed: %s", j["component"], j["event_id"], j["rep"], e)
                continue
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"{j['key']}.json").write_text(json.dumps({**result, "model": j["model"], "cache_key": j["key"]}, indent=1))
            a = result["analysis"]
            logger.info("%s-%03d%s: %s / %s / %s", j["component"], j["event_id"], j["rep"], a["fault_type"],
                        a["urgency"], a["causal_direction"])

    rows, missing = [], 0
    for j in jobs:
        f = cache_dir / f"{j['key']}.json"
        if not f.exists():
            missing += 1
            continue
        a = json.loads(f.read_text())["analysis"]
        rows.append({"component": j["component"], "event_id": j["event_id"], "arm": j["arm"], "rep": j["rep"],
                     **{k: a[k] for k in ("fault_type", "urgency", "causal_direction", "hypotheses", "affected_subsystem",
                                          "leading_hypothesis", "overturning_evidence", "reasoning")},
                     "raw": json.dumps(a, sort_keys=True)})
    allres = pd.DataFrame(rows)
    res, noise = allres[allres.rep == ""], allres[allres.rep != ""][["component", "event_id", "fault_type", "urgency",
                                                                     "causal_direction", "raw"]]
    res.drop(columns=["raw"]).to_json(out / "results.jsonl", orient="records", lines=True)
    summary = summarise(res, noise)
    summary["missing"] = missing
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info("Summary:\n%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
