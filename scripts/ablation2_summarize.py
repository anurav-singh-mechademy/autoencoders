#!/usr/bin/env python
"""CLI: Build a one-table comparison of ablation-2 arms (baseline + each
change) for one piece of equipment, from each arm's evaluation/ outputs.

Usage:
    python scripts/ablation2_summarize.py --equipment 5K512B \\
        --arms baseline threshold_p995 tag_type_filter event_exclusion \\
               robust_scale running_mask v2_architecture rolling_origin_eval \\
               ensemble_qa zscore_scoring
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--equipment", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", default=None, help="Optional path to also save as JSON")
    args = parser.parse_args()

    rows = []
    for arm in args.arms:
        out_dir = Path(f"output_ablation2_{args.equipment}_{arm}") / "evaluation"
        eval_results = load_json(out_dir / "eval_results.json")
        extra = load_json(out_dir / "extra_metrics.json")
        zscore = load_json(out_dir / "zscore_scoring_results.json")
        qa = load_json(out_dir / "ensemble_qa_comparison.json")

        row = {"arm": arm}
        if eval_results:
            any_slug = next((r for r in eval_results.get("per_slug_all", []) if r.get("rule_slug") == "any_slug"), None)
            if any_slug:
                row["ae_precision"] = any_slug.get("precision")
                row["ae_recall"] = any_slug.get("recall")
                row["ae_f1"] = any_slug.get("f1")
                row["ae_pr_auc"] = any_slug.get("pr_auc")
            efa = eval_results.get("episode_false_alarm") or {}
            row["window_false_alarm_rate"] = (efa.get("window_level") or {}).get("window_false_alarm_rate")
        if extra:
            row["node_recall"] = extra.get("node_recall")
            row["window_precision"] = extra.get("window_precision")
            row["alarm_episode_precision"] = extra.get("alarm_episode_precision")
            row["false_episodes_per_day"] = extra.get("false_episodes_per_day")
            row["composite_f1"] = extra.get("composite_f1")
        if zscore:
            m = zscore.get("metrics_after_2window_persistence", {})
            row["zscore_precision"] = m.get("precision")
            row["zscore_recall"] = m.get("recall")
        if qa:
            m = qa.get("combined_window_metrics", {})
            row["qa_combined_precision"] = m.get("precision")
            row["qa_combined_recall"] = m.get("recall")

        if not out_dir.exists():
            row["status"] = "NOT RUN"
        elif not eval_results and not extra and not zscore and not qa:
            row["status"] = "trained but not evaluated"
        else:
            row["status"] = "ok"
        rows.append(row)

    cols = ["arm", "status", "ae_f1", "ae_pr_auc", "composite_f1", "node_recall", "window_precision",
            "alarm_episode_precision", "false_episodes_per_day", "window_false_alarm_rate"]
    widths = {c: max(len(c), *(len(f"{r.get(c, '')}") for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        line = "  ".join(
            (f"{r[c]:.3f}" if isinstance(r.get(c), float) else str(r.get(c, ""))).ljust(widths[c])
            for c in cols
        )
        print(line)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(rows, f, indent=2, default=float)
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
