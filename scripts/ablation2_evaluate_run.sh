#!/usr/bin/env bash
# Run the standard 3-stage evaluation (score_full_timeline -> evaluate_against_labels
# -> ablation2_extra_metrics) against one completed ablation-2 run.
#
# Usage: scripts/ablation2_evaluate_run.sh <EQUIPMENT> <ARM> [OUTPUT_DIR]
# e.g.:  scripts/ablation2_evaluate_run.sh 5K512B baseline
set -euo pipefail

EQUIPMENT="$1"
ARM="$2"
OUT="${3:-output_ablation2_${EQUIPMENT}_${ARM}}"
DATA="data/${EQUIPMENT}/${EQUIPMENT}_combined_with_events.parquet"
EVENTS="data/${EQUIPMENT}/${EQUIPMENT}_event_labels_long.parquet"

echo "=== Evaluating ${OUT} ==="

.venv/bin/python3 scripts/score_full_timeline.py \
  --data "${DATA}" \
  --model-dir "${OUT}/artefacts" \
  --split-ids "${OUT}/artefacts/split_window_ids.json" \
  --split test \
  --output "${OUT}/evaluation/window_scores.parquet"

.venv/bin/python3 scripts/evaluate_against_labels.py \
  --window-scores "${OUT}/evaluation/window_scores.parquet" \
  --ground-truth "${DATA}" \
  --event-labels "${EVENTS}" \
  --split-ids "${OUT}/artefacts/split_window_ids.json" \
  --output "${OUT}/evaluation"

.venv/bin/python3 scripts/ablation2_extra_metrics.py \
  --window-scores "${OUT}/evaluation/window_scores.parquet" \
  --event-labels "${EVENTS}" \
  --equipment-tag "${EQUIPMENT}" \
  --output "${OUT}/evaluation/extra_metrics.json"

echo "=== Done: ${OUT}/evaluation/{window_scores.parquet,report.txt,eval_results.json,extra_metrics.json} ==="
