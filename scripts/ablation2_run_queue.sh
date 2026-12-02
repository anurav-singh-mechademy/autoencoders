#!/usr/bin/env bash
# Run a queue of (equipment, arm) ablation-2 training jobs, capped at
# MAX_CONCURRENT simultaneous main.py processes -- avoids the 23-way CPU
# thrashing observed when every job was launched at once on a 14-core box.
set -uo pipefail

MAX_CONCURRENT="${MAX_CONCURRENT:-6}"
mkdir -p logs/ablation2

# One "EQUIPMENT ARM" pair per line, passed on stdin.
while read -r eq arm; do
  [ -z "$eq" ] && continue
  while [ "$(pgrep -f 'main.py --data data/.*combined_with_events.parquet --output output_ablation2_' | wc -l | tr -d ' ')" -ge "$MAX_CONCURRENT" ]; do
    sleep 15
  done
  echo "$(date '+%H:%M:%S') launching ${eq}/${arm}"
  nohup .venv/bin/python3 main.py \
    --data "data/${eq}/${eq}_combined_with_events.parquet" \
    --output "output_ablation2_${eq}_${arm}" \
    --config "configs/ablation2/${eq}_${arm}.yaml" \
    --equipment-id "${eq}" \
    --event-labels "data/${eq}/${eq}_event_labels_long.parquet" \
    > "logs/ablation2/${eq}_${arm}.log" 2>&1 &
  sleep 3
done

echo "$(date '+%H:%M:%S') all jobs launched -- waiting for the last ones to finish"
while [ "$(pgrep -f 'main.py --data data/.*combined_with_events.parquet --output output_ablation2_' | wc -l | tr -d ' ')" -gt 0 ]; do
  sleep 15
done
echo "$(date '+%H:%M:%S') QUEUE_DONE"
