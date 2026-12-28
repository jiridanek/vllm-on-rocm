#!/usr/bin/env bash
# Context-size scaling sweep: single-stream (long decode) and 10-stream
# at 200k/300k/500k/1M. Run when the pod is otherwise idle; the API key
# must already be in /tmp/glm54-api-key.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=experiments/baseline/results
LONG_Q='Describe the audit log in detail: record types, patterns, and anything unusual. Write about 300 words.'
TS=$(date -u +%H%M)
for size in 200000 300000 500000 1000000; do
  k=$((size/1000))
  echo "=== single stream ${k}k (long decode) $(date -u +%T)"
  python3 tests/baseline_streams.py --streams 1 --prompt-tokens $size --max-tokens 512 \
    --question "$LONG_Q" --tag "scale1x${k}k-$TS" --metrics-interval 10 \
    --output-json "$R/scale-1x-${k}k-20261228.json"
done
for size in 300000 500000; do
  k=$((size/1000))
  echo "=== 10 streams ${k}k $(date -u +%T)"
  python3 tests/baseline_streams.py --streams 10 --prompt-tokens $size --max-tokens 256 \
    --tag "scale10x${k}k-$TS" --metrics-interval 10 \
    --output-json "$R/base-10x-${k}k-20261228.json"
done
echo SWEEP_DONE