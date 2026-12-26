#!/usr/bin/env bash
# hang-watcher.sh - auto-capture forensics when the glm-5-4 engine stalls.
#
#   bash deploy/glm-5.4/hang-watcher.sh
#
# Read-only: it captures state, never restarts anything. Detects vLLM's
# "No available shared memory broadcast block found" stall signature in the
# pod log and runs capture-hang-forensics.sh (py-spy stacks + /jit-cache
# write burst + threads + metrics) into /tmp/forensics-<ts>/.
# One benign warning fires per boot during graph capture; the watcher
# captures once per such event - harmless. Logs to /tmp/glm54-hang-watcher.log.
# Exits after 12h or 5 consecutive failed pod lookups.
set -uo pipefail
export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
NS="${NS:-jdanek}"
LOG=/tmp/glm54-hang-watcher.log
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CAPTURE="$SCRIPT_DIR/capture-hang-forensics.sh"
START=$(date +%s)
CAP_SECONDS=$(( ${WATCH_HOURS:-12} * 3600 ))
LAST_TRIGGER=0
FAILS=0
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] watcher start (ns=$NS, capture=$CAPTURE)" >> "$LOG"
while true; do
  POD=$(oc -n "$NS" get pod -l app=glm-5-4 -o jsonpath='{.items[0].metadata.name}' 2>>"$LOG")
  if [ -z "${POD:-}" ]; then
    FAILS=$((FAILS+1))
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] pod lookup failed ($FAILS)" >> "$LOG"
    if [ "$FAILS" -ge 5 ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] exit: oc/pod unavailable" >> "$LOG"
      exit 1
    fi
    sleep 60
    continue
  fi
  FAILS=0
  NOW=$(date +%s)
  C=$(oc -n "$NS" logs "$POD" --since=70s 2>>"$LOG" | grep -c "No available shared memory broadcast")
  if [ "${C:-0}" -ge 1 ] && [ $((NOW - LAST_TRIGGER)) -gt 900 ]; then
    LAST_TRIGGER=$NOW
    TS=$(date -u +%Y%m%dT%H%M%SZ)
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STALL signature detected (count=$C, pod=$POD) -> capturing $TS" >> "$LOG"
    FORENSICS_DIR="/tmp/forensics-$TS" bash "$CAPTURE" "$NS" "$POD" >> "$LOG" 2>&1
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] capture done -> /tmp/forensics-$TS" >> "$LOG"
  fi
  if [ $((NOW - START)) -gt "$CAP_SECONDS" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${WATCH_HOURS:-12}h cap reached, exiting" >> "$LOG"
    exit 0
  fi
  sleep 60
done