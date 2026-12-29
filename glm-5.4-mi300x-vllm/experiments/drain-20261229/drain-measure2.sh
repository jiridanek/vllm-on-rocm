#!/bin/bash
# Measures a glm-5-4 rollout: old-pod shutdown stages + new-pod boot/gate timeline.
# Run right AFTER `oc apply`.  Usage: drain-measure2.sh <tag>
set -u
TAG=${1:?tag}
NS=jdanek
OUT=/tmp/drain-$TAG
mkdir -p $OUT

oldpod=""
for p in $(oc -n $NS get pods -o name 2>/dev/null | grep glm-5-4 | cut -d/ -f2); do
  dt=$(oc -n $NS get pod $p -o jsonpath='{.metadata.deletionTimestamp}' 2>/dev/null)
  [ -n "$dt" ] && oldpod=$p && break
done
echo "ROLLOUT_START $(date -u +%FT%TZ) oldpod=${oldpod:-none}" | tee $OUT/summary.txt

if [ -n "$oldpod" ]; then
  ( echo "LOG_STREAM_START $(date -u +%FT%TZ) pod=$oldpod" > $OUT/old-pod-shutdown.log
    oc -n $NS logs -f "$oldpod" -c vllm --timestamps >> $OUT/old-pod-shutdown.log 2>&1
    echo "LOG_STREAM_ENDED rc=$? $(date -u +%FT%TZ)" >> $OUT/old-pod-shutdown.log ) &
  LOGPID=$!
  while oc -n $NS get pod "$oldpod" >/dev/null 2>&1; do sleep 2; done
  echo "OLD_POD_GONE $(date -u +%FT%TZ)" | tee -a $OUT/summary.txt
fi

last=0
for i in $(seq 1 240); do
  new=""
  for p in $(oc -n $NS get pods -o name 2>/dev/null | grep glm-5-4 | cut -d/ -f2); do
    dt=$(oc -n $NS get pod $p -o jsonpath='{.metadata.deletionTimestamp}' 2>/dev/null)
    [ -z "$dt" ] && new=$p && break
  done
  if [ -n "$new" ]; then
    ready=$(oc -n $NS get pod $new -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
    rs=$(oc -n $NS get pod $new -o jsonpath='{.status.containerStatuses[0].restartCount}' 2>/dev/null)
    lines=$(oc -n $NS logs $new 2>/dev/null | wc -l | tr -d ' ')
    gate=$(oc -n $NS logs $new 2>/dev/null | grep -c "gpu-boot-gate" || true)
    echo "$(date -u +%T) $new ready=${ready:-?} restarts=${rs:-0} lines=$lines gate=$gate" >> $OUT/new-pod-watch.log
    if [ "$ready" = "true" ]; then echo "NEW_POD_READY $(date -u +%FT%TZ) pod=$new" | tee -a $OUT/summary.txt; break; fi
    if [ "${rs:-0}" -ge 2 ]; then echo "NEW_POD_CRASHLOOP restarts=$rs $(date -u +%FT%TZ)" | tee -a $OUT/summary.txt; break; fi
  fi
  sleep 10
done

[ -n "${LOGPID:-}" ] && wait $LOGPID 2>/dev/null

echo "== new pod gate log =="
new=$(tail -1 $OUT/new-pod-watch.log | awk '{print $2}')
oc -n $NS logs $new 2>/dev/null | grep "gpu-boot-gate" | head -40
echo "== summary =="
cat $OUT/summary.txt
