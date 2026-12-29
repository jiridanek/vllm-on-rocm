#!/bin/bash
# Measures a glm-5-4 rollout drain end to end. Run right AFTER `oc apply`,
# while the old pod is Terminating.  Usage: drain-measure.sh <tag>
#  old-pod-shutdown.log : old pod log with timestamps, streamed until deletion
#  vram.log             : per-card VRAM (GiB) every 5 s, sampled ON the node
#  new-pod-watch.log    : new pod readiness + log-line progress (wedge visibility)
#  stages.txt, summary.txt
set -u
TAG=${1:?tag}
NS=jdanek
NODE=sndgpuasw-mi300x-2
OUT=/tmp/drain-$TAG
mkdir -p $OUT
FILT='Removing debug|Starting pod|Warning: would|To use host'

oldpod=""
for p in $(oc -n $NS get pods -o name 2>/dev/null | grep glm-5-4 | cut -d/ -f2); do
  dt=$(oc -n $NS get pod $p -o jsonpath='{.metadata.deletionTimestamp}' 2>/dev/null)
  [ -n "$dt" ] && oldpod=$p && break
done
echo "DRAIN_START $(date -u +%FT%TZ) oldpod=${oldpod:-none}" | tee $OUT/summary.txt

# 1) old pod log stream until deletion (background)
if [ -n "$oldpod" ]; then
  ( echo "LOG_STREAM_START $(date -u +%FT%TZ) pod=$oldpod" > $OUT/old-pod-shutdown.log
    oc -n $NS logs -f "$oldpod" -c vllm --timestamps >> $OUT/old-pod-shutdown.log 2>&1
    echo "LOG_STREAM_ENDED rc=$? $(date -u +%FT%TZ)" >> $OUT/old-pod-shutdown.log ) &
  LOGPID=$!
fi

# 2) one persistent node-side sampler, 5 s cadence, up to ~45 min
cat > $OUT/vram-node.sh << 'NODE'
i=0
while [ $i -lt 540 ]; do
  v=""
  for c in /host/sys/class/drm/card*/device/mem_info_vram_used; do
    v="$v$(( $(cat $c 2>/dev/null || echo 0) / 1073741824 )) "
  done
  echo "$(date -u +%T) $v"
  i=$((i+1)); sleep 5
done
NODE
( oc -n $NS debug node/$NODE -- bash -c 'bash -s' < $OUT/vram-node.sh > $OUT/vram.log 2>&1 ) &
VRAMPID=$!
sleep 8

# 3) old pod object lifetime
if [ -n "$oldpod" ]; then
  while oc -n $NS get pod "$oldpod" >/dev/null 2>&1; do sleep 2; done
  echo "OLD_POD_GONE $(date -u +%FT%TZ)" | tee -a $OUT/summary.txt
fi

# 4) new pod watch: Ready, or crash loop, with line progress for wedge visibility
last=0
for i in $(seq 1 200); do
  new=""
  for p in $(oc -n $NS get pods -o name 2>/dev/null | grep glm-5-4 | cut -d/ -f2); do
    dt=$(oc -n $NS get pod $p -o jsonpath='{.metadata.deletionTimestamp}' 2>/dev/null)
    [ -z "$dt" ] && new=$p && break
  done
  if [ -n "$new" ]; then
    ready=$(oc -n $NS get pod $new -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
    rs=$(oc -n $NS get pod $new -o jsonpath='{.status.containerStatuses[0].restartCount}' 2>/dev/null)
    lines=$(oc -n $NS logs $new 2>/dev/null | wc -l | tr -d ' ')
    echo "$(date -u +%T) $new ready=${ready:-?} restarts=${rs:-0} lines=$lines" >> $OUT/new-pod-watch.log
    if [ "$ready" = "true" ]; then echo "NEW_POD_READY $(date -u +%FT%TZ) pod=$new" | tee -a $OUT/summary.txt; break; fi
    if [ "${rs:-0}" -ge 2 ]; then echo "NEW_POD_CRASHLOOP restarts=$rs $(date -u +%FT%TZ)" | tee -a $OUT/summary.txt; break; fi
    if [ "$lines" -gt 9 ] && [ "$last" -le 9 ]; then echo "NEW_POD_PAST_BANNER $(date -u +%FT%TZ) lines=$lines" | tee -a $OUT/summary.txt; fi
    last=$lines
  fi
  sleep 10
done

[ -n "${LOGPID:-}" ] && wait $LOGPID 2>/dev/null
kill $VRAMPID 2>/dev/null
pkill -f "vram-node.sh" 2>/dev/null
oc -n $NS get pods 2>/dev/null | grep -E "debug" | awk '{print $1}' | while read d; do oc -n $NS delete pod $d --grace-period=0 --force >/dev/null 2>&1; done

echo "== shutdown stages (old pod) =="
if [ -f $OUT/old-pod-shutdown.log ]; then
  grep -E '\[shutdown\]| Received sigterm|force killing|exited gracefully|still running' $OUT/old-pod-shutdown.log 2>/dev/null \
    | sed -E 's/^([0-9T:.-]+Z) [^ ]* .*(\[shutdown\].*|Received sigterm.*)$/\1 \2/' \
    | awk '!seen[$0]++' | cut -c1-140 > $OUT/stages.txt
  head -40 $OUT/stages.txt
fi
echo "== VRAM per card (GiB), first/last samples =="
head -2 $OUT/vram.log; echo ...; tail -2 $OUT/vram.log
echo "== summary =="
cat $OUT/summary.txt
