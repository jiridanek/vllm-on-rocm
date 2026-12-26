#!/usr/bin/env bash
# capture-hang-forensics.sh — snapshot a wedged glm-5-4 pod BEFORE any restart.
#
#   KUBECONFIG=/tmp/snd-admin.kubeconfig deploy/glm-5.4/capture-hang-forensics.sh [namespace] [pod]
#
# Read-only: it only runs oc get/logs/exec plus a metrics curl. Everything lands
# in /tmp/forensics-<ts>/ (override with FORENSICS_DIR). Never restart the pod first.
set -uo pipefail
NS="${1:-jdanek}"
POD="${2:-$(oc -n "$NS" get pods -l app=glm-5-4 -o jsonpath='{.items[0].metadata.name}' 2>&1)}"
OUT="${FORENSICS_DIR:-/tmp/forensics-$(date +%Y%m%dT%H%M%S)}"
ROUTE="${ROUTE:-https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com}"
mkdir -p "$OUT"
note() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$OUT/timeline.txt"; }

note "pod=$NS/$POD out=$OUT"
oc -n "$NS" get pod "$POD" -o yaml            > "$OUT/pod.yaml"    2>&1
oc -n "$NS" describe pod "$POD"                > "$OUT/describe.txt" 2>&1
oc -n "$NS" get events --sort-by=.lastTimestamp > "$OUT/events.txt" 2>&1
oc -n "$NS" logs "$POD" --timestamps           > "$OUT/pod.log"    2>&1

# per-THREAD view: -L is the point (the leader thread's wchan hides the spinners)
oc -n "$NS" exec "$POD" -- sh -c 'ps -eLo pid,tid,stat,pcpu,pmem,wchan:32,comm,args' > "$OUT/ps-threads.txt" 2>&1
oc -n "$NS" exec "$POD" -- sh -c 'top -H -bn1 | head -80'  > "$OUT/top-threads.txt" 2>&1

# per-thread wchan for every thread of EngineCore + workers
oc -n "$NS" exec "$POD" -- sh -c '
for p in $(pgrep -f "VLLM::EngineCore|VLLM::Worker"); do
  echo "=== $p $(tr \"\\0\" \" \" < /proc/$p/cmdline | cut -c1-80)"
  head -14 /proc/$p/status
  for t in /proc/$p/task/*; do
    printf "%s comm=%s wchan=%s\n" "$t" "$(cat $t/comm 2>/dev/null)" "$(cat $t/wchan 2>/dev/null)"
  done
done' > "$OUT/proc-threads.txt" 2>&1

# threads that are not sleeping in futex/epoll (the spinners) with their syscall
oc -n "$NS" exec "$POD" -- sh -c '
for t in /proc/*/task/*; do
  w=$(cat $t/wchan 2>/dev/null)
  case "$w" in
    futex_wait_queue|ep_poll|do_epoll_wait|0|"") ;;
    *) printf "%s wchan=%s syscall=%s\n" "$t" "$w" "$(tr "\n" " " < $t/syscall 2>/dev/null | cut -c1-120)" ;;
  esac
done' > "$OUT/spinning-threads.txt" 2>&1

# JIT-cache write burst + full ps FIRST: instant lazy-compile tell
oc -n "$NS" exec "$POD" -- sh -c 'find /jit-cache -type f -mmin -20 -printf "%TY-%Tm-%Td %TH:%TM:%TS %10s %p\n" 2>/dev/null | sort | tail -120' \
  > "$OUT/jit-cache-recent.txt" 2>&1
oc -n "$NS" exec "$POD" -- sh -c 'ps -eo pid,ppid,stat,pcpu,etime,args' > "$OUT/ps-full.txt" 2>&1

# host memory / THP context: KFD queue eviction and its khugepaged deadlock are
# triggered by host-memory pressure (docs/stall-research-2026-12-26.md)
oc -n "$NS" exec "$POD" -- sh -c 'cat /sys/kernel/mm/transparent_hugepage/enabled 2>&1; cat /sys/kernel/mm/transparent_hugepage/shmem_enabled 2>&1; grep -E "^(MemTotal|MemFree|MemAvailable|Shmem|Unevictable|Mlocked|PageTables|AnonHugePages|ShmemHugePages|ShmemPmdMapped|HugePages_Total)" /proc/meminfo 2>&1; echo ---; cat /proc/buddyinfo 2>&1; echo ---; grep -E "^(compact_|thp_fault|thp_collapse|pgmigrate)" /proc/vmstat 2>&1; echo ---; cat /sys/fs/cgroup/memory.current 2>&1; cat /sys/fs/cgroup/memory.max 2>&1; grep -E "^(anon|file|shmem|unevictable|slab) " /sys/fs/cgroup/memory.stat 2>&1' > "$OUT/memory-host.txt" 2>&1
COMPILING=$(grep -cE "ninja|hipcc|clang" "$OUT/ps-full.txt" 2>/dev/null)
COMPILING=${COMPILING:-0}
note "compiler children: $COMPILING; jit-cache writes in last 20m: $(wc -l < "$OUT/jit-cache-recent.txt" 2>/dev/null || echo 0)"

# user-space stacks via py-spy staged on the model PVC (survives pod restarts).
# --native adds C++/HIP frames (aiter/ninja/RCCL), with a python-only fallback
# on unwind failure. Round 2 is skipped while a JIT build is in progress: the
# /jit-cache burst plus one stack round already identifies compile stalls.
if oc -n "$NS" exec "$POD" -- sh -c 'test -x /modelcache/bin/py-spy' >/dev/null 2>&1; then
  ROUNDS=2
  [ "$COMPILING" -gt 0 ] && ROUNDS=1
  note "py-spy staged -> dumping EngineCore + workers ($ROUNDS round(s), native+fallback)"
  for round in $(seq 1 "$ROUNDS"); do
    for p in $(oc -n "$NS" exec "$POD" -- sh -c "pgrep -f 'VLLM::'" 2>/dev/null); do
      { oc -n "$NS" exec "$POD" -- /modelcache/bin/py-spy dump --native --pid "$p" 2>&1 \
          || oc -n "$NS" exec "$POD" -- /modelcache/bin/py-spy dump --pid "$p" 2>&1; } \
        > "$OUT/pyspy-r${round}-$p.txt" || true
    done
    [ "$round" -lt "$ROUNDS" ] && sleep 45
  done
else
  note "py-spy NOT staged at /modelcache/bin/py-spy -> stack dump skipped"
fi

# GPU/collective state when the image ships the tools
oc -n "$NS" exec "$POD" -- sh -c 'rocm-smi --showhw 2>/dev/null || rocm-smi 2>/dev/null || amd-smi 2>/dev/null' \
  > "$OUT/rocm-smi.txt" 2>&1

# metrics (unauthenticated /metrics on the route)
curl -sk --max-time 20 "$ROUTE/metrics" > "$OUT/metrics.txt" 2>&1

# quick summary
{
  echo "out: $OUT"
  echo '--- top CPU threads:'
  sort -k4 -nr "$OUT/ps-threads.txt" 2>/dev/null | head -20
  echo '--- spinning:'
  head -30 "$OUT/spinning-threads.txt"
} > "$OUT/SUMMARY.txt" 2>&1
cat "$OUT/SUMMARY.txt" | head -40
