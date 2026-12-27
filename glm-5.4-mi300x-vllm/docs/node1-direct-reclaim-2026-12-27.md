# Node1 direct-reclaim root cause: exec probes, not GLM-5.3 (2026-12-27)

Read-only ftrace investigation of `sndgpuasw-mi300x-1`, 15:46-15:49Z.
No node, pod, probe, or THP setting was changed. The main quantitative sample
was a 30 s window, **15:48:35-15:49:05Z**; a separate 480 s control watch
(15:37:37-15:45:37Z) read host `/proc/vmstat` through the existing
node-exporter pod without creating debug pods.

## Finding

**The continuous direct-reclaim/compaction on node1 is driven primarily by
`grpc_health_probe` exec probes from the `openshift-marketplace` catalog pod
`rhoai-catalog-dev-5nz7t`, not by GLM-5.3.** A secondary, bursty source is the
OpenShift Insights runtime extractor and its `crictl` / fingerprint helpers.

The catalog pod's UID is `867539f9-f87f-4467-a314-f29ff358825a`, matching the
cgroup of a live `grpc_health_pro` process captured during the investigation.
Its `registry-server` container has:

- liveness: `grpc_health_probe -addr=:50051` every 10 s;
- readiness: `grpc_health_probe -addr=:50051` every 10 s;
- startup probe with the same command (completed/inactive for this old pod).

It was the only pod on node1 in the captured inventory using
`grpc_health_probe` exec probes.

### Why this causes compaction

Every probe is a fresh process. Its anonymous-memory faults request order-9
(2 MiB) THP pages (`GFP_TRANSHUGE`). Node1 has only 463 order-10 blocks and
3.11-3.12 GiB (4.5-4.6%) of MemFree in blocks >= 2 MiB, so those allocations
enter direct reclaim and direct compaction. Compaction scans/migrates pages
but no resulting allocation succeeds (`compact_success=0`, `compact_fail`
counts every attempt).

This is not a GLM-5.3 effect: GLM-5.3 was idle and its workers are not the
processes entering direct reclaim. It is also not an artifact of the tracing
pods: the no-debug node-exporter watch still recorded **242 compaction
stalls/failures in 480 s** with 0 successes.

## Quantitative evidence

30 s trace, 15:48:35-15:49:05Z:

| measurement | result |
|---|---:|
| distinct `grpc_health_pro` PIDs | **7** |
| `mm_vmscan_direct_reclaim_begin` from `grpc_health_pro` | **14** |
| direct compaction attempts from `grpc_health_pro` | **28** |
| all direct compaction attempts / `compact_stall` | **32** |
| `compact_success` / `compact_fail` | **0 / 32** |
| `grpc_health_pro` share of direct compaction attempts | **87.5%** |
| `grpc_health_pro` compaction duration, mean / p95 / max | **37.2 / 78.6 / 80.7 ms** |
| `grpc_health_pro` compaction time summed over 30 s | **1,041.9 ms** |
| other direct compaction callers | `lvm` 2, short-lived/unknown 2 |
| background `kcompactd` compaction | 1 (not counted in `compact_stall`) |
| THP fault alloc / fallback | 36 / 0 |

Representative trace line:

```text
grpc_health_pro-1480437 ... mm_vmscan_direct_reclaim_begin: order=9 gfp_flags=GFP_TRANSHUGE|__GFP_NORETRY|__GFP_THISNODE
```

Seven probe PIDs in 30 s is consistent with two independent 10 s probe
schedules. Each probe produced about two direct-reclaim events and four
compaction attempts, adding roughly 4 x 37 ms = **149 ms of compaction stall
per probe** on average. The exact count varies with kubelet probe timing; a
15:46:11-15:46:41Z trace saw 7 direct-reclaim events total (6
`grpc_health_pro`, 1 `crictl`) and 14 compaction stalls.

The 32 compaction attempts map exactly to `compact_stall`/`compact_fail`
(28 `grpc_health_pro` + 2 `lvm` + 2 unknown). `mm_compaction_end` may report
`complete`/`contended`; that only says the compaction pass ended, not that a
THP allocation succeeded. The vmstat result was 32 failures and zero
successes.

### Secondary source: Insights runtime extractor

`insights-runtime-extractor-4lgxc` runs on node1 with `hostPID`, a privileged
`extractor` container, CAP_SYS_ADMIN, and `/run/crio/crio.sock`. Its liveness
probe is `crictl --timeout 10s info` every 30 s. Its `coordinator` scans
containers and runs fingerprint helpers such as `fpr_os` and
`fpr_native_exec`; upstream source confirms that it invokes `crictl` and
executes fingerprint binaries:

- [container.rs](https://github.com/openshift/insights-runtime-extractor/blob/main/extractor/src/insights_runtime_extractor/container.rs)
- [coordinator.rs](https://github.com/openshift/insights-runtime-extractor/blob/main/extractor/src/bin/coordinator.rs)
- [fingerprint.rs](https://github.com/openshift/insights-runtime-extractor/blob/main/extractor/src/insights_runtime_extractor/fingerprint.rs)

An earlier 10 s trace captured such a burst: direct-reclaim events from
`coordinator` (17), `crictl` (12), `fpr_os` (3), `fpr_native_exec` (3),
`grpc_health_pro` (4), and 5 short-lived/unknown tasks. This explains the
intermittent extra `crictl`/`fpr_*` activity; it is not needed to explain the
steady baseline, which is dominated by the catalog probes.

## Impact and interpretation

- The measured compaction time is about **1.0 s per 30 s (3.5% of one CPU)**
  for the probe processes, with individual attempts up to ~81 ms. This is
  real stall/churn, but not by itself a multi-hour slowdown.
- The larger issue is that node1 cannot satisfy high-order allocations at all:
  every direct compaction failed, and the high-order free pool was 4.5-4.6%
  of MemFree at the 14:54Z measurement. Any workload on this node that faults
  THP (including fresh short-lived processes) can pay the same cost.
- This is a **shared-node / probe-mechanism problem**, not evidence that
  GLM-5.3 needs THP, that its KV cache caused the reclaim, or that
  `compact_memory` would fix it. Compaction is already running and failing.
- It does not test the GLM-5.4 4 KiB shmem teardown hypothesis; node1 has no
  equivalent 1 TiB host KV tier.

## Recommended next steps (not applied)

1. **Reduce the probe pressure at its owner.** The catalog pod is
   operator-managed; change the owning OLM/catalog configuration rather than
   editing the pod. Reduce the combined liveness+readiness exec rate, or use a
   non-exec gRPC probe if the operator supports one. Account for the loss of
   health-check fidelity before changing periods.
2. **Isolate latency-sensitive model serving from probe-heavy co-tenants.**
   Node1 has 129 pods and ~82 days uptime; node2 has 25 pods and no direct
   reclaim. Moving GLM-5.3 or the noisy probe workloads would separate the
   effects.
3. **Evaluate THP policy on a maintenance node.** Node1 has
   `transparent_hugepage/enabled=[always]` and `defrag=[always]`. Testing
   `madvise` would stop non-opted-in exec probes from requesting THP, but this
   is a node-wide performance tradeoff and should not be changed on the live
   node without approval and a benchmark.
4. **Review Insights extractor cadence separately.** Its `crictl` liveness
   and container scans are platform behavior and a secondary source; do not
   disable them without the component owner.
5. **Re-measure after any change:** direct-reclaim trace by comm, 60 s
   `compact_stall`/`compact_fail` deltas, order-10/high-order share, and
   health-probe latency. Success means fewer probe-triggered compactions
   without breaking health detection.

## Method

- Enabled `vmscan/mm_vmscan_direct_reclaim_{begin,end}` and
  `compaction/mm_compaction_{begin,end}` in ftrace for 30 s, with vmstat
  snapshots before/after. `mm_compaction_begin` pairs with `end` by PID to
  estimate duration; `compact_stall` is the authoritative vmstat counter.
- Mapped `grpc_health_pro` to the catalog pod by its cgroup UID and the
  captured pod/probe inventory; only that node1 pod runs
  `grpc_health_probe`.
- Used `oc debug node/...` for tracing. The 480 s control watch used only
  `oc exec` into the existing node-exporter pod and read
  `/host/root/proc/vmstat`, avoiding debug-pod creation.

## Related

- [fragmentation-2026-12-27-1454z.md](fragmentation-2026-12-27-1454z.md) - the
  node1/node2 fragmentation and load comparison
- [../../glm-5.3-mi300x-vllm/fragmentation-2026-12-27.md](../../glm-5.3-mi300x-vllm/fragmentation-2026-12-27.md)
  - GLM-5.3-specific summary
