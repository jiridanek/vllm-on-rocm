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
but no local compaction attempt succeeds (`compact_success=0`,
`compact_fail` counts every attempt). That does **not** mean the overall THP
allocation failed; the NUMA retry path below can still satisfy it remotely.

This is not a GLM-5.3 effect: GLM-5.3 was idle and its workers are not the
processes entering direct reclaim. It is also not an artifact of the tracing
pods: the no-debug node-exporter watch still recorded **242 compaction
stalls/failures in 480 s** with 0 successes.

### Why all 32 compactions failed (and THP fallback stayed 0)

The aggregate "463 order-10 blocks" hides the important detail: **364 are in
DMA32**, which ordinary THP allocations do not use. More importantly, the two
NUMA Normal zones are asymmetric:

| zone / migrate type | node1 order-9 / order-10 | node2 order-9 / order-10 |
|---|---:|---:|
| Node 0 Normal / Movable | 317 / 97 | 20 / 14,469 |
| Node 0 Normal / Unmovable | 347 / 0 | 78 / 12 |
| Node 1 Normal / all types | **0 / 0** | 87 / 16,088 |
| DMA32 / Movable | 5 / 364 | 7 / 362 |

For Normal-zone THP, the useful Movable pool is therefore only **0.998 GiB on
node1**, all on NUMA node 0; node 1 has **zero** free order-9/order-10 blocks of
any migrate type. Node2 has **119.16 GiB** of Movable Normal-zone memory in
>= 2 MiB blocks, split across both NUMA nodes.

The trace closes the loop: **all 32 direct compaction attempts targeted
`zone_start=0x10080000` / `zone_end=0x20080000`**, the NUMA node 1 Normal
range (the same range used by `kcompactd1`). The probe allocations carry
`GFP_TRANSHUGE|__GFP_NORETRY|__GFP_THISNODE`. They are therefore trying to
compact the one zone that has no high-order free blocks at all, and all 32
fail. This is direct evidence for NUMA-local high-order exhaustion; direct
reclaim alone does **not** prove that the zone is below its low watermark.

The upstream 5.14
[`alloc_pages_vma`](https://github.com/torvalds/linux/blob/v5.14/mm/mempolicy.c#L2166-L2200)
implementation explains why `compact_fail=32` coexists with
`thp_fault_alloc=36` and `thp_fault_fallback=0`:

1. It first tries the local/preferred node with
   `gfp | __GFP_THISNODE | __GFP_NORETRY`.
2. If that fails and the allocation has `__GFP_DIRECT_RECLAIM`, it retries
   **without `__GFP_THISNODE`**, allowing remote-node memory with reclaim and
   compaction.

So the local compaction fails on node 1, but the retry can obtain a 2 MiB THP
from node 0's remaining 0.998 GiB Movable pool. The fault is then counted as a
successful THP allocation, not a fallback to 4 KiB pages. `compact_success`
counts the local compaction result; it is not the final THP allocation result.
This also means the probes can pay the local-compaction stall **and** run with
remote-NUMA memory afterwards.

Node1's NUMA node 1 still has at least ~26 GiB of low-order free memory, so
"out of memory" is not the explanation either. The fraction of pageblocks typed
Unmovable is similar on both nodes (node1 ~5.6-6.2%, node2 ~5.25%), so the
simple pageblock-type ratio does not explain the difference. The remaining
question is whether unmovable allocations fell back into Movable pageblocks or
pinned 4 KiB pages are blocking coalescing; that needs per-zone watermarks and
slab/page-table counters, not more aggregate buddyinfo.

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
  real stall/churn, but not by itself a multi-hour slowdown. The 0 THP
  fallbacks mean the probes usually still get a THP (possibly remote), not
  that the failed compactions were harmless.
- The larger issue is that node1 cannot satisfy high-order allocations at all:
  every direct compaction failed, and the high-order free pool was 4.5-4.6%
  of MemFree at the 14:54Z measurement. Any workload on this node that faults
  THP (including fresh short-lived processes) can pay the same cost.
- This is a **shared-node / probe-mechanism problem**, not evidence that
  GLM-5.3 needs THP, that its KV cache caused the reclaim, or that
  `compact_memory` would fix it. Compaction is already running and failing.
- It does not test the GLM-5.4 4 KiB shmem teardown hypothesis; node1 has no
  equivalent 1 TiB host KV tier.

## Review of the proposed mitigations

### Go THP behavior: the old MADV_HUGEPAGE caveat is version-dependent

The claim that current Go always sets `MADV_HUGEPAGE` on heap arenas is **not
true for Go 1.22+**. Go's current `sysMapOS` maps heap arenas with plain
anonymous `mmap`; it only calls `MADV_NOHUGEPAGE` when
`GODEBUG=disablethp=1` is set. The remaining `sysHugePage` calls are for
runtime metadata, not the heap. The change is in
[9f9bb2688038](https://github.com/golang/go/commit/9f9bb2688038)
("runtime: avoid MADV_HUGEPAGE for heap memory", 2023-08-22), with the
`disablethp` GODEBUG added in
[c915215af658](https://github.com/golang/go/commit/c915215af658)
(2023-12-05), both before Go 1.22.
[Issue 61718](https://github.com/golang/go/issues/61718), which motivated the
warning, describes the older behavior and the later fix.

Consequences for a maintenance test:

- With Go 1.22+ probe binaries, `enabled=madvise` should keep the heap out of
  THP; `defrag=madvise` only enters direct reclaim for regions explicitly
  marked `MADV_HUGEPAGE`. Do not assume `enabled=madvise` is ineffective based
  on the older Go behavior.
- `defrag=defer` is still the stronger, runtime-independent way to avoid
  synchronous compaction for explicitly advised regions (including Go
  metadata). It is also the setting recommended by the
  [Go GC guide](https://go.dev/doc/gc-guide#Linux_transparent_huge_pages)
  alongside `defer+madvise`.
- The probe binaries are Go 1.23.10 (`grpc_health_probe`) and Go 1.24.13
  (`crictl`), and sampled long-running Go processes had no `hg` VMA flag, so
  `enabled=madvise` should exclude the Go heap. Verify this on the maintenance
  node before relying on it. `coordinator` is Rust, not Go; `fpr_*` helpers
  and `crictl` are Go.

The [kernel THP documentation](https://www.kernel.org/doc/html/next/admin-guide/mm/transhuge.html)
defines the modes: `madvise` enters direct reclaim only for
`MADV_HUGEPAGE` regions, while `defer` wakes kswapd/kcompactd and falls back
without synchronous compaction.

### OpenShift-specific mechanisms

- **Catalog pod placement is a valid reconciler-safe knob for this cluster.**
  OLM release-4.21's
  [reconciler.go](https://github.com/openshift/operator-framework-olm/blob/release-4.21/staging/operator-lifecycle-manager/pkg/controller/registry/reconciler/reconciler.go)
  hardcodes `grpc_health_probe` exec probes, and its `GrpcPodConfig` supports
  `nodeSelector`, `tolerations` and `affinity` (see
  [catalogsource_types.go](https://github.com/openshift/operator-framework-olm/blob/release-4.21/staging/api/pkg/operators/v1alpha1/catalogsource_types.go)).
  Moving the catalog source's pod off GPU nodes via those fields avoids the
  probe cost without editing the pod. If a higher-level RHOAI controller
  overwrites those fields, a GPU-node taint with only GPU-workload tolerations
  is the fallback.
- **The Insights switch is the right key.** Upstream Insights Operator reads
  `dataReporting.disableRuntimeExtractor` from `config.yaml` in the
  `openshift-insights/insights-config` ConfigMap; the current controller
  deletes the runtime-extractor resources when it is true
  ([runtimeextractor controller](https://github.com/openshift/insights-operator/blob/master/pkg/controller/runtimeextractor/controller.go)).
  Verify the behavior on this OCP version before changing it; do not assume
  `GatheringDisabled=True` alone removes the DaemonSet.
- These are operational changes with health-monitoring/visibility tradeoffs;
  none were applied during this investigation.

## Live follow-up: watermarks, slab and probe Go versions

With cluster access restored, I collected `/proc/zoneinfo`, per-node
`vmstat`, `/proc/slabinfo` and the probe binaries. These checks narrow the
remaining question.

### Watermark pressure is ruled out

| zone | free | high watermark |
|---|---:|---:|
| node1 node0 Normal | 32.2 GiB | 2.16 GiB |
| node1 node1 Normal | 34.0 GiB | 5.38 GiB |
| node2 node0 Normal | 64.2 GiB | 2.15 GiB |
| node2 node1 Normal | 69.2 GiB | 2.16 GiB |

Free pages are far above `high` on both nodes. The direct reclaim is
fragmentation/high-order-allocation driven, not a low-free-watermark event.
The larger `min`/`high` on node1 node1 Normal (3.32/5.38 GiB) still does not
explain the failures because free memory is ~6x `high`.

### Slab caches are the standout difference

Per-node totals:

| counter | node1 | node2 |
|---|---:|---:|
| `SReclaimable` | **98.2 GiB** | 6.7 GiB |
| `SUnreclaim` | **27.6 GiB** | 8.1 GiB |

Top `/proc/slabinfo` caches by allocated bytes:

| cache | node1 | node2 |
|---|---:|---:|
| `inode_cache` | **51.49 GB** | 0.39 GB |
| `dentry` | **35.20 GB** | 0.59 GB |
| `kernfs_node_cache` | **10.93 GB** | 0.096 GB |
| `radix_tree_node` | **10.81 GB** | 4.34 GB |
| `lsm_inode_cache` | **6.19 GB** | 0.148 GB |
| `xfs_inode` | 4.22 GB | 1.25 GB |

Node1 has 76.6M `inode_cache` objects, 183.3M `dentry` objects and 85.4M
`kernfs_node_cache` objects, versus 0.58M, 3.07M and 0.75M on node2. This is
consistent with a long-lived, 129-pod container host and repeated container
filesystem/runtime scanning. It also gives a plausible mechanism for
compaction failure: unreclaimable and reclaimable slab objects are scattered
through 2 MiB pageblocks, so compaction cannot coalesce them even though total
free memory is ample. The slab totals do not prove which pageblocks are
poisoned, but they are the first measured difference large enough to explain
the asymmetry.

### Probe Go versions and the THP knob

The probe binaries are newer than the Go version that motivated the
`MADV_HUGEPAGE` warning:

- `/usr/bin/grpc_health_probe`: **Go 1.23.10** (Red Hat build)
- `/usr/bin/crictl`: **Go 1.24.13** (Red Hat build)

Both are after the Go 1.22 change that removed `MADV_HUGEPAGE` from heap
arenas. Sampled long-running Go processes on node1 (`kube-rbac-proxy`,
`exporter`, `opm`, `node_exporter`) had no `hg` VMA flag in `smaps`, which is
consistent with that behavior. Therefore `enabled=madvise` should exclude the
Go heap on these binaries; `defrag=defer` remains the stronger option for
explicitly advised metadata and any older binaries.

The `coordinator` binary is Rust, not Go; `fpr_*` helpers and `crictl` are
Go.

## Recommended next steps (not applied)

1. **Move the catalog pod off GPU nodes through its owner.** OLM release-4.21
   hardcodes the `grpc_health_probe` exec template and has no probe override;
   use `CatalogSource.spec.grpcPodConfig.nodeSelector`,
   `affinity` or `tolerations` rather than editing the pod. If the RHOAI
   controller overwrites those fields, use a GPU-node taint with tolerations
   only on GPU workloads/essential DaemonSets.
2. **Isolate latency-sensitive model serving from probe-heavy co-tenants.**
   Node1 has 129 pods and ~82 days uptime; node2 has 25 pods and no direct
   reclaim. Moving GLM-5.3 or the noisy probe workloads would separate the
   effects.
3. **Evaluate THP policy on a maintenance node, with the Go version in
   mind.** Node1 has `transparent_hugepage/enabled=[always]` and
   `defrag=[always]`. For Go 1.22+ probe binaries, `enabled=madvise` should
   exclude the heap; `defrag=defer` additionally avoids synchronous compaction
   for explicitly advised regions such as Go metadata. Verify the probe Go
   versions and VMA `VmFlags` first, then benchmark; this is a node-wide
   tradeoff and should not be changed on the live node without approval.
4. **Review Insights extractor configuration separately.** Its `crictl`
   liveness and container scans are platform behavior and a secondary source.
   Upstream reads `dataReporting.disableRuntimeExtractor` from
   `openshift-insights/insights-config` and deletes the resources when true;
   verify the OCP-version behavior before changing it. Do not assume
   `GatheringDisabled=True` removes the DaemonSet.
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
