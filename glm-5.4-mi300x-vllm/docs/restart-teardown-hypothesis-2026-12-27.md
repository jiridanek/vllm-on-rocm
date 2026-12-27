# Restart-boundary fragmentation hypothesis: open, not measured (2026-12-27)

## Corrected scope

The hypothesis is about the **restart transition**, not steady-state serving:
the old pod relinquishes host memory and GPU state (the 1 TiB KV-offload tier,
eight workers, KFD queues); teardown work drains asynchronously; the new pod
opens `/dev/kfd` and `kfd_create_process` calls `__flush_workqueue`. The
proposed mechanism is that host-memory fragmentation / the 4 KiB-backed 1 TiB
mapping makes that relinquish/reacquire path slow enough to leave teardown
work in the queue and wedge the new pod's first `kfd_open`.

That is the relevant supposition. It is **not** that steady-state serving
shows high-order exhaustion.

## What is measured, and what is not

- Steady-state snapshots (12-26 22:42Z, 12-27 01:47-01:50Z, 12-27 12:20-12:22Z)
  measured host buddy free-lists while a pod was already running. They say the
  node was not high-order-starved **before** a restart. They do not sample the
  relinquish/reacquire window itself.
- At 12:20Z the pre-restart state had **32,032-32,036 order-10 blocks
  (125.1 GiB)** and **91.8-91.9% of MemFree** in blocks >= 2 MiB
  ([fragmentation-2026-12-27-12z.md](fragmentation-2026-12-27-12z.md)). That
  weakens a simple pre-existing order-10 shortage explanation, but it does
  not rule out page-level release/reacquire costs or order changes during the
  teardown.
- The earlier wedge captures do not include `memory-host.txt`, and no saved
  boundary-time `/proc/buddyinfo` or `/proc/pagetypeinfo` was found. The 12-26
  18:36Z and 19:16Z forensics directories have pod/thread captures but no
  memory-host file. So there is no direct fragmentation measurement at the
  critical transition.

## Partial boundary evidence from the P1 arm B wedge

Pod `glm-5-4-65bf6c89fb-zjx86` (generation 29) started 02:29:01Z and wedged
02:29:13-03:04:00Z (34m47s). At 02:59:44-02:59:59Z — about 30 minutes into the
wedge — the only node-memory fields captured were (`experiments/p1/results/armB-wedge-drain-sample.txt`):

| field | T0 02:59:44Z | T1 02:59:59Z |
|---|---:|---:|
| MemFree | 2,018,527,612 kB (1.879 TiB) | 2,018,600,636 kB (1.879 TiB) |
| PageTables | 33,880 kB (33.1 MiB) | 33,988 kB (33.2 MiB) |
| Unevictable | 243,600 kB | 243,600 kB |

At the same time the new `vllm` process was in D-state in
`flush_workqueue`, and three `kfd_process_wq` workers were in D-state doing
`amdgpu_vram_mgr_del` at 15-54% CPU; their PIDs turned over between samples
(`426295`, `438984`, `514107` -> `345645`). The `armB-wedge-node-forensics.txt`
capture at 02:59:34Z also shows a `vllm` D-state in `flush_workqueue`, KFD
procids empty and the older Dec 26 hung-task stack ending
`kfd_open -> kfd_create_process -> __flush_workqueue` (dmesg had not yet rotated
those lines).

This tells us that by 30 minutes most host memory and page tables had been
returned, while KFD teardown work was still running and the new pod was still
blocked. It does **not** tell us what the buddy order-10/order-9 free lists
were during the earlier minutes, or whether fragmentation delayed the release
or reacquisition. It is consistent with teardown work being the blocker, but
does not by itself falsify a fragmentation contribution.

## Next measurement: capture the boundary

Not run yet. This needs a planned pod restart (a KFD wedge is possible for
20-35+ minutes), so it was not triggered just to take the measurement. A
boundary run should:

1. **Baseline before the restart.** Re-use the current pre-restart snapshot
   plus one fresh `buddyinfo` / `meminfo` sample in the minute before the
   rollout.
2. **Start a node sampler before triggering the restart** and run it from
   before old-pod termination through new-pod Ready (every 5-10 s):
   - `date -u`, `/proc/buddyinfo`, `/proc/pagetypeinfo` (less often is fine),
     and from `/proc/meminfo`: MemFree, MemAvailable, Shmem, PageTables,
     AnonHugePages, ShmemHugePages, ShmemPmdMapped, Mlocked, Cached;
   - `compact_*`, `thp_fault_alloc`, `thp_fault_fallback`, `thp_*split*`,
     `pgmigrate_success` from `/proc/vmstat`;
   - `kfd_process_wq` worker count/PIDs/state/CPU (`amdgpu_vram_mgr_del`
     etc.), worker `evicted_ms`, and whether `vllm` threads are blocked in
     `flush_workqueue` / `kfd_open`;
   - timestamps for restart initiation, first new `vllm` PID, first GPU open,
     Ready, and end of any wedge. The existing
     `deploy/capture-hang-forensics.sh` writes `memory-host.txt` at a wedge
     but does not provide a continuous pre/post series.
3. **Compare phases:** old pod alive → old pod gone / memory freed → new pod
   blocked in `__flush_workqueue` → Ready. Record order-10, order-9,
   `>=2 MiB` share and `sub-2 MiB` free at each phase; do not rely on MemFree
   alone. The node-side `ps -eLo` / `wchan` trace is what ties those values
   to the KFD drain.
4. **Interpretation:** if at the wedge MemFree is high and the `>=2 MiB`
   share is still high or improved versus the pre-restart baseline, that is
   evidence against fragmentation driving the stall. If order-10 collapses
   while free pages rise (or compaction/fallback becomes non-zero), that
   supports a memory-side contribution. One episode cannot establish a
   correlation; repeat across the next planned restart if the answer is
   ambiguous.

Until that boundary series exists, treat the steady-state measurements as
"no pre-restart high-order shortage", not as "fragmentation ruled out". Keep
the shmem/THP lever parked and do not run `compact_memory` during a wedge.
