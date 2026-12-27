# Restart-teardown hypothesis: 4 KiB shmem backing, open (2026-12-27)

## What Carbon proposed

Carbon did **not** attribute the KFD boot stall to host free-memory
fragmentation. The argument is:

1. The 1 TiB host KV-offload tier is an anonymous shared mapping backed by
   **4 KiB shmem pages** (`ShmemHugePages: 0`, and every worker's 128 GiB
   `/dev/zero (deleted)` mapping has 4 KiB kernel/MMU page size). That is
   **policy, not buddy fragmentation**: `shmem_enabled=[never]`.
2. At restart the old pod relinquishes host memory and GPU state, `kfd_process_wq`
   drains teardown work, and the new pod opens `/dev/kfd`; `kfd_create_process`
   then waits in `__flush_workqueue`. With 4 KiB backing, KFD/AMDGPU must pin,
   track and tear down about **268.4 million 4 KiB pages** for 1 TiB instead of
   about 524,288 2 MiB compound pages.
3. That larger page count could make the GPU relinquish/reacquire path slow
   enough to produce the observed 7-35 minute boot stalls. The lever to test is
   therefore **`shmem_enabled` / shmem THP** (or another reduction in teardown
   work), not `compact_memory` or `drop_caches`.

The steady-state buddy measurements in
[fragmentation-2026-12-26.md](fragmentation-2026-12-26.md),
[fragmentation-2026-12-27.md](fragmentation-2026-12-27.md) and
[fragmentation-2026-12-27-12z.md](fragmentation-2026-12-27-12z.md) do not
disprove that. They only say host free memory was not high-order-starved
before a restart (98.5% -> 95.4% -> 91.8-91.9% of MemFree in blocks >= 2 MiB),
with `compact_*` and `thp_fault_fallback` still 0.

## Confirmed preconditions at 12:20Z

The measurements do confirm the inputs to Carbon's hypothesis:

| Fact | Value |
|---|---|
| `shmem_enabled` | `[never]` (same as 12-26) |
| `ShmemHugePages` / `ShmemPmdMapped` | 0 / 0 |
| Node `Shmem` | 1,084,704,984 kB (1,034.46 GiB) |
| Worker mappings | 8 x 128 GiB `rw-s /dev/zero (deleted)` = 1,024 GiB |
| Mapping page size | `KernelPageSize` and `MMUPageSize` 4 kB |
| Worker `VmPTE` / host `PageTables` | 283,196-288,252 kB each (2.18 GiB total) / 2.22 GiB |
| KFD `evicted_ms` at capture | 0 for all 8 workers |
| Host `MemFree` / blocks >= 2 MiB | 136.67-136.83 GiB / 125.58-125.63 GiB (91.8-91.9%) |

So the 4 KiB backing is real and confirmed. What is still open is whether
reducing that page count actually reduces teardown time or the KFD wall, and
whether the RHCOS kernel + AMDGPU `pin_user_pages` path handles compound
shmem pages correctly. Neither has been tested.

Two cautions about the causal step:

- `Mlocked` / `Unevictable` at 12:20Z were only about 0.24 GiB, not 1 TiB.
  That does not by itself disprove pinning (FOLL_PIN accounting differs), but
  our data do not show that the 1 TiB tier is actually pinned or registered for
  KFD; the earlier note said pinning was best-effort `cudaHostRegister` with
  success not proven. It is also not established whether `kfd_process_wq`
  must unpin those pages or whether ordinary process-exit page-table teardown
  removes them.
- At 30 minutes into the arm-B wedge, host `PageTables` had already fallen from
  2.2 GiB to ~33 MiB while the `kfd_process_wq` workers were still in
  `amdgpu_vram_mgr_del`. That suggests the remaining wedge tail at that sample
  was VRAM buffer/queue teardown, not host PTE release. Without samples from
  the first minutes we do not know when the page-table drop happened.

## Partial evidence from the P1 arm B wedge

Pod `glm-5-4-65bf6c89fb-zjx86` (generation 29) started 02:29:01Z and wedged
02:29:13-03:04:00Z (34m47s). At 02:59:44-02:59:59Z — about 30 minutes into the
wedge — the only node-memory fields captured were
(`experiments/p1/results/armB-wedge-drain-sample.txt`):

| field | T0 02:59:44Z | T1 02:59:59Z |
|---|---:|---:|
| MemFree | 2,018,527,612 kB (1.879 TiB) | 2,018,600,636 kB (1.879 TiB) |
| PageTables | 33,880 kB (33.1 MiB) | 33,988 kB (33.2 MiB) |
| Unevictable | 243,600 kB | 243,600 kB |

At the same time the new `vllm` process was in D-state in
`flush_workqueue`, and three `kfd_process_wq` workers were in D-state doing
`amdgpu_vram_mgr_del` at 15-54% CPU; their PIDs turned over between samples
(`426295`, `438984`, `514107` -> `345645`). The
`armB-wedge-node-forensics.txt` capture at 02:59:34Z also shows KFD procids
empty and a `vllm` D-state in `flush_workqueue` (the dmesg ring still had the
older Dec 26 hung-task stack ending `kfd_open -> kfd_create_process ->
__flush_workqueue`).

By 30 minutes most host memory and page tables had been returned, while KFD
teardown work was still running and the new pod was still blocked. That is
consistent with the teardown-work path, but it does not show whether the
earlier release was slowed by 4 KiB page count. No saved boundary-time
`/proc/buddyinfo` exists, and the 12-26 18:36Z/19:16Z forensics directories
also lack `memory-host.txt`.

## How to test it

The direct test is a **shmem-THP arm before a planned restart**, as outlined in
[todo/shmem-thp-offload.md](../todo/shmem-thp-offload.md). It was not run yet.
Before spending the restart on it, note that this needs a KFD-wedge window of
20-35+ minutes; the deployment is currently serving.

1. Record the pre-restart baseline (done at 12:20Z; re-sample shortly before
   the restart): `shmem_enabled`, `ShmemHugePages`, `PageTables`, worker
   `VmPTE`/`smaps`, KFD `evicted_ms`, buddyinfo.
2. On **node2 only**, set `shmem_enabled` to `within_size` first (fall back to
   `always` only if no THP is allocated). It is a sysfs value and does not
   persist across reboot; record the old value `never` for rollback. Check the
   accepted options in `/sys/kernel/mm/transparent_hugepage/shmem_enabled`.
3. Restart the deployment and run the boundary sampler: per 5-10 s from before
   old-pod termination through new-pod Ready record
   - `/proc/buddyinfo`, `/proc/pagetypeinfo` (less often), and `/proc/meminfo`
     MemFree, MemAvailable, Shmem, PageTables, AnonHugePages, ShmemHugePages,
     ShmemPmdMapped, Mlocked, Cached;
   - `compact_*`, `thp_fault_alloc`, `thp_fault_fallback`, `thp_*split*`,
     `pgmigrate_success`;
   - `kfd_process_wq` worker PIDs/state/CPU, worker `evicted_ms`, and `vllm`
     threads in `flush_workqueue` / `kfd_open`;
   - timestamps for restart start, first new `vllm` PID, Ready and any wedge.
4. **Confirm the intervention:** after the next boot, `ShmemHugePages` and
   `ShmemPmdMapped` should be >0, mappings should report 2 MiB page size, and
   `PageTables` / worker `VmPTE` should fall by roughly 512x for the tier.
   Check KFD `evicted_ms`, dmesg/journal, and run smoke/1M/prefill tests.
5. **Compare wedge duration** with the recorded episodes (6m51s-34m47s) and
   check the KFD/GTT pin path for compound-shmem problems. If 2 MiB shmem is
   not allocated or the pin path fails, revert `shmem_enabled` to `never`.
   This is a single-arm before/after comparison, not a controlled A/B.

A boundary-only `buddyinfo` series (without changing `shmem_enabled`) would
show whether the free lists change during relinquish/reacquire. It does not
test the 4 KiB page-count mechanism by itself. Do not run `compact_memory`
during a wedge; host fragmentation is not the current candidate.

## Status

No node or pod change was made. GLM-5.4 is still running. The next action is a
planned-restart shmem-THP arm, not another steady-state fragmentation sample.
