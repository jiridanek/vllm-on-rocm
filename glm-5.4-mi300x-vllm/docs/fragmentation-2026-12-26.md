# Memory fragmentation and the KFD boot wedge: node2 measurements (2026-12-26)

> **Scope correction (2026-12-27):** these are steady-state snapshots.
> Carbon's separate 4 KiB shmem teardown hypothesis (GPU relinquish/reacquire
> on restart) is not tested here; see
> [restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md).

> Follow-up re-check 2026-12-27 01:47-01:50Z (after 3h20m serving, same pod):
> [fragmentation-2026-12-27.md](fragmentation-2026-12-27.md) - order-10 free
> blocks down 6.4 GiB to ~35.3k, 95.4% of MemFree in >= 2 MiB (was 98.5%),
> compaction counters still 0. Still not fragmented.

Read-only measurements on `sndgpuasw-mi300x-2` at 22:42-22:46 UTC, with
`glm-5-4-5b9797f9db-thr97` serving after the post-rebuild warmup (the node had
also carried the earlier load review on the previous pod). The question: does
host-memory fragmentation explain the KFD workqueue wedge (`kfd_open ->
kfd_create_process -> __flush_workqueue`), and would `compact_memory`, fewer
KV-offload GiB, `iommu=pt` or THP help?

## Verdict

**Not supported as a steady-state explanation; the separate 4 KiB shmem
restart-teardown hypothesis was not tested.** The buddy allocator is healthy
(98.5% of MemFree is in free blocks >= 2 MiB), no compaction has run, and the 1 TiB
KV-offload mapping is 4 KiB-backed **by policy**, not because of
fragmentation: `transparent_hugepage/shmem_enabled` is `[never]` while anon
THP is `[always]`. Neither `iommu=pt` nor a translated DMA domain is in play
(no iommu groups exist). `compact_memory` cannot merge a live shmem mapping
and there is no high-order shortage to fix.

## Numbers

| metric | value |
| --- | --- |
| kernel | 5.14.0-570.132.1.el9_6.x86_64 |
| MemTotal | 2,113,246,372 kB = 2,015.6 GiB |
| MemFree | 153,959,260 kB = 146.8 GiB |
| MemAvailable | 898,245,736 kB = 856.6 GiB |
| Cached (includes Shmem) | 1,834,861,600 kB = 1.71 TiB |
| Shmem | 1,085,095,648 kB = 1.011 TiB |
| ShmemHugePages | 0 kB |
| ShmemPmdMapped | 0 kB |
| AnonHugePages | 17,577,984 kB = 16.8 GiB |
| HugePages_Total | 0 (no static hugepages) |
| PageTables | 2,329,348 kB = 2.22 GiB |
| VmPTE (one worker) | 288,376 kB (~282 MiB; 8 workers ~2.2 GiB) |
| RssShmem (one worker) | 135,700,324 kB = 129.4 GiB |
| RSS (one worker) | 145,055,836 kB = 138.3 GiB |

Buddyinfo, blocks by order (order 9 = 2 MiB, order 10 = 4 MiB):

| zone | order 9 | order 10 | order 0 |
| --- | ---: | ---: | ---: |
| Node 0 Normal | 96 | 16,975 | 72,049 |
| Node 1 Normal | 47 | 19,615 | 51,222 |
| Node 0 DMA32 | 7 | 362 | 8 |
| Node 0 DMA | 1 | 2 | 0 |

- **36,954 order-10 blocks = 144.4 GiB** plus 151 order-9 blocks (0.3 GiB):
  **98.5% of the 146.8 GiB MemFree is free in blocks >= 2 MiB.**
- `/proc/vmstat`: `compact_stall=0`, `compact_success=0`, `compact_daemon_wake=0`;
  `pgmigrate_success=12`; `thp_fault_alloc=113648`, `thp_fault_fallback=0`.
- THP knobs: `enabled = [always] madvise never`; `defrag = [always] ...`;
  **`shmem_enabled = always within_size advise [never] deny force`**;
  khugepaged: pages_to_scan 4096, scan_sleep_millisecs 10000, max_ptes_none 511.
- `extfrag_threshold=500`, `compaction_proactiveness=20`, swap 0.
- KFD `evicted_ms`: **0** for all 8 worker PIDs on all 8 devices (post-load).
  dmesg still carries the 20:41->21:04 hung-task replay (vllm blocked in
  `kfd_create_process`).
- `/proc/cmdline`: no `iommu=pt`; dmesg says `iommu: Default domain type:
  Translated`. But `/sys/kernel/iommu_groups` is empty, `/sys/class/iommu` is
  empty, and the GPU PCI device has no `iommu_group` link -> no device is in a
  translated DMA domain. The `iommu=pt` lever does not apply here.

## What the mapping really is

The 1 TiB tier is one shared `SharedOffloadRegion` (PR #50094, in this image
0.34.1rc1.dev316), not per-rank private pinned torch tensors. In maps: one
`rw-s` mapping of 128 GiB per worker (8 x 128 GiB = 1024 GiB), plus
`RssShmem 129.4 GiB` per worker. Pinning is a best-effort `cudaHostRegister`
(no failure line in the log; success not proven).

The 4 KiB cost is already there: `ShmemHugePages=0`, `ShmemPmdMapped=0`.
1.011 TiB / 4 KiB = ~271M pages -> 271M x 8 B = **2.17 GB of PTEs**, matching
the measured `PageTables` 2.22 GiB and 8 x VmPTE 2.2 GiB. THP `enabled=always`
only governs anonymous memory; `shmem_enabled=[never]` keeps the KV tier on
4 KiB pages. Changing `transparent_hugepage=always` (already the value) cannot
change it; the knob is `shmem_enabled`, and vLLM's `SharedOffloadRegion` does
not call `MADV_HUGEPAGE` (grep of `shared_offload_region.py`). Note the AMD
kernel team recommends THP=never on MI300 because of khugepaged/SVM deadlocks
(GPU-2619) - the opposite direction, and untested here.

## Re-read of the proposed mitigations

| proposal | assessment |
| --- | --- |
| order 9/10 near 0 => fragmentation | measured: order 10 = 36,954 blocks (144.4 GiB); not fragmented |
| 4 KiB backing => 512x more pages to walk | the page count is right, but it is the current state from `shmem_enabled=never`; it cannot explain the creep between episodes |
| `iommu=pt` missing multiplies the unmaps | cmdline lacks it, but no iommu group exists -> no translation is active |
| `compact_memory` bounce between rollouts | compaction cannot collapse a live shmem mapping; no high-order shortage to fix; do not write it during a wedge |
| drop_caches + compact | would only re-read the 705 GiB weights; not indicated by the buddy state |
| `--kv-offloading-size 768` | would shrink the mapping 25% (measured scaling ~2.84M tokens at 1024 GiB -> ~2.1M at 768); page size unchanged; untested |
| THP=always via MachineConfig | anon THP is already always; shmem THP is never; conflicts with AMD kernel-team guidance |
| static 1 GiB hugepages | `HugePages_Total=0`; requires app changes; no |

## What would discriminate

- Correlate wedge duration with page count: one arm at `shmem_enabled=always`
  (if safe) or at `--kv-offloading-size 768`; not done.
- A scale-to-0 drain between rollouts (wait until KFD teardown releases the
  memory before a new pod opens `/dev/kfd`) is still plausible for avoiding the
  overlap; it is not a compaction fix and has not been tested.
- The forensics capture now records `buddyinfo`, `shmem_enabled`, the THP
  counters and `vmstat` compaction lines into `memory-host.txt`, so a future
  wedge has this context automatically.

## Commands used (read-only)

    oc debug node/sndgpuasw-mi300x-2 -- chroot /host sh -c 'cat /proc/cmdline; cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag,shmem_enabled}; cat /proc/buddyinfo; cat /proc/meminfo; grep -E "^(compact_|thp_|pgmigrate)" /proc/vmstat; ls /sys/kernel/iommu_groups'

    oc exec -n jdanek glm-5-4-5b9797f9db-thr97 -c vllm -- sh -c 'grep -E "^(Rss|RssShmem|VmPTE|AnonHugePages|ShmemPmdMapped)" /proc/<worker>/smaps_rollup; grep vllm_offload /proc/<worker>/maps'

    # KFD evicted_ms, node side
    for p in $(pgrep -f "VLLM::Worker"); do s=0; for f in /sys/class/kfd/kfd/proc/$p/stats_*/evicted_ms; do s=$((s+$(cat $f))); done; echo $p $s; done
