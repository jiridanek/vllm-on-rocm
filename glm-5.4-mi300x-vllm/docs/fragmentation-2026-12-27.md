# Memory fragmentation re-check: node2 after 3h20m of GLM-5.4 serving (2026-12-27)

> **Scope:** a steady-state snapshot while the pod was serving. It does not
> test Carbon's 4 KiB shmem restart-teardown hypothesis; see
> [restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md).

> Follow-up 12:20-12:21Z after the P1 rollouts (generation 29, 9h51m serving):
> order-10 free blocks fell further to 32,032-32,036 (125.1 GiB), 91.8-91.9%
> of MemFree in >= 2 MiB; `compact_*` and `thp_fault_fallback` still 0. See
> [fragmentation-2026-12-27-12z.md](fragmentation-2026-12-27-12z.md).

> Follow-up 14:54-14:58Z (both nodes): node2 30,920-30,933 order-10 blocks
> (89.2-89.3% in >= 2 MiB); node1 (GLM-5.3) 463 order-10 blocks (4.5-4.6%)
> with active failing compaction but no THP fallback/KFD delta. Load estimates
> included: [fragmentation-2026-12-27-1454z.md](fragmentation-2026-12-27-1454z.md).

Read-only repeat of the 2026-12-26 measurements on `sndgpuasw-mi300x-2` at
01:47-01:50 UTC. Same pod `glm-5-4-5b9797f9db-thr97` (Ready, 0 restarts,
Deployment generation 27), node up 7h20m, kernel
5.14.0-570.132.1.el9_6.x86_64. Eight `/proc/buddyinfo` samples 15 s apart
(01:48:41-01:50:26Z) plus `/proc/pagetypeinfo`, `/proc/meminfo`, `/proc/vmstat`,
the THP knobs, IOMMU state, dmesg and KFD counters on the node; worker
`smaps_rollup`/maps from inside the pod. Nothing was changed or restarted.

Baseline: [fragmentation-2026-12-26.md](fragmentation-2026-12-26.md)
(22:42-22:46Z, same pod).

## Verdict

**Still not fragmented, but the free-block mix has drifted since the baseline.**
Order-10 free blocks are 35,300 at 01:47:03Z (35,307-35,326 across the 8
samples) vs 36,954 at 22:42Z: about **-1,630 blocks / -6.4 GiB**. Free memory
in blocks >= 2 MiB is 138.2-138.3 GiB = **95.3-95.4% of MemFree** vs 98.5%
before (138.1 GiB / 95.7% in the first 01:47:03Z snapshot). Total MemFree only
fell 1.9 GiB (146.8 -> 144.9 GiB), so the difference is small-order free
growing from ~2.2 to ~6.7 GiB. The sub-2 MiB counts churn by hundreds of MiB
between 15 s samples; the order-10 pool does not (35,307-35,326).

No compaction has ever run (`compact_stall/success/fail/daemon_*` all 0),
`thp_fault_fallback` is still 0, and ~138 GiB of 2-4 MiB blocks remain. The
earlier conclusion stands: the KV-offload tier is 4 KiB-backed by policy
(`shmem_enabled=[never]`), not because of fragmentation; `compact_memory`,
`drop_caches` and THP changes are still not indicated.

## Numbers: 2026-12-26 baseline vs 2026-12-27 re-check

| metric | 2026-12-26 22:42Z | 2026-12-27 01:47-01:50Z |
| --- | --- | --- |
| kernel | 5.14.0-570.132.1.el9_6.x86_64 | same |
| MemTotal | 2,113,246,372 kB (2,015.4 GiB) | same |
| MemFree | 153,959,260 kB (146.8 GiB) | 151,324,464-152,044,304 kB (144.3-145.0 GiB) |
| MemAvailable | 898,245,736 kB (856.6 GiB) | 895,972,016-896,694,096 kB (854.5-855.2 GiB) |
| Cached (includes Shmem) | 1,834,861,600 kB | 1,835,621,796-1,835,622,764 kB |
| Shmem | 1,085,095,648 kB (1.011 TiB) | 1,085,639,056-1,085,639,768 kB (1.011 TiB; +531 MiB) |
| ShmemHugePages / ShmemPmdMapped | 0 / 0 | 0 / 0 |
| AnonHugePages | 17,577,984 kB (16.8 GiB) | 23,812,096-23,816,192 kB (22.7 GiB) |
| HugePages_Total | 0 | 0 |
| PageTables | 2,329,348 kB (2.22 GiB) | 2,333,508-2,365,972 kB (2.23-2.26 GiB) |
| VmPTE per worker | 288,376 kB | 283,816-288,880 kB |
| RssShmem per worker | 135,700,324 kB (129.4 GiB) | 135,713,964-135,824,256 kB (129.43-129.53 GiB) |
| Rss per worker | 145,055,836 kB (138.3 GiB) | 142,832,112-145,442,156 kB (136.2-138.7 GiB) |

Ranges are across the 01:47-01:50Z captures. Workers are two groups:
PIDs 587/589/590/592 have VmPTE ~288.9 MB and Rss ~145.4 GB, PIDs
596/597/598/599 have VmPTE ~283.8 MB and Rss ~142.8 GB. The baseline quoted
only one worker (288,376 kB / 145,055,836 kB, matching the first group), so
the two-group split cannot be compared with 12-26.

Buddyinfo, first snapshot 01:47:03Z (order 9 = 2 MiB, order 10 = 4 MiB):

| zone | order 9 | order 10 | order 0 |
| --- | ---: | ---: | ---: |
| Node 0 Normal | 44 | 16,003 | 37,772 |
| Node 1 Normal | 55 | 18,933 | 16,923 |
| Node 0 DMA32 | 7 | 362 | 8 |
| Node 0 DMA | 1 | 2 | 0 |

- That snapshot: order-10 total 35,300 = 137.9 GiB, order-9 107 = 0.21 GiB,
  **138.1 GiB = 95.7%** of MemFree in blocks >= 2 MiB.
- Across all 8 samples: order-10 total **35,307-35,326** (137.9-138.0 GiB),
  order-9 total 118-141, >= 2 MiB = 138.2-138.3 GiB = **95.3-95.4%** of
  MemFree (144.9-145.0 GiB).
- Order-0 is the noisy part: per sample Node 0 Normal ranged 42,726-73,999
  and Node 1 Normal 71,712-95,392 (the 01:47:03Z snapshot happened to catch
  37,772 and 16,923). Do not read a trend from one snapshot.
- Baseline comparison: 22:42Z had 36,954 order-10 = 144.4 GiB plus 151 order-9
  = 0.3 GiB -> 144.65 GiB = 98.5% of 146.8 GiB MemFree. So the >= 2 MiB pool
  shrank ~6.4 GiB while sub-2 MiB free grew ~2.2 -> ~6.7 GiB.
- `/proc/pagetypeinfo` (01:48:10Z): order-10 free blocks are nearly all
  `Movable` (Node 0: 15,950 Movable / 50 Unmovable; Node 1: 18,927 / 12);
  page-block order is 9 (2 MiB). Sub-2 MiB free is mostly `Unmovable` order
  0-3 plus `Movable` order 0-2.

vmstat:

- compaction: `compact_stall`, `compact_success`, `compact_fail`,
  `compact_daemon_wake`, `compact_migrate_scanned`, `compact_free_scanned`,
  `compact_isolated` = 0 (unchanged).
- `pgmigrate_success` 12 (unchanged), `pgmigrate_fail` 0.
- `thp_fault_alloc` 113,648 -> 136,828-137,039; `thp_fault_fallback` still 0.
- `thp_collapse_alloc` 4,786; `thp_split_page` 3,552; `thp_split_pmd`
  25,198 -> 25,225; `thp_deferred_split_page` 9,773. Split/collapse counters
  were not recorded on 12-26, so there is no delta to quote.

THP / VM policy knobs (unchanged): `enabled=[always] madvise never`;
`defrag=[always] ...`; `shmem_enabled=always within_size advise [never] deny
force`; `use_zero_page=1`; khugepaged pages_to_scan 4096,
scan_sleep_millisecs 10000, max_ptes_none 511, max_ptes_swap 64;
`extfrag_threshold` 500; `compaction_proactiveness` 20; swap 0;
HugePages_Total 0.

IOMMU / KFD / dmesg:

- cmdline has no `iommu=pt`; `/sys/kernel/iommu_groups` and `/sys/class/iommu`
  are empty (same as before).
- KFD `evicted_ms` = 0 for all eight worker PIDs (187034 187036 187037 187039
  187043 187044 187045 187046); `/sys/class/kfd/kfd/proc` lists exactly those 8.
- No kfd / hung_task / oom / compact line after the 20:46:02Z Dec 26 entries
  (20 matching hung-task lines total). No new wedge since the baseline.

Per-worker KV-offload mapping:

- Each of the 8 workers has exactly one 128 GiB `rw-s` mapping
  (`8 x 128 GiB = 1024 GiB`), reported as `/dev/zero (deleted)`.
  `KernelPageSize` and `MMUPageSize` are 4 kB, `Rss` = `Pss` = 134,217,728 kB
  (128 GiB), `AnonHugePages` 0, `ShmemPmdMapped` 0 - still 4 KiB-backed.
- Unlike the 12-26 note, no map line contains the string `vllm_offload`
  today (`grep -c vllm_offload /proc/<pid>/maps` = 0 on all 8). The 128 GiB
  region described on 12-26 is still present with the same size and 4 KiB
  page size; do not rely on the name.

## Commands used (read-only)

    oc debug node/sndgpuasw-mi300x-2 -- chroot /host sh -c 'cat /proc/buddyinfo; cat /proc/meminfo; grep -E "^(compact_|thp_|pgmigrate)" /proc/vmstat; cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag,shmem_enabled}; ls /sys/kernel/iommu_groups; cat /proc/pagetypeinfo'

    # KFD evicted_ms, node side
    for p in $(pgrep -f "VLLM::Worker"); do s=0; for f in /sys/class/kfd/kfd/proc/$p/stats_*/evicted_ms; do s=$((s+$(cat $f))); done; echo $p $s; done

    oc exec -n jdanek glm-5-4-5b9797f9db-thr97 -c vllm -- sh -c 'grep -E "^(VmPTE|RssShmem|VmRSS):" /proc/<worker>/status; grep -E "^(Rss|AnonHugePages|ShmemPmdMapped):" /proc/<worker>/smaps_rollup'
