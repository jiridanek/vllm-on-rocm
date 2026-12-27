# Memory fragmentation re-check: node2 after P1 rollouts (2026-12-27 12:20Z)

> Follow-up 14:54-14:58Z (both nodes): node2 30,920-30,933 order-10 blocks
> (89.2-89.3% in >= 2 MiB); node1 (GLM-5.3) 463 order-10 blocks (4.5-4.6%)
> with active failing compaction but no THP fallback/KFD delta. Load estimates
> included: [fragmentation-2026-12-27-1454z.md](fragmentation-2026-12-27-1454z.md).

Read-only repeat on `sndgpuasw-mi300x-2` at **12:20:12-12:21:57Z** (metadata
capture 12:19:55Z). Eight `/proc/buddyinfo` samples 15 s apart, plus
`/proc/pagetypeinfo`, `/proc/meminfo`, `/proc/vmstat`, THP knobs, IOMMU state,
KFD counters, dmesg/journal and per-worker `smaps` from the current pod. Nothing
was changed or restarted.

Current pod: `glm-5-4-65bf6c89fb-zjx86`, Deployment generation 29, started
2026-12-27T02:29:01Z (**9h51m** serving at capture), 1/1 Ready, 0 restarts.
Node uptime 64,394 s (~17h54m); kernel `5.14.0-570.132.1.el9_6.x86_64`.
The 01:47-01:50Z measurement was on the previous pod (generation 27, `thr97`);
two P1 rollouts happened between these checks (gen27 -> gen28 -> gen29). The
change since 01:47 therefore includes pod replacement as well as 9h51m of
serving on the current pod; it is not pure same-pod aging.

Baselines: [fragmentation-2026-12-26.md](fragmentation-2026-12-26.md) and
[fragmentation-2026-12-27.md](fragmentation-2026-12-27.md).

**Scope:** this is a steady-state buddy snapshot before the next restart. It
does not test Carbon's restart-teardown hypothesis: the 1 TiB tier is 4 KiB
shmem-backed by policy, so KFD may have to pin/tear down ~268M pages instead
of ~524k 2 MiB pages while the GPU is relinquished and reacquired. See
[restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md).

## Verdict

**The high-order pool has eroded further, but the node is not yet out of
contiguous memory.** Order-10 free blocks are **32,032-32,036** (125.1 GiB),
down 3,271-3,294 blocks / **12.8 GiB** from the 01:47 range and 4,918 blocks /
**19.2 GiB** from the 12-26 baseline. Blocks >= 2 MiB now hold
**125.58-125.63 GiB = 91.8-91.9% of MemFree**, versus 95.3-95.4% at 01:47 and
98.5% on 12-26. Sub-2 MiB free grew to **11.04-11.23 GiB** (from ~6.7 GiB; 2.2
GiB on 12-26).

This is still not an allocation-failure state: 32k order-10 blocks remain,
`compact_*` counters are all **0**, `thp_fault_fallback` is **0**, and
MemAvailable is **855.93-856.09 GiB**. The THP allocation/split counters show
heavy churn, and AnonHugePages and Cached grew, so the high-order drop is
consistent with consumption/THP activity rather than external fragmentation.
The direction is now consistent enough to keep on a watch list: the share of
free memory in >= 2 MiB blocks has fallen 98.5% -> 95.4% -> **91.9%** across
the three checks. Do not run `compact_memory`, `drop_caches` or change
`shmem_enabled` for this result; continue periodic re-checks.

## Numbers: three checks

Ranges are across the eight samples unless noted.

| metric | 2026-12-26 22:42Z | 2026-12-27 01:47-01:50Z | 2026-12-27 12:20-12:22Z | change since 01:47 |
|---|---:|---:|---:|---:|
| kernel | 5.14.0-570.132.1.el9_6.x86_64 | same | 5.14.0-570.132.1.el9_6.x86_64 | same |
| MemTotal | 2,113,246,372 kB (2,015.4 GiB) | same | 2,113,246,372 kB (2,015.35 GiB) | same |
| MemFree | 153,959,260 kB (146.8 GiB) | 144.3-145.0 GiB | **136.67-136.83 GiB** | -7.5 to -8.3 GiB |
| MemAvailable | 898,245,736 kB (856.6 GiB) | 854.5-855.2 GiB | **855.93-856.09 GiB** | +0.7 to +1.6 GiB |
| Cached (includes Shmem) | 1,834,861,600 kB | 1,835,621,796-1,835,622,764 kB | 1,842,643,728-1,842,644,356 kB | ~+6.7 GiB |
| Shmem | 1,085,095,648 kB (1.011 TiB) | 1,085,639,056-1,085,639,768 kB | **1,084,704,984 kB (1,034.46 GiB)** | -0.89 GiB |
| ShmemHugePages / ShmemPmdMapped | 0 / 0 | 0 / 0 | **0 / 0** | same |
| AnonHugePages | 17,577,984 kB (16.8 GiB) | 23,812,096-23,816,192 kB (22.7 GiB) | **29,839,360-29,865,984 kB (28.46-28.48 GiB)** | +5.76 GiB |
| HugePages_Total | 0 | 0 | **0** | same |
| PageTables | 2,329,348 kB (2.22 GiB) | 2.23-2.26 GiB | **2,327,416-2,327,932 kB (2.22 GiB)** | -0.02 GiB |
| order-10 free blocks (4 MiB) | 36,954 | 35,307-35,326 | **32,032-32,036** | -3,271 to -3,294 blocks (-12.8 GiB) |
| order-9 free blocks (2 MiB) | 151 | 118-141 | **228-253** | +87 to +135 blocks |
| free in blocks >= 2 MiB | 144.65 GiB (98.5%) | 138.2-138.3 GiB (95.3-95.4%) | **125.58-125.63 GiB (91.8-91.9%)** | -12.6 GiB |
| free in sub-2 MiB blocks | ~2.2 GiB | ~6.7 GiB | **11.04-11.23 GiB** | +4.3 to +4.5 GiB |
| `compact_*` (all) | 0 | 0 | **0** | 0 |
| `thp_fault_fallback` | 0 | 0 | **0** | 0 |
| `thp_fault_alloc` | 113,648 | 136,828-137,039 | **247,527** | +~110.6k |

`MemFree` equals the sum of free blocks at all orders (the >= 2 MiB total plus the sub-2 MiB remainder) to within rounding. Order-10 totals are 4 MiB per block (count x 4 / 1024 GiB); order-9 totals are 2 MiB per block. The per-sample series was flat
after sample 1 (order-10 32,032, 32,035, 32,036, 32,036, 32,035, 32,036, 32,036,
32,036), so this is not a single-snapshot artefact. Order-0 churns by tens of
thousands of blocks between samples and should not be read as a trend.

## Buddyinfo and page-type detail

Buddyinfo, first sample 12:20:12Z (order 9 = 2 MiB, order 10 = 4 MiB):

| zone | order 9 | order 10 | order 0 |
|---|---:|---:|---:|
| Node 0, DMA | 1 | 2 | 0 |
| Node 0, DMA32 | 7 | 362 | 8 |
| Node 0, Normal | 143 | 14,741 | 71,288 |
| Node 1, Normal | 84 | 16,927 | 50,532 |
| **total** | **235** | **32,032** | **121,828** |

- Across the 8 samples: order-10 **32,032-32,036**, order-9 **228-253**,
  >= 2 MiB **125.58-125.63 GiB = 91.8-91.9% of MemFree**.
- `/proc/pagetypeinfo` (end of capture): page-block order 9; order-10 free
  pages are **31,940 Movable / 96 Unmovable** (99.7% Movable across the zones).
  DMA32 contributes 362 order-10 blocks, Node 0 Normal 14,720 Movable + 21
  Unmovable, Node 1 Normal 16,856 Movable + 75 Unmovable.
- The loss since 01:47 is entirely in the two Normal zones; DMA32 (362) and DMA
  (2) are unchanged. Order-9 rose as order-10 blocks split. Sub-2 MiB free is
  still mostly Unmovable and Movable order 0-4 pages.

vmstat and policy:

- `compact_stall`, `compact_success`, `compact_fail`, `compact_daemon_wake`,
  `compact_migrate_scanned`, `compact_free_scanned`, `compact_isolated` = **0**
  (all still zero).
- `pgmigrate_success` 12 (unchanged), `pgmigrate_fail` 0.
- THP churn since 01:47 (node-wide counters since boot): `thp_fault_alloc`
  136,828-137,039 -> **247,527** (+~110.6k faults, ~216 GiB of 2 MiB pages
  allocated over time); `thp_collapse_alloc` 4,786 -> **11,331**;
  `thp_split_page` 3,552 -> **5,504**; `thp_split_pmd` 25,225 -> **46,092**;
  `thp_deferred_split_page` 9,773 -> **14,213**. Most of those THPs are no
  longer resident as AnonHugePages (28.5 GiB) - the counters show high
  turnover, so simple resident-THP accumulation is not indicated.
- THP policy is unchanged: anon `enabled=[always]`, `defrag=[always]`,
  **`shmem_enabled=[never]`**, `use_zero_page=1`; khugepaged pages_to_scan
  4096, scan_sleep 10,000 ms, max_ptes_none 511, max_ptes_swap 64.
- `vm/extfrag_threshold` 500, `compaction_proactiveness` 20, `swappiness` 10,
  swap 0, HugePages_Total 0. IOMMU groups and `/sys/class/iommu` remain empty;
  `/proc/cmdline` has no `iommu=pt`.

## Worker mappings inside the current pod

Eight workers, container PIDs **584, 586, 588, 589, 590, 592, 593, 594**
(`VLLM::Worker_TP0..7`):

- Each worker has exactly one **128 GiB** (`131,072 MiB`) `rw-s` mapping named
  `/dev/zero (deleted)`. Total **8 x 128 GiB = 1024 GiB**. Its
  `KernelPageSize` and `MMUPageSize` are **4 kB**, `Rss` is
  `134,217,728 kB` (128 GiB), and `AnonHugePages` / `ShmemPmdMapped` are 0.
  `vllm_offload` still does not appear in any worker's maps (count 0); identify
  the region by its size and `/dev/zero (deleted)` name, not by that string.
- Per-worker `VmPTE`: **283,196-288,252 kB** (prior 283,816-288,880 kB);
  sum **2.18 GiB**. Host `PageTables` 2.22 GiB. Two groups remain: four
  workers at ~288.25 MB, four at ~283.20 MB.
- Per-worker `RssShmem`: **135,521,280-135,631,804 kB
  (129.24-129.35 GiB)**; sum **1,034.37 GiB** (prior 129.43-129.53 GiB per
  worker). `Rss` 135.93-138.42 GiB.
- Per-worker `AnonHugePages` sums to **25.08 GiB** (the host's 28.46-28.48
  GiB includes other processes).

The 1 TiB tier is still 4 KiB-backed **by `shmem_enabled=[never]` policy**, not
because the buddy allocator cannot provide 2 MiB blocks. At this check there are
still ~125.6 GiB of free blocks >= 2 MiB.

## KFD / kernel log

- KFD `stats_*/evicted_ms` sums to **0** for all 8 worker PIDs (576639, 576641,
  576643, 576644, 576645, 576647, 576648, 576649); `/sys/class/kfd/kfd/proc`
  lists exactly those 8.
- `dmesg` currently has **0** matching hung-task/KFD/OOM/compact lines; the
  previous 20 hung-task lines have aged out of the ring buffer. This check
  therefore cannot prove "no wedge" from dmesg. (`journalctl -k --since
  2026-12-27 02:00 UTC` also matched none.)
- No change was made to the pod, node, KFD state, THP knobs or services.

## Commands used (read-only)

    oc debug node/sndgpuasw-mi300x-2 --quiet -- chroot /host sh -c 'cat /proc/buddyinfo; cat /proc/meminfo; grep -E "^(compact_|thp_|pgmigrate)" /proc/vmstat; cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag,shmem_enabled}; cat /proc/pagetypeinfo'

    # Host worker PIDs and KFD evictions (use the exact worker args match; a
    # broad pgrep -f can match the sampling shell itself)
    ps -eo pid=,args= | while read pid rest; do case "$rest" in VLLM::Worker_TP*) echo "$pid";; esac; done
    for p in $(...); do s=0; for f in /sys/class/kfd/kfd/proc/$p/stats_*/evicted_ms; do s=$((s+$(cat $f))); done; echo "$p $s"; done

    # Per-worker memory from inside the pod:
    oc -n jdanek exec -i <pod> -c vllm -- python3 -  # reads /proc/<pid>/status, smaps_rollup, maps, smaps

## Follow-up trigger

Keep the THP/shmem change parked. Repeat this check after another serving
interval or before the next planned rollout. If order-10 blocks and the
>= 2 MiB share keep falling, or `compact_stall` / `thp_fault_fallback` become
non-zero, revisit the THP-offload experiment with the data from that point.
Until then this remains a watch item, not evidence for an immediate VM change.
