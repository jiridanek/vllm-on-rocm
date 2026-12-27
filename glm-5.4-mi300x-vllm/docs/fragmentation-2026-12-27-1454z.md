# Memory fragmentation and load check on both MI300X nodes (2026-12-27)

Read-only measurements on both nodes, 14:54-14:58Z, with follow-up vmstat/KFD
counters at 15:02:43-15:02:47Z. GLM-5.4 was sampled on `sndgpuasw-mi300x-2`;
GLM-5.3 was sampled on `sndgpuasw-mi300x-1`. Eight `/proc/buddyinfo` samples
15 s apart per node, plus `/proc/pagetypeinfo`, `/proc/meminfo`,
`/proc/vmstat`, THP knobs, KFD counters and per-worker `smaps`. No model
request was sent during the memory samples, and both models were idle at the
instant of capture. Earlier load was estimated from the pods' metrics and the
last 30 minutes of logs.

## Verdict

**The two nodes are in very different states, and GLM-5.3's node is the more
fragmented one despite being almost idle.**

- **GLM-5.4 / node2:** **30,920-30,933 order-10 blocks** (120.8-120.8 GiB) and
  **121.15-121.21 GiB (89.2-89.3%) of MemFree in blocks >= 2 MiB**. No
  compaction, THP fallback, or KFD eviction counter moved during the 369 s
  follow-up. The 1 TiB KV tier is still 4 KiB-backed by
  `shmem_enabled=[never]`, not by allocator pressure.
- **GLM-5.3 / node1:** only **463 order-10 blocks** (1.81 GiB) and
  **3.11-3.12 GiB (4.5-4.6%) of MemFree in blocks >= 2 MiB**. During the 476 s
  follow-up, `compact_stall` and `compact_fail` each rose by **242** while
  `compact_success` stayed 0, and `pgmigrate_fail` rose by **11,687**. This is
  active failing compaction, but `thp_fault_fallback` did not move and KFD
  `evicted_ms` was unchanged. MemAvailable is still ~1.86 TiB because most
  memory is reclaimable page cache.
- **Root-cause follow-up:** the "463 order-10" total is mostly DMA32; for
  Normal-zone THP, node1 has only 0.998 GiB of Movable >= 2 MiB memory and
  NUMA node1 has **zero order-9/order-10 blocks of any type**. All 32 direct
  compactions targeted that NUMA node's Normal zone, so the 0/32 success is
  NUMA-local high-order exhaustion, not necessarily watermark pressure.
  ftrace attributed **28/32 direct compaction
  attempts (87.5%)** in a 30 s sample to `rhoai-catalog-dev`'s
  `grpc_health_probe` execs (liveness+readiness every 10 s), with the Insights
  runtime extractor's `crictl`/fingerprint helpers as a secondary burst
  source. GLM-5.3 was not the caller. The local failures did not force 4 KiB
  fallback: `alloc_pages_vma` retries without `__GFP_THISNODE`, so THP can be
  satisfied from node 0 while `thp_fault_fallback` stays 0. See
  [node1-direct-reclaim-2026-12-27.md](node1-direct-reclaim-2026-12-27.md).
- **Load does not explain the difference by itself.** GLM-5.4 has served far
  more traffic (18.37M prompt tokens/hour and 178.5k generation tokens/hour
  over its 12.4 h pod life) than GLM-5.3 (28.8k and 164 per hour over its
  89.2 h pod life), yet node2 has the healthier high-order pool. Node1 is a
  shared, long-uptime node with **129 pods** (ARC/CI listeners and other
  workloads) versus 25 pods on node2. GLM-5.3's own traffic was effectively
  zero during the measurement; node1's fragmentation and compaction activity
  cannot be attributed to GLM-5.3 requests alone.

## Load estimate from metrics and logs

Current-pod lifetime counters at ~14:53Z:

| metric | GLM-5.4 (node2) | GLM-5.3-b (node1) |
|---|---:|---:|
| pod start | 2026-12-27T02:29:01Z | 2026-12-23T21:44:15Z |
| uptime at 14:53:53Z | 12.41 h | 89.16 h |
| `prompt_tokens_total` | 228,084,616 | 2,570,046 |
| `generation_tokens_total` | 2,216,126 | 14,593 |
| completed requests (success counters) | 1,415 | 50 |
| **prompt tokens / hour** | **18,372,519** | **28,825** |
| **generation tokens / hour** | **178,512** | **164** |
| **requests / hour** | **113.98** | **0.56** |
| running / waiting at capture | 0 / 0 | 0 / 0 |

The counters are per current pod, so the rates average different windows but
are comparable as order-of-magnitude load: GLM-5.4 has seen about **637x**
the prompt-token rate and **1,089x** the generation-token rate of GLM-5.3.
GLM-5.4 also accumulated 621 additional completed requests between the 12:00Z
and 14:53Z snapshots (751->1331 stop, 16->20 length, 27->64 abort), about
3.6/min. GLM-5.3's counters increased by only 3 requests in the same interval
(4 length -> 7), exactly the three calls made by the probe smoke test.

Recent logs (30-minute window):

- **GLM-5.4:** scheduler stats are present for 14:30:36-14:36:46Z (32 samples,
  10 s apart), then stop. Over those samples: running mean **2.44**, median 2,
  max **6**; waiting 0; prompt throughput mean **4,503 tok/s**, max 37,344;
  generation throughput mean **26.1 tok/s**, max 103.1; GPU KV cache used mean
  24.7%, max 49.7%. Summed over the sample intervals this is roughly **1.44M
  prompt tokens** and **8.3k generated tokens** in ~5-6 minutes. The access log
  has 11 API POSTs (8 `/v1/responses`, 3 `/v1/chat/completions`, all 200) plus
  3 root-path 404 health checks; the 3 chat calls were the overlap probe. The
  node load average at 14:56Z was **8.10 / 8.54 / 12.93**. It then went idle
  before the memory capture.
- **GLM-5.3:** no scheduler stats and no POST access-log lines in the same
  30-minute window; running/waiting were 0 throughout the measurements. Node
  load average was **0.30 / 0.61 / 0.69**. Together with the +3 request
  counter delta, this means the GLM-5.3 measurement is an idle measurement.

## Results

Ranges are across the eight samples.

| metric | GLM-5.3 node1 | GLM-5.4 node2 |
|---|---:|---:|
| sample window | 14:54:47-14:56:32Z | 14:56:38-14:58:23Z |
| node uptime | ~82.1 days | ~20.5 h |
| pods on node | 129 | 25 |
| MemTotal | 2,113,246,440 kB (2,015.35 GiB) | same |
| MemFree | **68.29-68.59 GiB** | 135.64-135.81 GiB |
| MemAvailable | **1,860.82-1,861.11 GiB** | 855.62-855.78 GiB |
| Cached (includes Shmem) | 1,716.57 GiB | 1,757.99 GiB |
| Shmem | **5.88 GiB** | **1,034.49 GiB** |
| ShmemHugePages / ShmemPmdMapped | 0 / 0 | 0 / 0 |
| AnonHugePages | 30.79-30.80 GiB | 33.12 GiB |
| PageTables | 0.24-0.25 GiB | 2.22 GiB |
| order-10 free blocks (4 MiB) | **463** | **30,920-30,933** |
| order-9 free blocks (2 MiB) | 666-672 | 175-203 |
| free in blocks >= 2 MiB | **3.11-3.12 GiB (4.5-4.6%)** | **121.15-121.21 GiB (89.2-89.3%)** |
| free in sub-2 MiB blocks | 65.18-65.46 GiB | 14.46-14.65 GiB |
| worker `VmPTE` total | **110.75 MiB** | **2.18 GiB** |
| worker `RssShmem` total | **5.50 GiB** | **1,034.38 GiB** |
| 128 GiB `/dev/zero` mappings | none | **8 x 128 GiB = 1 TiB**, all 4 KiB |
| KFD `evicted_ms` at capture | 284,731-476,072 ms cumulative; **delta 0** | 0; **delta 0** |
| current compaction activity | **242 stalls / 242 fails in 476 s**, 0 successes | **0** in 369 s |
| `thp_fault_fallback` delta | 0 | 0 |

The node1 `evicted_ms` values are cumulative since the GLM-5.3 worker
processes started, not a rate; they did not change during the follow-up.

### GLM-5.4 trend since 12:20Z

| metric | 12:20-12:22Z | 14:56-14:58Z |
|---|---:|---:|
| order-10 free blocks | 32,032-32,036 | **30,920-30,933** |
| free in blocks >= 2 MiB | 125.58-125.63 GiB (91.8-91.9%) | **121.15-121.21 GiB (89.2-89.3%)** |
| sub-2 MiB free | 11.04-11.23 GiB | 14.46-14.65 GiB |
| AnonHugePages | 28.46-28.48 GiB | **33.12 GiB** |
| `compact_*` / `thp_fault_fallback` | 0 / 0 | 0 / 0 |
| KFD `evicted_ms` | 0 | 0 |

The high-order pool lost another ~1,100 order-10 blocks (~4.3 GiB) while
AnonHugePages grew ~4.65 GiB and sub-2 MiB free grew ~3.4 GiB. That is the
same consumption/THP pattern as before, not failed compaction: all current
compaction and THP fallback deltas are zero. The 1 TiB tier remains
`shmem_enabled=[never]` policy.

### GLM-5.3 mapping and node notes

- Eight workers, container PIDs 77-84, each with a normal ~5.5 GiB RSS; there
  is **no 1 TiB host KV-offload mapping** and no equivalent of GLM-5.4's
  `8 x 128 GiB` shmem tier. Total worker `RssShmem` is 5.50 GiB and total
  `VmPTE` is 110.75 MiB.
- Node1's low high-order free pool coexists with 1.86 TiB MemAvailable because
  `Cached` is ~1.72 TiB (reclaimable file cache), not anonymous memory. The
  small `Shmem` (5.88 GiB) and `PageTables` (0.24-0.25 GiB) are not the
  dominant consumers.
- The node has been up ~82 days and runs 129 pods, including ARC/CI listeners
  and other tenant workloads. Node-level compaction counters are cumulative
  since boot and huge (millions of stalls); the current 0.5/s failure rate is
  measured, but **cannot be attributed to GLM-5.3** from node-level data.
  Per-process/cgroup allocation tracing would be needed to identify the
  source. It is not the GLM-5.3 traffic, which was idle; the temporary
  `oc debug` pods used for the measurement may also contribute.
- This is a real fragmentation/compaction signal, but not evidence that
  GLM-5.3 is currently slow: there were no THP fallbacks or KFD eviction
  changes during the sample. It also does not test GLM-5.4's
  relinquish/reacquire hypothesis; node1 has no equivalent 1 TiB 4 KiB tier.

## Method

- Node captures: `oc debug node/<node> -- chroot /host sh -c ...`, eight
  `/proc/buddyinfo` samples 15 s apart. Follow-up vmstat/KFD counters were
  taken at 15:02:43Z on node1 (476 s after its start) and 15:02:47Z on node2
  (369 s after its start).
- Worker captures: `oc exec -i <pod> -c vllm -- python3 -` reading
  `/proc/<pid>/{status,smaps_rollup,smaps}` for every `VLLM::Worker_TP*`.
  Host KFD PIDs were read from `/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms`.
- Load: cumulative `/metrics` counters and `oc logs --since=30m` scheduler
  stats (`log_stats.rs:321`) and access-log POSTs. Token totals from log stats
  are approximations (rate x 10 s sample interval), not exact accounting.
- No node setting, pod, service, or model request was changed/sent during the
  memory samples. The GLM-5.3 probe smoke run happened earlier, before the
  30-minute log window used here.

## Related

- [node1-direct-reclaim-2026-12-27.md](node1-direct-reclaim-2026-12-27.md) - ftrace root cause of node1 direct reclaim: catalog exec probes, plus Insights extractor bursts
- [fragmentation-2026-12-27-12z.md](fragmentation-2026-12-27-12z.md) - the
  09:20/12:20Z GLM-5.4 baseline series
- [restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md)
  - the separate 4 KiB shmem relinquish/reacquire hypothesis
- [../../glm-5.3-mi300x-vllm/fragmentation-2026-12-27.md](../../glm-5.3-mi300x-vllm/fragmentation-2026-12-27.md)
  - GLM-5.3-specific summary of the node1 result
