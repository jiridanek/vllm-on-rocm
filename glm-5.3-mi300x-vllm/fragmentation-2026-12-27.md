# GLM-5.3 node memory fragmentation and load check (2026-12-27)

Measured on `sndgpuasw-mi300x-1` at **14:54:47-14:56:32Z**, with a 476 s
follow-up for vmstat/KFD counters. The GLM-5.3-b pod was idle (0 running / 0
waiting) and stayed idle during the capture. No node setting, pod, or model
request was changed.

Cross-node comparison and the load estimate method:
[fragmentation-2026-12-27-1454z.md](../glm-5.4-mi300x-vllm/docs/fragmentation-2026-12-27-1454z.md).

**Root-cause follow-up:** ftrace attributed **28/32 direct compaction
attempts (87.5%)** in 30 s to `rhoai-catalog-dev`'s `grpc_health_probe`
execs (liveness+readiness every 10 s), with Insights extractor
`crictl`/fingerprints as a secondary burst source. GLM-5.3 was not the
caller. The failed local compactions can still be satisfied by the kernel's
remote-NUMA retry, which is why `thp_fault_fallback` stayed 0. See
[node1-direct-reclaim-2026-12-27.md](../glm-5.4-mi300x-vllm/docs/node1-direct-reclaim-2026-12-27.md).

## Result

| metric | GLM-5.3 node (node1) |
|---|---:|
| MemFree | 68.29-68.59 GiB |
| MemAvailable | **1,860.82-1,861.11 GiB** |
| Cached (includes Shmem) | 1,716.57 GiB |
| Shmem | **5.88 GiB** |
| ShmemHugePages / ShmemPmdMapped | 0 / 0 |
| AnonHugePages | 30.79-30.80 GiB |
| PageTables | 0.24-0.25 GiB |
| order-10 free blocks (4 MiB), all zones | **463** |
| order-9 free blocks (2 MiB), all zones | 666-672 |
| free in blocks >= 2 MiB, all zones | **3.11-3.12 GiB (4.5-4.6% of MemFree)** |
| NUMA node1 Normal order-9/order-10, all types | **0 / 0** |
| Normal-zone Movable memory in >= 2 MiB blocks | **0.998 GiB, all on NUMA node 0** |
| free in sub-2 MiB blocks | 65.18-65.46 GiB |
| worker `VmPTE` total (8 workers) | 110.75 MiB |
| worker `RssShmem` total | 5.50 GiB |
| 128 GiB `/dev/zero` KV-offload mappings | **none** |
| KFD `evicted_ms` | 284,731-476,072 ms cumulative; **0 delta in 476 s** |
| current compaction activity | **242 stalls / 242 fails in 476 s**, 0 successes |
| `thp_fault_fallback` delta | 0 |

The high-order free pool is much smaller than on the GLM-5.4 node, where
121.15-121.21 GiB (89.2-89.3%) was free in blocks >= 2 MiB. But node1 also
has ~1.86 TiB MemAvailable because ~1.72 TiB is reclaimable page cache, and
the current compaction failures are not a GLM-5.3 traffic effect: the model
was idle, and its cumulative metrics show only 50 completed requests in
89.16 h of pod life (28.8k prompt tokens/h, 164 generation tokens/h).

Node1 is a shared, long-uptime host: ~82 days up and **129 pods**, including
ARC/CI listeners and other workloads. Node-level counters cannot identify who
is causing direct reclaim/compaction; per-process or per-cgroup tracing would
be needed; the temporary `oc debug` pods may also contribute. Do not read
this as proof that GLM-5.3 is slow, or that `compact_memory` would help:
compaction is already running and failing to produce high-order blocks.
`thp_fault_fallback` and KFD eviction counters did not move during the
sample.

GLM-5.3 also has no equivalent of GLM-5.4's 1 TiB, 4 KiB-backed host
KV-offload tier, so this measurement does not test the GLM-5.4
relinquish/reacquire hypothesis. Its eight workers use ~5.5 GiB RSS each and
5.50 GiB `RssShmem` total.

## Load estimate

- Pod started 2026-12-23T21:44:15Z. By 14:53:53Z (89.16 h): 2,570,046 prompt
  tokens, 14,593 generation tokens and 50 completed requests. That is 28,825
  prompt tokens/h, 164 generation tokens/h and 0.56 requests/h.
- Between the 12:00Z and 14:53Z snapshots, completed requests rose 47 -> 50;
  the +3 are the baseline/big/with-prefill calls from the overlap-probe smoke
  test. No other traffic was observed.
- No scheduler stats or POST access-log lines appeared in the 30-minute log
  window ending ~14:56Z. Node load average was 0.30 / 0.61 / 0.69.
- For comparison, GLM-5.4 has served 228,084,616 prompt tokens and 2,216,126
  generation tokens in 12.41 h (18.37M and 178.5k per hour), ~637x and ~1,089x
  GLM-5.3's rates. See the combined report.

## Follow-up

The direct-reclaim source is now identified as the catalog exec probes, with
Insights extractor scans as a secondary source. If GLM-5.3 latency becomes a
concern, reduce/move those probe workloads through their owners and compare a
controlled request on an otherwise idle/isolated node. Do not infer a
GLM-5.3 model problem from the node-level compaction counters alone.
