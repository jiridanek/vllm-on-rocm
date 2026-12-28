# Stats re-check before the canonical-manifest redeploy (2026-12-28)

Read-only re-measurement at 02:04-02:06Z, about 10.5 hours after the
node1 investigation. Nothing live was changed: no Deployment, node, THP,
CatalogSource or Insights setting. The deployment stays at generation 29.

## Live deployment and service

- `glm-5-4` in `jdanek`: generation 29, observed 29, 1/1 ready; pod
  `glm-5-4-65bf6c89fb-zjx86` has run 23 h on `sndgpuasw-mi300x-2` with 0
  restarts.
- Service through the Route: `401` with no token, `401` with a wrong token,
  `200` with the real token, and one chat completion returned `200` in
  0.84 s.

`oc apply --dry-run=server` of the canonical manifest differs from the live
pod template in exactly three fields:

| field | live | canonical |
|---|---|---|
| `args[0]` | ends with `--api-key $(VLLM_API_KEY)` | flag removed; the `VLLM_API_KEY` env var remains |
| `resources.requests.cpu` | unset | `24` |
| `resources.requests.memory` | unset | `1200Gi` |

The model flags are otherwise identical, so the redeploy does not change
serving behavior. The pod moves from BestEffort to Burstable.

## Node1: direct compaction is still running

98 s window (02:04:14-02:05:52Z), host `/proc/vmstat` read through the
node-exporter pod:

| counter | delta in 98 s | per 60 s |
|---|---:|---:|
| `compact_stall` | 79 | 48.4 |
| `compact_success` / `compact_fail` | 0 / 79 | - |
| `thp_fault_alloc` / `thp_fault_fallback` | 92 / 0 | - |
| `allocstall_movable` | 34 | - |
| `pgmigrate_success` / `pgmigrate_fail` | 41,257 / 2,362 | - |

The rate is in the same band as the earlier samples (30.3 per 60 s over
480 s without tracing, 64 per 60 s in the 30 s trace). Every direct
compaction still fails, and THP faults still do not fall back, which
matches the NUMA retry explanation in
[node1-direct-reclaim-2026-12-27.md](node1-direct-reclaim-2026-12-27.md).

Free memory is far above the watermarks, so this is not low-memory
reclaim:

| zone (node1) | free | high watermark | order-9 (2 MiB) / order-10 (4 MiB) free blocks |
|---|---:|---:|---:|
| NUMA node 0 Normal | 32.17 GiB | 2.11 GiB | 780 / 117 |
| NUMA node 1 Normal | 34.07 GiB | 5.26 GiB | **0 / 0** |

The usable high-order pool on NUMA node 0 Normal got smaller. Free blocks
of at least 2 MiB by migrate type:

| migrate type | 2026-12-27 order-9 / order-10 | 2026-12-28 order-9 / order-10 |
|---|---:|---:|
| Movable | 317 / 97 | **13 / 117** |
| Unmovable | 347 / 0 | 346 / 0 |
| Reclaimable | 0 / 0 | 0 / 0 |

The Movable pool shrank from 0.998 GiB to 0.287 GiB. All migrate types
together still hold 1.98 GiB in blocks of at least 2 MiB, because an
allocation may fall back from Movable to another type.

Slab is still the standout difference from node2. Node1 totals are
`SReclaimable` 98.24 GiB and `SUnreclaim` 27.62 GiB, unchanged since
yesterday, split by NUMA node as 58.6 / 39.6 GiB reclaimable and 13.6 /
14.0 GiB unreclaimable. Top caches, allocated bytes:

| cache | node1 2026-12-27 | node1 2026-12-28 | node2 2026-12-28 |
|---|---:|---:|---:|
| `inode_cache` | 51.49 GB | 47.95 GB | 0.39 GB |
| `dentry` | 35.20 GB | 32.78 GB | 0.60 GB |
| `kernfs_node_cache` | 10.93 GB | 10.18 GB | not in top 8 |
| `radix_tree_node` | 10.81 GB | 10.07 GB | 4.06 GB |
| `lsm_inode_cache` | 6.19 GB | 5.76 GB | not in top 8 |
| `xfs_inode` | 4.22 GB | 3.93 GB | 1.22 GB |

The object counts are unchanged (`inode_cache` 76.6M, `dentry` 183.3M,
`kernfs_node_cache` 85.4M), so the small drops are not a real improvement.
Node1 still runs 128 pods (129 yesterday); node2 runs 25.

## Node2: restart boundary is not fragmentation-limited

99 s window (02:04:32-02:06:11Z):

- `compact_stall`, `compact_success` and `compact_fail` are **0 in total**
  since boot (uptime 1.3 days), as before.
- `thp_fault_alloc` 84, `thp_fault_fallback` 0.

| zone (node2) | free | high watermark | order-9 / order-10 free blocks | free in blocks >= 2 MiB |
|---|---:|---:|---:|---:|
| NUMA node 0 Normal | 63.95 GiB | 2.10 GiB | 78 / 14,130 | 55.35 GiB |
| NUMA node 1 Normal | 69.38 GiB | 2.10 GiB | 105 / 15,719 | 61.61 GiB |

Against 2026-12-27 (20 / 14,469 and 87 / 16,088), node2 lost 339 and 369
order-10 blocks, about 2.7 GiB, or 1.8% of the 119.16 GiB high-order pool.
That is slow drift from one day of serving, not a trend that constrains
the restart.

Baseline for the post-redeploy comparison, from `/proc/meminfo`:

| counter | value |
|---|---:|
| `MemFree` | 134.78 GiB |
| `Shmem` | 1,034.49 GiB |
| `PageTables` | 2.22 GiB |
| `AnonPages` | 59.58 GiB |
| `Cached` | 1,758.04 GiB |
| `Slab` | 14.90 GiB |

All were flat over the window.

## Readiness for the redeploy

The canonical manifest is safe to apply from a memory point of view: node2
has about 117 GiB in blocks of at least 2 MiB and no compaction activity.
The remaining risk is the known 20-35 minute KFD boot wedge, which is
unrelated to fragmentation.

After the redeploy, capture the same four counters (`MemFree`, `Shmem`,
`PageTables`, buddyinfo) at three points: after the old pod is gone, after
the new pod is ready, and after the first large request. That is the test
of the 4 KiB shmem teardown hypothesis in
[restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md).

## Not re-checked

- The THP `enabled`/`defrag` settings could not be read this time. Every
  pod tried (node-exporter, transient debug pods on both nodes, the model
  pod) has `/proc/sys/kernel/mm/transparent_hugepage` masked. The last
  known values are `[always]` / `[always]` on node1 from 2026-12-27.
- No ftrace by process name was taken; the attribution of the compactions
  to `grpc_health_probe` is still the 2026-12-27 result.

## Method

- `/proc/meminfo`, `vmstat`, `zoneinfo`, `buddyinfo`, `uptime` and
  `/sys/devices/system/node/node{0,1}/meminfo` read with `oc exec` from the
  existing node-exporter pods, two snapshots about 98 s apart per node.
  This creates no pods.
- `/proc/slabinfo` and `/proc/pagetypeinfo` need more privilege, so a
  transient `oc debug node/<node>` pod read them once per node. The pods
  exit immediately.
- `tests/host_mem_analyze.py <dir-a> <dir-b>` prints the deltas and
  zone/buddy table from such a snapshot pair.
- Raw files are under `/tmp/forensics-20261228-025117/` on the workstation
  (`n1a`, `n1b`, `n2a`, `n2b`, plus `sndgpuasw-mi300x-{1,2}-debug.txt`).

Capture note: the first two capture attempts wrote every snapshot to the
same path. In Bash, `local p=$1 n=$2 f="$D/$n"` expands `$n` before `n` is
assigned, so the folder name was empty. The fixed script assigns each
variable with a separate `local` statement.

## Related

- [canonical-manifest-2026-12-27.md](canonical-manifest-2026-12-27.md)
- [node1-direct-reclaim-2026-12-27.md](node1-direct-reclaim-2026-12-27.md)
- [fragmentation-2026-12-27-1454z.md](fragmentation-2026-12-27-1454z.md)
