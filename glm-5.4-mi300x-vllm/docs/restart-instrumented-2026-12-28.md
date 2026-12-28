# Instrumented canonical redeploy: the KFD wedge decoded (2026-12-28)

Generation 29 -> 30 rollout of `glm-5-4` on `sndgpuasw-mi300x-2`, watched end to
end with a 5 s node-side sampler and a pod watcher. Total apply-to-Ready:
**32 min 42 s**, of which **28 min 25 s** was the kernel draining VRAM of TP
workers that vLLM itself killed mid-cleanup. The root cause is in vLLM, not in
host memory, and the fix is committed (`284d71b`).

## Timeline (all times UTC)

| time | event | source |
|---|---|---|
| 02:22:21 | `oc apply`, generation 30 | apply-ts.txt |
| 02:22:22.9 | SIGTERM to container PID 1 (`Stopping container (timeout: 120s)`) | crio journal |
| 02:22:27 | all 8 workers release ~12-13 GiB each (RCCL/IPC/workspace buffers); 48-line `Freeing queue vital buffer ... queue evicted` kernel burst at 02:22:28 | sampler, kernel journal |
| 02:22:27-43 | host tier unmapped: Shmem 1034.49 -> 0.10 GiB, PageTables 2.22 GiB -> 34 MiB | sampler |
| 02:22:38 | rank for card1 completes userspace VRAM release (189.5 -> 6.8 GiB) | sampler |
| ~02:22:38 | executor's 5 s worker-shutdown timeout expires; SIGTERM to the other 7 workers; their `SystemExit` lands mid-`finally: worker.shutdown()` | source + inferred |
| 02:22:39.4 | container stopped (PID 1 exited voluntarily at 16.5 s; 103 s of the 120 s grace unused) | crio journal |
| 02:22:43 | all old processes gone; 7 workers died holding ~175 GiB per card (~1.2 TiB total) | sampler |
| 02:22:39 | new pod created; container started 02:23:21 | events |
| 02:23:30 | new pod banner; last log line `Using max model len 1048576` | pod logs |
| 02:23:31 | new worker enters D state in `flush_workqueue` (kfd open barrier) - wedge begins | sampler |
| 02:32:14 | card33 plunges to 2.1 GiB | sampler |
| 02:44:24 | card57 plunges to 1.8 GiB | sampler |
| 02:50:16 | `INFO: task vllm:1826710 blocked for more than 1597 seconds` (after hung_task_warnings reset) | kernel journal |
| 02:50:46 | remaining 5 cards plunge together to 0.3 GiB - KFD clear, 28 min after worker death | sampler |
| 02:50:46+ | weights loading immediately (all cards ~105 GiB at 02:51:46) | sampler |
| 02:54:49 | CUDA graph capture complete (7 sizes); engine init (profile/kv/warmup) 84.21 s | pod logs |
| 02:55:03 | pod Ready, 0 container restarts; startupProbe cliff (03:24Z) never reached | watcher |

## Root cause

Two stacked vLLM shutdown timers are far too small for 8x MI300X with a 1 TiB
host tier:

- `vllm/v1/executor/multiproc_executor.py` `_ensure_worker_termination`: waits
  `envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` (**default 5 s**), sends SIGTERM,
  waits 4 s, then SIGKILL.
- `vllm/v1/engine/utils.py` `get_engine_process_shutdown_timeout`: the
  engine-process manager gets `ROCM_ENGINE_PROCESS_SHUTDOWN_TIMEOUT_S = 15.0`
  on ROCm (+5 s `CHILD_EXIT_GRACE_S`) before `kill_process_tree`.

A worker's SIGTERM handler raises `SystemExit` at the next Python bytecode; if
the worker is inside `finally: worker.shutdown()` (model runner shutdown,
cumem pool release), the exception propagates out of the `finally` and the
process dies **holding its allocator-pool VRAM**. One rank finished in ~11 s;
the other seven were cut off at ~16 s. Their ~1.2 TiB of BOs then drained via
`kfd_process_wq` (`amdgpu_vram_mgr_del`) plus `ttm` workers in
`dma_fence_wait` - roughly 10-14 min per card, three staggered and the last
five together at +28 min. `kfd_create_process` calls
`flush_workqueue(kfd_process_wq)` on open, so the new pod's first
`openat("/dev/kfd")` blocked until the drain finished. The function's own
docstring names the failure mode: *"force-killing during teardown can leave
VRAM resident."*

## What was ruled out

- **Host memory / 4-KiB shmem teardown**: the 1 TiB tier and its page tables
  were fully unmapped in 22 s while the wedge persisted for 28 min. The
  `shmem_enabled=within_size` arm would not have prevented this wedge.
- **kubelet/crio killing**: the container exited voluntarily at 16.5 s,
  inside the 120 s grace; `zap_pid_ns` was never reached because the
  executor killed the workers first.
- **The watchdog**: `handle_failure` only dumps stacks; it kills nothing.
- **Host fragmentation**: node2 had ~117 GiB in >=2 MiB blocks throughout;
  `compact_stall` never moved.

## Observations worth keeping

- Per-card `mem_info_vram_used` plateaus then plunges: the big
  `HIPCachingAllocator` pool BOs only release when their refcount hits zero,
  so the drain looks frozen until each card finishes.
- `hung_task_lines` was 0 all wedge because `hung_task_warnings` on node2 was
  exhausted by the Dec 26 wedge (10-warning lifetime budget). I reset it to 10
  (transient) and the next khungtaskd cycle dumped the blocked task. A node
  reboot also resets it.
- The 48 `Freeing queue vital buffer ... queue evicted` kernel lines all sit
  inside the userspace death window (02:22:28); none after - they are a
  teardown-ordering symptom (unmap before queue destroy), not the wedge cause,
  since rank 0 recovered from them and finished cleanly.
- Old container logs are deleted with the container (crio `Removing container`
  at 02:22:40), so the executor's `[shutdown] ... sending SIGTERM count=N`
  line is unrecoverable after the fact. `capture-old-pod-logs.sh` (staged in
  `/private/tmp/forensics-restart-20261228/`) must run before the next apply.
- Boot after KFD clear is fast: 4 min 17 s from GPU acquisition to Ready
  (weights prefetch + 84 s engine init + graph capture), thanks to the PVC
  jit/model caches.

## Fix and validation plan

`284d71b` sets `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=135` and raises
`terminationGracePeriodSeconds` to 180. The env var raises **both** timers
(executor and engine-process manager) by design; 135 s covers even an
8-rank serialized userspace free (~11 s/rank) and fast exits are unaffected.

Validation is inherently one restart behind: gen 30 runs without the env, so
the **next** rollout pays one more ~30 min wedge (gen 30 dies dirty); the
boot **after that** should show a clean shutdown (pod deletion in ~15-100 s,
no kfd backlog) if the fix works. The staged `sampler-v4.sh` captures
per-worker exit times via full args (comm is truncated to 15 chars, which hid
the workers this time), and `capture-old-pod-logs.sh` captures the executor's
escalation lines.

If a residual wedge remains with the env in place, the open question is where
the 7 workers stalled: the leading hypothesis is rank-0 coupling (its 22 s
tier unmap or an RCCL collective), testable with the captured shutdown logs
and watchdog stack dumps.

## Post-Ready state

- Service: 401 without token, 401 with a wrong token, 200 with the real
  token; one chat completion returned 200 in 0.91 s.
- Deployment 30/30, 1/1 ready, `Available=True`; 0 container restarts.
- Host: Shmem 1032.7 GiB (tier re-allocated), PageTables 2.19 GiB,
  MemFree 136.2 GiB; VRAM 180.4-181.1 GiB per card.

## Artifacts

- `../experiments/restart-20261228/sampler-node2.log` - full 5 s sampler log
  (host memory, per-card VRAM, D-state threads, kworker states)
- `../experiments/restart-20261228/drain-timeline.tsv` - per-tick condensed
  table (ts, shmem, pagetables, 8 cards)
- `../experiments/restart-20261228/watcher.out` - pod/deployment transitions
- `../experiments/restart-20261228/apply-ts.txt` - apply timestamps
- `/private/tmp/forensics-restart-20261228/` (volatile) - pre/post node
  snapshots, deployment JSONs, staged v4 sampler and log-capture scripts

## Related

- [canonical-manifest-2026-12-27.md](canonical-manifest-2026-12-27.md)
- [restart-teardown-hypothesis-2026-12-27.md](restart-teardown-hypothesis-2026-12-27.md)
  - the earlier 30-min-in sample; this run confirms its `amdgpu_vram_mgr_del`
  finding and adds the userspace-vs-kernel split
- [stats-recheck-2026-12-28.md](stats-recheck-2026-12-28.md) - pre-restart
  baseline (node2 had no compaction stalls; fragmentation ruled out)
