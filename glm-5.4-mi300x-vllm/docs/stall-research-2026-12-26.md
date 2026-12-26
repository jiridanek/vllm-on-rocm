# External evidence on the GLM-5.4 stalls: Slack, Red Hat Jira, KV-offload internals

Research harvested 2026-12-26 from the redhat-internal Slack workspace,
redhat.atlassian.net and upstream GitHub, to test the candidate root causes
against other teams' experience. It complements the on-node forensics in
`deploy/RETROSPECTIVE-engine-stall-2026-12-26.md`: the forensic record says
what happened **here**, this file says what the rest of Red Hat and upstream
have seen, and what was re-measured on the live pod while reading it.

## Bottom line

| Stall | Status here | Closest external evidence |
| --- | --- | --- |
| Mode A, ccw2g 13:03-13:10Z: 388.7 s AITER cktile build | **confirmed** (build dir, .ninja_log, mtime burst) | RHAI-148096: runtime JIT of a kernel set on an MI300X first long request -> ~5 min shm_broadcast stalls; RHAI-144096, RHAI-145639, PSAP-2468 (compile/JIT class) |
| Boot gap 6m51s-22m39s, silence before tp:0 | **confirmed kernel wedge**: `kfd_open -> kfd_create_process -> __flush_workqueue` | none exact; adjacent: KFD queue eviction / SVM migration hangs (CVE-2026-89811, GPU-2619) |
| Mode B, z5bvv 11:40-11:47Z: all 8 workers ~200% CPU, no JIT writes | **open** | KFD userptr eviction (rocm-systems #15955/#12528), RCCL lazy channel connect (vllm #48568), Triton JIT/autotune (RHAI-148096) |

No Slack message or Jira ticket describes this GLM-5.4-on-MI300X incident,
or a GLM-5.4 deployment on MI300X at all. The exact shm_broadcast text appears
in only three Slack messages workspace-wide, all #vllm-support, none on AMD
hardware. The value is in the mechanism precedents, not in a matching report.

## 1. What the "No available shared memory broadcast block" message means

Verified in the running image (`vllm 0.34.1rc1.dev316+gd2bc78fe4`):

- `vllm/distributed/device_communicators/shm_broadcast.py`: the text is the
  constant at L114; it is logged from the **writer** path (`acquire_write`,
  L765, `logger.warning`) and the **reader** path (`_wait_until_readable`,
  L878, `logger.info`). The interval is `VLLM_RINGBUFFER_WARNING_INTERVAL`
  (default 60 s, envs.py L19); the ring is 10 chunks (L506-507, default chunk
  24 MiB; env default `VLLM_MQ_MAX_CHUNK_BYTES_MB=16`, envs.py L273).
- It is a **symptom**, not a cause: EngineCore is waiting for a step to
  finish (reader side, as proven here by py-spy in Mode A) or the workers are
  not draining their ring. It repeats per stuck step every 60 s and stops the
  moment progress resumes.
- The RPC timeout that bounds it is `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`,
  default **300 s** (envs.py L274). Our manifest sets it to **3600**, which
  is why the 388.7 s build produced warnings and then success instead of an
  `EngineDeadError` (compare upstream #41530, where the default turned the
  same warning into `RPC call to sample_tokens timed out`).

Slack precedent for the message being an arbitrary-worker-stall marker
(three hits, no AMD): #vllm-support 2025-06-12 (Mark Chappell: pod OOM at
TP=4; after fixing it, the first request took 10 s rather than 1 s),
2025-08-08 (Thameem Abbas: `--max-model-len 32768` above the model's 8192 with
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` -> workers died; INFERENG-1474) and
2026-08-20 (Uri Shaket: ROCm AITER MLA memory fault first, then the message;
fix was disabling AITER). A Jira confirmation is RHAI-144096 (torch.compile
hang during init, same message until the pod was killed); RHAI-146564 shows
the same warning during CUDA-graph capture.

The busy-poll baseline has a Slack thread too: #tmp-aipcc4038-performance-issue
2025-08-05 (Daniele Trifiro': idle vLLM at ~100% CPU midstream, ~50% on RHAIIS,
spinlocks at `shm_broadcast.py` L36-37) and #vllm-support 2025-05-16 (Ben
Browning: 4 TP workers 100% CPU, GPUs idle - root cause a tool-call-parser
regex blocking the API server event loop, found with py-spy). So ~100% CPU
per spinning process is normal for this design, and Mode B's jumps to ~200%
mean a second loop is spinning too - the CPU number alone is not a failure
signature.

## 2. Candidate 1 - KFD eviction / host-memory pressure

Slack, the AMD kernel team (#accel-amd-kernel-team):

- 2025-12-10 (Marco Pagani, GPU-2619): kfdtest hangs in
  `KFDSVMEvictTest.QueueTest/0` while evicting pages, **a deadlock with
  khugepaged**; Peter Colberg: use `transparent_hugepage=never` "always with
  MI300 systems".
- 2025-12-01: `KFDSVMRangeTest.VramOvercommitGiantRangeTest` freezes; a kworker
  blocked >245 s on the `svm` workqueue.
- #rhoai-amd-mi300x-sharing 2026-06-01 (INFERENG-7501): vLLM on MI300X
  "UTCL2 / queue evicted" during CUDA-graph capture (Azure VF).

Upstream: ROCm/rocm-systems #15955 ("a way to get non-migratable pinned host
memory" - `hipHostMalloc`/torch pin_memory is KFD userptr over ordinary pages;
compaction/reclaim/NUMA migration/khugepaged stop all GPU queues until KFD
restores the buffer), #12528 (queues evicted ~80% of wall time under host
memory pressure; hipMemcpy stalls for minutes while a core spins) and #14771
(hipHostMalloc is not page-locked). vllm-project/vllm #67082 (open) measures
KFD `evicted_ms` of 231-352 s in a process whose post-sync generation stalls,
dropping to ~0.1 s with a startup workaround - but only for the **ipc
weight-transfer** path with >1 visible GPU, so it is mechanism evidence, not
our scenario.

Kernel ticket: **CVE-2026-89811** = OCPBUGS-126417 (5.1) / OCPBUGS-125791
(4.23), "drm/amdkfd: Add TLB flush after MES queue eviction/suspension" -
MES leaves a stale TLB after queue eviction, in-flight DMA can hit unmapped
memory -> page faults and GPU queue hangs during SVM page migration. The RHEL
clones (RHEL-325661/325662/325664/325666/325667/325673/325681/325695) were
still New/In Progress on 2026-12-24, i.e. the fix is not in shipped kernels.

What was measured here (2026-12-26 ~22:22Z, pod `thr97`, 41 min uptime):

- KFD eviction counters: `/sys/class/kfd/kfd/proc/<host-pid>/stats_<gpu>/evicted_ms`
  is **0** for all 8 worker PIDs on all 8 devices (64 files). At least at
  idle, no queue eviction has happened on this boot. The read is node-side
  (the container cannot map its PIDs to the host PIDs - `NSpid` shows only the
  container pid); the command is in section 6.
- `transparent_hugepage/enabled` on the node is **`[always] madvise never`**,
  not the `never` the AMD kernel team recommends for MI300.
- Host memory: MemTotal 2.113 TB, MemAvailable 899.6 GB (858 GiB), Shmem
  1.084 TB; the pod's cgroup: memory.current 1.936 TB (file 1.868 TB,
  shmem 1.110 TB), max unlimited.

We have no evidence that KFD eviction happened in Mode B; these numbers do
not rule it out under load (eviction happens during pressure, and the counter
would then rise). Read `evicted_ms` first in the next Mode B capture.

## 3. Candidate 2 - RCCL lazy channel connect

vllm-project/vllm **#48568** (open): GLM-5.2-FP8 + MTP on 8x MI300X deadlocks in
the vocab-parallel logits all-gather ("RCCL no transport for peer on channel
N") when spec decode first needs a larger message; the fix PR **#48572** is
closed, unmerged. This is the closest upstream report to our stack
(GLM-family + MTP + 8x MI300X). Slack has a large family of MI300X RCCL
establishment failures (#rhoai-amd-mi300x-sharing 2025-09-10 driver/container
skew, 2025-10-08 all Azure MI300X on the in-tree v6.2 driver, 2025-08-20
Tarun's OCP 4.17-vs-4.19 matrix; #accel-amd-kernel-team 2025-10-17; plus an
NCCL init-hang analog #vllm-support 2025-10-27), but nothing on lazy channel
connect or on our tp:0 -> ep:0 gap.

Our boot gap is **not** RCCL: the kernel stack settles it (KFD workqueue
wedge). RCCL remains a candidate for Mode B only. Check for
`no transport for peer on channel` in the pod log (NCCL_DEBUG=INFO is already
set).

## 4. Candidate 3 - Triton / ROCm JIT and autotune

The strongest Jira analog: **RHAI-148096** (Critical, New, unassigned;
created 2026-11-15, updated 2026-12-04) - Qwen4Exp FP8 on MI300X TP=4,
vLLM rhaiv.5/rhaiv.7, MTP=3, chunked prefill, cold Triton cache: the first
request that crosses a 16384-token compile bucket triggers a runtime JIT of a
7-kernel set (QSA + the MTP rejection trio `_rejection_kernel`,
`_resample_kernel`, `_compute_local_logits_stats_kernel`). With ~4.1 GiB/GPU
less headroom it ends in `HSA_STATUS_ERROR_OUT_OF_RESOURCES` plus "~5 min of
shm_broadcast stalls" and a fatal `TimeoutError: RPC call to sample_tokens`;
with more headroom it is a one-off HTTP 500 and recovery. It cites upstream
#54455 (sampler warmup misses the greedy path), #54630 (fix, still open) and
#57227 (chunked prefill with a computed prefix produces specializations a
warmup cannot cover - i.e. prefix-cache hits still JIT new buckets). A
follow-up comment (2026-11-16) withdrew the "persistent degradation" section:
the apparent recovery after restart was traffic ceasing, not the restart.
Related: RHAI-144096 (torch.compile init hang), RHAI-145639 + RHAI-154341
(Triton ROCm compiler bug on an 810-token prefill shape that wasn't warmed;
MI300X), PSAP-2468 (mid-decode recompilation as a source of spikes).

Mode A is exactly this class (a first-use compile), just a different kernel -
AITER's cktile module, visible as a /jit-cache write burst. For Mode B the
jit-cache write burst is absent, which argues against a compile storm there;
the watcher will capture TRITON_CACHE_DIR activity if the picture changes.

## 5. KV offload: the 1.92x host-memory warning does not apply to this build

The research flagged an upstream issue: vllm-project/vllm **#53042** (open),
`--kv-offloading-size N` allocates **1.92xN** as unreclaimable Shmem
(vLLM 0.26.0, GB200 DP4; e.g. 400 GiB -> 769 GiB node Shmem). Cause per its
text: PyTorch's `CUDACachingHostAllocator` rounds large pinned allocations up
to a power of two. If true here, 1024 GiB would mean ~1.97 TiB.

It is not true on this image:

- **#50094** ("Move CPUOffloadingSpec onto SharedOffloadRegion", merged
  2026-07-29) moved the CPUOffloadingSpec worker buffer from the per-rank
  private pinned torch tensor to the shared `SharedOffloadRegion` mmap and
  takes the CUDACachingHostAllocator off the path. The image
  (0.34.1rc1.dev316) ships `vllm/v1/kv_offload/cpu/shared_offload_region.py`
  and the README's "mmap'd shared region, prefaulted at boot, best-effort
  pinned registration" description is that code.
- Measured on `thr97` at 22:22Z: `/proc/meminfo` **Shmem 1,084,358,164 kB =
  1034.1 GiB** for the 1024 GiB flag -> **1.010x**, not 1.92x. The 8 worker
  RSS are 142.3-144.9 GiB each, 1095.6 GiB total (1.07 TiB).
- cgroup: memory.current 1.936 TB, `max` = unlimited; the node has 858 GiB
  MemAvailable, ~1.01 TiB Shmem and the 705 GiB checkpoint page cache.

So the report's suggestion that we may be pinning ~2 TiB, and that this
explains the KFD wedge, is not supported by measurement. The pool is 1.0x.
(What is true: there is no memory limit on the 1M manifest, and the host runs
with THP=always - see section 2.)

Also from the research, not verified here: nightly `kv-offloading-cpu` and
`tiered` e2e suites show 0 passed / 13-14 skipped, i.e. the offload tier has
no CI coverage; and #forum-openshift-ai (2026-09-30..10-23) guidance says the
CPU tier must stay under the pod memory limit with ~20% headroom and dshm
sizing `120% of CPU size + 1`.

## 6. Diagnostic commands used (read-only)

KFD eviction counters for the 8 workers (node side; needs `oc debug node`):

    oc debug node/sndgpuasw-mi300x-2 -- chroot /host bash -c \
      'for p in $(pgrep -f "VLLM::Worker"); do s=0; \
         for f in /sys/class/kfd/kfd/proc/$p/stats_*/evicted_ms; do \
           s=$((s + $(cat $f 2>/dev/null || echo 0))); done; \
         echo "$p evicted_ms=$s"; done'

(2026-12-26 result: all zero.) In-pod memory / THP (now also captured by
`deploy/capture-hang-forensics.sh` into `memory-host.txt`):

    cat /sys/kernel/mm/transparent_hugepage/enabled
    grep -E '^(MemTotal|MemFree|MemAvailable|Shmem|Unevictable|PageTables)' /proc/meminfo
    cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
    grep -E '^(anon|file|shmem|unevictable|slab) ' /sys/fs/cgroup/memory.stat

Version / offload implementation in the image:

    python3 -c 'import vllm; print(vllm.__version__)'
    ls /usr/local/lib/python3.14/dist-packages/vllm/v1/kv_offload/cpu/

## 7. If Mode B recurs - check order

1. `py-spy --native` stacks (the watcher already does this). A frame in
   `hipStreamSynchronize`/RCCL/collective vs. a Triton compile loop vs. a
   kernel-eviction wait is the discriminator.
2. Node `evicted_ms` (section 6). Growth = KFD queue eviction. Then:
   THP is `[always]` today; the AMD kernel team's `transparent_hugepage=never`
   workaround (needs a node reboot) is the smallest candidate mitigation.
3. Pod log: `no transport for peer on channel` (RCCL lazy connect, #48568).
4. `/jit-cache` write burst (already in the capture) - present means a lazy
   compile; absent makes a compile storm unlikely.
5. Rule out the ingress path (Slack #forum-psap 2025-12-17..2026-01-09: a
   healthy pod with zero tokens was an ingress/LB issue). Here it is already
   engine-side: py-spy showed EngineCore in `_wait_until_readable` inside
   `collective_rpc("execute_model")`.

Ruled out for the stall: the Rust frontend (it never touches the shm rings -
the warning is EngineCore <-> workers; /health is frontend-only either way)
and a shm-ring software deadlock (the message is a symptom; the ring recovers
on its own).

## 8. References

Jira (redhat.atlassian.net): RHAI-148096, RHAI-144096, RHAI-145639,
RHAI-154341, RHAI-146564, RHAI-147972, RHAI-147763, RHAI-137373, RHAI-116318,
RHAI-156325, PSAP-2468, OCPBUGS-126417, OCPBUGS-125791, RHEL-212421,
RHAIRFE-4083, RHAISTRAT-2606, RHAISTRAT-1946.

Upstream: vllm #53042, #50094, #67082, #48568, #48572, #54455, #54630, #57227,
#41530; ROCm/rocm-systems #15955, #12528, #14771.

Slack: #vllm-support 2025-06-12 / 2025-08-08 / 2025-11-06 / 2026-08-20 /
2025-05-16; #tmp-aipcc4038-performance-issue 2025-08-05; #accel-amd-kernel-team
2025-12-01 / 2025-12-10 / 2025-10-17; #rhoai-amd-mi300x-sharing 2025-08-20 /
2025-09-10 / 2025-10-08 / 2026-06-01; #recipes-autoconfig-squad 2026-12-14;
#forum-rhaii-release 2026-12-16/17; #forum-psap 2025-12-17; #speculators
2026-12-17; #forum-openshift-ai 2026-09-30.
