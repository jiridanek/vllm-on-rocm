# Retrospective: GLM-5.4 engine stall = AITER lazy JIT build (2026-12-26)

## Symptom

Random ~6-minute full-engine stalls on glm-5-4 (8x MI300X, TP8, FP8): zero tokens
while /health stays 200; EngineCore logs 'No available shared memory broadcast
block found in 60 seconds. This typically happens when some processes are hanging
or doing some time-consuming work (e.g. compilation, weight/kv cache quantization).'
every 60 s, then silent self-recovery. Client streams idle-timeout at 300 s and
the immediate retry is fast.

## Timeline (UTC; pod glm-5-4-8df89ff77-ccw2g, started 11:49:34Z)

| Time | Event |
| --- | --- |
| ~11:40-11:47 | Previous pod (z5bvv) stalls; SIGKILLed mid-stall before forensics |
| 11:59:20 | Single benign warning during boot graph capture |
| 13:03:34 | Request resolves aiter fused_moe default-heuristic config (M=304, N=128, K=6144, E=256, topk=8, per_1x128) |
| 13:03:40.7 | Worker TP4 starts building module_gemm_a8w8_blockscale_cktile (FileBaton; 7 peers wait) |
| 13:04:41-13:09:42 | Six 60-s reader-warnings from EngineCore |
| 13:10:09.4 | aiter logs 'finish build [...], cost 388.7s'; 128 MB .so installed; all 8 workers import it |
| 13:10:10-21 | Three dropped client streams auto-aborted |
| 13:10:30 | Retry (72,320 cached + 45 new tokens, 99.9% prefix hit) completes in ~12 s |

## Root cause

First-use, module-level lazy JIT build of aiter's CK-Tile FP8 blockscale GEMM blob
(module_gemm_a8w8_blockscale_cktile). The module .so was absent from
AITER_JIT_DIR=/jit-cache/aiter/jit because the previous pod's identical build was
SIGKILLed before the atomic install. The blob generation covers the full CK-Tile
candidate registry (not per-shape), so one build serves every (M,N,K).
163 kernel objects, 26,191 CPU-seconds of hipcc at 68.8x average parallelism
(peak 89), median 149 CPU-s per object -> 388.7 s wall; 652 files written to the
PVC exactly spanning the stall (13:03:45-13:10:09). One rank builds under a
FileBaton while 7 wait; EngineCore blocks reading worker responses
(vllm MessageQueue._wait_until_readable, shm_broadcast.py:878 - the reader-side
60-s warning) inside collective_rpc('execute_model').

Shaping config: AITER_BYPASS_TUNE_CONFIG=1 routes MoE to default heuristics
(into this GEMM family); VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 (manifest) let
the 389-s step survive instead of tripping the 300-s default RPC timeout.

## Evidence

- /jit-cache mtime burst: 320 .cpp + 160 .cuh + 163 .o + .so + ninja, 13:03:45-13:10:09Z.
- .ninja_log: 164 tasks, 380.9 s wall, 26,191 CPU-s, avg concurrency 68.8, peak 89.
- py-spy: EngineCore spins in spin_until_readable <- collective_rpc.wait_for_response;
  idle workers spin in acquire_read (both confirmed live on pids 239/547).
- /metrics: prompt_tokens_cached_by_source{host}=0 (CPU offload tier never used);
  TTFT histogram carries exactly 3 requests in the 160-640 s bucket (the victims).

## Ruled out

- CPU KV-offload reload: host tier supplied 0 cached tokens; warm 410k-token reload ~3.4 s.
- Frontend not draining: the blocked channel is EngineCore<->TP-workers (worker_response_mq);
  the Rust frontend kept serving /health and access logs throughout.
- Deadlock: self-recovery, the warning text itself names compilation, mtime evidence.
- The alleged second hang (12:05-12:12Z) never happened on this pod: pod log shows
  normal traffic then; earlier notes confused CET/UTC.
- Boot 7-min tp:0->ep:0 communicator gap: SOLVED - the same KFD workqueue
  wedge described in Addendum 2; never was RCCL. Post-reboot boot:
  tp:0 -> ep:0 in 0.7 s, model load 141.9 s - the fast path is real.

## Addendum 3 (2026-12-26 evening): the vllm-rs swap failure and the vendor-rust lesson

The surgical #69671 backport (vllm-rs built from upstream da11057e + the
one-function patch) passed every protocol audit (byte-identical Python
launcher vllm/v1/utils.py and vllm/v1/engine/core.py; matching CLI) but
crashed at boot:

    the Rust frontend cannot serve multimodal input for model ...
    (model_type glm_loop); pass --language-model-only, or
    VLLM_USE_RUST_FRONTEND=0

Cause (deeper audit: docs/vllm-rs-vendor-audit.md): multimodal support
needs TWO gates which the still-unmerged GLM-5.4 PR vllm#77220 adds and
the base lacks - a MODEL_TYPE_ALIASES entry ("glm_loop" -> "glm5_next")
in rust/src/chat/src/multimodal/models.rs, and a renderer selected with
multimodal=true for glm_loop (renderer/selection.rs GLM_LOOP_MODEL_TYPE
+ backend/hf.rs with_multimodal match). The vendor binary embeds the
same public smg pin (f23bf08) - the only difference was these three
Rust hunks. (An earlier check that the GLM PRs touch no Rust files was
wrong: gh pr diff returned empty and was misread.)

Lesson: when replacing a vendor binary, audit the model-support
registrations (renderer/multimodal registry by model_type), not just the
IPC protocol surface.

Resolution (2026-12-26 22:15Z): rebuilt vllm-rs with the three #77220
hunks + #69671 -> digest 95b8fe83... -> deployed; renderer=glm5_next;
function_call_output-with-image returns 200; warmup 10/10.

## Addendum 2 (2026-12-26 evening): the KFD boot-stall wedge

During the vllm-rs fix rollout, the fresh pod stalled even earlier than
tp:0 - at the very first GPU open - with the kernel stack
`kfd_open -> kfd_create_process -> __flush_workqueue`, zero bytes read,
and the hung-task detector firing every 122 s. The trigger is teardown
work from the previous pod (graceful 120 s teardown did NOT avoid it),
the KFD registry was clean, node disks idle. GPU reset (8x FLR) did not
release the wedge; a node reboot did (fresh KFD state -> clean ~4-5 min
boot). Full playbook and ladder: README section "Boot stalls: KFD
workqueue wedge".

## Instrumentation gaps (now closed)

- py-spy 0.4.4 staged at /modelcache/bin/py-spy (model PVC, survives pod restarts).
- capture-hang-forensics.sh: py-spy dumps (2 rounds, 45 s apart), /jit-cache
  write-burst snapshot (instant lazy-compile tell), rocm-smi, per-thread wchan.
- hang-watcher.sh: polls the stall signature and auto-captures, read-only, 12-h cap.

## Mitigations (ranked)

1. Done by this incident: the module .so is built and persistent on the PVC; this
   exact stall cannot recur for this module unless arch/flags change or cache is wiped.
2. Prebuild at image build: PREBUILD_KERNELS=1 (setup.py) or
   aiter/utility/pretune.py module_gemm_a8w8_blockscale_tune (live GPU), or compile
   the module into the image (radiance recipe pattern).
3. Boot warmup must include cached-prefix prefills, not only fresh prompts
   (vllm#67083/#68022: extend-path kernels compile on the first cached-prefix hit).
4. Consider AITER_BATON_TIMEOUT=7200 (AMD GLM recipe) so a slow build cannot
   expire the baton and serialize 8 rebuilds.
5. Keep AITER_JIT_DIR on the persistent volume and aiter flags identical across
   rollouts (arch/flag changes invalidate the .so).

## References

- aiter v0.1.29.post1: jit/core.py build_module/mp_lock, csrc/ck_gemm_a8w8_blockscale/
  gen_instances_cktile.py, docs/jit_cache.md; PR #1667 (AITER_BYPASS_TUNE_CONFIG),
  issue #4788 (bypass restores correctness for GLM-FP8 tuned rows).
- vllm #68022 / PR #67083 / PR #68116: prefix-cache-hit prefill JIT stall and
  extend-path warmup; shm_broadcast.py:878 = reader-side warning site (v0.34.0).
- AMD GLM-5.3 MI300X serving guide: 30-45 min cold JIT boot, AITER_BATON_TIMEOUT=7200,
  stale-baton recovery (rm build/lock_<module> + module dir).

## Post-script (2026-12-26): two distinct stall modes

The build-dir birth time (13:03:40.743 UTC, immutable) proves the earlier
z5bvv stall never created an aiter build directory, and FileBaton.wait()
sleep-polls (0.2 s) rather than spinning - so the record holds two distinct
failure modes:

| Dimension | Mode A (ccw2g, 13:03-13:10 UTC) | Mode B (z5bvv, 11:40-11:47 UTC) |
| --- | --- | --- |
| PVC trace | 652 files + 128 MB .so created | zero /jit-cache births Dec 25 23:36 - Dec 26 13:03 |
| Worker CPU | 1 builder + 7 sleeping FileBaton waiters | all 8 workers ~200% CPU |
| Cause | confirmed: first-use cktile build (AITER_JIT_DIR shadows the wheel's prebuilts) | open: lockstep native spin - suspects: custom Lamport all-reduce polling, RCCL, hipStreamSynchronize active-wait on a wedged kernel, CPU-offload worker contention |
| Status | resolved on this PVC | watcher-armed; py-spy --native validated |

Mode B notes:

- The host=0 offload metric only exonerates the CPU tier for Mode A.
- Mode B's spin is almost certainly in native frames; plain py-spy dumps
  would stop at the same generic Python C-extension boundary. `--native`
  was validated in-container (unwinds through libhsa-runtime64.so and
  libamdhip64.so), and capture-hang-forensics.sh runs it with a plain
  fallback.
- If Mode B recurs, the watcher's native stacks are the decisive artifact.

Wheel-seeding verdict (checked 2026-12-26): the wheel's cktile .so (172
instance names, dual-arch) and the runtime-built one (403 names) are
different registries - 351 names in the runtime build are absent from the
wheel, including the large-tile 128x128x128...16x16x64 variants the dispatch
can select, while the wheel carries 120 names ours lacks (16x16x128
pipeline variants). Seeding the wheel binary into AITER_JIT_DIR would trade
a one-time 389 s build for runtime kernel-lookup failures. Fresh-cluster
prebuild must use the runtime's own generator (pretune Job or
PREBUILD_KERNELS=1 at image build), not the wheel binaries.

## Addendum 4 (2026-12-26 late): external evidence

Slack / Red Hat Jira / upstream research is collected in
`docs/stall-research-2026-12-26.md`. It corroborates Mode A (RHAI-148096: the
same runtime-JIT signature on MI300X, ~5 min shm_broadcast stalls) and
supplies the candidate mechanisms for the still-open Mode B: KFD userptr queue
eviction (rocm-systems #15955/#12528, CVE-2026-89811), RCCL lazy channel
connect (vllm #48568, fix #48572 unmerged), Triton JIT/autotune. Slack has no
report of this incident, or of GLM-5.4 on MI300X. Live measurements on thr97:
KFD evicted_ms = 0 for all 8 workers x 8 devices at idle; THP = [always];
Shmem 1.01 TiB for the 1024 GiB KV-offload flag = 1.01x, so upstream #53042's
1.92x over-allocation does not apply after #50094.
