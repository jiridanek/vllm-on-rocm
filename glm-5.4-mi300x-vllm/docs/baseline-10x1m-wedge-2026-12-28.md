# 10x1M baseline: engine deadlock, not slowdown (2026-12-28)

The 10-stream, 1M-token-context baseline on generation 30 did not merely get
slow: it **deadlocked the engine permanently** and returned empty 200
responses to all ten clients after ~10.5 minutes. `/health` stayed green
throughout (frontend-served), so the outage is invisible to probes.

## Observed sequence (UTC)

| time | event |
|---|---|
| 03:19:52 | 10 concurrent chat completions submitted (distinct 1.017M-token prompts, max_tokens 256) |
| 03:19-03:26 | KV usage ramps to 98% with 4 concurrent 1M prefills; 6 requests queue (reason=capacity); 862 GB written to the host tier; external tier queries 4.1M |
| 03:26:51 | frontend auto-aborts one request "due to dropped stream" |
| 03:26:55 | frontend stats: one request finished with 102,682 tok/s prompt tput (host-tier reload); running 4, waiting 6 |
| 03:27:05 | prompt and generation tput both 0.0 - progress stops; container log freezes here (both python and Rust log pipelines stop writing while request serving continues) |
| ~03:30:23 | all ten client streams close with HTTP 200 and empty bodies (~631 s elapsed) |
| 03:31 onward | engine wedged: new requests hang (http=000 after 60 s), gauges frozen at running=4 / waiting=6 (capacity), workers spin at ~296% CPU, EngineCore at 42% |

Engine counters during the whole run: `prompt_tokens_total` and
`generation_tokens_total` never moved - the requests were aborted before any
of them completed.

## Stacks (py-spy, captured while wedged)

**EngineCore (pid 779, MainThread, active):** spinning in
`sched_yield` inside `shm_broadcast.MessageQueue.spin_until_readable`
<- `MultiprocExecutor.collective_rpc.wait_for_response` <-
`EngineCoreProc._handle_inputs_while_waiting` <- `EngineCore.step_with_batch_queue`.
The engine is waiting forever for a worker collective response.

**Worker TP0 (pid 1078, MainThread, active):** blocked in an RCCL allReduce
launched by `fused_allreduce_rms_norm` <- `DeepseekV32DecoderLayer.forward`
<- `GlmLoopROCmModel.forward` <- `GPUModelRunner.execute_model`, inside a hip
call under `NCCLLibrary.ncclAllReduce`.

**Worker TP3 (pid 1084, MainThread, active+gil):** still inside
`SparseAttnIndexer.forward_hip` <- `DeepseekV32MLAAttention.forward` for the
same forward pass - i.e. the ranks desynchronized mid-layer: TP3 has not
reached the collective the other ranks are waiting in.

## Diagnosis

Under 4 concurrent 1M prefills the KV pool hit 98% and the ranks diverged
inside a decoder layer: TP3 stuck in the Triton sparse-MLA indexer
(`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`) while the other ranks entered the
layer's TP allReduce. The allReduce can never complete, the EngineCore spins
in `shm_broadcast` waiting for the collective RPC, and the scheduler state is
frozen (4 running + 6 waiting-capacity forever). This is the same family as
the documented "No available shared memory broadcast" stall
(hang-watcher target), now reproduced deterministically by load: **10
concurrent 1M-context requests**.

Secondary finding: the log pipelines (python EngineCore and RustFrontend
alike) froze at the wedge point while request serving continued - so
`oc logs` shows nothing from the hang itself; py-spy is the only window.

## Consequences for the mitigation plan

- The 10x1M scenario must be treated as a **reliability** problem, not a
  throughput problem: the engine deadlocks and stays dead until restart.
- Mitigation candidates, in order:
  1. Prevent 4 concurrent 1M prefills (the admission that led to 98% KV and
     the desync): lower the effective concurrent-prefill exposure, e.g.
     `--max-num-batched-tokens` 4096, or scheduler watermark tuning.
  2. Disable the Triton sparse-MLA indexer (`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=0`)
     as an arm - TP3 was stuck inside it.
  3. The already-planned long-prefill threshold arms (512-1024, no adaptive)
     change chunk cadence and may avoid the desync.
- The 200k measurements are unaffected: 10x200k completed cleanly (waves of
  4-6 prefills, zero preemptions), so the failure emerges between 200k and
  1M per stream.

## Recovery

The wedged workers are in R state (userspace spin), so SIGKILL applies after
the executor's 135 s window (gen 31 carries `284d71b`), but their VRAM goes
kernel-side: expect one more ~30 min KFD drain wedge on the next boot
(documented in restart-instrumented-2026-12-28.md). Node reboot stays the
fallback fast path if the drain misbehaves.

## Artifacts

- `../experiments/baseline/results/base-10x1m-distinct-20261228.json` (+
  `.metrics.jsonl`) - client records and the metric timeline through the run
- `../experiments/baseline/results/wedge-forensics/` - py-spy dumps
  (EngineCore 779, TP0 1078, TP3 1084) and the gauges snapshot

## Related

- [stall-research-2026-12-26.md](stall-research-2026-12-26.md) - the earlier
  stall research and the "No available shared memory broadcast" signature
- [restart-instrumented-2026-12-28.md](restart-instrumented-2026-12-28.md) -
  the shutdown/wedge mechanics of pod restarts
