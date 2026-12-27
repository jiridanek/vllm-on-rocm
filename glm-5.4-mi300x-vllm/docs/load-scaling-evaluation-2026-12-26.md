# vLLM vs llm-d load scaling: evaluation of the architecture write-up (2026-12-26)

Evaluated a pasted write-up about how standalone vLLM V1 behaves under
increasing load, what llm-d's EPP / Flow Control changes, and what that means
for the GLM-5.4-FP8 setup. Checked against the deployed pod and its source,
the load measurements in this repo, and current llm-d docs.

State checked: `glm-5-4` pod thr97, vLLM `0.34.1rc1.dev316+gd2bc78fe4`, Rust
frontend (`data_parallel_size 1`, `engine_count 1`), 2026-12-26 ~23:35 CET.

**Verdict:** the architecture map is sound; one behavioural claim is
contradicted by our measurements, two are stated more strongly than their
defaults allow, one is stale upstream API wording, and the concurrency table
is an arithmetic KV envelope, not a measured capacity.

## What checks out

- **Admission control.** `--max-num-queued-reqs` and
  `--max-num-queued-tokens` exist in the deployed vLLM and are forwarded in the
  Rust frontend's args JSON (`max_num_queued_reqs`, `max_num_queued_tokens`).
  The Python path is `AsyncLLM.check_admission`; the Rust frontend binary
  carries `vllm_llm::admission` (`AdmissionGuard`, `with_admission_limits`).
  Rejection is HTTP 503; `/metrics` exposes
  `vllm:admission_rejections_total{model_name,reason}` (currently both
  reasons 0). Semantics in 0.34: `max_num_queued_reqs` caps in-flight
  (waiting+running; a request with n>1 counts n); `max_num_queued_tokens`
  caps the prompt tokens of requests still in prefill and is deliberately
  conservative (full prompt_len, no prefix/progress credit).
- **Defaults are unbounded.** `SchedulerConfig.max_num_queued_reqs` and
  `max_num_queued_tokens` default to `None`. The 84-minute run had
  `admission_rejections_total = 0`, mean waiting 16.85, max 53, 97/637 (15.2%)
  client aborts and 79% of e2e time in queue. That is the unbounded-queue
  regime the write-up describes.
- **KV arithmetic.** Live `vllm:cache_config_info`: `kv_cache_size_tokens =
  1,490,927`, `num_gpu_blocks = 23,664`, `block_size = 64`,
  `kv_cache_max_concurrency = 1.4219`. README's profiling number is
  1,491,494. A 1,048,576-token stream needs 1.05M tokens; two need 2.10M,
  more than the 1.49M pool, so one full 1M stream leaves ~442K for smaller
  peers. The 1024 GiB host tier is 2,838,309 tokens (~1.9x GPU pool), not
  ~2.6M; it is a prefix cache, not active-decode capacity.
- **8 streams is a software cap.** `--max-num-seqs 8` x 6 MTP positions = the
  48-token graph ceiling. Raising to 16 needs `cudagraph_capture_sizes` to 96
  (multiples of 6). Measured: the 8 decode graphs cost 0.80 GiB/GPU, ~6 s
  capture. `--max-model-len` does not reserve 1M tokens per slot.
- **llm-d mechanics** (docs): the `flowControl` feature gate is off by
  default; `utilization-detector` uses a 50 ms telemetry scrape and
  `queueDepthThreshold` / `kvCacheUtilThreshold`; `concurrency-detector` is
  the open-loop alternative for bursts; 429 carries
  `x-llm-d-request-dropped-reason: rejected-saturated` or
  `rejected-ttl-expired`; 503 is returned for graceful drain; per-band
  `maxRequests` / `maxBytes` and TTL exist; the KEDA + EPP metrics paths
  (in-flight, queue depth, pool saturation, token/SLO-aware) exist. WVA is
  deprecated (v0.9.0 last), KEDA + EPP metrics is the replacement.
- **The multi-frontend caveat is real but does not apply here.**
  vllm#65265 (open, 2026-11-03) says `--max-num-queued-tokens` is enforced
  per API-server process, not summed across spawned API servers, while
  `--max-num-queued-reqs` uses shared counters; the fix (PR #65266) was still
  open. We run one Rust frontend, DP=1, engine_count=1.

## Corrections

### 1. Chunked prefill does not avoid multi-second freezes here

The write-up says V1 "prioritizes active running decodes ... active streams
avoid multi-second prefill freezes". In 0.34 the scheduler starts with
`# First, schedule the RUNNING requests.`; an in-progress chunked prefill is
itself a running request, so there is no separate decode priority. What
chunked prefill bounds is the work added to one step (chunk <= 8192 tokens),
not the step time.

Measured on this pod:

- controlled probe: decode 128 tokens at 50.4 tok/s baseline, 11.3 tok/s while
  one 61,078-token uncached prompt is prefilled (4.5x on the **whole-stream**
  metric); TTFT 4.05 -> 4.90 s, decode 2.52 -> 11.28 s; 9 of 29 chunks arrived
  before the prefill finished. Baseline was busy (4-8 running), so the ratio
  is the paired result, not an absolute. The 128-token decode finished after
  the 14.15 s prefill, so 11.3 includes the fast post-prefill tail and is not
  an in-overlap rate; the true overlap rate is not recoverable from the
  summary (see `prefill-interference-2026-12-26.md` and
  `../tests/prefill_overlap_probe.py`).
- load review: 391.9 -> 7.5 gen tok/s in the storm, ext prefix hit 98.6% ->
  10.9%, 3.29% of inter-token gaps >1 s (39 >2.5 s, max 5 s), prefill p95
  53.1 s, p99 105.8 s.

This contradicts the sentence and matters: our failure mode was prefill
interference, not queue depth.

### 2. Fairness and priority bands are opt-in, not defaults

With `flowControl` enabled the defaults are `global-strict-fairness-policy`,
`fcfs-ordering-policy` and `utilization-detector` - "explicitly designed to
mimic legacy, non-flow-control behavior (Strict FCFS)". A round-robin
fairness policy, InferenceObjective resources and per-band limits must be
configured. The 100 / 0 / -10 priorities are an example manifest, not
defaults. So "a 20-subagent fan-out cannot starve an interactive turn" only
after that config exists.

### 3. `PreemptionMode.RECOMPUTE` is stale API wording; preemption is not our failure

No `PreemptionMode` symbol (and no `--swap-space`) exists in the installed
0.34 package. The behaviour is still recompute: `_preempt_request` sets
`num_computed_tokens = 0` and prepends the request to `waiting`; for FCFS the
victim is `self.running[-1]`. In the 84-minute run
`num_preemptions_total = 0`; KV peaked at 99.9% but the engine never
thrashed. Admission before KV exhaustion is also guarded by
`scheduler_reserve_full_isl = True` (default). Do not go looking for
preemption for our failure.

## Numbers that are projections, not measurements

- The 16-32+ concurrency table is arithmetic on 1.49M tokens and is
  internally consistent. It is a KV-capacity envelope, conditional on raising
  `--max-num-seqs` and capture sizes; nobody has run >8 concurrently.
  Measured: 8-way sustained decode 328.8 tok/s aggregate (200-token streams)
  vs 66.7 single-stream; healthy load windows 360-460 gen tok/s at 7.2-7.7
  running, max 575. "~450-500 at 8" is top of the observed range; "16 halves
  per-stream to 28-35" is an extrapolation. And larger batches would inherit
  the same prefill interference unless that is fixed.
- `gpu_memory_utilization 0.90 -> 0.94-0.95` is 7.7-9.6 GiB/GPU = ~150-200K
  tokens at 50.8 KiB/token/rank by arithmetic only. It is untested, and it
  collides with a known caveat: `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`
  (the boot warning says CUDA-graph memory is not accounted for in the KV
  allocation; Qwen revoked its +16% KV arm after HSA OOR deaths). Re-check on
  a boot before relying on it.
- `--disable-extensible-kv-cache` is set deliberately: README says it adds a
  layout requirement and startup risk for no measured gain. "Enable
  extensible KV" is not free headroom.
- The 50.8 KiB/token/rank and 72.2 GiB/GPU KV figures are consistent with
  the live pool (1.49M tokens) but are not recorded in earlier repo docs -
  treat them as derived, not measured here.

## Omitted, and most relevant to us

vLLM 0.34 has the knobs aimed directly at our measured problem:

- `--long-prefill-token-threshold` (default 0 = off), with
  `--long-prefill-token-threshold-adaptive` (default false): caps a long
  prompt's chunk per step so it cannot starve other requests.
- `--scheduler-reserve-full-isl` (default true), `--watermark` (0.0),
  `--max-num-active-seqs` (admission can be limited below `max_num_seqs`,
  which still sizes the runner/graphs).

None are mentioned in the write-up. `--max-num-active-seqs` only decouples
admission from the runner/graph sizing; it does not avoid extending capture
sizes when going to 16 active sequences.

With one replica, llm-d has nothing to route between: prefix-affinity and
"no-regret" pod choice are moot. Flow Control would still give admission,
priority and TTL, but the gate must be enabled and the policies/objectives
configured, and EPP+gateway added; it does not stop a 230-430k cold prefill
from slowing decoders inside the pod. `--max-num-queued-reqs` is the cheaper
first step (503; clients need backoff), but it caps count, not prefill cost.

## Candidate implementation steps (NOT started; awaiting go-ahead)

1. Measure `--long-prefill-token-threshold` (e.g. 2048/4096, adaptive on)
   with `tests/prefill_overlap_probe.py`; the deployment is busy, so wait for
   an idle window or record running/waiting alongside. The legacy
   `tests/prefill_interference.py` is tail-biased and should not be used for
   the decision. A rollout triggers a
   cold-prefix storm (and has hit the KFD boot wedge before), so budget for it.
2. Re-test larger `--max-num-batched-tokens` (16k/32k) - load-review
   recommendation #2 still open.
3. `--max-num-queued-reqs` ~16-20 (with client backoff) to turn the
   8 running / 9-14 waiting idle-timeout churn into fast 503s.
4. `--max-num-seqs 16` + capture sizes to 96: measure aggregate and per-stream
   tok/s, and whether the pi-ai 300 s idle timer still fires.
5. Optional later: llm-d EPP flow control when a second replica exists or
   fairness/TTL is a real requirement.

## Sources / evidence

- `docs/load-review-2026-12-26.md`, `docs/prefill-interference-2026-12-26.md`,
  `README.md` (concurrency section).
- Deployed source read in the pod: `vllm/v1/core/sched/scheduler.py`,
  `vllm/v1/engine/async_llm.py`, `vllm/config/scheduler.py`, `/metrics`.
- llm-d docs: flow-control, flow-control-tuning, router/flow-control,
  autoscaling, epp-http-headers.
- https://github.com/vllm-project/vllm/issues/65265 (open),
  https://github.com/vllm-project/vllm/pull/65266 (open).
