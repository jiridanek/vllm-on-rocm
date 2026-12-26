# Lessons from the Qwen3.8-Flash-Next notes that GLM-5.4 had not applied (2026-12-26)

Source notes: `deploy/thinkingcap/` in the OpenShiftAI checkout (README.md,
PERFORMANCE-REALISTIC.md, PERFORMANCE-AITER-AB.md, PROBLEM-AITER.md,
BENCHMARK-RUN-LOG.md, INCIDENT-2026-11-08 and -11-09, 06-monitoring.yaml).
Those notes cover the ThinkingCap-Qwen3.8-Flash-Next FP8 deployment on 4x
MI300X (Nov 2026). GLM-5.4 borrowed many of the practices; below is what it
did **not** apply.

## Gaps found

| # | Qwen lesson | GLM-5.4 state | Action |
|---|---|---|---|
| 1 | **Estimator-off memory profile was revoked** after two runtime-JIT deaths (E4b, BENCHMARK-RUN-LOG) | both 1M manifests still set `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`; the load review noted the boot warning and ranked it low priority | documented as a risk in README; NOT changed (needs a restart + KV re-measure) |
| 2 | **Alert on scrape-down / target missing / process restart** (INCIDENT-2026-11-08/09; 06-monitoring.yaml) | no ServiceMonitor/PrometheusRule for glm-5-4 | added `manifests/07-monitoring.yaml`; applied to jdanek |
| 3 | **Warmup prompts carry a unique nonce** (13-warmup.sh) | `deploy/warmup-paths.py` had fixed prompts; a second run would hit the prefix cache instead of the fresh-prefill path | added a per-run nonce to the fresh-prompt steps |
| 4 | **Shared Triton cache is poisoned by structural experiments**; archive or clear between configs (E4/E6 notes) | one `glm-5-4-jit-cache` PVC across all experiments (DP8+EP8, TP8+EP8, MTP sweeps); no isolation rule | documented as a rule; not retroactively fixed; also a Mode B candidate |
| 5 | **`cached_tokens` unpopulated on the Qwen build; engine hit-rate line is a lifetime average** (RESULTS-load-matrix) | not documented in benchmarks/README.md | added to the measurement-protocol notes |
| 6 | **Warm the shapes that JIT'd on the first real request** (E7.5; 13-warmup.sh) | the 4 Triton kernels seen in the load review are still not in warmup | unresolved (needs a shape-attributed warmup); recorded |
| 7 | `--disable-custom-all-reduce` / `--mm-encoder-attn-backend TRITON_ATTN` were required on that image | not set on GLM; vision + AITER work, no custom-AR error in logs | not needed here (validated) |

## 1. The estimator-off risk (the one that can bite)

vLLM defaults `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`; both
`02-deployment-1m-fp8.yaml` and `02-deployment-1m-fp8-vision.yaml` set it to
**0**. Every worker warns at boot:

> CUDA graph memory profiling is disabled (VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0).
> Without it, CUDA graph memory is not accounted for during KV cache allocation,
> which may require lowering --gpu-memory-utilization to avoid OOM.
> Consider re-enabling it (the default as of v0.21.0).

The Qwen deployment's E4b arm made the same trade for **+16.2 % KV**
(7,329,516 -> 8,511,793 tokens at 0.92 util) and then revoked it the same day
after two engine deaths: an 18.6K-token first-touch request triggered a
7-kernel runtime Triton JIT burst, the ~4.1 GiB/GPU freed headroom was
consumed by the JIT allocations, a worker hit
`HSA_STATUS_ERROR_OUT_OF_RESOURCES` on its AQL queue, and after ~5 min of
shm_broadcast stalls the engine died with a `sample_tokens` RPC timeout
(BENCHMARK-RUN-LOG "E4 - memory headroom - REVOKED"; the same mechanism and
memory-headroom dependence is RHAI-148096). They went back to 7,329,516
tokens and called the trade "production safety over capacity".

GLM-5.4 has the same three ingredients: estimator off, runtime JIT still
possible (the 388.7 s AITER cktile build happened with this flag on), 8-way
concurrency, and a 1.42-1.45x KV pool. The load review saw the warning but
ranked it low priority ("no OOM occurred"). It has not been tested with the
estimator on.

What it would cost: Qwen measured +16.2 % KV from estimator-off
(7.33M -> 8.51M at the same util). If GLM's 1.49M-token pool (1.42x of 1M)
scales the same, estimator-on would be ~1.25-1.30M tokens (~1.2x) - still
enough for one 1M request, but this is an estimate, not a measurement.
Next step: one restart arm (default estimator-on, same 0.90 util), record
`GPU KV cache size`, run the 1M needle + a speculative-decode smoke, and
compare the headroom. Until then treat the flag as a known risk, not a tune.

## 2. Alerting

Qwen's 06-monitoring.yaml (ServiceMonitor + PrometheusRule) exists because
the 2026-11-08 ROCr hang and the 2026-11-09 preemption went unnoticed for
6-30 min. For GLM-5.4 neither a ServiceMonitor nor a PrometheusRule existed;
the two incidents we diagnosed (the AITER JIT stall, the KFD boot wedge) were
found from user traffic, not from an alert.

Added `manifests/07-monitoring.yaml`, adapted 1:1:
- `GLM54ScrapeDown`: `up{namespace="jdanek", service="glm-5-4"} == 0` for 2m
- `GLM54TargetMissing`: `absent(up{namespace="jdanek", service="glm-5-4"})` for 2m
- `GLM54ProcessRestarted`: `time() - process_start_time_seconds{...} < 180`

Applied 2026-12-26; `oc get servicemonitor,prometheusrule -n jdanek` shows
both. (The namespace in the manifest is jdanek, like the two 1M manifests;
adjust it if you install in another namespace.)

The Qwen notes also mention alerting on restartCount > 0 / Ready flips;
these three Prometheus rules are the equivalent.

## 3. Warmup nonces

Qwen's 13-warmup.sh: "Every prompt carries a unique nonce so nothing lands
in the prefix cache: warmed JIT, but honest (uncached) prefill."
GLM's `deploy/warmup-paths.py` used fixed prompts. On a second run in the
same pod (or after any request with the same text), step 1/2/2b/4/5/6 could
be served from the prefix cache and skip the very path the step exists to warm
(fresh prefill / extend). Fixed: the fresh-prompt steps now get a per-run
`[warmup <8 hex>]` prefix; steps 3a/3b keep a shared base so the
cached-prefix continuation still works.

## 4. Cache isolation between structural experiments

From E4/E6/E7.5: an EP run wrote kernels into the shared `TRITON_CACHE_DIR`
on the PVC; subsequent non-EP pods loaded mismatched cached kernels and hung
(then: archive the dir, fresh pod -> full JIT recompile ~10.5 min, all
healthy). Rule: experiments that change kernel selection (topology, EP/DP,
backend flags, spec-decode depth) must not reuse the same Triton cache
directory.

GLM-5.4 ran DP8+EP8, TP8+EP8, MTP 3/4/5/6 and AITER tuning on the one
`glm-5-4-jit-cache` PVC. No poisoning was observed, but no isolation rule was
written down either. Add this to the experiment checklist. It is also an
untested candidate for the still-open Mode B spin (retro Addendum 4):
Qwen's poisoning symptom was a hang after a topology change, ours was all 8
workers ~200 % CPU with no `/jit-cache` writes - different, but the cache is
the only shared state left unexamined.

## 5. Measurement-protocol notes

From RESULTS-load-matrix / BENCHMARK-RUN-LOG:
- `usage.cached_tokens` is not populated on that build -> use engine metrics
  (`vllm:prompt_tokens_cached_by_source`, `vllm:prefix_cache_hits_total`)
- the engine log line `Prefix cache hit rate: N%` is a lifetime average - take
  deltas around a run
- never load-test a pod that is not Ready; gate on a real `/health` 200
- report p50 and p95 and name the batching regime with every number
- report both a cached (production-like) and an uncached number; nonce
  prefixes measure the worst case.

GLM-5.4 already follows most of these (84-min load review; p50/p90/p95/p99;
batch regime in the benchmarks header; per-run nonce caveat). Checked on
GLM-5.4: `/v1/responses` does report `input_tokens_details.cached_tokens`
(4544 on the warmup cached-prefix step), while chat-completions `usage` has
no cached field; the lifetime-average caveat is now in benchmarks/README.md.

## 6. Still open: the JIT shapes from the load review

The load review (`docs/load-review-2026-12-26.md`) recorded four
`Triton kernel JIT compilation during inference` warnings on the first real
requests after boot (`_cp_gather_indexer_quant_cache_kernel`, `_sparse_mla`,
`_pack_valid_rows`, `_sparse_mla_reduce`) and recommendation #5 ("add the
first request's shapes to warmup"). That is the same class of gap Qwen's
13-warmup.sh exists for. The request payloads that triggered them are not
attributable from the vLLM log (access log has no token counts), so this is
still open. It is a latency spike, not a stall.

## Not gaps (checked)

- PriorityClass: GLM uses `gpu-high-priority`; Qwen's `low-priority` was
  preempted twice. (Qwen's own incident follow-up said to ask for a higher class.)
- Let's Encrypt TLS + the router-SA externalCertificate RBAC: GLM has
  06-tls-letsencrypt.yaml.
- `--disable-custom-all-reduce` and `--mm-encoder-attn-backend
  TRITON_ATTN`: only needed on the Qwen image; GLM's AITER+vision config
  runs without them and logs no custom-AR error.
- Prefix caching / client prompt stability: the load review's 99 % external
  prefix hit confirms the DSH prompt is byte-stable; no change.
- Persistent Triton cache: glm-5-4-jit-cache PVC + `deploy/warmup-paths.py`
  after boot.
