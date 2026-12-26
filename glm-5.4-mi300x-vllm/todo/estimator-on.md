# Restore the CUDA-graph memory estimator (`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`)

**Status:** untested · **Priority:** P2 · **Lever:** manifest env (restart)

**Evidence:** `../docs/lessons-from-qwen-3.8.md`; `../README.md` memory-headroom risk

## Hypothesis

Both 1M manifests set the estimator off. That leaves CUDA-graph memory unaccounted for in the KV allocation (boot warning) and is the same risk that led Qwen to revoke its +16% KV arm (HSA OOR). Turning it on should trade some KV capacity for a safety margin.

## Experiment

1. One restart arm with the default estimator (remove `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`), same 0.90 utilization.
2. Record the new `GPU KV cache size` / `kv_cache_size_tokens`, then run the 1M needle test and a speculative-decode smoke.
3. Compare headroom and any startup/timing change against the current 1.49M pool.

## Pass criteria

- boot succeeds and the 1M path passes
- KV pool is still >=1.05M tokens
- no OOM/HSA error after a runtime JIT

## Notes

- Qwen measured -16.2% KV with the estimator on (7.33M -> 8.51M when off); if GLM scales similarly the pool could be ~1.25-1.30M tokens.
- A safety change, not a throughput mitigation; do not combine with gpu-memory-utilization.md in the same arm.
