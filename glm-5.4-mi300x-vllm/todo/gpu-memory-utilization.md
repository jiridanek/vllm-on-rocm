# Raise `--gpu-memory-utilization` from 0.90 to 0.94-0.95

**Status:** untested · **Priority:** P2 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/load-scaling-evaluation-2026-12-26.md`; `../docs/lessons-from-qwen-3.8.md`

## Hypothesis

At 0.90 the KV pool is 1.49M tokens. Each extra 0.01 of the 192 GiB/GPU budget is ~1.9 GiB = ~38K tokens, so 0.94-0.95 could add ~150-200K tokens. More KV could admit more concurrent streams, but this is untested and collides with the estimator-off risk.

## Experiment

1. Only after or alongside estimator-on; raise to 0.94 then 0.95 and record `kv_cache_size_tokens`.
2. Run the 1M needle test, a 200-token decode smoke, and the 8-way concurrency benchmark.
3. Watch for OOM/HSA errors after runtime JIT.

## Pass criteria

- KV pool grows as expected
- no OOM after JIT; throughput and 1M pass unchanged

## Notes

- With `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`, CUDA-graph memory is not accounted for, so this can tip into HSA OOR (Qwen revoked a +16% KV arm for that).
- Extra KV does not fix prefill interference.
