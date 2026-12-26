# Explicit NUMA binding for workers

**Status:** untested · **Priority:** P2 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/load-review-2026-12-26.md` (boot: 'Automatic NUMA binding unavailable ... starting unbound'); v0.34 `--numa-bind-nodes` / `--numa-bind-cpus`

## Hypothesis

Host-tier KV offload lives in DRAM; an unbounded worker may pay remote-NUMA latency for host-cache loads. Binding each worker to its GPU's NUMA node could lower lookup latency (77% of async lookups >10 s in the review).

## Experiment

1. Find node topology and GPU-to-NUMA mapping; check whether `numactl` exists in the image and why auto-binding reported unavailable.
2. Try explicit `--numa-bind-nodes` (one per visible GPU) or `--numa-bind-cpus`.
3. Measure `kv_offload_lookup_async_delay_seconds`, host-tier load latency and steady decode tok/s.

## Pass criteria

- host-tier lookup latency drops; throughput improves or is neutral
- no boot failure from a strict bind

## Notes

- The warning in the log may mean detection failed (e.g. no numactl); explicit flags could fail loudly.
- Only if the diagnostic shows the host tier is used; 22:42-22:55Z was a miss, not slow reload.
