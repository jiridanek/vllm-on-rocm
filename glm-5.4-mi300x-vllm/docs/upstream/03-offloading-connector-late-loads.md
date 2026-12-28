# [vLLM] OffloadingConnector CPU tier: async loads arrive after prefill has recomputed the blocks

**Environment:** CPUOffloadingSpec / OffloadingConnector, 1 TiB host tier
(`--kv-offloading-size 1024`), same deployment.

**Symptom:** the tier stores prompt KV eagerly (2.3 GB/s during prefill;
3.25 TB lifetime) but almost never accelerates warm turns:
`external_prefix_cache_hits_total` is 1.4M of 12.9M queried tokens (11%),
and per-request `cached_tokens` is **0** even on byte-identical history
replay. The engine schedules prefill chunks immediately; host-to-GPU DMA
completes afterwards (deferred lookups took >10 s in 77% of cases in our
earlier production analysis).

**Evidence:** `tests/realistic_traffic.py` 3-turn run with exact history
replay: `cached_tokens min/p50/max = 0/0/0` on every follow-up turn, TTFT
p50 234 s vs the 4-10 s (or 0.4 s in-pod) seen when blocks are still
GPU-resident. Aggregate `kv_offload_load_bytes_total` = 596 GB - loads DO
happen, just too late to spare recompute. The connector exposes no
synchronous per-step load budget knob in this build
(`offloading_connector.py` has no sync/budget/per_step parameter).

**Asks:**
1. Block prefill recompute on matched host-tier blocks, or expose a
   synchronous per-step load budget so hits load within the same step
   (host reload runs at ~200k tok/s vs ~5.3k tok/s cold prefill - a 38x
   win being left on the table).
2. At minimum, document the async-promotion race in the connector docs.
