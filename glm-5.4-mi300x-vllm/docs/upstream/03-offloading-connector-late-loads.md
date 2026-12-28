# [vLLM] OffloadingConnector CPU tier: async loads lose the race to prefill recompute; sync_load_budget_bytes fixes it but defaults to 0

**Environment:** vLLM 0.34.1rc1.dev316+gd2bc78fe4 (ROCm), OffloadingConnector
via `--kv-offloading-size 1024` (1 TiB host tier), 8x MI300X, TP8.

## Symptom

The tier stores prompt KV eagerly (2.3 GB/s during prefill; TBs lifetime)
but almost never accelerates warm turns: `external_prefix_cache_hits_total`
was 0 of 4.06M queried tokens on a day of traffic, and per-request
`cached_tokens` is 0 even on byte-identical history replay. The scheduler
admits the request and prefill chunks start immediately; host-to-GPU DMA
completes afterwards (deferred lookups >10 s in 77% of cases), so the hit
arrives after the blocks were recomputed.

## Root cause and workaround

The connector has the exact knob for this, but it defaults to 0 (all loads
async): `kv_connector_extra_config.sync_load_budget_bytes` (read in
`vllm/v1/kv_offload/.../state.py`, enforced by
`OffloadingConnectorScheduler._reserve_sync_load`). A hit whose bytes fit
the per-step budget is loaded synchronously before the request is scheduled.

Validated with `sync_load_budget_bytes: 17179869184` (16 GiB ~ 335k tokens
per rank per step at ~50 KiB/token/rank):

| metric | default (0) | 16 GiB |
|---|---:|---:|
| external_prefix_cache_hits_total | 0 of 4.06M | 639,232 of 2.49M (25.7%) |
| bytes loaded back to GPU | 0 | 247.8 GB in 32 loads |
| load DMA rate | - | ~54.6 GB/s aggregate |
| sync-load step blocking | - | 4.53 s total, ~142 ms/load |
| warm-turn-2 TTFT p50 (8 sessions, 3-turn replay) | 234 s | 211 s |

**Ask:** default `sync_load_budget_bytes` to something non-zero for local
CPU/shmem tiers (or scale it with `cpu_bytes_to_use`), and document the knob.
We assume the 0 default exists because a synchronous in-step load halts the
engine if the backend stalls - reasonable for remote tiers, but for local
pinned shmem the DMA is ~55 GB/s and blocking is ~142 ms/load, a good trade.

## Second finding: DP>1 pins DP x tier of host memory

With `--data-parallel-size 8` and `--kv-offloading-size 1024`, the eight
co-located DP engines do NOT share `SharedOffloadRegion`; each connector
fell back to its own pinned (`pin_memory=True`) host allocation, and the
pod OOM'd in `torch.zeros(..., pin_memory=pin_memory)` at boot (8x the
tier in page-locked host memory). Dropping offloading under DP>1, or
splitting `cpu_bytes_to_use` per engine explicitly, is required.

**Evidence:** `experiments/baseline/results/gen48-realistic-traffic-syncbudget-20261228.json`
(warm replay with/without the budget); DP8 boot logs with the pinned-allocation
OOM tracebacks.

*Filed as [vllm-project/vllm#78569](https://github.com/vllm-project/vllm/issues/78569) on 2026-12-29.*
