# GLM-5.4 mitigation backlog (2026-12-27)

One markdown file per mitigation experiment, collected after the
2026-12-26 prefill-starvation storms and the ECONNRESET episode. **P1 was
implemented 2026-12-27 (Deployment gen 29): long-prefill threshold (partial
pass), max-num-queued-reqs (pass) and the DSH prompt-context cap (new ptc
sessions) are live; the queue alert is live; the host-tier probe ran but the
diagnosis is still open. Results: `../experiments/p1/RESULTS-2026-12-27.md`.**
Everything else is untested. They are ideas, not findings.

The first five came from `../docs/load-scaling-evaluation-2026-12-26.md`; the
rest were added from the load review, the Qwen-3.8 lessons, the fragmentation
measurements, the stall retrospective and the live GLM-5.3 deployment
comparison. When an experiment ends, record the result in its file, and move
anything that failed into `../README.md` -> "What did not work".

## Start here (P1)

| File | Lever | What it tests |
| --- | --- | --- |
| [long-prefill-token-threshold.md](long-prefill-token-threshold.md) | vLLM flag | Cap one long prompt's chunk per step; the knob built for our 4.5x prefill interference |
| [max-num-queued-reqs.md](max-num-queued-reqs.md) | vLLM flag | Fast 503 admission instead of an unbounded 300 s wait |
| [prompt-context-cap.md](prompt-context-cap.md) | client | Cap/compact the 226.7K-average (329K observed) prompt |
| [diagnose-host-tier-miss.md](diagnose-host-tier-miss.md) | measurement | Why external prefix hit collapses from 99.7% to 0-45% |
| [wait-alert.md](wait-alert.md) | ops | `Waiting/Deferred > 10 for 1 min` alert (currently missing) |

## P2

| File | Lever | What it tests |
| --- | --- | --- |
| [larger-max-num-batched-tokens.md](larger-max-num-batched-tokens.md) | vLLM flag | 16k / 32k token budget instead of 8192 |
| [max-num-queued-tokens.md](max-num-queued-tokens.md) | vLLM flag | Prefill-backlog (TTFT) cap |
| [max-num-seqs-16.md](max-num-seqs-16.md) | flags + graph capture | Raise the 8-sequence software cap, captures to 96 tokens |
| [prewarm-prefixes.md](prewarm-prefixes.md) | ops | Rebuild the host prefix tier after boot / rollout |
| [priority-scheduling.md](priority-scheduling.md) | flag + client field | Interactive turns before background work |
| [numa-binding.md](numa-binding.md) | vLLM flag | Bind workers to GPU-local NUMA; boot says auto-bind is unavailable |
| [estimator-on.md](estimator-on.md) | manifest env | Restore the CUDA-graph memory estimator (safety vs KV capacity) |
| [gpu-memory-utilization.md](gpu-memory-utilization.md) | vLLM flag | 0.90 -> 0.94-0.95, about +150-200K KV tokens |
| [client-retry-policy.md](client-retry-policy.md) | DSH profile | Cap maxRetries 50 / add jitter on the 300 s idle timeout |
| [resource-requests-qos.md](resource-requests-qos.md) | Deployment resources | Declare sized CPU/memory requests so 5.4 is Burstable, not BestEffort |
| [aiter-shared-expert-fusion.md](aiter-shared-expert-fusion.md) | env / restart | 5.3 enables AITER shared-expert fusion; A/B the same switch on GLM-5.4 |

## P3 / shelved

| File | Lever | What it tests |
| --- | --- | --- |
| [max-num-scheduled-tokens.md](max-num-scheduled-tokens.md) | vLLM flag | Scheduler issue budget vs batched budget under MTP |
| [watermark-and-active-seqs.md](watermark-and-active-seqs.md) | vLLM flags | KV headroom / active-admission controls (preemption is not our case) |
| [llm-d-single-replica.md](llm-d-single-replica.md) | new control plane | EPP Flow Control priority/fairness/TTL in front of one replica |
| [second-replica-pd.md](second-replica-pd.md) | hardware | Second GPU node; EPP routing; P/D disaggregation |
| [vllm-037-upgrade.md](vllm-037-upgrade.md) | upgrade (blocked) | v0.37+ once GLM-5.4 is upstream |

## Revisit

Parked candidates; pick them up when the relevant symptom is back.

| File | Lever | What it tests |
| --- | --- | --- |
| [shmem-thp-offload.md](shmem-thp-offload.md) | node VM knob (`shmem_enabled`) + restart | Back the 1 TiB KV-offload tier with 2 MiB shmem hugepages instead of 4 KiB pages (today `[never]` by policy) to cut KFD teardown work |

## Not in this directory

Already tried and closed, or not worth trying again: `../README.md` ->
"What did not work" and "Not tried, or not worth doing". The evidence behind
the entries is in `../docs/load-review-2026-12-26.md`,
`../docs/prefill-interference-2026-12-26.md`, `../docs/load-scaling-evaluation-2026-12-26.md`,
`../docs/lessons-from-qwen-3.8.md`, `../docs/fragmentation-2026-12-26.md`,
`../docs/fragmentation-2026-12-27.md`, `../docs/fragmentation-2026-12-27-12z.md`,
`../docs/fragmentation-2026-12-27-1454z.md`,
`../docs/node1-direct-reclaim-2026-12-27.md`,
`../docs/restart-teardown-hypothesis-2026-12-27.md`,
`../docs/stall-research-2026-12-26.md` and
`../deploy/RETROSPECTIVE-engine-stall-2026-12-26.md`.
