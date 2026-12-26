# Second replica / P/D disaggregation (shelved: needs GPUs)

**Status:** untested · **Priority:** P3 · **Lever:** hardware

**Evidence:** `../docs/load-scaling-evaluation-2026-12-26.md`; `../README.md`

## Hypothesis

One 8xMI300X node holds one TP8 replica of the 705 GiB checkpoint and has no room for a second. A second node would allow llm-d prefix-aware routing, flow-control scaling and capacity beyond the 1.49M-token KV pool. P/D disaggregation needs separate prefill and decode pools (each a full model copy), so at least a second node.

## Experiment

1. Blocked on a second 8-GPU node (or 16 GPUs). When available: deploy llm-d EPP with prefix-cache-aware scoring across replicas.
2. Then test whether routing warm prefixes across pods actually improves hit rate and TTFT.

## Pass criteria

- capacity or hit-aware routing improves at equal hardware cost
- no per-replica cache thrash

## Notes

- Current single replica: do not start this until hardware exists.
- P/D would need dedicated GPUs; TP16 / PP2 is a different trade.
