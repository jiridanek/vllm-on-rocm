# llm-d EPP Flow Control in front of the single replica

**Status:** untested · **Priority:** P3 · **Lever:** new control plane

**Evidence:** `../docs/load-scaling-evaluation-2026-12-26.md`; llm-d flow-control docs

## Hypothesis

With one replica there is no routing choice to make, but EPP Flow Control can hold requests outside vLLM, honour InferenceObjective priorities, per-tenant fairness and a queue TTL shorter than the 300 s client timeout. That could stop retries reaching the GPU and give interactive turns precedence.

## Experiment

1. Deploy the llm-d Router/EPP + Gateway API Inference Extension ahead of the Service; enable the (default-off) `flowControl` feature gate.
2. Configure InferenceObjective priority bands and a non-default fairness policy (defaults are global-strict-fairness + FCFS); set a TTL (< 300 s).
3. Measure queue location, 503/429/`rejected-ttl-expired`, TTFT and aborts versus today.

## Pass criteria

- queued requests expire before reaching vLLM
- interactive turns overtake background work
- no throughput loss

## Notes

- Not a capacity fix; single-replica prefix-affinity/no-regret benefits are moot.
- Sizeable setup (gateway + EPP + policies); a real option only when fairness/TTL matter.
