# Alert on waiting/deferred queue depth

**Status:** done (alert applied 2026-12-27; optional generation-collapse rule not added) · **Priority:** P1 · **Lever:** ops

**Evidence:** `../docs/load-review-2026-12-26.md` recommendation 1; `../manifests/07-monitoring.yaml` has only 3 rules

## Hypothesis

The prefill storms and the 15+ deep waiting queue were found from user traffic, not from an alert. `Waiting/Deferred > ~10 for 1 min` (plus maybe a generation-throughput or prefix-hit floor) would have flagged the 22:42-22:55Z episode in its first minutes.

## Experiment

1. Add a PrometheusRule to `manifests/07-monitoring.yaml`: e.g. `vllm:num_requests_waiting{namespace="jdanek"} > 10` for 1m, and optionally `num_requests_waiting_by_reason{reason="deferred"}`.
2. Consider a generation-throughput collapse rule (e.g. rate of `vllm:generation_tokens_total` < 50/s for 2m) and an external prefix hit <80%.
3. Apply and back-test against the current metrics.

## Pass criteria

- fires during a storm / synthetic burst, not in healthy windows
- alert text names the queue gauge and runbook step

## Notes

- Current rules are GLM54ScrapeDown, GLM54TargetMissing, GLM54ProcessRestarted only.
- Cheapest item in this backlog; no reload.

## Preparation (2026-12-27)

- Implemented and applied: `GLM54QueueBacklog` in `../manifests/07-monitoring.yaml`
  (`vllm:num_requests_waiting{namespace="jdanek",service="glm-5-4"} > 10` for 1m).
- PrometheusRule lists 4 alerts; the expression evaluates; Deployment generation unchanged.
- Optional generation-collapse alert not added.
- Runbook: `../experiments/p1/README.md` (P1-5).
