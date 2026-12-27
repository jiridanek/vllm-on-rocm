# `--max-num-queued-reqs` admission cap

**Status:** applied 2026-12-27 (pass) · **Priority:** P1 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/load-review-2026-12-26.md` recommendation 6; `../docs/load-scaling-evaluation-2026-12-26.md`

## Hypothesis

The waiting queue is unbounded (default `None`), so overload turns into minutes of queueing and 300 s client idle timeouts, then retry waves. Capping in-flight requests returns a fast HTTP 503 instead and bounds the queue.

## Experiment

1. Set `--max-num-queued-reqs 16` (8 running + 8 queued) to start; try 24 as a second arm.
2. Watch `vllm:admission_rejections_total{reason="max_num_queued_reqs"}` and the client's behaviour (DSH retryPolicy maxRetries is 50).
3. Compare admitted-request TTFT and abort count under the same load as the 84-min review.

## Pass criteria

- requests beyond the cap get immediate 503 instead of waiting >100 s
- no 503s in a healthy (non-busy) window
- client retry storm does not amplify rejects

## Notes

- Counts in-flight requests, waiting + running; a request with n>1 counts n slots. Enforced per API-server process.
- This caps queue length, not prefill cost: a single 230-430k prefill can still slow decodes.
- Callers must back off on 503, not retry in a tight loop; pair with client-retry-policy.md.

## Preparation (2026-12-27)

- Arm: `../experiments/p1/arm2-max-num-queued-reqs.yaml` (+ `--max-num-queued-reqs 16`); dry-run passes; not applied.
- Load probe: `tests/admission_probe.py` (24 concurrent requests; records 200/503).
- Runbook: `../experiments/p1/README.md` (Arm B).

## Result (2026-12-27)

- Applied on top of arm A in gen 29 at 02:28:11Z
  (`experiments/p1/arm2-on-arm1-max-num-queued-reqs.yaml`); the standalone
  `arm2-max-num-queued-reqs.yaml` was not applied. KFD wedge 34m47s
  (02:29:13->03:04:00Z), Ready 03:08:23Z.
- `tests/admission_probe.py --concurrency 24 --requests 24` at 03:08:40Z:
  **16 x 200** (median 4.62 s, range 2.52-5.29 s) and **8 x 503** (all 0.45 s,
  "The engine is currently busy...").
  `vllm:admission_rejections_total{reason="max_num_queued_reqs"}` 0 -> 8;
  the tokens reason stayed 0. /health 200 before and after.
- Afterwards (normal load) the 5/10/11-image probes returned 200/200/400, no 503.
- **Verdict: pass.** Raw: `../experiments/p1/results/arm2-admission-24concurrent.json`.

