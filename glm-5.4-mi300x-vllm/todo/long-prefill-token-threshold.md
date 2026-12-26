# `--long-prefill-token-threshold` (cap one prompt's prefill chunk)

**Status:** untested · **Priority:** P1 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/prefill-interference-2026-12-26.md`, `../docs/load-scaling-evaluation-2026-12-26.md`

## Hypothesis

A long prompt in chunked prefill competes with running decodes for the 8192-token step budget and dominates step time. A 61,078-token uncached prompt dropped a 128-token decode from 50.4 to 11.3 tok/s (4.5x). Capping the tokens one long prompt may take per step should leave step headroom for other sequences and reduce ITL spikes during the prefill.

## Experiment

1. Restart the vision manifest with `--long-prefill-token-threshold 2048` and `--long-prefill-token-threshold-adaptive` on; a second arm at 4096 if the first helps.
2. Run `tests/prefill_interference.py` (paired: baseline decode, then the same decode during a ~61k uncached prefill) plus a storm-like 230-430k prompt if possible.
3. Record TTFT, per-stream decode tok/s, p50/p95 ITL, >1 s ITL gaps and the 10-s `log_stats` queue lines.
4. A restart costs 4-25 min (KFD boot wedge) and drops the host prefix tier; expect a cold-prefix storm. Budget the arm.

## Pass criteria

- decode-with-prefill ratio improves from 4.5x toward <=2x
- ITL tails (>1 s gaps, p95) drop during the prefill
- no idle-time throughput regression; TTFT not worse

## Notes

- Default is 0 (disabled). The threshold is not applied when the long request is the only one in the batch - nothing to starve.
- `--long-prefill-token-threshold-adaptive` floors the threshold at `max_num_batched_tokens / (queued + running)`.
- It caps tokens per step, not total prefill time. Still the knob explicitly built for this failure.
