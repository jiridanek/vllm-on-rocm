# Larger `--max-num-batched-tokens` (16k / 32k)

**Status:** untested · **Priority:** P2 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/load-review-2026-12-26.md` recommendation 2; `../docs/prefill-interference-2026-12-26.md`

## Hypothesis

A 329K-token prompt takes ~40 chunks at 8192 tokens. A larger budget shortens the number of chunks it occupies the step for, at the cost of a longer step while it runs. Net effect on ITL and aggregate throughput is unknown.

## Experiment

1. Run the paired probe with `--max-num-batched-tokens 16384`, then 32768.
2. Record decode-during-prefill tok/s (baseline 11.3 vs 50.4 at 8192), p95 ITL, TTFT and idle throughput.
3. Watch KV-pool impact / startup profiling (the pool is profiled at this value).

## Pass criteria

- aggregate throughput improves without making p95 ITL or the 4.5x decode interference worse
- no OOM; KV pool still >=1M tokens at 1M config

## Notes

- Qwen's scheduler-knob measurements were worth <10%; expectation is modest.
- Bigger chunks mean bigger single-step latency spikes; this may make the worst ITL worse.
- Load-review wording: 'benchmark larger 16k/32k'.
