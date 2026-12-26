# `--max-num-queued-tokens` prefill-backlog cap

**Status:** untested · **Priority:** P2 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/load-review-2026-12-26.md`; vLLM 0.34 `AsyncLLM.check_admission`

## Hypothesis

The queue length is not the only thing that matters; the time to drain the queued prefill tokens is. Capping the prompt tokens of requests still in prefill bounds time-to-first-token and refuses work before it enters the prefill backlog. Derive the cap from target TTFT x measured prefill throughput.

## Experiment

1. Set `--max-num-queued-tokens` to roughly 256K-512K to start (the probe measured ~4.3k prefill tok/s: 60 s TTFT ~ 258K tokens).
2. Measure `vllm:admission_rejections_total{reason="max_num_queued_tokens"}` and admitted TTFT.
3. Compare with `--max-num-queued-reqs` alone, then together.

## Pass criteria

- admission rejects start before queue time exceeds the target
- admitted TTFT is bounded
- low reject rate in normal windows

## Notes

- Count is conservative: a partially prefilled request still contributes its full `prompt_len`; prefix-cache hits are not subtracted. It rejects earlier than strictly needed.
- The per-API-server accounting caveat (vllm#65265, fix PR #65266 open) needs multiple API servers; this deployment has one frontend, DP=1.
- 503; needs client backoff.
