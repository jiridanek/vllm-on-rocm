# `--max-num-scheduled-tokens` below the batched-token budget

**Status:** untested · **Priority:** P3 · **Lever:** vLLM flag (restart)

**Evidence:** vLLM 0.34 serve help; `../docs/load-scaling-evaluation-2026-12-26.md` notes

## Hypothesis

`max_num_scheduled_tokens` (default: equal to `max_num_batched_tokens`) is the number the scheduler may issue in one iteration, while the batch may accept extra tokens from speculative decoding. With MTP=5 that distinction may leave less room for prefill than expected. Setting it explicitly could bound the step.

## Experiment

1. Read the 0.34 scheduler use of `max_num_scheduled_tokens`; confirm the interaction with MTP draft slots.
2. Try a smaller value (e.g. 4096) with the batched budget left at 8192 and run the paired prefill probe.
3. Compare ITL tails, TTFT and idle throughput.

## Pass criteria

- ITL improves and throughput does not regress
- no unexplained drop in MTP acceptance or token budget

## Notes

- Low priority; semantics not yet confirmed on this build.
- Only worth an arm if the long-prefill and batched-token arms do not explain the budget behaviour.
