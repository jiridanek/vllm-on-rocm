# `--watermark` and `--max-num-active-seqs` (headroom controls)

**Status:** untested · **Priority:** P3 · **Lever:** vLLM flags (restart)

**Evidence:** vLLM 0.34 `SchedulerConfig`; `../docs/load-review-2026-12-26.md`; 22:42-22:55Z storm

## Hypothesis

`--watermark` keeps a fraction of KV blocks free to reduce repeated preemption; `--max-num-active-seqs` separates active admission from the runner/graph size (`--max-num-seqs`). Neither addresses prefill interference; both become relevant only after a preemption wave or a max-num-seqs raise.

## Experiment

1. Check `vllm:num_preemptions_total` before/after an arm. In the 84-min run preemptions were 0 and the storm had none; the 5 total date from 21:38/21:52/22:18.
2. Only with max-num-seqs 16: try `--max-num-active-seqs 8` to admit at most 8 active while graphs are sized for 16.
3. Try `--watermark` 0.05-0.1 in a separate arm only if preemption appears.

## Pass criteria

- fewer preemptions at a given KV load, without throughput loss
- active-seqs arm: queue/TTFT changes as expected, graphs still cover 16

## Notes

- `--scheduler-reserve-full-isl` is already `True`; not a new lever.
- Preemption was not the failure on 2026-12-26; do not prioritize these.
