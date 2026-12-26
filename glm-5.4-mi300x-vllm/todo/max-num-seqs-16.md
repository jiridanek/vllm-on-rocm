# Raise `--max-num-seqs` from 8 to 16

**Status:** untested · **Priority:** P2 · **Lever:** vLLM flag + graph capture (restart)

**Evidence:** `../README.md` Concurrency section; `../docs/load-scaling-evaluation-2026-12-26.md`

## Hypothesis

8 is a software cap, not the KV limit: the live pool is 1.49M tokens and typical contexts are 35-90K. More admitted streams could shorten the waiting queue. Expect only a modest aggregate gain; per-stream speed should halve (8-way measured 328.8 tok/s aggregate).

## Experiment

1. Set `--max-num-seqs 16` and extend `cudagraph_capture_sizes` in multiples of 6 up to 96 ([1..6,12,...,96]); re-capture.
2. Measure 16 concurrent 200-token streams: aggregate and per-stream tok/s, TTFT, ITL; compare with the 8-way 328.8 tok/s.
3. Watch the KV pool and graph memory (8 decode graphs were 0.80 GiB).

## Pass criteria

- aggregate throughput rises or queue time falls, without OOM
- per-stream stays ~28-35 tok/s
- graphs cover up to 96 tokens

## Notes

- Must raise capture sizes in the same arm or batches above 8 silently fall back to eager.
- Does not fix prefill interference; pair with `long-prefill-token-threshold`.
- `--max-num-active-seqs` can bound running below the runner size (see watermark-and-active-seqs.md).
