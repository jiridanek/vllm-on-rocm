# Prefill-vs-decode interference on GLM-5.4 (2026-12-26)

Question: Qwen3.8's load work found its engine starved by prefills competing
with decodes (a 147K-token uncached prefill dropped a single decode stream
from 185.7 to 12.7 tok/s, 14.6x). Is that a thing on GLM-5.4?

**Yes.** The 84-minute load review already contains the same signature, and a
controlled probe against the live deployment reproduces a 4.5x drop in the
*whole-stream* metric while one 61k-token uncached prompt is prefilled.

**Measurement caveat (added 2026-12-27):** the probe's `decode_s` runs from
the first to the last SSE chunk, including the fast post-prefill burst. It is
not a rate while the prefill is actually running. The 128-token decode here
had time to finish after the 61k prefill ended, so the true in-overlap rate
cannot be recovered from this summary (and is likely lower because the tail
was fast). See [prefill_overlap_probe.py](../tests/prefill_overlap_probe.py)
for the corrected long-decode-first measurement and
[RESULTS-2026-12-27.md](../experiments/p1/RESULTS-2026-12-27.md) for the
re-analysis.

## Already in the 84-min load review (pod n8j6w)

| window | prompt tok/s | gen tok/s | running | waiting avg/max | ext prefix hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19:26:30-19:40:45 steady | 595 | **391.9** | 7.7 | 6.4 / 8 | **98.6%** |
| 19:49:00-19:54:25 steady | 876 | **360.2** | 7.2 | 7.8 / 10 | **96.6%** |
| 19:57:30-20:25:20 backlog | **4,564** | **7.5** (min 1.9) | 4.5 | **33.7 / 53** | **10.9%** |
| 20:26:10-20:40:20 recovery | 1,722 | 243.3 | 5.7 | 5.6 / 12 | 93.5% |

- Healthy ~50 tok/s per stream (391.9/7.7) vs **~1.7 tok/s mean in the storm**
  (7.5/4.5); the review also notes 3-5 requests decoding at ~5-10 tok/s.
- Inter-token latency: 93.9% <=75 ms, but **3.29% of gaps >1 s**, 39 >2.5 s,
  max 5 s - decode stutter while large prefills run.
- Spec-decode acceptance dips to 32-40% in cold-prefill windows (expected).
- Prefill time p50 0.45 s, p95 53.1 s, p99 105.8 s; 27 prefill times >60 s.
- e2e mean 167.6 s; queueing is 79% of e2e time; queue peaks at 53.

The trigger is a **cold-prefix storm**, not prompt length by itself: the
healthy windows average 226.7K-token prompts and still make 360-460 gen tok/s
because 96-99% of prompt tokens are prefix-cached (external host tier). When
the host tier misses (after a rollout, or cache eviction), prompt tput jumps to
4,564 tok/s, large 230-430k prompts run every 60-70 s, and 3-5 running requests
get ~1 token per 8K prefill chunk. Same class as Qwen's "cacheability
dominates" result (5-7x per stream, TTFT 0.5 -> 7-8 s in cache-hostile runs).

Config in force (checked on the live deployment): `--max-num-batched-tokens 8192`,
`--max-num-seqs 8`, `--max-model-len 1048576`, MTP=5, KV offload 1024 GiB.

## Controlled probe (`tests/prefill_interference.py`)

1. baseline: streamed 128-token decode from a ~350-token prompt (fresh nonce,
   uncached), `reasoning_effort=low`, `/v1/chat/completions`.
2. with_prefill: the same decode starts 0.5 s after a ~61k-token uncached
   prompt (`max_tokens 1`) is posted.

Run 22:53 UTC, deployment already busy (sampled 4-8 running / 3-9 waiting
around the run; it stayed busy for the next 10 minutes):

| | TTFT s | decode s | decode tok/s | total s |
| --- | ---: | ---: | ---: | ---: |
| baseline | 4.05 | 2.52 | **50.4** | 6.57 |
| with 61k prefill | 4.90 | 11.28 | **11.3** | 16.18 |

Ratio **4.5x on the whole-stream metric**; the 61,078-token prompt prefilled
in 14.15 s (~4.3k tok/s) and the decoder got 9 of its 29 chunks before the
prefill finished. The remaining 20 chunks were emitted after the prefill, so
the 11.3 tok/s does not mean 11.3 tok/s during the overlap.
Caveat: the baseline was not quiet (deployment busy), so 50.4 tok/s is below
the single-stream benchmark (120-135 tok/s), and the ratio is the paired
result only. A quiet-window rerun was armed (2 reps) but the deployment stayed
busy for 10 minutes (4-8 running / 3-9 waiting) and the probe was not re-run.

## Not tried yet

Load-review recommendation #2 is still open: test larger
`max-num-batched-tokens` (16k/32k), a prompt-size cap, separate prefill/decode
limits, or admission control; the only server-side lever measured on Qwen's
scheduler knobs was worth <10%. The bigger lever is the client side: keep the
prefix byte-stable so the host tier keeps hitting (the healthy windows).
