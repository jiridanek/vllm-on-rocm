# GLM-5.4 MI300X benchmarks

All numbers are single-request, streaming, greedy decode on one 8x MI300X
node. The harness is `tests/bench_openai.py`; it sends a unique prompt per
run, requests 256 output tokens, and reads `usage.completion_tokens` from the
final SSE chunk. Results are medians of 3 runs after one warmup.

## Decode throughput

| Configuration | Decode tok/s | TTFT (s) | Notes |
| --- | ---: | ---: | --- |
| GLM-5.3 deployed baseline | 81.46 | 0.586 | TP8, FP8 KV, AITER MoE, MTP=5 |
| GLM-5.4 baseline (native/AITER patches, eager, MTP off) | 3.35 | 0.795 | 512-token prefill budget |
| GLM-5.4 + HIP graphs + MTP=3 | 90.86 | 0.691 | First config faster than GLM-5.3 |
| GLM-5.4 + rebuilt gfx942 C++ ops + MTP=3 | 104.55 | 0.686 | Fused RMSNorm/SiLU/top-k/merge, custom all-reduce |
| GLM-5.4 + C++ ops + skinny GEMM + MTP=5 | 109.01 | 0.715 | Best measured so far |
| GLM-5.4 + C++ ops + skinny GEMM + MTP=5, 4096 prefill budget | 105.16 | 0.736 | Same decode config; run-to-run MTP variance |
| GLM-5.4-FP8 TP8 + AITER FP8 linear/MoE + MTP=5, 32K window | **134.94** | 0.847 | Best short-window result |
| GLM-5.4-FP8 TP8 + AITER FP8 linear/MoE + MTP=5, 262K window | 120.63 | 0.812 | Final Deployment, 5-run median |
| GLM-5.4-FP8 TP8 + AITER FP8 linear/MoE + MTP=5, 262K window, sustained 256-token decode at 252,998-token context | 119.41 | 54.31 | Long-context decode |
| GLM-5.4-FP8 TP8 + FP8 KV + MTP=5, 262K window, sustained 256-token decode at 252,998-token context | 118.12 | 49.40 | FNUZ FP8 KV patch |
| GLM-5.4-FP8 TP8 + FP8 KV + MTP=5, 1M window, sustained 256-token decode at 1,021,743-token context | 88.01 | 380.44 | 3-run median |
| GLM-5.4-FP8 TP8 + FP8 KV + MTP=3, 1M window, sustained 256-token decode at 1,021,743-token context | 86.75 | 380.36 | Single run |
| GLM-5.4-FP8 DP8+EP8 + AITER FP8 + MTP=5 | 63.70 | 0.833 | Slower for single-stream; not recommended |
| GLM-5.4-FP8 TP8+EP8 + AITER FP8 + MTP=5 | 109.41 | 0.788 | Faster prefill, slower decode; not recommended |
| GLM-5.4-FP8 TP8 + Inductor/PIECEWISE | 7.83 | 0.881 | Rejected: much slower decode |
| GLM-5.4-FP8 TP8 + MTP=4 | 121.60 | 0.863 | MTP=5 remains better |
| GLM-5.4-FP8 TP8 + MTP=6 | 115.69 | 0.704 | MTP=5 remains better |
| GLM-5.4-FP8 TP8 + AITER tuned configs | 120.39 | 0.792 | No measurable change |
| GLM-5.4-FP8 TP8, final pinned image | 123.30 | 0.736 | 3-run median; 5-run final2 config 122.09 |

The 4096-budget run had one 72.96 tok/s outlier among three runs; the other two
were 111.08 and 105.16. Treat ~105-109 tok/s as the current operating range,
not a guaranteed per-request number. MTP acceptance rate varies with output
content.

## Long context

| Check | Result |
| --- | --- |
| 2,547-token needle, 512 prefill budget | 16.53 s end-to-end (baseline) |
| 32,688-token needle, 4096 prefill budget | 8.66 s end-to-end, correct retrieval |
| 252,990-token needle, MXFP8 TP8, 4096 prefill budget | Passed in 67.13 s, correct retrieval |
| 252,990-token needle, FP8 TP8, 4096 prefill budget | Passed in 54.54 s at 10%, 54.54 s at 50%, and 54.63 s at 90% needle positions |
| 252,990-token needle, FP8 KV, 8192 prefill budget | Passed in 50.92 s |
| 1,021,735-token needle, FP8 KV, 8192 prefill budget | Passed in 380.69 s at 50%, 381.08 s at 10%, and 380.86 s at 90% needle positions |

The 32K test exercises DSA top-2048 selection (below 2,048 tokens it reduces to
full attention) and the LoopLM dual-pass KV state. The 256K test targets a
262,144-token window.

## Timing notes

- `decode_tps` divides completion tokens by the time from the first to the
  last content-bearing SSE chunk. The first chunk gets no elapsed time, which
  slightly overstates throughput (well under 1% for 256-token outputs).
- MTP chunks can contain multiple tokens, so chunk count is not token count;
  the harness uses the final `usage.completion_tokens` value.
- TTFT on a 50-token prompt is dominated by fixed overhead. The
  `median_prefill_tps` values for short prompts are not meaningful prefill
  measurements; use the long-context TTFT values instead.
- Sustained long-context decode uses an essay prompt with 252,998 context
  tokens and 256 output tokens, so it exercises sparse attention during both
  prefill and decode.

## Caveats

- GLM-5.3 and GLM-5.4 are different model sizes. This compares user-visible
  output token throughput, not per-forward efficiency.
- GLM-5.3 uses FP8 KV cache. GLM-5.4's validated 262K configuration uses
  BF16 KV; the experimental FP8 KV configuration patches AITER Triton sparse
  MLA to decode gfx942's native `e4m3fnuz` and enables the 1M window.
- MTP speculative decoding is enabled on both. Completion tokens include
  accepted draft tokens, so tok/s reflects the user-visible stream.
- Prompts are unique per run (`Run {i}:` prefix) to avoid prefix-cache hits
  *within* an invocation. Prefix caching is enabled by default for GLM-5.4 too
  (the running config dumps `enable_prefix_caching=True` - the earlier claim
  that GLM-5.4 has it disabled was wrong). The `Run {i}:` labels repeat
  across invocations, so the first run of a repeated benchmark can hit the
  prefix left by the previous invocation: that is the 0.67 s TTFT in
  `glm-5.4-final2-256k-decode-sustained.json` (same `Run 1:` prompt as the
  earlier invocation, ~1 h prior on the same server). Add a per-invocation
  nonce if you need truly cold prompts. For warm-prefix measurements pass
  `--reuse-prefix` to `tests/bench_openai.py` (drops the `Run {i}:` label so
  the warmup fills the cache and the measured runs only pay decode).
- Benchmarks run through `oc port-forward` to avoid Route/HAProxy timeouts.

## Measurement-protocol notes (from the Qwen3.8 deployment)

- Cache usage fields differ by API: `/v1/responses` reports
  `input_tokens_details.cached_tokens` (the warmup's cached-prefix step showed
  4544), while chat-completions `usage` on this build has no cached field.
  The engine's `Prefix cache hit rate: N%` log line is a lifetime average -
  take a delta around the run; for per-tier accounting read
  `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` and
  `vllm:prompt_tokens_cached_by_source_total{source=...}`.
- Never load-test or benchmark a pod that is not Ready; gate on a real
  `/health` 200.
- Report p50 and p95 (not only the median) and name the batching regime with
  every number.
- Report both the cached (production-like) and the uncached (worst-case)
  number; nonce prefixes measure the worst case. `--reuse-prefix` is the
  warm/cached mode.

## Reproduce

```bash
# Start the optimized server, then:
python3 tests/bench_openai.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model glm-5.4 --runs 3 --warmup 1 --max-tokens 256 \
  --output-json benchmarks/glm-5.4-latest.json

python3 tests/test_real.py --base-url http://127.0.0.1:8000 --model glm-5.4
python3 tests/test_long_context.py --base-url http://127.0.0.1:8000 --model glm-5.4
python3 tests/test_long_context_256k.py --base-url http://127.0.0.1:8000 \
  --model glm-5.4 --output-json benchmarks/glm-5.4-256k-retrieval.json
```
