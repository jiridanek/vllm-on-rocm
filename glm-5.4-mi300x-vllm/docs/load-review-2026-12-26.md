# GLM-5.4 load and log review — 2026-12-26

Read-only review of the deployment: the full log of pod `glm-5-4-746846c766-n8j6w`
(18:54:37–20:40:28Z, 12,275 lines; vendor vllm-rs, video:1 config, 8×MI300X) and
`/metrics` at ~20:40Z, plus the rollout's new pod `glm-5-4-5b9797f9db-thr97`
(digest `95b8fe83…`) through 21:09:45Z. Only reads were performed.

## TL;DR

- **No hard failures.** 644 POST = 642×200 + 2×400; 0×5xx; 0 ERROR/Traceback/OOM/
  hipError; `num_preemptions_total=0`; `corrupted_requests_total=0`.
  The two 400s were the `function_call_output` image bug — fixed later that day
  by the from-source vllm-rs rebuild (see docs/vllm-rs-vendor-audit.md).
- **Healthy bursts:** 360–460 gen tok/s, ~15 req/min, ~99% external prefix-cache
  hits, KV ~82–90%.
- **Weak spot — cold-prefix storms:** with `max_num_batched_tokens=8192` one
  230–430k-token cold prompt monopolises steps; decode drops to 3–17 tok/s for
  ~28 min; queue reaches 53; e2e mean 168 s (79% queueing); 97 client
  auto-aborts (15.2%).
- **The host KV tier is the critical resource:** 81.3% of prompt tokens came
  from it; loads 45.9 TB vs 4.4 TB stored (10.3×). When it misses, the service
  degrades ~50×.
- The AITER cktile build stall did not recur (cached `.so` imported in ~4 ms,
  no build). But 4 Triton JIT compiles still happen on first request (warmup
  gap), and every rollout restarts with a cold host cache.

## 1. Rollout and boot

- Old pod terminated ~20:40Z. New pod `glm-5-4-5b9797f9db-thr97` (digest
  `95b8fe83…`, node sndgpuasw-mi300x-2) started 20:41:46.45Z.
- **KFD boot wedge:** 20:41:46.47 → 21:04:25.93 — **1,359.5 s (22m39.5s)**,
    9 log lines, PID 229 `Dl flush_workqueue`, `/health` 503. Same signature as
    the documented KFD wedge; longer than the previous 17m21s (18:54:37.99 →
    19:11:59.06). Self-recovered; see README "Boot stalls: KFD workqueue wedge".
- Boot matched the old pod: single `shm_broadcast` 60-s line at 21:08:24.09,
  "OpenAI server is ready to accept requests" 21:08:42.888, first `/health` 200
  21:08:45.16, READY 1/1 21:09:14Z; start→ready 26m56s vs 21m41s old.
- First requests succeeded immediately (POST 200 at 21:08:51, 3.10 s).
  The same 3 Triton JIT warnings reappeared at 21:08:51.9–52.5
  (`_cp_gather_indexer_quant_cache_kernel`, `_sparse_mla`, `_pack_valid_rows`).
- 57 s after ready the cold-cache pattern had already begun: Running 2,
  Waiting 5 (all deferred), gen 0.9 tok/s, KV 22.1%, prefix hits 0.

## 2. Anomaly scan

### Warnings seen (verdicts)

| Timestamp(s), count | Line (short) | Verdict |
|---|---|---|
| 19:15:59.794, 1× | `shm_broadcast.py:878 No available shared memory broadcast block found in 60 seconds` | Expected boot warmup (single occurrence, after a 61 s boot gap; `init engine … took 84.87 s`); ready 19:16:18.75. NOT the recurring aiter-build stall. Same single line on the new pod 21:08:24. |
| 19:16:29.876, 19:16:30.230, 19:16:30.418, 19:20:27.456 — 4× | `jit_monitor.py:143 Triton kernel JIT compilation during inference: _cp_gather_indexer_quant_cache_kernel / _sparse_mla / _pack_valid_rows / _sparse_mla_reduce` | **Warmup gap** — first-request latency spike. Recurs on the new image (first 3 at 21:08:51–52). |
| 19:14:55 (8×), 19:26:23 (8×) | `torch.distributed.all_gather_into_tensor is deprecated` FutureWarning | Benign deprecation; second batch during serving means an extra code path was not warmed. |
| 19:26:29.997–30.001, 8 ranks | `[aiter] import [module_gemm_a8w8_blockscale_cktile] … .so` + type hints mismatch | **Good:** cached .so imported in ~4 ms, **no build** (zero `finish build`/hipcc/ninja lines). The 388.7 s cktile build stall did NOT recur. |
| 19:20:27 … 19:26:24–42 | `[aiter] [fused_moe] using 1stage default for ('gfx942', 304, N, …)` | Informational lazy heuristic resolution. |
| 19:14:58.716–.746, 8× | `CUDA graph memory profiling is disabled (VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0)` | Known risk flag; no OOM occurred. |
| 19:12:18–19:14:55 | `NCCL WARN Missing "iommu=pt" …` 27×; `cuMem support requires Linux kernel >= 6.8` 8×; 40× `ncclOsDlopen` failed; 8× net plugin IB; 24× GIN plugin | Benign single-node environment warnings (no RDMA; RCCL uses P2P/IPC). |
| boot | `TORCH_COMPILE_DISABLE` (4×), `num_speculative_tokens > 1 …` (1×), `enable_auto_tool_choice … no effect in Rust frontend` (1×), `cudagraph_capture_sizes … deprecated`, `Op 'grouped_topk' not present`, duplicate tuned rows (8×), `KV connector cache layout LBHNC → BLHNC`, `Raising encoder_cache_size from 8192 to 10434` (9×), `ROCM_AITER_MLA_SPARSE cannot update draft decode metadata in place` | Expected config noise / perf footnote. |

### Request failures and aborts

- **2 × HTTP 400** (0.3% of POSTs), both `/v1/responses` from 10.132.2.242:
  - 2026-12-26T19:21:56.321949Z status=400 latency=1.58ms
  - 2026-12-26T19:56:54.764839Z status=400 latency=3.65s
  - No error body in logs (`--disable-log-requests`); cause invisible from the
    deployment logs — correlated afterwards with the function_call_output image
    bug (fixed by rebuilding vllm-rs).
- **97 auto-aborts** (`auto-aborting request due to dropped stream`) = 15.2% of
  637 finished; trickle ~1/min 19:44–20:24; **37 in 20:25:27–20:26:09**,
  7 in 20:18:31–20:18:45, 5 in 20:29:57–20:30:19. The 20:25 burst is clients
  giving up after long waits (queue 53 → 27 → 9 within 20 s) — UX, not server
  error.
- 5 `/v1/chat/completions` all 200; two took **286.297 s and 269.880 s**
  (video path, 19:16:55 and 19:21:56) — near common 300-s client timeouts.

### Gaps and stalls

- Only large gap: the boot wedge 18:54:37.99 → 19:11:59.06 (1,041.1 s, 17m21s).
- A 61.0 s gap 19:14:58.82 → 19:15:59.79 (single shm_broadcast line, init/warmup).
- 35.5 s and 21.5 s gaps during NCCL init / weight load — normal.
- **During serving no gap > 9 s**; log_stats and /health beat every 10 s. No
  whole-engine hang. There were long low-throughput windows (below) with
  /health 200 throughout.

### Access-log latency caveat

For streaming `/v1/responses` the access-log `latency=` is NOT end-to-end:
sum over 639 POSTs = 1,700.0 s (mean 2.66 s), while
`http_request_duration_seconds_sum{handler="/v1/responses"}` = 107,861.6 s /
634 = 170.1 s mean, matching the engine e2e histogram (mean 167.6 s).
For non-streaming `/v1/chat/completions` the sums match exactly.
→ use the metric histograms, not the access log, for latency.

## 3. Load experience (19:16:18 ready → 20:40:28 last line = 84m10s)

### Totals

- Requests: 644 POSTs = 7.65/min; engine 637 finished (539 stop, 1 length,
  97 abort). At scrape: 5 running, 1 waiting.
- Tokens: prompt 145,537,140; generation 770,527. Per finished request:
  **avg prompt 226,744**, avg generation 1,002; `request_params_max_tokens`
  avg 122,612.
- Throughput: avg prefill ~3.1k tok/s (prompt tput mean 3,121, p95 30,044,
  max 43,435 — bursty); avg generation ~153 tok/s (mean 154.2, max 575.3,
  p95 457.3); raw token query rate 28.9k prompt tok/s (most from cache).
- Concurrency: mean running 5.90 (max 8), mean waiting **16.85 (max 53)**,
  mean deferred 15.54 (max 49). Little's-law check: 637×167.65/5,050 = 21.2
  ≈ 5.9+16.85.
- Spec-decode: drafts 235,435; draft tokens 1,177,175; accepted 534,914
  (**45.4%**; 2.27 accepted/draft → mean acceptance length ≈3.27). Per-position
  acceptance 0.740, 0.546, 0.411, 0.319, 0.256. Log series mean 3.25, p50 3.27,
  p90 3.91, max 5.2; avg draft acceptance mean 45.0%, p90 58.3%, max 84.0%.
  Accepted throughput mean 107.1 tok/s (max 434.6). No MTP errors. Acceptance
  dips to 32–40% in cold-prefill windows (expected).

### Latency histograms (/metrics; interpolated within buckets)

| metric | n | mean | p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| e2e request | 637 | 167.6 s | 48.8 s | 542 s | 854 s | 1,629 s |
| queue time | 637 | 132.3 s | 31.4 s | 446 s | 802 s | 1,598 s |
| TTFT | 642 | 137.2 s | 34.6 s | 552 s | 1,220 s | 2,292 s |
| prefill time | 637 | 5.65 s | 0.45 s | 9.6 s | 53.1 s | 105.8 s |
| decode time | 637 | 29.6 s | 7.1 s | 62.7 s | 143.7 s | 470 s |
| time/output token | 637 | 33.1 ms | 20 ms | 40 ms | 100 ms | 430 ms |
| inter-token latency | 235,435 | 110.9 ms | 60 ms | 70 ms | 240 ms | 2.05 s |

- **Queueing is 79% of end-to-end time** (84,280 s of 106,791 s). 8.5% of
  requests finished ≤10 s, 27.8% ≤30 s, 56.2% ≤60 s, 89.0% ≤480 s. 27 prefill
  times >60 s.
- Inter-token latency: 93.9% ≤75 ms, but 7,741 gaps (3.29%) >1 s, 39 >2.5 s
  (max 5 s) — decode stutter while large prefills run.
- KV block lifetime (sampled n=23,432): mean 43.9 s, median 10–20 s, p90 300 s.

### Queue depth / throughput over time (10-s log_stats, averaged per window)

| UTC window | samples | prompt tok/s | gen tok/s | run | wait avg/max | KV% | ext prefix hit% | finished |
|---|---|---|---|---|---|---|---|---|
| 19:16:18–19:26:30 ramp + video | 55 | 5,191 | 11.8 | 5.6 | 12.5 / 16 | 62 | 8.3 | 19 |
| **19:26:30–19:40:45 steady** | 85 | 595 | **391.9** | 7.7 | 6.4 / 8 | 82 | **98.6** | 222 (15.6/min) |
| 19:41:00–19:48:00 dip | 42 | 3,422 | 110.1 | 6.6 | 10.3 / 14 | 82 | 64.8 | 38 |
| **19:49:00–19:54:25 steady** | 32 | 876 | **360.2** | 7.2 | 7.8 / 10 | 90 | **96.6** | 78 (14.4/min) |
| 19:54:30–19:57:30 pre-backlog | 18 | 3,799 | 92.3 | 7.8 | 9.3 / 12 | 88 | 59.3 | 12 |
| **19:57:30–20:25:20 backlog** | 167 | **4,564** | **7.5** (min 1.9) | 4.5 | **33.7 / 53** | 45 | **10.9** | 51 (1.8/min) |
| 20:26:10–20:40:20 recovery | 85 | 1,722 | 243.3 | 5.7 | 5.6 / 12 | 84 | 93.5 | 153 (10.8/min) |

Quotes:
- Healthy: `19:30:28 … Avg prompt tput: 118.3 toks/s, Avg generation tput: 437.5 toks/s, Reqs Running: 8, Waiting: 7, Deferred: 7 … GPU KV cache used: 70.5% … External prefix cache hit rate: 99.6%`
- Backlog: `20:23:58 … Avg prompt tput: 0.0 toks/s, Avg generation tput: 4.2 toks/s, Reqs Running: 3, Waiting: 53, Deferred: 49 … GPU KV cache used: 20.9%`
- Collapse: `20:25:48 … Avg prompt tput: 8913.9 toks/s, Avg generation tput: 30.8 toks/s, Reqs Running: 7, Waiting: 27, Deferred: 26 … Full → 20:25:58 Waiting: 9 … gen 194.2 → 20:26:18 gen 407.0`

**Interpretation:** the 28-min episode is a **cold-prefix / long-prompt prefill
storm**, not a hang and not KV capacity pressure:
- Queue 9→22 (20:03)→31 (20:08)→41 (20:14)→46 (20:20)→49 (20:22)→**53 at
  20:23:58 & 20:25:08**. Waiting>25 from 20:07:38, >45 from 20:17:58. Running
  fell 8→3–5.
- External prefix hit collapsed ~98–99% → ~0–30%; KV usage fell to 25–45%
  (no OOM; preemptions 0). "Deferred" = the scheduler's skipped-waiting set
  (confirmed in installed vLLM source) = queueing, not a healthy queue.
- Spiky throughput: in 19:57:30–20:25:20, 33 of 167 10-s samples had prompt
  >1k tok/s with **mean 230,980 tokens per spike**, 30–100 s apart.
  One ~230–430k-token cold prompt finishing every ~60–70 s while chunked
  prefill (budget 8192) monopolises the step leaves 3–5 requests decoding at
  ~5–10 tok/s. When a prompt completes the prompt tput spikes and gen briefly
  jumps.
- Same signature in miniature: 19:41–19:48, 19:54:38–19:56:58, 20:27–20:30;
  first 10 min is the same cold start (plus video).
- Overall 195/499 samples had gen ≥200 tok/s (~39 min healthy); **294/499 had
  gen <50 tok/s (~49 min)**; wait≥20 in 136 samples (~22 min), wait≥40 in 74.

### KV cache and host offload (~20:40Z)

- GPU KV: **1,490,864 tokens** (23,663 blocks × 64); max concurrency at a
  1,048,576-token request = 1.42×. Usage mean 68.5%, p50 73.4%, p90 93.9%,
  p95 96.5%, p99 99.1%, max 99.9%, min 19.0%. `num_preemptions_total=0`.
- Host tier: 1,099,490,951,168 B = **1024 GiB**, 2,838,309 tokens, 44,354
  chunks, `cpu_blocks_per_chunk=1` (~1.9× GPU token capacity).
- Token sources: **host 118,366,144 (81.3%)**, device hit 11,593,152 (8.0%),
  local compute 15,577,844 (10.7%); disk/p2p/external 0. Overall hit 89.3%
  (external 88.37%).
- Offload counters: stores **4.4475 TB / 15,072 ops / 111.46 s** (7.4 ms/op);
  loads **45.868 TB / 4,256 ops / 833.26 s** (195.8 ms/op) → **10.3× more
  bytes loaded than stored**. `kv_offload_lookup_sync_delay` n=21,705 mean
  1.21 ms. **`kv_offload_lookup_async_delay` n=513, mean 46.10 s**, 396/513
  (77.2%) >10 s — 513 requests had at least one deferred host-tier lookup
  (`HIT_PENDING`: chunk found but write not yet readable; timer includes queue
  time behind other work). CPU cache usage at scrape 0.0.
- This host tier makes steady state fast (99% ext hit → ~400 gen tok/s); its
  cold miss/eviction starts each storm.

## 4. Recommendations

1. **Latency SLO is queueing, not decode.** Track
   `vllm:e2e_request_latency_seconds`, `request_queue_time_seconds`,
   `time_to_first_token_seconds`, `num_requests_waiting_by_reason` — not the
   access-log latency. Alert when Waiting/Deferred > ~10 for a minute.
2. **Protect decode from 200–430k-token cold prefills.** `max_num_batched_tokens=8192`
   with `max_num_seqs=8` lets one huge prompt starve 3–5 running requests.
   Benchmark larger `max_num_batched_tokens` (16k/32k) and/or separate
   prefill/decode limits or a prompt-size cap; consider limiting client context
   (avg prompt 226.7k).
3. **Host-tier prefix cache is the critical resource.** 81.3% of prompt tokens;
   when it misses the service degrades ~50×. Consider larger
   `kv_offloading_size` (1024 GiB), faster host memory/NUMA pinning (boot:
   "Automatic NUMA binding unavailable … starting unbound"), and investigate
   the 77% >10 s deferred lookups. Track `kv_offload_lookup_async_delay_seconds`,
   `kv_offload_cpu_cache_usage_perc`, `kv_offload_stores_skipped`.
4. **Expect a cold-cache storm after every rollout** (host DRAM cache lost on
   restart; single replica, Recreate). Pre-warm with representative
   cached-prefix prefills after boot or keep warm capacity; warn callers about
   the ~15–30 min slow window.
5. **Fix the warmup gap exposed by 4 Triton JIT warnings** — add the first
   request's shapes (`_cp_gather_indexer_quant_cache_kernel`, `_sparse_mla`,
   `_pack_valid_rows`, `_sparse_mla_reduce`) to warmup.
6. **Client-visible aborts/timeouts:** 97/637 = 15.2% aborted (37-burst at
   20:25 is backlog abandonment, not a server fault). Add admission control /
   queue-time budget (admission_rejections_total=0 — queueing is unbounded)
   so callers get a fast 429 instead of a ~30-min wait; review the ~300 s
   client timeout (relevant to the 286/270 s video calls).
7. **The 2 `/v1/responses` 400s** (19:21:56.322, 19:56:54.765, both client
   10.132.2.242) were the only 4xx — the `function_call_output` image bug,
   fixed by the rebuild. Enable a redacted request-error log.
8. **Low-priority:** CUDA-graph memory-profiling warning (or lower
   gpu-memory-utilization) as an OOM guard; `ROCM_AITER_MLA_SPARSE` MTP
   metadata rebuild fallback may cost per-step; `enable_auto_tool_choice` is
   still ignored by the Rust frontend; node/kernel `iommu=pt` + kernel≥6.8
   would silence RCCL's own instability warnings.

---

*Source: read-only load/log review subagent, 2026-12-26 21:09Z. Old pod
`glm-5-4-746846c766-n8j6w` full log + /metrics snapshot (in /tmp on the operator
host); live cluster reads to 21:09:45Z.*
