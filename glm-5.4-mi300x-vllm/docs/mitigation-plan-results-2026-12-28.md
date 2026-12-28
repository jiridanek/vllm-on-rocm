# Mitigation plan results: 10+ coding-agent streams at ~1M contexts (2026-12-28)

The full experiment series ran against GLM-5.4-FP8 TP8 on node2 (8x MI300X,
vllm 0.34.1rc1.dev316+gd2bc78fe4, vllm-rs frontend). Everything below is
measured on the live deployment; artifacts are under
`experiments/baseline/results/` and referenced docs.

## TL;DR - the realistic target

**On this stack, safe concurrent traffic is bounded at ~300k tokens per
stream.** Ten agents at ~1M contexts cannot be served concurrently today:
aggregate cold prefill is ~4.2-5.3k tok/s (physics of ~10M tokens = 30-40 min
minimum), and any configuration with two or more concurrent >=500k prefills
**deadlocks the engine permanently** (7 reproductions across 6 configs).

The working recipe for multi-agent traffic:

1. **Client-side compaction to <=300k tokens per stream.** 10x300k all
   complete with the engine healthy (TTFT p50 543 s; 2/10 clipped by a
   ~600 s stream cutoff that is a separate frontend issue).
2. **Keep turns warm via the GPU prefix cache**: ~1.49M tokens LRU. Warm
   turns on resident contexts are 4-10 s. The 1 TiB host tier stores
   everything (3.25 TB lifetime) but its async loads arrive after prefill
   has recomputed the blocks - it does not currently accelerate warm turns.
3. **Leader-prime shared prefixes**: 10 identical 200k streams take 151 s
   (~40% duplicate FLOPs) when fired simultaneously; priming one stream
   first makes the rest near-free. No server knob exists for this
   (`max_num_partial_prefills` is absent from this build).
4. **Bound client max_tokens to 8k-16k** on tool turns; 65k values hold back
   admission (~5.6 streams instead of ~7 at 200k).

## The deadlock (the dominant finding)

Seven reproductions: 10x1M (over-length batch), 10x500k on canonical,
10x500k with extensible KV, with sparse-MLA env off, with 512-token chunks,
10x500k with max-num-seqs 2 (**KV peaked at 72% - saturation retracted**),
and 10x500k without MTP. Every single-stream run completed cleanly; 10x200k
and 10x300k are clean.

Mechanism (py-spy, captured live in each wedge): TP ranks desynchronize in
host-side aiter/Triton attention prep (SparseAttnIndexer, fused_q, MoE
sorting, Triton JIT re-specialization) while other ranks wait at the
layer's allReduce; RCCL has no collective timeout, so the EngineCore spins
forever in `shm_broadcast.spin_until_readable`. Clients get empty 200s at
~600 s; `/health` stays green (frontend-served); the pod must be restarted.
Restart costs 20-35 min of kernel-side VRAM drain unless workers exit
cleanly (see the shutdown fix below).

Exonerated levers: KV saturation (72% wedge), chunk size, sparse-MLA env
(backend is model-pinned), extensible KV, max-num-seqs, MTP speculative
decoding. Config-level mitigation is exhausted; the fix must be upstream
(collective timeout or the desync source in the aiter/Triton stack).

## Measured scaling (10 streams, cold, distinct)

| per-stream tokens | TTFT p50 | wall | agg prefill | KV peak | preemptions | outcome |
|---|---|---|---|---|---|---|
| 213k | 314 s | 385 s | 5,281 tok/s | 53% | 0 | clean |
| 321k | 543 s | 610 s | 4,211 tok/s | 83% | ~9 | clean (2/10 clipped by cutoff) |
| 537k | - | 616 s | 2,614 tok/s | 100% | ~13 | wedge (3/10 complete) |
| ~1M | - | 631 s | - | 98% | 0 | wedge |

Single-stream: TTFT 43.9 / 74.6 / 141.8 / 383.4 s at 214k / 321k / 537k /
997k (prefill 4,636 -> 2,600 tok/s as context grows); decode 39.1 / 38.1 /
36.1 / 32.9 tok/s. Without MTP, decode at 214k is 51.9 tok/s - MTP
acceptance is poor at long context and the draft overhead dominates.

## Warm turns: GPU-cache residual, not the tier

- Exact-match 200k rerun: TTFT 4.3-10.1 s (38x faster than cold) - but
  those blocks were still GPU-resident. A fully GPU-resident 997k context
  gives **0.4 s TTFT** (measured in-pod) - the warm path scales to 1M.
- Realistic multi-turn (12 streams, 150k bases, exact history replay +
  append): **cached_tokens = 0 on every follow-up**, TTFT p50 234 s - the
  GPU cache evicts ~25% per turn at that occupancy and the evicted blocks
  re-prefill from scratch.
- Aggregate tier counters: 12.9M tokens queried, 1.4M hit (11%); 596 GB
  loaded back lifetime - async, arriving after prefill recomputed. The
  tier is effectively write-only for warm-turn acceleration in this build.

## Realistic traffic (the user's scenario, proxied)

4 leaders x 300k real-code bases + 2 subagents each sharing the base with
30k distinct tails, 12 concurrent, two cold waves plus warm-append turns:
**36 prefills (~7.5M tokens) with zero wedges and post-run health 200**.
The engine is stable at this size class; the failure modes above it are
reliability (deadlock), not throughput.

## Restart reliability (W5, validated)

`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=135` + grace 180 s: a fully wedged pod
exits all 8 workers gracefully in 18 s (`[shutdown] Executor: all workers
exited gracefully`), shrinking the kernel drain from ~175 to ~107 GiB/card.
vLLM's default was 5 s, which killed 7 of 8 workers mid-VRAM-release and
caused the 20-35 min KFD boot wedge (see restart-instrumented-2026-12-28.md).

## Canonical v2

The server config stays as committed (`5112e25`): canonical flags + the
135 s shutdown env. All server-side arms either wedged identically or are
gated on upstream fixes. The v2 additions are the **client contract**:
compaction <=300k, max_tokens 8k-16k, leader-priming for shared prefixes,
and byte-stable system prompts (any early-token mutation invalidates the
whole prefix cache).

## Upstream bugs to file

1. TP-rank desync deadlock in host-side aiter/Triton attention prep under
   concurrent long prefills; RCCL has no collective timeout. Repro:
   `tests/baseline_streams.py --streams 10 --prompt-tokens 500000`.
2. Batch path accepts over-length prompts (1.1M > max_model_len) with empty
   200s; single stream 400s correctly.
3. The ~600 s stream cutoff: behaves as a no-first-byte idle timeout (all observed clips were prefill-starved streams at 600-616 s elapsed; active streams completing in 70-257 s survive both via the route and in-pod; warm-cache 1M TTFT is sub-second, cold single-1M TTFT 331-383 s - serialized cold turns fit under it). Source still unidentified; an SSE heartbeat upstream would make it moot.
4. The tier's async loads arrive after prefill recomputes (deferred lookups
   >10 s) - the offload connector cannot accelerate warm turns.

## Follow-up arms (evidence-gated)

| arm | gate |
|---|---|
| kv-offloading-size 1536 GiB (NOT 2048 - node2 has 2,015 GiB DRAM, 0 swap) | after the tier load-path is fixed; today it only adds eviction room |
| NVMe tier-3 spill (LMCache/disk) | the only single-node path to 10x1M warm; needs connector survey |
| shared-experts fusion env A/B | any planned restart |
| batched-tokens 16384 | after the desync fix; speculative gains (weight re-reads are sub-second; attention compute dominates) |
| max-num-seqs 16 | only for heterogeneous short-tail traffic with kv < 75% |
| node-level THP (shmem_enabled=within_size) | node2 only, approved; tier unmap 22 s -> <1 s |
| DP8+EP8 for long-context batch traffic | only if traffic shifts to many concurrent long-context sessions (AMD GLM-5.3-FP8 gfx942 c=128: +147% at 96K/32K, -26% at 8K/1K; worse median TPOT in both); no 1M DEP config is published; do not retest for the interactive 1M workload |

Retired for the current interactive/1M workload, with evidence: DP8+EP8
(63.7 vs 134.9 tok/s on gfx942; see
[dp8-ep8-nuance-2026-12-28.md](dp8-ep8-nuance-2026-12-28.md)), image-cap
trim (567 tokens), FP8 MoE padding (no-op), Octave/TurboQuant KV dtypes
(incompatible with the sparse-MLA layout). The DP8+EP8 exception for
high-concurrency long-context batch traffic is the gated follow-up row above,
not a general replacement.

## Artifacts

- `experiments/baseline/results/` - all probe JSONs + metrics timelines
- `experiments/baseline/results/wedge-forensics*/` - py-spy stacks per arm
- `experiments/restart-20261228/` - restart telemetry, shutdown validation
- `docs/baseline-10x1m-wedge-2026-12-28.md` - the first wedge forensics
- `docs/restart-instrumented-2026-12-28.md` - the KFD wedge decode
- `tests/baseline_streams.py`, `tests/realistic_traffic.py` - the probes

## Arm-series addendum (2026-12-28 evening)

The follow-up arms ran the same day. Final config: argv-list manifest +
batched-tokens 16384 + shared-experts fusion env + 1024 GiB tier + the 135 s
shutdown fix, on node2 with `shmem_enabled=within_size`.

| arm | result |
|---|---|
| batched-tokens 16384 | **Kept: 10x300k TTFT p50 440 s, final config 415 s vs 543 s canonical (-24%)**; single-200k decode unchanged |
| batched-tokens 32768 | Blocked: boot check fails (42.4 vs 50.24 GiB; est. max len 874,560) - 16k is the ceiling |
| shared-experts fusion env | Neutral (+2% decode, noise); dropped next day - see the gen-45 audit (never exercised against the desync trigger; removes a kernel variable) |
| kv-offloading-size 1536 | **Negative: device-side OOM at boot**, reproducible on a clean node; reverted to 1024. Attribution corrected in the gen-45 audit: source shows **no tier-scaled device buffers**; the OOM is unexplained (16k activation peak + 1536 GiB host tier is the confound), not a connector ring-buffer mechanism |
| node2 THP (shmem_enabled=within_size) | Tier fully hugepage-backed (1,008 GiB ShmemHugePages), PageTables 2.22 GiB -> 171 MiB, tier unmaps in ~16 s. **Reverted next day** per the gen-45 audit: benefit ~6 s unmap + 2 GiB page tables vs GPU-2619 (khugepaged/SVM deadlock guidance) and unversioned node drift |
| argv-list manifest | Validated live (vllm is PID 1; the folded-scalar footgun is structurally gone) |
| upstream bug drafts | Committed under `docs/upstream/` (4 issues) |
| NVMe tier-3 survey | LMCacheConnectorV1 ships in the image; wired via `--kv-transfer-config`. Node2 layout audited: 1x NVMe for root/`/var`, 3x in RAID0 `md127` (8.7T, `/var/mnt/data`, backs modelcache-pvc), 4x in the `lvms-vg1` LVM thin pool (10.47T, ~21% used, backs glm-5-4-cache PVC). No unmounted drives; Tier 3 belongs on a new thin PVC on `lvms-vg1`, never on `/var` (DiskPressure at 85%) |

Restart behavior improved as a side effect: clean pod shutdowns now boot in
~4.5-5 minutes (gen 42/45) when the previous pod exits gracefully and the
VRAM releases in userspace.

## Related

- [canonical-manifest-2026-12-27.md](canonical-manifest-2026-12-27.md)
- [stats-recheck-2026-12-28.md](stats-recheck-2026-12-28.md)
- [stall-research-2026-12-26.md](stall-research-2026-12-26.md)
- [dp8-ep8-nuance-2026-12-28.md](dp8-ep8-nuance-2026-12-28.md)
