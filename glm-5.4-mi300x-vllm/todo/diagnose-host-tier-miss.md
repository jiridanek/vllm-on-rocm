# Diagnose the external prefix-hit collapse

**Status:** probe run 2026-12-27 during arm A; diagnosis open (no storm) · **Priority:** P1 · **Lever:** measurement

**Evidence:** `../docs/load-review-2026-12-26.md`; 2026-12-26 22:42-22:55Z storm logs

## Hypothesis

The storms start when external (host-tier) prefix hit collapses - 98.6% -> 10.9% in the 84-min review, 99.7% -> 0-45% at 22:47-22:55Z - while the same 329K-token prefix reads 328,576 cached tokens before and after. That is eviction/contention, not a changed prompt. Find out whether the 2.84M-token host tier is full, whether lookups queue behind prefill, or whether the eviction policy is the problem.

## Experiment

1. Record `kv_offload_cpu_cache_usage_perc`, `kv_offload_stores_skipped`, `kv_offload_lookup_async_delay_seconds`, `kv_offload_load_bytes` and host/device hit counters at 10-s cadence through a storm.
2. Estimate the unique prefix tokens of concurrent sessions against the 2.84M host tier.
3. Compare a single-session period with a busy period; check whether eviction == capacity, or lookups are starved (77% of async lookups >10 s in the review).

## Pass criteria

- one cause is shown to be dominant (full tier vs deferred lookups vs churn)
- the recommendation (cap concurrent contexts, client cap, or accept) follows

## Notes

- 1024 GiB is the practical host-tier ceiling on the 2 TiB node: ~1.08 TiB worker RSS + 705 GiB weights page cache leaves no room for more.
- This is the actual trigger; `--kv-offloading-size 512` gave no benefit and 768 is untested (see `../docs/fragmentation-2026-12-26.md`).
- No code change; can be done read-only.

## Preparation (2026-12-27)

- Prepared: `tests/host_tier_probe.py` (smoke-tested) - samples /metrics via
  the Route, prints delta rates and writes JSONL.
- Preliminary Prometheus read 22:35-23:05Z: waiting 5-14, gen 0.6-11 tok/s;
  some low periods have prompt=0 and lookup=0/load=0. A hit ratio only means
  something when queries > 0.
- Runbook: `../experiments/p1/README.md` (P1-4).

## Result (2026-12-27)

- `tests/host_tier_probe.py` ran 02:21:18-02:28:08Z (42 samples) through arm A
  boot and its prefill probes: `../experiments/p1/results/arm1-host-tier-probe.jsonl`.
- Controlled probe traffic: 865,415 prompt tokens, 865,415 external queries and
  **0 external hits** (unique nonces, so expected); waiting 0, host_cached 0.
  That is a cold-cache test, not the host-tier miss; it does not diagnose the
  storm. Re-run during the next real storm.
