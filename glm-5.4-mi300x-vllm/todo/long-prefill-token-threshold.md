# `--long-prefill-token-threshold` (cap one prompt's prefill chunk)

**Status:** applied 2026-12-27 (measured in-overlap 2.68 tok/s vs 113.11 baseline; <=2x target not met; kept live as partial) · **Priority:** P1 · **Lever:** vLLM flag (restart)

**Evidence:** `../docs/prefill-interference-2026-12-26.md`, `../docs/load-scaling-evaluation-2026-12-26.md`

## Hypothesis

A long prompt in chunked prefill competes with running decodes for the 8192-token step budget and dominates step time. A 61,078-token uncached prompt dropped a 128-token decode from 50.4 to 11.3 tok/s (4.5x) on the legacy whole-stream metric; the true in-overlap rate was not measured. Capping the tokens one long prompt may take per step should leave step headroom for other sequences and reduce ITL spikes during the prefill.

## Experiment

1. Restart the vision manifest with `--long-prefill-token-threshold 2048` and `--long-prefill-token-threshold-adaptive` on; a second arm at 4096 if the first helps.
2. Run `tests/prefill_overlap_probe.py` (long decode first, then a ~61k uncached prefill; measures per-chunk gaps and metrics-window tok/s strictly in the overlap) plus a storm-like 230-430k prompt if possible. `tests/prefill_interference.py` is the legacy full-stream probe and is tail-biased.
3. Record TTFT, per-stream decode tok/s, p50/p95 ITL, >1 s ITL gaps and the 10-s `log_stats` queue lines.
4. A restart costs 4-40+ min (KFD boot wedge; arm B apply->Ready was 40m12s) and drops the host prefix tier; expect a cold-prefix storm. Budget the arm.

## Pass criteria

- in-overlap decode rate improves from its measured baseline while chunk-gap tails drop. A <=2x target is usable only if restated on the corrected metric, e.g. in-overlap tok/s >= idle/2; it was not evaluated by the legacy runs.
- ITL tails (>1 s gaps, p95) drop during the prefill
- no idle-time throughput regression; TTFT not worse

## Notes

- Default is 0 (disabled). The threshold is not applied when the long request is the only one in the batch - nothing to starve.
- `--long-prefill-token-threshold-adaptive` floors the threshold at `max_num_batched_tokens / (queued + running)`.
- It caps tokens per step, not total prefill time. Still the knob explicitly built for this failure.

## Preparation (2026-12-27)

- Arm: `../experiments/p1/arm1-long-prefill-threshold.yaml` (base manifest +
  `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive`).
- `oc apply --dry-run=client` passes; not applied.
- Measurement: `tests/prefill_overlap_probe.py` (corrected in-overlap); `tests/prefill_interference.py` kept only for legacy comparison.
- Runbook: `../experiments/p1/README.md` (Arm A).
- Baseline 2026-12-27 01:43Z (idle, 4 reps): decode 221.7-224.7 tok/s alone; with a 61k uncached prefill 3/4 streams fell to 12.6 tok/s (17.8x) and 1/4 waited (TTFT 10.11 s) on the legacy whole-stream metric. Raw JSON in `../experiments/p1/baseline-prefill-4rep-2026-12-27.json`; these are not in-overlap rates (see RESULTS Arm A caveat).

## Result (2026-12-27)

- Applied with the image-cap fix in gen 28 at 01:57Z; KFD wedge 20m55s
  (01:58:41->02:19:36Z), Ready 02:21:01Z. Kept in gen 29.
- The original 0.5 s-lead probe raced the big prompt's tokenization (3.2-5.6 s
  before it reached the engine). Added `--sync-metrics` to
  `tests/prefill_interference.py` (waits for `vllm:num_requests_running >= 1`).
- 4 synced reps, idle baseline 217.4 tok/s: the old full-stream calculation
  gave 47.8 / 47.9 / 31.3 / 30.9 tok/s (median 47.8, **4.5x** vs idle; TTFT
  3.52-5.43 s). Carbon's analysis of the saved timings shows this was a
  **tail-biased artifact**: the 128-token decode finished after the big
  prefill, so `decode_s` included the fast post-prefill burst. Proportional
  chunk counting gives roughly 8.1-9.5 tok/s over the post-first-chunk window
  and 2.7-4.0 tok/s over the whole decode-alive window (including TTFT), but
  that assumes every SSE chunk has the same token count (false under MTP) and
  is only a rough model. The already-streaming in-overlap rate must be
  re-measured with `prefill_overlap_probe.py`.
- The unsynced runs were bimodal (7 slow at 11.9-12.0, 3 fast when the decode beat
  the big prompt); that is consistent with the tokenization race and is not a
  server-side rate either.
- Like-for-like unsynced chunk cadence: pre-arm slow reps got 8-9 chunks in
  9.70-9.73 s (0.82-0.93/s); arm A slow reps got 16 in 10.34-10.40 s
  (1.54-1.55/s), ~1.7-1.9x. Synced 1.64-1.85/s is a different late-entry
  window and is not comparable. SSE chunks are NOT tokens (MTP can emit
  several tokens per chunk), so cadence is supporting evidence only. The
  adaptive floor makes the cap `max(2048, 8192/2)=4096`, so prefill still
  dominates the step.
- Idle decode: 14 post-arm baseline reps span 195.0-231.9 tok/s (median 219.0) vs 221.7-224.7 before. No systematic regression is evident; the earlier 218.1-222.7 subset was not the full range.
- **Corrected in-overlap measurement (arm A+B, 14:36Z):**
  `tests/prefill_overlap_probe.py --max-tokens 4096 --baseline-max-tokens 512
  --baseline-reps 1 --reps 1`. Baseline 113.11 tok/s (same long-form prompt),
  whole-stream 81.04 tok/s, **in-overlap 2.68 tok/s** (24 net tokens/8.962 s),
  chunk gap p50 0.697 s / p95 0.735 s. Valid row: running 2, waiting 0, 0
  sampler misses, 61,079-token big prompt. The <=2x target was not met on the
  corrected metric; the whole-stream number overstates the in-overlap rate
  30x. Raw: `../experiments/p1/results/arm1-overlap-probe-2026-12-27.json`.
- **Verdict: keep as a partial cadence/ITL improvement, not a fix.** The old
  4.5x average was a tail-biased whole-stream artifact. Like-for-like old
  unsynced cadence rose ~1.7-1.9x, but the current config still leaves decode
  at 2.68 tok/s during a 61k prefill. Next try if a restart is justified:
  lower threshold without the adaptive floor (512-1024). Full details:
  `../experiments/p1/RESULTS-2026-12-27.md`.

