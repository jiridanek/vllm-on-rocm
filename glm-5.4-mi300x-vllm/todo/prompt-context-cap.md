# Prompt / context cap (client compaction)

**Status:** applied 2026-12-27 (live for new ptc sessions) · **Priority:** P1 · **Lever:** client policy

**Evidence:** `../docs/load-review-2026-12-26.md` (avg prompt 226.7K); session `969e2428` turn 32 usage 329,355 tokens

## Hypothesis

Cold-prefill cost is linear in prompt tokens. Mean loaded prompt is 226.7K and the observed session is 329K; a cap or compaction near 200K would cut a cold prefill by ~40% and reduce its interference window. It also raises the share of the pool left for other sequences.

## Experiment

1. Enable DSH compaction / trim, or a gateway prompt-size cap, at ~200K on a representative session.
2. Compare `usage.totalTokens`, `cacheReadTokens`, the cold-prefill duration and ITL during the next storm with the current session.
3. Try one cap value; do not silently truncate user context.

## Pass criteria

- cold prefill duration/ITL improves roughly in proportion to tokens removed
- no task-quality regression
- turn succeeds

## Notes

- Works only when the prefix misses; with a warm 99.7% prefix hit, a cap changes little.
- Quality risk: the 329K session context contains long history that compaction/trimming may lose.
- No server change; test on a copy of the session first.

## Preparation (2026-12-27)

- Prepared DSH profile patch: `../experiments/p1/dsh-compaction-cap.patch.yml`.
  It sets `thresholdRatio: 0.2` for `rocm-glm54` / `zai-org/GLM-5.4-FP8`:
  floor(209715) tokens vs the default 838860.
- **Applied 2026-12-27** to the live `~/.dsh/profiles/web/cordis.patch.yml`
  (backup `~/.dsh/profiles/web/cordis.patch.yml.bak-p1-2026-12-27`). The
  prepared `- id: compaction-basic` row was wrong: that is the disabled
  host-plane row; the live plugin is preset-owned. The applied patch overrides
  the whole `preset-ptc` declaration and sets `modelPolicies` on its nested
  `compaction-basic`. Threshold 209,715 tokens (was 838,860). HMR watches the
  profile patch and `preset-ptc` stays active; existing sessions keep the
  preset revision they started with, so the cap applies to new ptc sessions.
  Only `ptc` was touched; the other presets are unchanged.
- Runbook: `../experiments/p1/README.md` (P1-3) and
  `../experiments/p1/RESULTS-2026-12-27.md`.
