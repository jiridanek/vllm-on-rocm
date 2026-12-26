# Prewarm representative prefixes after boot / rollout

**Status:** untested · **Priority:** P2 · **Lever:** ops script

**Evidence:** `../docs/load-review-2026-12-26.md` recommendation 4; `../docs/prefill-interference-2026-12-26.md`

## Hypothesis

The host prefix tier is in DRAM and is lost on every restart. After a rollout the first real traffic pays full cold prefill; the 84-min review saw a 28-minute storm. Replaying a few representative long prefixes after the normal warmup should restore hit rate before users arrive.

## Experiment

1. After warmup, send 2-4 long prompts taken from representative session prefixes (or synthetic repeats of a real prompt) until host-tier cached tokens rise.
2. Check `vllm:prompt_tokens_cached_by_source{source="host"}` and external hit rise before real traffic.
3. Keep warmup-paths.py's nonce prefixes for its shape-warming steps; add a separate cache-warm step.

## Pass criteria

- first real request after boot sees high external prefix hit
- no 15-30 min cold storm after a rollout
- no big idle-GPU wait

## Notes

- Current warmup uses unique nonces deliberately, so it does not populate the shared cache.
- Worth most after restart; the 22:42-22:55Z storm was not a restart, so this is not a complete fix.
