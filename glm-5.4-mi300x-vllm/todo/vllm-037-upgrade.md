# Move to vLLM 0.37+ once GLM-5.4 is merged upstream

**Status:** untested · **Priority:** P3 · **Lever:** upgrade (blocked upstream)

**Evidence:** `../docs/vllm-rs-vendor-audit.md`; `../README.md` version callout

## Hypothesis

We run a vendor 0.34.1rc1.dev316 snapshot because no released vLLM has GLM-5.4: the PRs (#77220, #77252) are open, v0.36.0 has no `vllm/models/glm_loop/`, the official recipe wants >= 0.37.0 nightly. When it lands, new scheduler knobs and fixes come with it; it may also remove the vendor binary risk.

## Experiment

1. Watch #77220/#77252 and the v0.37.0 release. When merged: rebuild the gfx942 C++ extensions from the v0.37 source (the current Dockerfile builds them from v0.32.0), re-apply the model patches, rebuild vllm-rs from the matching tree.
2. Re-run the 1M needle, AITER JIT, latency probes and the load-review baseline before keeping it.

## Pass criteria

- boots gfx942 with the same patches
- all benchmarks at least match the current numbers
- vllm-rs rebuild matches

## Notes

- Blocked; do not attempt to rebase to 0.36 (no GLM-5.4 code).
- This is the only way to get off the vendor dev snapshot; unrelated to the immediate storm mitigation.
