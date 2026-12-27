# Enable AITER fused shared experts

**Status:** untested · **Priority:** P2 · **Lever:** env `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` (restart required)

**Evidence:** [../docs/glm-5.3-deployment-comparison.md](../docs/glm-5.3-deployment-comparison.md);
GLM-5.3 Helm values; 5.4 image/model introspection, 2026-12-27.

## Hypothesis

GLM-5.3 sets `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` in its Helm
`envs`. GLM-5.4 does not set it; the variable is unset in the live pod and
vLLM's default is `False`. The 5.4 image has the path: `vllm/envs.py` and
`vllm/_aiter_ops.py` implement/read the switch, `glm_loop/amd/model.py`
constructs `DeepseekV2MoE` modules, and the GLM-5.4 text config has
`n_routed_experts: 256`, `n_shared_experts: 1`, `num_experts_per_tok: 8`.
The image's FP8 compatibility helper accepts block-quantized FP8 when the
routed/shared ignore policy matches. 5.4 already runs `--moe-backend aiter`
and `--compilation-config custom_ops:["all"]`.

Fusing the shared expert into the routed MoE launch can remove a separate
shared-expert launch per layer. It may be a small decode gain, neutral, or
skipped. This is a 5.3 performance switch not enabled in 5.4; it has not been
measured on GLM-5.4.

## Experiment

1. Preserve a baseline from the current pod (same prompts, concurrency and
   cache warmth) before restart. Relevant existing figures: 32K decode
   134.94 tok/s, 262K sustained 119.41 tok/s, 8-way aggregate 328.8 tok/s
   ([../README.md](../README.md)).
2. Add to the `vllm` container env in `manifests/02-deployment-1m-fp8-vision.yaml`:

   ```yaml
   - name: VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS
     value: "1"
   ```

   Roll out with `oc rollout status --timeout=61m`; allow for a KFD boot
   wedge and do not bounce it.
3. Confirm the env is present in the pod. Inspect boot logs case-insensitively
   for `skipping shared-expert fusion` or `cannot be enabled` (the
   operator-visible warning is `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is
   enabled but cannot be enabled - skipping shared-expert fusion`; the
   capitalized `Skipping shared-expert fusion at ...` line is DEBUG-only).
   An incompatibility warning means the flag did not engage; stop there.
4. Compare the same decode workload(s), TTFT and 8-way aggregate on the new
   pod. Run `tests/test_real.py` and a long-context retrieval check for
   correctness. Keep prompt and cache state matched to the baseline.
5. If the flag is skipped or shows no gain, remove it and collect the rollout
   baseline; do not stack it with other kernel changes.

## Pass criteria

- no skip warning and no boot/load error
- decode or aggregate improvement larger than the repeat-run noise (target at
  least 3%) with no TTFT, throughput or correctness regression
- if neutral or worse, revert to the baseline (current env unset)

## Notes

- Read at module import: a pod restart is required; no hot reload.
- This changes kernel selection, so use the cache-isolation rule from
  `docs/lessons-from-qwen-3.8.md` for the arm; do not clear the shared
  `glm-5-4-jit-cache` PVC without taking a backup.
- The 5.3 flag is evidence that the same ROCm/AITER stack uses it, not proof
  that this different model (GLM-5.4, `glm_loop`) benefits or is compatible.
- Check the 5.3 deployment reference for the flag's other context; do not copy
  5.3's probe/timeout settings.
