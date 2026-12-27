# vLLM on ROCm

Engineering recipes for running [vLLM](https://github.com/vllm-project/vllm)
on AMD ROCm GPUs.

## Recipes

| Recipe | Hardware | Status |
| --- | --- | --- |
| [GLM-5.4 on 8x MI300X](./glm-5.4-mi300x-vllm/) | AMD Instinct MI300X (gfx942) | Full 705 GiB Block-FP8 checkpoint, TP8, BF16 KV, 262K context, tool calling, ~135 tok/s decode |
| [GLM-5.3 on 8x MI300X — deployed reference](./glm-5.3-mi300x-vllm/) | AMD Instinct MI300X (gfx942) | Existing Helm-managed team deployment documented from live state; one Ready replica, one Pending; not HA, not a turnkey recipe |

## Important

These are engineering notes, not supported AMD or vLLM recipes. The GLM-5.4
recipe depends on the exact `vllm/vllm-openai-rocm:glm54` image and a set of
runtime patches. Pin the image and review the patches before using them.
The GLM-5.3 directory documents an existing team deployment; its Helm chart
is not vendored and its sanitized snapshots are reference material only.
See [the 5.4 vs 5.3 deployment comparison](./glm-5.4-mi300x-vllm/docs/glm-5.3-deployment-comparison.md).

No model weights, API keys, kubeconfigs, or cluster credentials are stored in
this repository.
