# vLLM on ROCm

Engineering recipes for running [vLLM](https://github.com/vllm-project/vllm)
on AMD ROCm GPUs.

## Recipes

| Recipe | Hardware | Status |
| --- | --- | --- |
| [GLM-5.4 on 8x MI300X](./glm-5.4-mi300x-vllm/) | AMD Instinct MI300X (gfx942) | Full 705 GiB Block-FP8 checkpoint, TP8, BF16 KV, 262K context, tool calling, ~135 tok/s decode |

## Important

These are engineering notes, not supported AMD or vLLM recipes. The GLM-5.4
recipe depends on the exact `vllm/vllm-openai-rocm:glm54` image and a set of
runtime patches. Pin the image and review the patches before using them.

No model weights, API keys, kubeconfigs, or cluster credentials are stored in
this repository.
