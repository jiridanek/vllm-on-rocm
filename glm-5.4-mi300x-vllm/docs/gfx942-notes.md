# gfx942 notes: why GLM-5.4 fails in the glm54 image

## Summary

The `vllm/vllm-openai-rocm:glm54` image contains gfx942 code for PyTorch and
AITER, but vLLM's own C++ extensions were built without compatible
`gfx942:sramecc+:xnack-` code objects:

- `_C_stable_libtorch.abi3.so`
- `_moe_C_stable_libtorch.abi3.so`
- `_rocm_C.abi3.so`

Calls into those libraries fail immediately with `hipErrorInvalidImage` (200)
or `hipErrorInvalidKernelFile` (218). The failure is not sticky, but the HIP
error remains armed until the next `hipGetLastError()`. The next ordinary
PyTorch ATen op then reports the error, which makes it look like ATen is
broken. This produced a long series of misleading "first op fails, then
works" symptoms.

## How the root cause was proven

1. `AMD_LOG_LEVEL=3` showed:

   ```
   hip_fatbin.cpp: No compatible code objects found with HIP_FORCE_SPIRV_CODEOBJECT=0.
   Rebuild the application with option --offload-arch=gfx942:sramecc+:xnack-
   hipLaunchKernel: Returned hipErrorInvalidImage
   ```

2. A small `LD_PRELOAD` interceptor around `hipLaunchKernel` logged the
   library, symbol, grid, and return code for every launch. It identified the
   exact failing kernels:

   - `vllm::rms_norm_kernel`
   - `vllm::fused_add_rms_norm_kernel`
   - `vllm::act_and_mul_kernel`
   - `vllm::moe::moe_align_block_size_kernel`
   - `vllm::moe::count_and_sort_expert_tokens_kernel`
   - `vllm::ConcatMLAQKernel`
   - `vllm::topKPerRowDecode` / `topKPerRowPrefill`
   - `vllm::merge_attn_states_kernel`
   - `vllm::minimax_m3_fused_ops` Q-norm/RoPE/KV-insert kernels
   - `wvSplitK_hf_sml_*` in `_rocm_C`

3. Replacing each with a native PyTorch, AITER, or Triton path made the
   corresponding failure disappear. The final deployment has zero non-zero
   HIP launch return codes during startup and inference.

## Workaround matrix

| Subsystem | Broken path in the image | Working path |
| --- | --- | --- |
| IR RMSNorm / RoPE | `vllm_c` kernels | Native IR implementations || Dense / shared SiLU | `act_and_mul_kernel` | Native `F.silu(a) * b`, FP32 accumulation |
| Unquantized small-M GEMM | `wvSplitK_hf_sml_*` | `VLLM_ROCM_USE_SKINNY_GEMM=0` |
| MoE routing / experts | `_moe_C` align/sort + Inductor `grouped_topk` | `TORCH_COMPILE_DISABLE=1`, AITER Triton MXFP8 MoE |
| DSA indexer top-k | `topKPerRowDecode` / `topKPerRowPrefill` | AITER top-k launchers |
| MLA Q concat | `ConcatMLAQKernel` | `torch.cat` |
| Sparse MLA | gfx950-only gate / AITER ASM decode | AITER Triton sparse MLA with BF16 KV |
| LoopLM pass-2 bank merge | AITER ASM decode + `merge_attn_states_kernel` | Triton sparse MLA with LSE + Triton merge |
| Legacy CustomOps | `torch.ops._C` CustomOps | `--compilation-config '{"custom_ops":["none"]}'` |
| TP collectives | Custom all-reduce | `--disable-custom-all-reduce` (RCCL) |

## Two independent issues that are not stale-error artifacts

### FP8 KV cache on gfx942

AITER's Triton sparse MLA classifier expects OCP `e4m3fn` and explicitly
rejects `float8_e4m3fnuz`, which is what vLLM uses for FP8 KV cache on
gfx942. Use BF16 KV cache (`--kv-cache-dtype auto`). This is separate from
the C++ fatbin problem.

### `_fused_q_kernel` page fault at T >= 2048

The Triton `fused_q` kernel used by the DSA indexer works at T=8 and T=1024
but causes a GPU memory access fault at T=2048 and T=16384. vLLM's
`profile_run` uses `2 * max_num_batched_tokens`, so the default 8192 budget
would fault at T=16384. Setting `--max-num-batched-tokens 512` keeps profile
and prefill chunks at T<=1024.

## Memory behavior on 8x MI300X

- Full checkpoint: 726.7 GiB, 282 shards.
- `AiterTritonMxfp8ExpertsMonolithic` keeps routed experts packed in 1-byte
  MXFP8. Dense/shared projections are dequantized by the MXFP8 emulation path.
- Measured weights + non-torch memory: ~97.6 GiB per GPU.
- KV cache at `--gpu-memory-utilization 0.85`: 725,215 tokens (~65 GiB per
  GPU), enough for 22x 32,768-token requests.

## Validation performed

- Greedy coding prompt: coherent Python, correct Fibonacci implementation.
- Forced `get_weather` tool call: parsed `{"city":"Paris","unit":"celsius"}`.
- 2,547-token needle prompt: correct retrieval.
- 32,688-token needle prompt: correct retrieval from the reasoning stream.
- Route: `401` without API key, `200` with key, `/health` `200`.

## FP8 checkpoint results

The official `zai-org/GLM-5.4-FP8` checkpoint (Block-128 FP8, 705 GiB, 142
shards) loads on gfx942 with `--linear-backend aiter --moe-backend aiter`.
It is the recommended configuration:

| Configuration | Decode tok/s | 32K retrieval |
| --- | ---: | ---: |
| MXFP8 TP8, AITER Triton MXFP8 MoE | 105-109 | 8.66 s |
| FP8 TP8, AITER FP8 linear/MoE, 32K window | **134.94** | 9.45 s |
| FP8 TP8, AITER FP8 linear/MoE, 262K window | 120.63 | 8.19 s |
| FP8 TP8, sustained 256-token decode at 252,998-token context | 119.41 | 54.31 s TTFT |
| FP8 DP8+EP8, AITER FP8 | 63.70 | 21.58 s |
| FP8 TP8+EP8, AITER FP8 | 109.41 | 7.09 s |

FP8 DP8+EP8 is functional but slower for single-stream decode and prefill, so
TP8 remains the recommended topology. DP8+EP8 is TP=1: every rank replicates
the non-expert weights and runs all 64 attention heads and the DSA indexer
(TP8 runs 8 local heads); the gfx950 fused dual-bank MLA kernel is not
available on gfx942 (Triton sparse MLA plus merge), and each of the 103 MoE
slots pays an XGMI all-to-all. AMD's GLM-5.3-FP8 gfx942 benchmark
(vLLM 0.28.0, 202,752-token window, c=128) does find a long-context batch
crossover: DP8+EP8 +147% at 96K/32K, -26% at 8K/1K, with worse median TPOT
in both. Do not extrapolate this to GLM-5.4 1M; see
[dp8-ep8-nuance-2026-12-28.md](dp8-ep8-nuance-2026-12-28.md). The MXFP8
Triton MoE backend rejects EP parallel configurations, and
Inductor/PIECEWISE compilation rejects the MXFP8 backend on ROCm; both paths
are therefore not used.

## Not validated

- FP8 KV cache (BF16 KV is used)
- Inductor/PIECEWISE compilation with the MXFP8 backend
- Sustained throughput or multi-tenant load
- Contexts longer than 262,144 tokens
- Any image other than `vllm/vllm-openai-rocm:glm54`
