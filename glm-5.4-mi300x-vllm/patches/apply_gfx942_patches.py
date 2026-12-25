#!/usr/bin/env python3
"""Minimal gfx942 workarounds for vllm/vllm-openai-rocm:glm54.

The glm54 image's vLLM C++ extensions (_C_stable_libtorch, _moe_C_stable_libtorch,
_rocm_C) were built without gfx942:sramecc+:xnack- code objects, so every
hipLaunchKernel into them fails with hipErrorInvalidImage/InvalidKernelFile.
This script routes the affected operations to native PyTorch, AITER, or Triton
implementations. It is idempotent and intended to run before "vllm serve".
"""
import os
from pathlib import Path

from gfx942_common import patch_fused_q_chunk

ROOT = Path(
    os.environ.get(
        'VLLM_PATCH_ROOT', '/usr/local/lib/python3.14/dist-packages/vllm'
    )
)


def replace(path, old, new, count=1):
    s = path.read_text()
    if old in s:
        path.write_text(s.replace(old, new, count))
        return True
    if new in s:
        return False
    raise RuntimeError(f'patch target missing in {path}: {old[:100]!r}')


# 1. Use native IR kernels (RMSNorm, RoPE) instead of the broken vllm_c ones.
p = ROOT / 'platforms/rocm.py'
replace(
    p,
    '        default = ["native"] if using_inductor else ["vllm_c", "native"]',
    '        default = ["native"]',
)
replace(
    p,
    '''        if cc.uses_rope_kernel():
            rotary_embedding_query_only = [
                "vllm_c",
                *(p for p in default if p != "vllm_c"),
            ]
            rotary_embedding = rotary_embedding_query_only
            if rocm_aiter_ops.is_triton_rotary_embed_enabled():
                rotary_embedding = ["aiter", *rotary_embedding]''',
    '''        if cc.uses_rope_kernel():
            rotary_embedding_query_only = ["native"]
            rotary_embedding = ["native"]''',
)

# 2. Native SiLU for MoE activation (the direct torch.ops._C path).
p = ROOT / 'model_executor/layers/fused_moe/activation.py'
replace(
    p,
    '''        else:
            torch.ops._C.silu_and_mul(output, input)''',
    '''        else:
            d = input.shape[-1] // 2
            act = torch.nn.functional.silu(input[..., :d].float())
            output.copy_((act * input[..., d:].float()).to(output.dtype))''',
)

# 3. Native concat_mla_q (the _C_cache_ops kernel lacks gfx942).
p = ROOT / '_custom_ops.py'
replace(
    p,
    '    torch.ops._C_cache_ops.concat_mla_q(ql_nope, q_pe, q_out)',
    '    torch.cat((ql_nope, q_pe), dim=-1, out=q_out)',
)

# 4. Sparse MLA backend fixes.
p = ROOT / 'v1/attention/backends/mla/rocm_aiter_mla_sparse.py'
replace(
    p,
    '''        if rocm_aiter_ops.is_triton_sparse_mla_enabled():
            reason = self._aiter_sparse_mla_unsupported_reason(vllm_config)''',
    '''        if rocm_aiter_ops.is_enabled():
            reason = self._aiter_sparse_mla_unsupported_reason(vllm_config)''',
)
replace(
    p,
    '''        if q.dtype == torch.bfloat16 and kv_rows.dtype == torch.bfloat16:
            supported_head_buckets: tuple[int, ...] = (16, 32, 64, 128)
            head_dtype_name = "BF16"
        elif (''',
    '''        if q.dtype == torch.bfloat16 and kv_rows.dtype == torch.bfloat16:
            output = torch.empty(
                (num_tokens, q.shape[1], self.kv_lora_rank),
                dtype=out_dtype,
                device=q.device,
            )
            lse = rocm_aiter_ops.triton_sparse_mla_fwd(
                q,
                kv_rows.unsqueeze(1),
                output,
                self.scale,
                indptr,
                packed,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                has_invalid=False,
                return_lse=True,
            )
            assert lse is not None
            output = torch.where(has_keys.unsqueeze(-1), output, 0.0)
            lse = torch.where(has_keys, lse.float(), float("-inf"))
            return output, lse
        elif (''',
)

# 5. Sparse indexer top-k fixes (different file with the same basename).
p = ROOT / 'v1/attention/ops/rocm_aiter_mla_sparse.py'
replace(
    p,
    '''            torch.ops._C.top_k_per_row_decode(
                logits,
                next_n,
                decode_metadata.seq_lens,
                topk_indices,
                num_rows,
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )''',
    '''            rocm_aiter_ops.indexer_top_k_decode(
                logits[:num_rows],
                next_n,
                decode_metadata.seq_lens,
                topk_indices[:num_rows],
                topk_tokens,
            )''',
)
replace(
    p,
    '''            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )''',
    '''            else:
                _launch_aiter_top_k_per_row_prefill(
                    logits[:num_rows],
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices[:num_rows],
                    topk_tokens,
                )''',
)

# 6. Use the Triton merge_attn_states on ROCm.
p = ROOT / 'v1/attention/ops/merge_attn_states.py'
replace(
    p,
    '''        if current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            return get_cdna_version() >= 3
        return False''',
    '''        if current_platform.is_rocm():
            return False
        return False''',
)

patch_fused_q_chunk(ROOT)

print('gfx942 patches applied')
