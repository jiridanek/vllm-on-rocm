#!/usr/bin/env python3
"""Minimal gfx942 patches for the derived image with rebuilt C++ extensions.

The derived image supplies gfx942 builds of _C_stable_libtorch,
_moe_C_stable_libtorch and _rocm_C, so the generic vllm_c kernels (RMSNorm,
SiLU, top-k, merge, custom all-reduce, skinny GEMM) can be used directly.
Only two model-specific paths still need Python changes:

* Force AITER Triton sparse MLA on gfx942 (the upstream gate is gfx950-only).
* Route the BF16 LoopLM prefix-bank through Triton sparse MLA, because the
  AITER ASM decode heuristic has no gfx942 BF16 kernel.
"""
import os
from pathlib import Path

from gfx942_common import patch_fused_q_chunk

ROOT = Path(
    os.environ.get(
        "VLLM_PATCH_ROOT", "/usr/local/lib/python3.14/dist-packages/vllm"
    )
)


def replace(path, old, new, count=1):
    s = path.read_text()
    if old in s:
        path.write_text(s.replace(old, new, count))
        return True
    if new in s:
        return False
    raise RuntimeError(f"patch target missing in {path}: {old[:100]!r}")


p = ROOT / "v1/attention/backends/mla/rocm_aiter_mla_sparse.py"
replace(
    p,
    """        if rocm_aiter_ops.is_triton_sparse_mla_enabled():
            reason = self._aiter_sparse_mla_unsupported_reason(vllm_config)""",
    """        if rocm_aiter_ops.is_enabled():
            reason = self._aiter_sparse_mla_unsupported_reason(vllm_config)""",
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

patch_fused_q_chunk(ROOT)

print("gfx942 C++ image patches applied")
