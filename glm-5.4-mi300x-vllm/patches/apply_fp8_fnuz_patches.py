#!/usr/bin/env python3
"""Enable BF16-q + FNUZ-FP8-KV sparse MLA on gfx942.

On gfx942 the native FP8 encoding is e4m3fnuz, while AITER's Gluon sparse-MLA
kernel hardcodes OCP e4m3 (gl.float8e4nv) for FP8 cache loads. This patch:
  * decodes FP8 cache bytes as FNUZ (gl.float8e4b8) in the Gluon kernel;
  * lets AITER's flat fp8_scalar cache classifier accept FNUZ on gfx942;
  * keeps queries BF16 (dot_precision="bf16") and routes BF16-q/FNUZ-KV
    sparse MLA through the Triton kernel in vLLM's ROCm MLA backend.
"""
import os
from pathlib import Path

VLLM_ROOT = Path(
    os.environ.get('VLLM_PATCH_ROOT', '/usr/local/lib/python3.14/dist-packages/vllm')
)
AITER_ROOT = Path(
    os.environ.get('AITER_PATCH_ROOT', '/usr/local/lib/python3.14/dist-packages/aiter')
)


def replace(path, old, new, count=1):
    s = path.read_text()
    if old in s:
        path.write_text(s.replace(old, new, count))
        return True
    if new in s:
        return False
    raise RuntimeError(f'patch target missing in {path}: {old[:120]!r}')


# 1. AITER flat cache classifier: accept gfx942's native FNUZ encoding.
p = AITER_ROOT / 'ops/triton/attention/sparse_mla.py'
replace(
    p,
    '''    if kv.dtype == torch.float8_e4m3fnuz:
        raise ValueError(
            f"{what}: float8_e4m3fnuz is the gfx942 encoding; gfx950 reads OCP e4m3"
        )
''',
    '''    if kv.dtype == torch.float8_e4m3fnuz:
        pass  # gfx942 native FNUZ; the gfx942 kernel decodes it as FNUZ
''',
)
replace(
    p,
    '''    if arch in FP8_ARCHS:
        return
    got = [
''',
    '''    if arch in FP8_ARCHS:
        return
    if arch == "gfx942" and fmt == "fp8_scalar" and q_dtype == torch.bfloat16:
        return  # gfx942: BF16 q + FNUZ fp8 cache through bf16 dots
    got = [
''',
)

# 2. AITER Gluon kernel: decode FP8 cache bytes as FNUZ on gfx942.
p = AITER_ROOT / 'ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py'
s = p.read_text()
if 'gl.float8e4nv' in s:
    p.write_text(s.replace('gl.float8e4nv', 'gl.float8e4b8'))
elif 'gl.float8e4b8' not in s:
    raise RuntimeError('no FP8 e4m3 dtype references found in Gluon sparse MLA')

# 3. vLLM ROCm MLA backend: keep q BF16 with FP8 KV and use Triton.
p = VLLM_ROOT / 'v1/attention/backends/mla/rocm_aiter_mla_sparse.py'
replace(
    p,
    '''        if fp8_attention:
            kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(current_platform.fp8_dtype())
            if q.dtype != current_platform.fp8_dtype():
                original_q_shape = q.shape
                q, _ = ops.scaled_fp8_quant(q.view(q.shape[0], -1), layer._q_scale)
                q = q.view(original_q_shape)
        if self.use_aiter_sparse_mla:
''',
    '''        if fp8_attention:
            kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(current_platform.fp8_dtype())
        if self.use_aiter_sparse_mla:
''',
)
replace(
    p,
    '''            if fp8_attention and not fp8_ds_mla_cache:
                q = layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                    ql_nope, q_pe, layer._q_scale
                )
''',
    '''            if (
                fp8_attention
                and not fp8_ds_mla_cache
                and ql_nope.dtype == current_platform.fp8_dtype()
            ):
                q = layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                    ql_nope, q_pe, layer._q_scale
                )
''',
)
replace(
    p,
    '''        if fp8_attention and not fp8_ds_mla_cache:
            return layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                ql_nope, q_pe, layer._q_scale
            )
''',
    '''        if (
            fp8_attention
            and not fp8_ds_mla_cache
            and ql_nope.dtype == current_platform.fp8_dtype()
        ):
            return layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                ql_nope, q_pe, layer._q_scale
            )
''',
)
replace(
    p,
    '''        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        if fp8_attention:
            kv_rows = kv_rows.view(current_platform.fp8_dtype())
            if q.dtype != current_platform.fp8_dtype():
                orig_shape = q.shape
                q, _ = ops.scaled_fp8_quant(q.view(num_tokens, -1), layer._q_scale)
                q = q.view(orig_shape)

        if q.dtype == torch.bfloat16 and kv_rows.dtype == torch.bfloat16:
''',
    '''        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        if fp8_attention:
            kv_rows = kv_rows.view(current_platform.fp8_dtype())

        if q.dtype == torch.bfloat16 and kv_rows.dtype == current_platform.fp8_dtype():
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
                kv_scale=kv_scale,
                has_invalid=False,
                return_lse=True,
                dot_precision="bf16",
            )
            assert lse is not None
            output = torch.where(has_keys.unsqueeze(-1), output, 0.0)
            lse = torch.where(has_keys, lse.float(), float("-inf"))
            return output, lse

        if q.dtype == torch.bfloat16 and kv_rows.dtype == torch.bfloat16:
''',
)

# 4. GLM-5.4 LoopLM: do not quantize the MQA query to FP8 on gfx942.
p = VLLM_ROOT / 'models/glm_loop/amd/attention.py'
replace(
    p,
    '            quantize_mqa=self._fp8_kv and self.kv_cache_dtype != "fp8_ds_mla",',
    '            quantize_mqa=False,',
)
replace(
    p,
    '''        if self._fp8_kv and self.kv_cache_dtype != "fp8_ds_mla":
            # fp8_e4m3 KV: mqa_q is the full [ql_nope; q_pe] packed as fp8.
            return mqa_q[:num_actual]
        return (ql_nope[:num_actual], mqa_q[:num_actual])
''',
    '''        if (
            self._fp8_kv
            and self.kv_cache_dtype != "fp8_ds_mla"
            and mqa_q.dtype == current_platform.fp8_dtype()
        ):
            # FP8 q is the full [ql_nope; q_pe] packed tensor.
            return mqa_q[:num_actual]
        return (ql_nope[:num_actual], mqa_q[:num_actual])
''',
)

print('FNUZ FP8 KV patches applied')
