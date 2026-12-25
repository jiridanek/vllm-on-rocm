"""Shared gfx942 patch helpers."""
from pathlib import Path


def patch_fused_q_chunk(root: Path) -> None:
    """Allow large prefill budgets without the fused_q T>=2048 GPU fault.

    The gfx942 _fused_q_kernel faults when a single launch has more than
    1024 tokens, and it also requires input tensors to have storage offset 0.
    This wrapper splits large calls into 1024-token chunks, clones offset
    slices, and concatenates the results.
    """
    path = root / "models/deepseek_v32/common/kernels.py"
    s = path.read_text()
    s = s.replace(
        "use_pdl = current_platform.is_arch_support_pdl()",
        "use_pdl = False",
    )
    marker = "\n_FUSED_Q_CHUNK = 1024\n"
    if marker in s:
        s = s[: s.index(marker)]
    wrapper = '''

_FUSED_Q_CHUNK = 1024
_fused_q_orig = fused_q


def _fused_q_slice(t, start, end):
    if t is None:
        return None
    out = t[start:end]
    if start == 0 and out.storage_offset() == 0:
        return out
    return out.clone()


def fused_q(
    positions,
    q_pe,
    q_pe_cos_sin_cache,
    index_q,
    index_q_cos_sin_cache,
    ql_nope,
    q_scale,
    index_weights,
    index_weights_softmax_scale,
    index_weights_head_scale,
    has_indexer=True,
    index_rope_interleave=False,
    quantize_mqa=True,
):
    total = positions.shape[0]
    if total <= _FUSED_Q_CHUNK:
        return _fused_q_orig(
            positions,
            q_pe,
            q_pe_cos_sin_cache,
            index_q,
            index_q_cos_sin_cache,
            ql_nope,
            q_scale,
            index_weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            has_indexer=has_indexer,
            index_rope_interleave=index_rope_interleave,
            quantize_mqa=quantize_mqa,
        )

    index_q_parts = []
    index_weight_parts = []
    mqa_parts = []
    first_index_q = None
    first_index_weights = None
    for start in range(0, total, _FUSED_Q_CHUNK):
        end = min(start + _FUSED_Q_CHUNK, total)
        iq, iw, mqa = _fused_q_orig(
            _fused_q_slice(positions, start, end),
            _fused_q_slice(q_pe, start, end),
            q_pe_cos_sin_cache,
            _fused_q_slice(index_q, start, end),
            index_q_cos_sin_cache,
            _fused_q_slice(ql_nope, start, end),
            q_scale,
            _fused_q_slice(index_weights, start, end),
            index_weights_softmax_scale,
            index_weights_head_scale,
            has_indexer=has_indexer,
            index_rope_interleave=index_rope_interleave,
            quantize_mqa=quantize_mqa,
        )
        if start == 0:
            first_index_q = iq
            first_index_weights = iw
        index_q_parts.append(iq)
        index_weight_parts.append(iw)
        mqa_parts.append(mqa)

    if has_indexer:
        return (
            torch.cat(index_q_parts, dim=0),
            torch.cat(index_weight_parts, dim=0),
            torch.cat(mqa_parts, dim=0),
        )
    return first_index_q, first_index_weights, torch.cat(mqa_parts, dim=0)
'''
    path.write_text(s + wrapper)
