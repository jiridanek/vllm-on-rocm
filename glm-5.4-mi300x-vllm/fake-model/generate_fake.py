#!/usr/bin/env python3
"""Generate reduced-size GLM-5.4 (glm_loop) checkpoints.

Two tiers are produced:

* tiny         -- smallest checkpoint that still exercises the loader, config
                  validation, tokenizer and chat template.  Hidden size, head
                  count, MLA ranks and MoE width are reduced; loop semantics
                  (prelude/loop/coda, 2 cycles, damp gates, shared indexer
                  pattern, MTP layer) are preserved.
* kernel-smoke -- full hidden size, attention heads, MLA ranks/head dims and
                  full-width dense/MoE layers, but only 5 physical layers and
                  8 routed experts so AITER MLA/MoE kernels can be exercised.

No full weights are downloaded.  Tensor values are deterministic synthetic
patterns.  The tensor inventory (names/shapes/dtypes) is derived from the
official config and verified against the published safetensors index/headers.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF_HF = ROOT / "reference" / "hf"
ARTIFACTS = ROOT / "artifacts"

DTYPE_SIZE = {
    "F8_E4M3": 1,
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "BOOL": 1,
}

# Deterministic byte patterns.  Values are deliberately small and zero-mean
# so a synthetic model produces finite, well-scaled activations.
PAT_F8 = b"\x18\x98"          # e4m3 +0.0625 / -0.0625
PAT_U8_SCALE = b"\x7f"         # ue8m0 2**0 = 1.0
PAT_BF16_SMALL = b"\x80\x3c\x80\xbc"  # +0.015625 / -0.015625
PAT_BF16_ONE = b"\x80\x3f"    # 1.0
PAT_BF16_ZERO = b"\x00\x00"
PAT_F32_ZERO = b"\x00\x00\x00\x00"

COPY_FILES = [
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "processor_config.json",
]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def tensor_nbytes(dtype: str, shape) -> int:
    return prod(shape) * DTYPE_SIZE[dtype]


def tier_overrides(ref_cfg: dict, tier: str) -> dict:
    """Return (text_overrides, vision_overrides) for a tier."""
    t = ref_cfg["text_config"]
    if tier == "tiny":
        text = {
            "hidden_size": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "q_lora_rank": 512,
            "num_hidden_layers": 4,
            "first_k_dense_replace": 3,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "moe_intermediate_size": 128,
            "intermediate_size": 256,
            "loop_prelude_layers": 2,
            "loop_layers": 1,
            "loop_coda_layers": 1,
            "loop_cycles": 2,
        }
        vision = {
            "depth": 1,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 256,
            "out_hidden_size": 256,
            "projection_intermediate_size": 256,
        }
    elif tier == "kernel-smoke":
        text = {
            "hidden_size": t["hidden_size"],
            "num_attention_heads": t["num_attention_heads"],
            "num_key_value_heads": t["num_key_value_heads"],
            "q_lora_rank": t["q_lora_rank"],
            "num_hidden_layers": 5,
            "first_k_dense_replace": 3,
            "n_routed_experts": 8,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": t["moe_intermediate_size"],
            "intermediate_size": t["intermediate_size"],
            "loop_prelude_layers": 3,
            "loop_layers": 1,
            "loop_coda_layers": 1,
            "loop_cycles": 2,
        }
        vision = {
            "depth": 1,
            "hidden_size": 1024,
            "num_heads": 16,
            "intermediate_size": 4096,
            "out_hidden_size": t["hidden_size"],
            "projection_intermediate_size": 1024,
        }
    else:
        raise ValueError(f"unknown tier: {tier}")
    return text, vision


def build_config(ref_cfg: dict, tier: str) -> dict:
    cfg = copy.deepcopy(ref_cfg)
    text_over, vision_over = tier_overrides(ref_cfg, tier)
    t = cfg["text_config"]
    t.update(text_over)

    n = t["num_hidden_layers"]
    ref_t = ref_cfg["text_config"]
    if n > len(ref_t["layer_types"]):
        raise ValueError("tier has more layers than reference")
    t["layer_types"] = list(ref_t["layer_types"][:n])
    t["mlp_layer_types"] = list(ref_t["mlp_layer_types"][:n])
    t["indexer_types"] = list(ref_t["indexer_types"][:n])
    # The first layer of the loop region must own a full indexer: pass 0 of
    # the loop computes the sparse top-k indices that later loop passes and
    # shared-indexer layers reuse.  (Official layer 26 is "full".)
    if t["loop_layers"] > 0:
        t["indexer_types"][t["loop_prelude_layers"]] = "full"

    # Loop bookkeeping must stay internally consistent.
    assert t["loop_prelude_layers"] + t["loop_layers"] + t["loop_coda_layers"] == n
    assert t["loop_cycles"] >= 1
    assert len(t["layer_types"]) == n
    assert len(t["mlp_layer_types"]) == n
    assert len(t["indexer_types"]) == n
    assert t["mlp_layer_types"].count("dense") == t["first_k_dense_replace"]
    assert t["n_routed_experts"] >= t["num_experts_per_tok"]
    assert t["n_routed_experts"] % max(t.get("n_group", 1), 1) == 0

    v = cfg["vision_config"]
    v.update(vision_over)
    assert v["out_hidden_size"] == t["hidden_size"]
    assert v["hidden_size"] % v["num_heads"] == 0

    # Every quantized input dimension must be divisible by the MXFP8 block.
    quant_in_dims = [
        t["hidden_size"],
        t["q_lora_rank"],
        t["kv_lora_rank"],
        t["intermediate_size"],
        t["moe_intermediate_size"],
        t["n_shared_experts"] * t["moe_intermediate_size"],
        t["num_attention_heads"] * t["v_head_dim"],
        t["num_attention_heads"] * (t["qk_nope_head_dim"] + t["v_head_dim"]),
        t["index_n_heads"] * t["index_head_dim"],
    ]
    for d in quant_in_dims:
        assert d % 32 == 0, (d, "not MXFP8 block aligned")

    cfg["quantization_config"]["modules_to_not_convert"] = unquantized_modules(cfg)
    return cfg


def unquantized_modules(cfg: dict) -> list[str]:
    """Rebuild modules_to_not_convert for the (possibly reduced) config."""
    t = cfg["text_config"]
    v = cfg["vision_config"]
    mods = [
        "lm_head",
        "model.language_model.embed_tokens",
        "model.language_model.norm",
    ]
    for i in range(t["loop_cycles"]):
        mods.append(f"model.language_model.loop_damp_gates.{i}")
        mods.append(f"model.language_model.loop_damp_gates.{i}.bias")

    def add_layer(i: int, indexer_kind: str, mlp_kind: str, mtp: bool = False):
        p = f"model.language_model.layers.{i}"
        mods.extend(
            [
                f"{p}.input_layernorm",
                f"{p}.post_attention_layernorm",
                f"{p}.self_attn.q_a_layernorm",
                f"{p}.self_attn.kv_a_layernorm",
            ]
        )
        if indexer_kind == "full":
            mods.extend(
                [
                    f"{p}.self_attn.indexer.k_norm",
                    f"{p}.self_attn.indexer.k_norm.bias",
                    f"{p}.self_attn.indexer.weights_proj",
                ]
            )
        if mlp_kind == "sparse":
            mods.append(f"{p}.mlp.gate")
            mods.append(f"{p}.mlp.gate.e_score_correction_bias")
        if mtp:
            mods.extend(
                [
                    f"{p}.eh_proj",
                    f"{p}.enorm",
                    f"{p}.hnorm",
                    f"{p}.shared_head.norm",
                ]
            )

    for i in range(t["num_hidden_layers"]):
        add_layer(i, t["indexer_types"][i], t["mlp_layer_types"][i])
    add_layer(t["num_hidden_layers"], "full", "sparse", mtp=True)

    mods.append("visual")
    for b in range(v["depth"]):
        p = f"model.visual.blocks.{b}"
        mods.extend(
            [
                f"{p}.attn.k_norm",
                f"{p}.attn.proj",
                f"{p}.attn.proj.bias",
                f"{p}.attn.q_norm",
                f"{p}.attn.qkv",
                f"{p}.attn.qkv.bias",
                f"{p}.mlp.down_proj",
                f"{p}.mlp.down_proj.bias",
                f"{p}.mlp.gate_proj",
                f"{p}.mlp.gate_proj.bias",
                f"{p}.mlp.up_proj",
                f"{p}.mlp.up_proj.bias",
                f"{p}.norm1",
                f"{p}.norm2",
            ]
        )
    mods.extend(
        [
            "model.visual.downsample",
            "model.visual.downsample.bias",
            "model.visual.merger.down_proj",
            "model.visual.merger.gate_proj",
            "model.visual.merger.post_projection_norm",
            "model.visual.merger.post_projection_norm.bias",
            "model.visual.merger.proj",
            "model.visual.merger.up_proj",
            "model.visual.patch_embed.proj",
            "model.visual.patch_embed.proj.bias",
            "model.visual.post_layernorm",
        ]
    )
    return mods


def expected_tensors(cfg: dict) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return name -> (dtype, shape) for every tensor in the checkpoint."""
    t = cfg["text_config"]
    v = cfg["vision_config"]
    out: dict[str, tuple[str, tuple[int, ...]]] = {}

    def add(name, dtype, shape):
        out[name] = (dtype, tuple(int(x) for x in shape))

    def linear(prefix, out_dim, in_dim, quant=True):
        if quant:
            add(prefix + ".weight", "F8_E4M3", (out_dim, in_dim))
            add(prefix + ".weight_scale_inv", "U8", (out_dim, in_dim // 32))
        else:
            add(prefix + ".weight", "BF16", (out_dim, in_dim))

    H = t["hidden_size"]
    nq = t["num_attention_heads"]
    qk = t["qk_head_dim"]
    qn = t["qk_nope_head_dim"]
    qr = t["qk_rope_head_dim"]
    vh = t["v_head_dim"]

    add("lm_head.weight", "BF16", (t["vocab_size"], H))
    add("model.language_model.embed_tokens.weight", "BF16", (t["vocab_size"], H))
    add("model.language_model.norm.weight", "BF16", (H,))
    for i in range(t["loop_cycles"]):
        add(f"loop_region_gate_1_{i}.weight", "BF16", (1, H))
        add(f"loop_region_gate_1_{i}.bias", "BF16", (1,))

    def add_layer(i, mlp_kind, indexer_kind, mtp=False):
        p = f"model.language_model.layers.{i}"
        add(p + ".input_layernorm.weight", "BF16", (H,))
        add(p + ".post_attention_layernorm.weight", "BF16", (H,))
        sa = p + ".self_attn"
        linear(sa + ".q_a_proj", t["q_lora_rank"], H)
        add(sa + ".q_a_layernorm.weight", "BF16", (t["q_lora_rank"],))
        linear(sa + ".q_b_proj", nq * qk, t["q_lora_rank"])
        linear(sa + ".kv_a_proj_with_mqa", t["kv_lora_rank"] + qr, H)
        add(sa + ".kv_a_layernorm.weight", "BF16", (t["kv_lora_rank"],))
        linear(sa + ".kv_b_proj", nq * (qn + vh), t["kv_lora_rank"])
        linear(sa + ".o_proj", H, nq * vh)
        if indexer_kind == "full":
            linear(sa + ".indexer.wq_b", t["index_n_heads"] * t["index_head_dim"], t["q_lora_rank"])
            linear(sa + ".indexer.wk", t["index_head_dim"], H)
            add(sa + ".indexer.weights_proj.weight", "BF16", (t["index_n_heads"], H))
            add(sa + ".indexer.k_norm.weight", "BF16", (t["index_head_dim"],))
            add(sa + ".indexer.k_norm.bias", "BF16", (t["index_head_dim"],))
        if mlp_kind == "dense":
            linear(p + ".mlp.gate_proj", t["intermediate_size"], H)
            linear(p + ".mlp.up_proj", t["intermediate_size"], H)
            linear(p + ".mlp.down_proj", H, t["intermediate_size"])
        else:
            add(p + ".mlp.gate.weight", "BF16", (t["n_routed_experts"], H))
            add(p + ".mlp.gate.e_score_correction_bias", "F32", (t["n_routed_experts"],))
            si = t["moe_intermediate_size"] * t["n_shared_experts"]
            linear(p + ".mlp.shared_experts.gate_proj", si, H)
            linear(p + ".mlp.shared_experts.up_proj", si, H)
            linear(p + ".mlp.shared_experts.down_proj", H, si)
            for e in range(t["n_routed_experts"]):
                linear(f"{p}.mlp.experts.{e}.gate_proj", t["moe_intermediate_size"], H)
                linear(f"{p}.mlp.experts.{e}.up_proj", t["moe_intermediate_size"], H)
                linear(f"{p}.mlp.experts.{e}.down_proj", H, t["moe_intermediate_size"])
        if mtp:
            add(p + ".eh_proj.weight", "BF16", (H, 2 * H))
            add(p + ".enorm.weight", "BF16", (H,))
            add(p + ".hnorm.weight", "BF16", (H,))
            add(p + ".shared_head.norm.weight", "BF16", (H,))

    for i in range(t["num_hidden_layers"]):
        add_layer(i, t["mlp_layer_types"][i], t["indexer_types"][i])
    add_layer(t["num_hidden_layers"], "sparse", "full", mtp=True)

    vh = v["hidden_size"]
    vo = v["out_hidden_size"]
    vi = v["intermediate_size"]
    vp = v["projection_intermediate_size"]
    add(
        "model.visual.patch_embed.proj.weight",
        "BF16",
        (vh, v["in_channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"]),
    )
    add("model.visual.patch_embed.proj.bias", "BF16", (vh,))
    add("model.visual.post_layernorm.weight", "BF16", (vh,))
    add(
        "model.visual.downsample.weight",
        "BF16",
        (vo, vh, v["spatial_merge_size"], v["spatial_merge_size"]),
    )
    add("model.visual.downsample.bias", "BF16", (vo,))
    add("model.visual.merger.proj.weight", "BF16", (vo, vo))
    add("model.visual.merger.post_projection_norm.weight", "BF16", (vo,))
    add("model.visual.merger.post_projection_norm.bias", "BF16", (vo,))
    add("model.visual.merger.gate_proj.weight", "BF16", (vp, vo))
    add("model.visual.merger.up_proj.weight", "BF16", (vp, vo))
    add("model.visual.merger.down_proj.weight", "BF16", (vo, vp))
    head_dim = vh // v["num_heads"]
    for b in range(v["depth"]):
        p = f"model.visual.blocks.{b}"
        add(p + ".norm1.weight", "BF16", (vh,))
        add(p + ".norm2.weight", "BF16", (vh,))
        add(p + ".attn.qkv.weight", "BF16", (3 * vh, vh))
        add(p + ".attn.qkv.bias", "BF16", (3 * vh,))
        add(p + ".attn.q_norm.weight", "BF16", (head_dim,))
        add(p + ".attn.k_norm.weight", "BF16", (head_dim,))
        add(p + ".attn.proj.weight", "BF16", (vh, vh))
        add(p + ".attn.proj.bias", "BF16", (vh,))
        for proj, out_dim, in_dim in (
            ("gate_proj", vi, vh),
            ("up_proj", vi, vh),
            ("down_proj", vh, vi),
        ):
            add(f"{p}.mlp.{proj}.weight", "BF16", (out_dim, in_dim))
            add(f"{p}.mlp.{proj}.bias", "BF16", (out_dim,))
    return out


def pattern_for(name: str, dtype: str) -> bytes:
    if dtype == "F8_E4M3":
        return PAT_F8
    if dtype == "U8":
        return PAT_U8_SCALE
    if dtype == "F32":
        return PAT_F32_ZERO
    if dtype == "BF16":
        if name.endswith("bias"):
            return PAT_BF16_ZERO
        if (
            name.endswith("norm.weight")
            or name.endswith("layernorm.weight")
            or name.endswith("q_norm.weight")
            or name.endswith("k_norm.weight")
            or name.endswith("norm1.weight")
            or name.endswith("norm2.weight")
            or name.endswith("post_layernorm.weight")
        ):
            return PAT_BF16_ONE
        if name.startswith("loop_region_gate_1_"):
            return PAT_BF16_ZERO
        return PAT_BF16_SMALL
    raise ValueError(dtype)


def write_repeated(f, pattern: bytes, nbytes: int) -> None:
    if nbytes == 0:
        return
    chunk = pattern * max(1, (8 * 1024 * 1024) // len(pattern))
    remaining = nbytes
    while remaining:
        if remaining >= len(chunk):
            f.write(chunk)
            remaining -= len(chunk)
        else:
            f.write(chunk[:remaining])
            remaining = 0


def shard_tensors(tensors, target_bytes: int):
    """Greedy sequential sharding in sorted-name order."""
    shards = []
    current = []
    current_bytes = 0
    for name in sorted(tensors):
        dtype, shape = tensors[name]
        nbytes = tensor_nbytes(dtype, shape)
        if current and current_bytes + nbytes > target_bytes:
            shards.append(current)
            current = []
            current_bytes = 0
        current.append(name)
        current_bytes += nbytes
    if current:
        shards.append(current)
    return shards


def write_shard(path: Path, names, tensors, tier: str) -> int:
    header = {"__metadata__": {"format": "pt", "tier": tier}}
    offset = 0
    for name in names:
        dtype, shape = tensors[name]
        nbytes = tensor_nbytes(dtype, shape)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for name in names:
            dtype, shape = tensors[name]
            write_repeated(f, pattern_for(name, dtype), tensor_nbytes(dtype, shape))
    return offset


def generate_tier(tier: str, ref_cfg: dict, shard_bytes: int) -> dict:
    out_dir = ARTIFACTS / tier
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        if old.is_file() or old.is_symlink():
            old.unlink()
        elif old.is_dir():
            shutil.rmtree(old)

    cfg = build_config(ref_cfg, tier)
    tensors = expected_tensors(cfg)
    shards = shard_tensors(tensors, shard_bytes)

    weight_map = {}
    total_data = 0
    shard_info = []
    for idx, names in enumerate(shards, 1):
        filename = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
        data_bytes = write_shard(out_dir / filename, names, tensors, tier)
        total_data += data_bytes
        for name in names:
            weight_map[name] = filename
        shard_info.append(
            {
                "file": filename,
                "tensors": len(names),
                "data_bytes": data_bytes,
                "file_bytes": (out_dir / filename).stat().st_size,
            }
        )

    index = {"metadata": {"total_size": total_data}, "weight_map": weight_map}
    dump_json(out_dir / "model.safetensors.index.json", index)
    dump_json(out_dir / "config.json", cfg)
    for name in COPY_FILES:
        shutil.copyfile(REF_HF / name, out_dir / name)

    summary = {
        "tier": tier,
        "output_dir": str(out_dir),
        "tensors": len(tensors),
        "shards": len(shards),
        "data_bytes": total_data,
        "file_bytes": sum(s["file_bytes"] for s in shard_info),
        "text_config": {
            k: cfg["text_config"][k]
            for k in (
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "q_lora_rank",
                "kv_lora_rank",
                "qk_head_dim",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "num_hidden_layers",
                "first_k_dense_replace",
                "n_routed_experts",
                "num_experts_per_tok",
                "n_shared_experts",
                "moe_intermediate_size",
                "intermediate_size",
                "loop_prelude_layers",
                "loop_layers",
                "loop_coda_layers",
                "loop_cycles",
                "loop_swa_window",
                "num_nextn_predict_layers",
                "index_n_heads",
                "index_head_dim",
                "index_topk",
            )
        },
        "vision_config": {
            k: cfg["vision_config"][k]
            for k in (
                "depth",
                "hidden_size",
                "num_heads",
                "intermediate_size",
                "out_hidden_size",
                "projection_intermediate_size",
            )
        },
        "shard_files": shard_info,
    }
    dump_json(out_dir / "fake_tier.json", summary)
    return summary


def verify_against_reference(ref_cfg: dict) -> None:
    """Check the full-shape inventory against official index/header metadata."""
    index_path = REF_HF / "model.safetensors.index.json"
    headers_path = REF_HF / "shard_headers.json"
    if not index_path.exists() or not headers_path.exists():
        print("reference index/headers not present; skipping full inventory check")
        return
    official_names = set(load_json(index_path)["weight_map"])
    official = {}
    for hdr in load_json(headers_path).values():
        for name, meta in hdr.items():
            if name != "__metadata__":
                official[name] = (meta["dtype"], tuple(meta["shape"]))
    full = expected_tensors(ref_cfg)
    assert set(full) == official_names, (
        f"name mismatch: missing={len(official_names - set(full))} "
        f"extra={len(set(full) - official_names)}"
    )
    bad = [n for n in full if full[n] != official[n]]
    assert not bad, f"shape/dtype mismatch for {len(bad)} tensors: {bad[:5]}"
    print(f"full-shape inventory verified: {len(full)} tensors match official metadata")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tier",
        choices=["tiny", "kernel-smoke", "all"],
        default="all",
        help="which tier to generate (default: all)",
    )
    ap.add_argument(
        "--shard-bytes",
        type=int,
        default=512 * 1024 * 1024,
        help="target shard size in bytes (default: 512 MiB)",
    )
    ap.add_argument(
        "--verify-full-inventory",
        action="store_true",
        help="also verify the full-shape inventory against official metadata",
    )
    args = ap.parse_args()

    ref_cfg = load_json(REF_HF / "config.json")
    if args.verify_full_inventory:
        verify_against_reference(ref_cfg)

    tiers = ["tiny", "kernel-smoke"] if args.tier == "all" else [args.tier]
    summaries = [generate_tier(t, ref_cfg, args.shard_bytes) for t in tiers]
    for s in summaries:
        print(
            f"{s['tier']}: {s['tensors']} tensors, {s['shards']} shards, "
            f"{s['file_bytes'] / 1024**3:.3f} GiB -> {s['output_dir']}"
        )


if __name__ == "__main__":
    main()
