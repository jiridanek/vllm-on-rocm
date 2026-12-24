#!/usr/bin/env python3
"""Validate generated GLM-5.4 fake checkpoints.

Checks config invariants, the exact tensor inventory (names/shapes/dtypes),
safetensors shard structure, index completeness and tokenizer/chat-template
files.  Exits non-zero on the first failed tier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from generate_fake import (  # noqa: E402
    ARTIFACTS,
    COPY_FILES,
    DTYPE_SIZE,
    REF_HF,
    build_config,
    expected_tensors,
    load_json,
    tensor_nbytes,
    unquantized_modules,
)

REQUIRED_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]

PRESERVED_TEXT_KEYS = [
    "vocab_size",
    "kv_lora_rank",
    "qk_head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "loop_cycles",
    "loop_swa_window",
    "num_nextn_predict_layers",
    "first_k_dense_replace",
    "n_shared_experts",
    "n_group",
    "topk_group",
    "norm_topk_prob",
    "routed_scaling_factor",
    "scoring_func",
    "topk_method",
    "moe_router_dtype",
    "hidden_act",
    "rms_norm_eps",
    "max_position_embeddings",
    "rope_parameters",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_config(cfg: dict, ref: dict, tier: str, errors: list[str]) -> None:
    t = cfg["text_config"]
    rt = ref["text_config"]
    if cfg.get("model_type") != ref.get("model_type"):
        errors.append("model_type changed")
    if cfg.get("architectures") != ref.get("architectures"):
        errors.append("architectures changed")
    for key in PRESERVED_TEXT_KEYS:
        if t.get(key) != rt.get(key):
            errors.append(f"text_config.{key}: {t.get(key)!r} != reference {rt.get(key)!r}")

    n = t["num_hidden_layers"]
    if t["loop_prelude_layers"] + t["loop_layers"] + t["loop_coda_layers"] != n:
        errors.append("loop prelude/layers/coda do not sum to num_hidden_layers")
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        if len(t[key]) != n:
            errors.append(f"{key} length {len(t[key])} != num_hidden_layers {n}")
    if t["mlp_layer_types"].count("dense") != t["first_k_dense_replace"]:
        errors.append("mlp_layer_types dense count != first_k_dense_replace")
    if t["indexer_types"][0] != "full":
        errors.append("indexer_types must start with a full indexer")
    if any(x not in ("full", "shared") for x in t["indexer_types"]):
        errors.append("indexer_types contains an unknown value")
    if t["n_routed_experts"] < t["num_experts_per_tok"]:
        errors.append("n_routed_experts < num_experts_per_tok")
    if t["n_routed_experts"] % max(t.get("n_group", 1), 1):
        errors.append("n_routed_experts not divisible by n_group")

    q = cfg.get("quantization_config", {})
    rq = ref["quantization_config"]
    for key in ("quant_method", "fmt", "scale_fmt", "weight_block_size", "activation_scheme"):
        if q.get(key) != rq.get(key):
            errors.append(f"quantization_config.{key} changed")
    if q.get("weight_block_size") != [1, 32]:
        errors.append("MXFP8 block is not [1, 32]")
    if q.get("scale_fmt") != "ue8m0":
        errors.append("scale_fmt is not ue8m0")
    mods = q.get("modules_to_not_convert", [])
    if len(mods) != len(set(mods)):
        errors.append("modules_to_not_convert has duplicates")
    if set(mods) != set(unquantized_modules(cfg)):
        errors.append("modules_to_not_convert does not match the generated module inventory")

    v = cfg["vision_config"]
    if v["out_hidden_size"] != t["hidden_size"]:
        errors.append("vision out_hidden_size != text hidden_size")
    if v["hidden_size"] % v["num_heads"]:
        errors.append("vision hidden_size not divisible by num_heads")

    if tier == "kernel-smoke":
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_head_dim",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "intermediate_size",
            "moe_intermediate_size",
        ):
            if t[key] != rt[key]:
                errors.append(f"kernel-smoke must preserve text_config.{key}")
        if t["n_routed_experts"] > rt["n_routed_experts"]:
            errors.append("kernel-smoke expert count increased")
    elif tier == "tiny":
        if t["hidden_size"] >= rt["hidden_size"]:
            errors.append("tiny did not reduce hidden_size")
        if t["n_routed_experts"] >= rt["n_routed_experts"]:
            errors.append("tiny did not reduce expert count")


def check_safetensors(path: Path, expected_names: set[str], tensors, errors: list[str]):
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            errors.append(f"{path.name}: truncated header length")
            return 0
        header_len = struct.unpack("<Q", head)[0]
        if header_len > 128 * 1024 * 1024:
            errors.append(f"{path.name}: absurd header length {header_len}")
            return 0
        raw = f.read(header_len)
        if len(raw) != header_len:
            errors.append(f"{path.name}: truncated header")
            return 0
        try:
            header = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: invalid header JSON: {exc}")
            return 0
        names = set(header) - {"__metadata__"}
        if names != expected_names:
            errors.append(
                f"{path.name}: tensor set mismatch "
                f"missing={len(expected_names - names)} extra={len(names - expected_names)}"
            )
        offset = 0
        data_bytes = 0
        for name in sorted(names):
            meta = header[name]
            if name not in tensors:
                continue
            dtype, shape = tensors[name]
            if meta.get("dtype") != dtype:
                errors.append(f"{path.name}:{name}: dtype {meta.get('dtype')} != {dtype}")
            if tuple(meta.get("shape", ())) != tuple(shape):
                errors.append(f"{path.name}:{name}: shape {meta.get('shape')} != {list(shape)}")
            nbytes = tensor_nbytes(dtype, shape)
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or offsets[0] != offset
                or offsets[1] - offsets[0] != nbytes
            ):
                errors.append(f"{path.name}:{name}: bad data_offsets {offsets}")
            offset += nbytes
            data_bytes += nbytes
        if size != 8 + header_len + data_bytes:
            errors.append(
                f"{path.name}: file size {size} != header {8 + header_len} + data {data_bytes}"
            )
        if data_bytes > 4 * 1024**3:
            errors.append(f"{path.name}: shard data exceeds 4 GiB")
        return data_bytes


def validate_tier(tier: str, ref: dict, verbose: bool = True) -> dict:
    out_dir = ARTIFACTS / tier
    errors: list[str] = []
    if not out_dir.is_dir():
        return {"tier": tier, "ok": False, "errors": [f"missing directory {out_dir}"]}

    for name in REQUIRED_FILES:
        if not (out_dir / name).is_file():
            errors.append(f"missing {name}")
    if errors:
        return {"tier": tier, "ok": False, "errors": errors}

    cfg = load_json(out_dir / "config.json")
    check_config(cfg, ref, tier, errors)
    tensors = expected_tensors(cfg)
    index = load_json(out_dir / "model.safetensors.index.json")
    weight_map = index.get("weight_map", {})
    if set(weight_map) != set(tensors):
        errors.append(
            f"index tensor set mismatch: missing={len(set(tensors) - set(weight_map))} "
            f"extra={len(set(weight_map) - set(tensors))}"
        )

    by_shard: dict[str, set[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, set()).add(name)

    total_data = 0
    total_file = 0
    for shard, names in sorted(by_shard.items()):
        path = out_dir / shard
        if not path.is_file():
            errors.append(f"missing shard {shard}")
            continue
        total_file += path.stat().st_size
        total_data += check_safetensors(path, names, tensors, errors)

    expected_total = sum(tensor_nbytes(dt, shape) for dt, shape in tensors.values())
    if index.get("metadata", {}).get("total_size") != expected_total:
        errors.append("index metadata.total_size does not equal expected tensor bytes")
    if total_data != expected_total:
        errors.append(f"shard data bytes {total_data} != expected {expected_total}")

    for name in COPY_FILES:
        src = REF_HF / name
        dst = out_dir / name
        if not dst.is_file():
            errors.append(f"missing copied file {name}")
        elif sha256(src) != sha256(dst):
            errors.append(f"{name} differs from reference")

    summary = {
        "tier": tier,
        "ok": not errors,
        "tensors": len(tensors),
        "shards": len(by_shard),
        "data_bytes": total_data,
        "file_bytes": total_file,
        "errors": errors,
    }
    if verbose:
        status = "OK" if not errors else "FAIL"
        print(
            f"[{status}] {tier}: {len(tensors)} tensors, {len(by_shard)} shards, "
            f"{total_file / 1024**3:.3f} GiB"
        )
        for err in errors:
            print(f"  - {err}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "tier",
        nargs="?",
        default="all",
        choices=["tiny", "kernel-smoke", "all"],
        help="tier to validate (default: all)",
    )
    ap.add_argument("--json", action="store_true", help="print machine-readable summary")
    args = ap.parse_args()

    ref = load_json(REF_HF / "config.json")
    tiers = ["tiny", "kernel-smoke"] if args.tier == "all" else [args.tier]
    results = [validate_tier(t, ref) for t in tiers]
    if args.json:
        print(json.dumps(results, indent=2))
    if not all(r["ok"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
