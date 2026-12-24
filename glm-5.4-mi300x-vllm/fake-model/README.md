# GLM-5.4 reduced-size fake checkpoints

This directory contains a deterministic generator for GLM-5.4 (`glm_loop`)
checkpoints with synthetic values.  It never downloads model weights.  The
only network metadata used during authoring was the public safetensors index
and shard headers (tensor names/shapes/dtypes); those are cached under
`reference/hf/` and are not weights.

## Files

| File | Purpose |
| --- | --- |
| `generate_fake.py` | Builds both tiers, their configs, shards and indexes. |
| `validate_fake.py` | Validates config invariants, tensor names/shapes/dtypes, shard structure, index completeness and copied tokenizer files. |
| `test_fake.py` | Client smoke test: `/health`, `/v1/models`, chat completion, forced tool-call parse. |
| `test-manifest.yaml` | 1-GPU pod + service for `kernel-smoke` (authoring session does **not** apply it). |
| `artifacts/tiny/` | Loader/parser/tokenizer/chat-template tier. |
| `artifacts/kernel-smoke/` | AITER MLA/MoE kernel tier. |
| `reference/hf/model.safetensors.index.json`, `shard_headers.json` | Public metadata used to verify the full-shape tensor inventory. |

## Tiers

| | tiny | kernel-smoke |
| --- | --- | --- |
| Size on disk | 206,906,356 B (0.193 GiB) | 6,979,645,884 B (6.500 GiB) |
| Tensors / shards | 216 / 1 | 341 / 10 |
| Physical layers | 4 (2 prelude + 1 loop + 1 coda) | 5 (3 prelude + 1 loop + 1 coda) |
| Loop cycles | 2 | 2 |
| Hidden size / heads | 256 / 16 | 6144 / 64 (full) |
| MLA ranks / head dims | q_lora 512, kv_lora 512, qk 256 (192+64), v 256 | q_lora 2048, kv_lora 512, qk 256 (192+64), v 256 (full) |
| Dense / MoE intermediate | 256 / 128 | 12288 / 2048 (full) |
| Routed experts / top-k | 4 / 2 | 8 / 8 |
| Indexer heads / dim / top-k | 32 / 128 / 2048 (full) | 32 / 128 / 2048 (full) |
| Vision | 1 block, hidden 64, out 256 | 1 block, hidden 1024, out 6144 |
| MTP layer | yes (index 4) | yes (index 5) |

Both tiers keep `first_k_dense_replace=3`, `loop_swa_window=128`,
`num_nextn_predict_layers=1`, `n_shared_experts=1`, the full-shape indexer
pattern (prefix of the official `indexer_types`, with the first loop layer
forced to a full indexer), MXFP8 `[1,32]` weights with
ue8m0 scales, the official tensor names (including `weight_scale_inv` and
`loop_region_gate_1_{0,1}`), tokenizer, chat template and generation config.

### What each tier can validate

* **tiny** can validate: config parsing/validation, loop metadata, tokenizer and
  chat-template rendering, safetensors index/shard loading, weight-name mapping,
  MTP layer discovery, and a minimal end-to-end serve/chat/tool-call path.
  It is **not** representative for kernel selection, memory sizing, throughput,
  long-context/loop KV behavior, or output quality.
* **kernel-smoke** can validate: full-width MLA projections and latent dims,
  AITER MLA sparse attention, AITER MXFP8 MoE with top-8 routing and a shared
  expert, full indexer projections, MTP, and 1-GPU serving.  It is **not** a
  full-model test: only 5 of 78 physical layers and 8 of 256 experts are
  present, the vision tower is reduced to one block, and no accuracy,
  long-context (1M), multi-GPU TP/EP/DP, or performance claim can be made.

Neither tier can validate model quality: all values are deterministic synthetic
patterns, so generated text is meaningless.  The tool-call test forces a
function with `tool_choice` so it tests parsing, not model intent.

## Dimension decisions

The upstream vLLM source does not contain the GLM-5.4
`GlmLoopForConditionalGeneration` implementation (the recipe states GLM-5.4
ships only in the `glm54` images/plugin).  The closest in-tree references are
`GlmMoeDsaForCausalLM` (MLA + DSA indexer + MoE + MTP) and the GLM-5.x
loaders.  The generator therefore derives the inventory from the official
config and verifies it against the published index and shard headers: the
full-shape inventory matches all **118,980** official tensors exactly
(names, shapes and dtypes).

Reduced dimensions were chosen from the loader/kernel constraints:

* MLA kernels consume `kv_lora_rank`, `qk_nope_head_dim`,
  `qk_rope_head_dim`, `v_head_dim` and the indexer dims, so those stay fixed
  in both tiers.
* AITER MLA accepts head counts up to 128 and pads to a multiple of 16, so
  `tiny` uses 16 heads.  Hidden size and projection widths only need to be
  MXFP8-block aligned (multiple of 32), so `tiny` reduces them.
* `kernel-smoke` keeps hidden size, head count, MLA ranks, head dims,
  `intermediate_size` and `moe_intermediate_size` at their full values.
* Routed experts can be reduced: routing requires
  `num_experts_per_tok <= n_routed_experts` and
  `n_routed_experts % n_group == 0` (`n_group=1`), and the AITER MXFP8 MoE
  path has no fixed expert-count requirement.  `kernel-smoke` uses 8 experts
  with top-8 routing; `tiny` uses 4 experts with top-2.
* `first_k_dense_replace=3` is kept, so at least one sparse layer and the MTP
  layer are present in both tiers.

## Exact commands

Run from this directory (no cluster access, no weight downloads):

```bash
# Regenerate both tiers and verify the full-shape inventory against metadata.
python3 generate_fake.py --tier all --verify-full-inventory

# Validate configs, tensors, shards, indexes and tokenizer copies.
python3 validate_fake.py all

# On a GPU host, apply the gfx942 patches once, then serve kernel-smoke:
python3 ../patches/apply_gfx942_patches.py
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_USE_SKINNY_GEMM=0 \
VLLM_USE_RUST_FRONTEND=0 HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 \
  vllm serve artifacts/kernel-smoke \
  --served-model-name glm-5.4-fake \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.90 \
  --language-model-only \
  --enforce-eager \
  --compilation-config '{"custom_ops":["none"]}' \
  --moe-backend aiter_triton_mxfp8_mxfp8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47

# In another shell on that host:
python3 test_fake.py --base-url http://127.0.0.1:8000 --model glm-5.4-fake
```

The generated checkpoints are for loader/kernel iteration only. They are
synthetic and cannot validate model quality. The tool-call test forces a
function with `tool_choice`, so it exercises parsing rather than model intent.
