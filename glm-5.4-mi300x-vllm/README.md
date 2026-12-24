# GLM-5.4 on 8x AMD Instinct MI300X (gfx942)

Experimental recipe for serving the full **zai-org/GLM-5.4** 754B MXFP8
checkpoint with vLLM on one 8x MI300X node.

> **Status:** working engineering recipe, not an upstream-supported AMD/vLLM
> configuration. It depends on the exact `vllm/vllm-openai-rocm:glm54` image
> and a runtime patch set. Pin the image and review the patches before use.

## What this recipe produces

- 8-way tensor parallelism with RCCL collectives
- AITER Triton MXFP8 MoE (`aiter_triton_mxfp8_mxfp8`)
- BF16 KV cache (FP8 KV is not usable on gfx942 with this path)
- 32,768-token maximum context
- OpenAI-compatible chat, reasoning parser, and tool calling
- An OpenShift Route with API-key authentication

Validated on one 8x MI300X node:

| Check | Result |
| --- | --- |
| Weight load | 282 shards, 726.7 GiB |
| Weights + non-torch memory | ~97.6 GiB per GPU |
| KV cache | 725,215 tokens |
| Coding coherence | Passed (greedy Fibonacci) |
| Forced tool call | Passed (`get_weather`, parsed JSON arguments) |
| 2,547-token needle retrieval | Passed |
| 32,688-token needle retrieval | Passed |
| Route auth | `401` without key, `200` with key, `/health` `200` |

Baseline decode speed is only about **3 tokens/s** with eager mode and
512-token prefill chunks. This is a correctness recipe, not a performance
recipe.

## Files

| Path | Purpose |
| --- | --- |
| `manifests/00-priority-class.yaml` | Cluster-scoped `gpu-high-priority` PriorityClass |
| `manifests/00-pvc.yaml` | 1 TiB RWO PVC for weights and caches |
| `manifests/01-download-job.yaml` | Downloads `zai-org/GLM-5.4` into the PVC |
| `manifests/02-deployment.yaml` | vLLM Deployment, 8 GPUs, TP8, probes, API key |
| `manifests/03-service.yaml` | ClusterIP Service on port 8000 |
| `manifests/04-route.yaml` | Edge-terminated OpenShift Route |
| `manifests/05-patch-configmap.yaml` | ConfigMap containing the gfx942 patch script |
| `patches/apply_gfx942_patches.py` | Idempotent vLLM source patches |
| `tests/test_real.py` | Health, models, coding, tool-call, and 2.5K-token checks |
| `tests/test_long_context.py` | >32K-token needle retrieval check |
| `fake-model/` | Deterministic reduced-size checkpoint generator |
| `docs/gfx942-notes.md` | Root-cause and workaround notes |

## Prerequisites

- An OpenShift cluster with one node exposing 8 `amd.com/gpu` resources
  (MI300X / gfx942).
- A StorageClass that can provision a 1 TiB RWO volume. The example uses
  `lvms-vg1`; change it in `manifests/00-pvc.yaml`.
- The `gpu-high-priority` PriorityClass, or apply
  `manifests/00-priority-class.yaml`.
- Network access to Hugging Face for the one-time weight download.
- `oc`, `python3`, and `curl` on your workstation.

Before applying, replace these example values:

| Value | Where |
| --- | --- |
| `glm-5-4` namespace | All manifests |
| `mi300x-node-2` node selector | `01-download-job.yaml`, `02-deployment.yaml` |
| `lvms-vg1` storage class | `00-pvc.yaml` |
| `glm-5-4.apps.example.com` route host | `04-route.yaml` (or remove `host` for auto-assignment) |

## 1. Create the namespace and API key

```bash
oc new-project glm-5-4
# Or: oc create namespace glm-5-4

# The key is generated locally and never stored in git.
oc -n glm-5-4 create secret generic glm-5-4-api-key \
  --from-literal=api-key="$(openssl rand -hex 32)"
```

## 2. Stage the weights

```bash
oc apply -f manifests/00-priority-class.yaml
oc apply -f manifests/00-pvc.yaml
oc wait --for=jsonpath='{.status.phase}'=Bound \
  pvc/glm-5-4-cache -n glm-5-4 --timeout=600s

oc apply -f manifests/01-download-job.yaml
oc wait --for=condition=Complete job/glm-5-4-download \
  -n glm-5-4 --timeout=3600s
```

The download is about 726.7 GiB and takes roughly 10 minutes on a fast link.
The Job uses the public `zai-org/GLM-5.4` repository; no Hugging Face token is
required.

## 3. Deploy

```bash
oc apply -f manifests/05-patch-configmap.yaml
oc apply -f manifests/02-deployment.yaml
oc apply -f manifests/03-service.yaml
oc apply -f manifests/04-route.yaml

oc rollout status deployment/glm-5-4 -n glm-5-4 --timeout=1800s
```

The first boot loads 282 shards and takes about 15 minutes. The
`patch-vllm` init container copies the image's vLLM package into a writable
`emptyDir`, applies `apply_gfx942_patches.py`, and the main container mounts
the patched package. This works with non-root OpenShift SCCs and leaves the
image filesystem untouched.

## 4. Verify

```bash
# Health and model list through the Route.
HOST=$(oc get route glm-5-4 -n glm-5-4 -o jsonpath='{.spec.host}')
API_KEY=$(oc get secret glm-5-4-api-key -n glm-5-4 \
  -o jsonpath='{.data.api-key}' | base64 -d)

curl -k "https://$HOST/health"
curl -k -H "Authorization: Bearer $API_KEY" "https://$HOST/v1/models"

# Functional tests. Port-forward avoids Route timeouts on long prompts.
oc -n glm-5-4 port-forward svc/glm-5-4 8000:8000 &
PF_PID=$!
trap 'kill $PF_PID' EXIT

VLLM_API_KEY="$API_KEY" python3 tests/test_real.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4
VLLM_API_KEY="$API_KEY" python3 tests/test_long_context.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4
```

Without an API key, `/v1/models` returns `401`; with the key it returns
`200`.

## Why the patches are needed

The `glm54` image's vLLM C++ extensions (`_C_stable_libtorch.abi3.so`,
`_moe_C_stable_libtorch.abi3.so`, `_rocm_C.abi3.so`) were built without
compatible `gfx942:sramecc+:xnack-` code objects. Their kernel launches fail
with `hipErrorInvalidImage` / `hipErrorInvalidKernelFile` and leave the HIP
error armed, so the next PyTorch ATen op appears to fail. The patch script
routes the affected operations to native PyTorch, AITER, or Triton:

| Area | Workaround |
| --- | --- |
| IR RMSNorm / RoPE | Native PyTorch IR implementations |
| MoE SiLU | Native `F.silu(a) * b` with FP32 accumulation |
| MLA Q concat | Native `torch.cat` |
| DSA indexer top-k | AITER top-k decode/prefill |
| Sparse MLA | AITER Triton sparse MLA, including the LoopLM prefix bank |
| LoopLM bank merge | Triton `merge_attn_states` |
| Unquantized small-M GEMM | `VLLM_ROCM_USE_SKINNY_GEMM=0` |
| MoE | `--moe-backend=aiter_triton_mxfp8_mxfp8` |
| Legacy CustomOps | `--compilation-config '{"custom_ops":["none"]}'` |
| TP collectives | `--disable-custom-all-reduce` (RCCL) |
| `_fused_q_kernel` fault at T>=2048 | `--max-num-batched-tokens 512` |

## Known limitations

- **Image-specific:** the patches target the source layout in
  `vllm/vllm-openai-rocm:glm54`. The patch script fails fast if a target is
  missing, but a different image may need a different patch set.
- **BF16 KV only:** FP8 KV cache hits the gfx942 `e4m3fnuz` vs OCP
  `e4m3fn` mismatch in AITER's Triton sparse MLA classifier.
- **Eager mode:** `--enforce-eager` is used; CUDA graphs are not validated.
- **Prefill chunking:** 512-token chunks avoid a real `_fused_q_kernel`
  page fault at T>=2048, at the cost of prefill throughput.
- **No MTP validation:** the checkpoint's MTP head is present but speculative
  decoding is not exercised.
- **32K context:** validated with a 32,688-token prompt; longer contexts are
  not covered by this recipe.
- **Performance:** roughly 3 tokens/s decode in the tested configuration.

## Reduced-size fake checkpoints

`fake-model/` contains a deterministic generator for two synthetic tiers:
`tiny` (loader/tokenizer) and `kernel-smoke` (full-width MLA/MoE kernels,
5 physical layers, 8 experts). They are useful for iterating on loader and
kernel paths without downloading 726.7 GiB. They cannot validate model
quality, and their tool-call test only exercises parsing.

```bash
cd fake-model
python3 generate_fake.py --tier all --verify-full-inventory
python3 validate_fake.py all
```

The generator uses the public metadata under `reference/hf/`; it does not
download model weights. Generated `artifacts/` are gitignored.

## Security notes

- No API keys, kubeconfigs, or cluster credentials are stored in this repo.
- Create the API key Secret out-of-band as shown above.
- The Route uses edge TLS and the vLLM API key; `/health` remains
  unauthenticated for probes.
- The download Job and Deployment reference public images and the public
  `zai-org/GLM-5.4` model repository.
