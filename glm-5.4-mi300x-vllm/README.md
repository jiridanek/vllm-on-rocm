# GLM-5.4 on 8x AMD Instinct MI300X (gfx942)

Recipe for serving the full **zai-org/GLM-5.4** 754B MXFP8 checkpoint with
vLLM on one 8x MI300X node, with a 262,144-token context window and
single-stream decode throughput above the GLM-5.3 deployment on the same
hardware.

> **Status:** working engineering recipe, not an upstream-supported AMD/vLLM
> configuration. It uses a derived image that rebuilds vLLM's C++ extensions
> for gfx942. Pin the image digest and review the patches before production
> use.

## Measured results

| Check | Result |
| --- | --- |
| GLM-5.3 deployed baseline decode | 81.46 tok/s |
| GLM-5.4 original native-patch baseline | 3.35 tok/s |
| GLM-5.4 optimized decode (C++ ops + skinny GEMM + MTP=5) | **105-109 tok/s** |
| 32,688-token needle retrieval | Passed in 8.66 s |
| 252,990-token needle retrieval (262,144 window) | Passed in 67.13 s |
| Weight load | 282 shards, 726.7 GiB |
| Weights + non-torch memory | ~97.6 GiB per GPU |
| KV cache | ~725K BF16 tokens |

See [benchmarks/README.md](./benchmarks/README.md) for methodology, raw JSON,
and caveats. The 200 tok/s single-stream target is not reached yet; the best
measured configuration is ~109 tok/s.

## What the derived image changes

The upstream `vllm/vllm-openai-rocm:glm54` image was built with
`PYTORCH_ROCM_ARCH=gfx950`; its vLLM C++ extensions lack gfx942 code objects.
The derived image:

1. Builds `_C_stable_libtorch`, `_moe_C_stable_libtorch`, and `_rocm_C`
   from vLLM `v0.32.0` with `PYTORCH_ROCM_ARCH=gfx942`.
2. Keeps the GLM-5.4 Python model code from the `glm54` image.
3. Applies only the model-specific patches that C++ cannot replace:
   - force AITER Triton sparse MLA on gfx942,
   - route the BF16 LoopLM prefix bank through Triton sparse MLA,
   - chunk `fused_q` into 1024-token launches (the gfx942 kernel faults at
     T>=2048 and requires zero storage offset).

This restores fused RMSNorm, SiLU, top-k, merge, custom all-reduce, and skinny
GEMM instead of the native-PyTorch workarounds used by the fallback patch
script.

## Files

| Path | Purpose |
| --- | --- |
| `docker/Dockerfile` | Multi-stage derived-image build |
| `docker/build.sh` | Build and push the derived image |
| `manifests/00-priority-class.yaml` | Cluster-scoped `gpu-high-priority` PriorityClass |
| `manifests/00-pvc.yaml` | 1 TiB RWO PVC for weights and caches |
| `manifests/00-jit-cache-pvc.yaml` | 20 GiB persistent Triton/AITER JIT cache |
| `manifests/01-download-job.yaml` | Downloads `zai-org/GLM-5.4` into the PVC |
| `manifests/02-deployment.yaml` | Optimized vLLM Deployment |
| `manifests/03-service.yaml` | ClusterIP Service on port 8000 |
| `manifests/04-route.yaml` | Edge Route with a 30-minute HAProxy timeout |
| `manifests/05-patch-configmap.yaml` | Legacy native-patch ConfigMap (fallback only) |
| `patches/apply_gfx942_patches.py` | Fallback native/AITER/Triton patch set |
| `patches/apply_gfx942_cpp_patches.py` | Minimal patches for the derived image |
| `patches/gfx942_common.py` | Shared `fused_q` chunk wrapper |
| `tests/bench_openai.py` | Streaming TTFT/decode/prefill benchmark |
| `tests/test_real.py` | Health, coding, tool-call, and 2.5K-token checks |
| `tests/test_long_context.py` | >32K-token needle retrieval |
| `tests/test_long_context_256k.py` | ~256K-token needle retrieval |
| `fake-model/` | Deterministic reduced-size checkpoint generator |
| `docs/gfx942-notes.md` | Root-cause and workaround notes |
| `benchmarks/` | Raw benchmark JSON and methodology |

## Prerequisites

- An OpenShift cluster with one node exposing 8 `amd.com/gpu` resources
  (MI300X / gfx942).
- A StorageClass that can provision a 1 TiB RWO volume and a 20 GiB RWO
  volume. The examples use `lvms-vg1`; change it in the PVC manifests.
- The `gpu-high-priority` PriorityClass, or apply
  `manifests/00-priority-class.yaml`.
- Network access to Hugging Face for the one-time weight download.
- A registry you can push the derived image to, plus `docker` or
  `podman`.
- `oc`, `python3`, and `curl` on your workstation.

Before applying, replace these example values:

| Value | Where |
| --- | --- |
| `glm-5-4` namespace | All manifests |
| `mi300x-node-2` node selector | `01-download-job.yaml`, `02-deployment.yaml` |
| `lvms-vg1` storage class | `00-pvc.yaml`, `00-jit-cache-pvc.yaml` |
| `quay.io/jdanek/vllm-glm54-gfx942:latest` image | `02-deployment.yaml`, `docker/build.sh` |
| `glm-5-4.apps.example.com` route host | `04-route.yaml` (or remove `host` for auto-assignment) |

## 1. Build the derived image

```bash
cd docker
./build.sh quay.io/jdanek/vllm-glm54-gfx942:latest
```

The build stage clones vLLM `v0.32.0`, compiles the C++ extensions for
`gfx942`, and copies them into the `glm54` image. The first build takes
about 10-20 minutes. For production, pin the resulting image by digest:

```bash
docker inspect --format='{{index .RepoDigests 0}}' \
  quay.io/jdanek/vllm-glm54-gfx942:latest
# Use the @sha256:... reference in manifests/02-deployment.yaml.
```

## 2. Create the namespace and API key

```bash
oc new-project glm-5-4
# Or: oc create namespace glm-5-4

# The key is generated locally and never stored in git.
oc -n glm-5-4 create secret generic glm-5-4-api-key \
  --from-literal=api-key="$(openssl rand -hex 32)"
```

## 3. Stage the weights and JIT cache

```bash
oc apply -f manifests/00-priority-class.yaml
oc apply -f manifests/00-pvc.yaml
oc apply -f manifests/00-jit-cache-pvc.yaml
oc wait --for=jsonpath='{.status.phase}'=Bound \
  pvc/glm-5-4-cache -n glm-5-4 --timeout=600s
oc wait --for=jsonpath='{.status.phase}'=Bound \
  pvc/glm-5-4-jit-cache -n glm-5-4 --timeout=600s

oc apply -f manifests/01-download-job.yaml
oc wait --for=condition=Complete job/glm-5-4-download \
  -n glm-5-4 --timeout=3600s
```

The download is about 726.7 GiB. The Job uses the public
`zai-org/GLM-5.4` repository; no Hugging Face token is required.

## 4. Deploy

```bash
oc apply -f manifests/02-deployment.yaml
oc apply -f manifests/03-service.yaml
oc apply -f manifests/04-route.yaml

oc rollout status deployment/glm-5-4 -n glm-5-4 --timeout=1800s
```

The first boot loads 282 shards and captures HIP graphs; allow about 15
minutes. The persistent JIT cache PVC avoids recompiling Triton/AITER kernels
on subsequent restarts. Do not clear it unless the image or AITER flags
change.

## 5. Verify

```bash
HOST=$(oc get route glm-5-4 -n glm-5-4 -o jsonpath='{.spec.host}')
API_KEY=$(oc get secret glm-5-4-api-key -n glm-5-4 \
  -o jsonpath='{.data.api-key}' | base64 -d)

curl -k "https://$HOST/health"
curl -k -H "Authorization: Bearer $API_KEY" "https://$HOST/v1/models"

# Port-forward avoids Route timeouts on long prompts.
oc -n glm-5-4 port-forward svc/glm-5-4 8000:8000 &
PF_PID=$!
trap 'kill $PF_PID' EXIT

VLLM_API_KEY="$API_KEY" python3 tests/test_real.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4
VLLM_API_KEY="$API_KEY" python3 tests/test_long_context.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4
VLLM_API_KEY="$API_KEY" python3 tests/test_long_context_256k.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4

VLLM_API_KEY="$API_KEY" python3 tests/bench_openai.py \
  --base-url http://127.0.0.1:8000/v1 --model zai-org/GLM-5.4 \
  --runs 3 --warmup 1 --max-tokens 256
```

Without an API key, `/v1/models` returns `401`; with the key it returns
`200`.

## Operational guardrails

- **Route timeout:** GLM-5.4 can emit long reasoning chains. The Route sets
  `haproxy.router.openshift.io/timeout: 30m`. For routine calls prefer
  `stream: true` or `reasoning_effort: "low"`.
- **Pin the image digest:** the derived image contains patched Python and
  rebuilt extensions. A moving tag can change behavior after a reschedule.
- **Persistent JIT cache:** keep the `glm-5-4-jit-cache` PVC across restarts;
  clear it only when the image or AITER flags change.
- **Recreate strategy:** the Deployment uses `Recreate` because it holds all
  8 GPUs and RWO volumes; a rolling update would deadlock.
- **Startup probe:** the 2-hour startup budget covers weight loading, kernel
  compilation, and HIP graph capture.

## Known limitations

- **Image-specific:** the derived image is based on the exact
  `vllm/vllm-openai-rocm:glm54` Python package. A different base image needs
  the patches revalidated.
- **BF16 KV only:** FP8 KV cache hits the gfx942 `e4m3fnuz` vs OCP
  `e4m3fn` mismatch in AITER's Triton sparse MLA classifier.
- **Eager compilation disabled:** `TORCH_COMPILE_DISABLE=1` with
  `FULL_DECODE_ONLY` HIP graphs. Inductor/PIECEWISE compilation is not
  validated.
- **MTP variance:** MTP=5 improves throughput but acceptance rate depends on
  output content; measured decode ranges from ~105 to ~109 tok/s.
- **Prefill:** the 4096-token budget is enabled by the chunked `fused_q`
  wrapper. A 252,990-token prompt takes ~67 s end-to-end.
- **No MTP correctness regression observed:** coding, tool-call, 32K, and
  256K tests pass, but speculative decoding is not validated for every
  sampling configuration.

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
