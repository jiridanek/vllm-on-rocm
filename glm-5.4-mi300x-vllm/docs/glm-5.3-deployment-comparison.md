# GLM-5.4 vs GLM-5.3 deployment comparison and lessons for 5.4

**Observed live:** 2026-12-27 around 12:00 UTC on the sndgpuasw OpenShift
cluster. This was a read-only comparison; no Deployment, Service, Route or
Secret was changed. The 5.3 reference is
[glm-5.3-mi300x-vllm/README.md](../../glm-5.3-mi300x-vllm/README.md); the 5.4
recipe is [glm-5.4-mi300x-vllm/README.md](../README.md).

## Bottom line

- **They are adjacent, not redundant.** GLM-5.3-b runs on MI300X node 1 and
  GLM-5.4 runs on node 2. Each uses all 8 GPUs on its node; together they use
  all 16 GPUs in the cluster. The 5.3 llm-d pool has exactly one Ready backend
  (5.3-b); the other 5.3 replica is Pending for lack of 8 free GPUs.
- **5.4 is already the more defensive deployment for this host.** It has high
  GPU priority, a 61-minute startup budget, a 60-minute progress deadline,
  120-second teardown grace, an image pinned by digest, and no literal bearer
  token in a probe. Do not copy 5.3's much shorter rollout/probe limits, its
  low priority, its 256 GiB memory limit, or its credential handling.
- **Two 5.3-derived ideas are worth carrying forward:**
  1. **Declare CPU and memory requests for the 5.4 pod.** 5.3 is Burstable
     because it declares them; the 5.4 pod is currently **BestEffort** because
     its only requests/limits are for `amd.com/gpu`. Size new requests from
     5.4's measured footprint, not from 5.3's 256 GiB limit. Recorded in
     [todo/resource-requests-qos.md](../todo/resource-requests-qos.md), not
     applied.
  2. **A/B `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`.** 5.3 sets it; 5.4
     does not. The flag, the GLM-5.4 shared-expert module and the relevant
     vLLM code path are all present in the 5.4 image, so this is a real testable
     candidate rather than a blind port. Recorded in
     [todo/aiter-shared-expert-fusion.md](../todo/aiter-shared-expert-fusion.md),
     not applied.
- **Everything else is already aligned, not safe to copy, or low value.**
  Prefix caching is already active in 5.4 (metrics), Recreate + persistent
  caches are already used, and 5.3's `max-num-seqs: 16`, `max-model-len: -1`,
  short probes, and plaintext API key are not portable improvements.

## Side-by-side live deployment facts

| Area | GLM-5.3 (live) | GLM-5.4 (live) |
|---|---|---|
| Deployment mechanism | Helm chart `vllm` 0.31.0; releases `glm-5-3-b` (rev 1, serving) and `glm-5-3` (rev 8, pending twin) | Hand-maintained manifest, Deployment `glm-5-4` generation 29, revision 28 |
| Namespace | `rhaiis-midstream` | `jdanek` |
| Served model / max length | `zai-org/GLM-5.3` / **980,752** (config `max-model-len: -1`) | `zai-org/GLM-5.4-FP8` / **1,048,576** |
| vLLM runtime | `0.31.1.dev1+rhaiv.5.g2294493b7` | `0.34.1rc1.dev316+gd2bc78fe4` |
| Image reference | `quay.io/vllm/automation-vllm:rocm-40752177506`, `pullPolicy: Always`; running digest `sha256:9ba63aab...c37c06` | internal registry `image-registry.openshift-image-registry.svc:5000/jdanek/vllm-glm54-gfx942-src@sha256:95b8fe830852d10c18ab4fde762106f231a8ce04fc70857ff3d4f0c0d42c844f`, immutable digest |
| Replica count / state | `glm-5-3-b-vllm` 1/1 Ready; `glm-5-3-vllm` 0/1 Pending; pool has one Ready backend | `glm-5-4` 1/1 Ready; no standby, no pool |
| Pod start / restarts | 2026-12-23T21:44:15Z / 0 | 2026-12-27T02:29:01Z / 0 |
| Port | 8080 | 8000 |
| Routes | Direct host exposes `/v1`, `/tokenize`, `/detokenize`, `/metrics`; separate `glm-5-3-pool` host via EPP/Envoy | One catch-all Route `glm-5-4-jdanek.apps...`; certificate via `externalCertificate` |
| GPU | request 8, limit 8 | request 8, limit 8 |
| CPU / memory | requests `cpu: 10`, `memory: 256Gi`; limits `cpu: 32`, `memory: 256Gi` | **no CPU or memory requests or limits** |
| Pod QoS | `Burstable` | `BestEffort` |
| Priority | `low-priority` (-1,000,000) | `gpu-high-priority` (999,999) |
| Startup probe | `/health`, initial 180 s, period 1 s, failureThreshold 900 (**~18 min** max) | `/health`, initial 60 s, period 10 s, failureThreshold 360 (**~61 min** max) |
| Readiness probe | `/v1/models` every 60 s; literal bearer header in the Deployment | `/health` every 10 s; no literal credential |
| Liveness probe | `/health` every 60 s, failureThreshold 5 | none |
| Progress deadline / grace | 600 s / 30 s | 3600 s / 120 s |
| Route timeout | 30m on direct Routes; **300s** on the `glm-5-3-pool` Route | 3600s |
| Strategy | `Recreate` | `Recreate` |
| Batch / concurrency | `max-num-batched-tokens: 8192`, `max-num-seqs: 16` | `max-num-batched-tokens: 8192`, `max-num-seqs: 8` |
| GPU util / KV dtype | 0.9 / `fp8_e4m3` | 0.90 / `fp8_e4m3` |
| Speculation / parsers | MTP 5; `glm47` tool and reasoning parsers | MTP 5 (`use_local_argmax_reduction: false`); `glm47` tool and reasoning parsers |
| Prefix caching | explicitly enabled; lifetime metrics 94.5% hits | not set explicitly, but active: lifetime metrics 70.8% hits |
| Weight loading | `load-format: fastsafetensors` | `--safetensors-load-strategy prefetch` |
| Model / cache volumes | 800 Gi model PVC + 10 Gi cache PVC; `dshm` memory emptyDir with no sizeLimit | 1 TiB model PVC + 20 Gi JIT-cache PVC; `dshm` 16 Gi (the 1M manifest uses `glm-5-4-fp8-cache` and `glm-5-4-jit-cache`) |
| Extra 5.4 capabilities | none here | 1M context, 1024 GiB host KV-offload tier, vision/image and video limits, Rust frontend, tuned cudagraphs |
| Shared runtime choices | TP8, AITER linear and MoE backends, FP8 KV, MTP=5, `gpu-memory-utilization 0.9`, batch 8192, `glm47` parsers | same broad choices, tuned for the new model/image |

The 5.4 pod also has a known config difference that is not a 5.3 lesson: its
manifest uses `VLLM_USE_RUST_FRONTEND=1`, a 1M window and CPU-tier KV
offload. Those features are why the 5.4 footprint is fundamentally larger
than 5.3's and why 5.3 resource numbers cannot be copied unchanged.

## Candidate 1: CPU/memory requests (the QoS gap exposed by 5.3)

**What the live objects show**

- 5.3-b declares requests and limits in both CPU and memory, so it is
  `Burstable`. At capture, `oc adm top` reported only **193m CPU** and
  **42,189 MiB** for the 5.3-b pod. Its 256 GiB memory limit is about 6x that
  working set; the 10 CPU request also covers its modest use.
- 5.4 declares only `amd.com/gpu` requests/limits. Kubernetes classifies a
  pod with no CPU/memory requests as **BestEffort**, regardless of its GPU
  reservation. At the same capture, `oc adm top` reported **23.8 CPU cores**
  and **1,138,077 MiB (~1.085 TiB)** working set for the live 5.4 pod; its
  cgroup `memory.current` was ~1.76 TiB including reclaimable page cache.
  Its 1024 GiB KV-offload tier is why the recipe deliberately has no memory
  limit.
- Node 2 has ~1.92 TiB allocatable memory and only ~68 GiB of requests at
  capture, so a properly sized CPU/memory request would fit. A memory limit
  would not: 5.3's 256 GiB value is far below 5.4's working set and would cause
  OOM kills.

**Assessment**

Adopt the *principle* from 5.3 (declare CPU/memory requests and keep the pod
out of BestEffort), not its values. Requests do not cap usage; they let the
scheduler and kubelet priority logic account for the pod. A concrete starting
proposal for the next 5.4 rollout is `requests.cpu: "24"` and
`requests.memory: "1200Gi"`, keeping GPU request/limit at 8 and omitting
CPU/memory limits. Re-measure after any 5.4 image or KV/offload change.

This was not applied. See [todo/resource-requests-qos.md](../todo/resource-requests-qos.md)
for the proposed patch and verification.

## Candidate 2: AITER shared-expert fusion

**What 5.3 does:** its Helm `envs` set
`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`.

**What 5.4 does:** the live 5.4 container has that variable **unset**; the
vLLM default is `False`. The 5.4 image nonetheless contains the full code
path:

- `vllm/envs.py` and `vllm/_aiter_ops.py` define/read
  `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS`;
- `vllm/models/glm_loop/amd/model.py` builds `DeepseekV2MoE` modules, which
  call `resolve_layer_fused_shared_expert`;
- the GLM-5.4 text config has `n_routed_experts: 256`,
  `n_shared_experts: 1`, `num_experts_per_tok: 8`;
- 5.4 already runs `--moe-backend aiter` and `--compilation-config` with
  `custom_ops: ["all"]`, which are prerequisites for the fused path;
- the FP8 block-quantized compatibility branch in
  `is_shared_expert_quant_fse_compatible` supports block-quantized FP8 if
  routed/shared layers are ignored consistently.

**Assessment**

This is a plausible decode-path improvement that only 5.3 has enabled,
not a portability requirement. It is **not validated** for GLM-5.4: the
compatibility helper can still skip fusion for a layer, the result may be
neutral or worse, and it changes kernel selection. Treat it as a single-knob
A/B, read the boot log for the explicit skip warning, and compare quality as
well as speed. Because it is read at module import time it needs a restart,
and the usual KFD boot-risk applies. See
[todo/aiter-shared-expert-fusion.md](../todo/aiter-shared-expert-fusion.md).

## What to keep from 5.4, not copy from 5.3

| 5.3 setting or practice | Why not for 5.4 |
|---|---|
| 600 s progress deadline; ~18 min startup probe; 5 min liveness | 5.4's recorded KFD boot stalls were 20m55s and 34m47s before recovery. These limits would kill/fail a valid 5.4 boot. Keep the 61 min startup budget and 60 min progress deadline; do not add a liveness probe without a recovery design. |
| 30 s termination grace | 5.4 sets 120 s because tear-down of 1 TiB pinned host memory across 8 ranks can exceed 30 s. |
| 30m direct / 300s pool route timeout | 5.4 already uses 3600s for long reasoning chains; 5.3's pool Route is even tighter (5 min). |
| `low-priority` | 5.4 uses `gpu-high-priority` (999999) and should stay protected from preemption. |
| `memory: 256Gi` limit | 5.4's measured working set is already ~1.085 TiB; the recipe intentionally omits a limit for the 1 TiB host tier. Only add separate, sized requests. |
| Literal `Authorization` header in the readiness probe and API key in a ConfigMap | Credential leak in a Deployment/ConfigMap. 5.4 uses a Secret-backed env variable. Better still, the 5.4 README says vLLM reads `VLLM_API_KEY` directly; dropping `--api-key $(VLLM_API_KEY)` from the argv on the next rollout would avoid exposing the key in process arguments. This is a hygiene note, not a 5.3 port. |
| Mutable `:tag` with `imagePullPolicy: Always` | 5.4 is already pinned by image digest from the internal registry. Keep digest pinning; the 5.3 image tag is mutable. |
| Readiness `/v1/models` with auth | It only proves the API model list is served; it is not engine-generation readiness. Neither it nor `/health` should be treated as proof that EngineCore can generate. |
| `max-num-seqs: 16` | 5.4's capture sizes only cover 8 sequences x 6 MTP positions = 48; raising the cap without extending cudagraph captures silently falls back to eager. This is already a separate P2 experiment ([max-num-seqs-16.md](../todo/max-num-seqs-16.md)), not a value to copy. |
| `max-model-len: -1` and its 980,752 report | 5.4 intentionally sets 1,048,576 for 1M support and KV sizing. Do not replace it with auto/-1. |
| `load-format: fastsafetensors` | 5.4's prefetch loader already cut weight load from ~22 min to 141 s; 5.4's README already lists fastsafetensors as an optional next experiment. Restart risk outweighs the untested gain right now. |
| `OMP_NUM_THREADS=4` and 5.3's older cache env paths | The 5.4 workload measured 23.8 CPU cores; there is no evidence that 4 OpenMP threads would help, and the image/paths differ. A CPU-contention experiment would need its own measurement. |
| Explicit `enable-prefix-caching: true` | 5.4 already has prefix caching active by default: at capture `vllm:prefix_cache_hits_total` was 91,708,352 / 129,515,575 queries (70.8%) on a long-lived pod. No config change needed. |
| Helm chart / two-replica pool | The 5.3 chart archive is not vendored and the second replica is Pending; the pool has one Ready backend. There is no spare 8-GPU node for HA; 5.4's second-replica/P-D idea already sits in [second-replica-pd.md](../todo/second-replica-pd.md). Helm is not an immediate improvement over 5.4's explicit manifests. |

## Live 5.4 recipe drift found during the comparison

These are not 5.3 lessons, but they matter before reusing the 5.4 recipe
elsewhere:

- The live 5.4 objects live in namespace `jdanek` and use Secret
  `thinkingcap-api-key`. The checked-in `02-deployment-1m-fp8-vision.yaml`
  also names `jdanek`, but the README's step 2 creates
  `glm-5-4-api-key` in namespace `glm-5-4`. `glm-5-4` namespace and that
  Secret name do not exist live.
- Service/Route/Certificate manifests still use namespace `glm-5-4` and
  the placeholder host `glm-5-4.apps.example.com`, while the live Route is
  in `jdanek` with host `glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com`
  and `externalCertificate: glm-5-4-cert-secret`.

A clean reproduction requires reconciling these placeholders and the Secret
name; the current running deployment does not read the README's Secret. This
task did not modify the 5.4 manifests or live objects.

## Method and limits

- Live state was read directly with `oc get` on Deployments, pods, ConfigMaps,
  Routes and `/v1/models`, plus `oc adm top` once around 12:00 UTC. The
  5.4 pod had 6 requests running during the metric sample while 5.3-b was
  mostly idle, so the CPU/memory numbers are footprint indicators, not a
  like-for-like throughput comparison.
- Prefix-cache ratios are lifetime counters since each pod started (5.3-b
  2026-12-23, 5.4 2026-12-27). They show caching is active, not a performance
  ranking.
- 5.3 runtime version came from `vllm.__version__` inside the pod; the chart
  `v0.31.0` label is not the runtime version. 5.4's version matches its
  README.
- Endpoint checks: `/v1/models` returned 401 without a key and 200 with a
  key on both direct and pooled 5.3 endpoints; in-pod `/health` was 200 for
  both models. The direct 5.3 host returns 503 for `/health` at the edge
  because only four path-prefixed Routes exist, not because the pod is sick.
- No benchmark was run for this comparison. The existing 5.3 baseline is
  81.46 tok/s decode in
  [benchmarks/glm-5.3-baseline.json](../benchmarks/glm-5.3-baseline.json);
  the 5.4 numbers are in [../README.md](../README.md#measured-results).
