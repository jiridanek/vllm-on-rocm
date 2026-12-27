# GLM-5.3 on 8x AMD Instinct MI300X — deployed reference

This directory documents the team's existing GLM-5.3 deployment in
`rhaiis-midstream` on the sndgpuasw cluster. It is a **deployed reference,
not a turnkey recipe**: the model server is managed by an out-of-tree Helm
chart, and the files under [manifests/](manifests/README.md) are sanitized
snapshots of the live objects.

- **Observed:** 2026-12-27 around 12:00 UTC. No cluster objects were changed.
- **Comparison and lessons for 5.4:**
  [glm-5.3-deployment-comparison.md](../glm-5.4-mi300x-vllm/docs/glm-5.3-deployment-comparison.md)
- **Sanitized snapshots and provenance:**
  [manifests/README.md](manifests/README.md)

## Live state at a glance

| Item | State on 2026-12-27 |
|---|---|
| Namespace | `rhaiis-midstream` (shared team namespace) |
| Active model server | `glm-5-3-b-vllm`, 1/1 Ready, pod `glm-5-3-b-vllm-cb6445f9-k95ls` on `sndgpuasw-mi300x-1` |
| Pod uptime | started 2026-12-23T21:44:15Z; 0 restarts at capture |
| Second replica | `glm-5-3-vllm`, 0/1; pod Pending because no node has 8 free GPUs |
| Helm releases | `glm-5-3-b` (chart `vllm` 0.31.0, revision 1) and `glm-5-3` (revision 8) |
| Served model | `zai-org/GLM-5.3`; `/v1/models` reports `max_model_len: 980752` |
| Runtime | vLLM `0.31.1.dev1+rhaiv.5.g2294493b7` (chart label says v0.31.0) |
| Image | `quay.io/vllm/automation-vllm:rocm-40752177506`, `imagePullPolicy: Always` |
| Running image digest | `quay.io/vllm/automation-vllm@sha256:9ba63aab23d345ed32a8fc2a9f59a7432332d92a9044721181e2ecddd2c37c06` |
| Service | `glm-5-3-b-vllm-svc`, ClusterIP, port **8080** |
| Direct routes | `glm-5-3-b.apps.sndgpuasw.cat.mvbp-cloud.com`: `/v1`, `/tokenize`, `/detokenize`, `/metrics` |
| Pool endpoint | `https://glm-5-3-pool.apps.sndgpuasw.cat.mvbp-cloud.com/v1` through EPP + Envoy |
| Pool backends | one Ready backend (`glm-5-3-b-vllm`); pending `glm-5-3-vllm` is not a candidate |
| Priority | `low-priority` (class value -1,000,000) |
| QoS class | `Burstable` |

The cluster has two MI300X nodes with 8 GPUs each. `glm-5-3-b-vllm` consumes
all 8 GPUs on node 1; the live GLM-5.4 pod consumes all 8 on node 2. That is
why the second GLM-5.3 replica stays Pending: the cluster is out of GPUs, not
short of a ready model.

## Topology

```text
Direct path
  client -> https://glm-5-3-b.../{v1,tokenize,detokenize,metrics}
         -> Service glm-5-3-b-vllm-svc:8080
         -> pod glm-5-3-b-vllm on sndgpuasw-mi300x-1

Pooled path
  client -> https://glm-5-3-pool... -> Route glm-5-3-pool -> Service glm-5-3-epp:8081
         -> Envoy (same pod) -> EPP gRPC :9002 -> InferencePool glm-5-3
         -> pods labelled llm-d.ai/pool=glm-5-3-pool that are Ready: only glm-5-3-b-vllm
```

The direct host has only four path-prefixed Routes, so an external request to
`https://glm-5-3-b.../health` gets a router 503 because no Route matches; the
in-pod `http://127.0.0.1:8080/health` returns 200. The pooled hostname has a
catch-all Route and does not have that routing restriction.

## How it is deployed

### Helm releases and chart

Both model-server Deployments come from the same Helm chart, `vllm` chart
version `0.31.0` (appVersion `v0.31.0`):

- `glm-5-3-b` — revision 1, status `deployed`, deployed 2026-12-09T19:49:34Z.
  This is the serving replica. Its Deployment was created at 19:49:35Z.
- `glm-5-3` — revision 8, status `deployed`, last deployed
  2026-11-16T16:39:12Z. This is the older twin; its Deployment is revision 6
  and its single pod is Pending.

The decoded `glm-5-3-b` release secret is
`sh.helm.release.v1.glm-5-3-b.v1` in `rhaiis-midstream`. Helm tracks the
usual `app.kubernetes.io/managed-by: Helm` labels and
`meta.helm.sh/release-name` / `release-namespace` annotations.

The chart metadata in the release has **no home or source URL**, and the
chart archive is not vendored in this repository. The release secret is
therefore the only source for the full chart inputs captured here. The chart's rendered
manifest includes the ConfigMap, two PVCs, Service, Deployment, four Routes,
a Certificate/Issuer, RBAC, a ServiceMonitor and a Secret; do not treat the
individual snapshot files as a complete install bundle.

The chart supplies three init containers before the vLLM container starts:

1. `set-cache-permissions` — recursive `chmod 775` / `chown` on the persistent cache;
2. `set-modelcache-permissions` — same for `/modelcache`;
3. `download-model` — `hf download --max-workers=32 zai-org/GLM-5.3` into the model PVC.

The main container runs `vllm serve zai-org/GLM-5.3 --config /config/config.yml`.
The ConfigMap `glm-5-3-b-vllm-config-configmap` holds the serving settings
below in `data["config.yml"]`; it is not passed as CLI flags.

### Serving configuration from the live ConfigMap

| Setting | Value |
|---|---|
| Served model / context | `zai-org/GLM-5.3`; `max-model-len: -1`, reported as **980752** by `/v1/models` |
| Parallelism / port | `tensor-parallel-size: 8`, `port: 8080` |
| KV / memory | `gpu-memory-utilization: 0.9`, `kv-cache-dtype: fp8_e4m3` |
| Batch / concurrency | `max-num-batched-tokens: 8192`, `max-num-seqs: 16` |
| Speculation | `speculative-config: {"method":"mtp","num_speculative_tokens":5}` |
| Parsers / tools | `tool-call-parser: glm47`, `reasoning-parser: glm47`, `enable-auto-tool-choice: true` |
| Caching | `enable-prefix-caching: true`; lifetime metric ratio at capture: 2,371,232 hits / 2,508,813 queries (94.5%) |
| Loading | `load-format: fastsafetensors`, `trust-remote-code: true`, `tokenizer-mode: auto` |
| Kernels | `linear-backend: aiter`, `moe-backend: aiter` |

The Helm values add these container environment variables:
`OMP_NUM_THREADS=4`, `TVM_FFI_CACHE_DIR=/tmp/tvm`,
`VLLM_ROCM_USE_AITER=1` and
`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`. The chart also injects
`HF_HOME=/modelcache` and cache paths for Outlines, Numba, Triton, vLLM,
AITER and FlashInfer under `/home/vllm/persistent-cache`.

Storage mounted by the serving pod:

- `glm-5-3-b-fp8-pvc` — 800 Gi model cache, mounted at `/modelcache`
  (Helm value `modelCache.claimName`, `size: 800Gi`, StorageClass `lvms-vg1`);
- `glm-5-3-b-vllm-cache-pvc` — 10 Gi persistent JIT/compile cache, mounted at
  `/home/vllm/persistent-cache`;
- `glm-5-3-b-vllm-config-configmap` — mounted at `/config`;
- `dshm` — an `emptyDir` with `medium: Memory` and **no sizeLimit**,
  mounted at `/dev/shm`.

### Resources, probes, rollout and routing

| Knob | Live value |
|---|---|
| Requests | `cpu: 10`, `memory: 256Gi`, `amd.com/gpu: 8` |
| Limits | `cpu: 32`, `memory: 256Gi`, `amd.com/gpu: 8` |
| Priority class | `low-priority` (-1,000,000) |
| Strategy | `Recreate`; `progressDeadlineSeconds: 600` (10 min) |
| Termination grace | 30 s (default; not set) |
| Startup probe | `GET /health` on 8080; `initialDelaySeconds: 180`, `periodSeconds: 1`, `failureThreshold: 900` (~18 min maximum) |
| Readiness probe | `GET /v1/models` on 8080; `periodSeconds: 60`, `timeoutSeconds: 1`, `failureThreshold: 5`; literal `Authorization: bearer ...` header in the Deployment |
| Liveness probe | `GET /health` on 8080; `periodSeconds: 60`, `timeoutSeconds: 1`, `failureThreshold: 5` |
| Route timeout | `haproxy.router.openshift.io/timeout: 30m` on all four direct Routes |
| TLS | edge termination with `externalCertificate: glm-5-3-b-vllm-cert-secret`; plain `curl` worked without `-k` |
| Service selector | `app.kubernetes.io/instance: glm-5-3-b`, `app.kubernetes.io/name: vllm` (port 8080, targetPort 8080) |

The older `glm-5-3-vllm` Deployment has the same pod spec apart from names
(`glm-5-3-*` ConfigMap/PVCs instead of `glm-5-3-b-*`) and **no node
selector**. It remains Pending with this scheduler message: `0/8 nodes are
available: ... 5 Insufficient amd.com/gpu ... 2 No preemption victims found`.

### Pooled endpoint add-on

The pool is an out-of-band add-on, separate from both Helm releases:

- `Deployment glm-5-3-epp` (1/1) contains Envoy
  `docker.io/envoyproxy/envoy:distroless-v1.33.2`, started with
  `--concurrency 2`, and EPP
  `ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0`.
- `InferencePool glm-5-3` (group `inference.networking.k8s.io`, v1) selects
  `matchLabels: {llm-d.ai/pool: glm-5-3-pool}`, targets port 8080, and points
  `endpointPickerRef` at Service `glm-5-3-epp` port 9002 with
  `failureMode: FailOpen`.
- `Route glm-5-3-pool` sends the pooled hostname to service
  `glm-5-3-epp` port `http` (Envoy's 8081 listener). Its
  `haproxy.router.openshift.io/timeout` annotation is **300s**, versus 30m on
  the four direct Routes; long generations through the pool can hit that
  5-minute router timeout.
- `CronJob glm-pool-labeler` runs every minute and labels pods whose
  `app.kubernetes.io/instance` is `glm-5-3` or `glm-5-3-b` with
  `llm-d.ai/pool=glm-5-3-pool`. It labels Pod objects directly; the shared
  label is not in either Deployment template, so it is not persisted across
  pod replacement until the CronJob next runs. The manifests and longer
  rationale live in the operator working tree at `OpenShiftAI/deploy/llm-d`
  (outside this git repository).

Because only `glm-5-3-b-vllm` is Ready, the pooled endpoint currently has
**one healthy backend**. It is not a redundant/HA endpoint. A pending pod also
carries the pool label, but the endpoint picker only considers Ready endpoints.

## Verification performed (2026-12-27)

Using the live API key (not reproduced here), the status codes were:

| Check | Direct `glm-5-3-b...` | Pool `glm-5-3-pool...` |
|---|---|---|
| `GET /v1/models` without key | 401 | 401 |
| `GET /v1/models` with key | 200 | 200 |
| In-pod `GET http://127.0.0.1:8080/health` | 200 | n/a |

`curl` without `-k` succeeded against both hostnames. For the direct host,
`GET /health` at the edge returned 503 because no Route matches `/health`;
do not read that as model failure.

```bash
# Do not commit a real key. Supply it from your approved secret store.
export GLM53_API_KEY='<from secret store>'
curl -sS -o /dev/null -w '%{http_code} ' https://glm-5-3-b.apps.sndgpuasw.cat.mvbp-cloud.com/v1/models
# expected: 401
curl -sS -o /dev/null -w '%{http_code} ' -H "Authorization: Bearer $GLM53_API_KEY" \
  https://glm-5-3-b.apps.sndgpuasw.cat.mvbp-cloud.com/v1/models
# expected: 200
oc -n rhaiis-midstream get pods -l llm-d.ai/pool=glm-5-3-pool -o wide
oc -n rhaiis-midstream get inferencepool glm-5-3 -o yaml
```

The 5.4 benchmark record has a 5.3 baseline of **81.46 tok/s decode**
(50-token prompt, 256-token completion, 3 runs):
[glm-5.3-baseline.json](../glm-5.4-mi300x-vllm/benchmarks/glm-5.3-baseline.json).

## Credentials and caveats (do not copy these practices)

- **The literal API key is in several places.** Helm values `vllmApiKey` and
  `vllmConfig.api-key` are plaintext in the release secret; the chart writes
  `api-key` into the plaintext ConfigMap and injects the same literal bearer
  token into the readiness-probe `httpHeaders`. The snapshots here replace
  both with `REPLACE_WITH_GLM53_API_KEY` / `<REDACTED_BEARER_TOKEN>`. A
  reusable deployment should use a Kubernetes Secret and should not put a
  bearer token in a probe header. Rotating the key means changing both the
  ConfigMap and the Deployment probe.
- **Mutable image tag.** The live image is pulled by tag with
  `imagePullPolicy: Always`. The digest above is what this pod actually ran;
  pin the digest to make restarts reproducible. The chart's `v0.31.0` label
  is not the full runtime version (`vllm.__version__` is
  `0.31.1.dev1+rhaiv.5.g2294493b7`).
- **Short rollout/probe windows.** 10-minute progress deadline, 30-second
  termination grace and an ~18-minute startup budget are not safe for
  GLM-5.4's observed 20-35 minute KFD boot stalls; they suit this 5.3 chart
  as deployed, not the 5.4 deployment.
- **Low priority and no spare capacity.** `glm-5-3-vllm` uses
  `low-priority` and has no node selector. It cannot preempt the high-priority
  5.4 pod on node 2, and node 1 is full. To add a second 5.3 backend, free 8
  GPUs on one node or add capacity; do not assume the pool is HA.
- **Chart not in the repository.** Values and sanitized live objects are
  recorded here for auditability; reproducing the release requires the
  `vllm` 0.31.0 chart archive from its owner, which was not available in the
  cluster release metadata.

## Files

| Path | Meaning |
|---|---|
| [manifests/README.md](manifests/README.md) | Provenance and redaction notes |
| [manifests/helm-values.glm-5-3-b.redacted.yaml](manifests/helm-values.glm-5-3-b.redacted.yaml) | Sanitized user values decoded from Helm release `glm-5-3-b` |
| [manifests/configmap.glm-5-3-b.redacted.yaml](manifests/configmap.glm-5-3-b.redacted.yaml) | Sanitized live ConfigMap with the inline `config.yml` |
| [manifests/deployment.glm-5-3-b.redacted.yaml](manifests/deployment.glm-5-3-b.redacted.yaml) | Sanitized live Deployment B snapshot |
| [manifests/service.glm-5-3-b.yaml](manifests/service.glm-5-3-b.yaml) | Live Service snapshot |
| [manifests/routes.glm-5-3-b.yaml](manifests/routes.glm-5-3-b.yaml) | Four live direct Route snapshots |
| [../glm-5.4-mi300x-vllm/docs/glm-5.3-deployment-comparison.md](../glm-5.4-mi300x-vllm/docs/glm-5.3-deployment-comparison.md) | Side-by-side comparison and 5.4 lessons assessment |
| [fragmentation-2026-12-27.md](fragmentation-2026-12-27.md) | Node1 memory-fragmentation and load check: only 4.5-4.6% of MemFree in >= 2 MiB with active failed compaction while GLM-5.3 was idle; includes load comparison with GLM-5.4 |
| [../glm-5.4-mi300x-vllm/docs/node1-direct-reclaim-2026-12-27.md](../glm-5.4-mi300x-vllm/docs/node1-direct-reclaim-2026-12-27.md) | Root cause: `rhoai-catalog-dev` `grpc_health_probe` execs caused 87.5% of direct compactions; Insights extractor bursts secondary; not GLM-5.3 |
