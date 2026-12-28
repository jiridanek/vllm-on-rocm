# GLM-5.4 on 8x AMD Instinct MI300X (gfx942)

Recipe for serving the full **zai-org/GLM-5.4-FP8** Block-128 FP8 checkpoint
(705 GiB) with vLLM on one 8x MI300X node, with a validated 262,144-token
context window (1,048,576 with the experimental FP8 KV configuration) and
single-stream decode throughput above the GLM-5.3 deployment on the same
hardware.

> **Status:** working engineering recipe, not an upstream-supported AMD/vLLM
> configuration. It uses a derived image that rebuilds vLLM's C++ extensions
> for gfx942. Pin the image digest and review the patches before production
> use.

**vLLM version: pinned to a vendor dev snapshot, not a release.** The base
image `vllm/vllm-openai-rocm:glm54` ships `0.34.1rc1.dev316+gd2bc78fe4`
(from the vendor branch `Inferact/vllm-internal`). **No released vLLM
supports GLM-5.4 yet** - v0.36.0 (2026-12-25) and main have no
`vllm/models/glm_loop/`, model PRs
[#77220](https://github.com/vllm-project/vllm/pull/77220) and
[#77252](https://github.com/vllm-project/vllm/pull/77252) are still open,
and the official recipe requires vLLM >= 0.37.0 (nightly wheel). Do not
rebase to a release tag expecting GLM-5.4 to load; see
[docs/vllm-rs-vendor-audit.md](./docs/vllm-rs-vendor-audit.md) for provenance.

## Measured results

| Check | Result |
| --- | --- |
| GLM-5.3 deployed baseline decode | 81.46 tok/s |
| GLM-5.4 MXFP8 original native-patch baseline | 3.35 tok/s |
| GLM-5.4 MXFP8 optimized decode (C++ ops + skinny GEMM + MTP=5) | 105-109 tok/s |
| GLM-5.4-FP8 TP8 decode, 32K window | **134.94 tok/s** |
| GLM-5.4-FP8 TP8 decode, 262K window, sustained 256-token output | **119.41 tok/s** |
| GLM-5.4-FP8 DP8+EP8 decode (not recommended) | 63.70 tok/s |
| 32,688-token needle retrieval (FP8 TP8) | Passed in 8.19 s |
| 252,990-token needle retrieval (FP8 TP8, 262,144 window) | Passed at 10%, 50%, and 90% needle positions (54.5-54.6 s) |
| 252,990-token needle retrieval (FP8 KV, 262,144 window) | Passed in 50.9 s |
| 1,021,735-token needle retrieval (FP8 KV, 1,048,576 window) | Passed in 380.7 s |
| 252,998-token sustained decode (FP8 KV, 262K window) | 118.12 tok/s |
| 1,021,743-token sustained decode (FP8 KV, 1M window) | 88.01 tok/s (MTP=5) |
| Weight load | 282 shards, 726.7 GiB |
| Weights + non-torch memory | ~97.6 GiB per GPU |
| KV cache | ~725K BF16 tokens |
| Vision-enabled KV pool (1M FP8, image:10 profiling) | 1,490,927 tokens (1.42x of 1M) |
| 8-way concurrent sustained decode (vision manifest, MTP=5) | 328.8 tok/s aggregate |
| 252,990-token needle retrieval (vision manifest, 10/50/90%) | Passed in 49.5-59.7 s |
| 409,867-token prompt re-sent after pool eviction (1 TiB CPU tier) | **3.4 s** warm vs 97-253 s cold |

See [benchmarks/README.md](./benchmarks/README.md) for methodology, raw JSON,
and caveats. The 200 tok/s single-stream target is not reached yet; the best
measured configuration is ~135 tok/s with a 32K window and ~120 tok/s with the
full 262K window.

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
| `manifests/01-download-job.yaml` | Downloads `zai-org/GLM-5.4-FP8` into the PVC |
| `manifests/02-deployment.yaml` | Optimized vLLM Deployment |
| `manifests/03-service.yaml` | ClusterIP Service on port 8000 |
| `manifests/04-route.yaml` | Edge Route with a 1-hour (3600 s) HAProxy timeout |
| `manifests/06-tls-letsencrypt.yaml` | cert-manager ACME Issuer, Certificate and router Secret RBAC for a trusted Let's Encrypt Route certificate |
| `manifests/07-monitoring.yaml` | ServiceMonitor + PrometheusRule: scrape-down, target-missing, process-restarted, queue-backlog alerts |
| `manifests/05-patch-configmap.yaml` | Legacy native-patch ConfigMap (fallback only) |
| `patches/apply_gfx942_patches.py` | Fallback native/AITER/Triton patch set |
| `patches/apply_gfx942_cpp_patches.py` | Minimal patches for the derived image |
| `patches/gfx942_common.py` | Shared `fused_q` chunk wrapper |
| `tests/bench_openai.py` | Streaming TTFT/decode/prefill benchmark |
| `tests/prefill_interference.py` | Legacy paired prefill probe; its full-stream tok/s is tail-biased (see `prefill_overlap_probe.py`) |
| `tests/prefill_overlap_probe.py` | In-overlap decode probe: long decode first, prefill after 20 SSE chunks, per-chunk gaps + metrics-window tok/s |
| `tests/host_tier_probe.py` | Read-only /metrics sampler for the host prefix-tier miss (delta rates + JSONL) |
| `tests/admission_probe.py` | 24-way concurrent admission probe (200 vs fast 503 with a request cap) |
| `tests/test_real.py` | Health, coding, tool-call, and 2.5K-token checks |
| `tests/test_long_context.py` | >32K-token needle retrieval |
| `tests/test_long_context_256k.py` | ~256K-token needle retrieval |
| `fake-model/` | Deterministic reduced-size checkpoint generator |
| `docs/gfx942-notes.md` | Root-cause and workaround notes |
| `docs/dp8-ep8-nuance-2026-12-28.md` | DP8+EP8 single-stream penalty vs the high-concurrency long-context crossover (AMD gfx942 data) |
| `docs/vllm-rs-vendor-audit.md` | vllm-rs vendor-binary supply-chain audit: the multimodal gates, PR #77220, from-source rebuild recipe |
| `docs/load-review-2026-12-26.md` | 84-min load and log review: anomalies, latency histograms, cache/offload numbers, recommendations |
| `docs/stall-research-2026-12-26.md` | Slack/Jira/upstream evidence for the stall candidates, reconciled with the forensics; live measurements |
| `docs/lessons-from-qwen-3.8.md` | Qwen3.8 notes reviewed against GLM-5.4: the gaps found (estimator-off risk, alerting, warmup nonces, cache isolation) |
| `docs/fragmentation-2026-12-26.md` | Memory-fragmentation measurements for the KFD wedge: buddyinfo, THP/shmem policy, page tables, IOMMU |
| `docs/fragmentation-2026-12-27.md` | Re-check after 3h20m serving: order-10 free blocks down 6.4 GiB (98.5% -> 95.4% of MemFree in >= 2 MiB), still healthy; compaction 0 |
| `docs/fragmentation-2026-12-27-12z.md` | Third check after P1 rollouts (gen29, 9h51m): order-10 down another 12.8 GiB to 32,032-32,036 blocks; 91.8-91.9% of MemFree in >= 2 MiB, compaction/THP fallback still 0; watch |
| `docs/fragmentation-2026-12-27-1454z.md` | Both nodes at 14:54-14:58Z plus load estimates: node2 30,920-30,933 order-10 / 89.2-89.3% in >= 2 MiB, compaction 0; node1 (GLM-5.3) 463 order-10 / 4.5-4.6% with active failing compaction but no KFD delta; GLM-5.3 idle, 5.4 much busier |
| `docs/node1-direct-reclaim-2026-12-27.md` | ftrace root cause: 28/32 direct compactions (87.5%) in 30 s were from `rhoai-catalog-dev` `grpc_health_probe` execs; Insights extractor `crictl`/fingerprints are a secondary burst source; not GLM-5.3 |
| `docs/restart-teardown-hypothesis-2026-12-27.md` | Carbon's restart-teardown hypothesis: 1 TiB 4 KiB shmem backing may make GPU relinquish/reacquire slow; preconditions confirmed, boundary evidence partial, shmem-THP test planned |
| `docs/prefill-interference-2026-12-26.md` | Prefill-vs-decode starvation: the 28-min cold-prefix storm plus a controlled probe (4.5x whole-stream drop; in-overlap rate not recovered) |
| `docs/load-scaling-evaluation-2026-12-26.md` | Evaluation of the vLLM-vs-llm-d load write-up: what holds, the corrections, and the unmeasured projections |
| `docs/glm-5.3-deployment-comparison.md` | Live comparison with 5.3: two 5.4 follow-up candidates (resource requests, shared-expert fusion) and the 5.3 practices not to copy |
| `todo/README.md` | Ranked mitigation backlog: one markdown per untested experiment |
| `experiments/p1/README.md` | P1 experiment runbook: arm manifests, DSH patch, probe scripts, the live queue alert |
| `experiments/p1/RESULTS-2026-12-27.md` | P1 applied 2026-12-27: boot wedges, arm A/B measurements, image cap 10, DSH preset cap |
| `docs/canonical-manifest-2026-12-27.md` | Canonical gen30 manifest candidate: P1 flags preserved, interim 2048/adaptive prefill marked, max-queued-reqs 16 validated, Burstable requests, API key env-only; server dry-run passes |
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
| `quay.io/jdanek/vllm-glm54-gfx942@sha256:8bf5dc75...` image | `02-deployment.yaml` (pinned digest), `docker/build.sh` |
| `glm-5-4.apps.example.com` route host | `04-route.yaml` (or remove `host` for auto-assignment) |

## 1. Build the derived image

```bash
cd docker
./build.sh quay.io/jdanek/vllm-glm54-gfx942:latest
```

The build stage checks out vLLM commit
`5df63a7203cdb9328d824a27b682e77c7b9928be` (v0.32.0), compiles the C++
extensions for `gfx942`, and copies them into the `glm54` image. The base
image is pinned by digest and the download Job pins the Hugging Face model
revision. The first build takes about 10-20 minutes. For production, pin the
resulting image by digest:

```bash
docker inspect --format='{{index .RepoDigests 0}}' \
  quay.io/jdanek/vllm-glm54-gfx942:latest
# Use the @sha256:... reference in manifests/02-deployment.yaml.
```

## 2. Create the namespace and API key

```bash
oc new-project glm-5-4
# Or: oc create namespace glm-5-4

# The key is generated locally and never stored in git. vLLM reads the
# VLLM_API_KEY environment variable directly; no --api-key argument is needed.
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

The download is about 705 GiB. The Job uses the public
`zai-org/GLM-5.4-FP8` repository; no Hugging Face token is required.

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

curl -k "https://$HOST/health"   # drop -k after the Let's Encrypt TLS setup
curl -k -H "Authorization: Bearer $API_KEY" "https://$HOST/v1/models"

# Port-forward avoids Route timeouts on long prompts.
oc -n glm-5-4 port-forward svc/glm-5-4 8000:8000 &
PF_PID=$!
trap 'kill $PF_PID' EXIT

VLLM_API_KEY="$API_KEY" python3 tests/test_real.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4-FP8
VLLM_API_KEY="$API_KEY" python3 tests/test_long_context.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4-FP8
VLLM_API_KEY="$API_KEY" python3 tests/test_long_context_256k.py \
  --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.4-FP8

VLLM_API_KEY="$API_KEY" python3 tests/bench_openai.py \
  --base-url http://127.0.0.1:8000/v1 --model zai-org/GLM-5.4-FP8 \
  --runs 3 --warmup 1 --max-tokens 256
```

Without an API key, `/v1/models` returns `401`; with the key it returns
`200`.

## Trusted TLS: Let's Encrypt via cert-manager

The Route's default certificate is the cluster router's self-signed CA: `curl`
needs `-k` and Node/Python clients fail with `SELF_SIGNED_CERT_IN_CHAIN`
unless they are handed the router CA out of band. cert-manager issues a
publicly trusted Let's Encrypt certificate over ACME HTTP-01 and the Route
can reference the resulting Secret (`spec.tls.externalCertificate`) instead
of inline PEM.

```bash
# Edit the namespace, host, and email placeholders in the manifest first.
oc apply -f manifests/06-tls-letsencrypt.yaml
oc -n glm-5-4 wait certificate/glm-5-4-crt \
  --for=condition=Ready --timeout=300s
oc -n glm-5-4 patch route glm-5-4 --type=merge -p \
  '{"spec":{"tls":{"externalCertificate":{"name":"glm-5-4-cert-secret"}}}}'
```

The manifest holds four objects:

- an ACME `Issuer` (Let's Encrypt production; the HTTP-01 solver runs on the
  `openshift-default` ingress class, its temporary route answering
  `/.well-known/acme-challenge/<token>` on the same host);
- a `Certificate` for the Route host with `secretName: glm-5-4-cert-secret`;
- a `Role` and `RoleBinding` letting only the router service account
  (`openshift-ingress/router`) read that one Secret. OpenShift rejects the
  `externalCertificate` field without it: "router serviceaccount does not
  have permission to get this secret".

`spec.tls.externalCertificate` requires the `RouteExternalCertificate`
feature gate (Tech Preview; enabled on this cluster, where the GLM-5.3
routes use the same field).

Verify with no `-k`:

```bash
curl -sS -o /dev/null -w '%{http_code}\n' "https://$HOST/health"
echo | openssl s_client -connect "$HOST:443" -servername "$HOST" 2>/dev/null \
  | openssl x509 -noout -issuer -dates
# issuer=... O=Let's Encrypt ...; notAfter 90 days out
```

cert-manager renews the Secret; because the Route references the Secret
rather than inline PEM, no re-patch is needed after a renewal. On this
cluster `glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com` serves
`issuer=Let's Encrypt` and Node's default trust store accepts it.

Without Let's Encrypt, give clients the router CA instead
(`NODE_EXTRA_CA_CERTS=<router-ca.pem>` for Node, `--cacert` for curl), or
keep `curl -k` for manual checks.

## Operational guardrails

- **Route timeout:** GLM-5.4 can emit long reasoning chains. The Route sets
  `haproxy.router.openshift.io/timeout: 3600s`. For routine calls prefer
  `stream: true` or `reasoning_effort: "low"`.
- **Host memory guardrail:** the 1024 GiB tier commits ~1 TiB of host memory
  (8 x 134.7 GiB worker RSS). Do not combine it with `limits.memory: 1Ti`
  (the 256K manifests set that limit - the workers would be OOMKilled at
  boot); the vision manifest sets no memory limit. 1024 GiB is the practical
  ceiling on the 2 TiB node: ~1.08 TiB worker RSS leaves ~850 GiB for the
  705 GiB weight page cache; 1536 GiB would evict it.
- **Teardown grace:** the vision deployment sets
  `terminationGracePeriodSeconds: 120` - unregistering 1 TiB of pinned host
  memory across 8 ranks on a Recreate rollout can exceed the 30 s default.
- **Pin the image digest:** the derived image contains patched Python and
  rebuilt extensions. A moving tag can change behavior after a reschedule.
- **Pull from the cluster's internal registry:** `quay.io` is not reachable
  from this cluster (pulls of the pinned digest fail with `ErrImagePull`);
  reference the internal-registry mirror of the same digest instead, as
  `02-deployment-1m-fp8-vision.yaml` does.
- **Persistent JIT cache:** keep the `glm-5-4-jit-cache` PVC across restarts;
  clear it only when the image or AITER flags change.
- **Recreate strategy:** the Deployment uses `Recreate` because it holds all
  8 GPUs and RWO volumes; a rolling update would deadlock.
- **Startup probe:** the 61-minute startup budget covers weight loading,
  kernel compilation, and HIP graph capture.
- **Queueing under concurrent clients:** at `--max-num-seqs 8` the engine
  holds 8 streams; requests beyond that wait, and DSH/pi-ai's 300 s stream
  idle timeout can fire while a request is still queued (observed under
  heavy multi-session load: 8 running, 9-14 waiting, aggregate ~450 tok/s,
  five client aborts - distinct from a stall, where generation is zero).
  If you routinely run more than 8 concurrent agents, cap client
  concurrency or raise the client idle timeout. Raising
  `--max-num-seqs` to 16 also requires extending `cudagraph_capture_sizes`:
  8 seqs x 6 MTP positions = 48 is the current graph ceiling, so larger
  batches would silently fall back to eager decode.

## Boot stalls: KFD workqueue wedge

Sometimes the first GPU device open of a fresh pod wedges in the kernel:
the pod prints the startup banner, then goes silent (no EngineCore init,
`/health` never comes up) for minutes to indefinitely. The kernel stack
(captured live 2026-12-26) is:

    openat("/dev/kfd") -> kfd_open -> kfd_create_process -> __flush_workqueue

`kfd_create_process` flushes a workqueue that still holds teardown work
from the PREVIOUS pod (dmesg shows `amdgpu: Freeing queue vital buffer ...
queue evicted` at teardown time); the flush waits behind a work item that
never completes. This is the true nature of the earlier "7-minute
tp:0->ep:0 silent gap" - it was never RCCL. It can strike after graceful
teardowns too (a 120 s grace did not avoid it), and its length varies - and
appears to creep upward across episodes (unverified):

| boot | episode |
| --- | --- |
| ccw2g (after a SIGKILLed pod) | tp:0->ep:0 gap ~6m51s |
| zpd7g | 16+ min, no recovery -> node reboot (cure) |
| n8j6w (first boot after the reboot) | ~17m22s, self-recovered |
| thr97 (next rollout) | 22m39s (20:41:46->21:04:25Z), then tp:0->ep:0 in 0.5 s |
| 7799cdd7d-8b9gh (P1 arm A, 2026-12-27) | 20m55s (01:58:41->02:19:36Z); Ready 02:21:01Z |
| 65bf6c89fb-zjx86 (P1 arm B, 2026-12-27) | **34m47s** (02:29:13->03:04:00Z); Ready 03:08:23Z |

Budget rung 1 (wait) at 25+ minutes before escalating. The startupProbe
budget (~61 min = initialDelay 60 s + failureThreshold 360 x 10 s) gives
ample headroom. The arm B boot on 2026-12-27 took 34m47s and self-resolved,
so 25 min is not a hard ceiling: before escalating, check that
`kfd_process_wq` workers are still turning over and MemFree has been
released, then keep waiting (see `experiments/p1/RESULTS-2026-12-27.md`).
Do not bounce the pod.

Diagnosis playbook (all read-only, in the pod unless noted):

- `cat /proc/<pid>/wchan` - expect `__flush_workqueue`;
  `/proc/<pid>/syscall` - expect `openat`; `/proc/<pid>/io` -
  `read_bytes: 0` proves it is NOT disk I/O.
- `dd if=/proc/<pid>/mem bs=1 skip=$((<path-arg-from-syscall>)` reveals
  the path being opened: `/dev/kfd`.
- Node side (`oc debug node/...`): find the host pid via `ps`, read
  `/proc/<pid>/stack` for the kernel stack; `dmesg` shows the hung-task
  detector re-reporting the same task every `hung_task_timeout` (~122 s)
  with the KFD frames.
- Confirming signals: KFD registry empty
  (`/sys/class/kfd/kfd/topology/nodes/0/procids`), node disks idle
  (`iostat`), exactly one D-state task on the whole node.

Escalation ladder (validated 2026-12-26):

1. **Wait up to ~25 min** - every episode so far has self-resolved (7-23 min).
   Do NOT bounce the pod: SIGKILL cannot cancel kernel workqueue work already
   in flight; a restart just queues more teardown behind the same lock and
   resets the boot clock.
2. **GPU reset from the node** - per-card FLR
   (`for c in /sys/class/drm/card*/device; do echo 1 > $c/reset; done`)
   executed cleanly on all 8 MI300X and did **not** release the wedge:
   the stuck work survives function-level reset. Negative result -
   do not spend long here.
3. **Node reboot** - reliable, the only observed cure. After reboot the
   pod boots clean (fresh KFD state) on the ~4-5 min fast path (63 s warm
   weight load + ~2 min CPU-tier allocation + capture), not the gap.

Before escalating, check whether KFD is draining (read-only): sample
`/proc/meminfo` (`MemFree`, `PageTables`, `Unevictable`) and
`/sys/class/drm/card0/device/mem_info_vram_used` twice, 15 s apart, plus
`ps -eLo pid,tid,stat,pcpu,wchan:36,comm` for D-state threads. Moving
counters -> the drain is in progress; keep waiting. Flat for 60 s with the
threads in `D` at 0% CPU -> likely a true KFD deadlock -> node reboot.

**Free-memory fragmentation is not supported by the steady-state checks.**
Repeated 1 TiB prefault + 705 GiB weight-load cycles were suspected to
fragment 2 MiB hugepages into 4 KiB pages. At 22:42Z the buddy allocator was healthy (36,954
order-10 blocks = 144.4 GiB, 98.5% of the 146.8 GiB MemFree; compact_* counters
0) - but `transparent_hugepage/shmem_enabled` is `[never]`, so the KV-offload
shmem tier is 4 KiB-backed from the start (`ShmemHugePages` 0; PageTables
2.33 GB matches ~271M x 8 B PTEs; 288 MB VmPTE per worker). The 4 KiB walk cost
is policy, not fragmentation. `iommu=pt` is absent from the cmdline, but
`/sys/kernel/iommu_groups` is empty and the GPU has no `iommu_group` link - no
DMA-remapping domain is active either. Measurements:
`docs/fragmentation-2026-12-26.md`.

Re-checked 2026-12-27 01:47-01:50Z after 3h20m of serving (same pod): the
order-10 pool is 35,300-35,326 blocks (137.9-138.0 GiB) and 95.3-95.4% of
MemFree is still in blocks >= 2 MiB (was 98.5%) - a 6.4 GiB drift into
sub-2 MiB free, but `compact_*` counters are still 0 and `thp_fault_fallback`
is still 0. Not fragmented at that instant: `docs/fragmentation-2026-12-27.md`.

A third check at 12:20-12:21Z, after the P1 rollouts and 9h51m on generation
29, found order-10 **32,032-32,036 blocks (125.1 GiB)** and **91.8-91.9% of
MemFree** in blocks >= 2 MiB; sub-2 MiB free grew to 11.0-11.2 GiB. `compact_*`
and `thp_fault_fallback` remain 0, MemAvailable is ~856 GiB, so there is still
no allocation-failure pressure, but the high-order share keeps falling
(98.5% -> 95.4% -> 91.9%) and should be watched. Full numbers:
`docs/fragmentation-2026-12-27-12z.md`.

A fourth check at 14:54-14:58Z (both models idle at the instant) found
node2 order-10 **30,920-30,933 blocks** and **89.2-89.3% of MemFree** in
blocks >= 2 MiB (121.15-121.21 GiB), with AnonHugePages 33.12 GiB and
compaction/THP fallback still 0. GLM-5.3's node1 was far more fragmented:
only **463 order-10 blocks**, **3.11-3.12 GiB (4.5-4.6%)** in >= 2 MiB, with
active failing compaction (242 stalls/fails in 476 s) but no THP fallback or
KFD delta. Node1 is a shared 129-pod, 82-day-uptime host and GLM-5.3 was
idle; GLM-5.4 has served ~637x the prompt-token rate, so load alone does not
explain the difference. Full comparison and load accounting:
`docs/fragmentation-2026-12-27-1454z.md`. Follow-up ftrace then attributed
**28/32 direct compactions (87.5%)** to `rhoai-catalog-dev`'s
`grpc_health_probe` execs (liveness+readiness every 10 s), with Insights
extractor `crictl`/fingerprints as a secondary burst source: the reclaim is
probe/co-tenant driven, not GLM-5.3
(`docs/node1-direct-reclaim-2026-12-27.md`).

These are steady-state buddy snapshots. They do not test **Carbon's separate
restart-teardown hypothesis**: the 1 TiB tier is 4 KiB shmem-backed by
`shmem_enabled=[never]` policy, so KFD must pin, track and tear down ~268M
pages when the GPU is relinquished/reacquired at restart, rather than ~524k
2 MiB pages. The conditions are confirmed; the teardown-speed effect is not.
See [restart-teardown-hypothesis-2026-12-27.md](docs/restart-teardown-hypothesis-2026-12-27.md).

The node currently runs `transparent_hugepage=always` (`[always] madvise
never`, measured 2026-12-26); the AMD kernel team recommends `never` on MI300
(kfdtest/khugepaged deadlocks, GPU-2619, Slack #accel-amd-kernel-team
2025-12-10) - a candidate mitigation, not validated here. KFD eviction
counters (`/sys/class/kfd/kfd/proc/<hostpid>/stats_*/evicted_ms`, node side)
read 0 for all 8 workers on all 8 devices at idle (thr97); read them again
if a runtime stall (Mode B) recurs. Details and commands:
`docs/stall-research-2026-12-26.md`.

Known gaps: the hang-watcher detects runtime stalls only
(shm_broadcast signature); boot stalls need their own trigger - pod
Running, log-line count frozen, and a D-state process on `/dev/kfd`.

### Rollout/boot monitoring (researched 2026-12-26; ranked)

1. **Probe topology**: startupProbe + liveness on `/health`; readiness on
   `/health_generate?timeout_s=20` (generation readiness, v0.35+ PRs
   #60505/#70361 - backport needed for this fork; returns 503 JSON with
   `reason` distinguishing `engine_dead` vs `probe_timeout` (hung
   collective) vs `sleeping`). Never use `/health_generate` for liveness.
   gRPC probes (`--grpc-port`) give the same on the Rust frontend today.
2. **`VLLM_ENGINE_READY_TIMEOUT_S=3600`** - already set; the default 600 s
   is below this deployment's boot time. Also set
   `--cpu-distributed-timeout-seconds` explicitly so a stuck rank reports
   instead of sitting silent (Gloo default 1800 s).
3. **`NCCL_DEBUG=INFO` + `NCCL_DEBUG_SUBSYS=INIT,NET,ENV`** - now live in
   the manifest; AMD-sanctioned for init stalls.
4. **Phase-aware watcher**: parse the known boot lines (Model loading took,
   Allocating, tp:0/ep:0, Capturing CUDA graphs) and alarm on "no new
   phase line for N minutes"; no off-the-shelf equivalent exists.
5. **At next vendor rebase (v0.36+)**: `VLLM_STARTUP_TIMING_DIR` per-phase
   per-rank JSON (`python -m vllm.tracing.startup_timing`), the
   `Worker startup took ...` one-liner, and `vllm bench startup` to size
   probe thresholds.
6. **Zero-downtime rollouts**: llm-d's blue-green pattern (second
   Deployment + Route weight split) is portable to raw manifests.

## Fast cold start

Cold start has three independent layers; the recipe mitigates the first two.

| Layer | Without mitigation | Mitigated | Mechanism |
|---|---|---|---|
| JIT/compile caches | 30-45 min cold JIT | ~1 min graph capture | `glm-5-4-jit-cache` PVC persists Triton/vLLM/AITER/FLYDSL caches across restarts |
| Weight ingest | ~22 min | **141 s** | `--safetensors-load-strategy prefetch` |
| Config-iteration restarts | full reload on every restart | future: seconds | `vllm preload` / `--load-format ipc_cache` GPU-IPC weight cache daemon (not validated on this stack) |

**Why the default loader is slow on this cluster.** The checkpoint (142 shards, 704.96 GiB) sits on node-local LVM/XFS storage that streams at 6.3 GB/s, and warm same-dtype H2D copies run at 30+ GB/s per rank - yet the default loader averaged 9.4 s per 5.3 GB shard (~560 MB/s aggregate). The cost is lazy cold-page faulting inside the per-tensor DMA copies: all 8 TP ranks walk all 142 shards concurrently and the interleaved faults defeat kernel readahead (a single-process cold consume of one shard takes 1.82 s; warm, 0.33 s). vLLM only auto-enables prefetch on NFS/Lustre, and XFS is not recognized as network storage, so local volumes silently take the slow path.

**The fix is one serve flag** (validated on the 1M FP8-KV deployment, image `faf6be4f`):

    --safetensors-load-strategy prefetch

Background threads stream every shard into the OS page cache sequentially before the ranks fault it; `--safetensors-prefetch-num-threads` and `--safetensors-prefetch-block-size` tune the reader. Measured on an honestly cold cache (`posix_fadvise(DONTNEED)` across all 142 shards before restart):

- Baseline: 9.4 s/shard, ~22.3 min weight load, pod Ready at ~23 min.
- Prefetch: `Model loading took 141 s` - about 1 shard/s sustained (~5.4 GB/s, near the 6.3 GB/s storage ceiling), bursting to 2.5 shards/s where the loader overtakes the prefetch frontier; pod 1/1 Ready at 3m27s.
- Correctness after the fast load: 32,667-token needle retrieved (MANGO-86420, 5.7 s), route 401 without key / 200 with key, per-rank weight memory unchanged (98.25 GiB).

**OpenShift caveats.**

- Prefetched pages are charged to the container memory cgroup, but clean page cache is reclaimed rather than OOM-killing the container. The real risk of a tight `resources.limits.memory` is reclaim thrashing: pages get evicted before lagging ranks read them, collapsing the speedup toward the sequential rate. Keep the limit at checkpoint size plus working-set headroom for the full win (the 1M manifest sets no memory limit; the 256K manifests' 1 TiB limit keeps the whole 705 GiB checkpoint warm inside the cgroup).
- The flag changes loading only; runtime behavior, KV pool, and serving are unaffected (verified above).
- Knobs that do **not** help here: `enable_multithread_load` (parallelizes shard reads, which were never the bottleneck) and pinned staging copies (unnecessary once pages are warm).
- Faster still, if ~2 min is too slow: `--load-format fastsafetensors` (installed in the image) or a pre-sharded checkpoint format (~2x PVC space); `vllm preload` / `ipc_cache` holds post-quantized weights in GPU memory for second-restart-in-seconds at the cost of a resident daemon set.
- Before adding the flag to older manifests/images, verify the build supports it by importing `vllm.config.LoadConfig` and checking that `safetensors_load_strategy` is among its fields.

Measurements: `benchmarks/glm-5.4-coldstart.json`.

## Runtime JIT stalls (AITER lazy builds)

A single request can stall the whole engine for minutes while AITER compiles
a kernel module from source inside a TP worker. This happened on 2026-12-26:
a 99%-cached turn triggered a 388.7 s first-use build of
`module_gemm_a8w8_blockscale_cktile` (163 CK-Tile objects, 26,191 CPU-seconds
of hipcc at ~69x parallelism, 128 MB `.so`); EngineCore logged `No available
shared memory broadcast block found in 60 seconds` every minute while
`/health` stayed 200, then everything recovered and the retry was fast. Full
timeline and evidence: `deploy/RETROSPECTIVE-engine-stall-2026-12-26.md`.
The same signature is RHAI-148096 on a different model (Qwen4Exp FP8, MI300X
TP=4: runtime JIT of the QSA/rejection kernel set on the first long request,
~5 min of shm_broadcast stalls, severity dependent on memory headroom) -
see `docs/stall-research-2026-12-26.md` for the Slack/Jira evidence and its
reconciliation with this deployment's forensics.

**Mechanism.** With `AITER_JIT_DIR` set, AITER imports JIT modules by bare
name from that directory only; it never falls back to the ~140 prebuilt `.so`
files shipped in the wheel (they do carry gfx942 marks). A missing or
arch-mismatched `.so` triggers a full module rebuild on first use. The blob
is module-level, not shape-keyed - one build covers every (M, N, K) - and the
build is serialized across ranks by a file baton while the other 7 workers
wait, so the engine serves nothing until it finishes. vLLM's startup warmup
only covers fresh prompts, so the first **prefix-cache-hit** prefill is the
classic trigger (vllm#67022 / #67083).

**Prevention ladder:**

1. Keep the `glm-5-4-jit-cache` PVC warm (default). The stall module is
   built and persistent; do not clear the PVC unless the image or AITER
   flags change.
2. Run `deploy/warmup-paths.py` after boot (and before enabling video). It
   exercises the paths startup warmup misses - fresh prefill, ~10k-token
   chunked prefill, a ~400-token medium batch (the fused_moe 1stage band
   that first reached cktile at M=304), cached-prefix continuation, a tool
   round trip, and a vision request - so any remaining lazy build happens
   before interactive traffic. Steps slower than ~120 s are flagged.
3. `AITER_BATON_TIMEOUT=7200` (in the manifest): a slow build must never
   expire the build baton, which would serialize one rebuild per rank
   (8 x ~6.5 min).
4. For a fresh cluster with a cold PVC, pre-populate `AITER_JIT_DIR` before
   serving, in order of preference:
   - a one-time Job on the GPU node with the PVC mounted:
     `AITER_JIT_DIR=/jit-cache/aiter/jit AITER_ROCM_ARCH=gfx942 python3 -m aiter.utility.pretune module_gemm_a8w8_blockscale_tune`
     (tunes and rebuilds the module into the PVC; needs a GPU);
   - ~~seed the JIT dir from the wheel prebuilts~~ - **verified unsafe for
     the cktile module** (checked 2026-12-26): the wheel binary (172
     instance names, dual-arch) and the runtime-built one (403 names) are
     different registries; 351 names present in the runtime build are
     missing from the wheel, including the large-tile
     `128x128x128...16x16x64` variants the dispatch can select, so seeding
     would trade a one-time 389 s build for runtime kernel-lookup failures;
   - if the base image ever stops shipping prebuilts, build aiter from
     source with `PREBUILD_KERNELS=1`.
5. Never wire engine liveness into a kubelet probe. Killing the pod
   mid-build aborts the compile and leaves no `.so`, so the next request
   rebuilds again - a compile-and-kill loop. `/health` is frontend-only by
   design.

**If a stall is suspected:** `deploy/hang-watcher.sh` (read-only) watches
for the shm-broadcast stall signature and auto-captures py-spy stacks
(native + fallback), per-thread state, the `/jit-cache` write burst, and
metrics into `/tmp/forensics-<ts>/`. A burst of new files under
`/jit-cache/aiter/jit/build/<module>/` identifies a lazy build at a glance;
their absence means a different failure mode.

## What did not work

Things that were tried on this deployment and did not deliver, with the
observation that closed them. Items marked *open* have a cause that is
suspected but not confirmed. Untested mitigation candidates are tracked in
[`todo/`](todo/README.md).

### Serving and configuration

- **`--kv-offloading-size 512` gives no reload benefit.** The CPU tier
  stores every computed block, so it acts as an inclusive mirror. At 512 GiB
  (64 GiB per rank) it holds about 1.42M tokens, less than the 1,491,620-token
  GPU pool, so there is no net spillover: an eviction probe's own fill
  removed the target prefix from the CPU tier as well, and the warm re-send
  recomputed fully (97.9 s versus 95.1 s cold). Use 1024 GiB; see
  "CPU KV offloading" below.
- **`--language-model-only` with the Rust frontend drops vision.** It must be
  removed for image input. The Python frontend cannot load the multimodal
  checkpoint at all: the `glm5next` processor raises
  `GLM-5.3-Flash multimodal preprocessing requires the Rust frontend`, and
  text-only serving on the Python frontend then needs `--language-model-only`.
- **`--enable-auto-tool-choice` has no effect.** The Rust frontend logs that
  the argument is ignored. Explicit `tool_choice` still works.
- **A stale saved API key does not authenticate.** A DSH credential
  reference held an older value than the live `thinkingcap-api-key` Secret.
  Take the key from the current Secret.
- **`quay.io` image pulls fail from this cluster.** Pulling the pinned
  digest fails with `ErrImagePull`; use the internal-registry mirror of
  the same digest.
- **A from-source vllm-rs with only the vllm#69671 patch does not boot for
  GLM-5.4.** It aborts with `the Rust frontend cannot serve multimodal input
  for model ... (model_type glm_loop)`. The vendor build also carries the
  three still-unmerged GLM-5.4 PR #77220 Rust hunks (the `glm5_next` renderer
  selection, the spec alias and the multimodal gate); adding them makes the
  from-source build serve vision. See `docs/vllm-rs-vendor-audit.md`.

### Load and queueing

- **Preemption is not what queued the 2026-12-26 load.** The 84-min review had
  `num_preemptions_total = 0`; the 22:42-22:55Z storm had KV at 42-58% and no
  preemptions (the 5 total date from 21:38, 21:52 and 22:18). Waiting rose to
  15 while generation fell to 0.6-11 tok/s and prompt throughput spiked to
  32k-52k tok/s; external prefix hit fell 99.7% -> 0-45%. That is cold-prefill
  interference and queueing, not KV exhaustion - a larger KV pool, swap or
  `--watermark` are not the fix (`docs/prefill-interference-2026-12-26.md`,
  `docs/load-scaling-evaluation-2026-12-26.md`).
- **`--max-num-batched-tokens 8192` does not keep decode from long prefills.**
  The 0.34 scheduler schedules RUNNING first, and an in-progress chunked
  prefill is itself a RUNNING request. A 61,078-token uncached prompt still
  dropped a 128-token *whole-stream* probe from 50.4 to 11.3 tok/s (4.5x); 3.29% of ITL
  gaps in the 84-min review were >1 s (max 5 s). Chunking bounds work per
  step, not step latency. P1 (2026-12-27, gen 29):
  `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive`
  is live and roughly doubles the like-for-like during-prefill SSE chunk
  cadence (0.82-0.93 -> 1.54-1.55/s). The old 12.6 -> 47.8 tok/s figure
  included a post-prefill burst and was NOT an in-overlap rate. The corrected
  probe on arm A+B measured **2.68 tok/s in-overlap** (24 net tokens/8.962 s)
  versus a 113.11 tok/s same-prompt baseline, with 0.697 s median chunk gaps;
  the old whole-stream number was 81.04 tok/s. `--max-num-queued-reqs 16` is
  live (24-burst: 16x200, 8x503 at 0.45 s) - see
  `experiments/p1/RESULTS-2026-12-27.md`.
- **Trace the queueing to the host prefix tier.** In both storms the
  external prefix hit collapsed first (98.6% -> 10.9%; 99.7% -> 0-45%) while
  the same 329K-token prefix read 328,576 cached tokens before and after.
  The unfilled experiment is `todo/diagnose-host-tier-miss.md`; the host
  tier is already at its 1024 GiB practical ceiling.

### Clients

- **The router's default certificate is not trusted.** Clients that verify
  certificates fail with `SELF_SIGNED_CERT_IN_CHAIN`, and `curl` needs `-k`.
  Handing Node the router CA through `NODE_EXTRA_CA_CERTS` works only when
  the server process is started with it; a profile reload does not pick it
  up. The fix that held was a Let's Encrypt certificate on the Route; see
  "Trusted TLS" above.
- **Thinking is not shown for agent steps in DSH.** This is not a client or
  protocol problem. GLM-5.4 emits no reasoning tokens before a tool call on
  this deployment. A direct probe of the pod showed the same result on both
  protocols:

  | Protocol | Tools in request | Reasoning in the stream |
  | --- | --- | --- |
  | Chat Completions | no | yes at `high` and `max` effort |
  | Chat Completions | yes | none at `high`, a little at `max` |
  | Responses | no | yes at `high` effort |
  | Responses | yes | none |

  At `low` effort the model emits no reasoning at all, with or without tools.
  DSH reads the reasoning field correctly (`delta.reasoning` on Chat
  Completions). Whether the model was trained to reason before tool calls,
  or whether the Rust frontend's tool parser discards it, is *open*.
  **Re-check 2026-12-27:** DSH session `969e2428` records reasoning content
  before tool calls after the from-source vllm-rs rebuild (`glm5_next`
  renderer); the probe above predates that - re-run the direct probe.
- **`compat.supportsReasoningEffort` is rejected on `openai-responses`.**
  DSH refuses a provider that combines them. That switch and
  `compat.maxTokensField` belong to `openai-completions` only.
- **`/v1/responses` rejects images inside `function_call_output`** (seen
  as `400 function_call_output only supports text content parts; got part
  type 'input_image'`). The current official OpenAI Responses API accepts
  `output` as a string or an array of `input_text`/`input_image`/
  `input_file` parts, so pi-ai 1.10.0's encoding (image parts whenever the
  provider declares `image` input) is the official one - vllm-rs rejecting
  it is a confirmed upstream bug, fixed in vllm-project/vllm#69671 (merged
  2026-12-25; backport wtdcode/vllm-backport#155); this image's vllm-rs
  predates the fix. The Python frontend and the Rust chat endpoint accept
  the same shape (verified here: 200). Because the history replays every
  turn, one such tool result blocks all subsequent turns of the session.
  **Fixed 2026-12-26 by a from-source vllm-rs rebuild**: upstream
  `da11057e` rust + the three Rust hunks of still-unmerged GLM-5.4 PR
  vllm#77220 (`glm_loop`->`glm5_next` spec alias, the `glm_loop` renderer
  selection, the `with_multimodal` gate) + the vllm#69671 `convert.rs`
  patch. Deployed as image digest `95b8fe83...`; verified: the
  `function_call_output`-with-`input_image` shape now returns 200, the
  renderer resolves to `glm5_next` (was `hf`), and the 10-step warmup
  passes (vision + video included). See `docs/vllm-rs-vendor-audit.md`.
  **Stay on `openai-responses`**: the only reason to consider
  `openai-completions` was this 400, and it is gone. Switching also needs
  the completions-only `compat` fields and re-checking that `contextWindow`
  / `maxTokens` survive the `api:` change (see `docs/dsh-pi-ai-notes.md`).
  (The same-shape checks on the Python frontend and the Rust chat endpoint
  were already 200.) The stack serves `/v1/chat/completions`, `/v1/completions`,
  `/v1/responses`, `/v1/models`, `/health`, `/v1/metrics`; no embeddings
  (404) and no Anthropic-style `/v1/messages` (501), so
  `openai-completions` and `openai-responses` are the only pi-ai APIs that
  can drive it. Full integration notes: `docs/dsh-pi-ai-notes.md`.

### Reliability

- **The shm_broadcast stall has two modes; only one is explained.** Mode A
  (ccw2g, 13:03-13:10Z) was a first-use AITER lazy build: a request hit a new
  cktile FP8 blockscale GEMM config, one rank compiled
  `module_gemm_a8w8_blockscale_cktile` for 388.7 s while EngineCore blocked in
  `collective_rpc`, and `No available shared memory broadcast block found in 60
  seconds` repeated every minute. `/health` stayed 200 (frontend only), the
  client timed out with `pi-ai stream idle timeout after 300000ms`, and the
  retry after the build was fast. Evidence:
  `deploy/RETROSPECTIVE-engine-stall-2026-12-26.md`. The `.so` is on the PVC
  now, so this exact build cannot recur unless the cache or AITER flags
  change. **Mode B** (z5bvv, 11:40-11:47Z) shows all 8 workers at ~200% CPU
  with no `/jit-cache` writes and is *open*; candidates and the `--native`
  stack capture are in `docs/stall-research-2026-12-26.md` and
  `deploy/hang-watcher.sh`. An earlier note here about a 'fifth step in a
  row' hang on a 205K-210K-token session was never tied to captured stacks,
  and the retrospective's 'alleged second hang' (12:05-12:12Z) did not happen
  on that pod (a CET/UTC mix-up).
- **`oc port-forward` drops long requests.** Use the Route for prompts that
  run for minutes.

### Startup

- **The 6-23 minute silent gap before `tp:0`/`ep:0` was not RCCL or cleanup
  of the previous pod.** It is the KFD workqueue wedge (`openat("/dev/kfd")`
  -> `kfd_create_process` -> `__flush_workqueue`), measured at 6m51s to 22m39s
  across four episodes; a GPU reset did not release it, a node reboot did.
  See "Boot stalls: KFD workqueue wedge" for the playbook. The old
  cleanup/RCCL candidates are closed.
- **Free-memory fragmentation is not supported as the KFD wedge cause;
  Carbon's 4 KiB shmem restart-teardown hypothesis is still open** (node2, 22:42-22:46Z):
  order-10 blocks = 36,954 = 144.4 GiB = 98.5% of MemFree; `compact_*`
  counters 0; no IOMMU group (so `iommu=pt` is irrelevant); THP anon
  `[always]`, shmem THP `[never]`; Shmem 1.01x the 1024 GiB flag. Do not
  retry `compact_memory`, `drop_caches` or an even larger KV-offload tier for
  this; see `docs/fragmentation-2026-12-26.md`. Re-checked 2026-12-27
  01:47-01:50Z: 35,300-35,326 order-10 blocks (137.9-138.0 GiB), 95.3-95.4%
  of MemFree in >= 2 MiB, compaction and THP fallback still 0 - still healthy.
  A third check at 12:20-12:21Z after the P1 rollouts (gen29, 9h51m) found
  32,032-32,036 order-10 blocks (125.1 GiB) and 91.8-91.9% of MemFree in
  >= 2 MiB - further erosion (98.5 -> 95.4 -> 91.9%) but compaction and THP
  fallback still 0; watch, do not change THP/compaction yet
  (`docs/fragmentation-2026-12-27-12z.md`). A fourth check at 14:54-14:58Z
  found node2 at 30,920-30,933 order-10 blocks (89.2-89.3% in >= 2 MiB) and
  node1 (GLM-5.3) at 463 order-10 blocks (4.5-4.6%) with active failing
  compaction but no THP fallback/KFD delta; GLM-5.3 was idle while 5.4 had
  much higher recent load. **All four GLM-5.4 checks are steady-state buddy
  snapshots; they do not test the 4 KiB page-count contribution to
  relinquish/reacquire. See `docs/restart-teardown-hypothesis-2026-12-27.md`
  and `docs/fragmentation-2026-12-27-1454z.md`.**
- **`py-spy` and `gdb` are not in the image** - py-spy 0.4.4 was staged at
  `/modelcache/bin/py-spy` (model PVC) and `deploy/capture-hang-forensics.sh`
  uses it with `--native`; gdb is still absent.

### Not tried, or not worth doing

- **Video input (`"video": 1`) is not enabled.** The processor allows up
  to 240,000 vision tokens per video, and startup profiling with chunked
  prefill would build a 16,384-frame dummy clip. Cap the budget with
  `--mm-processor-kwargs '{"videos_kwargs": {"max_image_tokens": 8192}}'`
  before enabling it; that value is untested.
- **The extensible KV cache stays disabled.** CPU offloading already gives
  near-HBM reload latency with `--disable-extensible-kv-cache`, and enabling
  it adds a layout requirement and startup risk for no measured gain.
- **DP8+EP8 is slower than TP8** for single-stream decode and prefill; see
  the measurements in Known limitations. It wins aggregate throughput only
  for high-concurrency long-context batch traffic (AMD GLM-5.3-FP8 c=128),
  not for the interactive/1M path; see
  [docs/dp8-ep8-nuance-2026-12-28.md](docs/dp8-ep8-nuance-2026-12-28.md).

## Known limitations

- **Image-specific:** the derived image is based on the exact
  `vllm/vllm-openai-rocm:glm54` Python package - an unreleased vendor
  0.34.1 dev snapshot; no vLLM release supports GLM-5.4 yet (see top). A
  different base image needs the patches revalidated.
- **BF16 KV is the validated 262K default:** the experimental FP8 KV path
  (`apply_fp8_fnuz_patches.py`) decodes gfx942's native `e4m3fnuz` in AITER's
  Triton sparse MLA kernel and keeps queries BF16. It enables the 1,048,576
  token window in `manifests/02-deployment-1m-fp8.yaml`; treat it as
  experimental until it has more long-run validation.
- **Eager compilation disabled:** `TORCH_COMPILE_DISABLE=1` with
  `FULL_DECODE_ONLY` HIP graphs. Inductor/PIECEWISE compilation is not
  validated.
- **MTP variance:** MTP=5 improves throughput but acceptance rate depends on
  output content. MTP=4 measured 121.6 tok/s versus 124.6 tok/s for MTP=5 in
  the same 262K configuration; sustained 256-token decode at 256K context is
  ~120 tok/s. At 1M context MTP=5 measured 88.01 tok/s versus 86.75 tok/s for
  MTP=3 (single run).
- **TP8, not DP8+EP8:** FP8 DP8+EP8 works with the AITER FP8 backend but is
  slower for single-stream decode (63.7 tok/s) and prefill (21.6 s for 32K vs
  9.45 s) because TP=1 puts all 64 attention heads and the DSA indexer on one
  GPU, replicates the non-expert weights, and does not get the gfx950 fused
  dual-bank MLA kernel. Keep TP8 for interactive/1M traffic. AMD's GLM-5.3-FP8
  gfx942 benchmark (vLLM 0.28.0, 202,752-token window, c=128) does show a
  long-context batch crossover: DP8+EP8 +147% at 96K/32K but -26% at 8K/1K,
  with worse median TPOT in both. See
  [docs/dp8-ep8-nuance-2026-12-28.md](docs/dp8-ep8-nuance-2026-12-28.md).
- **Prefill:** the 4096-token budget is enabled by the chunked `fused_q`
  wrapper. A 252,990-token prompt takes about a minute end-to-end. The FP8 KV
  1M configuration uses an 8192-token budget; a 1,021,735-token prompt takes
  about 6.3 minutes end-to-end.
- **No MTP correctness regression observed:** coding, tool-call, 32K, and
  256K tests pass, but speculative decoding is not validated for every
  sampling configuration.

## 1M context (experimental FP8 KV)

`manifests/02-deployment-1m-fp8.yaml` uses the FNUZ FP8 KV patch in
`patches/apply_fp8_fnuz_patches.py`. It keeps queries BF16 and decodes the
`e4m3fnuz` KV cache in AITER's Triton sparse MLA kernel. On 8x MI300X it
allocates 1,522,996 KV tokens (1.45x concurrency at 1,048,576 tokens per
request) with `TP=8`, `MTP=5`, an 8192-token prefill budget, and 0.90 GPU
memory utilization.

Measured with this configuration:

- 1,021,735-token needle retrieval passes at 10%, 50%, and 90% positions in
  380.7-381.1 s.
- Sustained 256-token decode at 1,021,743-token context: **88.01 tok/s**
  (3-run median, MTP=5).
- The same FP8 KV image at 262K context: 50.9 s retrieval and 118.12 tok/s
  sustained decode.

The image is pinned to
`quay.io/jdanek/vllm-glm54-gfx942@sha256:faf6be4f46f416427f172a3d30ee7a3edecf1c678d3b13871f96f824037d9d3d`.
This path is newer than the BF16 KV 262K recipe; validate it for your workload
before production use.

**Memory-headroom risk: the CUDA-graph estimator is off.** Both 1M manifests
set `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` (vLLM default 1); every worker
warns at boot that CUDA-graph memory is then not accounted for in the KV-cache
allocation. The Qwen3.8 deployment took the same +16% KV arm and revoked it
after two runtime-JIT bursts turned into `HSA_STATUS_ERROR_OUT_OF_RESOURCES`
engine deaths (`deploy/thinkingcap/BENCHMARK-RUN-LOG.md` E4; RHAI-148096 has
the same memory-headroom dependence). GLM-5.4 has not been re-tested with the
estimator on. Until it is, treat the flag as a known risk: if an HSA OOR plus
~5 min shm_broadcast stalls appears after a runtime JIT, drop the env or
lower `--gpu-memory-utilization`. See `docs/lessons-from-qwen-3.8.md`.

**Image reproducibility note (2026-12-26).** The 256K manifests
(`02-deployment.yaml`, `02-deployment-256k.yaml`) pin the pre-FNUZ image
`quay.io/jdanek/vllm-glm54-gfx942@sha256:8bf5dc75...`. The current Dockerfile
also runs `patches/apply_fp8_fnuz_patches.py`, so a rebuild yields
`faf6be4f...` (the 1M FP8 / vision base) and, after the vllm-rs layer,
`95b8fe83...`. The FNUZ patch is dormant for BF16 KV, so the 256K recipes
keep working on their pinned image - but 8bf5dc75 is a frozen artifact; a
build from the current Dockerfile does not reproduce its digest.

## Vision, concurrency, and CPU KV offloading

`manifests/02-deployment-1m-fp8-vision.yaml` extends the 1M FP8-KV deployment
with image input, 8-way request concurrency, and a CPU KV offloading tier.
Rollback is `manifests/02-deployment-1m-fp8.yaml` (text-only, single request).

### Vision input

- Drop `--language-model-only` and add `--limit-mm-per-prompt '{"image": 10, "video": 1}'`
  (image cap raised 4 -> 10 on 2026-12-27: DSH over-4-image turns hit
  `At most 4 image(s) may be provided in one prompt.`; 5 and 10 images now
  return 200, 11 returns 400 `At most 10`).
- **`VLLM_USE_RUST_FRONTEND=1` is required.** The `glm5next` multimodal processor
  refuses to initialize under the Python frontend
  (`ValueError: ... multimodal preprocessing requires the Rust frontend`), and the
  base manifest sets it to `"0"` - the vision manifest flips it to `"1"`. Text
  serving, `glm47` tool-call and reasoning parsing, and both `reasoning_effort`
  interfaces (top-level and `chat_template_kwargs`) were revalidated through the
  Rust frontend.
- The vision manifest pins the internal-registry digest `95b8fe83...`: the
  `faf6be4f...` image plus one appended layer holding the from-source rebuilt
  `vllm-rs` (PR #77220 + vllm#69671; see docs/vllm-rs-vendor-audit.md); the
  base manifests still reference `faf6be4f...` / `8bf5dc75...`.
- Measured: KV pool 1,522,996 -> 1,491,494 tokens (-31,502, ~2%) after ViT
  weights and 4-image profiling; per-rank weight memory 98.53 GiB; boot unchanged
  (~142 s weight load, pod Ready in ~4 min). Raising the image cap to 10 on
  2026-12-27 gave 1,490,927 tokens (-567 more).
- Grounding: a 64x64 split PNG ("Red and blue", 52 prompt tokens) and a 1280x720
  quadrant image (1,242 prompt tokens, crossing the 1,024-token `fused_q` chunk
  boundary) both answer correctly.
- `reasoning_effort: "low"` skips thinking entirely (0 reasoning tokens, instant
  answers). Good for interactive clients; it trades away accuracy on hard coding
  and math tasks.
- The MTP draft model runs on text-only inputs (logged warning); the target model
  verifies every draft against the full multimodal KV state, so this is safe, but
  acceptance may dip on image-heavy turns.
- 256K needle retrieval at 10/50/90% positions passes in 49.5-59.7 s
  (`benchmarks/glm-5.4-vision-256k-pos*.json`).

### Video input

Enabled with `--limit-mm-per-prompt '{"image": 10, "video": 1}'` plus
`--mm-processor-kwargs '{"videos_kwargs": {"max_image_tokens": 8192}}'`
(validated 2026-12-26). The cap is mandatory: the processor's default
`max_image_tokens` for video is 240,000 - a single long clip would eat a
sixth of the GPU KV pool. With 8,192 tokens per video: a 60 s clip encodes
to 7,712 prompt tokens (the budget spreads over frames - more frames means
fewer tokens per frame), a 4 s testsrc clip to 1,073.

**Protocol note:** video works through `/v1/chat/completions`
(`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`)
only. The official OpenAI Responses schema has no video input part
(openai-node#1778 closed not planned; vllm#32685 likewise), and this Rust
frontend's `/v1/responses` rejects `input_video` with a deserialize error.
DSH/pi-ai cannot attach video on *either* protocol: pi-ai 1.10.0's content
types are `TextContent | ImageContent` only (earendil-works/pi#3200 is open).
So switching DSH to `openai-completions` does **not** enable video. Use
either:

- a direct POST to `/v1/chat/completions` with the `video_url` block above
  (what `deploy/warmup-paths.py` step 6 does) - the full 3D-ViT path;
- `ffmpeg` frame extraction into PNGs, sent as images: in a user message on
  `openai-responses`, or in a tool result (works again since the
  `95b8fe83` vllm-rs rebuild).

**About fps: 2** (`processor_config.json`): this is the model's native
temporal SAMPLING rate, not a limit on what you can send. Any input frame
rate - including a 30 fps camera stream - is subsampled to 2 frames/s, then
consecutive pairs merge into one temporal patch (`temporal_patch_size: 2`),
i.e. the model sees one fused visual unit per second of video. The model
was trained at this rate; raising fps via `videos_kwargs: {"fps": ...}` is
technically accepted by the processor's `sample_frames(fps=...)` but is
counterproductive: the fixed token budget spreads over more frames (less
spatial detail each) and deviates from the training distribution. For UI /
screen recordings 2 fps captures state changes; fast motion is missed by
design. The countdown digits in a testsrc clip were read correctly across
frames, so temporal understanding at 2 fps is real.

### Concurrency (`--max-num-seqs 8`)

`--max-num-seqs 8` alone is not enough on this build. Decode CUDA graphs are
keyed by request count and derived from the legacy `cudagraph_capture_sizes` as
`max_cudagraph_capture_size // (1 + num_speculative_tokens)` requests per graph.
With `[1..6]` and MTP=5 that is 6 // 6 = 1, so any decode step with two or more
requests silently fell back to eager mode (35.6 tok/s aggregate on an 8-way
tiny-output smoke). Widen the list instead:

    --compilation-config '{"custom_ops":["all"],"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,12,18,24,30,36,42,48]}'

The resolver derives `decode_cudagraph_capture_request_sizes: [1..8]` from it
(8 decode graphs, 0.80 GiB, ~6 s capture) while the small sizes keep covering
the MTP re-prefill edge. Do not mix the legacy list with the split fields
(`decode_cudagraph_capture_request_sizes` or
`prefill_cudagraph_capture_token_sizes`): the validator rejects the combination.

Measured with graphs covering all 8 requests: 8 concurrent ~200-token streams
reach **328.8 tok/s aggregate** versus 66.7 tok/s single-stream, and the
tiny-output smoke goes from 35.6 to 106.6 tok/s aggregate (per-request latency
2.5-4.8 s -> 1.3-1.6 s). GPU KV pool is unchanged (~1.49M tokens).

### CPU KV offloading (`--kv-offloading-size`)

`--kv-offloading-size 1024` (GiB, summed across TP ranks = 128 GiB/rank)
activates vLLM's V1-native CPU offloader: `OffloadingConnector` +
`CPUOffloadingSpec` (`kv_offloading_backend=native`). The host buffer is an
mmap'd shared region, prefaulted at boot, with best-effort pinned registration
that degrades to pageable copies. The flag is independent of
`--disable-extensible-kv-cache`, which stays set. `--kv-cache-metrics` exposes
the tier over `/metrics` (`vllm:kv_offload_store_bytes`,
`vllm:kv_offload_load_bytes`, `vllm:prompt_tokens_cached_by_source`). The
node's 2.0 TiB RAM holds the 1 TiB prefaulted tier alongside the 705 GiB
weight page cache with `MemoryPressure: False` (8 x 134.7 GiB worker RSS).

**Host-memory footprint is 1.0x, not the reported 1.92x.** Upstream vllm#53042
(vLLM 0.26.0, GB200) reports `--kv-offloading-size N` allocating 1.92xN as
unreclaimable Shmem because PyTorch's CUDACachingHostAllocator rounds large
pinned allocations to a power of two. PR #50094 (merged 2026-07-29) moved
`CPUOffloadingSpec` onto the shared `SharedOffloadRegion` mmap and takes that
allocator off the path; this image (0.34.1rc1.dev316) ships that code.
Measured on 2026-12-26: Shmem 1,084,358,164 kB = 1034 GiB for the 1024 GiB
flag (1.01x), 8 worker RSS 142.3-144.9 GiB (1095.6 GiB total), cgroup
memory.current 1.936 TB with `max` unlimited. See
`docs/stall-research-2026-12-26.md`.

**The tier must be larger than the GPU pool.** The OnCompute store trigger
writes every computed block to host RAM, so the CPU tier is an inclusive
mirror: total distinct prefix retention is about `max(GPU pool, tier)` and the
net spillover beyond the 1,491,620-token pool is `tier - pool`. At the measured
387 kB per token cluster-wide (~48 kB/token/rank), the tier stores 8 per-rank
replicas (this hybrid layout does not take the pure-MLA single-copy dedup
path), so 512 GiB holds ~1.42M tokens (no net spillover: the eviction probe's
own 1.69M-token fill LRU-evicted the first prompt from the CPU tier exactly as
from GPU) and 1024 GiB holds ~2.84M tokens (~1.35M of net spillover). The same
probe at 1024 GiB:

- stores 654.7 GB of KV while serving (stores overlap prefill at ~40 GB/s);
- re-sends the evicted 409,867-token prompt in **3.4 s versus 252.9 s cold**
  (74x; steady-state cold is ~97-107 s, so 28-32x):
  `prompt_tokens_cached_by_source{source="host"}` counts all 409,856 tokens
  served from the CPU tier, and `kv_offload_load_bytes` shows 158.8 GB loaded;
- serves a second re-send in 3.2 s from the GPU prefix cache (no transfer).
  The 0.2-0.4 s difference is the H2D cost of the 158.8 GB load - several
  hundred GB/s aggregate, not the naive 158.8/3.4 = 47 GB/s, since the 3.2 s
  is fixed request overhead (ingest, tokenization, tail prefill, first decode);
- leaves serving otherwise unchanged (8-way smoke 120.4 tok/s, PNG grounding,
  256K needle 51.5 s).

The 252.9 s cold time is a first-prefill-after-boot artifact; the warm-path
speedup does not depend on it.

### Frontend choice (Rust vs Python)

**Verdict: keep `VLLM_USE_RUST_FRONTEND=1`.** The A/B found no measurable
text-serving difference, and the Rust frontend is the only one that can load
the full multimodal model - so it costs nothing and is mandatory for this
manifest.

Both arms ran the identical text-only config (`--language-model-only`, 8-way
concurrency, widened capture sizes, 512 GiB CPU offloading), with only the
frontend differing:

| Metric | Python (`=0`) | Rust (`=1`) |
| --- | --- | --- |
| TTFT median (5 streaming runs) | 0.750 s | 0.756 s |
| Short-request median | 0.79 s | 0.74 s |
| 8-way aggregate | 114.5 tok/s | 111.3 tok/s |
| Forced tool call / 2.5K needle | pass | pass |
| Boot (single run per arm) | 240 s | 380 s |

Text serving is equivalent within noise: `reasoning_effort` is honored on
both, reasoning is exposed under the same `reasoning` key on both, and the
boot-time gap is a single sample per arm (earlier Rust boots ran 220-240 s).
Two differences matter: the Python frontend cannot load the full multimodal
architecture at all (with or without `--limit-mm-per-prompt`, the `glm5next`
processor raises), so `--language-model-only` is mandatory under Python and
the Rust frontend is the only path to vision; and the Rust frontend logs
that `--enable-auto-tool-choice` is ignored, while explicit `tool_choice`
still works on both.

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
  unauthenticated for probes. The default router certificate is self-signed
  (`curl -k`); see "Trusted TLS: Let's Encrypt via cert-manager" for a
  publicly trusted certificate.
- The download Job and Deployment reference public images and the public
  `zai-org/GLM-5.4` model repository.
