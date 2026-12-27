# GLM-5.3 snapshot provenance

These files are **sanitized reference snapshots** of the live GLM-5.3
deployment in `rhaiis-midstream`, captured 2026-12-27 around 12:00 UTC. They
are not a Helm chart and are not intended to be applied with `oc apply`:
Helm remains the source of truth.

| File | Source | Sanitization |
|---|---|---|
| `helm-values.glm-5-3-b.redacted.yaml` | user values decoded from Helm release secret `sh.helm.release.v1.glm-5-3-b.v1` | `vllmApiKey` and `vllmConfig.api-key` replaced with `REPLACE_WITH_GLM53_API_KEY`; the `owner` email is replaced with `<REDACTED_OWNER_EMAIL>` |
| `configmap.glm-5-3-b.redacted.yaml` | live `ConfigMap glm-5-3-b-vllm-config-configmap` | `api-key` in the inline `config.yml` replaced with `REPLACE_WITH_GLM53_API_KEY` |
| `deployment.glm-5-3-b.redacted.yaml` | live `Deployment glm-5-3-b-vllm` | literal `Authorization` readiness-probe header replaced with `bearer <REDACTED_BEARER_TOKEN>`; controller status/managed fields stripped |
| `service.glm-5-3-b.yaml` | live `Service glm-5-3-b-vllm-svc` | assigned cluster IPs and status stripped |
| `routes.glm-5-3-b.yaml` | live four direct `Route` objects | last-applied annotation and status stripped |

The chart and its templates are not in this repository, and the chart
metadata in the release has no home/source URL. The values file is the
chart's user-supplied configuration, not a claim that it can be installed
without the `vllm` 0.31.0 chart archive.

## What is not included

- The chart-rendered `Secret` (TLS/cert material) and the Helm release
  secrets; they are sensitive and remain in the cluster.
- The `set-cache-permissions`, `set-modelcache-permissions` and
  `download-model` init containers are included in the Deployment snapshot,
  but the chart isn't.
- The `glm-5-3-vllm` twin (release `glm-5-3`, revision 8) is not copied
  separately. It has the same pod spec as the `b` deployment except for the
  `glm-5-3-*` ConfigMap/PVC names and no node selector.
- The `glm-5-3-epp` Deployment, `InferencePool`, `glm-pool-labeler`
  CronJob and `Route glm-5-3-pool` are an out-of-band add-on. Their working
  manifests remain in `OpenShiftAI/deploy/llm-d` outside this repository;
  see the parent [README](../README.md) for the live wiring.

## Credential warning

The live 5.3 objects contain a literal API key in Helm values, the ConfigMap
and the readiness-probe header. Do not add the original values to git, logs,
issues or docs. The live key should be rotated and moved to a Kubernetes
Secret before this layout is reused; the placeholders in these files are not
valid credentials.
