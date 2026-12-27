# Canonical GLM-5.4 manifest flags (2026-12-27)

The live generation-29 deployment had drifted from
`manifests/02-deployment-1m-fp8-vision.yaml`: the P1 flags were applied to the
live Deployment, but the canonical manifest still lacked them. Re-applying the
old file would have silently reverted the P1 work. This note records the
canonicalized state; the live Deployment was **not** changed.

## Canonical choices

| area | canonical setting | status |
|---|---|---|
| image cap | `--limit-mm-per-prompt '{"image": 10, "video": 1}'` | validated: 5/10 images 200, 11 rejected 400 |
| prefill | `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive` | **interim only**: partial cadence/ITL improvement; in-overlap still 2.68 tok/s vs 113.11 baseline (~42x lower) |
| admission | `--max-num-queued-reqs 16` | validated: 16 x 200, 8 fast 503, 0 other errors at concurrency 24 |
| sequence/batch | `--max-num-seqs 8`, `--max-num-batched-tokens 8192` | unchanged; `--max-num-seqs 16` remains an experiment, not canonical |
| KV/HBM | `--gpu-memory-utilization 0.90`, `--kv-offloading-size 1024`, `--disable-extensible-kv-cache` | unchanged; do not raise HBM utilization or remove the disable flag without profiling |
| API auth | `VLLM_API_KEY` env from `thinkingcap-api-key`; no `--api-key` argv | env-only auth is documented in README; avoids exposing the key in `ps` argv |
| scheduling | requests `cpu: "24"`, `memory: "1200Gi"`, `amd.com/gpu: "8"`; no CPU/memory limits | moves from BestEffort to Burstable; 1200Gi fits node2's ~1969Gi allocatable under `Recreate` |

The long-prefill setting is deliberately marked interim. The next candidate is
a lower threshold (512-1024) without the adaptive floor, measured with
`tests/prefill_overlap_probe.py`; do not treat 2048/adaptive as meeting the
<=2x target.

## Validation

- `oc apply --dry-run=server -f manifests/02-deployment-1m-fp8-vision.yaml`
  passes.
- The rendered `args[0]` is one shell command with no `#` comment text; YAML
  comments are kept outside the folded scalar so they cannot comment out flags.
- The live Deployment remains generation 29. Applying the canonical manifest
  would create generation 30 and trigger the known 20-35 minute KFD boot-wedge
  risk; it must be done only in a planned restart window.

## Related

- [../experiments/p1/RESULTS-2026-12-27.md](../experiments/p1/RESULTS-2026-12-27.md)
  - arm A/B measurements and the corrected in-overlap result
- [../manifests/02-deployment-1m-fp8-vision.yaml](../manifests/02-deployment-1m-fp8-vision.yaml)
  - canonical manifest
- [node1-direct-reclaim-2026-12-27.md](node1-direct-reclaim-2026-12-27.md)
  - why co-tenant probes matter for node isolation
