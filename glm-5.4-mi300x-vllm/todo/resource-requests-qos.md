# Add CPU and memory requests to the GLM-5.4 pod

**Status:** untested · **Priority:** P2 (deployment hardening) · **Lever:** Deployment `resources.requests` (restart required)

**Evidence:** [../docs/glm-5.3-deployment-comparison.md](../docs/glm-5.3-deployment-comparison.md);
live GLM-5.3/5.4 objects, 2026-12-27; [../README.md](../README.md) Operational guardrails.

## Problem

The live 5.4 pod is **BestEffort**: its only requests/limits are for
`amd.com/gpu`. At the 2026-12-27 capture, `oc get pod ... -o jsonpath='{.status.qosClass}'`
reported `BestEffort`, while the 5.3-b pod was `Burstable` because it
declared CPU and memory requests plus limits. BestEffort pods receive the
lowest eviction priority and the scheduler does not reserve CPU/memory for
them. GLM-5.4 is the largest memory consumer on node 2; being invisible to
the scheduler is unnecessary risk.

Do **not** copy 5.3's numbers: it requests 10 CPU, 256 GiB and limits 32 CPU,
256 GiB, while its captured working set was 193m CPU / 42,189 MiB. GLM-5.4
measured 23.8 CPU cores and 1,138,077 MiB (~1.085 TiB) working set in the same
sample, with ~1.76 TiB `memory.current` including page cache. A 256 GiB
memory limit would OOM-kill it.

## Proposed change (not applied)

Starting values for the next planned 5.4 rollout:

```yaml
spec:
  template:
    spec:
      containers:
        - name: vllm
          resources:
            requests:
              cpu: "24"
              memory: "1200Gi"
              amd.com/gpu: "8"
            limits:
              amd.com/gpu: "8"
```

Keep the existing GPU request/limit at 8. Do not add a CPU or memory limit;
5.4's guardrail deliberately leaves them off because of the 1 TiB host tier.
Node 2 has ~1.92 TiB allocatable and only ~68 GiB of requests at capture, so
1200 GiB would fit. Re-check node headroom before applying.

## Experiment

1. On a planned rollout (not an unplanned restart), update the Deployment and
   wait with `oc rollout status --timeout=61m`; do not bounce a KFD-wedged
   boot.
2. Confirm `status.qosClass == Burstable` and that the pod schedules to node 2.
3. Compare `oc adm top`, cgroup `memory.current`, evictions/OOM events and
   the normal smoke tests before and after. Run at least the tool-call/health
   smoke plus one long-context request under the same concurrency as baseline.
4. If the scheduler cannot place it or usage grows beyond the request, adjust
   the request from measurement; never add a tight memory limit.

## Pass criteria

- pod is Burstable, schedules on node 2, and starts within the existing 61 min
  startup budget
- no OOM, eviction, or latency/throughput regression
- requests are at or below measured working-set plus reasonable headroom, and
  the node still accepts the pod

## Notes

- Requests do not cap usage; this change is about priority and scheduling, not
  memory protection. A new model/image/KV-tier config invalidates these values.
- This came from inspecting the existing GLM-5.3 deployment; it was not tested
  on 5.4. See the comparison for what not to copy from 5.3.
