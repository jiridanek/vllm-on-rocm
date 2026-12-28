# [vllm-rs] /health returns 200 and SSE streams return empty 200s while EngineCore is deadlocked

**Environment:** vllm-rs frontend (0.34.1rc1 fork), same deployment as the
desync deadlock report.

**Symptom:** when the EngineCore wedges, `/health` keeps returning 200 (the
frontend serves it without an engine heartbeat), and new SSE streams open
with HTTP 200 + headers then close with empty bodies after ~600 s. There is
no error event and no non-200 status, so orchestrators cannot detect the
outage; the pod looks Ready the whole time.

**Evidence:** metrics gauges frozen at `running=4, waiting=6` while
`/health` is 200; client records show `status: 200` with zero usage and
zero streamed chunks for all ten requests (see
`experiments/baseline/results/base-10x1m-distinct-20261228.json`).

**Asks:**
1. Add an opt-in engine-heartbeat check to `/health` (or a `/readyz`) in
   vllm-rs, failing when EngineCore stops stepping.
2. Emit an SSE error event (or 503 before headers) when the engine is
   known-stuck, instead of a clean empty 200.

*Filed as [vllm-project/vllm#78568](https://github.com/vllm-project/vllm/issues/78568) on 2026-12-29.*
