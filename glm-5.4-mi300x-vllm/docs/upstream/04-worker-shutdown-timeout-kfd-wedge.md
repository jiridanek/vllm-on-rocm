# [vLLM/ROCm] VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=5s default kills workers mid-VRAM-release, causing 20-35 min KFD boot wedges on MI300X

**Environment:** 8x MI300X, ROCm KFD, TP8, vllm 0.34.x
(`_ensure_worker_termination` in `v1/executor/multiproc_executor.py`).

**Symptom:** on pod deletion, the executor gives workers 5 s before
SIGTERM (4 s) then SIGKILL. Workers performing HIP/KFD cleanup are cut
short holding ~175 GiB VRAM each; the kernel then drains them serially via
`kfd_process_wq`/`amdgpu_vram_mgr_del` (~10-14 min per card), and the
replacement pod blocks in `openat("/dev/kfd")` -> `flush_workqueue` for
20-35 minutes (measured across 6 restarts).

**Fix validated:** `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=135` (with
`terminationGracePeriodSeconds: 180`): a fully wedged pod exits all 8
workers gracefully in 18 s (`[shutdown] Executor: all workers exited
gracefully`), shrinking the residual drain from ~175 to ~107 GiB/card.

**Evidence:** 5 s node-side VRAM sampler matrices in
`experiments/restart-20261228/sampler-node2.log`; the 135 s validation in
`wedge-arm1-pod-shutdown.log`; full decode of the mechanism in
`docs/restart-instrumented-2026-12-28.md`.

**Asks:**
1. Raise the default, or scale it with TP size / allocated VRAM on ROCm.
2. Log a prominent warning when SIGKILL interrupts active HIP/KFD cleanup.

**Addendum (post-fix observation):** with the 135 s timeout in place, the
`kfd_open` wedge still occurs on a minority of boots after GRACEFUL exits:
4 of 5 clean-shutdown rollouts wedged for 23.5-29 min before self-clearing
(pod silent between the startup banner and EngineCore init; worker stuck in
`flush_workqueue`, D state, 0% CPU). Exit cleanliness is not the predictor -
the two boots after force-killed/OOM pods came up clean (after the residual
VRAM released). The pending-teardown-work flush is stochastic; a boot-time
watchdog that detects the D-state `flush_workqueue` and logs it loudly would
save operators the 25-minute wait-and-see.

*Filed as [vllm-project/vllm#78570](https://github.com/vllm-project/vllm/issues/78570) on 2026-12-29.*
