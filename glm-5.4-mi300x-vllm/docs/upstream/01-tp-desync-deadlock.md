# [vLLM/ROCm] TP8 rank desync deadlock under concurrent long prefills; RCCL has no collective timeout

**Environment:** GLM-5.4-FP8 (GlmLoopForConditionalGeneration), 8x MI300X (gfx942),
vllm 0.34.1rc1.dev316+gd2bc78fe4, ROCm aiter backend, `ROCM_AITER_MLA_SPARSE`
attention via AITER Triton sparse MLA, MTP=5.

**Symptom:** with >=2 concurrent prefill requests of >=500k tokens each, TP
ranks desynchronize in host-side attention prep and the engine deadlocks
permanently. Clients receive empty HTTP 200 bodies after ~600 s; `/health`
stays 200 (frontend-served); the pod must be restarted.

**Reproduced 7x across 6 configs:** canonical, extensible KV, sparse-MLA env
off (backend is model-pinned), 512-token chunks, `--max-num-seqs 2` (KV
peaked at only 72% - saturation is NOT the trigger), and no-MTP. Every
single-stream run completes cleanly; 10x200k and 10x300k are clean.

**Reproducer:**
```
python3 tests/baseline_streams.py --streams 10 --prompt-tokens 500000 \
    --max-tokens 256 --output-json /tmp/repro.json
# engine deadlocks within ~10 min; health check returns 000
```

**Evidence (py-spy, captured live):** EngineCore spins in
`shm_broadcast.MessageQueue.spin_until_readable` <-
`MultiprocExecutor.collective_rpc.wait_for_response` while workers diverge:
different wedges show ranks in `SparseAttnIndexer.forward_hip`,
`_fused_q_slice` (Triton), `SparseMLACommonMetadataBuilder.build`,
`HIPBackend.get_tensor_specialization` (JIT recompile mid-forward), MoE
sorting, and `ncclAllReduce`. Artifacts:
`experiments/baseline/results/wedge-forensics*/`.

**Asks:**
1. Fix the rank control-flow divergence in the glm_loop/AITER attention
   prep path under batched long-context metadata.
2. Wire a process-group/NCCL watchdog timeout so a desync CRASHES the pod
   instead of wedging silently behind a green `/health`.

*Filed as [vllm-project/vllm#78567](https://github.com/vllm-project/vllm/issues/78567) on 2026-12-29.*
