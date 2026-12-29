# Kill-path test matrix (2026-12-29)

| exit | state at exit | VRAM drain | next boot |
|---|---|---|---|
| Graceful SIGTERM, scale-to-0, no replacement pod (Test 1) | full serving state + 1-TiB pinned tier | **17.8 min** (15-min plateau, then 172->0 G burst in one 10 s sample) | - |
| Graceful SIGTERM with gate running (gen55) | same | 15.8 min (absorbed by gate) | kfd probe OK in 2 s; boot clean |
| Preemption eviction mid-weight-load, NO tier (rhaiis-midstream glm-5-3 pod, natural Test 3) | ~120 GiB partial weights, no KV/graphs/tier | **<=23 s** | gate fast path: 0 s VRAM wait |
| Historical gen52 exit (no tier, full serving) | full minus tier | <=2 min (inferred from clean immediate next boot) | clean 4.7-min boot |

Timeline details:
- Test 1: workers exited 15:15:48 (17.7 s, all graceful, 135 s env), pod gone
  15:16:29; VRAM plateau 171-172 G on 6 of 8 cards until burst release at
  15:33:35; two cards released early (card1 ~15:31, card57 ~15:32).
- Contention ruled out: drain identical with NO pod running (vs gen55's
  drain with the gated replacement pod present).
- Test 3 (preemption): rhaiis pod eviction SIGTERM 15:40:02 -> exit
  15:40:08; my gate sampled 0 G at 15:40:31. Their pod had grabbed the
  node's 8 GPUs ~20 min earlier when my Test-1 scale-to-0 freed them;
  their first container start had crashed against the still-draining VRAM
  (restart at ~15:36), then loaded ~120 GiB/card until evicted.
- Fast-boot end-to-end: scale-up 15:40:01 -> gate 122 s (soak+probe, 0 s
  VRAM wait) -> engine boot -> Ready 15:47:31 = **7.5 min**.
- Recovery of the node used the PriorityClass mechanism: rhaiis runs
  low-priority (-1000000), glm-5-4 runs gpu-high-priority (999999,
  PreemptLowerPriority). Preemption is the designed and correct path.

Conclusions:
1. The 15-18 min drain is carried by the 1-TiB cudaHostRegister'd host
   tier: without it (rhaiis, gen52), exits drain in seconds-to-2-min with
   the same GPU hardware. Prime suspect: pinned-registration teardown
   deferred to kfd_process_wq at process death, clogging the same serial
   queue through which VRAM BO teardown must flow.
2. The graceful-exit log shows zero unregister activity; the connector has
   an unregister path (shared_offload_region.py close path) but nothing in
   the shutdown logs indicates it runs. Explicit unregister-at-shutdown is
   the upstream-fixable fast path (vllm#78569 follow-up).
3. Scale-to-zero is NOT a fast restart recipe: same drain, plus it exposes
   the node to the GPU pool (demonstrated live). Preemption is the
   recovery; the gate makes even a preemption-raced boot safe.
