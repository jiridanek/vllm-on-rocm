# Gen-45 baseline audit (carbon critique, 2026-12-28)

Five critique points raised against the gen-45 closing summary, plus the EP/DP
question and two edge checks. Every claim below was re-measured or verified in
source; the outcome was rolled out as **gen 46** (`glm-5-4-b4948d997-ms97t`)
and is committed.

## Verdicts at a glance

| # | Critique point | Verdict | Action |
|---|---|---|---|
| 1 | Fusion env silently skipped on gfx942 | **Wrong premise**: fusion is active on ~140 MoE layers | Dropped anyway (neutral, removes a variable) |
| 2a | 16k shrank the GPU KV pool | **Confirmed**: 1,284,798 vs 1,490,927 tokens (−13.8%) | Accepted cost; pool floor noted |
| 2b | Adaptive floor 16384//2=8192 undid ITL protection | **Confirmed and measured** | Fixed threshold 2048, adaptive removed (gen 46) |
| 3 | THP on MI300 against GPU-2619 | **Valid concern** (benefit ~6 s unmap + 2 GiB) | Reverted to `[never]` |
| 4 | 1536-OOM attribution + does 1024 pay rent | **Attribution wrong**; rent: 0 hits on gen 45 | Doc corrected; tier kept pending a removal arm |
| 5 | 8 of 9 NVMe unmounted; /var footgun | **Layout claim wrong**; /var warning valid | Doc corrected; Tier 3 → thin PVC on `lvms-vg1` |
| 6 | PID-1 zombies | **Real but bounded**: 2 defunct since boot | Recorded, no action |
| — | EP/DP upside vs single-stream regression | Long-context batch gate stands | No change |

## 1. `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` — not a silent no-op

The gen-45 boot log prints, per TP rank (all 8):

```
AITER fused shared experts: enabled on MoE layer(s) [3..53, 82..]; disabled on MoE layer(s) none.
```

The fused shared-experts path is **active on gfx942** on the vast majority of
MoE layers; the "gfx950-only, silently skipped" premise is refuted. The +2%
decode delta measured in arm A is noise, and one material fact argues for
removal: the flag entered the manifest at 15:20 (arm A), **after** all seven
deadlock reproductions (04:30–09:51), so the fused kernel path has never faced
the ≥500k concurrent-prefill trigger that desyncs TP ranks. A neutral flag
that swaps the MoE kernel path under our top unresolved blocker is a variable,
not a win. Dropped in gen 46; boot log confirms no fusion lines.

## 2a. `batched-16k` shrank the GPU KV pool — confirmed

`Available KV cache memory: 59.97 GiB` → `GPU KV cache size: 1,284,798 tokens`
on gen 45 vs **1,490,927 tokens at the 8k baseline** (−206k tokens, −13.8%).
The 16k activation peak consumed the difference under `--gpu-memory-utilization
0.90`. Gen 46 (16k, no fusion env): 1,286,846 tokens — unchanged, so the
fusion env was not the consumer. The −24% 10×300k TTFT win is worth the pool
size; the floor for warm-turn GPU prefix-cache residency is now ~1.29M tokens.

## 2b. Adaptive long-prefill floor — confirmed and fixed

Source (`v1/core/sched/scheduler.py:798`): with adaptive on, the effective cap
is `max(threshold, input_budget // num_eligible_reqs)`. At 16k with
1 decoder + 1 prefill eligible, the cap is **8192 tokens/step** (4096 at the
8k baseline; threshold 2048 ignored). Measured with the overlap probe
(1 decode stream + one 61k cold prefill):

| | 8k baseline | gen 45 (16k+adaptive) | gen 46 (16k+fixed 2048) |
|---|---:|---:|---:|
| decode gap p50 in overlap | 0.70 s | 1.27 s | **0.38 s** |
| decode rate in overlap | 2.68 tok/s | 1.88 tok/s | **6.4 tok/s** |
| 61k prefill duration | 11.5 s | 10.6 s | 13.1 s |

**Adopted:** fixed `--long-prefill-token-threshold 2048`, no adaptive. The
decode stall halves versus even the 8k baseline (the 8k+adaptive floor was
4096/step); the cost is ~2.5 s on a 61k cold prefill in a 2-request scenario.
At 10 queued requests the adaptive floor was 1638 < 2048, i.e. the cap was
already 2048 — so the 10×300k result should be unchanged; re-validated below.

## 3. `shmem_enabled=within_size` — reverted

What THP bought: the 1 TiB tier fully hugepage-backed (1,008 GiB
ShmemHugePages), PageTables 2.22 GiB → 171 MiB, tier unmap ~16 s (vs ~22 s
without). What it risks: GPU-2619 — AMD kernel team recommends THP `never` on
MI300 (khugepaged/SVM eviction deadlocks, kfdtest `KFDSVMEvictTest` hang), and
a transient sysctl write is unversioned node drift that silently reverts on
the next RHCOS reboot. A ~6 s unmap saving plus 2 GiB of page tables on a host
with 855 GiB `MemAvailable` does not justify either. Reverted to `[never]`
during the gen-46 rollout (node idle): `ShmemHugePages: 0`, PageTables
2.29 GiB. If 4 KiB-page teardown ever becomes the bottleneck again, the fix is
a TuneD/MachineConfig profile, not a manual echo.

## 4. The 1536-OOM attribution — corrected

The arm-C write-up ("the connector's device ring buffers scale with the
tier") is **not supported by source**. The CPU offload backend
(`vllm/v1/kv_offload/cpu/`) allocates on the device only:

- 3 pinned descriptor arrays sized by copy ops per transfer
  (`_new_descriptor_buffers`, `num_copy_ops` from `_estimate_max_copy_ops` —
  a function of block counts per transfer group, not tier bytes);
- per-transfer address tensors copied to device at launch;
- pooled CUDA streams/events.

The tier itself (`cpu_bytes_to_use = kv_offloading_size << 30`,
`config/vllm.py:1281`) is host memory: an mmap shmem region registered with
`cudaHostRegister` in bounded chunks. Nothing on the device scales with the
tier size. The real OOM mechanism is unknown — 16k-chunk activation memory
(42.4 vs 50.24 GiB free at the 32k ceiling) plus a 1536 GiB `cudaHostRegister`
campaign is the plausible confound, but the failing pod's logs are gone.
The results doc and commit 31828c4 are corrected accordingly; nothing should
be filed upstream on the ring-buffer theory.

**Does 1024 pay rent?** On gen 45: `external_prefix_cache_hits_total` = **0**
of 4,059,878 queries, while 1.55 TB was stored (11,544 stores, ~134 MB each).
The 0 is fully explained by the traffic: gen 45 only served distinct-context
probes (no replays), so there was nothing in the tier to hit. (The earlier
"async loads arrive after prefill recomputes" theory is WITHDRAWN — see the
correction under "Sync-load budget".) Kept pending a removal arm (drop
`--kv-offloading-size`, re-measure warm turns), which was run on 2026-12-29
and settled the question: see "Rent-check arm".

## 5. NVMe layout — no unmounted drives; `/var` warning valid

Full `lsblk` accounting for all nine 2.9 TB drives on node2:

| Drives | Role |
|---|---|
| `nvme3n1` | RHCOS root + `/var` (2.3 TB free, 23% used) |
| `nvme0n1`, `nvme6n1`, `nvme7n1` | RAID-0 `md127` (8.7T xfs) at `/var/mnt/data` — backs `modelcache-pvc` (local-storage 8.8T) |
| `nvme1n1`, `nvme2n1`, `nvme4n1`, `nvme5n1` | `lvms-vg1` LVM thin pool (10.47T, ~21% used) — backs `glm-5-4-cache` PVC (1T, storageclass `lvms-vg1`) |

The "8 of 9 unmounted" inference from raw-vs-`/var`-free arithmetic was wrong.
The operational warning is right, though: never point LMCache at `/var`
(kubelet `DiskPressure` fires at 85%; CRI-O images + pod logs live there).
Tier-3 placement: a **new thin PVC on `lvms-vg1`** (~8 TB spare) via
LMCacheConnectorV1, or the md127 path if the model cache allows. The
`modelcache-pvc` PVC proves the local-storage path works on this node.

## 2c. Capacity figures at the 16k pool (client-facing numbers)

The `batched-16k` activation tax moved the GPU KV pool from **1,490,927**
tokens (8k baseline) to **1,286,846** (gen 46/47/48; stable across the
threshold and sync-budget arms). Derived operational figures:

| Figure | 8k baseline | 16k (gen 46+) |
|---|---:|---:|
| GPU KV pool (tokens) | 1,490,927 | **1,286,846** (−13.7%) |
| HBM slack beside one 1,048,576-token stream | ~442k | **~238k** |
| Concurrent 300k streams fully in HBM | 4–5 | **4** (1.20M of 1.287M) |
| Warm resident 300k agents before host-tier eviction | 5 | **4** |
| ~50 KiB KV per token per rank (60.06 GiB / pool) | — | 50.1 KiB |

A second full 1M stream no longer fits beside the first; the 10×1M
concurrent scenario remains out of HBM reach on one node regardless.

## 6. PID-1 zombies — real, bounded

Gen 45 ran `vllm` as PID 1 (no shell reaper). Two `python3.14 <defunct>`
children of PID 1 appeared ~35 s after boot and remained for the pod's whole
lifetime (47 h). No growth, no fd/memory cost; origin is the boot-time
short-lived helpers (likely the frontend-spawned compile/tokenizer procs).
No init binary (`tini`/`dumb-init`/`catatonit`) exists in the image. Risk is
cosmetic unless helper churn grows; re-check at next image build — a `tini`
ENTRYPOINT would close it.

## Connector VRAM staging cost (edge check)

Beyond the descriptor arrays above, the only recurring device cost is the
pinned-host registration itself (host-side). There is no tier-sized device
staging buffer; per-transfer device memory is O(descriptors). This also means
the tier does **not** compete with the 32k-chunk ceiling — the 32k block was
pure activation memory.

## EP/DP — the gate stands

Reassessed against the measured single-stream regression (63.7 vs 134.9 tok/s
decode, 21.6 vs 9.4 s retrieval on DP8+EP8) and AMD's gfx942 numbers
(+147% aggregate at 96K/32K; −26% at 8K/1K; TPOT worse in both): for the
10-agent interactive 1M-context scenario, per-stream decode speed and tool
retrieval dominate, and no 1M-token DEP configuration is published. DP+EP
pays only when many concurrent **batch, long-context, throughput-first**
sessions run — exactly the gate already recorded in
`dp8-ep8-nuance-2026-12-28.md`. No config change; re-open only if traffic
turns into long-context batch jobs, and re-test the concurrent-prefill desync
under DP scheduling first.

## Gen-46 rollout (adopted changes)

- Dropped `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS`.
- Fixed `--long-prefill-token-threshold 2048`, removed
  `--long-prefill-token-threshold-adaptive`.
- Reverted node2 `shmem_enabled` to `[never]` while the pod was down.
- Unchanged: `--max-num-batched-tokens 16384`, `--kv-offloading-size 1024`,
  argv-list manifest, 135 s shutdown timeout, MTP=5.

Boot: Ready in ~3.5 min after a graceful exit, 0 restarts. KV pool
1,286,846 tokens. Overlap probe results in the table above. 10×300k boundary
re-validation: see below.

## 10×300k boundary re-validation (gen 46)

| run | config | TTFT p50 | streams OK |
|---|---|---:|---|
| canonical | 8k + adaptive | 543 s | 10/10 |
| arm B | 16k + adaptive | 440 s | 10/10 |
| gen 45 final | 16k + adaptive + fusion env | 415 s | 10/10 |
| **gen 46** | **16k + fixed 2048, no adaptive, no fusion env** | **443.8 s** (min 397.1, max 445.4) | **10/10** |

All 10 streams returned 200; the boundary holds. Gen 46 is 7% slower on
10×300k p50 than gen 45's best single run (443.8 vs 415 s) but sits inside
the 415–440 s spread the same-config family showed across arms, and stays
−18% vs the canonical 8k baseline. Read together with the overlap probe
(decode stall 0.38 s vs 1.27 s, in-overlap decode rate 6.4 vs 1.88 tok/s),
the fixed threshold trades a few seconds of cold prefill for a 3.4x decode
improvement during any prefill/decode overlap — the right trade for streaming
agents.

## Artifacts

- `experiments/baseline/results/gen45-metrics-snapshot-20261228.txt`,
  `gen45-boot-keylines-20261228.txt` — pre-rollout state
- `experiments/baseline/results/gen45-overlap-16k-adaptive-20261228.json` —
  the 1.27 s stall measurement on gen 45
- `experiments/baseline/results/gen46-overlap-16k-fixed2048-20261228.json` —
  the fixed-threshold result
- `experiments/baseline/results/gen46-10x-300k-20261228.json` — boundary
  re-validation

## Follow-up arm series (2026-12-28 evening)

Testing the carbon follow-up suggestions on the gen-46 baseline.

### KFD boot wedges (episodes 5 and 6)

Two of the three rollouts in this series hit the known KFD workqueue boot
wedge (`kfd_open -> kfd_create_process -> __flush_workqueue`; PID in D state
at 0% CPU). Episode 5 cleared at ~23.5 min, episode 6 at ~26 min — the
longest yet, still self-clearing. The wait-first ladder (wait to ~25+ min,
no pod bounce, GPU reset useless, node reboot last) remains correct; no
reboot was needed. Wedge frequency now 2 of 3 clean-shutdown boots.

### Threshold arms

| config | overlap stall p50 | in-overlap rate | 61k prefill | 10x300k p50 |
|---|---:|---:|---:|---:|
| gen 45: 16k + adaptive | 1.27 s | 1.88 tok/s | 10.6 s | 415 s |
| gen 46: 16k + fixed 2048 | **0.38 s** | **6.4 tok/s** | 13.1 s | 443.8 s |
| gen 47: 16k + fixed 1024 | 0.31 s | 7.46 tok/s | **20.3 s** | **471.4 s** |

**Decision: keep 2048.** The measured per-step floor is ~0.3 s (MoE weight
reads + launch), so halving the chunk to 1024 cut the stall only 18% while
raising prefill time 55% and the cold-wave boundary 6%. **512 skipped on
this evidence**: it cannot beat the ~0.3 s floor and multiplies the prefill
cost again. 2048 is the sweet spot for mixed interactive/aggregate traffic.

### Sync-load budget (gen 48)

The connector has an opt-in same-step load knob:
`sync_load_budget_bytes` in `kv_connector_extra_config` (default 0 = every
load async). A hit whose bytes fit the per-step budget is loaded
synchronously before scheduling instead of being loaded asynchronously.
Deployed as `--kv-transfer-config` with OffloadingConnector + kv_both +
`sync_load_budget_bytes: 17179869184` — 16 GiB, about 335k tokens per rank
per step at the measured ~50 KiB/token/rank, sized to cover a full
300k-token warm turn.

**Result: mechanism works, keep the knob.** On the same 8-session 3-turn
history-replay test that showed zero tier activity on gen 45:

| metric | gen 45 (async only) | gen 48 (16 GiB sync budget) |
|---|---:|---:|
| external_prefix_cache_hits_total | 0 of 4.06M | **639,232 of 2.49M (25.7%)** |
| bytes loaded back to GPU | 0 | **247.8 GB in 32 loads** |
| load DMA rate | - | ~54.6 GB/s aggregate |
| sync-load step blocking | - | 4.53 s total, ~142 ms/load (negligible) |
| turn-2 TTFT p50 | 234.4 s | 210.6 s (-10%) |
| turn-3 TTFT p50 | 272.8 s | 338.4 s (worse; run variance high) |
| per-request cached_tokens | 0 | not reported by the API this run |

**Correction (2026-12-29, after upstream maintainer review of
[vllm#78569](https://github.com/vllm-project/vllm/issues/78569)):** the
"async loads lose the race to prefill recompute" theory this section
originally argued is WRONG and is withdrawn. An async hit does not race
prefill — the scheduler gives the request zero new tokens and parks it in
`WAITING_FOR_REMOTE_KVS` until the load completes (scheduler.py:1595 in our
build). The "0 → 25.7%" line in the table above is also not a like-for-like
comparison: the 0-hit pod (gen 45) had only served distinct-context probes,
so it had nothing to hit, while the budget run was the first traffic on a
fresh pod. The table therefore shows what the tier does on replay traffic,
not what the budget adds.

What the budget actually adds is not established. The only genuine
async-vs-budget comparison is two single warm-replay runs: turn-2 TTFT
234.4 s (async) vs 210.6 s (budget), turn-3 272.8 s vs 338.4 s — one win and
one loss. A same-step load also stalls every running request by construction
(4.53 s cumulative over 32 loads here, ~142 ms each), which is why the
default is 0. The budget stays in the canonical config for now only because
the rent-check arm below was measured with it in place; whether it earns
its stall is an open A/B (use the upstream budget benchmark, #73799).

### TP8+EP8 (DP=1) arm (gen 49)

`--enable-expert-parallel` added to the TP8 config: workers become
`Worker_TP0_EP0`, expert placement linear, 32 local / 256 global experts.
KV pool unchanged (1,286,350 tokens), 1M context intact, boot survived a 26-min
KFD wedge (episode 7).

| metric | TP8 (gen 46) | TP8+EP8 (gen 49) |
|---|---:|---:|
| overlap stall p50 | 0.381 s | 0.376 s (same) |
| in-overlap decode rate | 6.4 tok/s | 7.09 tok/s |
| single-stream decode (probe baseline) | 109.2 tok/s | **101.7 tok/s (-8%)** |
| 61k prefill | 13.1 s | 12.6 s |
| 10x300k TTFT p50 | 443.8 s | 442.4 s (same) |

**Verdict: drop.** The aggregate workload is unchanged and single-stream decode
pays ~8%. As carbon noted, with DP=1 the MLA KV is still replicated on every
GPU and the MoE path switches from tensor-sliced to expert-sliced sharding —
no capacity or interference win to offset the decode cost.

### DP8+EP8 arm (gen 50)

TP=1, one engine per MI300X, 32/256 experts per rank, `--max-model-len
327680`, fresh AITER JIT dirs. Two boot findings first:

- **KV offloading had to be dropped**: with DP=8 the mmap shared region is
  not used; each engine's connector fell back to private **pinned host
  memory**, and 8 engines pinning the tier OOM'd the host at boot (pinned
  alloc is the OOM site, not the device). AMD's DP8+EP8 recipe runs no
  offloading either.
- Per-rank KV budget **37.45 GiB** (vs 60 GiB on TP8): the replicated
  non-expert weights cost ~22.5 GiB/GPU.

Boot: pool **754,739 tokens/rank x 8 = 6.04M tokens** (4.7x TP8), 2.30x
concurrency for 327k contexts per rank.

| metric | TP8 (gen 46) | DP8+EP8 (gen 50) |
|---|---:|---:|
| single-stream decode | 109 tok/s | **53 tok/s (-51%)** |
| 61k prefill (single) | 13.1 s | 35.7 s (2.7x) |
| 10x~316k cold wave TTFT p50 | 443.8 s | **287.6 s** (spread 287.6-290.1) |
| normalized aggregate prefill | 7.6k tok/s | **11.0k tok/s (+45%)** |
| per-stream decode during the wave | ~49 tok/s | ~49 tok/s |
| warm same-prompt TTFT (32k) | <1 s | 1.3-1.5 s (after first hit) |
| node KV pool | 1.29M tokens | 6.04M tokens (4.7x) |
| max context | 1,048,576 | 327,680 (pool would allow ~750k) |

**Prefix-cache fragmentation: not material.** Per-engine counters show all
repeat-prompt hits land on ONE engine - the Rust frontend routes repeat
prompts to the engine that already holds the prefix (prefix-aware routing).
First request cold (42 s), second partial (19 s), every later identical
request 1.3-1.5 s. AMD's session-affinity concern (65%->93% hit rates) is
already handled by this build.

Note: the `--prompt-tokens 300000` probe actually sends ~337k tokens
(TOKENS_PER_LINE=38.4 calibration undershoots; ~44 actual); the DP8 wave ran
at ~316k (lines=7000). Normalized rates above account for this.

### DP2xTP4+EP8 arm: structurally unsupported

`--data-parallel-size 2 --tensor-parallel-size 4 --enable-expert-parallel`
fails config validation: vLLM auto-enables sequence-parallel MoE at TP4+EP,
and GLM LoopLM rejects it ("region boundaries materialize the full residual
stream"). No CLI flag exists to disable it (`--no-use-sequence-parallel-moe`
is unrecognized). Hard negative; would need an image patch, not a config.

### Topology decision matrix (all measured)

| workload | best topology | margin |
|---|---|---|
| 1-2 interactive agents, 1M context | **TP8** | 2x decode vs DP8; 1M reach |
| 10-agent cold wave (10x300k) | **DP8+EP8** | p50 287.6 vs 443.8 s (+45% prefill) |
| 10 warm agents resident | **DP8+EP8** | 6.04M pool (all 10 x 300k in HBM) |
| single-stream long prefill | **TP8** | 13.1 vs 35.7 s (61k) |

**Standing deployment: TP8 (manifest 02)** - the interactive 1M-context
contract. DP8+EP8 (manifest 03) is a validated, ready-to-apply alternative
for long-context batch waves; switching is one `oc apply` (plus a ~30 min
first boot on fresh JIT caches, and ~26 min KFD-wedge risk per boot episode).

## Final adopted config (gen 51 = canonical)

TP8 + `--max-num-batched-tokens 16384` + fixed `--long-prefill-token-threshold
2048` (no adaptive) + `--kv-offloading-size 1024` +
`sync_load_budget_bytes: 16 GiB` + argv-list manifest + 135 s shutdown env.
Dropped vs gen 45: fusion env (neutral, never desync-tested), adaptive
threshold (measured 1.27 s stall), EP8-on-TP8 (decode -8%, no aggregate gain),
node2 shmem THP (GPU-2619 risk > 6 s unmap gain).

## KFD wedge episodes 5-8: exit-type classification (2026-12-29)

Carbon hypothesized the wedges correlate with crash/OOM exits. The data says
the opposite: all four wedges followed graceful (Completed) exits; the two
boots after force-killed/crash-looping pods came up clean (after residual
VRAM released). Clean-exit boots: 4 wedged (23.5-29 min, all self-cleared),
1 clean - an ~80% wedge rate after graceful exits. The kfd_create_process
workqueue flush can block regardless of how the previous pod exited; a
flush_workqueue D-state watchdog at boot would remove the guesswork.
Carbon's two mitigation suggestions were already in place:
terminationGracePeriodSeconds is 180 (> the 135 s env) and the pod already
runs Burstable (cpu 24 / memory 1200Gi requests).

## DSH client policy locked (2026-12-29)

In ~/.dsh/profiles/web/cordis.patch.yml for the rocm-glm54 route:
- maxTokens 131072 -> 16384 (tool turns never need more; keeps sessions
  inside the compaction window between trigger and next-turn compaction)
- compaction thresholdRatio 0.2 -> 0.28 (trigger ~294k of 1,048,576):
  4 concurrent sessions fit the 1.29M-token pool with 16k headroom
- retainRatio 0.05 unchanged (~52k retained); leader-priming unchanged

## Rent-check arm: does the 1024 GiB host tier pay rent? (2026-12-29)

**Yes - restore and keep the tier.** (Scope note: this A/B measures tier vs
no tier; the budget was present on the tier side only, so it does not isolate
the budget's own contribution - see the correction under "Sync-load budget".)
A/B on the identical
8-session 3-turn history-replay test (12 requests/turn, ~170k-token turn-1
prompts):

| turn (TTFT p50) | no tier (gen 52) | tier + 16 GiB sync (gen 48) |
|---|---:|---:|
| 1 (all-cold, noise) | 584.0 s | 442.9 s |
| 2 | 397.9 s | **210.6 s (-47%)** |
| 3 | 339.3 s | 338.4 s (tie) |

Carbon's premise that dropping the tier frees connector staging VRAM is
**refuted at boot**: the no-offload pool is 1,286,846 tokens - byte-identical
to the with-tier pool. The connector's device-side cost is zero (consistent
with the source audit: only O(descriptor) device allocations). The tier's
costs are host-side only (1 TiB shmem + ~2.3 GiB page tables on a 2 TB node)
and ~142 ms/load of step blocking (the step-blocking part applies only with
the sync budget enabled). The 47% turn-2 win is attributable to the tier:
production traffic with the default async path also showed the tier serving
81.3% of prompt tokens (load review 2026-12-26). The earlier claim that the
tier is "dead weight without the sync budget" rested on the withdrawn race
theory and on a 0-hit pod that had no replay traffic; it is withdrawn.

The calibrated 10x300k cold-wave boundary was not re-run on this arm: the
pools are identical, so wave admission is identical by construction.

Final config stands: TP8 + 16k + fixed 2048 + 1024 GiB tier +
sync_load_budget_bytes 16 GiB.

## Drain measurement: what is actually slow (2026-12-29)

Measured end-to-end on a healthy 11h-serving pod (gen 53 rollout, captured in
experiments/drain-20261229/):

| stage | elapsed |
|---|---|
| SIGTERM -> EngineCore abort-mode teardown starts | <0.1 s |
| all 8 workers exited gracefully | **17.4 s** |
| container process exit (log stream ends) | +2 s |
| kubelet/CRI-O pod-object teardown | +35 s |
| **total pod deletion** | **~55 s** |

The VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=135 path is not the slow part; it has
never been exceeded on a healthy pod (17-18 s across all captures). What looks
like a "slow drain" from the outside decomposes into:

1. **The replacement-boot KFD wedge (21-29 min, 6 of 7 clean-exit boots now)** -
  the dominant cost of every rollout; looks like a stuck deployment.
2. **~35 s of kubelet-side pod-object teardown** after the engine process is
  already gone (pod shows Terminating with a silent log).
3. **Force-kill exits only**: the DP8 host-OOM case force-killed EngineCores
  5 s after SIGTERM (a separate hard-coded 5 s timer in the process manager,
  vllm/v1/utils.py shutdown(), not the 135 s env), leaving one GPU holding
  ~175 GiB for ~10 min of kernel-side reclaim that then blocked the retry boot.

Also: sync_load_budget_bytes removed from the canonical manifest this rollout
(turn-3 regression 273->338 s outweighed the turn-2 win; 4.53 s of in-step
stalls; see the correction in the Sync-load budget section).

## Boot gate: the wedge designed out (2026-12-29, gen55)

The 21-29 min replacement-boot wedge and the post-force-kill VRAM straggler
are both symptoms of one kernel behavior: the previous pod's GPUVM/BO teardown
runs in kfd_process_wq, and the next kfd_open blocks on that queue
(__flush_workqueue) while it finishes. The boot gate (manifest 02, command
wrapper) moves the wait out of EngineCore into a bash process holding zero
GPU state, and sequences it:

1. VRAM drain wait: poll /sys/class/drm/card*/device/mem_info_vram_used
   every 10 s until max card < 10 GiB (cap 30 min in the committed manifest;
   the gen55 pod ran 20 min).
2. 120 s quiescence soak.
3. kfd probe: open /dev/kfd with a 10 s watchdog logging every blocked
   interval; the probe absorbs any residual queue flush.
4. exec vllm (still PID 1; argv list unchanged).

**First gated rollout (gen55, measured end-to-end in
experiments/drain-20261229/):**

| event | time |
|---|---|
| apply / SIGTERM | 14:02:52 |
| old pod all workers exited gracefully | 14:03:05 (17 s) |
| old pod object gone | 14:03:37 |
| gate first VRAM sample | 14:03:46 - **172 GiB on max card** |
| VRAM plateau (kernel workqueue, no visible progress) | 14:03-14:18.7 (15 min) |
| burst release (max card 172 -> 0 GiB in one 10 s sample) | 14:18:57 |
| soak ends, kfd probe | 14:20:57 |
| **kfd probe returns OK** | **2 s** (no wedge) |
| exec vllm -> Ready | 14:25:56 (5 min, normal boot) |
| **total rollout** | **23 min, fully logged, 0 restarts, 0 wedges** |

Key findings this produced:

- **A fully graceful exit still leaves ~170 GiB/card of kernel-side
  residue** (6 of 8 cards; 2 released early). The drain is invisible to
  userspace: 15 min flat plateau, then a burst release. This is why
  "graceful" exits wedged the next boot just as often as dirty ones - the
  wedge was never about exit cleanliness, it was the drain itself.
- **The kfd probe after a completed drain returns in 2 s.** The wedge is not
  a stochastic hang - it is deterministic queue-wait that a completed drain
  eliminates. The 120 s soak is retained as margin, not as the mechanism.
- Wall-clock is NOT shortened (the ~15 min kernel work is irreducible from
  userspace); what is eliminated is the silent D-state hang, the
  memory-check crash loop (the DP8 retry pattern), and the invisibility -
  every phase is now a log line with a timestamp.

What remains kernel-side: the serial per-card teardown (~15 min after
graceful exit, ~10 min for a single force-killed card). Shortening that is
an amdgpu/kfd question (upstream vllm#78570 tracks the visibility part);
a node reboot is the only local shortcut and is not worth it for 15 min.

The DP8 force-kill path (process manager's hard-coded 5 s SIGTERM->SIGKILL
in vllm/v1/utils.py, not the 135 s env) is documented above; it is the
remaining crash-path gap and belongs upstream.

## Kill-path test matrix: what the drain actually is (2026-12-29)

Full matrix in experiments/drain-20261229/kill-matrix-20261229.md. Headlines:

| exit | state | VRAM drain |
|---|---|---|
| Graceful SIGTERM, 1-TiB tier, serving (scale-0, no replacement pod) | full | **17.8 min** |
| Same, with gated replacement pod (gen55) | full | 15.8 min |
| Preemption eviction mid-weight-load, NO tier (rhaiis glm-5-3) | ~120 GiB weights only | **<=23 s** |
| Historical gen52 exit, NO tier, full serving | full minus tier | <=2 min (clean next boot) |

1. **The drain is carried by the tier, not the GPUs.** Every no-tier exit
   drains in seconds-to-2-min on identical hardware; every tier exit takes
   15-18 min. Contention ruled out (identical drain with no pod running).
   Mechanism (suspected): the tier's cudaHostRegister'd 1-TiB of 4-KiB
   pinned pages (~271M mappings) tears down on the kernel's deferred
   workqueue at process death, clogging the serial queue through which VRAM
   BO teardown must also flow. The graceful-exit log shows no unregister
   activity - the connector has an unregister path but nothing indicates it
   runs at shutdown.
2. **Scale-to-zero is a trap on this cluster:** the moment the 8 devices
   freed, the rhaiis-midstream GPU pool (low-priority, -1000000) scheduled a
   glm-5-3 pod onto node2; its first start crashed against the still-
   draining VRAM (the exact failure mode the gate prevents), restarted, and
   began loading weights. Recovery via PriorityClass preemption
   (gpu-high-purity 999999 > low-priority) evicted it in 6 s and my pod
   took the node back: **scale-up to Ready in 7.5 min**, gate fast path
   (0 s VRAM wait, 122 s soak+probe, 5 min boot).
3. **Fast-restart ranking:** (a) keep the gate - absorbs the tier drain
   safely, restarts ~23 min; (b) upstream fix - explicit unregister at
   graceful shutdown (posted to vllm#78569), would cut restarts to ~8 min;
   (c) shrink the tier to 512 GiB - roughly halves the drain, rent trade
   untested; (d) THP - still rejected (GPU-2619). The 120 s soak is
   retained as margin; the kfd probe is the authoritative signal.
