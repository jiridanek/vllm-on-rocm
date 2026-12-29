# [vLLM] OffloadingConnector CPU tier: document sync_load_budget_bytes (opt-in same-step load) and that --kv-offloading-size is per DP rank

**Environment:** vLLM 0.34.1rc1.dev316+gd2bc78fe4 (ROCm), OffloadingConnector
via `--kv-offloading-size 1024` (1 TiB host tier), 8x MI300X, TP8.

## Correction (2026-12-29, after maintainer review)

My original framing ("async loads lose the race to prefill recompute") was
wrong and is withdrawn. An async hit does NOT race prefill: the scheduler
gives the request zero new tokens and parks it in `WAITING_FOR_REMOTE_KVS`
until the load completes (scheduler.py:1595 in our build; upstream lines cited
by @sohom-cs in the issue thread).

The "0 -> 25.7% hits" comparison I quoted was also not like-for-like: the
0-hit pod had only ever served distinct-context probes (10x300k, no replays),
so 0 external hits is the expected result for that traffic and says nothing
about the budget. The budget run was the first traffic on a fresh pod with an
empty tier, so tier carry-over does not explain its hits either. The only
genuine async-vs-budget comparison is two single warm-replay runs:

| warm replay, TTFT p50 | async only (budget 0) | budget 16 GiB |
|---|---:|---:|
| turn 2 | 234.4 s | 210.6 s |
| turn 3 | 272.8 s | 338.4 s |

One win and one loss across one run each: this does not establish a benefit
from the budget. The default of 0 is the right default, because a same-step
load holds up every running request (measured here: 4.53 s cumulative over 32
loads, ~142 ms each, on a local pinned tier).

## What remains actionable

1. **Docs: `--kv-offloading-size` is allocated per DP rank**, not shared
   across co-located DP engines. With `--data-parallel-size 8
   --kv-offloading-size 1024`, boot failed in
   `torch.zeros(..., pin_memory=True)` in the CPU offload worker: 8 x 1 TiB of
   page-locked memory on a ~2 TiB host. The docs only describe the TP split.
   Sharing one buffer per host is tracked in RFC #78261.
2. **Docs: `kv_connector_extra_config.sync_load_budget_bytes`** (default 0) is
   the opt-in knob for loading a hit within the same step. We could not find
   it documented; #73799 benchmarks budgets on TTFT / inter-token latency.

**Evidence:**
`experiments/baseline/results/gen48-realistic-traffic-syncbudget-20261228.json`
(budget run, fresh pod) and
`realistic-traffic-warm-20261228.json` (async-only run); DP8 boot logs with the
pinned-allocation traceback.

*Filed as [vllm-project/vllm#78569](https://github.com/vllm-project/vllm/issues/78569) on 2026-12-29; retitled to docs scope after maintainer review.*
