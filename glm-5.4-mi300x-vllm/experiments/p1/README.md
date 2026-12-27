# P1 experiment runbook: GLM-5.4 prefill-storm mitigation (prepared 2026-12-27)

**Applied 2026-12-27.** Read [RESULTS-2026-12-27.md](RESULTS-2026-12-27.md) for
what happened, the measurements and the verdicts. The Deployment is at
generation 29 (pod `glm-5-4-65bf6c89fb-zjx86`):
`--limit-mm-per-prompt '{"image": 10, "video": 1}'`,
`--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive`
and `--max-num-queued-reqs 16`. The DSH prompt-context cap is merged into the
live web profile (preset `ptc`; new sessions). The queue alert is live.
This file is the original procedure; the status table below is current.

State at preparation (the baseline): Deployment `glm-5-4`, pod
`glm-5-4-5b9797f9db-thr97`, 1/1 Ready, 0 restarts; 0 running / 0 waiting
(idle); live args equal the vision manifest exactly; `--max-num-batched-tokens
8192`, no `--long-prefill-token-threshold`, no `--max-num-queued-reqs`.

## Baseline taken at preparation (idle)

2026-12-27 01:43-01:45Z, pod idle (0 running / 0 waiting), 4 reps:

- baseline decode 128 tokens: 221.7-224.7 tok/s, TTFT 0.68-0.73 s
- with a 61,079-token uncached prefill: **3 of 4 decode streams fell to 12.6 tok/s**
  (17.8x) on the legacy whole-stream metric; 1 of 4 waited for the prefill
  (TTFT 10.11 s) and then decoded at 222.2 tok/s. These are not in-overlap
  rates; see the Arm A measurement caveat in RESULTS.
- Raw: `baseline-prefill-4rep-2026-12-27.json` (in this directory).
- Do not trust the median with 2 reps: an earlier 2-rep run had one slow and
  one queued stream, and the median reported a misleading 1.1x. Read every rep.

## P1 status at a glance

| P1 item | Lever | Artifact | State 2026-12-27 |
| --- | --- | --- | --- |
| long-prefill-token-threshold | server flag + restart | `arm1-long-prefill-threshold.yaml` | **applied gen 28, kept in gen 29**. Corrected probe on arm A+B: **2.68 tok/s in-overlap** vs 113.11 same-prompt baseline (whole-stream 81.04 was tail-biased); chunk p50 0.697 s. <=2x target not met; cadence rose ~1.7-1.9x on the old unsynced comparison. |
| max-num-queued-reqs | server flag + restart | `arm2-on-arm1-max-num-queued-reqs.yaml` (standalone `arm2-max-num-queued-reqs.yaml` not applied) | **applied gen 29** - pass: 16x200 / 8x503 at 0.45 s in the 24-burst |
| prompt-context cap | DSH client config | `dsh-compaction-cap.patch.yml` | **applied** via a `preset-ptc` override (new sessions) |
| host-tier miss diagnosis | read-only metrics | `../../tests/host_tier_probe.py` | 42 samples run 02:21-02:28Z during arm A; no storm, diagnosis open |
| wait alert | monitoring rule | `manifests/07-monitoring.yaml` `GLM54QueueBacklog` | **yes** (live since 01:45Z) |

## Rules of engagement

- One variable per restart. Do not combine arms until each has passed alone.
  What actually happened: arm A was measured alone and kept as a partial
  result, then arm B was applied on top in the next restart (gen 29).
- Each restart costs 4-40+ min (KFD boot wedge; arm B apply->Ready was 40m12s)
  and drops the 1024 GiB host prefix tier, so expect a cold-prefix storm after
  boot.
- Do not restart a pod in the KFD wedge; wait (README, Boot stalls: KFD
  workqueue wedge). Use `oc rollout status` or watch the logs. The 2026-12-27
  arm B boot wedged for 34m47s and self-resolved; the old 25-minute budget was
  exceeded - see RESULTS for the drain check.
- Record the result in the matching `../../todo/*.md` file. A failed arm goes
  into the README's What did not work section.

## Arm A - `--long-prefill-token-threshold` (restart)

Artifact: `arm1-long-prefill-threshold.yaml` = the vision manifest plus
`--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive`.
Validated with `oc apply --dry-run=client`; only the added lines differ from
the base manifest.

```
oc get deploy -n jdanek glm-5-4 -o yaml > /tmp/glm54-before-arm1.yaml
oc apply -f experiments/p1/arm1-long-prefill-threshold.yaml
oc rollout status deployment/glm-5-4 --timeout=45m
```

While booting: the pod is Recreate; if `tp:0` never appears, it may be the
KFD wedge (wait, do not bounce). After Ready:

```
oc get deploy -n jdanek glm-5-4 -o jsonpath='{...args[0]}' | grep long-prefill
python3 tests/prefill_overlap_probe.py --baseline-reps 1 --reps 2 \
  --output-json /tmp/p1-arm1-overlap.json
# optionally, in parallel:
python3 tests/host_tier_probe.py --duration 1800 --interval 10 --out /tmp/p1-arm1-hosts.jsonl
```

Pass (see `../../todo/long-prefill-token-threshold.md`): the in-overlap
decode rate improves while ITL tails drop, with no idle-time throughput
regression. Rollback: `oc apply -f manifests/02-deployment-1m-fp8-vision.yaml`
and wait through the same boot cycle.

## Arm B - `--max-num-queued-reqs` (restart)

Artifact: `arm2-max-num-queued-reqs.yaml` = the vision manifest plus
`--max-num-queued-reqs 16` (8 running + 8 queued). What was actually applied
is `arm2-on-arm1-max-num-queued-reqs.yaml` (keeps the arm A flags), gen 29.

```
oc get deploy -n jdanek glm-5-4 -o yaml > /tmp/glm54-before-arm2.yaml
oc apply -f experiments/p1/arm2-max-num-queued-reqs.yaml
oc rollout status deployment/glm-5-4 --timeout=45m
# then send one simultaneous wave:
python3 tests/admission_probe.py --concurrency 24 --requests 24 --output-json /tmp/p1-arm2-admission.json
oc exec -n jdanek deploy/glm-5-4 -- sh -c 'curl -s localhost:8000/metrics | grep admission_rejections'
```

The probe sends 24 concurrent small requests. With the cap in place expect a
mix of HTTP 200 and fast HTTP 503 (the admission counter for
`max_num_queued_reqs` should rise); with the cap absent it will be all 200.
Pass: excess requests get 503 in <<1 s, admitted TTFT is better than the
unbounded case, and no 503s appear in a normal low-load window. Callers must
back off (DSH retryPolicy maxRetries is 50; see `client-retry-policy.md`).

## P1-3 - prompt/context cap (client only, no restart)

**Applied 2026-12-27 - the prepared approach was wrong, then the first
threshold caused compaction spam; both fixed.** `id: compaction-basic` is the
disabled host-plane row; the live plugin is the preset-owned row inside
`preset-ptc` (the web-app bundle disables the host row). The profile patch now
overrides the whole `preset-ptc` declaration with that nested plugin
configured. `dsh-compaction-cap.patch.yml` was rewritten to the actual
override; the pre-P1 backup is
`~/.dsh/profiles/web/cordis.patch.yml.bak-p1-2026-12-27`. Agents already
running keep the preset revision they started with; the cap applies to new
agents. See RESULTS-2026-12-27.md.

DSH's default trigger is `floor(min(W*0.8, W - O - B))` =
`min(838860, 1048576-131072-65536)` = 838,860 tokens for this route, so the
329K-token session never compacts. The prepared model policy sets
`thresholdRatio: 0.2` for `rocm-glm54` / `zai-org/GLM-5.4-FP8`: floor(209715)
tokens, about 210K. **The initial apply left retainRatio at 0.16 (146,800
retained); with ~114,950 tokens of fixed ptc prompt/tools overhead the floor is
261,750 > 209,715, so every step compacted a residual ~2,082-token span and
failed 'summary is not smaller than the shadowed content'. Fixed 11:37Z by
adding `retainRatio: 0.05` (retain = floor(917,504 * 0.05) = 45,875; expected
floor ~160,825, ~49k below the trigger).** Already-running agents keep the old
revision until reloaded/restarted; the fixed policy was not yet validated on a
fresh agent. Backups: `...bak-p1-2026-12-27-2` (0.2-only/0.06 versions).

After go-ahead: back up `~/.dsh/profiles/web/cordis.patch.yml`, append the
entry, let the web profile reload (HMR is enabled) or restart dsh web, then
watch one long session cross 210K: a compaction summary should appear and
`usage.totalTokens` should drop. Revert by removing the entry.
Caveat: each compaction is an extra summarization request to the same model;
test it on a low-traffic session.

## P1-4 - host-tier miss diagnosis (read-only)

Prepared and smoke-tested: `tests/host_tier_probe.py`. It polls the Route's
`/metrics` (no API key), prints per-interval rates and writes JSONL.

```
python3 tests/host_tier_probe.py --duration 3600 --interval 10 \
    --out /tmp/glm54-host-tier-2026-12-27.jsonl
```

It computes: external/prefix hit ratio from counter deltas, host vs device
cached tokens, async/sync lookup delay histograms, store/load bytes/s, plus
waiting/running/kv usage. Run it during the next storm or a controlled load.

Preliminary Prometheus read (22:35-23:05Z, step 30 s): the storm is
low-throughput intervals with waiting 5-14 and 0.6-11 gen tok/s; some
intervals have prompt=0, lookup=0 and load=0 (no host-tier traffic at all),
others show prompt spikes with ext-hit 1.0 or 0.2-0.45. Treat a hit ratio
derived from rate() only when queries > 0; a log line reading 0.0% may just
mean there was no lookup in that window. The script will distinguish
full tier vs deferred lookups vs no-traffic queueing.

## P1-5 - queue alert (applied)

`manifests/07-monitoring.yaml` now includes `GLM54QueueBacklog`:
`vllm:num_requests_waiting{namespace="jdanek", service="glm-5-4"} > 10` for 1m.
Applied 2026-12-27; `oc get prometheusrule -n jdanek glm-5-4` lists 4 alerts;
the expression evaluates successfully in Prometheus. Deployment object
unchanged (generation 27 before and after). A generation-collapse alert is
not added yet.
