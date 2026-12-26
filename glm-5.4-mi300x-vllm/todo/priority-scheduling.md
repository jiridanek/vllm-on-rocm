# `--scheduling-policy priority` + per-request `priority`

**Status:** untested · **Priority:** P2 · **Lever:** server flag + client field

**Evidence:** vLLM 0.34 `SchedulerConfig` and chat protocol `priority` field; `../docs/load-scaling-evaluation-2026-12-26.md`

## Hypothesis

Interactive turns queue behind background subagent and timeline-report requests. If vLLM schedules by request priority (lower value first), an interactive turn can overtake queued background work. This is a single-replica approximation of llm-d fairness.

## Experiment

1. Set `--scheduling-policy priority`. Verify the deployed Rust frontend forwards the request `priority` field (the Python chat protocol has it; the Rust path is unverified).
2. Send an interactive and several low-priority long requests through the API directly and confirm order. Then wire priority into DSH (it does not send the field today).
3. Measure interactive turn latency and token throughput with priority vs today.

## Pass criteria

- the high-priority turn is scheduled before queued low-priority work
- no starvation/hang of low-priority work
- DSH actually sends the field

## Notes

- With no priority sent, everything is 0 and FCFS applies; the flag alone changes nothing.
- Does not stop an already-running prefill from sharing step time.
- Server default remains `fcfs`.
