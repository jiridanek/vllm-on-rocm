#!/usr/bin/env python3
"""Measure in-overlap decode during one long uncached prefill.

Legacy prefill_interference.py reports completion_tokens/(last_chunk - first_chunk).
With a short max_tokens budget the decode ends after the prefill and then bursts,
so that whole-stream number is not an in-overlap rate.

This probe starts a long decode first, waits for 20 SSE chunks, then starts a
~61k-token prefill. It uses /metrics to locate the window where the big request
is actually running, and reports:
  * generation tokens/s over that window (from vllm:generation_tokens_total),
  * per-chunk gap stats while the prefill is running,
  * explicit contamination/validity flags.

The endpoint must be idle before each measured run. The only requests during a
valid measurement are the probe's decode and its one-token big request. If more
than two requests are running, or any request is waiting, the row is marked
contaminated instead of being silently reported as clean.
"""
from __future__ import annotations

import argparse
import json
import ssl
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

M_RUNNING = "vllm:num_requests_running"
M_WAITING = "vllm:num_requests_waiting"
M_GEN = "vllm:generation_tokens_total"
M_PROMPT = "vllm:prompt_tokens_total"


def filler(lines):
    return chr(10).join(
        "Record %05d: the quick brown fox jumps over the lazy dog while logging event %d."
        % (i, i * 7919 % 104729) for i in range(lines)
    )


def metric_sum(text, name):
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        if len(line) > len(name) and line[len(name)] not in "{ ":
            continue
        try:
            total += float(line.rsplit(" ", 1)[-1])
            found = True
        except ValueError:
            pass
    return total if found else None


def fetch_metrics(ctx, url, timeout=1.5):
    """Return metrics only when every required series is present."""
    try:
        with urllib.request.urlopen(url, timeout=timeout, context=ctx) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return None
    values = {
        "running": metric_sum(text, M_RUNNING),
        "waiting": metric_sum(text, M_WAITING),
        "generation_tokens": metric_sum(text, M_GEN),
        "prompt_tokens": metric_sum(text, M_PROMPT),
    }
    if any(v is None for v in values.values()):
        return None
    return values


def wait_idle(ctx, metrics_url, timeout, quiet_s=5.0, poll_s=0.5):
    """Wait for zero running/waiting and a stable generation counter."""
    start = time.monotonic()
    stable_since = None
    last_gen = None
    last_metrics = None
    while time.monotonic() - start < timeout:
        m = fetch_metrics(ctx, metrics_url)
        now = time.monotonic()
        if m is None:
            stable_since = None
            last_gen = None
        elif (m["running"] or 0.0) > 0.0 or (m["waiting"] or 0.0) > 0.0:
            stable_since = None
            last_gen = None
            last_metrics = m
        elif last_gen is None or m["generation_tokens"] != last_gen:
            last_gen = m["generation_tokens"]
            stable_since = now
            last_metrics = m
        elif now - stable_since >= quiet_s:
            return True, {"wait_s": round(now - start, 2), "metrics": m}
        time.sleep(poll_s)
    return False, {"wait_s": round(time.monotonic() - start, 2),
                   "last_metrics": last_metrics,
                   "reason": "timeout" if last_metrics is not None else "metrics unavailable"}


def percentile(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


class Sampler(threading.Thread):
    def __init__(self, ctx, metrics_url, interval):
        super().__init__(daemon=True)
        self.ctx = ctx
        self.metrics_url = metrics_url
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []
        self.phase = "none"
        self.misses = 0

    def run(self):
        while not self.stop_event.is_set():
            m = fetch_metrics(self.ctx, self.metrics_url)
            if m is None:
                self.misses += 1
            else:
                m["t"] = time.monotonic()
                m["phase"] = self.phase
                self.samples.append(m)
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


def stream_chat(ctx, url, key, model, prompt, max_tokens, timeout,
                on_chunk=None, error_event=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    started = time.monotonic()
    deadline = started + timeout
    times = []
    usage = None
    err = None
    http_status = None
    try:
        with urllib.request.urlopen(
                req, timeout=min(timeout, 60.0), context=ctx) as resp:
            http_status = getattr(resp, "status", None)
            for raw in resp:
                if time.monotonic() > deadline:
                    raise TimeoutError("overall stream deadline exceeded")
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning") or ""
                if piece:
                    now = time.monotonic()
                    times.append(now)
                    if on_chunk:
                        on_chunk(len(times), now)
    except Exception as exc:
        err = repr(exc)[:300]
        if error_event is not None:
            error_event.set()
    ended = time.monotonic()
    return {
        "start": started,
        "end": ended,
        "times": times,
        "usage": usage,
        "http_status": http_status,
        "err": err,
        "ttft": (times[0] - started) if times else None,
    }


def total_summary(rec):
    usage = rec.get("usage") or {}
    n = usage.get("completion_tokens")
    dur = (rec["times"][-1] - rec["times"][0]) if len(rec["times"]) > 1 else 0.0
    gaps = [rec["times"][i] - rec["times"][i - 1]
            for i in range(1, len(rec["times"]))]
    return {
        "completion_tokens": n,
        "chunks": len(rec["times"]),
        "ttft_s": round(rec["ttft"], 3) if rec["ttft"] is not None else None,
        "decode_s": round(dur, 3),
        "total_tps_including_tail": (
            round((n - 1) / dur, 2) if n is not None and n > 1 and dur > 0 else None),
        "total_s": round(rec["end"] - rec["start"], 2),
        "gap_p50_s": round(percentile(gaps, 50), 4) if gaps else None,
        "gap_p95_s": round(percentile(gaps, 95), 4) if gaps else None,
        "gap_max_s": round(max(gaps), 4) if gaps else None,
        "err": rec["err"],
    }


def analyze_overlap(rec, big, samples, min_stall_s, gap_factor, baseline_gap_s):
    """Analyze the window where metrics show both requests are running."""
    errors = []
    big_usage = big.get("usage") or {}
    big_prompt_tokens = big_usage.get("prompt_tokens")
    big_completion_tokens = big_usage.get("completion_tokens") or 0
    if big.get("http_status") not in (200, None):
        errors.append("big HTTP status %s" % big.get("http_status"))
    if big["err"]:
        errors.append("big request error: " + big["err"])
    if rec["err"]:
        errors.append("decode request error: " + rec["err"])
    if not big_prompt_tokens:
        errors.append("big response usage has no prompt_tokens")
    if big_prompt_tokens is not None and big_prompt_tokens < 1000:
        errors.append("big prompt unexpectedly small: %s" % big_prompt_tokens)
    if rec["end"] < big["end"]:
        errors.append("decode ended before big request; increase --max-tokens")

    big_start = big["start"]
    big_end = big["end"]
    threshold = max(min_stall_s, gap_factor * baseline_gap_s)
    in_big_window = [s for s in samples if big_start <= s["t"] <= big_end]
    running2 = [s for s in in_big_window if s["running"] >= 2.0]
    if not running2:
        errors.append("no metrics sample with both requests running")
    overlap_start = running2[0]["t"] if running2 else None
    window = ([s for s in in_big_window if s["t"] >= overlap_start]
              if overlap_start is not None else [])
    metrics_complete = (
        len(window) >= 2
        and all(s["generation_tokens"] is not None for s in window)
    )
    if not metrics_complete:
        errors.append("insufficient metrics samples in overlap window")

    max_running = max([s.get("running") or 0.0 for s in window], default=None)
    max_waiting = max([s.get("waiting") or 0.0 for s in window], default=None)
    contaminated = False
    contamination = []
    if max_running is not None and max_running > 2.0:
        contaminated = True
        contamination.append("max running %.0f > 2" % max_running)
    if max_waiting is not None and max_waiting > 0.0:
        contaminated = True
        contamination.append("max waiting %.0f > 0" % max_waiting)

    times = rec["times"]
    before = [t for t in times if overlap_start is not None and t < overlap_start]
    in_chunks = [t for t in times if overlap_start is not None and overlap_start <= t <= big_end]
    prev_t = before[-1] if before else None
    zero_chunk_overlap = overlap_start is not None and len(in_chunks) == 0
    gaps = []
    if overlap_start is not None:
        for i, t in enumerate(times):
            if overlap_start <= t <= big_end and i > 0:
                gaps.append(t - times[i - 1])
    first_gap = None
    if in_chunks and prev_t is not None:
        first_gap = in_chunks[0] - prev_t

    tokens_raw = None
    tokens_net = None
    span = None
    tps = None
    if metrics_complete:
        tokens_raw = window[-1]["generation_tokens"] - window[0]["generation_tokens"]
        tokens_net = max(0.0, tokens_raw - big_completion_tokens)
        span = window[-1]["t"] - window[0]["t"]
        tps = tokens_net / span if span > 0 else None
        if tps is None:
            errors.append("metrics span is zero")

    valid = not errors and not contaminated
    result = {
        "valid": valid,
        "valid_overlap": overlap_start is not None,
        "contaminated": contaminated,
        "contamination": contamination,
        "errors": errors,
        "big_prompt_tokens": big_prompt_tokens,
        "big_completion_tokens": big_completion_tokens,
        "big_total_s": round(big_end - big_start, 3),
        "big_ttft_s": round(big["ttft"], 3) if big["ttft"] is not None else None,
        "decode_ended_before_big_end": rec["end"] < big_end,
        "zero_chunk_overlap": zero_chunk_overlap,
        "chunks_in_overlap": len(in_chunks),
        "metrics_max_running": max_running,
        "metrics_max_waiting": max_waiting,
        "metrics_window_start_s_after_big_start": (
            round(overlap_start - big_start, 3) if overlap_start is not None else None),
        "overlap_window_s": (
            round(big_end - overlap_start, 3) if overlap_start is not None else None),
        "threshold_s": round(threshold, 4),
        "first_stall_gap_s": round(first_gap, 3) if first_gap is not None else None,
        "chunk_gap_p50_s": round(percentile(gaps, 50), 4) if gaps else None,
        "chunk_gap_p95_s": round(percentile(gaps, 95), 4) if gaps else None,
        "chunk_gap_max_s": round(max(gaps), 4) if gaps else None,
        "in_overlap_tokens_metrics_raw": tokens_raw,
        "in_overlap_tokens_metrics_net": tokens_net,
        "metrics_span_s": round(span, 3) if span is not None else None,
        "in_overlap_tps_metrics": round(tps, 2) if tps is not None else None,
        "metrics_samples_in_window": len(window),
        "sampler_misses_total": None,
    }
    return result


def phase_samples(sampler, phase, since_t):
    return [s for s in sampler.samples if s.get("phase") == phase and s["t"] >= since_t]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com/v1")
    ap.add_argument("--key-file", default="/tmp/glm54-api-key.txt")
    ap.add_argument("--model", default="zai-org/GLM-5.4-FP8")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="decode budget; must outlive the big prefill")
    ap.add_argument("--baseline-max-tokens", type=int, default=1024)
    ap.add_argument("--wait-chunks", type=int, default=20)
    ap.add_argument("--big-lines", type=int, default=2700)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--baseline-reps", type=int, default=1)
    ap.add_argument("--wait-idle", type=float, default=1800.0)
    ap.add_argument("--idle-quiet-s", type=float, default=5.0)
    ap.add_argument("--min-stall-s", type=float, default=0.10)
    ap.add_argument("--gap-factor", type=float, default=4.0)
    ap.add_argument("--metrics-interval", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    key = Path(args.key_file).read_text().strip()
    ctx = ssl.create_default_context()
    url = args.base_url.rstrip("/") + "/chat/completions"
    metrics_url = args.base_url.rstrip("/")
    if metrics_url.endswith("/v1"):
        metrics_url = metrics_url[:-3]
    metrics_url += "/metrics"

    ok, idle_info = wait_idle(ctx, metrics_url, args.wait_idle, args.idle_quiet_s)
    if not ok:
        print("ERROR: endpoint not idle/stable:", json.dumps(idle_info), flush=True)
        raise SystemExit(2)

    decode_text = (
        "Write an extremely detailed technical essay about the history of computer "
        "architecture, from vacuum tubes to modern accelerators. Cover at least "
        "twenty distinct milestones, explain why each mattered, and keep writing "
        "until you have used at least 6000 words. Do not stop early.\n"
    )
    big_text = filler(args.big_lines) + chr(10) + "Reply with the single word: done."

    sampler = Sampler(ctx, metrics_url, args.metrics_interval)
    sampler.start()
    baseline = []
    prefill_rows = []
    any_invalid = False

    try:
        for rep in range(args.baseline_reps):
            if rep > 0:
                ok, idle_info = wait_idle(
                    ctx, metrics_url, args.wait_idle, args.idle_quiet_s)
                if not ok:
                    print("ERROR: endpoint not idle before baseline rep", rep, flush=True)
                    raise SystemExit(2)
            sampler.phase = "baseline-%d" % rep
            t_start = time.monotonic()
            rec = stream_chat(
                ctx, url, key, args.model,
                "[overlap-baseline %s] " % uuid.uuid4().hex[:8] + decode_text,
                args.baseline_max_tokens, args.timeout)
            s = total_summary(rec)
            s["rep"] = rep
            s["kind"] = "baseline"
            bx = phase_samples(sampler, sampler.phase, t_start)
            s["metrics_max_running"] = max(
                [x.get("running") or 0.0 for x in bx], default=None)
            s["metrics_max_waiting"] = max(
                [x.get("waiting") or 0.0 for x in bx], default=None)
            baseline.append(s)
            print("baseline", json.dumps(s), flush=True)
            if rec["err"]:
                print("ERROR in baseline:", rec["err"], flush=True)
                any_invalid = True
            if (s["metrics_max_running"] or 0) > 1 or (s["metrics_max_waiting"] or 0) > 0:
                print("WARNING: baseline contaminated; row will not be clean", flush=True)
                any_invalid = True

        p50s = [x["gap_p50_s"] for x in baseline if x.get("gap_p50_s")]
        baseline_gap_s = statistics.median(p50s) if p50s else 0.03

        for rep in range(args.reps):
            # The initial wait gates the whole run; do not open a new idle
            # window between baseline and the first prefill rep (other clients
            # can steal it). Rows self-report contamination, and rep 0 starts
            # immediately after the baseline.
            if rep > 0:
                ok, idle_info = wait_idle(
                    ctx, metrics_url, args.wait_idle, args.idle_quiet_s)
                if not ok:
                    print("ERROR: endpoint not idle before with_prefill rep", rep,
                          flush=True)
                    raise SystemExit(2)
            reached = threading.Event()
            decode_failed = threading.Event()
            dec_box = {}

            def on_chunk(n, _now, event=reached, target=args.wait_chunks):
                if n >= target:
                    event.set()

            sampler.phase = "with_prefill-%d" % rep
            t_start = time.monotonic()

            def run_decode():
                dec_box.update(stream_chat(
                    ctx, url, key, args.model,
                    "[overlap-decode %s] " % uuid.uuid4().hex[:8] + decode_text,
                    args.max_tokens, args.timeout,
                    on_chunk=on_chunk, error_event=decode_failed))

            dth = threading.Thread(target=run_decode, daemon=True)
            dth.start()
            deadline = time.monotonic() + min(args.timeout, 120.0)
            while not reached.is_set() and time.monotonic() < deadline:
                if decode_failed.is_set() or not dth.is_alive():
                    break
                reached.wait(0.1)
            if not reached.is_set():
                print("ERROR: decode did not reach %d chunks: %s"
                      % (args.wait_chunks, dec_box.get("err") or "still running"),
                      flush=True)
                any_invalid = True
                dth.join(timeout=5)
                break
            big_box = {}

            def run_big():
                big_box.update(stream_chat(
                    ctx, url, key, args.model,
                    "[overlap-big %s] " % uuid.uuid4().hex[:8] + big_text,
                    1, args.timeout))

            bth = threading.Thread(target=run_big, daemon=True)
            bth.start()
            bth.join(timeout=args.timeout + 30.0)
            if bth.is_alive():
                print("ERROR: big request did not finish within deadline", flush=True)
                any_invalid = True
            dth.join(timeout=args.timeout + 30.0)
            if dth.is_alive():
                print("ERROR: decode request did not finish within deadline", flush=True)
                any_invalid = True
            if bth.is_alive() or dth.is_alive():
                break
            big = big_box
            rec = dec_box
            row = total_summary(rec)
            row.update(analyze_overlap(
                rec, big, phase_samples(sampler, sampler.phase, t_start),
                args.min_stall_s, args.gap_factor, baseline_gap_s))
            row["rep"] = rep
            row["kind"] = "with_prefill"
            row["sampler_misses_total"] = sampler.misses
            row["raw"] = {
                "decode": rec,
                "big": big,
                "metric_samples": phase_samples(sampler, sampler.phase, t_start),
            }
            prefill_rows.append(row)
            print("with_prefill", json.dumps({k: v for k, v in row.items() if k != "raw"}),
                  flush=True)
            if not row["valid"]:
                any_invalid = True
    finally:
        sampler.stop()

    output = {
        "args": vars(args),
        "metrics_url": metrics_url,
        "idle_before_start": idle_info,
        "baseline_gap_median_s_used": baseline_gap_s,
        "baseline": baseline,
        "with_prefill": prefill_rows,
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(output, indent=2))
        print("wrote", args.output_json)

    valid_rows = [r for r in prefill_rows if r.get("valid")]
    if valid_rows:
        print("VALID in_overlap_tps=%s chunk_gap_p50=%s chunk_gap_p95=%s" % (
            [r.get("in_overlap_tps_metrics") for r in valid_rows],
            [r.get("chunk_gap_p50_s") for r in valid_rows],
            [r.get("chunk_gap_p95_s") for r in valid_rows]))
    else:
        print("NO VALID in-overlap rows")
        any_invalid = True
    if any_invalid:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
