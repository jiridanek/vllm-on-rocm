#!/usr/bin/env python3
"""Streaming single-request benchmark for OpenAI-compatible vLLM endpoints.

Measures TTFT, prefill throughput, decode throughput, and total latency.
Use --base-url including the /v1 suffix.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def stream_chat(base_url, api_key, model, prompt, max_tokens, temperature, seed,
                timeout, reasoning_effort=None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=data, headers=headers
    )
    t0 = time.monotonic()
    first_token_at = None
    last_token_at = None
    usage = None
    chunks = 0
    text_parts = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_text = line[len("data:"):].strip()
                if payload_text == "[DONE]":
                    break
                try:
                    event = json.loads(payload_text)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning") or ""
                if piece:
                    now = time.monotonic()
                    if first_token_at is None:
                        first_token_at = now
                    last_token_at = now
                    chunks += 1
                    text_parts.append(piece)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    t_end = time.monotonic()
    if first_token_at is None:
        first_token_at = t_end
    if last_token_at is None:
        last_token_at = t_end
    completion_tokens = None
    prompt_tokens = None
    if usage:
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
    return {
        "ttft_s": first_token_at - t0,
        "decode_s": max(last_token_at - first_token_at, 1e-9),
        "total_s": t_end - t0,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "chunks": chunks,
        "text": "".join(text_parts),
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="API root including /v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--output-json", default=None)
    ap.add_argument(
        "--reuse-prefix",
        action="store_true",
        help="Do not prepend the per-run 'Run {i}:' label: every run uses the "
        "identical prompt, so the warmup fills the prefix cache and the measured "
        "runs are warm-prefix (long-context decode without repeated prefill).",
    )
    args = ap.parse_args()

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text()
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = (
            "Write a detailed, technically precise essay about the history of "
            "computer architecture, from vacuum tubes to modern accelerators. "
            "Cover at least eight distinct milestones and explain why each mattered."
        )
    api_key = os.environ.get(args.api_key_env)
    results = []
    for i in range(args.warmup + args.runs):
        run_prompt = prompt if args.reuse_prefix else f"Run {i}: {prompt}"
        r = stream_chat(
            args.base_url,
            api_key,
            args.model,
            run_prompt,
            args.max_tokens,
            args.temperature,
            args.seed,
            args.timeout,
            args.reasoning_effort,
        )
        if i < args.warmup:
            print(f"[warmup {i}] ttft={r['ttft_s']:.3f}s", flush=True)
            continue
        r["run"] = i - args.warmup
        results.append(r)
        ct = r["completion_tokens"]
        tps = (ct / r["decode_s"]) if ct else float("nan")
        print(
            f"[run {r['run']}] prompt={r['prompt_tokens']} completion={ct} "
            f"ttft={r['ttft_s']:.3f}s decode={r['decode_s']:.3f}s "
            f"decode_tps={tps:.2f} total={r['total_s']:.3f}s",
            flush=True,
        )

    def med(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return statistics.median(vals) if vals else None

    decode_tps_vals = [
        r["completion_tokens"] / r["decode_s"]
        for r in results
        if r.get("completion_tokens")
    ]
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "runs": len(results),
        "median_ttft_s": med("ttft_s"),
        "median_decode_s": med("decode_s"),
        "median_total_s": med("total_s"),
        "median_completion_tokens": med("completion_tokens"),
        "median_prompt_tokens": med("prompt_tokens"),
        "median_decode_tps": statistics.median(decode_tps_vals) if decode_tps_vals else None,
        "median_prefill_tps": (
            statistics.median(
                [r["prompt_tokens"] / r["ttft_s"] for r in results if r.get("prompt_tokens")]
            )
            if results
            else None
        ),
        "results": results,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
