#!/usr/bin/env python3
"""Validate ~256K-token retrieval on a GLM-5.4 server with a 262144 window."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(url, payload=None, timeout=1800.0):
    data = None
    headers = {"Accept": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}", flush=True)
        raise


def wait_health(base, timeout_s):
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            status, _ = request_json(base + "/health", timeout=10)
            if status == 200:
                print("[OK] /health", flush=True)
                return
            last = f"HTTP {status}"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in (502, 503, 504):
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = repr(exc)
        time.sleep(5)
    raise RuntimeError(f"health timeout: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="zai-org/GLM-5.4")
    ap.add_argument("--health-timeout", type=float, default=1800.0)
    ap.add_argument("--lines", type=int, default=8800)
    ap.add_argument("--needle-fraction", type=float, default=0.5)
    ap.add_argument("--min-prompt-tokens", type=int, default=250000)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    wait_health(base, args.health_timeout)

    needle = "MANGO-86420"
    lines = []
    for i in range(args.lines):
        lines.append(
            f"Audit record {i:05d}: the quick brown fox jumps over the lazy dog "
            f"while the scheduler records event {i * 7919 % 104729} in the log."
        )
    lines.insert(
        int(args.lines * args.needle_fraction),
        f"IMPORTANT: the secret code is {needle}. Remember it exactly.",
    )
    prompt = (
        "Read the following audit log carefully.\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the secret code? Reply with only the code."
    )
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 0,
    }
    t0 = time.monotonic()
    status, resp = request_json(base + "/v1/chat/completions", payload)
    elapsed = time.monotonic() - t0
    assert status == 200, status
    usage = resp.get("usage", {})
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
    prompt_tokens = usage.get("prompt_tokens", 0)
    print(f"[INFO] latency={elapsed:.2f}s usage={usage}", flush=True)
    print(f"[INFO] content={msg.get('content')!r}", flush=True)
    assert prompt_tokens > args.min_prompt_tokens, usage
    assert needle in text, "needle not retrieved"
    assert not any(bad in text for bad in ("NaN", "nan", "!!!!")), "garbage output"
    print("[OK] ~256K-token needle retrieval", flush=True)
    print("256K CONTEXT CHECK PASSED", flush=True)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": elapsed,
                    "approx_prefill_tps": prompt_tokens / elapsed,
                    "needle_found": needle in text,
                    "needle_fraction": args.needle_fraction,
                    "content": msg.get("content"),
                },
                indent=2,
            )
        )
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
