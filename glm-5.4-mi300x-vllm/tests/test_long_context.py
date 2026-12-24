#!/usr/bin/env python3
"""Validate >32K-token retrieval on the deployed GLM-5.4 server."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request


def request_json(url, payload=None, timeout=900.0):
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
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    wait_health(base, args.health_timeout)

    needle = "MANGO-86420"
    lines = []
    for i in range(1140):
        lines.append(
            f"Audit record {i:04d}: the quick brown fox jumps over the lazy dog "
            f"while the scheduler records event {i * 7919 % 104729} in the log."
        )
    lines.insert(500, f"IMPORTANT: the secret code is {needle}. Remember it exactly.")
    prompt = (
        "Read the following audit log carefully.\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the secret code? Reply with only the code."
    )
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0,
        "seed": 0,
    }
    t0 = time.monotonic()
    status, resp = request_json(base + "/v1/chat/completions", payload, timeout=900.0)
    elapsed = time.monotonic() - t0
    assert status == 200, status
    usage = resp.get("usage", {})
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
    print(f"[INFO] latency={elapsed:.2f}s usage={usage}", flush=True)
    print(f"[INFO] content={msg.get('content')!r}", flush=True)
    assert usage.get("prompt_tokens", 0) > 32000, usage
    assert needle in text, "needle not retrieved"
    assert not any(bad in text for bad in ("NaN", "nan", "!!!!")), "garbage output"
    print("[OK] >32K-token needle retrieval", flush=True)
    print("LONG CONTEXT CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
