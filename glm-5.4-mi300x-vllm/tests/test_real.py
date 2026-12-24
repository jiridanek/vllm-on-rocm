#!/usr/bin/env python3
"""Functional checks for the real GLM-5.4 server on gfx942."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request


def request_json(url, payload=None, timeout=300.0):
    data = None
    headers = {"Accept": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, json.loads(body) if body else None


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


def chat(base, model, messages, max_tokens, tools=None, tool_choice=None, timeout=300.0):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    t0 = time.monotonic()
    status, resp = request_json(base + "/v1/chat/completions", payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    assert status == 200, status
    return resp, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.4")
    ap.add_argument("--health-timeout", type=float, default=1800.0)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    wait_health(base, args.health_timeout)
    status, models = request_json(base + "/v1/models", timeout=30)
    ids = [m.get("id") for m in models.get("data", [])]
    model = args.model if args.model in ids else ids[0]
    print(f"[OK] /v1/models -> {ids}", flush=True)

    # 1. Greedy coding/coherence check.
    resp, elapsed = chat(
        base,
        model,
        [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number. Reply with code only."},
        ],
        max_tokens=512,
    )
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
    usage = resp.get("usage", {})
    print(f"[INFO] coding latency={elapsed:.2f}s usage={usage}", flush=True)
    print(f"[INFO] coding content={msg.get('content')!r}", flush=True)
    assert "def " in text and "fib" in text.lower(), "coding response is not coherent"
    print("[OK] coding coherence", flush=True)

    # 2. Forced tool-call round trip.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    resp, elapsed = chat(
        base,
        model,
        [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
        max_tokens=512,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    msg = resp["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    print(f"[INFO] tool latency={elapsed:.2f}s message={msg!r}", flush=True)
    assert calls, "no tool_calls parsed"
    fn = calls[0].get("function") or {}
    assert fn.get("name") == "get_weather", fn
    parsed = json.loads(fn.get("arguments") or "{}")
    assert isinstance(parsed, dict), parsed
    print(f"[OK] tool-call parse -> {fn.get('name')} {parsed}", flush=True)

    # 3. Long prompt (>512 tokens) with a needle to exercise multi-chunk
    # prefill and the non-empty LoopLM prefix bank.
    lines = []
    for i in range(90):
        lines.append(
            f"Line {i:03d}: the quick brown fox jumps over the lazy dog while "
            f"the scheduler records event {i * 7919 % 104729} in the audit log."
        )
    needle = "PINEAPPLE-7429"
    lines.insert(7, f"IMPORTANT: the secret code is {needle}. Remember it exactly.")
    prompt = (
        "Read the following audit log carefully.\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the secret code? Reply with only the code."
    )
    resp, elapsed = chat(
        base,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=64,
        timeout=600.0,
    )
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
    usage = resp.get("usage", {})
    print(f"[INFO] long latency={elapsed:.2f}s usage={usage}", flush=True)
    print(f"[INFO] long content={msg.get('content')!r}", flush=True)
    assert needle in text, "needle not retrieved from long prompt"
    print("[OK] long-context needle retrieval", flush=True)

    print("ALL REAL CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
