#!/usr/bin/env python3
"""Smoke-test a running GLM-5.4 fake checkpoint server.

Checks /health, /v1/models, one chat completion and one forced tool call.
The tool call uses tool_choice to pin a function so the test does not depend
on the synthetic weights producing meaningful text.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def request_json(url: str, payload: dict | None = None, timeout: float = 120.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, json.loads(body) if body else None


def wait_health(base_url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            status, _ = request_json(base_url + "/health", timeout=10)
            if status == 200:
                print("[OK] /health")
                return
            last = f"HTTP {status}"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in (502, 503, 504):
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = repr(exc)
        time.sleep(2)
    raise RuntimeError(f"/health did not become ready within {timeout_s}s: {last}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.4-fake")
    ap.add_argument("--health-timeout", type=float, default=1800.0)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    wait_health(base, args.health_timeout)

    status, models = request_json(base + "/v1/models", timeout=30)
    assert status == 200, status
    ids = [m.get("id") for m in models.get("data", [])]
    assert ids, "no models returned"
    model = args.model if args.model in ids else ids[0]
    print(f"[OK] /v1/models -> {ids}")

    chat_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Reply with one short sentence."},
        ],
        "max_tokens": 32,
        "temperature": 0,
        "seed": 0,
    }
    status, chat = request_json(
        base + "/v1/chat/completions", chat_payload, timeout=args.request_timeout
    )
    assert status == 200, status
    choices = chat.get("choices") or []
    assert choices, f"chat completion returned no choices: {chat}"
    message = choices[0].get("message") or {}
    assert "content" in message or "tool_calls" in message, message
    print(
        "[OK] chat completion -> "
        f"finish_reason={choices[0].get('finish_reason')!r}, "
        f"content={message.get('content')!r}"
    )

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
    tool_payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
        ],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "max_tokens": 96,
        "temperature": 0,
        "seed": 0,
    }
    status, tool_resp = request_json(
        base + "/v1/chat/completions", tool_payload, timeout=args.request_timeout
    )
    assert status == 200, status
    choices = tool_resp.get("choices") or []
    assert choices, f"tool completion returned no choices: {tool_resp}"
    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    assert calls, f"no tool_calls parsed: {message}"
    call = calls[0]
    fn = call.get("function") or {}
    assert fn.get("name") == "get_weather", fn
    raw_args = fn.get("arguments") or "{}"
    parsed_args = json.loads(raw_args)
    assert isinstance(parsed_args, dict), parsed_args
    print(f"[OK] tool-call parse -> name={fn.get('name')}, arguments={parsed_args}")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}", file=sys.stderr)
        raise
