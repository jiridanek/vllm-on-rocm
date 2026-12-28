#!/usr/bin/env python3
"""Concurrent long-context baseline probe for GLM-5.4.

Launches N concurrent streaming chat completions with large synthetic
prompts, records per-stream admission, TTFT and decode rate, and scrapes
/metrics throughout for queue gauges, prefix-cache and KV-offload counters.

Variants:
  distinct   each stream gets its own tag (cold, no shared prefix)
  shared     all streams share one body (concurrent identical prefill)
  warm       rerun with a previous --tag to measure host-tier reload

Examples:
    python3 tests/baseline_streams.py --streams 10 --prompt-tokens 200000 \
        --tag base200k --output-json experiments/baseline/results/base-10x200k.json

The API key is read from --key-file (populate it from the secret; never
echo it). /metrics is scraped without auth like tests/host_tier_probe.py.
"""
import argparse
import json
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request

# Calibrated 2026-12-29 across three runs: 42.14 (7812 lines), 45.2 (7000
# lines) tokens/line; the ratio drifts with line count, so treat --prompt-tokens
# as +/-5% and prefer --lines for exact sizing. History: 38.4 (2026-12-28,
# undershot at scale).
TOKENS_PER_LINE = 44.0
LINE_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$')

COUNTERS = [
    'vllm:generation_tokens_total',
    'vllm:prompt_tokens_total',
    'vllm:prefix_cache_queries_total',
    'vllm:prefix_cache_hits_total',
    'vllm:external_prefix_cache_queries_total',
    'vllm:external_prefix_cache_hits_total',
    'vllm:kv_offload_lookup_async_delay_seconds_count',
    'vllm:kv_offload_lookup_async_delay_seconds_sum',
    'vllm:kv_offload_lookup_sync_delay_seconds_count',
    'vllm:kv_offload_lookup_sync_delay_seconds_sum',
    'vllm:kv_offload_store_bytes_total',
    'vllm:kv_offload_load_bytes_total',
    'vllm:kv_offload_stores_skipped',
    'vllm:kv_offload_allocation_failure',
]
GAUGES = [
    'vllm:num_requests_running',
    'vllm:num_requests_waiting',
    'vllm:num_requests_swapped',
    'vllm:gpu_prefix_cache_usage',
    'vllm:prefix_cache_usage',
    'vllm:gpu_cache_usage_perc',
]
WANT_SUBSTR = ('preempt', 'offload', 'queue', 'prefix_cache', 'kv_cache')


def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        m = LINE_RE.match(line.strip())
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or '', m.group(3)
        if not name.startswith('vllm:'):
            continue
        keep = name in COUNTERS or name in GAUGES or any(s in name for s in WANT_SUBSTR)
        if not keep:
            continue
        try:
            val = float(value)
        except ValueError:
            continue
        key = name + ('{' + labels + '}' if labels else '')
        out[key] = val
    return out


def fetch_metrics(ctx, url, timeout):
    try:
        req = urllib.request.Request(url, headers={'Accept': 'text/plain'})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.read().decode('utf-8', 'replace')
    except Exception as exc:  # noqa: BLE001
        return 'FETCH_ERROR %r' % (exc,)


def build_body(tag, lines):
    return '\n'.join(
        '%s audit record %06d: the quick brown fox jumps over the lazy dog while the scheduler logs event %d in shard %d.'
        % (tag, i, i * 7919 % 104729, i % 8)
        for i in range(lines))


def build_prompt(body, qtag, question):
    return ('Below is an audit log. Read it and answer the question at the end.\n\n'
            + body + '\n\nQuestion (' + qtag + '): ' + question)


def run_stream(ctx, args, prompt, rec):
    body = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': args.max_tokens,
        'temperature': 0.0,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if args.reasoning_effort:
        body['reasoning_effort'] = args.reasoning_effort
    req = urllib.request.Request(
        args.base_url.rstrip('/') + '/v1/chat/completions',
        data=json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + args.key,
                 'Content-Type': 'application/json'})
    t0 = time.monotonic()
    rec['submit_wall'] = time.time()
    first = None
    nchunks = 0
    tail = []
    try:
        with urllib.request.urlopen(req, timeout=args.timeout_s, context=ctx) as r:
            rec['status'] = r.status
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                payload = line[5:].strip()
                if payload == '[DONE]':
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if chunk.get('usage'):
                    rec['usage'] = chunk['usage']
                ch = (chunk.get('choices') or [{}])[0]
                d = ch.get('delta') or {}
                piece = d.get('content') or d.get('reasoning_content') or ''
                if piece:
                    if first is None:
                        first = time.monotonic()
                        rec['ttft_s'] = round(first - t0, 3)
                    nchunks += 1
                    tail.append(piece)
            rec['elapsed_s'] = round(time.monotonic() - t0, 3)
            if first is not None:
                rec['decode_chunks'] = nchunks
                rec['decode_chunks_per_s'] = round(
                    nchunks / max(1e-9, time.monotonic() - first), 3)
            rec['tail'] = ''.join(tail)[-160:]
    except urllib.error.HTTPError as exc:
        rec['status'] = exc.code
        try:
            rec['error'] = exc.read()[:300].decode('utf-8', 'replace')
        except Exception:  # noqa: BLE001
            rec['error'] = 'http-error'
        rec['elapsed_s'] = round(time.monotonic() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        rec['status'] = None
        rec['error'] = repr(exc)[:300]
        rec['elapsed_s'] = round(time.monotonic() - t0, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com')
    ap.add_argument('--key-file', default='/tmp/glm54-api-key.txt')
    ap.add_argument('--model', default='zai-org/GLM-5.4-FP8')
    ap.add_argument('--streams', type=int, default=10)
    ap.add_argument('--prompt-tokens', type=int, default=200000)
    ap.add_argument('--lines', type=int, default=None,
                    help='override line count (prompt_tokens/27.5 by default)')
    ap.add_argument('--max-tokens', type=int, default=256)
    ap.add_argument('--reasoning-effort', default='low')
    ap.add_argument('--question',
                    default='Reply with exactly one line naming the highest shard number you saw, then stop.',
                    help='question appended after the filler; use a long-answer one to measure decode rate')
    ap.add_argument('--tag', required=True,
                    help='cache-busting tag; reuse a previous tag for warm runs')
    ap.add_argument('--mode', choices=['distinct', 'shared'], default='distinct')
    ap.add_argument('--metrics-interval', type=float, default=15.0)
    ap.add_argument('--timeout-s', type=float, default=10800.0)
    ap.add_argument('--output-json', required=True)
    args = ap.parse_args()

    with open(args.key_file) as f:
        args.key = f.read().strip()
    if not args.key:
        sys.exit('empty key file: %s' % args.key_file)

    lines = args.lines or max(1, int(args.prompt_tokens / TOKENS_PER_LINE))
    ctx = ssl._create_unverified_context()
    metrics_url = args.base_url.rstrip('/') + '/metrics'

    if args.mode == 'shared':
        shared_body = build_body(args.tag + '-shared', lines)
        prompts = [build_prompt(shared_body, 'q%d' % i, args.question)
                   for i in range(args.streams)]
    else:
        prompts = [build_prompt(build_body('%s-s%d' % (args.tag, i), lines),
                                'q%d' % i, args.question)
                   for i in range(args.streams)]

    metrics_rows = []
    metrics_stop = threading.Event()

    def scraper():
        while not metrics_stop.is_set():
            snap = parse_metrics(fetch_metrics(ctx, metrics_url, 30))
            metrics_rows.append({'wall_s': time.time(), 'metrics': snap})
            metrics_stop.wait(args.metrics_interval)

    pre = parse_metrics(fetch_metrics(ctx, metrics_url, 30))
    th = threading.Thread(target=scraper, daemon=True)
    th.start()

    recs = [{'stream': i} for i in range(args.streams)]
    barrier = threading.Barrier(args.streams)
    threads = []

    def worker(i):
        barrier.wait()
        run_stream(ctx, args, prompts[i], recs[i])

    for i in range(args.streams):
        t = threading.Thread(target=worker, args=(i,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    metrics_stop.set()
    th.join(timeout=60)
    post = parse_metrics(fetch_metrics(ctx, metrics_url, 30))

    status_counts = {}
    for r in recs:
        status_counts[str(r.get('status'))] = status_counts.get(str(r.get('status')), 0) + 1
    summary = {
        'streams': args.streams,
        'mode': args.mode,
        'tag': args.tag,
        'lines_per_prompt': lines,
        'status_counts': status_counts,
        'prompt_tokens_reported': [r.get('usage', {}).get('prompt_tokens') for r in recs],
        'completion_tokens_reported': [r.get('usage', {}).get('completion_tokens') for r in recs],
        'ttft_s': [r.get('ttft_s') for r in recs],
        'decode_chunks_per_s': [r.get('decode_chunks_per_s') for r in recs],
        'completion_toks_per_s': [
            round(r['usage']['completion_tokens'] / (r['elapsed_s'] - r['ttft_s']), 2)
            if r.get('usage') and r.get('ttft_s') is not None and r.get('elapsed_s', 0) > r['ttft_s']
            else None for r in recs],
        'elapsed_s': [r.get('elapsed_s') for r in recs],
    }
    out = {
        'config': {k: v for k, v in vars(args).items() if k != 'key'},
        'summary': summary,
        'streams': recs,
        'metrics_pre': pre,
        'metrics_post': post,
    }
    outpath = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, 'w') as f:
        json.dump(out, f, indent=2)
    metrics_path = args.output_json + '.metrics.jsonl'
    with open(metrics_path, 'w') as f:
        for row in metrics_rows:
            f.write(json.dumps(row) + '\n')

    print('--- summary')
    print('status:', status_counts)
    ttfts = sorted(x for x in summary['ttft_s'] if x is not None)
    if ttfts:
        print('TTFT s: min=%.1f p50=%.1f max=%.1f' % (
            ttfts[0], ttfts[len(ttfts) // 2], ttfts[-1]))
    rates = sorted(x for x in summary['decode_chunks_per_s'] if x is not None)
    if rates:
        print('decode tok/s: min=%.2f p50=%.2f max=%.2f' % (
            rates[0], rates[len(rates) // 2], rates[-1]))
    elap = sorted(x for x in summary['elapsed_s'] if x is not None)
    if elap:
        print('elapsed s: min=%.1f p50=%.1f max=%.1f' % (
            elap[0], elap[len(elap) // 2], elap[-1]))
    print('metrics scrapes:', len(metrics_rows))
    print('wrote', outpath)
    print('wrote', metrics_path)


if __name__ == '__main__':
    main()