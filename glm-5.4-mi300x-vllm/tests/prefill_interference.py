#!/usr/bin/env python3
'''Controlled prefill-vs-decode interference probe for the GLM-5.4 deployment.

LEGACY MEASUREMENT: summarize() reports total completion_tokens / full stream
decode time. With a short --max-tokens the decode ends after the prefill and
this number includes the post-prefill burst; it is not an in-overlap decode
rate. --sync-metrics only ensures the decode starts after the big request
begins. Use tests/prefill_overlap_probe.py for in-overlap chunk-gap and tok/s
measurements.

Qwen3.8 measurement (deploy/thinkingcap/BENCHMARK-RUN-LOG.md): single-stream
decode 185.7 tok/s alone, 12.7 tok/s while one 147K-token uncached prefill ran
(14.6x); the same class of starvation showed up in the GLM 84-min load review
(gen 391.9 tok/s healthy vs 7.5 tok/s during the 28-min cold-prefix storm).
This probe does the controlled version on GLM:
  (a) a streamed decode alone (fresh nonce so the prompt is uncached),
  (b) the same decode while one large uncached prompt is prefilled.
Both use /v1/chat/completions with reasoning_effort=low.
'''
import argparse
import json
import ssl
import sys
import threading
import time
import urllib.request
import uuid


def stream_chat(ctx, url, key, model, prompt, max_tokens, timeout, reasoning='low'):
    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if reasoning:
        body['reasoning_effort'] = reasoning
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    t0 = time.monotonic()
    times = []
    usage = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            for raw in resp:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                payload = line[len('data:'):].strip()
                if payload == '[DONE]':
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get('usage'):
                    usage = ev['usage']
                choices = ev.get('choices') or []
                if not choices:
                    continue
                delta = choices[0].get('delta') or {}
                piece = delta.get('content') or delta.get('reasoning') or ''
                if piece:
                    times.append(time.monotonic())
    except Exception as exc:  # noqa: BLE001 - probe should report, not crash
        err = repr(exc)[:300]
    t_end = time.monotonic()
    return {'start': t0, 'end': t_end, 'times': times, 'usage': usage,
            'err': err, 'ttft': (times[0] - t0) if times else None}


def summarize(rec):
    n = None
    if rec['usage']:
        n = rec['usage'].get('completion_tokens')
    n = n or len(rec['times'])
    dur = (rec['times'][-1] - rec['times'][0]) if len(rec['times']) > 1 else 0.0
    return {
        'completion_tokens': n,
        'chunks': len(rec['times']),
        'ttft_s': round(rec['ttft'], 2) if rec['ttft'] is not None else None,
        'decode_s': round(dur, 2),
        'decode_tps': round((n - 1) / dur, 1) if dur > 0 else None,
        'total_s': round(rec['end'] - rec['start'], 2),
        'err': rec['err'],
    }


def filler(lines):
    return '\n'.join(
        'Record %05d: the quick brown fox jumps over the lazy dog while logging event %d.'
        % (i, i * 7919 % 104729) for i in range(lines))


def metric_sum(text, name):
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith('#') or not line.startswith(name):
            continue
        if len(line) > len(name) and line[len(name)] not in '{ ':
            continue
        try:
            total += float(line.rsplit(' ', 1)[-1])
            found = True
        except ValueError:
            pass
    return total if found else None


def fetch_metrics(ctx, url):
    try:
        with urllib.request.urlopen(url, timeout=5, context=ctx) as resp:
            return resp.read().decode('utf-8', 'replace')
    except Exception:
        return None


def wait_prefill_running(ctx, metrics_url, timeout):
    '''Wait until the big request is actually in the engine, not still tokenizing.'''
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        text = fetch_metrics(ctx, metrics_url)
        if text is not None:
            running = metric_sum(text, 'vllm:num_requests_running') or 0.0
            if running >= 1.0:
                return time.monotonic() - t0
        time.sleep(0.05)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com/v1')
    ap.add_argument('--key-file', default='/tmp/glm54-api-key.txt')
    ap.add_argument('--model', default='zai-org/GLM-5.4-FP8')
    ap.add_argument('--max-tokens', type=int, default=128)
    ap.add_argument('--big-lines', type=int, default=2700, help='~60k-token uncached prefill')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--output-json', default=None)
    ap.add_argument('--lead-in', type=float, default=0.5,
                    help='seconds between starting the big prefill and the decode (default 0.5)')
    ap.add_argument('--sync-metrics', action='store_true',
                    help='wait until vllm:num_requests_running >= 1 before the decode, then --lead-in')
    ap.add_argument('--sync-timeout', type=float, default=15.0)
    args = ap.parse_args()

    key = open(args.key_file).read().strip()
    ctx = ssl.create_default_context()
    url = args.base_url.rstrip('/') + '/chat/completions'
    metrics_url = args.base_url.rstrip('/')
    if metrics_url.endswith('/v1'):
        metrics_url = metrics_url[:-3]
    metrics_url += '/metrics'
    decode_text = filler(15) + '\nNow count from one to one hundred slowly, writing each number as a word, separated by commas.'
    big_text = filler(args.big_lines) + '\nReply with the single word: done.'
    out = []

    for rep in range(args.reps):
        rec = stream_chat(ctx, url, key, args.model,
                          '[probe %s] ' % uuid.uuid4().hex[:8] + decode_text,
                          args.max_tokens, args.timeout)
        s = summarize(rec); s['kind'] = 'baseline'; s['rep'] = rep; out.append(s)
        print('baseline', json.dumps(s), flush=True)

    for rep in range(args.reps):
        big = {}
        def run_big():
            big.update(stream_chat(ctx, url, key, args.model,
                                   '[probe %s] ' % uuid.uuid4().hex[:8] + big_text,
                                   1, args.timeout))
        th = threading.Thread(target=run_big)
        th.start()
        sync_s = None
        if args.sync_metrics:
            sync_s = wait_prefill_running(ctx, metrics_url, args.sync_timeout)
            if sync_s is None:
                print('WARNING: did not see vllm:num_requests_running >= 1 within %.1fs'
                      % args.sync_timeout, flush=True)
        if args.lead_in > 0:
            time.sleep(args.lead_in)
        rec = stream_chat(ctx, url, key, args.model,
                          '[probe %s] ' % uuid.uuid4().hex[:8] + decode_text,
                          args.max_tokens, args.timeout)
        th.join()
        s = summarize(rec); s['kind'] = 'with_prefill'; s['rep'] = rep; out.append(s)
        bs = summarize(big)
        s['prefill_prompt_tokens'] = (big.get('usage') or {}).get('prompt_tokens')
        s['prefill_ttft_s'] = bs['ttft_s']
        s['prefill_total_s'] = bs['total_s']
        s['decode_chunks_before_prefill_end'] = sum(1 for t in rec['times'] if t <= big['end'])
        s['prefill_sync_s'] = None if sync_s is None else round(sync_s, 2)
        print('with_prefill', json.dumps(s), flush=True)
        print('big', json.dumps(bs), flush=True)

    b = [s for s in out if s['kind'] == 'baseline' and s['decode_tps']]
    p = [s for s in out if s['kind'] == 'with_prefill' and s['decode_tps']]
    if b and p:
        print('SUMMARY baseline_median_tps=%.1f with_prefill_median_tps=%.1f ratio=%.1fx'
              % (sorted(x['decode_tps'] for x in b)[len(b)//2],
                 sorted(x['decode_tps'] for x in p)[len(p)//2],
                 sorted(x['decode_tps'] for x in b)[len(b)//2] / sorted(x['decode_tps'] for x in p)[len(p)//2]))
    if args.output_json:
        open(args.output_json, 'w').write(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
