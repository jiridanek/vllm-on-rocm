#!/usr/bin/env python3
"""Concurrent admission probe for the --max-num-queued-reqs P1 arm.

With --max-num-queued-reqs 16, more than 16 in-flight requests should get an
immediate HTTP 503 instead of waiting in vLLM's unbounded queue. This sends a
simultaneous wave of small requests and records status codes and latencies.
It does NOT need a redeploy; run it only while the arm is applied.

Example:
    python3 tests/admission_probe.py --concurrency 24 --requests 24 \
        --output-json /tmp/p1-arm2-admission.json
"""
import argparse
import json
import ssl
import threading
import time
import urllib.error
import urllib.request


def post(ctx, url, key, model, prompt, max_tokens, timeout):
    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key,
                                          'Content-Type': 'application/json'})
    t0 = time.monotonic()
    rec = {'status': None, 'elapsed_s': None, 'error': None}
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            rec['status'] = r.status
            r.read()
    except urllib.error.HTTPError as exc:
        rec['status'] = exc.code
        try:
            rec['error'] = exc.read()[:300].decode('utf-8', 'replace')
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        rec['error'] = repr(exc)[:300]
    rec['elapsed_s'] = round(time.monotonic() - t0, 3)
    return rec


def filler(lines, tag):
    return '\n'.join(
        '%s record %04d: the quick brown fox jumps over the lazy dog while logging event %d.'
        % (tag, i, i * 7919 % 104729) for i in range(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com/v1')
    ap.add_argument('--key-file', default='/tmp/glm54-api-key.txt')
    ap.add_argument('--model', default='zai-org/GLM-5.4-FP8')
    ap.add_argument('--concurrency', type=int, default=24)
    ap.add_argument('--requests', type=int, default=24)
    ap.add_argument('--prompt-lines', type=int, default=40,
                    help='shared prompt size (~%d tokens/line)' % 15)
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--output-json', default=None)
    args = ap.parse_args()

    key = open(args.key_file).read().strip()
    ctx = ssl.create_default_context()
    url = args.base_url.rstrip('/') + '/chat/completions'
    base = filler(args.prompt_lines, 'admission probe ' + str(int(time.time())))
    results = [None] * args.requests
    next_i = [0]
    lock = threading.Lock()
    barrier = threading.Barrier(min(args.concurrency, args.requests))

    def worker():
        barrier.wait(timeout=120)
        while True:
            with lock:
                i = next_i[0]
                if i >= args.requests:
                    return
                next_i[0] += 1
            results[i] = post(ctx, url, key, args.model,
                              '[%d] ' % i + base, args.max_tokens, args.timeout)

    threads = [threading.Thread(target=worker) for _ in range(min(args.concurrency, args.requests))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    oks = [r for r in results if r and r['status'] == 200]
    s503 = [r for r in results if r and r['status'] == 503]
    other = [r for r in results if r and r['status'] not in (200, 503)]
    print(json.dumps(results[:5], indent=2) + (' ...' if len(results) > 5 else ''))
    print('SUMMARY total=%d ok=%d 503=%d other=%d ok_latency_max=%.1f 503_latency_median=%.2f'
          % (len(results), len(oks), len(s503), len(other),
             max([r['elapsed_s'] for r in oks] or [0]),
             sorted(r['elapsed_s'] for r in s503)[len(s503) // 2] if s503 else -1))
    if args.output_json:
        with open(args.output_json, 'w') as fh:
            json.dump(results, fh, indent=2)


if __name__ == '__main__':
    main()
