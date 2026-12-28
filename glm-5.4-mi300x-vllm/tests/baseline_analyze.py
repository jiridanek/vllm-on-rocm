#!/usr/bin/env python3
"""Summarize a baseline_streams.py result: admission, TTFT, decode rates,
queue/offload metrics. Usage:
    python3 tests/baseline_analyze.py <output.json> [<metrics.jsonl>]
"""
import json
import sys


def stats(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return {'min': vals[0], 'p50': vals[len(vals) // 2], 'max': vals[-1],
            'mean': round(sum(vals) / len(vals), 2), 'n': len(vals)}


def fmt(s):
    if s is None:
        return 'n/a'
    return 'min=%.2f p50=%.2f max=%.2f mean=%.2f (n=%d)' % (
        s['min'], s['p50'], s['max'], s['mean'], s['n'])


def main():
    d = json.load(open(sys.argv[1]))
    s = d['summary']
    print('== %s: %d streams, mode=%s, tag=%s' % (
        sys.argv[1], s['streams'], s['mode'], s['tag']))
    print('status:', s['status_counts'])
    pt = [x for x in s['prompt_tokens_reported'] if x]
    print('prompt tokens per stream:', fmt(stats(pt)) if pt else 'none')
    print('TTFT s:', fmt(stats(s['ttft_s'])))
    print('completion tok/s (usage-based):', fmt(stats(s.get('completion_toks_per_s'))))
    print('elapsed s:', fmt(stats(s['elapsed_s'])))
    tot_prompt = sum(x or 0 for x in s['prompt_tokens_reported'])
    tot_comp = sum(x or 0 for x in s['completion_tokens_reported'])
    print('total prompt tokens: %d, completion tokens: %d' % (tot_prompt, tot_comp))
    wall = max((x or 0) for x in s['elapsed_s'])
    print('wall s: %.1f  aggregate prefill tok/s ~ %.0f' % (
        wall, tot_prompt / max(1e-9, wall)))
    print()
    print('per-stream: id status ttft_s elapsed_s comp_tok/s prompt_tok')
    for r in sorted(d['streams'], key=lambda r: r.get('ttft_s') or 1e18):
        u = r.get('usage') or {}
        cps = None
        if r.get('ttft_s') is not None and r.get('elapsed_s', 0) > r['ttft_s'] and u.get('completion_tokens'):
            cps = round(u['completion_tokens'] / (r['elapsed_s'] - r['ttft_s']), 2)
        print('  s%-2d %s %8s %8s %8s %8s %s' % (
            r['stream'], r.get('status'), r.get('ttft_s'), r.get('elapsed_s'),
            cps, u.get('prompt_tokens'), (r.get('error') or '')[:60]))

    pre, post = d['metrics_pre'], d['metrics_post']
    print()
    print('metrics pre -> post (deltas):')
    for k in sorted(set(pre) | set(post)):
        a, b = pre.get(k, 0.0), post.get(k, 0.0)
        if 'total' in k or '_bytes' in k or 'skipped' in k or 'failure' in k or 'preempt' in k:
            if b != a:
                print('  %-70s %.0f -> %.0f (d=%.0f)' % (k[:70], a, b, b - a))
    for k in sorted(set(pre) | set(post)):
        if k in ('vllm:num_requests_running', 'vllm:num_requests_waiting',
                 'vllm:num_requests_swapped'):
            print('  %-70s %.0f -> %.0f' % (k, pre.get(k, 0.0), post.get(k, 0.0)))

    if len(sys.argv) > 2:
        rows = [json.loads(l) for l in open(sys.argv[2])]
        print()
        print('metrics timeline peaks:')
        peak = {}
        for row in rows:
            for k, v in row['metrics'].items():
                base = k.split('{')[0]
                if base in ('vllm:num_requests_running', 'vllm:num_requests_waiting',
                            'vllm:num_requests_swapped') or 'usage_perc' in k or 'preempt' in k:
                    peak[k] = max(peak.get(k, 0.0), v)
        for k in sorted(peak):
            print('  %-70s peak=%.4f' % (k[:70], peak[k]))
        print('scrapes: %d' % len(rows))


if __name__ == '__main__':
    main()