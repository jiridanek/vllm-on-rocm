#!/usr/bin/env python3
"""Sample GLM-5.4 /metrics to diagnose the host prefix-tier miss.

On 2026-12-26 the deployment went through repeated cold-prefix storms:
external prefix hit collapsed while waiting rose and generation fell.
This script is read-only: it polls /metrics from the Route (no API key),
prints one line per interval with the delta-based rates, and appends the
raw sample plus derived rates to a JSONL file.

Run it during a storm (or in the background before load) to answer whether
the host tier is full (falling hit rate while prompt throughput is real),
whether lookups are deferred (async delay histogram), or whether a queue
forms with no host-tier traffic at all (prompt=0, lookup=0).

Customary use:
    python3 tests/host_tier_probe.py --duration 3600 --interval 10 \\
        --out /tmp/glm54-host-tier-2026-12-27.jsonl
"""
import argparse
import json
import math
import re
import ssl
import sys
import time
import urllib.request

LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$')
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
ISO = '%Y-%m-%dT%H:%M:%SZ'

# Counters we differentiate; names exactly as exposed by vLLM 0.34.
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


def fetch(url, timeout):
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={'Accept': 'text/plain'})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.read().decode('utf-8', 'replace')


def parse(text):
    """Return [(metric_name, labels_dict, value_float)]."""
    out = []
    for line in text.splitlines():
        if not line or line[0] == '#':
            continue
        m = LINE.match(line.strip())
        if not m:
            continue
        name, raw, val = m.groups()
        try:
            v = float(val)
        except ValueError:
            continue
        labels = dict(LABEL.findall(raw or ''))
        out.append((name, labels, v))
    return out


def pick(series, name, **want):
    """Sum one metric across the series that match the optional labels."""
    total = None
    for n, labels, v in series:
        if n != name:
            continue
        if any(labels.get(k) != x for k, x in want.items()):
            continue
        if math.isnan(v):
            continue
        total = (total or 0.0) + v
    return total


def snapshot(series):
    s = {
        'running': pick(series, 'vllm:num_requests_running'),
        'waiting': pick(series, 'vllm:num_requests_waiting'),
        'waiting_capacity': pick(series, 'vllm:num_requests_waiting_by_reason', reason='capacity'),
        'waiting_deferred': pick(series, 'vllm:num_requests_waiting_by_reason', reason='deferred'),
        'kv_cache_usage_perc': pick(series, 'vllm:kv_cache_usage_perc'),
        'host_cached': pick(series, 'vllm:prompt_tokens_cached_by_source_total', source='host'),
        'device_cached': pick(series, 'vllm:prompt_tokens_cached_by_source_total', source='device'),
    }
    for n in COUNTERS:
        s[n] = pick(series, n)
    return s


def delta(prev, cur, key, dt):
    if prev is None or cur.get(key) is None or prev.get(key) is None or dt <= 0:
        return None
    return (cur[key] - prev[key]) / dt


def rates(prev, cur, dt):
    """Turn counter deltas into per-second rates and derived scores."""
    r = {}
    for key in ('gen', 'prompt', 'host', 'ext_hits', 'ext_queries', 'prefix_hits',
                'prefix_queries', 'async_n', 'async_sum', 'sync_n', 'sync_sum',
                'store', 'load', 'skipped'):
        r[key] = None
    if prev is None or dt <= 0:
        return r
    def d(name):
        a, b = prev.get(name), cur.get(name)
        if a is None or b is None:
            return None
        return b - a
    dg = d('vllm:generation_tokens_total'); dp = d('vllm:prompt_tokens_total')
    r['gen'] = None if dg is None else dg / dt
    r['prompt'] = None if dp is None else dp / dt
    hc0, hc1 = prev.get('host_cached'), cur.get('host_cached')
    r['host'] = None if (hc0 is None or hc1 is None) else (hc1 - hc0) / dt
    ext_h = d('vllm:external_prefix_cache_hits_total'); ext_q = d('vllm:external_prefix_cache_queries_total')
    r['ext_hits'] = None if ext_h is None else ext_h / dt
    r['ext_queries'] = None if ext_q is None else ext_q / dt
    r['ext_hit_ratio'] = None if not ext_q else ext_h / ext_q
    ph = d('vllm:prefix_cache_hits_total'); pq = d('vllm:prefix_cache_queries_total')
    r['prefix_hit_ratio'] = None if not pq else ph / pq
    an = d('vllm:kv_offload_lookup_async_delay_seconds_count'); asum = d('vllm:kv_offload_lookup_async_delay_seconds_sum')
    sn = d('vllm:kv_offload_lookup_sync_delay_seconds_count'); ssum = d('vllm:kv_offload_lookup_sync_delay_seconds_sum')
    r['async_n'] = None if an is None else an / dt
    r['async_sum'] = None if asum is None else asum / dt
    r['sync_n'] = None if sn is None else sn / dt
    r['sync_sum'] = None if ssum is None else ssum / dt
    r['async_mean_s'] = (asum / an) if an else None
    r['sync_mean_ms'] = (ssum / sn * 1000.0) if sn else None
    for k, name in (('store', 'vllm:kv_offload_store_bytes_total'), ('load', 'vllm:kv_offload_load_bytes_total')):
        x = d(name)
        r[k] = None if x is None else x / dt
    x = d('vllm:kv_offload_stores_skipped'); r['skipped'] = None if x is None else x / dt
    return r


def fmt(x, spec='.1f'):
    if x is None:
        return '-'
    return format(x, spec)


def line(rec):
    s = rec
    return (
        "%s run=%s wait=%s (cap=%s def=%s) kv=%s%% gen=%s prompt=%s host=%s ext=%s%% "
        "asyncN=%s asyncMean=%ss storeMB=%s loadMB=%s" % (
            s['iso'][11:19],
            fmt(s.get('running'), '.0f'), fmt(s.get('waiting'), '.0f'),
            fmt(s.get('waiting_capacity'), '.0f'), fmt(s.get('waiting_deferred'), '.0f'),
            fmt(None if s.get('kv_cache_usage_perc') is None else s['kv_cache_usage_perc'] * 100, '.0f'),
            fmt(s.get('gen'), '.1f'), fmt(s.get('prompt'), '.0f'), fmt(s.get('host'), '.0f'),
            fmt(None if s.get('ext_hit_ratio') is None else s['ext_hit_ratio'] * 100, '.0f'),
            fmt(s.get('async_n'), '.2f'), fmt(s.get('async_mean_s'), '.1f'),
            fmt(None if s.get('store') is None else s['store'] / 1e6, '.2f'),
            fmt(None if s.get('load') is None else s['load'] / 1e6, '.2f'),
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com',
                    help='route root; a trailing /v1 is stripped')
    ap.add_argument('--interval', type=float, default=10.0)
    ap.add_argument('--duration', type=float, default=0.0, help='seconds; 0 = until Ctrl-C')
    ap.add_argument('--out', default=None, help='JSONL output path')
    ap.add_argument('--once', action='store_true', help='one sample, then exit')
    ap.add_argument('--timeout', type=float, default=20.0)
    args = ap.parse_args()

    base = args.base_url.rstrip('/')
    if base.endswith('/v1'):
        base = base[:-3]
    url = base + '/metrics'
    out = open(args.out, 'w') if args.out else None
    prev = None
    prev_ts = None
    records = []
    t_start = time.monotonic()
    try:
        while True:
            loop_t0 = time.monotonic()
            wall = time.time()
            try:
                text = fetch(url, args.timeout)
            except Exception as exc:  # noqa: BLE001
                print('fetch error: %r' % (exc,), file=sys.stderr)
                if args.once:
                    raise SystemExit(2)
            else:
                cur = snapshot(parse(text))
                dt = (wall - prev_ts) if prev_ts else 0.0
                r = rates(prev, cur, dt)
                rec = {'ts': round(wall, 3), 'iso': time.strftime(ISO, time.gmtime(wall))}
                rec.update({k: v for k, v in cur.items() if v is not None and not isinstance(v, (list, dict))})
                rec.update(r)
                records.append(rec)
                print(line(rec), flush=True)
                if out:
                    out.write(json.dumps(rec) + '\n')
                    out.flush()
                prev, prev_ts = cur, wall
            if args.once:
                break
            if args.duration and (time.monotonic() - t_start) >= args.duration:
                break
            time.sleep(max(0.0, args.interval - (time.monotonic() - loop_t0)))
    except KeyboardInterrupt:
        print('\nstopped by user', file=sys.stderr)
    finally:
        if out:
            out.close()
    if len(records) > 1:
        waits = [r['waiting'] for r in records if r.get('waiting') is not None]
        gens = [r['gen'] for r in records if r.get('gen') is not None]
        extq = [r['ext_queries'] for r in records if r.get('ext_queries') is not None]
        print('SUMMARY samples=%d max_wait=%s min_gen=%s samples_with_ext_traffic=%d' % (
            len(records), fmt(max(waits), '.0f') if waits else '-', fmt(min(gens), '.2f') if gens else '-',
            sum(1 for x in extq if x > 0)))


if __name__ == '__main__':
    main()
