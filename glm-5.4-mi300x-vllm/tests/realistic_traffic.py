#!/usr/bin/env python3
"""Realistic coding-agent traffic probe: shared prefixes, distinct tails,
multi-turn warm appends, real code text.

Phase 1 (cold): N leaders each with a distinct real-code base prompt, plus
S subagents per leader sharing the base with a distinct tail.
Phase 2+ (warm): every stream sends a follow-up appending the prior
assistant reply plus a small new suffix - the dominant real-world path.
"""
import argparse
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request

CHARS_PER_TOKEN = 3.5  # rough for source code; usage reports the truth


def load_corpus(source_dir, limit_chars, skip=0):
    """Concatenate source files until limit_chars, starting after skip files."""
    out = []
    total = 0
    skipped = 0
    for root, _dirs, files in sorted(os.walk(source_dir)):
        if '/.git' in root or '/node_modules' in root:
            continue
        for fn in sorted(files):
            if not fn.endswith(('.py', '.ts', '.go', '.md', '.sh')):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            except OSError:
                continue
            if skipped < skip:
                skipped += 1
                continue
            out.append('# ==== FILE: %s ====\n%s\n' % (path, text))
            total += len(text) + 32
            if total >= limit_chars:
                return ''.join(out)
    return ''.join(out) if out else 'x' * limit_chars


def chat(ctx, base, key, model, messages, max_tokens, timeout, rec):
    body = {'model': model, 'messages': messages, 'max_tokens': max_tokens,
            'temperature': 0.2, 'stream': True,
            'stream_options': {'include_usage': True}}
    req = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions',
                                  data=json.dumps(body).encode(),
                                  headers={'Authorization': 'Bearer ' + key,
                                           'Content-Type': 'application/json'})
    t0 = time.monotonic()
    first = None
    nchunks = 0
    text_parts = []
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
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
                    u = chunk['usage']
                    rec['prompt_tokens'] = u.get('prompt_tokens')
                    details = u.get('prompt_tokens_details') or {}
                    rec['cached_tokens'] = details.get('cached_tokens')
                    rec['completion_tokens'] = u.get('completion_tokens')
                ch = (chunk.get('choices') or [{}])[0]
                d = ch.get('delta') or {}
                piece = d.get('content') or d.get('reasoning_content') or ''
                if piece:
                    if first is None:
                        first = time.monotonic()
                        rec['ttft_s'] = round(first - t0, 3)
                    nchunks += 1
                    text_parts.append(piece)
        rec['elapsed_s'] = round(time.monotonic() - t0, 3)
        rec['chunks'] = nchunks
        rec['reply_tail'] = ''.join(text_parts)[-200:]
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
    return ''.join(text_parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com')
    ap.add_argument('--key-file', default='/tmp/glm54-api-key.txt')
    ap.add_argument('--model', default='zai-org/GLM-5.4-FP8')
    ap.add_argument('--leaders', type=int, default=4)
    ap.add_argument('--subagents', type=int, default=2)
    ap.add_argument('--base-tokens', type=int, default=300000)
    ap.add_argument('--tail-tokens', type=int, default=30000)
    ap.add_argument('--suffix-tokens', type=int, default=4000)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--turns', type=int, default=2)
    ap.add_argument('--source-dir', default='../..')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--timeout-s', type=float, default=1500.0)
    ap.add_argument('--output-json', required=True)
    args = ap.parse_args()

    with open(args.key_file) as f:
        key = f.read().strip()
    if not key:
        sys.exit('empty key file')
    ctx = ssl._create_unverified_context()
    base_chars = int(args.base_tokens * CHARS_PER_TOKEN)
    tail_chars = int(args.tail_tokens * CHARS_PER_TOKEN)
    suffix_chars = int(args.suffix_tokens * CHARS_PER_TOKEN)
    n_total = args.leaders * (1 + args.subagents)

    need = base_chars * args.leaders + tail_chars * args.subagents + suffix_chars * 4
    print('loading corpus (~%d chars)...' % need, flush=True)
    corpus = load_corpus(args.source_dir, need)
    if len(corpus) < need:
        sys.exit('corpus too small: %d < %d' % (len(corpus), need))

    sessions = []
    for li in range(args.leaders):
        base = corpus[li * base_chars:(li + 1) * base_chars]
        tail_src = corpus[base_chars * args.leaders: base_chars * args.leaders + tail_chars * args.subagents]
        tails = [tail_src[si * tail_chars:(si + 1) * tail_chars] for si in range(args.subagents)]
        sessions.append({'base': base, 'tails': tails, 'replies': {}})

    all_recs = []
    for turn in range(1, args.turns + 1):
        recs = [{'turn': turn, 'idx': i} for i in range(n_total)]
        barrier = threading.Barrier(n_total)
        replies = [None] * n_total

        def worker(i):
            sess_idx = i % args.leaders
            sub = i // args.leaders - 1
            sess = sessions[sess_idx]
            recs[i]['session'] = sess_idx
            recs[i]['subagent'] = sub
            if turn == 1:
                if sub < 0:
                    content = ('You are reviewing a large codebase. Analyze the structure, list the main modules, and note anything unusual.\n\n' + sess['base'])
                else:
                    content = ('You are a subagent. Given the shared codebase context and your assigned additional files, summarize what is unique to your slice.\n\n' + sess['base'] + '\n\n=== YOUR ADDITIONAL FILES ===\n' + sess['tails'][sub])
                sess['first_msgs'] = [{'role': 'user', 'content': content}]
                msgs = list(sess['first_msgs'])
            else:
                prev = sess['replies'].get((turn - 1, i)) or '(no reply)'
                suffix = corpus[len(corpus) - suffix_chars * turn: len(corpus) - suffix_chars * (turn - 1)]
                msgs = list(sess['first_msgs'])
                msgs.append({'role': 'assistant', 'content': prev})
                msgs.append({'role': 'user', 'content': 'New tool output for turn %d:\n%s\n\nContinue the analysis with this new information.' % (turn, suffix)})
            barrier.wait()
            replies[i] = chat(ctx, args.base_url, key, args.model, msgs, args.max_tokens, args.timeout_s, recs[i])

        threads = []
        for i in range(n_total):
            t = threading.Thread(target=worker, args=(i,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        for i, reply in enumerate(replies):
            sessions[i % args.leaders]['replies'][(turn, i)] = reply
        all_recs.extend(recs)
        ok = [r for r in recs if r.get('status') == 200]
        ttfts = sorted(r['ttft_s'] for r in recs if r.get('ttft_s') is not None)
        cached = sorted(r.get('cached_tokens') or 0 for r in recs)
        print('turn %d: %d/%d ok; TTFT %s; cached_tokens min/p50/max = %s' % (
            turn, len(ok), n_total,
            ('%.1f/%.1f/%.1f' % (ttfts[0], ttfts[len(ttfts) // 2], ttfts[-1])) if ttfts else 'n/a',
            ('%d/%d/%d' % (cached[0], cached[len(cached) // 2], cached[-1])) if cached else 'n/a'), flush=True)

    out = {'config': {k: v for k, v in vars(args).items()},
           'requests': all_recs}
    outpath = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', outpath)


if __name__ == '__main__':
    main()