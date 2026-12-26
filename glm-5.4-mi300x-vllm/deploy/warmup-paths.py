#!/usr/bin/env python3
'''Exercise every serving path after boot so lazy JIT builds happen before traffic.

vLLM's startup warmup only covers fresh prompts. A prefix-cache-hit prefill
takes the extend path and can be the first request to touch an AITER/CK-Tile
module, which then compiles for minutes inside a TP worker (see
deploy/RETROSPECTIVE-engine-stall-2026-12-26.md). This script forces each
path to run on purpose, through /v1/responses (the API DSH uses).
Each fresh-prompt step carries a per-run nonce, so a re-run exercises the
fresh-prefill path again instead of the prefix cache (Qwen3.8 warmup lesson):

  1. fresh short prompt          (fresh-prefill path)
  2. ~10k-token prompt           (chunked prefill, 8192-token chunks)
  2b. ~400-token prompt          (medium M band; the fused_moe 1stage
                                  heuristic first reached cktile at M=304)
  3. cached-prefix continuation  (extend path - the vllm#67083 gap)
  4. tool-call round trip        (glm47 parser)
  5. 1x1 image request           (vision encoder, minimum grid)
  5b. 1024x1024 quadrant image   (larger mha_varlen tiles; crosses the
                                  1,024-token MRoPE fused_q chunk boundary)
  6. testsrc video via chat      (video decode + 2 fps sampling + temporal
                                  patches; chat completions only - this
                                  frontend has no video part on /v1/responses)

Usage:
  oc -n <ns> get secret <key-secret> -o jsonpath='{.data.api-key}' | base64 -d > /tmp/glm54-api-key.txt
  python3 warmup-paths.py --base-url https://<route> --key-file /tmp/glm54-api-key.txt

Any step slower than --warn-seconds (default 120) is flagged as a possible
lazy build: check hang-watcher captures and /jit-cache mtimes.
'''
import argparse
import base64
import json
import os
import ssl
import subprocess
import sys
import time
import urllib.request
import uuid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com')
    ap.add_argument('--key-file', default='/tmp/glm54-api-key.txt')
    ap.add_argument('--model', default='zai-org/GLM-5.4-FP8')
    ap.add_argument('--timeout', type=int, default=240)
    ap.add_argument('--warn-seconds', type=float, default=120)
    args = ap.parse_args()

    key = open(args.key_file).read().strip()
    ctx = ssl.create_default_context()

    # A per-run nonce keeps the fresh-prompt steps out of the prefix cache, so a
    # re-run warms the fresh-prefill path instead of the cached-extend path.
    run = uuid.uuid4().hex[:8]

    def fresh(text):
        return '[warmup %s] %s' % (run, text)

    def post(body):
        body = dict(body)
        body.setdefault('reasoning', {'effort': 'low'})
        req = urllib.request.Request(
            args.base_url + '/v1/responses',
            data=json.dumps(body).encode(),
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=args.timeout, context=ctx) as r:
            return json.loads(r.read()), time.time() - t0

    def out_text(resp):
        parts = []
        for item in resp.get('output', []):
            if item.get('type') == 'message':
                parts.append(''.join(c.get('text', '') for c in item.get('content', [])
                                     if c.get('type') == 'output_text'))
        return ' '.join(parts).strip()

    results = []

    def step(name, fn):
        print('== ' + name, flush=True)
        try:
            dt, extra = fn()
            flag = '   <-- POSSIBLE LAZY BUILD' if dt > args.warn_seconds else ''
            print('   %.1fs %s%s' % (dt, extra, flag), flush=True)
            results.append((name, dt, True))
        except Exception as e:
            print('   FAILED: %s' % repr(e)[:200], flush=True)
            results.append((name, None, False))

    def s1():
        r, dt = post({'model': args.model, 'max_output_tokens': 16,
                      'input': fresh('Reply with the single word: ready.')})
        return dt, 'out=%r' % out_text(r)[:40]

    filler = '\n'.join('Record %05d: the quick brown fox jumps over the lazy dog while logging event %d.'
                       % (i, i * 7919 % 104729) for i in range(500))
    big = fresh('Read the records.\n' + filler + '\nReply with the single word: done.')

    def s2():
        r, dt = post({'model': args.model, 'max_output_tokens': 16, 'input': big})
        u = r.get('usage', {}) or {}
        return dt, 'input_tokens=%s out=%r' % (u.get('input_tokens'), out_text(r)[:30])

    med = fresh('Read the records.\n' + '\n'.join('Note %03d: an event was recorded and archived.' % i
                                            for i in range(60)) + '\nReply with the single word: done.')

    def s2b():
        r, dt = post({'model': args.model, 'max_output_tokens': 16, 'input': med})
        u = r.get('usage', {}) or {}
        return dt, 'input_tokens=%s out=%r' % (u.get('input_tokens'), out_text(r)[:20])

    base = fresh('Here is a short log.\n' + '\n'.join('Line %d: nothing happens.' % i
                                                for i in range(600)) + '\n')

    def s3a():
        r, dt = post({'model': args.model, 'max_output_tokens': 16,
                      'input': base + 'Reply with the single word: stored.'})
        return dt, 'primed out=%r' % out_text(r)[:20]

    def s3b():
        r, dt = post({'model': args.model, 'max_output_tokens': 16,
                      'input': base + 'Now reply with the single word: continued.'})
        u = r.get('usage', {}) or {}
        det = u.get('input_tokens_details') or {}
        return dt, 'input=%s cached=%s' % (u.get('input_tokens'), det.get('cached_tokens'))

    tools = [{'type': 'function', 'name': 'get_weather',
              'description': 'Get the current weather for a city',
              'parameters': {'type': 'object',
                             'properties': {'city': {'type': 'string'}},
                             'required': ['city']}}]
    fc = {}

    def s4a():
        r, dt = post({'model': args.model, 'tools': tools, 'max_output_tokens': 512,
                      'input': fresh('What is the weather in Prague right now? Use the get_weather tool.')})
        for item in r.get('output', []):
            if item.get('type') == 'function_call':
                fc['call_id'] = item.get('call_id') or item.get('id')
                fc['name'] = item.get('name')
                fc['arguments'] = item.get('arguments')
        if 'call_id' not in fc:
            raise RuntimeError('no function_call in output: %s' % str(r)[:200])
        return dt, 'call=%s(%s)' % (fc['name'], fc['arguments'])

    def s4b():
        inp = [{'role': 'user',
                'content': fresh('What is the weather in Prague right now? Use the get_weather tool.')},
               {'type': 'function_call', 'call_id': fc['call_id'],
                'name': fc['name'], 'arguments': fc['arguments']},
               {'type': 'function_call_output', 'call_id': fc['call_id'],
                'output': '{"temp_c": 3, "condition": "overcast"}'}]
        r, dt = post({'model': args.model, 'tools': tools, 'input': inp,
                      'max_output_tokens': 256})
        return dt, 'out=%r' % out_text(r)[:60]

    png = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
           'AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==')

    def s5():
        r, dt = post({'model': args.model, 'max_output_tokens': 32,
                      'input': [{'role': 'user', 'content': [
                          {'type': 'input_text',
                           'text': fresh('Reply with exactly one word: what color is this image?')},
                          {'type': 'input_image',
                           'image_url': 'data:image/png;base64,' + png}]}]})
        return dt, 'out=%r' % out_text(r)[:40]

    def make_png(size=1024):
        import base64
        import struct
        import zlib

        def chunk(tag, data):
            return (struct.pack('>I', len(data)) + tag + data
                    + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))

        half = size // 2
        top = b'\x00' + b'\xff\x00\x00' * half + b'\x00\xff\x00' * half
        bot = b'\x00' + b'\x00\x00\xff' * half + b'\xff\xff\x00' * half
        raw = top * half + bot * half
        ihdr = struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)
        png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr)
               + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
        return base64.b64encode(png).decode()

    big_png = make_png(1024)

    def s5b():
        r, dt = post({'model': args.model, 'max_output_tokens': 48,
                      'input': [{'role': 'user', 'content': [
                          {'type': 'input_text',
                           'text': fresh('This image has four colored quadrants. Reply with the four colors in order: top-left, top-right, bottom-left, bottom-right.')},
                          {'type': 'input_image',
                           'image_url': 'data:image/png;base64,' + big_png}]}]})
        return dt, 'out=%r' % out_text(r)[:80]

    step('1. fresh short prompt', s1)
    step('2. ~10k-token chunked prefill', s2)
    step('2b. ~400-token medium batch', s2b)
    step('3a. prime prefix (~2k tokens)', s3a)
    step('3b. cached-prefix continuation', s3b)
    step('4a. tool call', s4a)
    step('4b. tool result', s4b)
    step('5. vision (1x1 image)', s5)
    step('5b. vision (1024x1024 quadrants)', s5b)

    def s6():
        path = '/tmp/warmup-testsrc.mp4'
        if not os.path.exists(path):
            try:
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi',
                                '-i', 'testsrc=d=4:s=448x448:r=2', '-pix_fmt', 'yuv420p', path],
                               check=True, timeout=30)
            except Exception:
                return 0.0, 'ffmpeg unavailable - skipped'
        vid = base64.b64encode(open(path, 'rb').read()).decode()
        req = urllib.request.Request(
            args.base_url + '/v1/chat/completions',
            data=json.dumps({'model': args.model, 'max_tokens': 60,
                             'reasoning_effort': 'low',
                             'messages': [{'role': 'user', 'content': [
                                 {'type': 'text', 'text': fresh('What pattern does this video show? A few words.')},
                                 {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + vid}},
                             ]}]}).encode(),
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=args.timeout, context=ctx) as r:
            d = json.loads(r.read())
        return time.time() - t0, 'prompt_tokens=%s out=%r' % (
            d['usage'].get('prompt_tokens'),
            (d['choices'][0]['message'].get('content') or '')[:60])

    step('6. video (testsrc 4s)', s6)

    ok = all(s[2] for s in results)
    print('')
    print('Summary: ' + ', '.join(
        '%s=%s' % (n, ('%.1fs' % d) if d is not None else 'FAILED')
        for n, d, _ in results))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()