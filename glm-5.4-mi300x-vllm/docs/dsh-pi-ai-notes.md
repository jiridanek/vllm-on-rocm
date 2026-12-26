# DSH / pi-ai integration notes (GLM-5.4 on ROCm)

How DeepSeek Harness (DSH) drives this deployment. DSH's model layer is
pi-ai (`@earendil-works/pi-ai` 1.10.0), which DSH patches via
`patches/@earendil-works__pi-ai@1.10.0.patch` in the DSH checkout.

## Provider configuration (as deployed)

```yaml
rocm-glm54:
  displayName: GLM-5.4 (ROCm sndgpuasw)
  apiKeyEnv: GLM54_API_KEY        # value lives in ~/.dsh/.credentials.yaml
  api: openai-responses
  baseURL: https://glm-5-4-jdanek.apps.sndgpuasw.cat.mvbp-cloud.com/v1
  reasoning: high
  retryPolicy: {mode: normal, maxRetries: 50, backoff: {initialDelayMs: 2000,
                maxDelayMs: 60000, jitterRatio: 0.2}}
  models:
    - id: zai-org/GLM-5.4-FP8
      contextWindow: 1048576
      maxTokens: 131072
      input: [text, image]
      reasoningEfforts: {low: low, medium: medium, high: high}
```

- The profile hot-reloads; provider changes need no DSH restart.
- TLS: the route serves a Let's Encrypt cert; no extra CA setup. (Earlier,
  with the router's self-signed CA, `NODE_EXTRA_CA_CERTS` had to be present
  at server start - a profile reload did not pick it up.)

## Problem: /v1/responses rejects images inside function_call_output (2026-12-26)

> **Resolved the same day.** A from-source rebuilt `vllm-rs` (image digest
> `95b8fe83...`: upstream `da11057e` + the three Rust hunks of vllm#77220 +
> the vllm#69671 `convert.rs` patch) is deployed; the formerly failing
> `function_call_output`-with-`input_image` shape now returns **200**, and the
> renderer is `glm5_next` (was `hf`). **Stay on `openai-responses`** - the
> switch to `openai-completions` was the fallback and is no longer needed.
> See README and `docs/vllm-rs-vendor-audit.md`.

**Symptom.** Any DSH turn whose history contains a tool result with an image
fails with:

```
rocm-glm54 API error (400):
{"message":"function_call_output only supports text content parts; got part
type 'input_image'","type":"BadRequestError","param":"input","code":400}
```

and **every subsequent turn fails the same way**: the history is replayed
each turn, so one image-bearing tool result poisons the whole session
(observed: five consecutive failures in session 969e2428).

**Root cause.** pi-ai's `openai-responses` adapter
(`dist/api/openai-responses-shared.js`, `convertToolResultOutput`) returns a
content-parts array `[input_text, input_image...]` for image-bearing tool
results whenever the provider declares `image` input:

```js
if (images.length === 0 || !model.input.includes("image")) {
    return /* text-only string, "(see attached image)" placeholder */;
}
// else: parts array incl. input_image -> function_call_output.output
```

The **current** official OpenAI Responses API accepts
`function_call_output.output` as a string OR an array of `input_text` /
`input_image` / `input_file` parts (multimodal tool outputs; see the API
reference, the function-calling guide, and the openai-python SDK types
below). pi-ai's encoding is therefore the official one - asserted
deliberately by its own test (`openai-responses-tool-result-images.test.ts`).
The vllm-rs Rust frontend rejects non-text parts - a **confirmed upstream
bug**, not model-specific: any model on the Rust frontend is affected,
while the Python frontend and the Rust Chat Completions tool path accept
the same shape (both verified against this deployment too: 200).

**Verdict (corrected 2026-12-26 after upstream research; an earlier note
blamed pi-ai based on the older string-only schema).** vllm-rs is at
fault. Fixed upstream in vllm-project/vllm#69671 (merged 2026-12-25):
the `function_call_output` arm now routes through the shared
`convert_content_parts` lowering so `input_image` parts are accepted like
message content. Backport with live GLM-5.3-Flash + vllm-rs validation:
wtdcode/vllm-backport#155 (same one-function change). Related
Python-frontend PRs: vllm#54786, #61340, #64961. This image's vllm-rs
predates the fix. pi's own tracking: earendil-works/pi discussion #9516
("tool-result images in function_call_output dropped by compatible
gateways") asks for an official-form-vs-gateway-fallback switch; pi#13424
documents the completions-lift drawback (models can read the "Attached
image(s) from tool result:" user turn as the person speaking).

**Validated request shapes (against this deployment):**

| Protocol | Tool-result shape | Result |
| --- | --- | --- |
| /v1/responses | function_call_output parts array incl. input_image | **400** |
| /v1/responses | function_call_output text parts (or string) + image as a following user message | 200 |
| /v1/chat/completions | tool message content parts incl. image_url | 200 (lenient) |
| /v1/chat/completions | tool message string + image as a user message | 200 |

**Fix and mitigations (all unblock a poisoned session):**

0. **The real fix: a vllm-rs carrying vllm#69671** - bump the base image
   once a ROCm build includes the 2026-12-25 merge, or backport the
   one-function patch (`into_text_content()` -> `convert_content_parts()`
   in `rust/src/server/src/routes/openai/responses/convert.rs`) if the
   image build ever compiles vllm-rs. **Done 2026-12-26: from-source
   vllm-rs rebuild -> digest `95b8fe83...` (see above).**
1. **(Fallback - no longer needed.) Switch the provider to `api: openai-completions`** - pi-ai then encodes
   image tool results correctly (text + following user-message image); full
   vision retained; profile hot-reloads. Re-add the completions-only compat
   fields (`compat.supportsReasoningEffort`, `compat.maxTokensField`) and
   re-verify `contextWindow`/`maxTokens` survive the switch (see gotchas).
2. **Patch pi-ai's responses adapter** to emit images as a following user
   message, mirroring its completions adapter - the durable fix that keeps
   Responses; requires a DSH server restart; worth upstreaming. Sketch: in
   `convertToolResultOutput` always return the text form; in the
   `msg.role === "toolResult"` branch, when the content has images and
   `model.input.includes("image")`, push a
   `{role: "user", content: [input_image...]}` message right after the
   `function_call_output`.
3. **Remove `image` from the provider's `input` list** - the gate above then
   sends text-only tool results (placeholder "(see attached image)").
   User-message images are unaffected (that path is not gated). Costs
   tool-result vision only.

## Other DSH/pi-ai gotchas on this stack

- **`compat.supportsReasoningEffort` and `compat.maxTokensField` are
  `openai-completions`-only**; DSH refuses a provider that combines them
  with `api: openai-responses`.
- **Protocol switches silently drop `contextWindow`/`maxTokens`** from the
  provider model entry - re-check them after any `api:` change, or DSH
  shows a full context bar and may mis-cap turns.
- **No thinking before tool calls, on either protocol** (direct probes):
  reasoning streams at high/max effort without tools, but tool-call turns
  emit none. DSH reads `delta.reasoning` correctly on completions.
- **pi-ai's 300 s stream-idle timeout vs queueing:** at `--max-num-seqs 8`
  with deeper queues, a request can wait >300 s before its first SSE byte
  and get aborted client-side; with `retryPolicy.maxRetries: 50` this can
  look like a retry wave (10 client aborts observed in 30 minutes under
  8-running / 9-waiting load). Distinct from an engine stall: generation
  keeps flowing (~450 tok/s aggregate).
- **Low reasoning effort emits no thinking tokens at all** - use high (or
  request max explicitly per turn) when reasoning matters.

## Video from DSH: not possible on either protocol

pi-ai 1.10.0 models message content as `TextContent | ImageContent` only
(`dist/types.d.ts`; the upstream request earendil-works/pi#3200 is open), so
DSH cannot attach a video on either `openai-responses` or
`openai-completions`. On top of that the OpenAI Responses schema has no video
part (openai-node#1778 closed not planned; vllm#32685 likewise) and this
Rust frontend's `/v1/responses` rejects `input_video` with a deserialize
error. The deployment is not the limit: `/v1/chat/completions` accepts
`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`
and was validated with a 4 s testsrc clip (`deploy/warmup-paths.py` step 6).

Ways to use video:

- POST directly to `/v1/chat/completions` with the `video_url` block (base64
  the mp4 into it); this is the full native temporal path;
- extract frames with `ffmpeg` and send the PNGs as images: in a user message
  on `openai-responses`, or in a tool result now that `95b8fe83` is deployed.

## What the stack serves (vllm-rs frontend)

| Endpoint | Status |
| --- | --- |
| /v1/chat/completions | 200 |
| /v1/completions | 200 |
| /v1/responses | 200 |
| /v1/models, /health, /metrics | 200 |
| /v1/embeddings | 404 |
| /v1/messages (Anthropic-style) | 501 |

So of pi-ai's many adapters only `openai-completions` and
`openai-responses` can drive this deployment.

## Incident log

- **2026-12-26 ~17:50 CET:** session `969e2428` (glm_loop multimodal
  investigation) hit the function_call_output 400 five times in a row after
  a tool returned an image; every subsequent turn of the session failed.
  Root-caused the same day; verdict corrected after upstream research:
  vllm-rs bug, fixed upstream in vllm#69671 (merged 2026-12-25).
- **2026-12-26 22:15Z:** from-source vllm-rs rebuild (95b8fe83...) deployed;
  the failing shape returns 200 again (the history-replay path is open);
  stay on `openai-responses`.

## References (researched 2026-12-26)

- OpenAI Responses API reference - `output: string or array of
  ResponseInputTextContent or ResponseInputImageContent or
  ResponseInputFileContent`:
  https://developers.openai.com/api/reference/resources/responses
- OpenAI function-calling guide - multimodal tool outputs:
  https://developers.openai.com/api/docs/guides/function-calling
- openai-python SDK type for the item:
  https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_function_tool_call_output_item.py
- Upstream vllm fix, MERGED 2026-12-25:
  https://github.com/vllm-project/vllm/pull/69671
- Backport PR with live GLM + vllm-rs validation:
  https://github.com/wtdcode/vllm-backport/pull/155
- Related Python-frontend PRs: vllm#54786, vllm#61340, vllm#64961
- pi's own tracking: earendil-works/pi discussion #9516, issues #9518,
  #13424 - https://github.com/earendil-works/pi/discussions/9516
- OpenRouter accepts the same shape:
  https://openrouter.ai/docs/api_reference/responses/tool-calling