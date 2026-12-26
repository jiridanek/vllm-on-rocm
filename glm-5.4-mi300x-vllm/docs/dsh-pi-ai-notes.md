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

The OpenAI Responses schema types `function_call_output.output` as a
**string**. vllm-rs (the Rust frontend serving /v1/responses) accepts a
string or a text-only parts array and rejects image parts with the error
above.

**Verdict.** The pi-ai `openai-responses` adapter is at fault: it passes a
universal-format concept (image tool results, which e.g. Anthropic's API
genuinely supports) into a text-only protocol field instead of
downconverting. Its own `openai-completions` adapter does the right thing -
text in the `tool` message, images as a **following user message**
(`openai-completions.js`, `if (hasImages && model.input.includes("image"))`).
vllm-rs is strict but correct, and its error message is precise. (Caveat:
OpenAI's live API was not probed from here; per the published schema it
would reject the array shape too.)

**Validated request shapes (against this deployment):**

| Protocol | Tool-result shape | Result |
| --- | --- | --- |
| /v1/responses | function_call_output parts array incl. input_image | **400** |
| /v1/responses | function_call_output text parts (or string) + image as a following user message | 200 |
| /v1/chat/completions | tool message content parts incl. image_url | 200 (lenient) |
| /v1/chat/completions | tool message string + image as a user message | 200 |

**Mitigations (all unblock a poisoned session; pick one):**

1. **Switch the provider to `api: openai-completions`** - pi-ai then encodes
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
  Root-caused the same day; see mitigations above.