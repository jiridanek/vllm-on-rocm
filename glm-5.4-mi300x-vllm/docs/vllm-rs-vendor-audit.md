# The vllm-rs vendor binary — supply-chain audit (2026-12-26)

Why this exists: while fixing the `/v1/responses` `function_call_output` image
400 (vllm#69671), we tried to rebuild `vllm-rs` from public upstream source
and the rebuilt binary refused to start:

```
the Rust frontend cannot serve multimodal input for model `/modelcache/GLM-5.4-FP8`
(model_type `glm_loop`); pass --language-model-only to serve it as a text-only
model, or set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend
```

This document records what the vendor binary contains, where multimodal model
support is wired, what the vendor patch is, and how to regain a from-source,
patchable `vllm-rs` (which would also re-open the path to the vllm#69671 fix).

## Outcome (2026-12-26 22:15Z): rebuilt from source, deployed, verified

Applied the three PR #77220 Rust hunks + #69671 to the da11057e sparse
checkout in the build pod -> `cargo build --release --bin vllm-rs` (29.6 s
incremental) -> binary sha256 `3de927db...` (64,519,328 B) -> one layer
appended on the running image -> digest `95b8fe83...` -> rollout (after the
22m39s KFD boot wedge). Boot log now shows `model_type="glm_loop"
renderer=glm5_next` (vendor was `hf`). Validation: `/v1/responses`
`function_call_output` with `input_image` -> **200** (was 400); the 10-step
warmup is green (incl. vision and the testsrc video); tool calls and
cached-prefix paths unchanged.

## TL;DR

- The vendor `vllm-rs` (image `vllm/vllm-openai-rocm:glm54`, version
  `0.34.1rc1.dev316+gd2bc78fe4`) includes the **still-unmerged GLM-5.4 PR
  set** — chiefly [vllm#77220](https://github.com/vllm-project/vllm/pull/77220)
  (`[Model Support] GLM-5.4`, OPEN). That is the "private" code: it is public
  in review, just not merged into main yet.
- Multimodal support needs **two gates**:
  1. a `ModelProcessorSpec` for `glm_loop` → the PR adds
     `("glm_loop", "glm5_next")` to `MODEL_TYPE_ALIASES` in
     `rust/src/chat/src/multimodal/models.rs`;
  2. a chat renderer created with `multimodal=true` for `glm_loop` → the PR
     maps `glm_loop` to `Glm5Next` in `renderer/selection.rs` and widens the
     `.with_multimodal(...)` match in `backend/hf.rs`.
- Our from-source rebuild applied only the vllm#69671 patch — it had neither
  gate, hence the rejection. **With PR #77220's three Rust hunks (≈20 lines)
  + #69671, a from-source build should serve `glm_loop` multimodality again**
  (candidate — not yet rebuilt/tested).
- The dependency pins are identical to upstream `da11057e`: `smg-project/smg`
  rev `f23bf08` (crate `llm-multimodal` 1.16.0), harmony, zmq.rs, rust-pcre2 —
  verified from cargo checkout paths embedded in the vendor binary.
- Public `smg@f23bf08` `Glm53FlashSpec::matches` accepts only `glm53_flash` |
  `glm5_next`; smg **main** gained `glm_loop` on 2026-12-25 via smg#14501 but
  no released crate contains it (crates.io max 2.1.0).
- CVE-2026-116095 (smg `llm-multimodal` jpeg_turbo unbounded alloc) is fixed
  in our pinned rev (1.16.0 > first fixed 1.12.0). See the CVE section.

## What the vendor image contains (binary forensics, read-only)

`strings` on `/usr/local/lib/python3.14/dist-packages/vllm/vllm-rs` in the
running pod (the vendor build, 68,159,096 bytes):

- cargo git checkouts (compiled-in panic paths):
  - `smg-0c7d87cb6bfe2b37/f23bf08/crates/multimodal/src/...`
  - `harmony-b0702b6104fc9601/76e8494`, `rust-pcre2-3880d1963f2b84db/bb2f377`,
    `zmq.rs-25ea658524cc2297/67dcba9`
- `llm_multimodal` symbols (e.g. `jpeg_turbo::decode_jpeg_rgb`,
  `ModelRegistry`, `ModelProcessorSpec`) — the crate name inside smg.
- `crates/multimodal/src/registry/{glm53_flash,llama4,llava,minimax_m3,
  muse_spark,nemotron_omni,step3_vl}.rs` and
  `vision/processors/{glm53_flash,deepseek_v41,gemma4,inkling,...}.rs`
- string literals: `glm5_next` (6), `glm_loop` (1–2), `glm53_flash` (24).

Public `vllm @ da11057ed97a5f7caea26e61d8bda0c39165e1ba` `rust/Cargo.toml`
line 67:

```
llm-multimodal = { git = "https://github.com/smg-project/smg", rev = "f23bf087be275375580718c57067d5ad5e66fc49", default-features = false }
```

Same rev as the vendor's checkout. So the vendor's `vllm-rs` was built with
the public smg crate, and the difference is in the vllm Rust workspace —
exactly PR #77220's Rust hunks (below).

## How multimodal support is wired (public source @ da11057e)

`rust/src/chat/src/multimodal/models.rs` → `lookup_spec(metadata)` order:

1. local `SPECS` (step3_vl, muse_spark, hy_v4_vl, inkling2 — models
   `llm-multimodal` does not ship yet),
2. `MODEL_TYPE_ALIASES` — at da11057 only `("kimi_k31", "kimi_k3")`, then
3. `llm_multimodal::ModelRegistry::for_format(EncoderInputFormat::Reference).lookup(metadata)`.

`smg@f23bf08` `crates/multimodal/src/registry/glm53_flash.rs` —
`Glm53FlashSpec::matches`:

```rust
matches!(metadata.config_model_type(), Some("glm53_flash" | "glm5_next"))
    || ["glm-5.3-flash", "glm5.3-flash", "glm-5-next", "glm5-next"]
        .iter().any(|name| id.contains(name))
```

→ `glm_loop` matches nothing → `lookup_spec` returns `None` → `Error::MultimodalModelUnsupported`
(`rust/src/chat/src/error.rs`).

Second gate — renderer: at da11057 `backend/hf.rs` L143 does
`.with_multimodal(model_type == "glm5_next")` (main later moved this to
`renderer/glm5_next/mod.rs`). Even with a spec, a `glm_loop` model would get a
non-multimodal renderer → `Error::UnsupportedMultimodalRenderer`. The vendor
log confirms its renderer is `hf` for glm_loop:
`loaded chat backend with Hugging Face model files ... model_type="glm_loop" renderer="hf"`.

Python side: `vllm/models/glm_loop/common/multimodal.py` imports from
`vllm/models/glm5next/common/multimodal.py` — same family wiring.

IPC: the Python↔Rust protocol (vllm/v1/utils.py, vllm/v1/engine/core.py, CLI)
is byte-identical between vendor and upstream da11057e — that is why the
rebuilt binary started fine and only failed at the multimodal spec lookup.

## What the vendor patch is: vLLM PR #77220 (OPEN as of 2026-12-26)

[vllm#77220](https://github.com/vllm-project/vllm/pull/77220) `[Model Support]
GLM-5.4` (head f7cfc345) touches three Rust files exactly:

- `rust/src/chat/src/multimodal/models.rs` — add to `MODEL_TYPE_ALIASES`:
  `("glm_loop", "glm5_next"), // GLM-5.4 ships GLM-5.3-Flash's processor and media tokens unchanged.`
- `rust/src/chat/src/renderer/selection.rs` — add
  `pub const GLM_LOOP_MODEL_TYPE: &str = "glm_loop";` and
  `Self::GLM5_NEXT_LITERAL | Self::GLM_LOOP_MODEL_TYPE => Self::Glm5Next,`
- `rust/src/chat/src/backend/hf.rs` — `.with_multimodal(matches!(model_type,
  RendererSelection::GLM5_NEXT_LITERAL | RendererSelection::GLM_LOOP_MODEL_TYPE))`

[vllm#77252](https://github.com/vllm-project/vllm/pull/77252) `[ROCm] GLM-5.4`
(OPEN) adds the same alias (+ tests) but not the renderer gate.
No merged vLLM PR registers `glm_loop`; a code search for `glm_loop` in the
vllm repo returns nothing.

Crate side: smg PR #14501 `feat: support GLM-5.4 images` (merged 2026-12-25
05:16Z) adds `glm_loop` to `Glm53FlashSpec::matches` in smg main — *after*
crates.io `llm-multimodal` 2.1.0 was published (2026-12-24 22:35Z), so no
released crate has it. vLLM main (via #77711, merged 2026-12-25 04:58Z) now
pins crates.io `llm-multimodal 2.1.0` — still without `glm_loop`.
vLLM main's aliases are only kimi_k31→kimi_k3, qwen4_moe→qwen4_exp,
qwen2_5_vl→qwen2_vl (no GLM).

## Staging provenance and release state (verified 2026-12-26)

- **v0.36.0** was released 2026-12-25T10:21:27Z; **no v0.37.0 exists**
  (tags/PyPI stop at v0.36.0; no milestone). v0.36.0 release notes mention
  no GLM-5.4 / glm_loop; the v0.36.0 tag has no `vllm/models/glm_loop/`.
- The official recipe <https://recipes.vllm.ai/zai-org/GLM-5.4> says:
  "Requires vLLM >= 0.37.0 (not released yet — nightly wheel)", "no vLLM
  release supports GLM-5.4 yet", names `vllm/vllm-openai:glm54` /
  `vllm/vllm-openai-rocm:glm54` as the docker images, and sets
  `frontend rust` / `VLLM_USE_RUST_FRONTEND=1`. (The recipe YAML is merged
  in main — the model code PRs are not.)
- **Image versions** (verified by reading the wheel metadata layer):
  - `vllm/vllm-openai-rocm:glm54` — `0.34.1rc1.dev316+gd2bc78fe4.rocm100`,
    pushed 2026-12-23T13:32:23Z, digest `sha256:e9fdd248…` (our base).
    Tag-movement re-check 2026-12-26 22:30Z: **not possible from this Mac** -
    `crane digest quay.io/vllm/vllm-openai-rocm:glm54` returns 401
    `Could not find robot with specified username` (the quay API also 401).
    Re-check with a valid quay credential; the tag is mutable.
  - `vllm/vllm-openai:glm54` — `0.17.2rc1.dev11545+gd523fb57c.d20261224`,
    re-pushed 2026-12-25T10:24:43Z (both amd64 + arm64).
  - The `0.1.dev26450+g3f71d086c` string quoted in some discussions is an
    **older NVIDIA glm54 build**, not the ROCm image.
- **Vendor source is private**: image labels say
  `inferact.dev/source-repo=git@github.com:Inferact/vllm-internal.git`,
  branch `v/gff-amd-mxfp8-hc`, commit `d2bc78fe…`, buildkite image-build
  #5836. `Inferact/vllm-internal` returns 404; the commit is not in
  vllm-project/vllm; no public branch/trace. (Inferact's public org has no
  vLLM fork.) So "private staging" is evidenced only by the labels.
- **GLM-5.4 PRs are all OPEN**: #77220 [Model Support] GLM-5.4 (also the
  Rust hunks), #77252 [ROCm] GLM-5.4 (alias + tests only), plus stacked
  ROCm PRs #77698, #77580, #78106, #78071 (branches stacked on #77220/#77252).
  #77289 is DFlash2/DSpark (draft, no rust). #77269 is an ISSUE, not a PR.
- `rust/README.md`: "experimental, and not feature-complete"; on main
  `VLLM_USE_RUST_FRONTEND` now defaults to `auto` (Rust when it can serve
  the config).

## Candidate from-source rebuild recipe (to test)

1. upstream vllm rust @ da11057e (sparse checkout already in the build-pod
   workspace `/modelcache/vllm-rs-src`),
2. apply PR #77220's three Rust hunks (above) — alias + selection const/arm +
   hf.rs with_multimodal match,
3. re-apply the vllm#69671 `convert.rs` one-liner
   (`output.output.into_text_content()?` → `convert_content_parts(output.output)?`),
4. `cargo build --release --bin vllm-rs`, append as one image layer (the
   crane-append procedure from the earlier attempt still applies),
5. boot-test: spec must resolve (`renderer=hf`, multimodal on), then
   `/v1/responses` must accept `function_call_output` with `input_image` (200) —
   and re-run the warmup (images/video/tools) to confirm no regression.

## Risks / governance notes

- **Loss of patchability**: logic moved from readable in-container .py to a
  source-stripped Rust ELF built from commits not yet merged upstream. This
  blocked the one-line vllm#69671 fix until we mapped the gates (this doc).
- **No Python multimodal fallback**: vllm PR #67237 (merged 2026-11-16)
  removed the Python multimodal preprocessor for GLM-5.3-Flash; the GLM-5.4
  docs (PR #77220) say multimodal requires the Rust frontend. `VLLM_USE_RUST_FRONTEND=0`
  does NOT restore media — Python serves these checkpoints text-only
  (`limit_mm_per_prompt={"image":0,"video":0}`).
- **vllm-rs is experimental**: rust/README.md says "experimental, and not
  feature-complete"; original history is Inferact/vllm-frontend-rs (archived),
  moved into vllm by PR #43283 (2026-05-22).
- **Media-ingress security**: `llm-multimodal` wraps native decoders
  (libjpeg-turbo, libwebp, ffmpeg). CVE-2026-116095 = unbounded allocation in
  `jpeg_turbo::decode_jpeg_rgb` of smg `crates/multimodal` (CVSS 5.3, CWE-400/789;
  GHSA-55xq-367r-px8q); affects smg 1.7.0–1.10.1; fixed by smg PR #2569
  (commit 8f51b57e), released in smg v1.11.0 = crate llm-multimodal 1.12.0
  (smg tag and crate versions are offset; crates.io 1.11.0 is still vulnerable).
  **Our pinned rev (smg f23bf08 = llm-multimodal 1.16.0) is after the fix.**
- **Mutable tag / ABI fragility**: `:glm54` is refreshed in place; rebasing
  custom gfx942 fatbins onto a refreshed image risks silent Python regressions
  or Python–Rust IPC drift.
- **Governance**: Apache-2.0 allows binary redistribution without source; the
  GLM-5.4 support PRs are still in review.

## Other ways to get the vllm#69671 fix without a rebuild

- **HTTP shim**: proxy in front of :8000 rewriting a `function_call_output`
  containing `input_image` into an adjacent user `input_image` item before
  forwarding to vllm-rs (keeps DSH on openai-responses).
- **DSH provider switch to `openai-completions`** (pi-ai lifts tool-result
  images into a following user turn) — documented in docs/dsh-pi-ai-notes.md.
- **Wait for the vendor `glm54` refresh** (tag is mutable; still
  `sha256:e9fdd248…` on 2026-12-26 20:50 UTC).

## Red Hat internal context (Slack / GitLab / Jira / Sourcebot, 2026-12-26)

- **No internal trace of glm_loop**: Sourcebot code search over the indexed
  repos → 0 hits; GitLab `redhat/rhel-ai` mirrors of nm-vllm-ent (0.34 refs
  alias list = only kimi_k31→kimi_k3; 0.35/main adds qwen aliases) → no GLM
  alias, no `glm_loop` string; Slack and Jira → 0 for glm_loop / smg
  multimodal / jpeg_turbo / CVE-2026-116095 / vllm 69671. **No GLM-5.4
  ticket exists.** The alias is upstream work (PR #77220/#77252), not a
  Red Hat patch.
- Red Hat ships the Rust frontend by default since ~0.32 and **mandatory for
  all accelerators** since ~0.31 (cheimes, #wg-aipcc-3_6-release 2026-10-13);
  wheels are validated to contain `vllm/vllm-rs` (fondue !1321 RHAI-5374,
  !2003/!2021/!2131). Internal pins: llm-multimodal 1.14.0 (0.34 refs) →
  1.16.0 (0.35/main, smg f23bf08).
- **But the Rust frontend Tech Preview was pulled from the RHAII 3.6 release
  notes** (2026-12-16/17, #forum-rhaii-release) over FIPS non-compliance
  (sha2/blake3 in vllm-rs) and "major gaps"; it still ships in the wheel
  without advertising. FIPS validation is gating (RHAISTRAT-4675, in progress
  2026-12-26; RHAIRFE-4059). RHOAI 3.7 opt-in plans: RHAISTRAT-4669 / 4671
  (CUDA first; ROCm/Gaudi after; "engine-level parity (tool calling,
  multimodal, spec-decode) stays RHAII scope").
- Rust-frontend parity gaps reported internally: Responses 400s (vllm#76923,
  image+developer message — robshaw: "this is a rust issue"); tool-empty-list
  400 (#vllm-support, vllm#65547 python-only fix); coding-agent parity;
  KServe flag crash-loop (RHAI-137373). #69671 is not in the internal mirror
  yet.
- GLM-5.3 reference deployment on MI300X (RHAI-147972, closed): vllm-rocm
  v0.31.0+rhaiv.5, `--tokenizer-mode glm5_next`, `VLLM_USE_RUST_FRONTEND=1`.
- CVE mirror: OSIM-131489 (closed 2026-10-25) — internal pins are above the
  fix.
- People: Rust frontend/FIPS — Will Eaton (weaton), Ben Browning (bbrownin),
  Christian Heimes (cheimes), Tyler Smith (tysmith); RHAII vLLM — yfama,
  selbi, takumar, dtrifiro; tool calling / Responses — tibrahim, yzong,
  mayoub, robshaw.

## External research status

- Verified 2026-12-26 via ketch/gh/glab/Slack/Jira/Sourcebot (4 research
  subagents): llm-multimodal wiring, CVE, PR states, staging provenance,
  Red Hat internal context (above).
- Not verifiable: the vendor source commit d2bc78fe (private repo), a formal
  "embargo" process, an OSV/GHSA ecosystem range for the CVE.

## References

- https://github.com/vllm-project/vllm/pull/77220 — [Model Support] GLM-5.4 (OPEN)
- https://github.com/vllm-project/vllm/pull/77252 — [ROCm] GLM-5.4 (OPEN)
- https://github.com/smg-project/smg/pull/14501 — feat: support GLM-5.4 images
- https://github.com/vllm-project/vllm/pull/69671 — function_call_output image fix
- https://github.com/vllm-project/vllm/pull/77711 — llm-multimodal 2.1.0 bump
- https://github.com/vllm-project/vllm/pull/67237 — require Rust preprocessing for GLM-5.3-Flash
- https://github.com/vllm-project/vllm/pull/43283 — move vllm-frontend-rs into vllm
- https://github.com/smg-project/smg/pull/2569 — CVE-2026-116095 fix
- https://github.com/advisories/GHSA-55xq-367r-px8q
- local files fetched during the audit: /tmp/vllm-multimodal.rs,
  /tmp/vllm-models.rs, /tmp/smg-glm53-registry.rs, /tmp/vllm-selection.rs
