# Artificer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/artificer-readme-dark-480x640.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/artificer-readme-light-480x640.png">
    <img alt="Artificer" src="assets/readme/artificer-readme-light-480x640.png" width="240" height="320">
  </picture>
</p>
<p align="center">Hero art originally generated with Grok Imagine; refined by TactCode.</p>

Artificer is a local LLM inference engine written in Rust. It loads **GGUF** models, runs them on the
**CPU** (AVX2 / AVX-512 kernels chosen at run time) or, optionally, on an **NVIDIA GPU via CUDA**, and serves
them through an **OpenAI-compatible HTTP API** and **MCP**. It is one binary (`artificer`). It needs no Python
or background services. You can bring your own GGUF, or download one from Hugging Face with the
opt-in `artificer pull` command. `run`, `serve` and `mcp` never use the network to fetch models.

Repository: <https://github.com/itm-tactcode/artificer>

- GGUF v2/v3 loader using `mmap` (weights are not copied onto the heap)
- Quants: F32/F16/BF16, Q4_0/Q4_1, Q5_0/Q5_1, Q8_0, Q2_K–Q6_K
- Tokenizers: SentencePiece unigram and GPT-2 byte-level BPE; Jinja chat templates read from the GGUF
- Sampling: greedy, temperature, top-k, top-p, seed, stop strings
- Streaming emits whole UTF-8 characters: a multi-byte character split across tokens (byte-fallback or
  byte-level BPE pieces) is held until it is complete, so CLI, SSE and MCP output has no stray U+FFFD
- Server: `GET /health`, `GET /v1/models`, `POST /v1/models/load`, `POST /v1/chat/completions` (SSE with
  `"stream": true`, OpenAI `tools` / `tool_calls`; optional request fields `overflow`, `history_summary` and
  `summary_budget` for long chats), `POST /v1/chat/cancel`, `POST /v1/chat/skip`, and MCP at `POST /mcp`
- MCP over stdio (`artificer mcp`), tools `chat` and `complete`
- Request limits (per request; the server keeps no session state): at most 256 messages, 200,000
  bytes of message content and a 1 MiB body. The bytes of a `history_summary` count toward the
  200,000, in every `overflow` mode including `error`. With `overflow` `compress` or `drop`, a chat
  over the message or byte limit has its oldest whole turns dropped (`trimmed_messages` says how
  many); with `error`, or when one message alone is over a limit, the request gets a 400.
  `history_summary` is also capped at 30% of the model's context in tokens: over that, the request
  gets a 400 "history_summary too large: ..." that states the limit and the size received (never
  the summary text), before any model call. A summary the server wrote at the default 20% summary
  size is under the cap.
- `artificer perplexity`: same method as llama.cpp `llama-perplexity` (default mode, pinned `8642541b`)

## New in 0.2.2

0.2.2 adds model downloads to the desktop app, hardens the local model store, and extends the experimental Vulkan compute backend, which is off by default.

- **Model downloads in the desktop app.** The **Pull a model** panel downloads a GGUF file from Hugging Face into the same model store that `artificer pull` uses. You can cancel a download, then load or remove pulled models. See [Downloading models](#downloading-models).
- **Model store.** Pulls and removals are serialized. On Windows, transient errors when reading or replacing the manifest are retried. Reading the manifest is limited in size, refuses symbolic links and Windows link reparse points, and detects a manifest swapped before it is opened.
- **Desktop model switching.** A model start that times out after a newer choice replaced it now reports that it was superseded.
- **Windows builds.** The Windows binaries no longer embed the build runner's paths, and CI checks the Windows builds for remaining paths.
- **Experimental Vulkan compute backend.** Builds with `--features vulkan` add more weight types, device-resident layers, and batched prefill with cooperative-matrix products where the device supports them. The release downloads do not include it. See [Experimental Vulkan compute backend](#experimental-vulkan-compute-backend).

### 0.2.1

0.2.1 adds opt-in model downloads, live output in `artificer run`, and an experimental Vulkan compute backend that is off by default.

- **Model downloads from Hugging Face (opt-in).** `artificer pull <org>/<repo> <file.gguf>` (or `artificer pull <org>/<repo>:<file.gguf>`) downloads a GGUF file into a local model store, and `--mmproj` also downloads a companion vision projector from the same repository. Each file is checked against the repository's SHA-256 before it is moved into the store, and an interrupted download resumes where it stopped. `artificer ls` lists the pulled models with their size and digest, and `artificer rm <ref>` removes one. `artificer run` and `artificer serve` accept a pulled reference such as `<org>/<repo>:<file.gguf>` in place of a file path, and so does `--mmproj`. Downloads are the only network access, and they happen only when you run `artificer pull`. `run`, `serve` and `mcp` stay fully offline. See [Downloading models](#downloading-models).
- **Live output in `artificer run`.** `artificer run` now writes the reply to stdout as it is generated, for text and image runs alike, instead of printing it all when generation ends. When output is piped, the bytes are the same as before, followed by the same single trailing newline. The timing summary still goes to stderr after generation. If the program reading stdout closes the pipe early (for example `artificer run ... | head`), `artificer run` stops writing and exits with code 0.
- **Experimental Vulkan compute backend.** Builds with `--features vulkan` (off by default) can run on a Vulkan 1.3 compute device, written directly against Vulkan (`ash`, GLSL 450 shaders compiled to SPIR-V), without wgpu. `--backend vulkan` fails with a clear error when Vulkan is not available, and `--backend auto` falls back to the CPU. It checks correctness and conformance, not speed. The release downloads do not include it. See [Experimental Vulkan compute backend](#experimental-vulkan-compute-backend).
- **Release packaging.** Every release archive now includes `SECURITY.md`, the macOS desktop zip unpacks into a single top-level folder, and the macOS minimum version is 11.0 everywhere it is declared.

### 0.2.0

0.2.0 adds **image input** for vision models on the CPU. Start `artificer serve` with `--mmproj PATH` (the model's vision projector GGUF) and `POST /v1/chat/completions` accepts a message `content` array of `text` and `image_url` parts, where each image is a base64 `data:` URL of a PNG or JPEG. `artificer run --image PATH` (repeatable, up to 4 by default) asks about images together with an explicit `--mmproj PATH`. The desktop app can attach, paste or drag and drop images, and lets you pick the projector; its chat history keeps text only, with an "image not stored" placeholder for each image. Image input needs the CPU backend, and Gemma 3 projectors are not supported yet. The `smollm` byte-level BPE pre-tokenizer is implemented, so models that name it, such as SmolVLM-256M-Instruct, now load; before, they failed with `unsupported tokenizer pre-tokenizer ...`. See [Image input (vision models)](#image-input-vision-models).

On the CPU, 0.2.0 also makes prompt processing and token generation faster: every Q6_K matmul now quantizes its activations to Q8_K and uses the integer kernel on the shared thread pool, Q4_K prompt processing uses a multi-row kernel, Q4_K decode uses a wider kernel on CPUs with AVX-512 VNNI, and RoPE uses a per-token cos/sin table. Outputs stay the same as the kernels they replace, except that Q6_K matmuls that used f32 activations before now use Q8_K activations, so logits can differ slightly. **Behavior change:** models under 1B parameters (counted from the GGUF's tensors) default to drop for long chats on every backend, and compress is refused for them unless you pass `serve --allow-small-model-compress` or set `ARTIFICER_ALLOW_SMALL_MODEL_COMPRESS=1`. The release keeps the same layout as before: six archives (the command-line binary and the desktop app for Linux x86_64, Windows x86_64 and macOS aarch64) plus `SHA256SUMS`. Long-chat memory is still experimental for all models. See [SECURITY.md](SECURITY.md).

### 0.1.4

0.1.4 has two changes that can break an existing setup. **Breaking:** a model whose byte-level BPE vocabulary names a `tokenizer.ggml.pre` that Artificer does not implement now fails to load with a clear error (`unsupported tokenizer pre-tokenizer ...`) instead of silently using the Llama-3 pre-tokenizer, which could give wrong token ids. A missing `tokenizer.ggml.pre` still means the GPT-2 pre-tokenizer, `llama-bpe` is accepted as Llama-3, and SentencePiece vocabularies are not affected. This refusal does not add support for such models (for example SmolLM2). **Behavior change:** the desktop app no longer sends `ARTIFICER_API_KEY` to a server already listening on `127.0.0.1:8080` unless `ARTIFICER_DESKTOP_TRUST_REUSE_KEY` is set to exactly `1` or `true`. On the CPU, the server now reuses the matching start of the previous turn's prompt from its KV cache, which is on unless `ARTIFICER_KV_PREFIX_REUSE` is `0`, `false`, `off` or `no`; `timings.reused_prompt_tokens` reports how many prompt tokens were reused. Tool calling accepts dotted ASCII tool names such as `fs.read`, refuses duplicate tool names (including names that differ only by case or by `.` against `_`), and takes up to 64 tools per request (was 32); an invalid tool name echoed in an error is sanitized. Tool calls are read only from the text after a thinking reply's first `</think>`, and a reply still inside an unclosed `<think>` returns no `tool_calls`. `artificer serve` stops gracefully on SIGTERM or SIGINT (Ctrl+C) on Unix, waiting up to 10 seconds for open connections. A successful `POST /v1/models/load` no longer returns `"path"`; it returns `id`, `object` and `backend`. The macOS desktop zip now includes `README.md`. Windows CUDA support is compile-checked in CI only and has not been runtime-tested on a Windows GPU; the Windows downloads stay CPU-only. The release keeps the same layout as before: six archives (the command-line binary and the desktop app for Linux x86_64, Windows x86_64 and macOS aarch64) plus `SHA256SUMS`. Long-chat memory is still experimental for all models. See [SECURITY.md](SECURITY.md).

### 0.1.3

0.1.3 adds per-request thinking off for `/v1/chat/completions` (`think`, `chat_template_kwargs` and `reasoning_effort`; see [Turning thinking off for one request](#turning-thinking-off-for-one-request)) and tighter limits on the server: an incoming `history_summary` over 30% of the model's context gets a 400, and the `tools` catalog now counts toward the 200,000-byte prompt limit and is itself limited to 100,000 bytes. The summarizer used for long-chat compression keeps every new fact, with newer values replacing older ones. Tool calls are handled more strictly: a call to a tool the request did not declare comes back as plain text, an unclosed `<tool_call>` keeps the calls parsed before it, and a reply that stopped at `max_tokens` reports `finish_reason` `"length"` even when it contains tool calls. In the desktop app, the context meter updates while a reply streams, the thinking timer leaves out the time spent reading the prompt, a note says when a reply stopped at the token limit before an answer and the question was not kept in the chat history, and scrolling up in the transcript stops it from following new text until you scroll back down or click **Jump to latest**. Long-chat memory is still experimental for all models. See [SECURITY.md](SECURITY.md).

### 0.1.2

0.1.2 adds long-chat compression on the server (experimental), an Options panel and context meter in the desktop app, server reuse with a key, `artificer run --hide-thinking`, and stricter limits when loading GGUF files. Long-chat memory is experimental for all models: after several automatic compressions the model can lose earlier facts or state wrong values, so restate details that matter. See the 0.1.2 release notes and [SECURITY.md](SECURITY.md).

### 0.1.1

0.1.1 is a security update for the local server (`artificer serve` and the server the desktop app starts). The server
now checks the `Host` and `Origin` headers, requires `Content-Type: application/json` on every `POST`, can require an
API key (`--api-key` / `ARTIFICER_API_KEY`), and no longer includes file paths or model file content in model load
errors. A non-loopback `--host` no longer starts without a key unless you pass `--allow-insecure-bind`. Some changes can break existing setups; see the
[0.1.1 release notes](https://github.com/itm-tactcode/artificer/releases/tag/v0.1.1) and [SECURITY.md](SECURITY.md).

### 0.1.0

0.1.0 was the first release. It shipped:

- the `artificer` CLI (`run`, `bench`, `perplexity`, `serve`, `mcp`) for Linux x86_64, Windows x86_64 and macOS
  aarch64. Linux CUDA is the only GPU build in 0.1.0; the Windows and macOS downloads run on the CPU.
- the desktop app (Tauri 2) as a download for all three OS. It was new in 0.1.0; it runs on the CPU and starts its own
  local server (or reuses an `artificer serve` already running on port 8080); see [Install a release binary](#install-a-release-binary) for what each OS needs.

Please report bugs and problems in the repository's GitHub issues:
<https://github.com/itm-tactcode/artificer/issues>. Include the OS, the CPU, the asset you downloaded, the model's
architecture and the exact error text.

## Downloading models

`artificer pull` downloads GGUF files from Hugging Face into a local model store. It is the only command that uses the network.

```bash
artificer pull <org>/<repo> <file.gguf>
artificer pull <org>/<repo>:<file.gguf>
artificer pull <org>/<repo> <file.gguf> --mmproj <projector.gguf>
artificer ls
artificer run <org>/<repo>:<file.gguf> -p "Hello"
artificer rm <org>/<repo>:<file.gguf>
```

- **Options.** `--revision REV` picks a branch, tag or commit (default `main`). `--sha256 HEX` pins the expected SHA-256 of the model file and must agree with the repository. `--mmproj FILE` downloads a companion vision projector from the same repository; it takes `<file.gguf>` or `<org>/<repo>:<file.gguf>`.
- **Verification.** The expected SHA-256 comes from the repository metadata. The download goes to a `.part` file, is hashed when complete, and is moved into the store only when the digest matches. On a mismatch the partial file is deleted and nothing is kept. An interrupted download resumes with an HTTP Range request when the server supports it.
- **Transport.** Downloads use HTTPS only. Redirects are followed by hand with a limit, a redirect from HTTPS to HTTP is refused, and hosts that are or resolve to private or otherwise non-public addresses are refused. If `HF_TOKEN` is set, it is sent as a bearer token to the original host only, for repositories that need it.
- **Store location.** `ARTIFICER_MODELS_DIR` when set and not empty; otherwise `$XDG_CACHE_HOME/artificer/models` (or `$HOME/.cache/artificer/models`), and `%LOCALAPPDATA%\artificer\models` on Windows. Files are stored as `<store>/<org>/<repo>/<file>`, with a `manifest.json` that lists them. Names are checked so that nothing is written outside the store.
- **Listing and removing.** `artificer ls` prints each pulled model's reference, size, the first 12 digits of its SHA-256, and its projector if it has one. `artificer rm <ref>` takes the full `<org>/<repo>:<file.gguf>` reference, or a file name or `<org>/<repo>` that matches exactly one entry, and removes the model, its partial download, and its projector when no other entry uses it.
- **Using pulled models.** `artificer run <MODEL>`, `artificer serve <MODEL>` and `--mmproj` use an existing file path as before. When the argument is not an existing path, the store is searched for a matching reference. `artificer mcp`, `bench`, `perplexity` and `inspect` take a file path.
- **Desktop app.** The desktop app can pull models too. Open **Pull a model** under the weights rows, enter `<org>/<repo>:<file.gguf>` (or `<org>/<repo> <file.gguf>`), optionally a projector file from the same repository and a revision, and click **Pull**. A progress line shows the bytes received, and **Cancel** stops the transfer and keeps the partial download, so pulling the same model again resumes it. The panel lists the pulled models with their size, the start of their SHA-256 and their projector; **Load** loads a pulled model the same way as a picked file, and **Remove** deletes it from the store. The desktop app uses the same store, the same `ARTIFICER_MODELS_DIR` setting and the same checks as `artificer pull`, and shares the store with the command line. It contacts the network only when you start a pull (the **Pull** button or Enter in a field); loading models, chatting, the built-in server and MCP stay offline.
- **Offline builds.** Downloads are compiled in by the default `pull` feature. A CLI built with `--no-default-features` has no download code; `artificer pull` then explains that download support is not compiled in, while `ls`, `rm` and pulled references still work.

## Image input (vision models)

Image input is new in 0.2.0 and runs on the **CPU backend only**. A vision model is two GGUF files: the text model and its vision projector (`mmproj`). Artificer uses only the projector you name; a projector next to the model is never picked up on its own. Idefics3 / SmolVLM projectors are supported (tested with SmolVLM-256M-Instruct). Gemma 3 projectors are refused when the projector is loaded: the Gemma 3 encoder is not supported yet. With `--backend cuda`, `--mmproj` stops with `--mmproj needs the CPU backend in this release`.

Images must be PNG or JPEG; the format is detected from the file's bytes, not from a declared type. Other formats (GIF, WebP, BMP, TIFF and others) are refused. Defaults, each adjustable with a `serve` or `run` flag:

| Limit | Default | Flag |
|---|---|---|
| Images per request | 4 | `--image-max-count` |
| Bytes per image | 8 MiB | `--image-max-bytes` |
| Pixels per side | 8,192 | `--image-max-side` |
| Pixels per image | 32 MP | `--image-max-pixels` |
| Decoded RGB bytes over all images of one request | 384 MiB | `--image-max-request-decoded-bytes` |
| Image slices per image (the overview tile is extra) | 16 | `--image-max-tiles` |
| Encoder memory per image | 512 MiB | `--image-activation-budget-bytes` |
| Time for reading all images of one request | 120 s | `--image-encode-timeout` |

The `--image-*` flags need `--mmproj`.

**HTTP API.** Start the server with the projector:

```bash
artificer serve path/to/model.gguf --mmproj path/to/mmproj.gguf
```

Then send `content` as an array of parts in a user message. Only base64 `data:` URLs are accepted; `http:`, `https:` and `file:` URLs and plain paths get a 400. `detail` may be `auto`, `low` or `high`; `low` uses one slice.

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
        {"type": "text", "text": "What is in this image?"}
      ]
    }
  ]
}
```

Without a projector, a request with an image gets a 400. Errors name the part or image by its position and never repeat the image data or a file path. The 1 MiB body limit stays for requests without images; with a projector loaded, requests with images may be larger, up to the image limits above. `usage.prompt_tokens` includes the positions the images take. With `overflow` `drop`, the oldest whole turns are removed together with their images. With `overflow` `compress`, the summarizer cannot see images and reads each one as the text `[image]`, and the summary is text only.

**CLI.** `artificer run` takes images with the prompt:

```bash
artificer run path/to/model.gguf --mmproj path/to/mmproj.gguf --image photo.png -p "Describe this image."
```

`--image` is repeatable, up to 4 by default. The images come first in the user turn, then the prompt text. `--image` without `--mmproj`, `--mmproj` without `--image`, or `--image` with `--raw` is an error. Errors name the image by its position and file name only, for example `--image 2 (cat.png): file not found`.

**Desktop app.** Use **Attach** to pick PNG or JPEG files, or paste or drag and drop images into the message box. Pick the projector with the app's projector control. The projector can be chosen only for the server the app starts itself; a server the app reuses on `127.0.0.1:8080` keeps the projector it was started with. While the images are read, the app shows "Reading image..."; Stop cancels it. The transcript and the chat history keep text only: each sent image is shown as its file name and "image not stored", and image data is not saved.

**Tokenizer.** SmolVLM and SmolLM models use the `smollm` pre-tokenizer (`tokenizer.ggml.pre`), which 0.2.0 implements. `smollm2` is not a name llama.cpp uses and is still refused.

## Model ids and local paths

`GET /v1/models` returns the model **id**, never a filesystem path. By default the id is the
file stem of the GGUF (for `path/to/your-model.gguf` that is `your-model`), or the name given
with `--model-id`. Use `--model-id` when the file name itself should not be shown to clients.
After `POST /v1/models/load`, the id is the file stem of the newly loaded GGUF.

Choose a local GGUF by path on the command line: `artificer serve path/to/your-model.gguf`.
`POST /v1/models/load` takes that same absolute path in its request body
(`{"path": "<absolute path>"}`). A successful load answers with `id`, `object` and `backend`
only; it does not echo the path. `GET /health` does not include a model id or a path.
Load errors do not include file paths or model file content (since 0.1.1).

## Architecture support

RoPE layout is chosen per architecture and follows llama.cpp `llama_model_rope_type` (pinned v0.8.0,
`8642541b`; table in `crates/core/src/config/arch.rs`). The loader accepts these `general.architecture` values:

| Arch | RoPE | CPU | CUDA | Checked against a model |
|---|---|---|---|---|
| `llama`, `llama4`, `deci`, `deepseek` (dense), `baichuan`, `internlm2`, `minicpm`, `xverse`, `olmo`, `command-r` | NORM | yes | yes | `llama` (a small llama-architecture GGUF); Llama-3.2-3B-Instruct Q4_K_M with RoPE frequency factors vs llama.cpp, CPU and CUDA (Linux) |
| `nemotron_h` (Mamba-2 SSM + attention hybrid) | none | yes | yes | Nemotron-3-Nano 4B |
| `qwen2`, `qwen3` | NEOX (+ per-head q/k RMSNorm on `qwen3`) | yes | **no** (CPU only) | Qwen3-0.6B and Qwen2.5-0.5B-Instruct Q8_0 vs llama.cpp, CPU |
| `qwen`, `gemma`, `gemma2` (sliding window), `gemma3`, `nemotron` | NEOX | yes | **no** (CPU only) | no: NEOX per llama.cpp, untested |
| `phi3`, `stablelm`, `starcoder2`, `openelm`, `exaone` | NEOX | yes | **no** (CPU only) | no: **NEOX per llama.cpp, untested** |
| `olmoe` (MoE) | NEOX (+ full-width q/k RMSNorm) | **experimental**, needs `--experimental-moe` | **no** | OLMoE-1B-7B-0924-Instruct Q4_K_M vs llama.cpp, CPU; has not passed all quality checks |
| `qwen2moe` (MoE + shared expert) | NEOX | **experimental**, needs `--experimental-moe` | **no** | Qwen1.5-MoE-A2.7B Q4_K_M vs llama.cpp perplexity, CPU; token and routing checks not scored |

"Untested" means no model of that architecture has been run against a reference. These arches were
switched from NORM to NEOX RoPE to match llama.cpp; `phi3` and `stablelm` use partial rotary. Treat their
output as unverified.

**CUDA is off for NEOX-RoPE architectures and MoE.** With `--backend cuda`, a model that uses NEOX
RoPE, has q/k-norm tensors (`attn_q_norm` / `attn_k_norm`) or has MoE router tensors (`ffn_gate_inp`) fails with
an error naming the architecture and the reason (`crates/core/src/model.rs`, `cuda_refusal_reason`). `run`, `bench`
and `perplexity` print it as:

```text
error: failed to load model `<path>`: backend: the CUDA backend does not support `<arch>` models yet: <reasons>. NEOX-RoPE architectures and MoE models run on the CPU only; use the CPU backend (--backend cpu).
```

For a model with MoE layers the error gets one more sentence at the end. For `olmoe` the full line is:

```text
error: failed to load model `<path>`: backend: the CUDA backend does not support `olmoe` models yet: it uses NEOX-style RoPE, it has q/k-norm tensors (attn_q_norm / attn_k_norm), it has MoE layers (ffn_gate_inp). NEOX-RoPE architectures and MoE models run on the CPU only; use the CPU backend (--backend cpu). MoE is experimental and CPU-only: run it with --backend cpu --experimental-moe.
```

Run those models with `--backend cpu`. A CUDA port with its own CPU-vs-CUDA parity test may come in a future release (no date).

**MoE is experimental and off by default.** Two MoE families are implemented, both experimental and CPU only:
`olmoe` (OLMoE; softmax top-k router) and `qwen2moe` (Qwen1.5-MoE; softmax top-k router plus
a sigmoid-gated shared expert). Every command that loads a model needs `--experimental-moe` to load either of them:
`run`, `bench`, `perplexity`, `serve` (its flag also covers `POST /v1/models/load`) and `mcp` (both `chat` and
`complete`). With the flag, Artificer prints one warning and runs the model:

```text
experimental MoE: `olmoe` loaded with --experimental-moe; output is not validated
```

`run`, `bench` and `perplexity` print it to stderr as `warning: ...`; `serve` and `mcp` log it at WARN level. Without
the flag the model is refused with:

```text
`olmoe` is an MoE model; MoE support is experimental: pass --experimental-moe to load it
```

`run`, `bench` and `perplexity` prefix that with ``failed to load model `<path>`:``, so the line on stderr is
``error: failed to load model `<path>`: `olmoe` is an MoE model; ...``. `POST /v1/models/load` returns
`failed to load model: <text>`; any other load failure (a damaged or non-GGUF file) returns only `This file couldn't
be loaded. It may be damaged or not a supported GGUF model.`, with the details in the server log. For Qwen1.5-MoE
the warning and the refusal name `qwen2moe` instead of `olmoe`,
e.g. `` `qwen2moe` is an MoE model; MoE support is experimental: pass --experimental-moe to load it ``. Other MoE
architectures (`qwen3moe`, `deepseek2`, `deepseek` with `expert_count`) are still rejected at load. **CUDA refuses MoE
models (`olmoe` and `qwen2moe`) with or without the flag**; its error ends with
`MoE is experimental and CPU-only: run it with --backend cpu --experimental-moe.` An MoE family that passes its quality
checks will be listed here as supported and will not need the flag.

**OLMoE and runs of spaces.** OLMoE's vocabulary has dedicated tokens for runs of spaces. Raw text (`run --raw`,
`perplexity`) is split on them the same way llama.cpp does. Chat message text (`run` without `--raw`,
`/v1/chat/completions`, MCP `chat`) is tokenized as plain text, so a message that contains two or more spaces in a
row can get different token IDs from llama.cpp, and the output can differ.

## Platforms and requirements

**CPU requirement: x86_64 builds need AVX2 (x86-64-v3: Intel Haswell / AMD Zen 1 or newer).** A portable
binary is built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`; it crashes with an illegal instruction on CPUs
without AVX2. AVX-512 / VNNI kernels are still picked at run time when the CPU has them
(`crates/core/src/quant/simd.rs`). There is no x86-64-v2 (non-AVX2) build.

How the target CPU is set:

- [`.cargo/config.toml`](.cargo/config.toml) sets `[build] rustflags = ["-C", "target-cpu=native"]`, so a plain
  `cargo build` (and `scripts/install.sh`) produces a binary tuned for, and only safe on, the build machine.
- For a binary you copy to other machines, set `RUSTFLAGS`, which replaces the config value entirely:
  `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked -p artificer-cli`.
- CI ([`.github/workflows/build.yml`](.github/workflows/build.yml)) sets `RUSTFLAGS: "-C target-cpu=x86-64-v3"`
  on every x86_64 job (CLI and desktop app) and `-C target-cpu=apple-m1` on macOS.

| Platform | CPU | CUDA | CI |
|---|---|---|---|
| Linux x86_64 | Ubuntu 22.04+ or equivalent (glibc ≥ 2.34) | Supported (optional `cuda` feature). Needs the NVIDIA driver (`libcuda.so.1`) and, at run time, `libcudart` and `libcublas` (`.so.13`, `.12` or `.11`) and NVRTC (`libnvrtc.so.13` or `.12`). Not needed to build. Tested on one local NVIDIA laptop GPU only | CPU: build + tests on every push. CUDA: compile only on every push (no GPU, no CUDA tests run) |
| Windows x86_64 | Built and tested by CI only; **not verified on a Windows machine**. RAM is detected (total and available), so `--ctx` is shrunk to fit RAM as on Linux; peak RSS is Linux-only, so `bench` reports no RSS | **Compile-checked in CI only, not runtime-tested by TactCode** (no NVIDIA Windows machine). Needs the NVIDIA driver (`nvcuda.dll`) and, at run time, the CUDA 12 or 13 runtime DLLs (`cudart64_*.dll`, `cublas64_*.dll`, `nvrtc64_*_0.dll`) next to `artificer.exe` or in the toolkit's `bin` folder named by `CUDA_PATH`. The Windows downloads are CPU-only. Not needed to build. Reports welcome | CPU: build + tests on every push. CUDA: compile only on every push (no GPU, no CUDA tests run) |
| macOS aarch64 | **Unverified.** No NEON kernels yet, so the CPU kernels are scalar. RAM is detected (total only, so `--ctx` is fitted to total RAM); peak RSS is Linux-only, as on Windows | **Not supported** (no CUDA, no Metal) | Build + tests on **manual dispatch only**; not run on the current commit |
| Other (Linux aarch64, macOS x86_64, 32-bit) | Not built or tested | - | none |
| Desktop app (`desktop/`, Tauri 2) | Release download on all three OS: Linux x86_64 `.tar.gz` (Ubuntu 22.04+ with WebKitGTK 4.1), Windows x86_64 `.exe` (WebView2), macOS aarch64 unsigned `Artificer.app`. Added in 0.1.0 | - (talks to `artificer serve`, which picks the backend) | Linux: build + desktop tests + `.tar.gz` on every push (Ubuntu 22.04 runner). Windows: build + zip on every push. macOS: `Artificer.app` on manual dispatch only |

**CUDA is loaded at run time.** The `cuda` feature adds no crates and no build script: `libcudart`, `libcublas`,
NVRTC and the driver are opened with `dlopen`, and the kernels in `crates/core/src/backend/cuda_kernels.cu` are
compiled by NVRTC when the device starts. No CUDA toolkit or `nvcc` is needed to build. Without a GPU or the
libraries, `--backend cuda` fails with an error; `serve --cpu-fallback` serves on the CPU instead.

**Windows CUDA is compile-checked in CI only and has not been run by TactCode** (there is no NVIDIA Windows
machine). On Windows the libraries are opened with `LoadLibraryExW` and never from the current directory or `PATH`:

- the CUDA runtime, cuBLAS and NVRTC DLLs are looked up by file name in the folder of `artificer.exe` and in System32;
  if they are not there, in `%CUDA_PATH%\bin\x64` and then `%CUDA_PATH%\bin`, but only when `CUDA_PATH` is a plain local drive
  path such as `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0` (a UNC, network, device or relative path, or one
  containing `..`, is ignored);
- the NVIDIA driver (`nvcuda.dll`) is loaded from System32 only, never from the application folder or `CUDA_PATH`.

### Experimental Vulkan compute backend

An optional, experimental Vulkan compute backend is available in builds with `--features vulkan` (off by default). It is written directly against Vulkan 1.3 compute (`ash`, GLSL 450 shaders compiled to SPIR-V ahead of time); it does not use wgpu. Default CPU builds, CUDA builds and the release downloads do not include it and do not need a Vulkan loader.

```bash
cargo build --release --locked -p artificer-cli --features vulkan
artificer run model.gguf --backend vulkan -p "Hello"
artificer run model.gguf --backend auto -p "Hello"
```

- `--backend vulkan` fails with a clear error when this binary was built without `--features vulkan`, when the Vulkan loader is missing, or when no Vulkan 1.3 device with a compute queue is found. The loader is opened at run time, so a missing `libvulkan` is an error message, not a startup crash.
- `--backend auto` uses Vulkan when it is compiled in and a suitable device exists, and otherwise runs on the CPU.
- At start the backend logs the device name, Vulkan version, subgroup size and whether `VK_KHR_cooperative_matrix` is available.
- The backend runs F32, F16 and BF16 matrix-vector and matrix-matrix products, and `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K` and `Q6_K` matrix-vector and batched matrix products, plus RMSNorm, SiLU, gated SiLU and RoPE (NORM with optional frequency factors, and NEOX) on the device. Other tensor types, MoE experts and hybrid layers run on the CPU. Image input still needs the CPU backend.
- Device-resident layers: for supported dense layers, a decode step runs each layer's attention (normalization, Q/K/V products and biases, RoPE, attention scores, softmax and the value accumulation) and feed-forward block as one device submission, and the KV cache stays in device buffers between steps. The host keeps a copy of the cache, so the per-operation path can take over when a layer is not supported or the cache is cleared or truncated. Set `ARTIFICER_VULKAN_RESIDENT` to `0`, `false`, `off` or `no` (case-insensitive) to use the per-operation path instead; an unset or empty value keeps resident layers enabled. The final norm and the output projection still run as separate operations.
- Batched prefill: a prompt of two or more tokens runs each supported layer for all prompt tokens at once, using the batched matrix products, and cooperative-matrix products for F32 and quantized weights when the device supports it. Models with sliding-window attention, MoE or other unsupported layers prefill token by token. A Stop request is checked before the batch starts and between layers, and a batch stopped between layers reports that no token of it was processed.
- Cooperative-matrix products use 16x16x16 F16 inputs with F32 accumulation at subgroup scope. For quantized weights, the device first dequantizes the matrix to F16; this covers `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K` and `Q6_K`. The workgroup size follows the device subgroup size, so subgroup sizes other than 32 work when the device can pin the compute subgroup size; otherwise the scalar batched product is used. Set `ARTIFICER_VULKAN_COOP` to `0`, `false`, `off` or `no` (case-insensitive) to use the scalar batched products instead; an unset or empty value keeps cooperative-matrix products enabled where the device supports them.
- Numerics: the Vulkan quantized kernels multiply the dequantized weights by the f32 activations, while the CPU quantized kernels first quantize the activations to 8 bits, so quantized results differ from the CPU at about the level of that activation quantization. F32 results match the CPU closely.

Building from source needs Rust and the committed `Cargo.lock`. The toolchain is pinned to Rust 1.100.0 via `rust-toolchain.toml` (CI uses the same version); no MSRV is declared.

## Install a release binary

Current releases ship the `artificer` command-line binary and the desktop app for Linux, Windows and macOS. Linux CUDA is the only GPU build; the Windows and macOS downloads run on the CPU. Each release has one CLI binary and one desktop download per platform and a `SHA256SUMS` file with the SHA256 checksum of every asset. The
release notes record each asset's source commit, Rust toolchain (`rustc -V`) and checksum.

- **Where the assets come from:** the Linux CLI binary is built by CI on Ubuntu 22.04 with the optional `cuda` feature. The Windows
  and macOS CLI binaries and all three desktop downloads are also built by CI ([`build.yml`](.github/workflows/build.yml));
  the Windows and macOS builds are CPU-only.
- **Linux:** the asset is built with the `cuda` feature, and `--backend cuda` needs the NVIDIA libraries listed above.
  The release notes say whether that asset also runs on a machine with no CUDA libraries, or whether a separate
  CPU-only Linux asset is provided for that.

**Check the download** against `SHA256SUMS` (in the folder you downloaded to):

```bash
sha256sum -c SHA256SUMS --ignore-missing      # Linux: prints "<file>: OK" for each asset you have
shasum -a 256 <file>                          # macOS: compare with the line for <file> in SHA256SUMS
```

```powershell
Get-FileHash .\<file> -Algorithm SHA256       # Windows: compare Hash with SHA256SUMS (case does not matter)
```

**The binaries are not signed**, so the OS warns the first time:

- **macOS (Gatekeeper, macOS 15 Sequoia and later):** open the file once (macOS blocks it), then go to
  **System Settings → Privacy & Security** and click **Open Anyway**, and confirm; or remove the quarantine flag
  with `xattr -d com.apple.quarantine <file>`. Run `chmod +x <file>` if needed.
- **macOS desktop app:** `Artificer.app` is unsigned (ad-hoc signature only). Same steps: open it once, then
  **System Settings → Privacy & Security** → **Open Anyway**; or run `xattr -dr com.apple.quarantine Artificer.app`.
- **Windows (SmartScreen):** on the "Windows protected your PC" screen, click **More info**, then **Run anyway**.
- **Linux:** `chmod +x <file>`; there is no signature check.

**Desktop app.** The desktop app (Tauri 2, `desktop/`) is a release download on all three OS. It runs on
the CPU only and starts its own local server: pick (or paste the path of) a `.gguf` file and the app runs the Artificer
server inside the app, on a free port on `127.0.0.1`, with that file; it stops that server when you quit. You do not
need to start `artificer serve` first. If an Artificer server with a model loaded already answers on
`http://127.0.0.1:8080`, the app can reuse that one and leave it running when you quit. If that server asks for a key, the app does not send one by default: it starts its own server and shows a short notice. To let the app reuse a server that you started with a key, set both `ARTIFICER_API_KEY` (the key) and `ARTIFICER_DESKTOP_TRUST_REUSE_KEY=1` (or `true`; any other value, including `TRUE`, `yes` and an empty value, leaves it off) where the app starts. With both set, the app uses that key to reuse the server; if it cannot (a key the server refuses, or a key with spaces or non-ASCII characters), it starts its own server and shows a short notice. See [SECURITY.md](SECURITY.md) before you turn this on.

- **GPU on Linux:** the desktop app has no GPU option of its own. Start the server on the GPU yourself, on the default
  port, e.g. `artificer serve path/to/your-model.gguf --backend cuda`; the app finds it on `127.0.0.1:8080` and
  reuses it when it can (a server that asks for a key needs the opt-in in the key note above).
- **Windows tip:** if `artificer serve` stops with
  `error: could not listen on 127.0.0.1:8080 (… (os error 10013)). The port may be reserved by Windows or need more privileges; try --port <N>.`,
  Windows has reserved port 8080 (error 10013): rerun with another port, e.g. `--port 8081`. The desktop app does not
  need 8080 (its own server uses a free port), but it only reuses a server on 8080.
- **Linux tip:** if CHANGE does nothing (no file chooser opens), paste the full path of the `.gguf` file into the path
  box.

What each OS needs at run time:

- **Linux x86_64:** Ubuntu 22.04 or later (or a distribution with glibc ≥ 2.34) and WebKitGTK 4.1:
  `sudo apt install libwebkit2gtk-4.1-0` (this also pulls in GTK 3). The download is a plain `.tar.gz`:
  `bin/artificer-desktop`, `share/applications/io.tactcode.artificer.desktop`, the app icon in 7 sizes under
  `share/icons/hicolor/<n>x<n>/apps/artificer.png` (16 to 512), `install.sh` / `uninstall.sh`, README, licenses and
  notices. `./install.sh [--prefix DIR]` installs the app, launcher entry and icons under `~/.local` (no build, no
  root); `./uninstall.sh [--prefix DIR]` removes exactly those files. You can also run `bin/artificer-desktop` in place.
- **Windows x86_64:** a zip with `artificer-desktop.exe` (plus README, licenses, notices). It needs the Microsoft Edge
  WebView2 Runtime, which is preinstalled on Windows 11 and current Windows 10; otherwise install the WebView2 Runtime
  from Microsoft. CPU only.
- **macOS aarch64:** a zip with one top-level folder holding the unsigned `Artificer.app` (plus README, licenses and notices); unzip it, move `Artificer.app` to
  Applications and follow the Gatekeeper step above. CPU only; needs macOS 11 or later.

From a source checkout, `scripts/install.sh` builds the CLI and the desktop app and installs both (Linux; see
[Build](#build)).

- **Desktop app and API keys (opt-in):** The desktop app never sends `ARTIFICER_API_KEY` to the server on `127.0.0.1:8080` unless you also set `ARTIFICER_DESKTOP_TRUST_REUSE_KEY` to exactly `1` or `true` where the app starts. When you set both, the app sends the key when that server asks for one. The app cannot tell who is answering on that port, so with the opt-in on, a program on your computer that takes the port could receive the key. Turn it on only if you run your own keyed server on that port, and use a key you don't use anywhere else (see [SECURITY.md](SECURITY.md)). Stronger proof of who is answering is not part of this release.
- **Known issue (desktop app and MoE):** the desktop app has no `--experimental-moe` option of its own, and its
  built-in server refuses MoE models. To use one from the desktop, start `artificer serve --experimental-moe` on the
  default port 8080 with a model loaded; if that server asks for a key, set `ARTIFICER_API_KEY` and `ARTIFICER_DESKTOP_TRUST_REUSE_KEY=1` where the app starts so the app can reuse it (see the key note above and [SECURITY.md](SECURITY.md)). If the app does not reuse that server, the desktop shows the refusal as a model load
  error.

## Numerics

On the CPU, every Q6_K matmul whose width is a whole number of Q8_K blocks (all real Q6_K tensors) quantizes its activations to Q8_K and uses the integer Q6_K kernel (since 0.2.0; before, Q6_K matmuls with K < 8192 or N > 8192, such as large LM heads, used f32 activations).
Q8_K activations change the arithmetic slightly, so logits can differ slightly from a pure f32 computation.
On the CPU the KV cache is f32 by default (llama.cpp defaults to f16); `--kv-f16` stores it in f16.

## Build

```bash
cargo build --release --locked -p artificer-cli                   # CPU, tuned to this machine (target-cpu=native)
cargo build --release --locked -p artificer-cli --features cuda   # CPU + optional CUDA backend
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked -p artificer-cli   # portable (AVX2) binary
```

The binary is `target/release/artificer`. Local install (Linux): `scripts/install.sh [--cuda] [--no-desktop] [--prefix DIR]`
(builds from this checkout, installs to `~/.local` by default); `scripts/uninstall.sh` removes it.

## CLI

```text
artificer inspect    <MODEL> [--metadata] [--tensors]       GGUF header, metadata, tensor inventory
artificer run        <MODEL> -p <PROMPT> [options] [--mmproj P --image PATH ...]   one-shot generation, printed as it is generated (chat template applied; --raw skips it; --image asks about PNG/JPEG images)
artificer bench      <MODEL> [-p PROMPT] [--runs N] [--warmup N]   prefill / decode tok/s and peak RSS
artificer serve      <MODEL> [--host H] [--port P] [--model-id ID] [--cpu-fallback] [--api-key KEY] [--overflow compress|drop|error]   OpenAI-compatible HTTP + MCP at POST /mcp
artificer mcp        <MODEL> [--model-id ID] [--overflow compress|drop|error]   MCP over stdio (JSON-RPC, newline-delimited; logs on stderr)
artificer perplexity <MODEL> -f <FILE> [-c N] [--chunks N] [-t N]   perplexity, llama-perplexity method
artificer pull       <ORG/REPO[:FILE]> [FILE] [--mmproj FILE] [--revision REV] [--sha256 HEX]   download a GGUF (and optional projector) from Hugging Face
artificer ls                                               list pulled models in the local model store
artificer rm         <REF>                                 remove a pulled model from the local model store
```

Shared options (see `artificer <command> --help`):

- `--backend cpu|cuda|vulkan|auto` (default `cpu`; overrides `ARTIFICER_BACKEND`). `vulkan` and `auto` are for the experimental Vulkan compute backend, which needs a build with `--features vulkan`; see [Experimental Vulkan compute backend](#experimental-vulkan-compute-backend)
- `--ctx N`: default 8192, shrunk automatically to fit RAM unless `--no-auto-ctx` (not on `perplexity`, where
  `-c/--ctx` is the chunk length, default 512)
- `--kv-f16`: half-size KV cache
- `--experimental-moe` (`run`, `bench`, `serve`, `mcp`, `perplexity`): allow experimental MoE families (CPU
  only; prints a one-line warning). `serve` applies it to `POST /v1/models/load` too
- `run` only: `--max-tokens` (default 1024, held to half the context), `--temperature` (default 0), `--top-k` (40), `--top-p` (0.95),
  `--seed`, `--stop` (repeatable), `--raw`
- `bench`: `--max-tokens` (default 64)
- `serve --cpu-fallback` (or `ARTIFICER_CPU_FALLBACK=1`): if CUDA cannot start, serve on the CPU and report
  `fallback_reason` in `GET /health`
- `serve --api-key KEY` (or `ARTIFICER_API_KEY`): require `Authorization: Bearer KEY` on every route except
  `GET /health`. A non-loopback `--host` (`0.0.0.0`, `::`, a hostname) without a key is refused unless you pass
  `--allow-insecure-bind`
- `serve` stops gracefully on SIGTERM or SIGINT (Ctrl+C) on Linux and macOS: it logs one line, stops listening, ends a
  reply that is still streaming (the client gets the final chunk with `finish_reason: "user"` and `[DONE]`, as for
  `POST /v1/chat/cancel`), waits up to 10 seconds for open connections, and exits 0. On Windows only Ctrl+C is handled
  (there is no SIGTERM); closing the console window or killing the process (for example with `taskkill`) stops it at once. A signal during
  the model load ends the process at once (the model is not served yet)
- `serve --allowed-hosts H1,H2` / `--allowed-origins O1,O2` (or `ARTIFICER_ALLOWED_HOSTS` /
  `ARTIFICER_ALLOWED_ORIGINS`): extra `Host` / `Origin` values to accept; `*` turns that check off. By default only
  loopback names on the server's own port, and no `Origin` or a loopback one, are accepted, and every `POST` must be
  `Content-Type: application/json`. See [SECURITY.md](SECURITY.md)
- `serve` / `mcp --max-reply-tokens N`: the largest reply in tokens, thinking included, from 16 up to half the
  context (default: half the context). A request's `max_tokens` is held to it and to the room left in the context;
  `GET /v1/models` reports it as `max_reply_tokens`
- `serve --compress-at SHARE` / `--summary-target SHARE` (`serve` only; `artificer mcp` does not take them): the
  overflow trigger (0.50 to 0.90, default 0.80) and the summary's ceiling (0.05 to 0.30, default 0.20) as shares of
  the context; a request's `compress_at` / `summary_target` field overrides them

`--overflow` sets the server's default mode, and a request's "overflow"
field overrides it for that request. When a chat's prompt reaches the
overflow trigger, used by compress and drop (80% of the context by default; set it from 50% to 90%
with --compress-at or a request's "compress_at" field), the server either
compresses older turns into a summary (compress) or removes the oldest
turns (drop). With error, it does neither and returns
context_length_exceeded (HTTP 400) once the chat no longer fits.
By default it compresses on CUDA and drops on CPU; below a 4,096-token
context, compress is not available and the default is drop. There,
`--overflow compress` stops the server at startup, and a request that
sends "overflow": "compress" is refused (HTTP 400) once its chat reaches
the trigger.

Models under 1B parameters (counted from the GGUF's tensors) default to
drop on every backend, because a small model summarizing its own history
tends to invent facts. On such a model a request that sends "overflow":
"compress" is refused (HTTP 400) and `--overflow compress` stops the server
at startup, unless you pass `serve --allow-small-model-compress` or set
`ARTIFICER_ALLOW_SMALL_MODEL_COMPRESS=1` (the way `artificer mcp` takes it).
`GET /health` reports the count and the gate under `model` (`n_params`,
`compress_gate`), along with `template_source` (`gguf`, or
`vicuna_fallback` when the file's chat template is missing or fails to render).

The summary is written by the model and may leave things out. If it is
still over its target after the allowed passes, it is cut and the
response is flagged summary_cut. If the user stops (cancels) or skips a
compress, the oldest turns are removed for that reply and the response
carries compress_fallback. In every mode, a single message too
long to fit on its own returns context_length_exceeded.

`perplexity` needs a file of at least 2 × `-c` tokens. It scores the second half of each chunk and prints
`[k]ppl,` per chunk and `Final estimate: PPL = X +/- Y`.

The CLI (`run`) and the HTTP API (`POST /v1/chat/completions`) do not strip or hide reasoning text: a reasoning
model's thinking, through its closing `</think>`, appears in the printed reply and in the response content (when
the chat template itself opens `<think>`, as Nemotron's does, the opening tag is missing from the output; the
thinking and the closing `</think>` still appear). Reasoning text is model output and may be inaccurate or
incomplete; it is not an explanation of how the answer was produced. The desktop app folds
that block away behind a collapsed "Thought for Ns · N tokens" header. The non-stream response and the final SSE
chunk always report thinking tokens and time separately as top-level `tokens.thinking` and `thinking_ms` (prefill
excluded; `0` when there was no thinking). The OpenAI `usage` object is unchanged (`prompt_tokens`,
`completion_tokens`, `total_tokens`); thinking tokens are included in `usage.completion_tokens`.

### Turning thinking off for one request

`POST /v1/chat/completions` takes three optional fields that ask a reasoning model not to think on that request.
Send any one of them, or several that agree:

| Field | Values | Meaning |
|---|---|---|
| `think` | `false` / `true` | `false` turns thinking off. `true` is the same as not sending the field. |
| `chat_template_kwargs` | `{"enable_thinking": false}` / `{"enable_thinking": true}` | `enable_thinking` is the only key accepted. |
| `reasoning_effort` | `"none"`, `"low"`, `"medium"`, `"high"` | `"none"` turns thinking off. The other three leave it to the model. |

Off means the chat template's own no-thinking prompt (Qwen3 and Nemotron have one). If a template ignores the
setting and still ends inside an open `<think>`, the server closes the block for that reply. The reply then
normally carries no thinking (`tokens.thinking` is `0`), and the reply cap is not spent on reasoning. It works with
`"stream": true` and with `overflow`. A compress summary is always written with thinking off.

- A bad value is an HTTP 400 in the usual `{"error": {...}}` shape, before anything is generated or streamed.
  The wrong type (a string, number, `null`, array or object where a bool is needed), a `reasoning_effort` other
  than the four values above (for example `"minimal"`, `"xhigh"` or `"NONE"`), a `chat_template_kwargs` key
  other than `enable_thinking`, and fields that disagree (`"think": false` with `"reasoning_effort": "high"`)
  are all refused. A bad value never turns thinking on or off quietly. The message repeats at most the first 32
  characters of a string, and only the JSON type of anything else.
- A misspelled or unsupported top-level key, such as `thinking` or `enable_thinking` at the top level, is
  ignored like any other unknown key and does nothing. Check the spelling: only `think`,
  `chat_template_kwargs` and `reasoning_effort` count.
- On a model with no thinking mode (for example Llama 3.2) the fields change nothing: the request gets its
  normal 200 reply.
- Without any of the fields, requests behave as before. `artificer run`, the MCP tools and the desktop app do not
  take these fields.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 * 24?"}],"think":false}'
```

## Demo

The examples use `path/to/your-model.gguf`: any GGUF you already have whose architecture is listed under
[Architecture support](#architecture-support) (a small ~1B Q4 model keeps it fast on the CPU). You can use a GGUF you already
have, or download one from Hugging Face with `artificer pull` (see [Downloading models](#downloading-models)).

```bash
B=target/release/artificer
M=path/to/your-model.gguf

$B inspect $M --metadata
$B run $M -p "What color is the sky? Answer in one sentence." --max-tokens 48
$B bench $M --runs 3 --warmup 1
$B perplexity $M -f SCROLL.md -c 128 --chunks 2

$B serve $M --host 127.0.0.1 --port 8080 --ctx 2048 --kv-f16
# in a second terminal:
curl -s http://127.0.0.1:8080/health
curl -sN http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"temperature":0,"stream":true}'
curl -s http://127.0.0.1:8080/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Tool calling uses the OpenAI `tools` field; the model may answer with `tool_calls`, and the client runs the tools.

Tool names are 1 to 64 ASCII characters: letters, digits, `_`, `-` and `.` (so `fs.read` and `mcp.server.tool` work).
A name may not start or end with a dot or contain `..`. Two tools whose names match after trimming, lowercasing and
reading `.` as `_` (`a.b` and `a_b`, or `Foo.Bar` and `foo.bar`) are refused with a 400, and so are exact duplicates.
A request takes at most 64 tools. The rendered tool catalog is capped at 100,000 bytes and counts toward the
200,000-byte prompt cap.

A reply that thinks (a `<think>` block, or a template that opens one) is read for tool calls only after its
first `</think>`. A call written inside the thinking is not returned as a `tool_call`, and a reply that is still
inside an unclosed think block (cut off at `max_tokens`, or one that never closed) returns no tool calls: its text
comes back as the message content with the usual `finish_reason`. The thinking text still stays in the content.
Streaming and non-streaming replies, with and without `overflow`, follow the same rule. A reply with no thinking is
read as before.

Scripted walkthroughs:

- `scripts/demo.sh path/to/your-model.gguf` (or `ARTIFICER_MODEL=...`) runs inspect → run → bench → serve, HTTP API
  and MCP on `127.0.0.1:18080`, then stops the server it started. There is no default model: without one it prints
  its usage and exits.
- `scripts/demo-serve.sh path/to/your-model.gguf` + `scripts/demo-smoke.sh`: start a loopback server and smoke-test
  health, streaming chat and MCP. See [DEMO.md](DEMO.md).

The server binds to loopback by default, accepts only loopback `Host` and `Origin` values, and has optional API-key
auth (`--api-key`) but no TLS. Read [SECURITY.md](SECURITY.md) before exposing it.

## Performance

`artificer bench` reports prefill and decode tok/s and peak RSS. This README quotes no speed figures: numbers will be
added only after they are re-measured at the release commit, with the hardware, model, prompt length, power profile and
method stated.

## Workspace layout

| Crate | Path | Role |
|---|---|---|
| `gguf` | `crates/gguf` | GGUF v2/v3 parser and mmap model loader |
| `artificer-core` | `crates/core` | Tokenizers, chat templates, transformer / SSM forward, quant kernels, KV cache, sampling, perplexity, CUDA backend |
| `artificer-runtime` | `crates/runtime` | Generation loop, stop / cancel, UTF-8 stream decoding, RAM-aware context sizing |
| `artificer-server` | `crates/server` | OpenAI-compatible HTTP, tools, MCP |
| `artificer-cli` | `crates/cli` | the `artificer` binary |
| `artificer-client` | `crates/client` | HTTP client for the serve API |
| `artificer-desktop` | `desktop` | optional Tauri 2 desktop shell (workspace member, not a default member) |

[SCROLL.md](SCROLL.md) explains how the engine works and maps every source file.

## Development and CI

```bash
cargo test --release --locked                    # default members, CPU (what CI runs)
cargo test --release --locked --features cuda -- --test-threads=1   # adds the CUDA tests; needs a GPU
```

Model-backed tests load their GGUFs from the directory named by `ARTIFICER_TEST_MODELS` (e.g.
`ARTIFICER_TEST_MODELS=/path/to/models cargo test ...`); each test looks for its own file there. When the variable is unset or a file is missing, each such test
prints `skip: ...` and returns, so it passes without running. `ARTIFICER_UTF8_TEST_MODEL` (a GGUF file path) overrides
the model for the `utf8_stream` test.

Other optional variables:

- `ARTIFICER_WEIGHTS_DIR`: the desktop app lists `.gguf` files from this directory and opens its file picker
  there. Without it, both use `~/models` when that directory exists; otherwise the list is empty and the picker
  opens in the dialog's own default location.
- `ARTIFICER_GGML_LIB_DIR`: where the developer-only ggml comparison path (`ARTIFICER_GGML_FFI` /
  `ARTIFICER_CPU_REPACK`) looks for the ggml CPU libraries, before `/usr/lib/ollama`. Normal inference never loads them.
- `ARTIFICER_DISABLE_FMA=1`: for testing only. Treats the CPU as having no FMA and no F16C, so the AVX2 kernels
  (and the AVX-512 kernels that also need FMA or F16C) fall back to their non-FMA or scalar code. Two AVX-512
  kernels (f32 dot and axpy) still do fused multiply-adds, because those instructions are part of AVX-512F.
  Slower; never needed in normal use.

CI ([`.github/workflows/build.yml`](.github/workflows/build.yml)) runs on every push and on manual dispatch:

| Job | What it does |
|---|---|
| Linux x86_64 (CPU) | x86-64-v3 release build of `artificer-cli`, `cargo test --release --locked`, uploads the binary (7-day artifact) |
| Windows x86_64 (CPU) | same, uploads `artificer.exe`; then a compile-only `--features cuda` build and `cargo test --features cuda --no-run` (no artifact; Windows CUDA is not runtime-tested) |
| Linux x86_64 `--features cuda` | compile only: builds `artificer-cli` with `cuda` and compiles the tests (`--no-run`). No GPU, no CUDA toolkit, no tests run |
| Linux x86_64 desktop app | Ubuntu 22.04 runner: installs the WebKitGTK 4.1 / GTK 3 dev packages, x86-64-v3 release build of `artificer-desktop`, its tests, uploads the `.tar.gz` (`scripts/linux-desktop-tarball.sh`) |
| Windows x86_64 desktop app | x86-64-v3 release build of `artificer-desktop.exe` (icon embedded by `tauri-build`), uploads the zip |
| macOS aarch64 (CPU) | manual dispatch only (not on push); `apple-m1` build, tests, artifact; also builds the desktop app and uploads it as an unsigned, ad-hoc signed `Artificer.app` zip |

CUDA tests and model-backed tests are not run in CI; the desktop app's Rust and window-script tests run in all three desktop jobs (macOS on manual dispatch only). Nothing is released or published by CI.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
