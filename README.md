# river

Zero-dependency Swift 6 + Metal 4 inference engine for Apple Silicon (optimized for M5 Max Neural Accelerators), created by [modrun](https://huggingface.co/modrun) at [TweakLabs](https://tweaklabs.org).

Built natively for **Swift-Qwen4-35B-A3B** MLX checkpoints (8-bit, 6-bit, and 4-bit), supporting:
- **Metal 4 Neural Accelerators (NAX):** FP16/Q8/Q6/Q4 `matmul2d` prefill, adaptive `TM=32`/`TM=64` sparse MoE prefill, and Chunk-64 UT-Transform Gated DeltaNet
- **Zero-copy `mmap` safetensors loading:** 61.6 GB 8-bit checkpoint loads in ~2.5s with lazy `mmap` for the 20 GB PLE n-gram shards
- **All-GPU Chained Q8-MTP Speculative Decoding:** 4-bit shadow draft `lm_head` + lossless 8-bit verification with zero-replay GPU state blits and adaptive draft depth (`K = 0..4`)
- **Continuous Batching + Prefix Prompt Caching:** Multi-client OpenAI-compatible HTTP/1.1 + SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `reasoning_content` separation and `tools` / `tool_calls`)
- **Zero external dependencies:** Pure Swift 6 + MSL 4.0 + built-in byte-level BPE tokenizer (`tiktoken.model` / `tokenizer.json`)

## Requirements

- Apple Silicon Mac (M1–M5; **M5 / macOS 26+** enables Metal 4 Neural Accelerators)
- macOS 15+ and Swift 6.0+
- Sufficient unified memory for your checkpoint (e.g., 96–128 GB for 8-bit Swift-Qwen4-35B-A3B at 256K context)

## Install

### Option A: Download prebuilt Apple Silicon binary

From Hugging Face:

```bash
hf download modrun/river --local-dir ./river-v0.1.0
cd river-v0.1.0
# Verify checksum (optional)
shasum -a 256 -c river-v0.1.0-macos-arm64.tar.gz.sha256
tar -xzf river-v0.1.0-macos-arm64.tar.gz
# Remove macOS Gatekeeper quarantine flag on unsigned binaries
xattr -d com.apple.quarantine river
# Install to PATH (optional)
mv river /usr/local/bin/river
```

Or download `river-v0.1.0-macos-arm64.tar.gz` (and its `.sha256` checksum) from the [Releases](https://github.com/tweak-labs/river/releases) page and run the same checksum, extract, and quarantine steps.

> **Note:** macOS Gatekeeper flags browser-downloaded unsigned binaries until you run `xattr -d com.apple.quarantine river` (or build locally from source below).

### Option B: Build from source

```bash
swift build -c release
```

The compiled binary is at `.build/release/river`. Optionally install it onto your `PATH`:

```bash
cp .build/release/river /usr/local/bin/river
```

## Quickstart

### 1. Run self-tests & benchmarks

```bash
river test    # 19 CPU-vs-GPU numerical, tool-calling, & concurrency verification tests
river bench   # Microbenchmarks + full 40-layer Qwen4-35B-A3B benchmark
```

### 2. Interactive chat or single-shot generation

First, download a compatible MLX checkpoint (for example, Swift-Qwen4-35B-A3B 8-bit):

```bash
hf download ukisai/Swift-Qwen4-35B-A3B-MLX-8bit \
  --local-dir ./models/Swift-Qwen4-35B-A3B-MLX-8bit
```

Then run `river`:

```bash
# Interactive REPL (auto-sizes context up to 262,144 on 128 GB Macs)
river run ./models/Swift-Qwen4-35B-A3B-MLX-8bit

# Single prompt with reasoning effort control (xhigh | high | low | off)
river run ./models/Swift-Qwen4-35B-A3B-MLX-8bit \
  --prompt "Explain Apple Silicon unified memory bandwidth." \
  --effort low \
  --max-tokens 1024
```

### 3. OpenAI-compatible HTTP/SSE server

```bash
river serve ./models/Swift-Qwen4-35B-A3B-MLX-8bit --port 8080 --max-slots 4
```

Send a streaming chat completion request:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-MLX-8bit",
    "messages": [{"role": "user", "content": "Write a Swift 6 actor ring buffer."}],
    "reasoning_effort": "low",
    "stream": true
  }'
```

`river serve` also accepts OpenAI-style `tools`. The server renders the Qwen4 tool prompt, returns structured `tool_calls`, and leaves function execution to the client. `tool_choice` is `auto` (default) or `none`. Streaming responses hide the raw `<tool_call>` markup and emit a `tool_calls` delta at the end of the turn.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-MLX-8bit",
    "reasoning_effort": "off",
    "temperature": 0,
    "messages": [{"role": "user", "content": "What is 17 * 19? Use the multiply tool."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
          "type": "object",
          "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
          },
          "required": ["a", "b"]
        }
      }
    }]
  }'
```

A tool turn returns `finish_reason: "tool_calls"` with `function.arguments` as a JSON string. Run the function, then send the assistant `tool_calls` plus a `role: "tool"` result:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-MLX-8bit",
    "reasoning_effort": "off",
    "temperature": 0,
    "messages": [
      {"role": "user", "content": "What is 17 * 19? Use the multiply tool."},
      {"role": "assistant", "content": null, "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "multiply", "arguments": "{\"a\":17,\"b\":19}"}}]},
      {"role": "tool", "tool_call_id": "call_123", "content": "323"}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
          "type": "object",
          "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
          },
          "required": ["a", "b"]
        }
      }
    }]
  }'
```

## Configuration & Tuning Guide

### Changing Context Length (`--ctx`)

`river` automatically sizes context based on your GPU's recommended working set (`262,144` for `run` and `131,072` per slot for `serve` on 128 GB Macs), and supports overrides from `128` up to **`1,048,576` (1M tokens)**:

```bash
# Increase context to 512K tokens for long-document coding or reasoning
river run ./models/Swift-Qwen4-35B-A3B-MLX-8bit --ctx 524288

# Up to 1M context on high-memory Apple Silicon Macs
river run ./models/Swift-Qwen4-35B-A3B-MLX-8bit --ctx 1048576

# Lower context per slot to save unified memory or run more concurrent slots
river serve ./models/Swift-Qwen4-35B-A3B-MLX-8bit --ctx 32768 --max-slots 8
```

**KV cache memory footprint (Qwen4-35B-A3B):** Because 30 of 40 layers are constant-memory Gated DeltaNet layers and only 10 layers (+ 1 MTP layer) store attention KV cache, KV memory scales at only **`~25.1 KB / token`** per active slot:
- `--ctx 32768` (32K) → `~0.8 GB` per slot
- `--ctx 65536` (64K) → `~1.6 GB` per slot
- `--ctx 131072` (128K) → `~3.3 GB` per slot
- `--ctx 262144` (256K) → `~6.6 GB` per slot
- `--ctx 524288` (512K) → `~13.2 GB` per slot
- `--ctx 1048576` (1M) → `~26.4 GB` per slot

> **Tip for `river serve`:** Total KV memory is `slots × per-slot KV`. If you want very large context (e.g., `--ctx 524288`), pair it with `--max-slots 1` or `--max-slots 2`.

### Key CLI Options

- **`--max-tokens <n>`** (default: `32768`, max `1048576`): Maximum output tokens per turn.
- **`--effort <xhigh|high|low|off>`** (default: `xhigh`): Controls Qwen4 thinking depth. Use `off` for instant non-reasoning replies or `low`/`high`/`xhigh` for complex coding and math. In `river serve`, clients can also override `reasoning_effort` per request in the JSON body.
- **`--temp <f>` / `--top-p <f>` / `--top-k <n>`** (defaults: `1.0` / `0.95` / `20`): Sampling parameters. Set `--temp 0` for deterministic greedy decoding (fastest with All-GPU chained MTP).
- **`--system <text>`** (`run` only): Sets a system prompt for single-shot or interactive REPL sessions. Type `/clear` inside the REPL to reset conversation history and prefix cache, or `exit` to quit.
- **`--max-slots <1..8>`** (`serve` only, default: `4`): Number of concurrent continuous-batching GPU slots. When 1 request is active, `river` automatically uses Solo-MTP speculative decoding; when 2+ requests arrive, it switches seamlessly to batched decoding sharing one weight read.
- **`--no-mtp`**: Disables MTP speculative decoding (runs pure autoregressive decoding and frees the ~271 MB shadow draft head + ~245 MB verify capture buffers).
- **`--no-prefix-cache`** (`serve` only): Disables cross-request prefix prompt caching and immediately zeroes KV/GDN state after every request (recommended for multi-tenant servers).
- **`--host <ip>` / `--port <n>` / `--cors-origin <origin>`** (`serve` only): Configure bind address (default `127.0.0.1`), port (default `8080`), and optional single-origin CORS header for browser UIs.

## Measured Performance (Apple M5 Max, 128 GB)

All numbers below are from `ukisai/Swift-Qwen4-35B-A3B-MLX-8bit`, measured locally on 19 Dec 2026.

![river 8-Bit vs. Competitor Setups on Apple M5 Max](assets/river_8bit_vs_competitors.png)

![river v0.1.0 Apple Silicon Engine Comparison](assets/river_m5max_benchmarks.png)

![river vs oMLX on the same Swift-Qwen4-35B-A3B-MLX-8bit checkpoint](assets/river_vs_omlx_swift_8bit.png)

- **Model load (61.6 GB 8-bit):** `2.50 s`
- **Pure real 8-bit decode (`--no-mtp`):** `89.3 tok/s`
- **Real 8-bit decode (All-GPU Q8-MTP, lossless):** `139.9 tok/s` code · `168.1 tok/s` math prefix
- **Continuous batching (4 concurrent streams):** `285.5 agg tok/s` (`71.4 tok/s` per stream)
- **Real 8-bit prefill (warm):** `1,026` at ~1K · `1,563` at ~4K · `1,687` at ~8K · `1,474` at 32K · `1,481` at 64K · `1,270` at 128K · `1,084` at 256K
- **Decode after long prefill (pure / Q8-MTP):** `41.2 / 47.1` at 32K · `45.2 / 62.7` at 64K · `43.8 / 59.7` at 128K · `42.4 / 43.3` at 256K
- **256K prompt:** `255,474` tokens under `--ctx 262144`. Timed through streamed `river serve` `/v1/chat/completions`, because a 256K prompt is larger than the command-line argument limit for `river run --prompt`.
- **Same-file oMLX comparison:** oMLX leads only ~1K prefill (`1,348` vs `1,026`). river leads 4K–64K prefill and decode. oMLX’s published same-file table stops at 64K.
- **Synthetic 40-layer M=1 decode:** `98.7 tok/s` (`10.14 ms/tok`)
- **512-token NAX prefill (synthetic 16-expert kernel bench):** `2,477 tok/s` (`207 ms`)

## Security & Deployment Notes

- `river serve` binds to **`127.0.0.1`** by default with no wildcard CORS. It does not implement built-in TLS or authentication — keep it localhost-only or place it behind a TLS/auth reverse proxy (Caddy/nginx) if exposing it on a network.
- Pass `--no-prefix-cache` when serving mutually untrusted users on the same `river serve` instance to disable cross-request prefix reuse and scrub slot KV/GDN state immediately upon request completion.
- Checkpoints are strictly validated at load time (`config.json` bounds, safetensors path traversal/offsets/dtypes, and cross-file tensor dimensions).

## License

river is MIT. See [LICENSE](LICENSE).

Weights are not bundled with river. Download the checkpoint from Hugging Face. The Swift/Qwen weights are Apache 2.0.
