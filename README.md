# inkling-blood

A RAM-optimized inference engine for Thinking Machines Lab's **Inkling 2 Mini** (`inkling2_loop`) written in **Blood (`v0.0.20`)**, with an optional Apple Silicon Metal compute bridge.

Built specifically to run a 26.4B sparse looped MoE model inside **16 GB of unified memory** (e.g. an Apple M3 MacBook) without blowing up RAM on weights or KV cache.

---

## TL;DR

shit works on my crapbook M3 Air with 16 gigs of RAM faster than llama.cpp. Still slow as fuck with handful of tokens/second. 

---

## How it fits on 16 GB RAM

General-purpose engines treat Inkling 2 Mini's 26.4B weights and 48 logical layers uniformly. `inkling-blood` takes advantage of the model's exact structure:

1. **Chunked 32 MB Releasable `MTLBuffer` Arena + Pinned Async Hit/Miss GPU/NVMe Overlap** — Only ~3.4B–5.4B parameters are active per token. Attention, norms, short convolutions, routers, and loop controllers stay pinned in RAM (**~1.11 GB** on `UD-IQ4_XS`), while `token_embd.weight` (~492 MB) is streamed row-by-row (~2.4 KB/token). MoE expert slabs (`ffn_gate_up_exps` / `ffn_down_exps`) stay on disk and are sub-allocated out of **32 MB homogeneous `MTLResourceHazardTrackingModeUntracked` arena chunks** via an O(1) flat handle table (cutting ~2,400 GPU residency entries down to ~120–185 chunks while returning empty chunks directly to macOS on elastic shrink). On every MoE layer, cached **hit** experts launch immediately on Metal (`inkling_metal_moe_begin_async`) while `dispatch_apply` + `F_NOCACHE` `pread` streams the **miss** experts concurrently into pinned arena slots, then misses accumulate on the same serial queue (`add_to_out = 1`) — hiding GPU hit compute behind NVMe latency (`host_oh = 0 ms/tok`). Unified LFU-LRU eviction naturally keeps loop-core experts (`[6..18)`, visited 3×/token) and hot prelude/postlude experts resident without starvation.
2. **Elastic Live-RAM System Health Guardian** — Queries macOS `HOST_VM_INFO64` reclaimable RAM and kernel `kern.memorystatus_vm_pressure_level` (green / yellow / red) alongside Metal's `recommendedMaxWorkingSetSize` (`11.84 GB` on 16 GB M3), keeping a `1.25 GB` OS breathing margin so macOS stays compression-free (`pressure = 1`) with desktop apps open while scaling up to `65%` of `rec_max` (~6.2 GB expert cache) when apps are closed, and draining upper 32 MB arena chunks immediately via `ExpertCache.resize_budget` if macOS signals yellow or red pressure.
3. **Hybrid Quantized KV Cache (~32–36× smaller) + ARM64 NEON Unpack + Multi-Slot LCP Prefix Reuse** —
   - **Sliding-window layers** (20/24 physical → 40/48 slots): fixed circular ring buffers of length `min(max_ctx, sliding_window)` (`O(1024)` memory regardless of context length).
   - **Full-attention layers** (4/24 physical → 8/48 slots): paged on-demand allocation (64 tokens per page; starts at 0 bytes).
   - Supports `q4_0`, `q8_0`, `f16`, and `f32` KV quantization with ARM64 NEON SIMD row unpacking (`inkling_accel_kv_unpack_window`) and multi-slot Longest-Common-Prefix (LCP) KV + short-conv caching (pinned slot-0 system prompt + multi-turn conversation history).
4. **Apple Silicon Dual-Accelerator Pipeline (Metal GPU + AMX) + Zero-RAM Speculative Decoding** —
   - **Metal GPU (19 GGML formats, up to 79.1 GB/s on M3)**: `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, and `NVFP4` (with per-expert `.scale` tensors) run via 128-byte coalesced SIMD-group kernels (`NR=2` rows/simdgroup on `Q8_0`, `Q4_K`, `Q6_K`, `NVFP4`), concurrent 6–8 matrix attention batches, **2-wave fused NVFP4 MoE** (`moe_nvfp4_gate_up_situ` + `moe_nvfp4_down_accum`, cutting 18 dispatches + 3 barriers down to 2 dispatches + 1 barrier with fast-math `safe_tanh` overflow protection), pinned async Hit/Miss overlap, and 256-token grouped-expert batched GPU prefill (`inkling_metal_moe_prefill_batch`).
   - **Apple AMX (`Accelerate.framework` / `vDSP` / `vecLib` / NEON)**: `loop_control` (226 MB/token), MoE router, Block AttnRes, relative-position sink attention, RMSNorm, quantized KV unpack, and unrolled causal short convolutions run synchronously with <2 µs latency and zero GPU sync overhead.
   - **Zero-RAM N-gram / Prompt-Lookup Speculative Decoding**: Matches high-confidence `4–6`-token suffixes against prompt + generation history, verifying up to 3 drafted tokens in ONE batched GPU pass with exact SWA-ring + short-conv rollback (`--no-spec` to disable).

### Budget on Apple M3 16 GB (`32K` context, `q4_0` KV)

Output from `./inkling budget --ram-gb 16 --ctx 32768 --kv q4`:

| Component | Size | Notes |
|---|---|---|
| OS reserve | `4.00 GB` | macOS + Metal headroom |
| Pinned weights (4-bit) | `0.83 GB` | embeddings, attention, convs, routers, loop controllers |
| MoE experts total (4-bit) | `12.75 GB` | streamed from SSD on demand |
| Expert LRU cache budget | `10.79 GB` | **84% cached** (~108/128 experts/layer hot in RAM) |
| KV cache (SWA ring) | `45.0 MB` | 40 local slots capped at 1024 tokens |
| KV cache (Full paged) | `288.0 MB` | 8 global slots at 32K context |
| **KV cache TOTAL** | **`333.0 MB`** | vs. **`12.00 GB`** naive 48-layer F32 (~36× smaller) |
| Short-conv state | `3.6 MB` | `n_conv - 1 = 3` past steps per channel |
| Scratch buffers | `34.0 MB` | reused across all 48 layer visits |

- `Fits all in RAM`: `false`
- `Fits with streaming`: `true`

---

## Architecture implemented (`inkling2_loop`)

Matches `thinkingmachines/Inkling-2-Mini` and `ggml-org/llama.cpp`'s `src/models/inkling2.cpp` + `src/models/inkling2-loop.cpp`:

- **Dimensions**: `hidden_size = 2304`, `24` physical layers → `48` logical cache slots, `24` Q / `8` KV heads (`head_dim = 128`), `128` routed experts (`top-8`, `ff = 1152`), `vocab_size = 200058` unpadded / `201024` padded.
- **Looped Core**: Physical layers `0..6` run once (prelude), `6..18` run **3 passes** with shared weights and separate KV/conv slots per pass, and `18..24` run once (postlude). Cross-pass messages are mixed from the previous pass's block bank via `loop_msg_query` and applied through low-rank `gain`/`forget` controllers (`gate_rank = 64`).
- **Block Attention Residuals**: RMS-normalized depth-wise softmax attention over `[blocks..., cur]` with `n_layers_per_attn_res_block = 6`.
- **Causal Short Convolutions**: Kernel size `4` on K, V, attention output, and FFN output. Full-attention layers add dynamic input-dependent per-head taps (`attn_k_conv_proj` / `attn_v_conv_proj`).
- **No RoPE — Relative-Position Bias**: `d_rel = 16`, `rel_extent = 1024`, L2-clipped Q/K/R, gamma-free Value RMSNorm, log-scaled positions (`tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / floor))`) on full-attention layers, and learned per-query sink logits (`exp(s - t) / (1 + sum(exp(s - t)))`).
- **SiTU MoE FFN**: Sigmoid router with optional `ffn_exp_probs_b` bias, normalized and scaled by `route_scale = 8.0`, with `situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)` (`beta = 4.0`, `lb = 25.0`).
- **Output Head**: `output_res_query` mix → `output_norm` → `lm_head` → final logit softcapping (`30.0`) → unpadded vocab slice.

---

## Prerequisites & build

- **Blood** `v0.0.20` (`blood --version`)
- **Clang 16+** (`$BLOOD_CC` if not on default path)
- **macOS 15+ arm64** for the Metal compute bridge (other platforms automatically fall back to the pure-Blood CPU kernels)

```bash
# Run all 47 unit & end-to-end tests (all 19 Metal/CPU quant formats, chunked arena elastic release, async Hit/Miss MoE overlap, NEON KV unpack, 256-tok batched prefill, LCP prefix cache & speculative rollback)
blood test --engine native

# Check, lint, and build the release binary
blood check && blood lint && blood build inkling.main -o ./inkling
```

---

## Quickstart & CLI reference

### 1. Run the built-in self-test (no download required)
Generates a spec-compliant synthetic `inkling2_loop` GGUF v3 file in a temp directory, runs quantized `Q4_0` MoE streaming + `Q8_0` KV cache generation, and prints timing and cache telemetry:

```bash
./inkling selftest --backend cpu
./inkling selftest --backend metal
```

### 2. Plan memory usage for your hardware
```bash
# Official Inkling 2 Mini preset (default 16 GB RAM, 32K ctx, q4 KV)
./inkling budget --ram-gb 16 --ctx 32768 --kv q4

# Or inspect a specific GGUF file on disk
./inkling budget path/to/model.gguf --ram-gb 16 --ctx 32768 --kv q8
```

### 3. Download Inkling 2 Mini weights
Downloads into `./models/` with resume support (`curl -C -` to `<dest>.part`, atomic rename on completion). Skips if the file already exists.

```bash
# Via CLI
./inkling download --quant q4              # unsloth Inkling-2-Mini-UD-Q4_K_M.gguf (15.47 GB, 100% supported)
./inkling download --quant iq4             # unsloth Inkling-2-Mini-UD-IQ4_XS.gguf (14.65 GB, 100% supported)
./inkling download --quant iq3             # unsloth Inkling-2-Mini-UD-IQ3_XXS.gguf (10.86 GB, 100% supported)
./inkling download --quant q3              # unsloth Inkling-2-Mini-UD-Q3_K_XL.gguf (12.69 GB, 100% supported)
./inkling download --quant nvfp4           # ggml-org Inkling-2-Mini-NVFP4.gguf (16.42 GB, 100% supported)
./inkling download --dry-run               # print resolved URL and path only
./inkling download --repo <org/repo> --file <name.gguf> --out <path>

# Or via the standalone script
./scripts/download-model.sh --quant iq4
```

The standalone script also honors `INKLING_MODEL_REPO`, `INKLING_MODEL_FILE`, and `INKLING_MODEL_DIR`.

### 4. Inspect a GGUF file
```bash
./inkling inspect models/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

### 5. Run inference (auto-downloads if missing)
The model path is optional on `inkling run`. If the file is not present locally, it downloads automatically before loading (pass `--no-download` to disable):

```bash
# Auto-guarded Metal run with Inkling 2 chat template & live UTF-8 streaming
./inkling run --quant iq4 \
  --chat \
  --prompt "Explain how Apple Silicon unified memory speeds up LLM inference." \
  --max-tokens 128 \
  --kv q4 \
  --ctx 16384

# Explicit expert cache cap + stage profiler
./inkling run models/Inkling-2-Mini-UD-IQ4_XS.gguf --no-download \
  --prompt "The capital of France is" \
  --max-tokens 32 \
  --expert-cache-mb 7200 \
  --kv f16 \
  --temp 0.0 \
  --profile
```

| Flag | Default | Description |
|---|---|---|
| `--quant q4\|iq4\|iq3\|nvfp4\|q3` | `q4` | Model preset when path is omitted (`UD-Q4_K_M`, `UD-IQ4_XS`, `UD-IQ3_XXS`, `NVFP4`, or `UD-Q3_K_XL`) |
| `--no-download` | off | Fail instead of auto-downloading when model is missing |
| `--prompt TEXT` | `"hello"` | Input prompt |
| `--chat` | off | Wrap prompt in the checkpoint's native chat template (official Inkling 2 `<|message_user|>` / `<|message_model|>` or ChatML) |
| `--system TEXT` | `""` | Optional system prompt (implies `--chat`) |
| `--effort LEVEL` | `none` (`0`) | Thinking effort level (`none`, `minimal`, `low`, `medium`, `high`, or `0..0.99`; implies `--chat`) |
| `--no-stream` | off | Buffer output instead of live UTF-8 token streaming |
| `--no-spec` | off | Disable zero-RAM n-gram speculative decoding on greedy Metal |
| `--profile` | off | Print per-stage millisecond breakdown (`ctrl_norm`, `attn_proj`, `attn_cpu`, `wo_gpu`, `moe_io`, `moe_gpu` with hardware GPU `hw` + `host_oh`, `lm_head`, `all_gpu_hw`) |
| `--max-tokens N` | `32` | Maximum tokens to generate |
| `--ctx N` | `4096` | Context window length (SWA slots stay capped at `1024`) |
| `--expert-cache-mb M` | `0` (auto) | Strict RAM ceiling in MB for the MoE expert cache (`0` = live-RAM System Health Guardian) |
| `--kv q4\|q8\|f16\|f32` | `q8` | KV cache quantization mode |
| `--backend auto\|cpu\|metal` | `metal` | Compute backend (`auto`/`metal` fall back to CPU if unavailable) |
| `--temp F` | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `--seed N` | `42` | Deterministic PRNG seed for sampling |

### 6. Run the Persistent Local Daemon (`inkling serve`)
Keep the Metal expert cache warm in RAM and expose an **OpenAI-compatible HTTP + SSE streaming API** (`http://127.0.0.1:8080`) for coding agents, planners, or scripts:

```bash
./inkling serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --no-download \
  --host 127.0.0.1 \
  --port 8080 \
  --kv q4 \
  --ctx 8192 \
  --effort none \
  --idle-timeout 600
```

Features built into `inkling serve`:
- **OpenAI-compatible endpoints**: `POST /v1/chat/completions` (`stream: true` SSE & `stream: false` JSON, `messages`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, and `reasoning_effort` returning separate `reasoning_content` + `content`), `GET /v1/models`, `GET /health`, plus on-demand memory control endpoints `POST /admin/shrink` (`{"target_mb": N}` — drains 32 MB arena chunks in `<5 ms` before heavy builds) and `POST /admin/unload` (frees all Metal memory back to `0 MB` immediately).
- **Multi-slot Longest-Common-Prefix (LCP) KV + short-conv caching**: Pins slot 0 for leading `system` messages + effort header (so single-turn coding batches reuse it) AND caches recent multi-turn conversation histories in slots 1..3 — cutting 545-token multi-turn prefill from `113s` → **`4.4s` (25.7× faster)**!
- **Elastic live-RAM guardian + warm LFU-LRU Metal expert cache**: Dynamically resizes the expert cache based on `HOST_VM_INFO64` + `kern.memorystatus_vm_pressure_level` (expanding up to ~6.7 GB under green pressure and shedding `MTLBuffer`s immediately under yellow/red pressure).
- **Zero-RAM N-gram speculative decoding**: Reaches **81–100% draft acceptance** on code refactoring / editing tasks (`4.4–6.25 tok/s` on 14.65 GB `UD-IQ4_XS` on 16 GB M3 Air).
- **System-health `--idle-timeout`**: Automatically unloads the model and releases every `MTLBuffer` + GPU scratch buffer (`metal_live_bufs = 0`) after `N` seconds idle (default `600s`; `0` = keep loaded), and transparently reloads on the next incoming request. `SIGINT`/`SIGTERM` also release all Metal buffers cleanly.

Example request:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [
      {"role": "system", "content": "Output only the requested code."},
      {"role": "user", "content": "Write a Python one-liner to invert a dict d."}
    ],
    "max_tokens": 64,
    "temperature": 0,
    "reasoning_effort": "none",
    "stream": false
  }'
```

Check daemon status & live RAM health:
```bash
curl -s http://127.0.0.1:8080/health
```

### 7. Real-Checkpoint Benchmark vs. `llama.cpp` (Apple M3 16 GB)

Head-to-head on **Apple M3 (8 CPU / 10 GPU cores, 16 GB unified memory)** running the exact same **14.65 GB `unsloth/Inkling-2-Mini-UD-IQ4_XS.gguf`** (`--ctx 4096`, greedy `--temp 0.0`):

| Metric | `llama.cpp` (default) | `llama.cpp` (`--load-mode none --cache-type-k/v q4_0`) | `inkling-blood` (`--expert-cache-mb 4000`, `--kv f16`, `--no-spec`) | `inkling-blood` (64-tok `--chat` / `serve` w/ spec) |
|---|---:|---:|---:|---:|
| **Greedy Token Parity (32 tok)** | Reference | Exact match | **100% token-for-token identical** | Coherent chat / code |
| **Model Load Time** | `25.87 s` | `22.33 s` | **`0.98 s`** (**23–26× faster**) | **`0.79–0.85 s`** |
| **Prompt Eval** | `0.53 tok/s` | `0.69 tok/s` | **`2.2–3.6 tok/s`** (**3.2–6.8× faster**) | **`12.1 tok/s`** cold / **`123.7 tok/s`** LCP hit |
| **Token Generation** | `0.33 tok/s` | `0.73 tok/s` | **`4.5 tok/s`** (**6.2–13.6× faster**, no spec!) | **`4.5–6.25 tok/s`** |
| **Full Process Wall-Clock (`/usr/bin/time -l`, 32 tok)** | `144.90 s` | `75.22 s` | **`10.69 s`** (**7.0–13.6× faster**) | — |
| **Peak Physical Memory (`/usr/bin/time -l`)** | `2.14 GB` (759K page faults) | **`16.07 GB`** (100% of RAM) | **`6.35 GB`** (`phys=6.05 GB`, `42` faults, `pressure=1`) | **`5.12–7.29 GB`** (`pressure=1`) |
| **macOS Swap Delta** | `+650 MB` (+1 GB swap file) | **`+4,564 MB`** (+6.1 GB swap files) | **`-16 MB`** (0 new swap files) | **`0 MB`** |

Production kernel microbenchmarks (`./inkling bench --backend metal`):
- `lm_head` (`Q6_K`, `NR=2`, `201024×2304`, 362.3 MB): **`4.79 ms/op` (`79.1 GB/s`)**
- `moe_layer` (`NVFP4`, 2-wave fused, top-8, 37.9 MB, 1 cmdbuf): **`0.79 ms/layer` (`50.1 GB/s`)**
- `moe_layer` (`IQ4_XS`, top-8, 35.8 MB, 1 cmdbuf): **`0.75 ms/layer` (`49.5 GB/s`)**
- `prefill_gemm` (`IQ4_XS`, `32×2560×2304`): **`1.50 ms / 32 tok`**

---

## Hardware health & safe 16 GB M3 defaults

Running `inkling` on an Apple M3 (16 GB unified memory) is safe for every component when configured so macOS doesn't swap:

| Component | Impact | Best practice |
|---|---|---|
| **SSD** | **Negligible wear from streaming.** MoE expert streaming is 100% **read-only**; NVMe flash wears on *writes* (TBW), not reads. The only real SSD wear risk is triggering heavy **macOS swap writes** by over-allocating RAM. | Keep `--expert-cache-mb` at `7500`–`8500` MB with other apps open (up to `9500` MB with apps closed) and keep Activity Monitor → Memory Pressure green/yellow. |
| **RAM** | **Zero physical wear.** DRAM does not degrade under high usage. Because Metal uses **1× single-copy unified memory** (freeing host bytes after GPU registration), RAM stays predictable. | Avoid pushing total engine footprint past ~11 GB wired/resident memory on 16 GB Macs. |
| **CPU / GPU** | **Protected by hardware thermal & power limits.** Sustained Metal GPU inference draws ~15–25 W and warms the chassis (fan ramps on Pro; throttles gracefully on fanless Air). | Run long sessions on a hard surface with clear airflow. |
| **Battery** | **Main long-term wear factor** if running sustained GPU loads unplugged and hot. | Stay plugged into wall power for long inference sessions. |

Safe daily-driver baseline for a 16 GB Apple M3:
```bash
./inkling run --quant iq4 \
  --expert-cache-mb 8500 \
  --kv q4 \
  --ctx 16384 \
  --backend metal
```

---

## Codebase map

| File | Responsibility |
|---|---|
| `package.blood` | Package manifest and macOS Objective-C/Metal FFI link config |
| `main.blood` | Thin CLI entrypoint (`download`, `inspect`, `budget`, `run`, `serve`, `selftest`, `bench`) |
| `cli/commands.blood` | Command handlers (`cmd_inspect`, `run_inference`, `cmd_bench`, `cmd_selftest`, shared RAM guardian) |
| `cli/serve.blood` | Persistent OpenAI-compatible HTTP/SSE daemon (`inkling serve`), JSON parser/writer, prefix KV cache reuse, idle auto-unload |
| `cli/download.blood` | Resumable Hugging Face GGUF downloader (`curl -C -` + atomic rename) |
| `format/gguf_reader.blood` | Symlink-safe (`stat_fd`) streaming GGUF v3 index reader & `inkling2_loop` config parser |
| `format/gguf_writer.blood` | GGUF v3 writer and synthetic `inkling2_loop` fixture generator (for tests & `selftest`) |
| `quant/types.blood` | `GgmlType` (19 formats), LE I/O, `IQ4_NL`/`NVFP4`/`UE4M3` tables, `Q4_0`/`Q8_0` quantizers |
| `quant/legacy.blood` | Fused dot & row dequant for `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL`, `NVFP4` |
| `quant/kquants.blood` | Fused dot & row dequant for 256-elem super-blocks (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) |
| `quant/iq_grids.blood` | Official GGML lattice grid tables & CPU dequantizers for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` |
| `quant/dispatch.blood` | Unified `dot_row_typed`, `matvec_typed`, `load_row_typed` dispatchers |
| `engine/config.blood` | `InklingConfig`, `LoopConfig`, `KvQuantMode`, and architectural invariants |
| `engine/budget.blood` | `MemoryBudget`, `scratch_budget_bytes`, and actual-GGUF budget planner |
| `engine/ops.blood` | `RMSNorm`, `L2` clip, `SiTU`, `log_scale_tau`, causal short conv, block AttnRes, loop controller, rel-pos sink attention |
| `engine/kv_cache.blood` | Hybrid SWA ring + 64-tok paged KV cache, NEON unpack wrapper, multi-slot LCP `PrefixCache`, and speculative `KvRollbackPoint` |
| `engine/expert_cache.blood` | Disk-backed MoE expert LFU-LRU cache with dynamic `resize_budget`, single-copy Metal handles, loop-core & batch eviction protection |
| `engine/weights.blood` | `QuantMatrix`, `LayerWeights`, `InklingModel`, axis/superblock validation, and `errdefer` Metal cleanup |
| `engine/forward.blood` | `ScratchBuffers`, 6–8 matrix concurrent attention batch, fused GPU MoE dispatch, AMX/NEON ops, stage profiler |
| `engine/prefill.blood` | 256-token grouped-expert batched Metal GEMM prefill + `forward_verify_batch` speculative multi-token verifier |
| `engine/speculative.blood` | Zero-RAM `4–6`-gram prompt-lookup drafter (`draft_ngram_tokens`) and `SpecScratch` |
| `engine/tokenizer.blood` | Byte-level ranked BPE tokenizer (GPT-2 & Inkling/o200k), UTF-8 token streamer, official Inkling 2 chat + `--effort` template |
| `engine/sampler.blood` | Greedy argmax, temperature, top-k, and top-p sampling with deterministic `xorshift64` PRNG |
| `gpu/metal.blood` | Blood `extern service MetalHost` wrapper (Metal GPU + Accelerate AMX/NEON + `F_NOCACHE` pread + VM pressure telemetry + HTTP bridge) |
| `csrc/kernels_msl.h` | Standalone 128B-coalesced MSL shaders (14 base GEMV/GEMM formats, `NR=2` `Q8_0`/`Q4_K`/`Q6_K`/`NVFP4`, 2-wave fused NVFP4 MoE, `safe_tanh` SiTU + accum) |
| `csrc/iq_grids_msl.h` | Metal `constant` IQ2/IQ3 lattice grid tables & zero-inner-loop SIMD-group kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) |
| `csrc/metal_bridge.m` | ObjC Metal device, 32 MB chunked releasable slab arena + O(1) flat handle table, `F_NOCACHE` parallel `pread`, async Hit/Miss MoE overlap, GPU HW timestamp profiling, fused MoE/prefill encoders, scratch trim |
| `csrc/ops_accel.m` | Apple Silicon AMX (`cblas_sgemv`) / `vDSP` / `vecLib` / ARM64 NEON KV unpack + `phys_footprint`, `HOST_VM_INFO64`, VM pressure level |
| `csrc/http_server.m` | POSIX TCP HTTP/1.1 + SSE server bridge (`poll` idle ticks, `SIGPIPE`-safe, clean `SIGINT`/`SIGTERM` shutdown) |
| `csrc/pretokenizer.m` | Zero-substring-alloc Foundation Unicode BPE pre-tokenizer (GPT-2 & o200k) |
| `scripts/download-model.sh` | Standalone resumable Hugging Face GGUF downloader |
| `.agents/skills/inkling-worker/` | Antigravity planner-worker skill (`SKILL.md` + `ask_inkling.py` streaming/direct-to-file client) |
| `tests/*_tests.blood` | 47 native unit, tokenizer, HTTP/JSON, cache, 19-format Metal GPU, chunked arena elastic release, async Hit/Miss overlap, NEON KV, LCP prefix, speculative rollback & E2E tests |

---

## Current limitations & roadmap

- **Text-only**: Vision encoder (`inkling2_vision`) and multi-token prediction (`mtp_config`) heads are not yet implemented.
- **Quantization coverage**: 100% of tensor types across **all 6 major Inkling 2 Mini GGUF checkpoints** are supported on both CPU and Apple Silicon Metal (`19` formats total): `UD-Q4_K_M` (15.47 GB), `UD-IQ4_XS` (14.65 GB, token-for-token verified against `llama.cpp`), `UD-Q3_K_XL` (12.69 GB), `UD-IQ3_XXS` (10.86 GB), `NVFP4` (16.42 GB), and `IQ4_NL` (16.42 GB). Only extreme 1-bit `IQ1_S`/`IQ1_M` quants remain unimplemented.
