<div align="center">

# 🩸 inkling-blood

**A RAM-optimized Apple Silicon inference engine for Thinking Machines Lab's [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`inkling2_loop`), written in Blood (`v0.0.20`) + Metal.**

*Run a 26.4B sparse looped MoE model inside 16 GB of unified memory — up to **11.9× faster** than `llama.cpp` with **80–252× fewer SSD swap writes**.*

<p>
  <img src="https://img.shields.io/badge/Blood-v0.0.20-dc2626?style=for-the-badge" alt="Blood v0.0.20" />
  <img src="https://img.shields.io/badge/Apple_Silicon-Metal_%2B_AMX_%2B_NEON-0ea5e9?style=for-the-badge&logo=apple&logoColor=white" alt="Apple Silicon Metal" />
  <img src="https://img.shields.io/badge/GGML_Quants-19_Formats-8b5cf6?style=for-the-badge" alt="19 GGML Quants" />
  <img src="https://img.shields.io/badge/M3_lm__head-79.1_GB%2Fs-10b981?style=for-the-badge" alt="79.1 GB/s" />
  <img src="https://img.shields.io/badge/Tests-47_Blood_%2B_8_Python-22c55e?style=for-the-badge" alt="Tests Passing" />
</p>

[⚡ Benchmark vs. `llama.cpp`](#-live-benchmark-vs-llamacpp-apple-m3-16-gb) •
[🧠 How It Fits](#-how-it-fits-on-16-gb-ram) •
[🚀 Quickstart](#-quickstart) •
[🌐 Local Daemon (`serve`)](#-local-openai-daemon--overnight-worker) •
[🛡️ Hardware Health](#%EF%B8%8F-hardware-health--overnight-safety) •
[🗺️ Codebase](#-reference--deep-dives)

</div>

---

> [!IMPORTANT]
> ### TL;DR
> Shit works on my crapbook M3 Air with 16 gigs of RAM faster than llama.cpp. Still slow as fuck with handful of tokens/second. Makes sure the engine doesn't fry your SSD also.

---

## ⚡ Live Benchmark vs. `llama.cpp` (Apple M3 16 GB)

Back-to-back on an **Apple M3 (8 CPU / 10 GPU cores, 16 GB unified memory)** running the exact same **14.65 GB `unsloth/Inkling-2-Mini-UD-IQ4_XS.gguf`** (`"The capital of France is"`, 32 tokens, `--ctx 4096`, greedy `--temp 0.0`, desktop apps open):

| Metric | `inkling-blood`<br/>`4000 MB`, `f16` KV, `--no-spec` | `inkling-blood`<br/>auto-guardian, `q4` KV, `--no-spec` | `llama.cpp`<br/>default (upstream `master`) | `llama.cpp`<br/>`--load-mode none`, `q4_0` KV |
|---|---:|---:|---:|---:|
| 🎯 **32-tok Greedy Parity** | **100% exact match** | `q4` KV variant | Reference | Exact match |
| ⏱️ **Full Wall-Clock (`real`)** | **`11.92 s`** *(10.69 s green)* | **`12.49 s`** | `60.39 s` *(5.1× slower)* | `141.41 s` *(11.9× slower)* |
| 📦 **Model Load Time** | **`1.23 s`** | **`0.84 s`** | `21.80 s` *(18–26× slower)* | `33.45 s` *(27–40× slower)* |
| 🚀 **Token Generation** | **`3.9–4.5 tok/s`** | **`3.5 tok/s`** | `1.15 tok/s` *(3.4× slower)* | `0.41 tok/s` *(9.5× slower)* |
| 💾 **Peak Memory Footprint** | **`5.88 GB`** | **`5.34 GB`** | `2.14 GB` *(`mmap` thrash)* | `16.07 GB` *(100% RAM)* |
| 📉 **Page Faults** | **`134`** | **`458`** | `565,465` | `9,763` |
| 🔥 **SSD Swap-Outs (`vm_stat`)** | **`0.54 GiB`** | **`0.12 GiB`** | **`9.37 GiB`** *(80× more!)* | **`29.27 GiB`** *(252× more!)* |
| 💽 **Swap File Growth** | `8 → 8 GB` *(0 new)* | `8 → 8 GB` *(0 new)* | `8 → 13 GB` *(+5 GB)* | `13 → 16 GB` *(+8 GB)* |

> [!TIP]
> **With `inkling serve` warm + speculative decoding + multi-slot LCP prefix cache:**
> - **Prompt prefill**: `12.1 tok/s` cold (256-tok grouped-expert Metal GEMM) → **`123.7 tok/s`** on multi-turn LCP prefix hits (**25.7× faster**).
> - **Code / editing decode**: **`4.5–6.25 tok/s`** (`81–100%` zero-RAM n-gram draft acceptance).
> - **Kernel ceiling (`./inkling bench --backend metal`)**: `lm_head` (`Q6_K`, `NR=2`, 362 MB) hits **`79.1 GB/s`** (`4.79 ms/op`) — right at Apple M3's practical LPDDR5 bandwidth roof.

---

## 🧠 How It Fits on 16 GB RAM

General-purpose runtimes treat a 26.4B sparse looped MoE model as one giant blob, forcing a 16 GB Mac into either `mmap` page-fault thrashing or tens of gigabytes of SSD swap writes. `inkling-blood` exploits the exact structure of `inkling2_loop`:

```mermaid
flowchart LR
    SSD["NVMe SSD (Read-Only)<br/>F_NOCACHE parallel pread"] -->|"Misses streamed into<br/>pinned 32 MB slots"| Arena["32 MB Releasable<br/>MTLBuffer Slab Arena<br/>(Unified Memory 1×)"]
    Arena -->|"Wave 1+2: 2-Wave Fused<br/>NVFP4 MoE (host_oh=0ms)"| GPU["Apple M3 Metal GPU<br/>19 GGML Quants · 79.1 GB/s"]
    KV["Hybrid Quantized KV<br/>40 SWA Rings + 8 Paged<br/>(~36× smaller · LCP Cache)"] <-->|"ARM64 NEON unpack"| AMX["Apple AMX / vDSP<br/>Loop Ctrl · Router · Attn"]
    AMX <--> GPU
    Guard["Elastic RAM Guardian<br/>HOST_VM_INFO64 + VM Pressure"] -.->|"Drains upper 32 MB chunks<br/>or /admin/shrink · /unload"| Arena
```

- **🧱 32 MB Releasable `MTLBuffer` Arena + Async Hit/Miss Overlap** — Only ~1.11 GB of attention/conv/router/loop weights stay pinned (`token_embd` streams row-by-row). MoE experts live in homogeneous 32 MB untracked Metal chunks via an O(1) flat handle table. On every MoE layer, **cached hits launch on Metal immediately** while `dispatch_apply` + `F_NOCACHE` `pread` streams **misses** concurrently into pinned slots, hiding GPU hit latency completely behind NVMe I/O (`host_oh = 0 ms/tok`).
- **🛡️ Elastic Live-RAM Guardian** — Watches `HOST_VM_INFO64` reclaimable RAM + `kern.memorystatus_vm_pressure_level` (green/yellow/red), preserving a `1.25 GB` OS breathing margin when desktop apps are open, scaling up to `65%` of `recommendedMaxWorkingSetSize` (~6.2 GB cache) overnight, and draining upper 32 MB chunks back to macOS on pressure or via `POST /admin/shrink`.
- **📦 36× Smaller Hybrid KV Cache + Multi-Slot LCP Reuse** — 40 sliding-window slots are fixed `O(1024)` rings; 8 global slots allocate on-demand in 64-token pages; supports `q4_0`, `q8_0`, `f16`, `f32` with ARM64 NEON SIMD unpack and multi-slot Longest-Common-Prefix snapshots.
- **⚡ Dual-Accelerator Pipeline + Zero-RAM Speculative Decoding** — Metal GPU handles 19 GGML formats (including 2-wave fused NVFP4 MoE and `NR=2` `Q6_K`/`Q4_K`/`Q8_0`), Apple AMX/NEON handles sub-2 µs control/attention/conv ops, and a `4–6`-gram prompt-lookup drafter verifies up to 3 tokens per batched GPU pass with lossless SWA/conv rollback.

---

## 🚀 Quickstart

### 1. Prerequisites & Build
Requires **Blood `v0.0.20`**, **Clang 16+**, and **macOS 15+ arm64** for Metal (falls back to pure-Blood CPU kernels elsewhere).

```bash
# Run full test suite (47 Blood native tests + 8 Python watchdog tests)
blood test --engine native
python3 -B tests/test_overnight_queue.py

# Check, lint, and build the release binary
blood check && blood lint && blood build inkling.main -o ./inkling
```

### 2. Zero-Download Self-Test & RAM Planner
```bash
./inkling selftest --backend metal
./inkling budget --ram-gb 16 --ctx 32768 --kv q4
```

### 3. Download a Checkpoint (Resumable)
All 6 major Inkling 2 Mini GGUF checkpoints are **100% supported** on CPU and Metal:

```bash
./inkling download --quant iq4     # 14.65 GB · UD-IQ4_XS (recommended quality/speed balance)
./inkling download --quant iq3     # 10.86 GB · UD-IQ3_XXS (fastest on 16 GB RAM, highest hit rate)
./inkling download --quant q4      # 15.47 GB · UD-Q4_K_M
./inkling download --quant q3      # 12.69 GB · UD-Q3_K_XL
./inkling download --quant nvfp4   # 16.42 GB · ggml-org NVFP4
```

### 4. Run Inference (Auto-Downloads If Missing)
```bash
# Auto-guarded Metal chat with live UTF-8 streaming
./inkling run --quant iq4 \
  --chat \
  --prompt "Explain how Apple Silicon unified memory speeds up LLM inference." \
  --max-tokens 128 \
  --kv q4 \
  --ctx 16384

# Exact stage-by-stage GPU HW vs NVMe profiler
./inkling run models/Inkling-2-Mini-UD-IQ4_XS.gguf --no-download \
  --prompt "The capital of France is" \
  --max-tokens 32 --kv f16 --no-spec --temp 0 --profile
```

---

## 🌐 Local OpenAI Daemon & Overnight Worker

Keep the expert cache warm in RAM and expose a local **OpenAI-compatible HTTP + SSE API** (`http://127.0.0.1:8080`) for coding agents, scripts, or offline overnight batches:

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

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat (`stream: true` SSE or JSON, `reasoning_effort`, LCP prefix cache, speculative decoding) |
| `GET /v1/models` | Model discovery (`inkling-2-mini`) |
| `GET /health` | Live `phys_mb`, `avail_mb`, `vm_pressure`, `metal_live_bufs`, `metal_arena_chunks`, byte-exact cache stats, prefix/spec hit rates |
| `POST /admin/shrink` | Drain upper 32 MB Metal chunks down to `{"target_mb": N}` (or `?target_mb=N`) in `<5 ms` before heavy builds |
| `POST /admin/unload` | Immediately release all Metal memory (`metal_live_bufs = 0`, `metal_arena_chunks = 0`); auto-reloads on next request |

### 🌙 Planner-Worker Overnight Queue (`inkling-worker` skill)
Bundled in [`.agents/skills/inkling-worker/`](.agents/skills/inkling-worker/SKILL.md):
- **Interactive helper** ([`ask_inkling.py`](.agents/skills/inkling-worker/scripts/ask_inkling.py)): live SSE streaming, `--out`/`--append`/`--strip-fences` direct-to-file writes.
- **Offline DAG queue runner** ([`run_queue.py`](.agents/skills/inkling-worker/scripts/run_queue.py)): lets a cloud planner lock contracts & drop a `tasks.json` before bed, then runs **100% offline** overnight — retrying compiler/test failures, quarantining broken files, skipping blocked dependents, confirming `/admin/shrink` or `/admin/unload` before heavy builds, polling macOS `vm_pressure` + `vm_stat Swapouts` every 2 seconds, killing child process groups on health halts, and leaving a morning `tasks.json.report.md`.

```bash
python3 .agents/skills/inkling-worker/scripts/run_queue.py tasks.json --dry-run
python3 .agents/skills/inkling-worker/scripts/run_queue.py tasks.json
```

---

## 🛡️ Hardware Health & Overnight Safety

> [!TIP]
> **Leave `--expert-cache-mb 0` (the default!)** so the elastic guardian manages RAM automatically. MoE expert streaming is **100% read-only** (`F_NOCACHE`), which causes negligible SSD wear — the only real SSD risk is OS swap thrashing, which the elastic guardian + `run_queue.py` swap-out watchdog actively prevent.

| Component | Impact on 16 GB M3 | Best Practice |
|---|---|---|
| **NVMe SSD** | Streaming is read-only (flash wears on *writes*, not reads). `inkling-blood` wrote **`0.12 GiB`** swap-outs vs **`9.37–29.27 GiB`** on `llama.cpp`. | Use default `--expert-cache-mb 0` + `--kv q4`; close heavy browsers overnight; use `pre_verify_memory: "unload"` for heavy native compiles. |
| **Unified RAM** | Zero physical wear. Single-copy `1×` residency (host copies freed after Metal upload; `metal_live_bufs = 0` on idle unload/exit). | Keep `--idle-timeout 600` enabled on `inkling serve` so idle sessions return to `0 MB` Metal usage. |
| **CPU / GPU** | Protected by Apple Silicon thermal/power limits (~15–25 W sustained). | Run long overnight queues on a hard surface with airflow. |
| **Battery** | Main long-term wear factor under sustained unplugged GPU heat. | Stay plugged into wall power for long sessions. |

---

## 🗺️ Reference & Deep Dives

<details>
<summary><b>📋 Full CLI Flags (<code>inkling run</code> &amp; <code>inkling serve</code>)</b></summary>

| Flag | Default | Description |
|---|---|---|
| `--quant q4\|iq4\|iq3\|nvfp4\|q3` | `q4` | Model preset when path is omitted |
| `--no-download` | off | Fail instead of auto-downloading when model is missing |
| `--prompt TEXT` | `"hello"` | Input prompt (`run`) |
| `--chat` / `--system TEXT` | off | Wrap prompt in native Inkling 2 / ChatML chat template |
| `--effort LEVEL` | `none` (`0`) | Thinking effort (`none`, `minimal`, `low`, `medium`, `high`, or `0..0.99`) |
| `--no-stream` | off | Buffer output instead of live UTF-8 streaming |
| `--no-spec` | off | Disable zero-RAM n-gram speculative decoding on greedy Metal |
| `--profile` | off | Print per-stage ms (`ctrl_norm`, `attn_proj`, `attn_cpu`, `wo_gpu`, `moe_io`, `moe_gpu` `hw`/`host_oh`, `lm_head`, `all_gpu_hw`) |
| `--max-tokens N` | `32` | Maximum tokens to generate |
| `--ctx N` | `4096` | Context window length (SWA slots stay capped at `1024`) |
| `--expert-cache-mb M` | `0` (auto) | Strict MoE cache cap in MB (`0` = elastic live-RAM guardian) |
| `--kv q4\|q8\|f16\|f32` | `q8` (`q4` on `serve`) | KV cache quantization mode |
| `--backend auto\|cpu\|metal` | `metal` | Compute backend (`auto`/`metal` fall back to CPU if unavailable) |
| `--temp F` / `--seed N` | `0.0` / `42` | Sampling temperature (`0.0` = greedy) and PRNG seed |
| `--host` / `--port` / `--idle-timeout` | `127.0.0.1` / `8080` / `600` | `inkling serve` bind address and idle auto-unload seconds (`0` = keep loaded) |

</details>

<details>
<summary><b>📊 Memory Budget Breakdown (Apple M3 16 GB, 32K Context, <code>q4_0</code> KV)</b></summary>

Output from `./inkling budget --ram-gb 16 --ctx 32768 --kv q4`:

| Component | Size | Notes |
|---|---:|---|
| OS reserve | `4.00 GB` | macOS + Metal headroom |
| Pinned weights (4-bit) | `0.83 GB` | attention, convs, routers, loop controllers |
| MoE experts total (4-bit) | `12.75 GB` | streamed from SSD on demand |
| Expert LRU cache budget | `10.79 GB` | **84% cached** (~108/128 experts/layer) |
| KV cache (SWA ring) | `45.0 MB` | 40 local slots capped at 1024 tokens |
| KV cache (Full paged) | `288.0 MB` | 8 global slots at 32K context |
| **KV cache TOTAL** | **`333.0 MB`** | vs. **`12.00 GB`** naive 48-layer F32 (~36× smaller) |
| Short-conv state + scratch | `37.6 MB` | reused across all 48 layer visits |

</details>

<details>
<summary><b>🧬 Architecture Implemented (<code>inkling2_loop</code>)</b></summary>

Matches `thinkingmachines/Inkling-2-Mini` and `ggml-org/llama.cpp`'s `inkling2.cpp` + `inkling2-loop.cpp`:
- **Dimensions**: `hidden_size = 2304`, `24` physical layers → `48` logical slots, `24` Q / `8` KV heads (`head_dim = 128`), `128` experts (`top-8`, `ff = 1152`), `vocab_size = 200058` unpadded / `201024` padded.
- **Looped Core**: Prelude `0..6` (1×), looped core `6..18` (**3 passes** with shared weights, separate KV/conv slots, and rank-64 `gain`/`forget` cross-pass controllers), postlude `18..24` (1×).
- **Block Attention Residuals**: RMS-normalized depth-wise softmax attention over `[blocks..., cur]` (`block_size = 6`).
- **Causal Short Convolutions**: Kernel size `4` on K, V, attention output, and FFN output; dynamic per-head taps on full-attention layers.
- **No RoPE — Relative-Position Bias**: `d_rel = 16`, `rel_extent = 1024`, L2-clipped Q/K/R, gamma-free Value RMSNorm, log-scaled positions on full-attention layers, learned per-query sink logits.
- **SiTU MoE FFN**: Sigmoid router (`route_scale = 8.0`) + `situ(g, u) = beta * tanh(g/beta) * sigmoid(g) * lb * tanh(u/lb)` (`beta = 4.0`, `lb = 25.0`, overflow-safe `safe_tanh` on Metal) + `30.0` final logit softcap.

</details>

<details>
<summary><b>📁 Codebase Map</b></summary>

| Path | Responsibility |
|---|---|
| `package.blood` / `main.blood` | Package manifest, macOS Metal/ObjC FFI link config, thin CLI entrypoint |
| `cli/{guardian,commands,bench}.blood` | Shared elastic RAM guardian, `inspect`/`run` commands, `bench`/`selftest` |
| `cli/{serve_protocol,serve}.blood` | HTTP/JSON/SSE/health wire codec; OpenAI daemon, LCP prefix cache, `/admin/shrink`, `/admin/unload` |
| `cli/download.blood` & `scripts/download-model.sh` | Resumable Hugging Face GGUF downloaders (`curl -C -` + atomic rename) |
| `format/gguf_{reader,writer}.blood` | Streaming GGUF v3 parser, `inkling2_loop` config loader, synthetic test fixture writer |
| `quant/{types,legacy,kquants,iq_grids,dispatch}.blood` | All 19 GGML formats (CPU reference dequant + fused dot + `Q4_0`/`Q8_0` quantizers) |
| `engine/{config,budget,ops,weights}.blood` | Architecture config, RAM budget planner, math ops, single-copy `errdefer` weight loader |
| `engine/{kv_cache,prefix_cache,expert_cache}.blood` | Hybrid SWA/paged KV + NEON unpack; LCP `PrefixCache` + rollback; LFU-LRU + chunk-draining expert cache |
| `engine/{scratch,forward_attn,forward_moe,forward}.blood` | Scratch buffers, attention stage, async Hit/Miss MoE stage, thin token forward loop |
| `engine/{prefill_layer,prefill,speculative}.blood` | 256-tok batched layer prefill, chunk runner + speculative multi-token verifier, `4–6`-gram drafter |
| `engine/{tokenizer,chat_template,sampler}.blood` | BPE tokenizer + UTF-8 streaming, Inkling 2 chat/`--effort` templates, sampler |
| `gpu/metal.blood` | Blood `extern service MetalHost` bridge |
| `csrc/kernels_{legacy,kquants,moe}_msl.h` & `csrc/iq_grids_msl.h` | 19-format 128B-coalesced MSL shaders, `NR=2` `Q8_0`/`Q4_K`/`Q6_K`/`NVFP4`, 2-wave fused NVFP4 MoE, `safe_tanh` |
| `csrc/metal_{internal.h,arena.m,gemv.m,moe.m}` | 32 MB chunked slab arena + `F_NOCACHE` pread, device init + GEMV/batch, fused 2-wave & async Hit/Miss MoE |
| `csrc/{ops_accel,http_server,pretokenizer}.m` | Apple AMX/NEON + Mach VM telemetry, POSIX HTTP/SSE server, Unicode BPE pre-tokenizer |
| `.agents/skills/inkling-worker/` | Planner-worker skill (`SKILL.md`, `ask_inkling.py`, `run_queue.py`) |
| `tests/*_tests.blood` & `tests/test_overnight_queue.py` | 47 Blood native tests (split into core/cache/model/tokenizer/metal_kernels/metal_moe/metal_e2e) + 9 Python watchdog tests |

</details>

---

> [!NOTE]
> **Current scope:** Text-only (`inkling2_vision` and `mtp_config` are not yet implemented). 100% of tensor formats across `UD-Q4_K_M`, `UD-IQ4_XS`, `UD-Q3_K_XL`, `UD-IQ3_XXS`, `NVFP4`, and `IQ4_NL` are supported on CPU & Metal (`19` formats; only 1-bit `IQ1_S`/`IQ1_M` remain).
