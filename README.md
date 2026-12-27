# inkling-blood

A RAM-optimized inference engine for Thinking Machines Lab's **Inkling 2 Mini** (`inkling2_loop`) written in **Blood (`v0.0.20`)**, with an optional Apple Silicon Metal compute bridge.

Built specifically to run a 26.4B sparse looped MoE model inside **16 GB of unified memory** (e.g. an Apple M3 MacBook) without blowing up RAM on weights or KV cache.

---

## How it fits on 16 GB RAM

General-purpose engines treat Inkling 2 Mini's 26.4B weights and 48 logical layers uniformly. `inkling-blood` takes advantage of the model's exact structure:

1. **NVMe/SSD MoE Expert LRU Cache** — Only ~3.4B–5.4B parameters are active per token. Attention, norms, short convolutions, routers, embeddings, and loop controllers stay pinned in RAM (**~0.83 GB** at 4-bit). MoE expert slabs (`ffn_gate_up_exps` / `ffn_down_exps`) stay on disk and are streamed on demand via exact byte-offset reads (`std.sys.Fs.read_exact_at`) under a strict byte budget. Eviction prefers dropping non-core experts first so middle-core layers (`[6..18)`), reused 3× per token, stay hot.
2. **Hybrid Quantized KV Cache (~36× smaller)** —
   - **Sliding-window layers** (20/24 physical → 40/48 slots): fixed circular ring buffers of length `min(max_ctx, sliding_window)` (`O(1024)` memory regardless of context length).
   - **Full-attention layers** (4/24 physical → 8/48 slots): paged on-demand allocation (64 tokens per page; starts at 0 bytes).
   - Supports `q4_0`, `q8_0`, `f16`, and `f32` KV quantization.
3. **Zero-Allocation Decode Loop** — Single-token scratch buffers are allocated once and reused across all 48 logical layer visits.
4. **Fused Quantized Dot Products (14 GGML Formats)** — `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, and `NVFP4` rows are dotted directly in place on both CPU and Apple Silicon Metal GPU with no full-matrix dequantization buffers.
5. **Fused 4-Wave Concurrent GPU MoE Pipeline** — All active `top-k` experts for a layer (`gate_up → SiTU → down → weighted_accum`) execute inside **one** `MTLCommandBuffer` using a concurrent compute encoder (`MTLDispatchTypeConcurrent`) with 3 intra-GPU buffer barriers and batch-eviction protection, cutting per-layer host↔GPU syncs by ~16× and reaching **~25–34 GB/s** on Apple M3 (**10–45× faster** than CPU).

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
# Run all 36 unit & end-to-end tests (includes all 14 Metal GPU kernels & fused MoE equivalence)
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
# Uses default path models/Inkling-2-Mini-UD-Q4_K_M.gguf (or UD-IQ4_XS with --quant iq4)
./inkling run --quant iq4 \
  --prompt "hello world" \
  --max-tokens 64 \
  --expert-cache-mb 8500 \
  --kv q4 \
  --ctx 16384 \
  --backend metal \
  --temp 0.0 \
  --seed 42

# Explicit path, disable auto-download
./inkling run /path/to/inkling-2-mini.gguf --no-download --prompt "hello" --backend cpu
```

| Flag | Default | Description |
|---|---|---|
| `--quant q4\|iq4\|nvfp4\|q3` | `q4` | Model preset when path is omitted (`UD-Q4_K_M`, `UD-IQ4_XS`, `NVFP4`, or `UD-Q3_K_XL`) |
| `--no-download` | off | Fail instead of auto-downloading when model is missing |
| `--prompt TEXT` | `"hello"` | Input prompt |
| `--max-tokens N` | `32` | Maximum tokens to generate |
| `--ctx N` | `4096` | Context window length (SWA slots stay capped at `1024`) |
| `--expert-cache-mb M` | `0` (all) | Strict RAM ceiling in MB for the MoE expert LRU cache |
| `--kv q4\|q8\|f16\|f32` | `q8` | KV cache quantization mode |
| `--backend auto\|cpu\|metal` | `cpu` | Compute backend (`auto`/`metal` fall back to CPU if unavailable) |
| `--temp F` | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `--seed N` | `42` | Deterministic PRNG seed for sampling |

### 6. Benchmark production matrix shapes & fused MoE layers (CPU vs. Metal)
```bash
./inkling bench --backend cpu
./inkling bench --backend metal
```

Measured on **Apple M3 (8 CPU / 10 GPU cores, 16 GB unified memory)** for a full production MoE layer (`8` active experts, `d=2304`, `ff=1280`, ~36–38 MB/layer):

| Format | CPU (`ms/layer`) | Metal Fused 1-CmdBuf (`ms/layer`) | Effective Bandwidth | Speedup |
|---|---:|---:|---:|---:|
| `IQ4_XS` (35.8 MB) | `21.71 ms` | **`1.10 ms`** | **`34.1 GB/s`** | **19.7×** |
| `Q4_K` (37.9 MB) | `67.12 ms` | **`1.47 ms`** | **`26.9 GB/s`** | **45.7×** |
| `NVFP4` (37.9 MB) | `17.07 ms` | **`1.60 ms`** | **`24.8 GB/s`** | **10.7×** |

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
| `main.blood` | Thin CLI entrypoint (`download`, `inspect`, `budget`, `run`, `selftest`, `bench`) |
| `cli/commands.blood` | Command handlers (`cmd_inspect`, `run_inference`, `cmd_bench`, `cmd_selftest`) |
| `cli/download.blood` | Resumable Hugging Face GGUF downloader (`curl -C -` + atomic rename) |
| `format/gguf_reader.blood` | Symlink-safe (`stat_fd`) streaming GGUF v3 index reader & `inkling2_loop` config parser |
| `format/gguf_writer.blood` | GGUF v3 writer and synthetic `inkling2_loop` fixture generator (for tests & `selftest`) |
| `quant/types.blood` | `GgmlType` (14 formats), LE I/O, `IQ4_NL`/`NVFP4`/`UE4M3` tables, `Q4_0`/`Q8_0` quantizers |
| `quant/legacy.blood` | Fused dot & row dequant for `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL`, `NVFP4` |
| `quant/kquants.blood` | Fused dot & row dequant for 256-elem super-blocks (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) |
| `quant/dispatch.blood` | Unified `dot_row_typed`, `matvec_typed`, `load_row_typed` dispatchers |
| `engine/config.blood` | `InklingConfig`, `LoopConfig`, `KvQuantMode`, and architectural invariants |
| `engine/budget.blood` | `MemoryBudget`, `scratch_budget_bytes`, and actual-GGUF budget planner |
| `engine/ops.blood` | `RMSNorm`, `L2` clip, `SiTU`, `log_scale_tau`, causal short conv, block AttnRes, loop controller, rel-pos sink attention |
| `engine/kv_cache.blood` | Hybrid SWA ring-buffer + 64-token paged full-attention KV cache and short-conv history |
| `engine/expert_cache.blood` | Disk-backed MoE expert LRU cache with strict byte cap, single-copy Metal handles, loop-core & batch eviction protection |
| `engine/weights.blood` | `QuantMatrix`, `LayerWeights`, `InklingModel`, axis/superblock validation, and `errdefer` Metal cleanup |
| `engine/forward.blood` | `ScratchBuffers`, batched attention dispatch, fused GPU MoE dispatch, and 3-stage looped `forward_token_opt` |
| `engine/tokenizer.blood` | Byte-level ranked BPE tokenizer (GPT-2 & Inkling/o200k), special-token fast-path, lossy UTF-8 decoder |
| `engine/sampler.blood` | Greedy argmax, temperature, top-k, and top-p sampling with deterministic `xorshift64` PRNG |
| `gpu/metal.blood` | Blood `extern service MetalHost` wrapper (14 quant types, batched GEMV, fused `metal_moe_layer`, telemetry) |
| `csrc/kernels_msl.h` | Standalone MSL compute shaders for all 14 GGML types + fused `situ_activate` & `moe_weighted_accum` |
| `csrc/metal_bridge.m` | ObjC Metal device, persistent handle table, concurrent multi-GEMV & 4-wave fused MoE encoder |
| `csrc/pretokenizer.m` | Zero-substring-alloc Foundation Unicode BPE pre-tokenizer (GPT-2 & o200k) |
| `scripts/download-model.sh` | Standalone resumable Hugging Face GGUF downloader |
| `tests/*_tests.blood` | 36 native unit, tokenizer, cache, E2E, and M3 Metal GPU equivalence/concurrency/leak tests |

---

## Current limitations & roadmap

- **Text-only**: Vision encoder (`inkling2_vision`) and multi-token prediction (`mtp_config`) heads are not yet implemented.
- **Single-Copy Metal Unified Memory & Fused MoE**: Weights registered on Apple Silicon `MTLResourceStorageModeShared` drop their redundant host `Vec<u8>`, keeping RAM at `1×`. All 14 GGML quant types run on GPU via 32-lane SIMD-group (`simd_sum`) shaders, with concurrent batched attention projections and a 4-wave single-command-buffer fused MoE layer (`inkling_metal_moe_layer`).
- **Quantization coverage**: 100% of tensor types in `unsloth/Inkling-2-Mini-UD-Q4_K_M.gguf` (15.47 GB), `unsloth/Inkling-2-Mini-UD-IQ4_XS.gguf` (14.65 GB), `ggml-org/Inkling-2-Mini-NVFP4.gguf` (16.42 GB), and `ggml-org/Inkling-2-Mini-IQ4_NL.gguf` (16.42 GB) are supported on both CPU and Metal. Ultra-low-bit grid quants (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) used by `UD-Q3_K_XL` / `UD-IQ3_XXS` are not yet implemented.
- **Tokenizer**: Full byte-level ranked BPE with GPT-2 and Inkling/o200k Unicode pre-tokenization (`csrc/pretokenizer.m`), whole-piece lookup, and split multi-byte UTF-8 decoding.
- **Single-token decode**: `prefill` processes prompt tokens sequentially through `forward_token_opt` (skipping `lm_head` on intermediate prompt tokens) without batched GEMM.
