# Architecture Audit & Optimization Plan

Status snapshot as of commit `fff3a08` (33/33 native M3 tests passing, `blood check` & `blood lint` clean, real M3 Metal SIMD-group kernels verified across all 9 GGML types).

---

## 1. Codebase Health & Folder Refactor (Agent + Human Readability)

Blood natively supports internal subfolders sharing the parent `namespace inkling` without child `package.blood` manifests (`blood guide style`). Right now 18 `.blood` files live flat in the root directory, and several files exceed `read_file`'s 800-line window or mix production code with test fixtures:

| Current File | Lines | Problem |
|---|---:|---|
| `model.blood` | 1,268 | Mixes types/scratch, GGUF weight loader/validator, 300-line `run_layer` + looped forward graph, and test-only synthetic GGUF generator |
| `quant.blood` | 758 | Mixes `GgmlType` metadata, LE I/O, legacy quants, and duplicated K-quant dot/dequant loops |
| `csrc/metal_bridge.m` | 741 | Embeds ~300 lines of MSL shaders as a C string literal inside the ObjC host/handle table + pthread selfcheck |
| `gguf_io.blood` | 665 | Mixes streaming reader, config parser, and test-only GGUF writer |
| `main.blood` | 515 | Mixes CLI arg parsing, downloader, inspect, budget, run, selftest, and bench |

### Target folder structure (every file 100–350 lines)
```text
inkling-blood/
  package.blood
  main.blood                  # thin CLI dispatch (~120 lines)
  cli/
    commands.blood            # run, inspect, budget, bench, selftest
    download.blood            # curl/mv resumable downloader
  format/
    gguf_reader.blood         # streaming GGUF v3 index & metadata
    gguf_writer.blood         # GGUF v3 writer + synthetic inkling2_loop fixture
  quant/
    types.blood               # GgmlType, LE read/write, Q4_0/Q8_0 quantize
    kquants.blood             # Q3_K/Q4_K/Q5_K/Q6_K (and IQ*/Q2_K) fused dot + dequant
    dispatch.blood            # dot_row_typed, matvec_typed, load_row_typed
  engine/
    config.blood              # InklingConfig, LoopConfig
    budget.blood              # MemoryBudget + GGUF budget planner
    ops.blood                 # RMSNorm, SiTU, short-conv, AttnRes, rel-pos attn
    kv_cache.blood            # SWA ring + paged full KV + conv state
    expert_cache.blood        # SSD LRU MoE streamer
    weights.blood             # QuantMatrix, LayerWeights, load_inkling_model
    forward.blood             # ScratchBuffers, run_layer, forward_token_opt
    tokenizer.blood           # byte-level ranked BPE
    sampler.blood             # greedy / top-k / top-p
  gpu/
    metal.blood               # MetalHost FFI wrapper
  csrc/
    kernels.metal             # standalone MSL compute shaders
    metal_bridge.m            # ObjC device, buffer table, single/batched dispatch
    pretokenizer.m            # Unicode BPE regex splitter
  tests/
    core_tests.blood
    cache_tests.blood
    tokenizer_tests.blood
    model_tests.blood
    metal_tests.blood
```

---

## 2. Metal Optimization — Fused GPU MoE Pipeline (Highest Performance Leverage)

### Bottleneck measured on Apple M3 (10 GPU cores, Metal 4)
Even with batched QKV+R+Sink+Gate dispatch, one token of Inkling 2 Mini (`48` logical layer visits, `top-8` experts) submits ~18 separate `MTLCommandBuffer` + `waitUntilCompleted` syncs per layer (~865 syncs/token). At the measured `~0.15 ms` sync floor:
- ~130 ms/token is spent purely on CPU↔GPU synchronization before math or SSD I/O.
- Production-shape (`2304`-dim) single-GEMV Metal throughput sits at `5.4–16.9 GB/s` (6–19.5× faster than CPU, but still far below M3's ~80–100 GB/s unified memory bandwidth).

### Action items
1. **Fused GPU MoE Pipeline (16 syncs/layer → 1 sync/layer):**
   - Add small MSL kernels for `situ_pair` and weighted `moe_accum` in `csrc/kernels.metal`.
   - Encode all `top-8` active experts (`8 × gate_up → 8 × SiTU → 8 × down → weighted sum`) into **one `MTLCommandBuffer`** with a single `waitUntilCompleted`.
   - Reduces total syncs/token from ~865 → ~150 (~5–6× reduction) and saturates M3 memory bandwidth across consecutive experts.
2. **Vectorized K-quant loads (`uchar4`/`half4`) & layer pipelining:**
   - Push `Q4_K` / `Q3_K` / `Q6_K` GEMV bandwidth from ~8–11 GB/s toward 40–65 GB/s on M3.

---

## 3. Unsloth Dynamic Quant Support (`IQ3_XXS`, `IQ4_XS`, `Q2_K`) for 16 GB M3

Actual checkpoint sizes from `unsloth/Inkling-2-Mini-GGUF`:

| Checkpoint | Size | 16 GB M3 Fit | Supported Today |
|---|---:|---|---|
| `Inkling-2-Mini-UD-Q4_K_M.gguf` | 15.47 GB | Streaming (~70% cached) | Yes (`Q4_K`/`Q5_K`/`Q6_K`) |
| `Inkling-2-Mini-UD-IQ4_XS.gguf` | 14.65 GB | Streaming (~74% cached) | No (`IQ4_XS`) |
| `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 12.70 GB | Streaming (~85% cached) | Yes (`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`) |
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | **10.86 GB** | **~99–100% resident in RAM** | No (`IQ3_XXS`) |
| `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 8.51 GB | 100% in RAM + large context | No (`Q2_K`) |

### Action items
1. **Inspect real Unsloth GGUF headers via HTTP Range request** (first ~10 MB only, no 11 GB download) for `UD-Q3_K_XL` and `UD-IQ3_XXS` to enumerate the exact tensor types present in both checkpoints.
2. **Implement `IQ3_XXS`, `IQ4_XS`, and `Q2_K`** on both CPU (`quant/`) and Metal (`csrc/kernels.metal`), verified against CPU/reference test vectors. `UD-IQ3_XXS` (10.86 GB) + 32K Q4 KV cache (333 MB) fits nearly 100% in 16 GB M3 unified RAM with minimal SSD streaming.

---

## 4. Real Checkpoint Parity Verification

1. Download a real checkpoint (`./inkling download --quant q3` or `UD-IQ3_XXS` once added).
2. Compare prompt token IDs (contractions, punctuation, Unicode, special tokens) and first-token logits against upstream `ggml-org/llama.cpp`.
3. Measure actual process RSS and peak unified memory against `./inkling budget <model.gguf> --backend metal` during prefill and generation.

---

## Execution Order

1. **Refactor into clean Blood folders** (`cli/`, `format/`, `quant/`, `engine/`, `gpu/`, `tests/`, standalone `csrc/kernels.metal`) — guarded by all 33 existing tests.
2. **Inspect real Unsloth GGUF headers & add `IQ3_XXS` / `IQ4_XS` / `Q2_K`** (CPU + Metal).
3. **Implement fused GPU MoE pipeline** (single `MTLCommandBuffer` for all 8 experts per layer).
4. **Run real checkpoint parity & M3 RSS/throughput benchmarks.**
