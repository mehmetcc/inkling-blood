# Architecture Audit & Optimization Plan

Status snapshot: **Steps 1–3 completed and hardware-verified on Apple M3** (`36/36` native tests passing, `blood check` & `blood lint` clean with 0 findings, all 14 GGML quant formats verified CPU == Metal GPU, fused 4-wave GPU MoE verified with zero leaks).

---

## 1. Codebase Health & Folder Refactor — DONE

Split all oversized root files into clean Blood internal subfolders sharing `namespace inkling`, keeping every file well below `read_file`'s 800-line window and separating production code from test fixtures and MSL shaders:

```text
inkling-blood/
  package.blood
  main.blood                  # 211 lines — thin CLI dispatch
  cli/
    commands.blood            # 348 lines — run, inspect, budget, bench, selftest
    download.blood            #  74 lines — curl/mv resumable downloader
  format/
    gguf_reader.blood         # 542 lines — streaming GGUF v3 index & metadata
    gguf_writer.blood         # 327 lines — GGUF v3 writer + synthetic inkling2_loop fixture
  quant/
    types.blood               # 346 lines — GgmlType (14 types), LE I/O, IQ4/NVFP4/UE4M3 tables, Q4_0/Q8_0 quantizers
    legacy.blood              # 201 lines — F32, F16, BF16, Q4_0, Q5_0, Q8_0, IQ4_NL, NVFP4
    kquants.blood             # 451 lines — Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
    dispatch.blood            #  82 lines — dot_row_typed, matvec_typed, load_row_typed
  engine/
    config.blood              # 252 lines — InklingConfig, LoopConfig
    budget.blood              # 226 lines — MemoryBudget + actual-GGUF planner
    ops.blood                 # 407 lines — RMSNorm, SiTU, short-conv, AttnRes, rel-pos attn
    kv_cache.blood            # 343 lines — SWA ring + paged full KV + conv state
    expert_cache.blood        # 279 lines — SSD LRU MoE streamer + batch eviction protection
    weights.blood             # 422 lines — QuantMatrix, LayerWeights, load_inkling_model
    forward.blood             # 709 lines — ScratchBuffers, run_layer, forward_token_opt
    tokenizer.blood           # 521 lines — byte-level ranked BPE
    sampler.blood             # 140 lines — greedy / top-k / top-p
  gpu/
    metal.blood               # 175 lines — MetalHost FFI wrapper (14 types + fused MoE)
  csrc/
    kernels_msl.h             # 518 lines — standalone MSL compute shaders (14 GEMVs + SiTU + accum)
    metal_bridge.m            # 498 lines — ObjC device, buffer table, concurrent batch & fused MoE
    pretokenizer.m            #  68 lines — Unicode BPE regex splitter
  tests/
    core_tests.blood          # 370 lines
    cache_tests.blood         # 237 lines
    tokenizer_tests.blood     # 110 lines
    model_tests.blood         # 319 lines
    metal_tests.blood         # 491 lines
```

---

## 2. Metal Optimization — Fused 4-Wave GPU MoE Pipeline — DONE

Implemented `inkling_metal_moe_layer` (`csrc/metal_bridge.m` + `csrc/kernels_msl.h`) and wired it into `engine/forward.blood` with batch-eviction protection (`ExpertCache.ensure_expert_protected`):
- Encodes all `top-k` active experts inside **one `MTLCommandBuffer`** using `MTLDispatchTypeConcurrent` + 3 `MTLBarrierScopeBuffers` barriers:
  1. Wave 1: all `k` `gate_up` GEMVs execute concurrently across M3 GPU cores.
  2. Wave 2: one fused `situ_activate` dispatch over `k * n_ff` activations.
  3. Wave 3: all `k` `down` GEMVs execute concurrently.
  4. Wave 4: one fused `moe_weighted_accum` reduction into `d` outputs.
- Also upgraded `inkling_metal_gemv_batch` (Q/K/V/R/sinks/gate) to `MTLDispatchTypeConcurrent`.

### Measured Apple M3 Speedup (8 active experts, `d=2304`, `ff=1280`, ~36–38 MB/layer)
- `IQ4_XS`: `21.71 ms/layer` CPU → **`1.10 ms/layer` Metal (`34.1 GB/s`, 19.7× faster)**
- `Q4_K`: `67.12 ms/layer` CPU → **`1.47 ms/layer` Metal (`26.9 GB/s`, 45.7× faster)**
- `NVFP4`: `17.07 ms/layer` CPU → **`1.60 ms/layer` Metal (`24.8 GB/s`, 10.7× faster)**
- Synthetic `selftest --backend metal`: improved from `154 ms (77 tok/s)` → **`77 ms (155 tok/s)`** (`live_bufs=0`, `delta=0`).

---

## 3. Real Unsloth & ggml-org Checkpoint Quant Coverage — DONE (14 GGML Types)

Probed real Hugging Face GGUF headers via HTTP Range requests (`unsloth/Inkling-2-Mini-GGUF` and `ggml-org/Inkling-2-Mini-GGUF`; all `ver=3`, `arch=inkling2_loop`, `pre=inkling2`, `744` tensors):

| Checkpoint | Size | Actual Tensor Types in GGUF Header | Supported Now |
|---|---:|---|---|
| `unsloth/Inkling-2-Mini-UD-Q4_K_M.gguf` | 15.47 GB | `F32, Q8_0, Q5_K, BF16, NVFP4` | **Yes (100% CPU + Metal)** |
| `unsloth/Inkling-2-Mini-UD-IQ4_XS.gguf` | 14.65 GB | `F32, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, BF16, NVFP4` | **Yes (100% CPU + Metal)** |
| `ggml-org/Inkling-2-Mini-NVFP4.gguf` | 16.42 GB | `F32, BF16, NVFP4` | **Yes (100% CPU + Metal)** |
| `ggml-org/Inkling-2-Mini-IQ4_NL.gguf` | 16.42 GB | `F32, BF16, IQ4_NL` | **Yes (100% CPU + Metal)** |
| `unsloth/Inkling-2-Mini-UD-Q3_K_XL.gguf` | 12.70 GB | Adds `IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S` | Future (optional grid quants) |
| `unsloth/Inkling-2-Mini-UD-IQ3_XXS.gguf` | 10.86 GB | Adds `IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS` | Future (optional grid quants) |

Added `Q5_0`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, and `NVFP4` (exact upstream `llama.cpp` bit layouts and `UE4M3` / `kvalues_fp4` / `kvalues_iq4nl` tables) on both CPU (`quant/`) and Metal (`csrc/kernels_msl.h`), verified across all 14 formats.

---

## 4. Remaining Work (Optional Next Steps)

1. **Real Checkpoint Parity Verification**:
   - Download `Inkling-2-Mini-UD-IQ4_XS.gguf` (`./inkling download --quant iq4`, 14.65 GB) or `UD-Q4_K_M` (`--quant q4`, 15.47 GB).
   - Compare prompt token IDs and first-token logits against upstream `ggml-org/llama.cpp`.
   - Verify process RSS / peak unified memory against `./inkling budget <model.gguf> --backend metal`.
2. **Optional Ultra-Low-Bit Grid Quants (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`)**:
   - Only needed if targeting `UD-IQ3_XXS` (10.86 GB) or `UD-Q3_K_XL` (12.70 GB).
3. **Optional Further Metal Bandwidth Tuning**:
   - Vectorized `uchar4`/`half4` loads in K-quant/NVFP4 shaders and full-layer GPU command-buffer pipelining (moving RMSNorm + residual adds onto GPU) to push beyond 34 GB/s toward M3's ~80 GB/s peak.
