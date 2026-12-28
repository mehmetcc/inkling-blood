# Architecture Audit & Optimization Plan

Status snapshot: **ALL 7 PHASES COMPLETE & HARDWARE-VERIFIED ON APPLE M3 16 GB** (`47/47` native tests passing, `blood check` & `blood lint` clean with 0 findings, 100% token-for-token parity with `llama.cpp` on real 14.65 GB `Inkling-2-Mini-UD-IQ4_XS.gguf`, **19 GGML quant formats** covering `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-IQ4_XS` / `UD-Q4_K_M` / `NVFP4`, **32 MB chunked releasable `MTLBuffer` slab arena**, **2-wave fused NVFP4 MoE** + **pinned async Hit/Miss GPU+NVMe overlap**, **`79.1 GB/s` `NR=2` `Q6_K` `lm_head`**, persistent **`inkling serve`** OpenAI HTTP/SSE daemon with **256-token prefill chunks**, **elastic VM-pressure RAM guardian**, **ARM64 NEON quantized KV unpack**, **multi-slot LCP prefix caching**, and **zero-RAM N-gram speculative decoding**).

---

## Completed Milestones

1. **Clean Blood Folder Architecture (`cli/`, `format/`, `quant/`, `engine/`, `gpu/`, `tests/`, `csrc/`)** — DONE.
2. **19 GGML Quant Formats (CPU + 128B-Coalesced Metal GPU)** — DONE.
   - Full coverage of `UD-Q4_K_M` (15.47 GB), `UD-IQ4_XS` (14.65 GB), `UD-Q3_K_XL` (12.69 GB), `UD-IQ3_XXS` (10.86 GB), `NVFP4` (16.42 GB), and `IQ4_NL` (16.42 GB) — including `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` lattice grid tables and zero-inner-loop Metal SIMD shaders (`csrc/iq_grids_msl.h`, `quant/iq_grids.blood`).
   - `lm_head` (`Q6_K`, `NR=2`, 362 MB) hits **`79.1 GB/s`** (`4.79 ms/op`); 2-wave fused `moe_layer` (`NVFP4`, top-8, 37.9 MB) hits **`50.1 GB/s`** (`0.79 ms/layer`); `moe_layer` (`IQ4_XS`, top-8) hits **`49.5 GB/s`** (`0.75 ms/layer`).
3. **Dual-Accelerator Pipeline (Metal GPU + Apple AMX/NEON) & Zero-Copy `F_NOCACHE` Slab Pool** — DONE.
   - Concurrent multi-x 6–8 matrix attention batch (`inkling_metal_gemv_batch_mx`), 4-wave fused GPU MoE (`inkling_metal_moe_layer`), and 256-token grouped-expert batched GPU prefill (`inkling_metal_moe_prefill_batch`, compact AttnRes `max_blocks`, AMX short-convs).
   - Apple AMX (`cblas_sgemv`) / `vDSP` / `vecLib` / ARM64 NEON kernels (`csrc/ops_accel.m`) for `loop_control`, MoE router, `attn_res_mix`, `rel_pos_attn`, `rms_norm`, unrolled causal short convs, and vectorized `Q4_0`/`Q8_0`/`F16`/`F32` KV window unpacking.
   - Zero-copy parallel `F_NOCACHE` `pread` directly into recycled unified-memory `MTLBuffer`s with LFU-LRU loop-core priority, plus streamed `token_embd.weight` (`-492 MB` pinned RAM).
4. **Real 14.65 GB Checkpoint Parity & Head-to-Head vs. `llama.cpp` (Apple M3 16 GB)** — DONE.
   - **100% token-for-token identical greedy output** vs. upstream `llama.cpp` (`--kv f16`).
   - **Load**: `0.79–0.84 s` vs. `22.3–25.9 s` (**27–31× faster**).
   - **Prefill**: `12.1 tok/s` cold (256-tok chunk) / **`123.7 effective tok/s`** multi-turn LCP hit vs. `0.53–0.69 tok/s` on `llama.cpp`.
   - **Decode**: `4.3–6.25 tok/s` (with 81–100% speculative acceptance on code) vs. `0.33–0.73 tok/s` on `llama.cpp`.
5. **Persistent Local OpenAI HTTP/SSE Daemon (`inkling serve`)** — DONE.
   - POSIX TCP HTTP/1.1 + SSE streaming server (`csrc/http_server.m` + `cli/serve.blood`) exposing `POST /v1/chat/completions`, `GET /v1/models`, and `GET /health`.
   - `--effort` / `reasoning_effort` thinking control (separating `reasoning_content` vs `content`), `--idle-timeout` auto-unload + `inkling_metal_trim_scratch()`, and clean `SIGINT`/`SIGTERM` teardown (`metal_live_bufs = 0`).
6. **Phase-6 Live-Workload Optimizations (Verified on M3 Air 16 GB)** — DONE.
   - **256-token prefill chunks**: 291-token cold prompt prefill `~54–78 s` → **`23.9 s`** (`12.1 tok/s`, **2.3× faster**).
   - **Elastic VM-pressure RAM guardian**: Eliminated `fixed_used` double-subtraction, caps strictly at `65% * rec_max` (~6.7 GB cache), and shrinks/expands live via `ExpertCache.resize_budget` on `kern.memorystatus_vm_pressure_level` (verified live: automatically shed `6687 MB → 5013 MB` on yellow pressure and recovered smoothly).
   - **Multi-slot LCP prefix cache (`PrefixCache`)**: Pinned slot-0 system prompt + rotating multi-turn conversation snapshots — 545-token multi-turn prefill dropped `113.3 s` → **`4.4 s` (25.7× faster)** with `prefix=HIT(511 tok)` while new tasks still hit slot 0 (`38 tok`).
   - **Zero-RAM `4–6`-gram speculative decoding**: `154/180` (**85.6% acceptance**) across code refactoring & editing (`4.4–6.25 tok/s`), lossless SWA-ring + short-conv rollback verified in native tests.
   - **ARM64 NEON KV unpack**: Bit-exact match against scalar across `F32`/`F16`/`Q8_0`/`Q4_0`, SWA wrap-around, and multi-page full attention.
7. **Phase-7 Measure-First Metal/MoE Decode Pipeline Overhaul (Verified on M3 Air 16 GB)** — DONE.
   - **Metal GPU hardware timestamping (`--profile`)**: Instrumented `cmd.GPUStartTime`/`cmd.GPUEndTime` (`hw` vs `host_oh`) and split `wo_gpu` out of `attn_cpu` (`2–5 ms/tok`), diagnosing the true bottleneck (GPU residency/dispatch overhead + macOS memory-compression cliff above `phys ~ 6.5 GB` with desktop apps open).
   - **32 MB Chunked Releasable `MTLBuffer` Slab Arena + O(1) Flat Handle Table**: Replaced `CFDictionary` + ~2,400 individual expert `MTLBuffer`s with homogeneous 32 MB `MTLResourceHazardTrackingModeUntracked` chunks (`metal_arena_chunks()` exposed on `/health`). Upper-chunk-draining `pick_shrink_victim` immediately returns freed 32 MB chunks to macOS on `ExpertCache.resize_budget`.
   - **2-Wave Fused NVFP4 MoE + `NR=2` `Q6_K`/`Q4_K` + `safe_tanh` NaN Guard**: Fused `moe_nvfp4_gate_up_situ` + `moe_nvfp4_down_accum` (2 dispatches + 1 barrier vs 18 dispatches + 3 barriers on 44/48 logical visits), upgraded `Q6_K` (`79.1 GB/s`) & `Q4_K` to `NR=2`, and clamped `tanh` arguments in MSL (`safe_tanh`) to prevent Metal fast-math `tanh(|x| > 44.3) -> NaN`.
   - **Pinned Async Hit/Miss GPU+NVMe Overlap + Unified LFU-LRU Eviction**: Commits cached hit experts non-blockingly (`inkling_metal_moe_begin_async`) while `load_misses_pinned` streams misses concurrently via `F_NOCACHE` `pread_batch`, then accumulates misses (`add_to_out = 1`) on the same serial queue. Boosted raw `--no-spec` decode from `2.2 -> 3.7 tok/s` (+68%) at 2500 MB and `2.8 -> 4.5 tok/s` (+61%, `10.69 s` full `/usr/bin/time -l` wall-clock vs `75.2–144.9 s` `llama.cpp`) at 4000 MB (`peak = 6.35 GB`, `phys = 6.05 GB`, `pressure = 1`, `42` page faults, `-16 MB` swap delta, `host_oh = 0 ms/tok`, 100% greedy parity with `llama.cpp`).
   - **1.25 GB OS Breathing Margin in Auto-Guardian**: Keeps `pressure = 1` (zero macOS memory compression) with desktop apps open while still scaling cleanly to ~6.2 GB cache when apps are closed overnight.

---

## Optional Future Extensions

- Vision encoder (`inkling2_vision`) & multi-token prediction (`mtp_config`).
- Extreme 1-bit grid quants (`IQ1_S`, `IQ1_M`).
- Interactive multi-turn REPL (`inkling chat`).
