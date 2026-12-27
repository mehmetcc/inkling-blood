# Architecture Audit & Optimization Plan

Status snapshot: **ALL 4 PHASES COMPLETE & HARDWARE-VERIFIED ON APPLE M3 16 GB** (`39/39` native tests passing, `blood check` & `blood lint` clean with 0 findings, 100% token-for-token parity with `llama.cpp` on real 14.65 GB `Inkling-2-Mini-UD-IQ4_XS.gguf`, and **4.8–17.3× faster decode / 6.5–12.5× faster wall-clock / 2× lower peak RAM** than `llama.cpp`).

---

## Completed Milestones

1. **Clean Blood Folder Architecture (`cli/`, `format/`, `quant/`, `engine/`, `gpu/`, `tests/`, `csrc/`)** — DONE.
2. **14 GGML Quant Formats (CPU + 128B-Coalesced Metal GPU)** — DONE.
   - Full coverage of `UD-Q4_K_M` (15.47 GB), `UD-IQ4_XS` (14.65 GB), `NVFP4` (16.42 GB), and `IQ4_NL` (16.42 GB), including NVFP4 per-expert `.scale` tensors, 1D SWA `attn_res_query`, `exp_probs_b.bias`, and per-layer `INT32`/`UINT32` metadata arrays.
   - `lm_head` (`Q6_K`, 362 MB) hits **`72.4 GB/s`** (`5.24 ms/op`); fused `moe_layer` (`NVFP4`, top-8, 37.9 MB) hits **`56.4 GB/s`** (`0.70 ms/layer`).
3. **Dual-Accelerator Pipeline (Metal GPU + Apple AMX) & Zero-Copy `F_NOCACHE` Slab Pool** — DONE.
   - Concurrent multi-x 6–8 matrix attention batch (`inkling_metal_gemv_batch_mx`), 4-wave fused GPU MoE (`inkling_metal_moe_layer`), and 16-expert grouped batched GPU prefill (`inkling_metal_moe_prefill_batch`).
   - Apple AMX (`cblas_sgemv`) / `vDSP` / `vecLib` kernels (`csrc/ops_accel.m`) for `loop_control`, MoE router, `attn_res_mix`, `rel_pos_attn`, `rms_norm`, and unrolled causal short convs.
   - Zero-copy parallel `F_NOCACHE` `pread` directly into recycled unified-memory `MTLBuffer`s with LFU-LRU loop-core priority, plus streamed `token_embd.weight` (`-492 MB` pinned RAM).
   - Live-RAM System Health Guardian (`HOST_VM_INFO64` + `recommendedMaxWorkingSetSize`), live UTF-8 token streaming, official Inkling 2 `--chat` template, and `--profile` telemetry.
4. **Real 14.65 GB Checkpoint Parity & Head-to-Head vs. `llama.cpp` (Apple M3 16 GB)** — DONE.
   - **100% token-for-token identical greedy output** vs. upstream `llama.cpp` (`--kv f16`, `"The capital of France is"` -> 32 tokens).
   - **Load**: `0.79–0.84 s` vs. `22.3–25.9 s` (**27–31× faster**).
   - **Prefill**: `3.0–5.3 tok/s` vs. `0.53–0.69 tok/s` (**4.4–7.7× faster**).
   - **Decode**: `3.5–5.7 tok/s` vs. `0.33–0.73 tok/s` (**4.8–17.3× faster**).
   - **Peak physical footprint**: `7.09–8.57 GB` (zero/minimal swap: `-64 MB` auto-guardian delta) vs. `16.07 GB` (`+4.56 GB` swap) on tuned `llama.cpp`.

---

## Optional Future Extensions

- Vision encoder (`inkling2_vision`) & multi-token prediction (`mtp_config`).
- Ultra-low-bit grid quants (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) for `UD-IQ3_XXS` (10.86 GB).
- Interactive multi-turn REPL (`inkling chat`) & KV cache session persistence.
