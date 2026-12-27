# Handover to Astra (Round 2 Audit & M3 Hardware Verification)

## Git Repository Restored
The `.git` repository has been restored directly in `/Users/newton/Desktop/Projects/inkling-blood` from `inkling-history.bundle` (and the temporary bundle removed):
- `1d1c2ee` — Neon's initial engine + Review 1 implementation
- `dc84737` — Astra's 12 follow-up fixes
- `HEAD` — This round's audit fixes, single-copy Metal memory, K-quant SIMD-group + batched Metal shaders, zero-alloc KV/pretokenizer hardening, and real Apple M3 hardware verification

Verified via `git fsck --full`.

---

## Audit of Astra's 12 Findings (`dc84737`)

All 12 concerns raised in `NEON_HANDOVER.md` were legitimate catches. Most fixes were solid, **but 4 serious issues remained or were introduced in `dc84737`** and are fixed in this commit:

| Area | What Astra got right | What was broken / left behind & how we fixed it |
|---|---|---|
| **Metal memory residency** | Caught that `newBufferWithBytes` duplicated host `Vec<u8>` weights (2× RAM) and updated counters. | **Only accounted for 2× waste instead of eliminating it**, doubling 12.75 GB of weights to 25.5 GB on a 16 GB M3 and breaking `--expert-cache-mb 0` on Metal (caused unexpected evictions because `streamed_expert_total_bytes` was 1× while `ExpertCache` charged 2×). **Fix:** Once a `QuantMatrix` or `ExpertSlab` registers into `MTLResourceStorageModeShared`, its redundant host `Vec<u8>` is cleared (`[]`), bringing unified memory back to **1×** (`resident_bytes` matches CPU, 0 evictions at full budget). |
| **Metal K-quants & GPU throughput** | Serialized Metal queue access (`dispatch_once`, `@synchronized(g_queue)`). | **Real `Inkling-2-Mini-UD-Q4_K_M` / `UD-Q3_K_XL` checkpoints use `Q4_K`/`Q3_K`/`Q5_K`/`Q6_K`, none of which existed on Metal** (95%+ of the model silently fell back to single-threaded CPU!). Existing kernels were 1-thread-per-row scalar loops with 1 `MTLCommandBuffer` per matvec. **Fix:** Added all 9 GGML types on Metal (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) using **32-lane `simd_sum` threadgroups (4 rows/TG)**, plus **`inkling_metal_gemv_batch`** packing 4–6 shared-input projections (`wq/wk/wv/rel/sink/gate`) into **one `MTLCommandBuffer`**. |
| **`csrc/pretokenizer.m` & `tokenizer.blood`** | Fixed UTF-8 special-token boundary slicing, added GPT-2 / o200k Unicode regex splitting, whole-piece lookup for `inkling2`, scalar-range UTF-8 lossy decode, and multi-occurrence BPE merges. | `pretokenizer.m` had no `nil` check on `initWithBytes` (would trap `assert start == text.len()` on invalid UTF-8) and allocated a temporary `NSString` substring per token inside the regex callback; `Tokenizer.encode` scanned `special_tokens` at every character position. **Fix:** Added nil/regex guards + graceful fallback, zero-allocation UTF-16→UTF-8 byte length calculation in C, and a 256-entry `special_first_byte` fast-path table in `Tokenizer`. |
| **KV tail allocations (`kv_cache.blood`)** | Sliced `read_head_window` to only the head's intersecting quantization blocks. | Tail blocks (`rem > 0`) still heap-allocated `let tmp: Vec<f32> = []` per token/key. **Fix:** Replaced with stack `[f32; 32]` arrays. |

---

## Real Apple M3 Hardware Verification (10-core M3 GPU, Metal 4, 16 GB Unified Memory)

Every remaining hardware check requested in `NEON_HANDOVER.md` was executed on real M3 hardware (not CPU fallback):

1. **Full Blood Gate**
   - `blood test --engine native`: **33/33 passed**, 0 failed, 0 skipped, 0 refused
   - `blood check`: `ok: check`
   - `blood lint`: `ok: 0 lint findings`
   - `blood build inkling.main -o ./inkling`: `ok: built inkling.main -> ./inkling`

2. **All 9 Metal GPU Kernels vs. CPU (`metal_tests.blood`)**
   - Verified `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` SIMD-group shaders against pure-Blood CPU reference.

3. **Real Multi-Thread Concurrency & Zero-Leak Failed Loads (`metal_tests.blood` + `selftest`)**
   - `inkling_metal_concurrent_selfcheck`: 4 OS pthreads running overlapping `inkling_metal_gemv_buf` calls with distinct matrices/inputs simultaneously → **`concurrent_4x=true`**.
   - `metal failed load returns live buffers to baseline`: 3 repeated mid-load failures after `output.weight` registered on Metal → **`live_bufs` delta = 0, `live_bytes` delta = 0**.
   - Single-copy unified memory verified: `m_mtl.output.data.len() == 0` after registration, `ec2.resident_bytes == ec1.resident_bytes`, `ec2.evictions == 0`.

4. **Benchmarks on Apple M3**
   - **Synthetic `inkling2_loop` E2E (`selftest`, `Q4_0` experts, `Q8_0` KV, 12 tokens):**
     - CPU: `prefill=3 tok in 0ms`, `gen=12 tok in 3ms (4000 tok/s)`
     - Metal (single-copy, batched SIMD): `prefill=3 tok in 53ms`, `gen=12 tok in 125ms (96 tok/s)` (up from `35 tok/s` before batching; identical output `inklingt18t18t18t18t18t18t52t52t52t23t23`, `concurrent_4x=true`, `live_bufs=0`).
   - **Production Inkling 2 Mini Matrix Shapes (`./inkling bench`, `2304`-dim):**

     | Op / Shape | Quant | CPU | Metal M3 GPU | Speedup |
     |---|---|---|---|---|
     | `attn_q` (`3072×2304`, 3.7 MB) | `Q4_K` | `7.03 ms` (`0.5 GB/s`) | `0.72 ms` (`5.4 GB/s`) | **9.8×** |
     | `moe_up` (`2304×2304`, 2.8 MB) | `Q4_K` | `5.22 ms` (`0.5 GB/s`) | `0.37 ms` (`8.0 GB/s`) | **14.1×** |
     | `moe_up` (`2304×2304`, 2.1 MB) | `Q3_K` | `5.47 ms` (`0.4 GB/s`) | `0.28 ms` (`8.0 GB/s`) | **19.5×** |
     | `moe_down` (`2304×1280`, 2.3 MB) | `Q6_K` | `2.82 ms` (`0.8 GB/s`) | `0.21 ms` (`11.0 GB/s`) | **13.4×** |
     | `moe_up` (`2304×2304`, 2.8 MB) | `Q4_0` | `1.79 ms` (`1.6 GB/s`) | `0.29 ms` (`10.0 GB/s`) | **6.2×** |
     | `moe_up` (`2304×2304`, 5.3 MB) | `Q8_0` | `3.31 ms` (`1.7 GB/s`) | `0.33 ms` (`16.9 GB/s`) | **10.0×** |

   - **16 GB M3 Budget (`./inkling budget --ram-gb 16 --ctx 32768 --kv q4 --backend metal`):**
     - Pinned weights: `0.83 GB` · MoE total: `12.75 GB` · Expert cache budget: `10.79 GB` (84% cached, ~108/128 experts/layer) · KV total: `333.0 MB` (vs `12.00 GB` naive 48L F32) · Scratch: `34.0 MB` · `Fits with streaming: true`.

---

## Remaining Work for Next Round
1. **Real Checkpoint Parity**: Download `Inkling-2-Mini-UD-Q4_K_M.gguf` or `Inkling-2-Mini-UD-Q3_K_XL.gguf` (`./inkling download --quant q3`), compare prompt token IDs and logits against upstream `llama.cpp`, and measure real end-to-end process RSS vs. `./inkling budget <model.gguf> --backend metal`.
2. **Next Metal Optimization (to push from ~10–17 GB/s toward M3's ~80 GB/s peak)**: Current `bench` submits one `MTLCommandBuffer` + `waitUntilCompleted` per GEMV (`~0.15ms` host-sync floor dominates 2–4 MB ops). Moving RMSNorm, SiTU, attention, and residual ops onto GPU or pipelining an entire layer inside a single command buffer will unlock another 4–6× throughput jump.
3. **Additional Unsloth IQ Quants**: Add `IQ4_XS` / `IQ3_XXS` if targeting Unsloth's smallest `UD-IQ*` files.
