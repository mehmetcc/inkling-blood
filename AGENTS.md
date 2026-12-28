# AGENTS.md

This is a Blood (`v0.0.20`) package (`package.blood` + `.blood` files + macOS Objective-C/Metal FFI under `csrc/`).

## Blood commands
- `blood guide` / `blood guide std` / `blood guide style` / `blood guide ffi` for language rules and stdlib signatures.
- `blood map --outline [FILE]` and `blood show SYM` to inspect definitions without reading whole files.
- Inner loop: `blood test --engine native` (required for `MetalHost` and `TokenizerHost` FFI tests).
- Finish gate: `blood check && blood lint && blood test --engine native && blood build inkling.main -o ./inkling`.

## Hardware & Memory Safety Constraints (Apple M3 16 GB Target)
- **Single-copy unified memory only:** Never keep duplicate host `Vec<u8>` weight copies once a matrix/expert slab is registered in `MTLResourceStorageModeShared`. MoE expert slabs live in 32 MB homogeneous releasable `MTLBuffer` arena chunks (`MTLResourceHazardTrackingModeUntracked`) indexed by an O(1) flat handle table. Every weight must occupy `1×` memory, not `2×`, and all Metal handles/chunks must be released on eviction, elastic shrink (`ExpertCache.resize_budget` draining upper chunks first), failed loads (`errdefer`), idle daemon unload (`inkling serve --idle-timeout` + `metal_trim_scratch()`), and teardown (`metal_live_count()` / `metal_live_bytes()` / `metal_arena_chunks()` delta = 0).
- **Zero OS swap by design:** MoE expert streaming uses `F_NOCACHE` parallel `pread` directly into pinned unified-memory arena slots (overlapping GPU execution of cached hits via `metal_moe_begin_async` / `metal_moe_finish`; read-only, negligible SSD wear, zero OS page-cache bloat). The elastic `--expert-cache-mb 0` (auto) System Health Guardian reserves a `1.25 GB` OS breathing margin out of `HOST_VM_INFO64` reclaimable RAM, caps residency strictly under `65% * recommendedMaxWorkingSetSize`, and shrinks dynamically on `kern.memorystatus_vm_pressure_level >= 2` (yellow/red) so macOS stays responsive without swap thrashing.
- **Avoid per-token heap allocations:** Reuse `ScratchBuffers`, `SpecScratch`, and thread-local AMX/NEON buffers in hot loops (`engine/forward.blood`, `engine/prefill.blood`, `engine/kv_cache.blood`, `csrc/ops_accel.m`, `csrc/pretokenizer.m`).
- **Keep `PLAN.md` current:** See `PLAN.md` for verified real-checkpoint parity, 19-format Metal kernels, `inkling serve` daemon benchmarks, and Apple M3 16 GB numbers vs. `llama.cpp`.

## Codebase Quick Index (Jump Straight Here — Avoid Broad Greps)
- **CLI & Daemon**: `main.blood` (CLI dispatch), `cli/guardian.blood` (`compute_guardian_cache_bytes_live`), `cli/commands.blood` (`cmd_inspect`, `run_inference_with_opts`), `cli/bench.blood` (`cmd_bench`, `cmd_selftest`), `cli/serve_protocol.blood` (`parse_http_request`, `parse_shrink_target_mb`, `parse_chat_completion_req`, `build_health_json`), `cli/serve.blood` (`cmd_serve`, `handle_chat_completions`, `/admin/shrink`, `/admin/unload`), `cli/download.blood`.
- **Decode & Prefill**: `engine/scratch.blood` (`ScratchBuffers`, `select_top_k_experts_into`), `engine/forward_attn.blood` (`run_layer_attn`), `engine/forward_moe.blood` (`run_layer_moe` + async Hit/Miss), `engine/forward.blood` (`run_layer`, `forward_token_opt`), `engine/prefill_layer.blood` (`PrefillScratch`, `run_layer_batch`), `engine/prefill.blood` (`forward_prefill_batch_at`, `forward_verify_batch`), `engine/speculative.blood` (`draft_ngram_tokens`).
- **Caches, Weights & Tokenizer**: `engine/expert_cache.blood` (`ExpertCache`, `pick_victim`, `pick_shrink_victim`, `resize_budget`, `load_misses_pinned`), `engine/kv_cache.blood` (`KvCache`, NEON unpack), `engine/prefix_cache.blood` (`PrefixCache`, `KvRollbackPoint`), `engine/weights.blood` (`load_inkling_model`), `engine/ops.blood` (math ops), `engine/tokenizer.blood` (BPE), `engine/chat_template.blood` (`format_chat_split`, `normalize_effort`), `engine/sampler.blood`.
- **GGUF & CPU Quants**: `format/gguf_reader.blood`, `format/gguf_writer.blood`, `quant/{types,legacy,kquants,iq_grids,dispatch}.blood`.
- **Apple Silicon Metal & AMX (`csrc/` + `gpu/metal.blood`)**: `csrc/metal_internal.h` (shared state & inline encoders), `csrc/metal_arena.m` (32 MB slab arena, handle table, `F_NOCACHE` `pread_batch`), `csrc/metal_gemv.m` (init, PSOs, GEMV/GEMM/batch, selfcheck), `csrc/metal_moe.m` (2-wave NVFP4, async Hit/Miss, prefill MoE), `csrc/kernels_{legacy,kquants,moe}_msl.h` & `csrc/iq_grids_msl.h` (MSL shaders), `csrc/ops_accel.m` (AMX/NEON/VM pressure), `csrc/http_server.m`, `csrc/pretokenizer.m`.
- **Tests & Overnight Skill**: `tests/{core,cache,model,tokenizer,metal_kernels,metal_moe,metal_e2e}_tests.blood` (`blood test --engine native`), `tests/test_overnight_queue.py` (`python3 -B`), `.agents/skills/inkling-worker/{SKILL.md,scripts/ask_inkling.py,scripts/run_queue.py}`.

## Git Commit Attribution
- Every commit authored or assisted by an AI coding agent should attribute the agent cleanly using `Co-authored-by:` (and `Signed-off-by:` when appropriate) with the agent's **official GitHub noreply identity** (or verified vendor account) so commits link to the right profile in GitHub's commit history and Contributors tab.
- Never guess an unverified email or generic domain (which can accidentally link to an unrelated personal GitHub account); verify the target GitHub account/noreply address if unsure.
