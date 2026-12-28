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

## Git Commit Attribution
- Every commit authored or assisted by an AI coding agent should attribute the agent cleanly using `Co-authored-by:` (and `Signed-off-by:` when appropriate) with the agent's **official GitHub noreply identity** (or verified vendor account) so commits link to the right profile in GitHub's commit history and Contributors tab.
- Never guess an unverified email or generic domain (which can accidentally link to an unrelated personal GitHub account); verify the target GitHub account/noreply address if unsure.
