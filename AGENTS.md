# AGENTS.md

This is a Blood (`v0.0.20`) package (`package.blood` + `.blood` files + macOS Objective-C/Metal FFI under `csrc/`).

## Blood commands
- `blood guide` / `blood guide std` / `blood guide style` / `blood guide ffi` for language rules and stdlib signatures.
- `blood map --outline [FILE]` and `blood show SYM` to inspect definitions without reading whole files.
- Inner loop: `blood test --engine native` (required for `MetalHost` and `TokenizerHost` FFI tests).
- Finish gate: `blood check && blood lint && blood test --engine native && blood build inkling.main -o ./inkling`.

## Hardware & Memory Safety Constraints (Apple M3 16 GB Target)
- **Single-copy unified memory only:** Never keep duplicate host `Vec<u8>` weight copies once a matrix/expert slab is registered in `MTLResourceStorageModeShared`. Every weight must occupy `1×` memory, not `2×`, and all Metal buffer handles must be released on eviction, failed loads (`errdefer`), idle daemon unload (`inkling serve --idle-timeout`), and teardown (`metal_live_count()` / `metal_live_bytes()` delta = 0).
- **Zero OS swap by design:** MoE expert streaming uses `F_NOCACHE` parallel `pread` directly into recycled unified-memory `MTLBuffer`s (read-only, negligible SSD wear, zero OS page-cache bloat). The default `--expert-cache-mb 0` (auto) System Health Guardian caps residency under `min(HOST_VM_INFO64 reclaimable - 1.5 GB, 78% * recommendedMaxWorkingSetSize)` so macOS stays responsive without swap thrashing.
- **Avoid per-token heap allocations:** Reuse `ScratchBuffers` and thread-local AMX buffers in hot loops (`engine/forward.blood`, `engine/kv_cache.blood`, `csrc/ops_accel.m`, `csrc/pretokenizer.m`).
- **Keep `PLAN.md` current:** See `PLAN.md` for verified real-checkpoint parity, `inkling serve` daemon benchmarks, and Apple M3 16 GB numbers vs. `llama.cpp`.
