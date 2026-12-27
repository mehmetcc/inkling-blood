# AGENTS.md

This is a Blood (`v0.0.20`) package (`package.blood` + `.blood` files + macOS Objective-C/Metal FFI under `csrc/`).

## Blood commands
- `blood guide` / `blood guide std` / `blood guide style` / `blood guide ffi` for language rules and stdlib signatures.
- `blood map --outline [FILE]` and `blood show SYM` to inspect definitions without reading whole files.
- Inner loop: `blood test --engine native` (required for `MetalHost` and `TokenizerHost` FFI tests).
- Finish gate: `blood check && blood lint && blood test --engine native && blood build inkling.main -o ./inkling`.

## Hardware & Memory Safety Constraints (Apple M3 16 GB Target)
- **Single-copy unified memory only:** Never keep duplicate host `Vec<u8>` weight copies once a matrix/expert slab is registered in `MTLResourceStorageModeShared`. Every weight must occupy `1×` memory, not `2×`, and all Metal buffer handles must be released on eviction, failed loads (`errdefer`), and model teardown (`metal_live_count()` / `metal_live_bytes()` delta = 0).
- **Zero OS swap by design:** MoE expert streaming is strictly **read-only** (negligible SSD NAND wear), whereas exceeding ~10–11 GB wired/resident memory triggers macOS swap **writes** (high SSD wear + stutter). Always keep `ExpertCache` strictly bounded by `max_bytes`, enforce `min_slab_bytes`, and keep default recommendations conservative (`--expert-cache-mb 8500 --kv q4 --ctx 16384` for 16 GB Macs with apps open).
- **Avoid per-token heap allocations:** Reuse `ScratchBuffers` and stack arrays in hot loops (`engine/forward.blood`, `engine/kv_cache.blood`, `csrc/pretokenizer.m`).
- **Keep `PLAN.md` current:** See `PLAN.md` for the completed folder layout, 14 GGML quant formats, fused GPU MoE pipeline, and remaining parity/optional roadmap items.
