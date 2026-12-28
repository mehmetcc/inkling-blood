#include "metal_internal.h"

int32_t inkling_metal_moe_prefill_batch(
    uint32_t gu_ty, uint32_t dn_ty,
    const uint64_t *gu_handles, size_t gu_len,
    const uint64_t *dn_handles, size_t dn_len,
    const uint32_t *tok_counts, size_t tc_len,
    const uint32_t *tok_offs, size_t to_len,
    const float *gu_scales, size_t gs_len,
    const float *x_packed, size_t x_len,
    float *out_packed, size_t o_len,
    uint32_t total_tok, uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta)
{
    if (g_init_state != 1 || !gu_handles || !dn_handles || !tok_counts || !tok_offs || !gu_scales || !x_packed || !out_packed) return 0;
    size_t n_exp = gu_len;
    if (n_exp == 0 || n_exp > 16 || total_tok == 0 || n_ff == 0 || d == 0) return 0;
    if (dn_len < n_exp || tc_len < n_exp || to_len < n_exp || gs_len < n_exp) return 0;
    if (x_len < (size_t)total_tok * d || o_len < (size_t)total_tok * d) return 0;

    id<MTLComputePipelineState> pso_gu = pso_for_ty(gu_ty);
    id<MTLComputePipelineState> pso_dn = pso_for_ty(dn_ty);
    if (!pso_gu || !pso_dn) return 0;

    @autoreleasepool {
        id<MTLBuffer> gu_bufs[16];
        id<MTLBuffer> dn_bufs[16];
        uint64_t gu_offs[16], dn_offs[16];
        for (size_t e = 0; e < n_exp; ++e) {
            if (!inkling_lookup_handle_slice(gu_handles[e], &gu_bufs[e], &gu_offs[e], NULL) ||
                !inkling_lookup_handle_slice(dn_handles[e], &dn_bufs[e], &dn_offs[e], NULL)) return 0;
        }
        @synchronized (g_queue) {
            size_t x_bytes = (size_t)total_tok * d * sizeof(float);
            size_t gu_bytes = (size_t)total_tok * (2 * n_ff) * sizeof(float);
            size_t act_bytes = (size_t)total_tok * n_ff * sizeof(float);
            if (!ensure_buf(&g_x_buf, &g_x_cap, x_bytes) ||
                !ensure_buf(&g_o_buf, &g_o_cap, x_bytes) ||
                !ensure_buf(&g_moe_gu_buf, &g_moe_gu_cap, gu_bytes) ||
                !ensure_buf(&g_moe_act_buf, &g_moe_act_cap, act_bytes)) return 0;

            memcpy([g_x_buf contents], x_packed, x_bytes);

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            for (size_t e = 0; e < n_exp; ++e) {
                uint32_t cnt = tok_counts[e];
                if (cnt == 0) continue;
                uint32_t off = tok_offs[e];
                encode_gemm_op(
                    enc, gu_ty, pso_gu, gu_bufs[e], (NSUInteger)gu_offs[e],
                    g_x_buf, (NSUInteger)((size_t)off * d * sizeof(float)),
                    g_moe_gu_buf, (NSUInteger)((size_t)off * (2 * n_ff) * sizeof(float)),
                    2 * n_ff, d, 0, 2 * n_ff, cnt);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (size_t e = 0; e < n_exp; ++e) {
                uint32_t cnt = tok_counts[e];
                if (cnt == 0) continue;
                uint32_t off = tok_offs[e];
                uint32_t total_act = cnt * n_ff;
                SituConstParams sp = { n_ff, cnt, situ_beta, situ_linear_beta, gu_scales[e], 0, 0, 0 };
                NSUInteger tg = g_pso_situ_const.maxTotalThreadsPerThreadgroup;
                if (tg > 256) tg = 256;
                if (tg > total_act) tg = total_act;
                if (tg == 0) tg = 1;
                [enc setComputePipelineState:g_pso_situ_const];
                [enc setBuffer:g_moe_gu_buf offset:(NSUInteger)((size_t)off * (2 * n_ff) * sizeof(float)) atIndex:0];
                [enc setBuffer:g_moe_act_buf offset:(NSUInteger)((size_t)off * n_ff * sizeof(float)) atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(total_act, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (size_t e = 0; e < n_exp; ++e) {
                uint32_t cnt = tok_counts[e];
                if (cnt == 0) continue;
                uint32_t off = tok_offs[e];
                encode_gemm_op(
                    enc, dn_ty, pso_dn, dn_bufs[e], (NSUInteger)dn_offs[e],
                    g_moe_act_buf, (NSUInteger)((size_t)off * n_ff * sizeof(float)),
                    g_o_buf, (NSUInteger)((size_t)off * d * sizeof(float)),
                    d, n_ff, 0, d, cnt);
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            record_cmd_gpu_time(cmd, 1);

            memcpy(out_packed, [g_o_buf contents], x_bytes);
            return 1;
        }
    }
}

/// Concurrent multi-input batch GEMV: runs up to 8 GEMVs with independent input slices in ONE cmdbuf.

static id<MTLCommandBuffer> encode_moe_cmd_locked(
    uint32_t gu_ty, uint32_t dn_ty,
    id<MTLBuffer> __strong *gu_bufs, const uint64_t *gu_offs,
    id<MTLBuffer> __strong *dn_bufs, const uint64_t *dn_offs,
    const float *gu_scales, const float *weights,
    size_t k, uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta,
    uint32_t add_to_out)
{
    if (!ensure_buf(&g_o_buf, &g_o_cap, (size_t)d * sizeof(float)) ||
        !ensure_buf(&g_moe_act_buf, &g_moe_act_cap, k * (size_t)n_ff * sizeof(float))) return nil;

    // Fast path: 2-wave fused NVFP4 MoE (2 dispatches + 1 barrier, zero g_moe_gu/dn traffic!)
    if (gu_ty == 40 && dn_ty == 40 && k <= 8) {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // Wave 1: fused gate_up + SiTU across all `k` experts in ONE dispatch!
        MoeNvfp4GateUpParams gp;
        gp.n_ff = n_ff; gp.d = d; gp.k = (uint32_t)k; gp.pad0 = 0;
        gp.beta = situ_beta; gp.linear_beta = situ_linear_beta;
        for (size_t i = 0; i < 8; ++i) gp.gu_scales[i] = (i < k) ? gu_scales[i] : 1.0f;
        [enc setComputePipelineState:g_pso_nvfp4_gate_up_situ];
        for (size_t i = 0; i < 8; ++i) {
            size_t idx = (i < k) ? i : 0;
            [enc setBuffer:gu_bufs[idx] offset:(NSUInteger)gu_offs[idx] atIndex:i];
        }
        [enc setBuffer:g_x_buf offset:0 atIndex:8];
        [enc setBuffer:g_moe_act_buf offset:0 atIndex:9];
        [enc setBytes:&gp length:sizeof(gp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_ff + 3) / 4, (NSUInteger)k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Wave 2: fused down + weighted_accum across all `k` experts in ONE dispatch!
        // (Serial encoder inserts implicit barrier on g_moe_act_buf only.)
        MoeNvfp4DownParams dp;
        dp.d = d; dp.n_ff = n_ff; dp.k = (uint32_t)k; dp.add_to_out = add_to_out;
        for (size_t i = 0; i < 8; ++i) dp.weights[i] = (i < k) ? weights[i] : 0.0f;
        [enc setComputePipelineState:g_pso_nvfp4_down_accum];
        for (size_t i = 0; i < 8; ++i) {
            size_t idx = (i < k) ? i : 0;
            [enc setBuffer:dn_bufs[idx] offset:(NSUInteger)dn_offs[idx] atIndex:i];
        }
        [enc setBuffer:g_moe_act_buf offset:0 atIndex:8];
        [enc setBuffer:g_o_buf offset:0 atIndex:9];
        [enc setBytes:&dp length:sizeof(dp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)d + 7) / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        return cmd;
    }

    // Generic 4-wave path for non-NVFP4 MoE layers (Q5_K, Q4_K, IQ4_XS, Q5_0, IQ4_NL, etc.)
    id<MTLComputePipelineState> pso_gu = pso_for_ty(gu_ty);
    id<MTLComputePipelineState> pso_dn = pso_for_ty(dn_ty);
    if (!pso_gu || !pso_dn) return nil;
    if (!ensure_buf(&g_moe_gu_buf, &g_moe_gu_cap, k * (size_t)(2 * n_ff) * sizeof(float)) ||
        !ensure_buf(&g_moe_dn_buf, &g_moe_dn_cap, k * (size_t)d * sizeof(float))) return nil;

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    for (size_t i = 0; i < k; ++i) {
        encode_gemm_op(enc, gu_ty, pso_gu, gu_bufs[i], (NSUInteger)gu_offs[i],
                       g_x_buf, 0, g_moe_gu_buf, 0, 2 * n_ff, d, (uint32_t)(i * 2 * n_ff), 2 * n_ff, 1);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t total_act = (uint32_t)(k * n_ff);
    SituParams sp;
    sp.n_ff = n_ff; sp.k = (uint32_t)k; sp.beta = situ_beta; sp.linear_beta = situ_linear_beta;
    for (size_t i = 0; i < 16; ++i) sp.gu_scales[i] = (i < k) ? gu_scales[i] : 1.0f;
    NSUInteger situ_tg = g_pso_situ.maxTotalThreadsPerThreadgroup;
    if (situ_tg > 256) situ_tg = 256;
    if (situ_tg > total_act) situ_tg = total_act;
    if (situ_tg == 0) situ_tg = 1;
    [enc setComputePipelineState:g_pso_situ];
    [enc setBuffer:g_moe_gu_buf offset:0 atIndex:0];
    [enc setBuffer:g_moe_act_buf offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(total_act, 1, 1) threadsPerThreadgroup:MTLSizeMake(situ_tg, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (size_t i = 0; i < k; ++i) {
        encode_gemm_op(enc, dn_ty, pso_dn, dn_bufs[i], (NSUInteger)dn_offs[i],
                       g_moe_act_buf, (NSUInteger)(i * (size_t)n_ff * sizeof(float)),
                       g_moe_dn_buf, 0, d, n_ff, (uint32_t)(i * d), d, 1);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    AccumParams ap;
    ap.d = d; ap.k = (uint32_t)k; ap.add_to_out = add_to_out; ap.pad1 = 0;
    for (size_t i = 0; i < 16; ++i) ap.weights[i] = (i < k) ? weights[i] : 0.0f;
    NSUInteger acc_tg = g_pso_accum.maxTotalThreadsPerThreadgroup;
    if (acc_tg > 256) acc_tg = 256;
    if (acc_tg > d) acc_tg = d;
    if (acc_tg == 0) acc_tg = 1;
    [enc setComputePipelineState:g_pso_accum];
    [enc setBuffer:g_moe_dn_buf offset:0 atIndex:0];
    [enc setBuffer:g_o_buf offset:0 atIndex:1];
    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(d, 1, 1) threadsPerThreadgroup:MTLSizeMake(acc_tg, 1, 1)];

    [enc endEncoding];
    return cmd;
}

/// Synchronous fused GPU MoE layer (all `k` experts in ONE command buffer).
int32_t inkling_metal_moe_layer(
    uint32_t gu_ty, uint32_t dn_ty,
    const uint64_t *gu_handles, size_t gu_len,
    const uint64_t *dn_handles, size_t dn_len,
    const float *gu_scales, size_t gs_len,
    const float *weights, size_t w_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta)
{
    if (g_init_state != 1 || !gu_handles || !dn_handles || !gu_scales || !weights || !x_ptr || !out_ptr) return 0;
    size_t k = gu_len;
    if (k == 0 || k > 16 || n_ff == 0 || d == 0 || dn_len < k || gs_len < k || w_len < k || x_len < d || out_len < d) return 0;

    @autoreleasepool {
        id<MTLBuffer> gu_bufs[16];
        id<MTLBuffer> dn_bufs[16];
        uint64_t gu_offs[16], dn_offs[16];
        for (size_t i = 0; i < k; ++i) {
            if (!inkling_lookup_handle_slice(gu_handles[i], &gu_bufs[i], &gu_offs[i], NULL) ||
                !inkling_lookup_handle_slice(dn_handles[i], &dn_bufs[i], &dn_offs[i], NULL)) return 0;
        }
        @synchronized (g_queue) {
            if (!ensure_buf(&g_x_buf, &g_x_cap, (size_t)d * sizeof(float))) return 0;
            memcpy([g_x_buf contents], x_ptr, (size_t)d * sizeof(float));
            id<MTLCommandBuffer> cmd = encode_moe_cmd_locked(
                gu_ty, dn_ty, gu_bufs, gu_offs, dn_bufs, dn_offs,
                gu_scales, weights, k, n_ff, d, situ_beta, situ_linear_beta, 0);
            if (!cmd) return 0;
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            record_cmd_gpu_time(cmd, 1);
            memcpy(out_ptr, [g_o_buf contents], (size_t)d * sizeof(float));
            return 1;
        }
    }
}

/// Async Phase 1 for Split Hit/Miss GPU+NVMe Overlap:
/// Uploads `x_ptr` and commits the HIT experts non-blockingly (`add_to_out = 0`),
/// returning immediately so CPU/NVMe can `pread` the MISS experts in parallel!
int32_t inkling_metal_moe_begin_async(
    uint32_t gu_ty, uint32_t dn_ty,
    const uint64_t *gu_handles, size_t gu_len,
    const uint64_t *dn_handles, size_t dn_len,
    const float *gu_scales, size_t gs_len,
    const float *weights, size_t w_len,
    const float *x_ptr, size_t x_len,
    uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta)
{
    if (g_init_state != 1 || !gu_handles || !dn_handles || !gu_scales || !weights || !x_ptr) return 0;
    size_t k = gu_len;
    if (k == 0 || k > 16 || n_ff == 0 || d == 0 || dn_len < k || gs_len < k || w_len < k || x_len < d) return 0;

    @autoreleasepool {
        id<MTLBuffer> gu_bufs[16];
        id<MTLBuffer> dn_bufs[16];
        uint64_t gu_offs[16], dn_offs[16];
        for (size_t i = 0; i < k; ++i) {
            if (!inkling_lookup_handle_slice(gu_handles[i], &gu_bufs[i], &gu_offs[i], NULL) ||
                !inkling_lookup_handle_slice(dn_handles[i], &dn_bufs[i], &dn_offs[i], NULL)) return 0;
        }
        @synchronized (g_queue) {
            if (g_pending_moe_cmd) {
                [g_pending_moe_cmd waitUntilCompleted];
                g_pending_moe_cmd = nil;
            }
            if (!ensure_buf(&g_x_buf, &g_x_cap, (size_t)d * sizeof(float))) return 0;
            memcpy([g_x_buf contents], x_ptr, (size_t)d * sizeof(float));
            id<MTLCommandBuffer> cmd = encode_moe_cmd_locked(
                gu_ty, dn_ty, gu_bufs, gu_offs, dn_bufs, dn_offs,
                gu_scales, weights, k, n_ff, d, situ_beta, situ_linear_beta, 0);
            if (!cmd) return 0;
            [cmd commit];
            g_pending_moe_cmd = cmd;
            return 1;
        }
    }
}

/// Async Phase 2 for Split Hit/Miss GPU+NVMe Overlap:
/// After CPU finishes `pread`ing the MISS experts, queues them onto the SAME serial
/// MTLCommandQueue with `add_to_out = 1` (guaranteed by Metal to execute after Phase 1
/// completes with zero race on `g_moe_act_buf` or `g_o_buf`!), waits once, and copies `out_ptr`.
int32_t inkling_metal_moe_finish(
    uint32_t gu_ty, uint32_t dn_ty,
    const uint64_t *gu_handles, size_t gu_len,
    const uint64_t *dn_handles, size_t dn_len,
    const float *gu_scales, size_t gs_len,
    const float *weights, size_t w_len,
    float *out_ptr, size_t out_len,
    uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta)
{
    if (g_init_state != 1 || !out_ptr || out_len < d) return 0;
    size_t k = gu_len;
    @autoreleasepool {
        id<MTLBuffer> gu_bufs[16];
        id<MTLBuffer> dn_bufs[16];
        uint64_t gu_offs[16], dn_offs[16];
        if (k > 0) {
            if (k > 16 || !gu_handles || !dn_handles || !gu_scales || !weights ||
                dn_len < k || gs_len < k || w_len < k) return 0;
            for (size_t i = 0; i < k; ++i) {
                if (!inkling_lookup_handle_slice(gu_handles[i], &gu_bufs[i], &gu_offs[i], NULL) ||
                    !inkling_lookup_handle_slice(dn_handles[i], &dn_bufs[i], &dn_offs[i], NULL)) return 0;
            }
        }
        @synchronized (g_queue) {
            id<MTLCommandBuffer> cmd1 = g_pending_moe_cmd;
            g_pending_moe_cmd = nil;
            if (!cmd1) return 0;
            if (k == 0) {
                [cmd1 waitUntilCompleted];
                if (cmd1.status != MTLCommandBufferStatusCompleted) return 0;
                record_cmd_gpu_time(cmd1, 1);
                memcpy(out_ptr, [g_o_buf contents], (size_t)d * sizeof(float));
                return 1;
            }
            id<MTLCommandBuffer> cmd2 = encode_moe_cmd_locked(
                gu_ty, dn_ty, gu_bufs, gu_offs, dn_bufs, dn_offs,
                gu_scales, weights, k, n_ff, d, situ_beta, situ_linear_beta, 1);
            if (!cmd2) {
                [cmd1 waitUntilCompleted];
                return 0;
            }
            [cmd2 commit];
            [cmd2 waitUntilCompleted];
            if (cmd1.status != MTLCommandBufferStatusCompleted || cmd2.status != MTLCommandBufferStatusCompleted) return 0;
            record_cmd_gpu_time(cmd1, 1);
            record_cmd_gpu_time(cmd2, 1);
            memcpy(out_ptr, [g_o_buf contents], (size_t)d * sizeof(float));
            return 1;
        }
    }
}

