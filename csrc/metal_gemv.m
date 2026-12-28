#include "metal_internal.h"
#include "kernels_legacy_msl.h"
#include "kernels_kquants_msl.h"
#include "kernels_moe_msl.h"
#include "iq_grids_msl.h"

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLComputePipelineState> g_pso_f32 = nil;
id<MTLComputePipelineState> g_pso_f16 = nil;
id<MTLComputePipelineState> g_pso_bf16 = nil;
id<MTLComputePipelineState> g_pso_q4_0 = nil;
id<MTLComputePipelineState> g_pso_q5_0 = nil;
id<MTLComputePipelineState> g_pso_q8_0 = nil;
id<MTLComputePipelineState> g_pso_q2_k = nil;
id<MTLComputePipelineState> g_pso_q3_k = nil;
id<MTLComputePipelineState> g_pso_q4_k = nil;
id<MTLComputePipelineState> g_pso_q5_k = nil;
id<MTLComputePipelineState> g_pso_q6_k = nil;
id<MTLComputePipelineState> g_pso_iq2_xxs = nil;
id<MTLComputePipelineState> g_pso_iq2_xs = nil;
id<MTLComputePipelineState> g_pso_iq3_xxs = nil;
id<MTLComputePipelineState> g_pso_iq4_nl = nil;
id<MTLComputePipelineState> g_pso_iq3_s = nil;
id<MTLComputePipelineState> g_pso_iq2_s = nil;
id<MTLComputePipelineState> g_pso_iq4_xs = nil;
id<MTLComputePipelineState> g_pso_nvfp4 = nil;
id<MTLComputePipelineState> g_pso_situ = nil;
id<MTLComputePipelineState> g_pso_situ_const = nil;
id<MTLComputePipelineState> g_pso_accum = nil;
id<MTLComputePipelineState> g_pso_nvfp4_gate_up_situ = nil;
id<MTLComputePipelineState> g_pso_nvfp4_down_accum = nil;
int g_init_state = 0;
uint64_t g_moe_gpu_hw_ns = 0;
uint64_t g_all_gpu_hw_ns = 0;

// Reusable shared scratch buffers (grown on demand, protected by @synchronized(g_queue))
id<MTLBuffer> g_x_buf = nil;
size_t g_x_cap = 0;
id<MTLBuffer> g_o_buf = nil;
size_t g_o_cap = 0;
id<MTLBuffer> g_moe_gu_buf = nil;
size_t g_moe_gu_cap = 0;
id<MTLBuffer> g_moe_act_buf = nil;
size_t g_moe_act_cap = 0;
id<MTLBuffer> g_moe_dn_buf = nil;
size_t g_moe_dn_cap = 0;
id<MTLCommandBuffer> g_pending_moe_cmd = nil;

void inkling_metal_reset_prof(void) {
    g_moe_gpu_hw_ns = 0;
    g_all_gpu_hw_ns = 0;
}

uint64_t inkling_metal_moe_gpu_hw_ns(void) { return g_moe_gpu_hw_ns; }
uint64_t inkling_metal_all_gpu_hw_ns(void) { return g_all_gpu_hw_ns; }

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [g_device newComputePipelineStateWithFunction:fn error:&err];
}

static int32_t init_device(void) {
    if (g_init_state != 0) return g_init_state == 1 ? 1 : 0;
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) { g_init_state = -1; return 0; }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) { g_init_state = -1; return 0; }
        NSError *err = nil;
        NSString *fullMsl = [[[kInklingLegacyMsl stringByAppendingString:kInklingKquantsMsl]
            stringByAppendingString:kInklingMoeMsl]
            stringByAppendingString:kInklingIqGridsMsl];
        id<MTLLibrary> lib = [g_device newLibraryWithSource:fullMsl options:nil error:&err];
        if (!lib) { g_init_state = -1; return 0; }
        g_pso_f32    = make_pso(lib, @"gemv_f32");
        g_pso_f16    = make_pso(lib, @"gemv_f16");
        g_pso_bf16   = make_pso(lib, @"gemv_bf16");
        g_pso_q4_0   = make_pso(lib, @"gemv_q4_0");
        g_pso_q5_0   = make_pso(lib, @"gemv_q5_0");
        g_pso_q8_0   = make_pso(lib, @"gemv_q8_0");
        g_pso_q2_k   = make_pso(lib, @"gemv_q2_k");
        g_pso_q3_k   = make_pso(lib, @"gemv_q3_k");
        g_pso_q4_k   = make_pso(lib, @"gemv_q4_k");
        g_pso_q5_k   = make_pso(lib, @"gemv_q5_k");
        g_pso_q6_k   = make_pso(lib, @"gemv_q6_k");
        g_pso_iq2_xxs = make_pso(lib, @"gemv_iq2_xxs");
        g_pso_iq2_xs  = make_pso(lib, @"gemv_iq2_xs");
        g_pso_iq3_xxs = make_pso(lib, @"gemv_iq3_xxs");
        g_pso_iq4_nl = make_pso(lib, @"gemv_iq4_nl");
        g_pso_iq3_s   = make_pso(lib, @"gemv_iq3_s");
        g_pso_iq2_s   = make_pso(lib, @"gemv_iq2_s");
        g_pso_iq4_xs = make_pso(lib, @"gemv_iq4_xs");
        g_pso_nvfp4  = make_pso(lib, @"gemv_nvfp4");
        g_pso_situ   = make_pso(lib, @"situ_activate");
        g_pso_situ_const = make_pso(lib, @"situ_activate_const");
        g_pso_accum  = make_pso(lib, @"moe_weighted_accum");
        g_pso_nvfp4_gate_up_situ = make_pso(lib, @"moe_nvfp4_gate_up_situ");
        g_pso_nvfp4_down_accum   = make_pso(lib, @"moe_nvfp4_down_accum");
        if (!g_pso_f32 || !g_pso_f16 || !g_pso_bf16 || !g_pso_q4_0 || !g_pso_q5_0 ||
            !g_pso_q8_0 || !g_pso_q2_k || !g_pso_q3_k || !g_pso_q4_k || !g_pso_q5_k ||
            !g_pso_q6_k || !g_pso_iq2_xxs || !g_pso_iq2_xs || !g_pso_iq3_xxs ||
            !g_pso_iq4_nl || !g_pso_iq3_s || !g_pso_iq2_s || !g_pso_iq4_xs || !g_pso_nvfp4 ||
            !g_pso_situ || !g_pso_situ_const || !g_pso_accum ||
            !g_pso_nvfp4_gate_up_situ || !g_pso_nvfp4_down_accum) {
            g_init_state = -1;
            return 0;
        }
        g_init_state = 1;
        return 1;
    }
}

int32_t inkling_metal_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{ init_device(); });
    return g_init_state == 1;
}

uint64_t inkling_metal_recommended_max_bytes(void) {
    if (!inkling_metal_init() || !g_device) return 0;
    return (uint64_t)[g_device recommendedMaxWorkingSetSize];
}


static int32_t run_gemv_with_wbuf(
    uint32_t ggml_ty,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    NSUInteger w_off,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows,
    uint32_t n_cols)
{
    if (!ensure_buf(&g_x_buf, &g_x_cap, x_len * sizeof(float)) ||
        !ensure_buf(&g_o_buf, &g_o_cap, out_len * sizeof(float))) return 0;
    memcpy([g_x_buf contents], x_ptr, (size_t)n_cols * sizeof(float));

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    encode_gemm_op(enc, ggml_ty, pso, w_buf, w_off, g_x_buf, 0, g_o_buf, 0, n_rows, n_cols, 0, n_rows, 1);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
    record_cmd_gpu_time(cmd, 0);

    memcpy(out_ptr, [g_o_buf contents], (size_t)n_rows * sizeof(float));
    return 1;
}

int32_t inkling_metal_gemv_buf(
    uint32_t ggml_ty, uint64_t w_handle,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows, uint32_t n_cols)
{
    if (g_init_state != 1 || w_handle == 0 || !x_ptr || !out_ptr || n_rows == 0 || n_cols == 0) return 0;
    if (x_len < n_cols || out_len < n_rows) return 0;
    id<MTLComputePipelineState> pso = pso_for_ty(ggml_ty);
    if (!pso) return 0;
    @autoreleasepool {
        id<MTLBuffer> w_buf = nil;
        uint64_t w_off = 0;
        if (!inkling_lookup_handle_slice(w_handle, &w_buf, &w_off, NULL)) return 0;
        @synchronized (g_queue) {
            return run_gemv_with_wbuf(ggml_ty, pso, w_buf, (NSUInteger)w_off, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
        }
    }
}

int32_t inkling_metal_gemm_buf(
    uint32_t ggml_ty, uint64_t w_handle,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows, uint32_t n_cols, uint32_t n_tokens)
{
    if (g_init_state != 1 || w_handle == 0 || !x_ptr || !out_ptr || n_rows == 0 || n_cols == 0 || n_tokens == 0) return 0;
    if (x_len < (size_t)n_tokens * n_cols || out_len < (size_t)n_tokens * n_rows) return 0;
    id<MTLComputePipelineState> pso = pso_for_ty(ggml_ty);
    if (!pso) return 0;
    @autoreleasepool {
        id<MTLBuffer> w_buf = nil;
        uint64_t w_off = 0;
        if (!inkling_lookup_handle_slice(w_handle, &w_buf, &w_off, NULL)) return 0;
        @synchronized (g_queue) {
            size_t x_bytes = (size_t)n_tokens * n_cols * sizeof(float);
            size_t o_bytes = (size_t)n_tokens * n_rows * sizeof(float);
            if (!ensure_buf(&g_x_buf, &g_x_cap, x_bytes) ||
                !ensure_buf(&g_o_buf, &g_o_cap, o_bytes)) return 0;
            memcpy([g_x_buf contents], x_ptr, x_bytes);
            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_gemm_op(enc, ggml_ty, pso, w_buf, (NSUInteger)w_off, g_x_buf, 0, g_o_buf, 0, n_rows, n_cols, 0, n_rows, n_tokens);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            record_cmd_gpu_time(cmd, 0);
            memcpy(out_ptr, [g_o_buf contents], o_bytes);
            return 1;
        }
    }
}

/// Fused batched MoE prefill: runs up to 16 active experts (`gate_up -> situ -> down`)
/// for variable token counts `tok_counts[e]` in ONE concurrent MTLCommandBuffer!

int32_t inkling_metal_gemv_batch_mx(
    const uint32_t *tys, size_t tys_len,
    const uint64_t *handles, size_t handles_len,
    const uint32_t *rows, size_t rows_len,
    const uint32_t *offs, size_t offs_len,
    const uint32_t *x_offs, size_t xoffs_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_cols, uint32_t total_out)
{
    if (g_init_state != 1 || !tys || !handles || !rows || !offs || !x_offs || !x_ptr || !out_ptr) return 0;
    size_t n_ops = tys_len;
    if (n_ops == 0 || n_ops > 8 || handles_len < n_ops || rows_len < n_ops || offs_len < n_ops || xoffs_len < n_ops) return 0;
    if (out_len < total_out) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> psos[8];
        id<MTLBuffer> bufs[8];
        uint64_t w_offs[8];
        size_t max_x_end = 0;
        for (size_t i = 0; i < n_ops; ++i) {
            psos[i] = pso_for_ty(tys[i]);
            size_t xend = (size_t)x_offs[i] + (size_t)n_cols;
            if (xend > max_x_end) max_x_end = xend;
            if (!psos[i] || !inkling_lookup_handle_slice(handles[i], &bufs[i], &w_offs[i], NULL) ||
                rows[i] == 0 || xend > x_len || (size_t)offs[i] + (size_t)rows[i] > out_len) return 0;
        }
        @synchronized (g_queue) {
            if (!ensure_buf(&g_x_buf, &g_x_cap, max_x_end * sizeof(float)) ||
                !ensure_buf(&g_o_buf, &g_o_cap, (size_t)total_out * sizeof(float))) return 0;
            memcpy([g_x_buf contents], x_ptr, max_x_end * sizeof(float));

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (size_t i = 0; i < n_ops; ++i) {
                encode_gemm_op(
                    enc, tys[i], psos[i], bufs[i], (NSUInteger)w_offs[i],
                    g_x_buf, (NSUInteger)((size_t)x_offs[i] * sizeof(float)),
                    g_o_buf, 0, rows[i], n_cols, offs[i], rows[i], 1);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            record_cmd_gpu_time(cmd, 0);

            memcpy(out_ptr, [g_o_buf contents], (size_t)total_out * sizeof(float));
            return 1;
        }
    }
}

int32_t inkling_metal_gemv_batch(
    const uint32_t *tys, size_t tys_len,
    const uint64_t *handles, size_t handles_len,
    const uint32_t *rows, size_t rows_len,
    const uint32_t *offs, size_t offs_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_cols, uint32_t total_out)
{
    uint32_t x_offs[6] = { 0, 0, 0, 0, 0, 0 };
    if (tys_len > 6) return 0;
    return inkling_metal_gemv_batch_mx(
        tys, tys_len, handles, handles_len, rows, rows_len, offs, offs_len,
        x_offs, tys_len, x_ptr, x_len, out_ptr, out_len, n_cols, total_out);
}

/// Core MoE command encoder (called synchronously or asynchronously on g_queue).
/// Uses the fused 2-wave NVFP4 kernels (2 dispatches + 1 barrier!) when `gu_ty == 40 && dn_ty == 40 && k <= 8`,
/// and falls back to the generic 4-wave encoder for other quant types (Q5_K/Q4_K/IQ4_XS/etc.).

int32_t inkling_metal_gemv(
    uint32_t ggml_ty,
    const uint8_t *w_ptr, size_t w_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows, uint32_t n_cols)
{
    if (!inkling_metal_init() || g_init_state != 1) return 0;
    if (!w_ptr || !x_ptr || !out_ptr || n_rows == 0 || n_cols == 0) return 0;
    if (x_len < n_cols || out_len < n_rows) return 0;
    id<MTLComputePipelineState> pso = pso_for_ty(ggml_ty);
    if (!pso) return 0;
    @autoreleasepool {
        id<MTLBuffer> w_buf = [g_device newBufferWithBytes:w_ptr length:w_len options:MTLResourceStorageModeShared];
        if (!w_buf) return 0;
        @synchronized (g_queue) {
            return run_gemv_with_wbuf(ggml_ty, pso, w_buf, 0, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
        }
    }
}

// ---------------- Hardware multi-thread concurrency verification ----------------

typedef struct {
    uint64_t handle;
    uint32_t n_rows;
    uint32_t n_cols;
    const float *x;
    const float *expected;
    int32_t ok;
} ConcurrentJob;

static void *concurrent_worker(void *arg) {
    ConcurrentJob *job = (ConcurrentJob *)arg;
    float *out = (float *)calloc(job->n_rows, sizeof(float));
    if (!out) { job->ok = 0; return NULL; }
    job->ok = 1;
    for (int iter = 0; iter < 8; ++iter) {
        if (!inkling_metal_gemv_buf(0, job->handle, job->x, job->n_cols, out, job->n_rows, job->n_rows, job->n_cols)) {
            job->ok = 0; break;
        }
        for (uint32_t r = 0; r < job->n_rows; ++r) {
            if (fabsf(out[r] - job->expected[r]) > 1e-3f) { job->ok = 0; break; }
        }
        if (!job->ok) break;
    }
    free(out);
    return NULL;
}

int32_t inkling_metal_concurrent_selfcheck(void) {
    if (!inkling_metal_init()) return 0;
    const uint32_t n_rows = 32, n_cols = 128;
    float *ws[4], *xs[4], *refs[4];
    uint64_t hs[4];
    ConcurrentJob jobs[4];
    pthread_t tids[4];

    for (int t = 0; t < 4; ++t) {
        ws[t] = (float *)malloc(n_rows * n_cols * sizeof(float));
        xs[t] = (float *)malloc(n_cols * sizeof(float));
        refs[t] = (float *)malloc(n_rows * sizeof(float));
        for (uint32_t c = 0; c < n_cols; ++c) xs[t][c] = sinf((float)(c * (t + 1) + t) * 0.13f);
        for (uint32_t r = 0; r < n_rows; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < n_cols; ++c) {
                float w = cosf((float)(r * 31 + c * 7 + t * 19) * 0.07f);
                ws[t][r * n_cols + c] = w;
                acc = fmaf(w, xs[t][c], acc);
            }
            refs[t][r] = acc;
        }
        hs[t] = inkling_metal_register_buf((const uint8_t *)ws[t], n_rows * n_cols * sizeof(float));
        jobs[t] = (ConcurrentJob){ hs[t], n_rows, n_cols, xs[t], refs[t], 0 };
    }
    for (int t = 0; t < 4; ++t) pthread_create(&tids[t], NULL, concurrent_worker, &jobs[t]);
    int32_t all_ok = 1;
    for (int t = 0; t < 4; ++t) {
        pthread_join(tids[t], NULL);
        if (!jobs[t].ok) all_ok = 0;
        inkling_metal_release_buf(hs[t]);
        free(ws[t]); free(xs[t]); free(refs[t]);
    }
    return all_ok;
}
