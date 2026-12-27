#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "kernels_msl.h"

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_f32 = nil;
static id<MTLComputePipelineState> g_pso_f16 = nil;
static id<MTLComputePipelineState> g_pso_bf16 = nil;
static id<MTLComputePipelineState> g_pso_q4_0 = nil;
static id<MTLComputePipelineState> g_pso_q5_0 = nil;
static id<MTLComputePipelineState> g_pso_q8_0 = nil;
static id<MTLComputePipelineState> g_pso_q2_k = nil;
static id<MTLComputePipelineState> g_pso_q3_k = nil;
static id<MTLComputePipelineState> g_pso_q4_k = nil;
static id<MTLComputePipelineState> g_pso_q5_k = nil;
static id<MTLComputePipelineState> g_pso_q6_k = nil;
static id<MTLComputePipelineState> g_pso_iq4_nl = nil;
static id<MTLComputePipelineState> g_pso_iq4_xs = nil;
static id<MTLComputePipelineState> g_pso_nvfp4 = nil;
static id<MTLComputePipelineState> g_pso_situ = nil;
static id<MTLComputePipelineState> g_pso_accum = nil;
static int g_init_state = 0;

// Persistent handle table for single-copy unified-memory MTLBuffers
static pthread_mutex_t g_buf_mu = PTHREAD_MUTEX_INITIALIZER;
static CFMutableDictionaryRef g_buf_table = NULL;
static uint64_t g_next_handle = 1;
static uint64_t g_live_count = 0;
static uint64_t g_live_bytes = 0;

// Reusable shared scratch buffers (grown on demand, protected by @synchronized(g_queue))
static id<MTLBuffer> g_x_buf = nil;
static size_t g_x_cap = 0;
static id<MTLBuffer> g_o_buf = nil;
static size_t g_o_cap = 0;
static id<MTLBuffer> g_moe_gu_buf = nil;
static size_t g_moe_gu_cap = 0;
static id<MTLBuffer> g_moe_act_buf = nil;
static size_t g_moe_act_cap = 0;
static id<MTLBuffer> g_moe_dn_buf = nil;
static size_t g_moe_dn_cap = 0;

typedef struct { uint32_t n_ff; uint32_t k; float beta; float linear_beta; } SituParams;
typedef struct { uint32_t d; uint32_t k; uint32_t pad0; uint32_t pad1; float weights[16]; } AccumParams;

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
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kInklingMsl options:nil error:&err];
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
        g_pso_iq4_nl = make_pso(lib, @"gemv_iq4_nl");
        g_pso_iq4_xs = make_pso(lib, @"gemv_iq4_xs");
        g_pso_nvfp4  = make_pso(lib, @"gemv_nvfp4");
        g_pso_situ   = make_pso(lib, @"situ_activate");
        g_pso_accum  = make_pso(lib, @"moe_weighted_accum");
        if (!g_pso_f32 || !g_pso_f16 || !g_pso_bf16 || !g_pso_q4_0 || !g_pso_q5_0 ||
            !g_pso_q8_0 || !g_pso_q2_k || !g_pso_q3_k || !g_pso_q4_k || !g_pso_q5_k ||
            !g_pso_q6_k || !g_pso_iq4_nl || !g_pso_iq4_xs || !g_pso_nvfp4 ||
            !g_pso_situ || !g_pso_accum) {
            g_init_state = -1;
            return 0;
        }
        pthread_mutex_lock(&g_buf_mu);
        if (!g_buf_table) g_buf_table = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
        pthread_mutex_unlock(&g_buf_mu);
        g_init_state = 1;
        return 1;
    }
}

int32_t inkling_metal_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{ init_device(); });
    return g_init_state == 1;
}

uint64_t inkling_metal_live_count(void) {
    pthread_mutex_lock(&g_buf_mu);
    uint64_t c = g_live_count;
    pthread_mutex_unlock(&g_buf_mu);
    return c;
}

uint64_t inkling_metal_live_bytes(void) {
    pthread_mutex_lock(&g_buf_mu);
    uint64_t b = g_live_bytes;
    pthread_mutex_unlock(&g_buf_mu);
    return b;
}

uint64_t inkling_metal_register_buf(const uint8_t *data, size_t len) {
    if (!inkling_metal_init()) return 0;
    if (g_init_state != 1 || !data || len == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> buf = [g_device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        CFTypeRef retained = CFBridgingRetain(buf);
        pthread_mutex_lock(&g_buf_mu);
        uint64_t h = g_next_handle++;
        CFDictionarySetValue(g_buf_table, (const void *)(uintptr_t)h, retained);
        g_live_count += 1;
        g_live_bytes += (uint64_t)len;
        pthread_mutex_unlock(&g_buf_mu);
        return h;
    }
}

void inkling_metal_release_buf(uint64_t handle) {
    if (handle == 0) return;
    pthread_mutex_lock(&g_buf_mu);
    if (g_buf_table) {
        const void *key = (const void *)(uintptr_t)handle;
        const void *val = CFDictionaryGetValue(g_buf_table, key);
        if (val) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)val;
            uint64_t blen = (uint64_t)[buf length];
            CFDictionaryRemoveValue(g_buf_table, key);
            if (g_live_count > 0) g_live_count -= 1;
            if (g_live_bytes >= blen) g_live_bytes -= blen; else g_live_bytes = 0;
            pthread_mutex_unlock(&g_buf_mu);
            CFRelease(val);
            return;
        }
    }
    pthread_mutex_unlock(&g_buf_mu);
}

static id<MTLComputePipelineState> pso_for_ty(uint32_t ggml_ty) {
    switch (ggml_ty) {
        case 0:  return g_pso_f32;
        case 1:  return g_pso_f16;
        case 2:  return g_pso_q4_0;
        case 6:  return g_pso_q5_0;
        case 8:  return g_pso_q8_0;
        case 10: return g_pso_q2_k;
        case 11: return g_pso_q3_k;
        case 12: return g_pso_q4_k;
        case 13: return g_pso_q5_k;
        case 14: return g_pso_q6_k;
        case 20: return g_pso_iq4_nl;
        case 23: return g_pso_iq4_xs;
        case 30: return g_pso_bf16;
        case 40: return g_pso_nvfp4;
        default: return nil;
    }
}

static int ensure_buf(id<MTLBuffer> __strong *slot, size_t *cap, size_t need) {
    if (need > *cap) {
        *slot = [g_device newBufferWithLength:need options:MTLResourceStorageModeShared];
        *cap = *slot ? need : 0;
    }
    return (*slot != nil);
}

static void encode_gemv_op_xoff(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> x_buf,
    NSUInteger x_byte_off,
    id<MTLBuffer> o_buf,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t out_off)
{
    uint32_t dims[4] = { n_rows, n_cols, out_off, 0 };
    [enc setComputePipelineState:pso];
    [enc setBuffer:w_buf offset:0 atIndex:0];
    [enc setBuffer:x_buf offset:x_byte_off atIndex:1];
    [enc setBuffer:o_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    NSUInteger n_tgs = ((NSUInteger)n_rows + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_gemv_op(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> o_buf,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t out_off)
{
    encode_gemv_op_xoff(enc, pso, w_buf, x_buf, 0, o_buf, n_rows, n_cols, out_off);
}

static id<MTLBuffer> lookup_handle_retained(uint64_t handle) {
    pthread_mutex_lock(&g_buf_mu);
    const void *val = g_buf_table ? CFDictionaryGetValue(g_buf_table, (const void *)(uintptr_t)handle) : NULL;
    id<MTLBuffer> buf = val ? (__bridge id<MTLBuffer>)val : nil;
    pthread_mutex_unlock(&g_buf_mu);
    return buf;
}

static int32_t run_gemv_with_wbuf(
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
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
    encode_gemv_op(enc, pso, w_buf, g_x_buf, g_o_buf, n_rows, n_cols, 0);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return 0;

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
        id<MTLBuffer> w_buf = lookup_handle_retained(w_handle);
        if (!w_buf) return 0;
        @synchronized (g_queue) {
            return run_gemv_with_wbuf(pso, w_buf, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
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
    if (g_init_state != 1 || !tys || !handles || !rows || !offs || !x_ptr || !out_ptr) return 0;
    size_t n_ops = tys_len;
    if (n_ops == 0 || n_ops > 6 || handles_len < n_ops || rows_len < n_ops || offs_len < n_ops) return 0;
    if (x_len < n_cols || out_len < total_out) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> psos[6];
        id<MTLBuffer> bufs[6];
        for (size_t i = 0; i < n_ops; ++i) {
            psos[i] = pso_for_ty(tys[i]);
            bufs[i] = lookup_handle_retained(handles[i]);
            if (!psos[i] || !bufs[i] || rows[i] == 0 || (size_t)offs[i] + (size_t)rows[i] > out_len) return 0;
        }
        @synchronized (g_queue) {
            if (!ensure_buf(&g_x_buf, &g_x_cap, x_len * sizeof(float)) ||
                !ensure_buf(&g_o_buf, &g_o_cap, (size_t)total_out * sizeof(float))) return 0;
            memcpy([g_x_buf contents], x_ptr, (size_t)n_cols * sizeof(float));

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (size_t i = 0; i < n_ops; ++i) {
                encode_gemv_op(enc, psos[i], bufs[i], g_x_buf, g_o_buf, rows[i], n_cols, offs[i]);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;

            memcpy(out_ptr, [g_o_buf contents], (size_t)total_out * sizeof(float));
            return 1;
        }
    }
}

/// Fused GPU MoE pipeline: encodes ALL `k` active experts
/// (`gate_up` -> `situ_activate` -> `down` -> `moe_weighted_accum`)
/// inside ONE MTLCommandBuffer with ONE single GPU wait!
int32_t inkling_metal_moe_layer(
    uint32_t gu_ty, uint32_t dn_ty,
    const uint64_t *gu_handles, size_t gu_len,
    const uint64_t *dn_handles, size_t dn_len,
    const float *weights, size_t w_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_ff, uint32_t d,
    float situ_beta, float situ_linear_beta)
{
    if (g_init_state != 1 || !gu_handles || !dn_handles || !weights || !x_ptr || !out_ptr) return 0;
    size_t k = gu_len;
    if (k == 0 || k > 16 || n_ff == 0 || d == 0 || dn_len < k || w_len < k || x_len < d || out_len < d) return 0;

    id<MTLComputePipelineState> pso_gu = pso_for_ty(gu_ty);
    id<MTLComputePipelineState> pso_dn = pso_for_ty(dn_ty);
    if (!pso_gu || !pso_dn) return 0;

    @autoreleasepool {
        id<MTLBuffer> gu_bufs[16];
        id<MTLBuffer> dn_bufs[16];
        for (size_t i = 0; i < k; ++i) {
            gu_bufs[i] = lookup_handle_retained(gu_handles[i]);
            dn_bufs[i] = lookup_handle_retained(dn_handles[i]);
            if (!gu_bufs[i] || !dn_bufs[i]) return 0;
        }
        @synchronized (g_queue) {
            if (!ensure_buf(&g_x_buf, &g_x_cap, (size_t)d * sizeof(float)) ||
                !ensure_buf(&g_o_buf, &g_o_cap, (size_t)d * sizeof(float)) ||
                !ensure_buf(&g_moe_gu_buf, &g_moe_gu_cap, k * (size_t)(2 * n_ff) * sizeof(float)) ||
                !ensure_buf(&g_moe_act_buf, &g_moe_act_cap, k * (size_t)n_ff * sizeof(float)) ||
                !ensure_buf(&g_moe_dn_buf, &g_moe_dn_cap, k * (size_t)d * sizeof(float))) return 0;

            memcpy([g_x_buf contents], x_ptr, (size_t)d * sizeof(float));

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // Wave 1: all `k` gate_up GEMVs execute concurrently across GPU cores
            for (size_t i = 0; i < k; ++i) {
                encode_gemv_op(enc, pso_gu, gu_bufs[i], g_x_buf, g_moe_gu_buf, 2 * n_ff, d, (uint32_t)(i * 2 * n_ff));
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 2: one fused SiTU dispatch over all `k * n_ff` activations
            uint32_t total_act = (uint32_t)(k * n_ff);
            SituParams sp = { n_ff, (uint32_t)k, situ_beta, situ_linear_beta };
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

            // Wave 3: all `k` down GEMVs execute concurrently across GPU cores
            for (size_t i = 0; i < k; ++i) {
                encode_gemv_op_xoff(
                    enc, pso_dn, dn_bufs[i],
                    g_moe_act_buf, (NSUInteger)(i * (size_t)n_ff * sizeof(float)),
                    g_moe_dn_buf, d, n_ff, (uint32_t)(i * d));
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 4: one fused weighted accumulation across all `k` experts
            AccumParams ap;
            ap.d = d;
            ap.k = (uint32_t)k;
            ap.pad0 = 0;
            ap.pad1 = 0;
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
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;

            memcpy(out_ptr, [g_o_buf contents], (size_t)d * sizeof(float));
            return 1;
        }
    }
}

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
            return run_gemv_with_wbuf(pso, w_buf, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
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
    }
    for (int t = 0; t < 4; ++t) {
        inkling_metal_release_buf(hs[t]);
        free(ws[t]); free(xs[t]); free(refs[t]);
    }
    return all_ok;
}
