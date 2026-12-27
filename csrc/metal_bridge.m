#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_f32 = nil;
static id<MTLComputePipelineState> g_pso_f16 = nil;
static id<MTLComputePipelineState> g_pso_q8_0 = nil;
static id<MTLComputePipelineState> g_pso_q4_0 = nil;
static int g_init_state = 0; // 0 = uninit, 1 = ok, -1 = failed

// Persistent handle table for pinned & cached MoE expert MTLBuffers
static pthread_mutex_t g_buf_mu = PTHREAD_MUTEX_INITIALIZER;
static CFMutableDictionaryRef g_buf_table = NULL;
static uint64_t g_next_handle = 1;

// Reusable shared input/output buffers (grown on demand, never reallocated per token)
static id<MTLBuffer> g_x_buf = nil;
static size_t g_x_cap = 0;
static id<MTLBuffer> g_o_buf = nil;
static size_t g_o_cap = 0;

static NSString *const kInklingMsl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"kernel void gemv_f32(\n"
"    device const float *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint2 &dims [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    if (gid >= n_rows) return;\n"
"    device const float *row = W + (size_t)gid * (size_t)n_cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = 0; c < n_cols; ++c) {\n"
"        acc = fma(row[c], x[c], acc);\n"
"    }\n"
"    out[gid] = acc;\n"
"}\n"
"\n"
"kernel void gemv_f16(\n"
"    device const half *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint2 &dims [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    if (gid >= n_rows) return;\n"
"    device const half *row = W + (size_t)gid * (size_t)n_cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = 0; c < n_cols; ++c) {\n"
"        acc = fma(float(row[c]), x[c], acc);\n"
"    }\n"
"    out[gid] = acc;\n"
"}\n"
"\n"
"kernel void gemv_q8_0(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint2 &dims [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    if (gid >= n_rows) return;\n"
"    uint n_blocks = n_cols / 32;\n"
"    size_t row_bytes = (size_t)n_blocks * 34;\n"
"    device const uchar *row = W + (size_t)gid * row_bytes;\n"
"    float total = 0.0f;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 34;\n"
"        ushort dbits = (ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        float d = float(as_type<half>(dbits));\n"
"        uint xb = bi * 32;\n"
"        float bsum = 0.0f;\n"
"        for (uint i = 0; i < 32; ++i) {\n"
"            float q = float(as_type<char>(blk[2 + i]));\n"
"            bsum = fma(q, x[xb + i], bsum);\n"
"        }\n"
"        total = fma(bsum, d, total);\n"
"    }\n"
"    out[gid] = total;\n"
"}\n"
"\n"
"kernel void gemv_q4_0(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint2 &dims [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    if (gid >= n_rows) return;\n"
"    uint n_blocks = n_cols / 32;\n"
"    size_t row_bytes = (size_t)n_blocks * 18;\n"
"    device const uchar *row = W + (size_t)gid * row_bytes;\n"
"    float total = 0.0f;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 18;\n"
"        ushort dbits = (ushort(blk[0]) | (ushort(blk[1]) << 8));\n"
"        float d = float(as_type<half>(dbits));\n"
"        uint xb = bi * 32;\n"
"        float bsum = 0.0f;\n"
"        for (uint i = 0; i < 16; ++i) {\n"
"            uchar bv = blk[2 + i];\n"
"            float q0 = float(int(bv & 0x0F) - 8);\n"
"            float q1 = float(int(bv >> 4) - 8);\n"
"            bsum = fma(q0, x[xb + i], bsum);\n"
"            bsum = fma(q1, x[xb + i + 16], bsum);\n"
"        }\n"
"        total = fma(bsum, d, total);\n"
"    }\n"
"    out[gid] = total;\n"
"}\n";

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [g_device newComputePipelineStateWithFunction:fn error:&err];
}

static int32_t init_device(void) {
    if (g_init_state != 0) {
        return g_init_state == 1 ? 1 : 0;
    }
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            g_init_state = -1;
            return 0;
        }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            g_init_state = -1;
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kInklingMsl options:nil error:&err];
        if (!lib) {
            g_init_state = -1;
            return 0;
        }
        g_pso_f32 = make_pso(lib, @"gemv_f32");
        g_pso_f16 = make_pso(lib, @"gemv_f16");
        g_pso_q8_0 = make_pso(lib, @"gemv_q8_0");
        g_pso_q4_0 = make_pso(lib, @"gemv_q4_0");
        if (!g_pso_f32 || !g_pso_f16 || !g_pso_q8_0 || !g_pso_q4_0) {
            g_init_state = -1;
            return 0;
        }
        pthread_mutex_lock(&g_buf_mu);
        if (!g_buf_table) {
            g_buf_table = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
        }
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

uint64_t inkling_metal_register_buf(const uint8_t *data, size_t len) {
    if (!inkling_metal_init()) return 0;
    if (g_init_state != 1 || !data || len == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> buf = [g_device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        // Retain explicitly under ARC so the buffer stays alive in the C dictionary
        CFTypeRef retained = CFBridgingRetain(buf);
        pthread_mutex_lock(&g_buf_mu);
        uint64_t h = g_next_handle++;
        CFDictionarySetValue(g_buf_table, (const void *)(uintptr_t)h, retained);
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
            CFDictionaryRemoveValue(g_buf_table, key);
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
        case 8:  return g_pso_q8_0;
        default: return nil;
    }
}

static int32_t run_gemv_with_wbuf(
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows,
    uint32_t n_cols)
{
    size_t x_bytes = x_len * sizeof(float);
    size_t o_bytes = out_len * sizeof(float);

    if (x_bytes > g_x_cap) {
        g_x_buf = [g_device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        g_x_cap = g_x_buf ? x_bytes : 0;
    }
    if (o_bytes > g_o_cap) {
        g_o_buf = [g_device newBufferWithLength:o_bytes options:MTLResourceStorageModeShared];
        g_o_cap = g_o_buf ? o_bytes : 0;
    }
    if (!g_x_buf || !g_o_buf) return 0;

    memcpy([g_x_buf contents], x_ptr, (size_t)n_cols * sizeof(float));

    uint32_t dims[2] = { n_rows, n_cols };
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:w_buf offset:0 atIndex:0];
    [enc setBuffer:g_x_buf offset:0 atIndex:1];
    [enc setBuffer:g_o_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];

    NSUInteger tg_size = pso.maxTotalThreadsPerThreadgroup;
    if (tg_size > 256) tg_size = 256;
    if (tg_size > n_rows) tg_size = n_rows;
    [enc dispatchThreads:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return 0;

    memcpy(out_ptr, [g_o_buf contents], (size_t)n_rows * sizeof(float));
    return 1;
}

int32_t inkling_metal_gemv_buf(
    uint32_t ggml_ty,
    uint64_t w_handle,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows,
    uint32_t n_cols)
{
    if (g_init_state != 1 || w_handle == 0 || !x_ptr || !out_ptr || n_rows == 0 || n_cols == 0) return 0;
    if (x_len < n_cols || out_len < n_rows) return 0;

    id<MTLComputePipelineState> pso = pso_for_ty(ggml_ty);
    if (!pso) return 0;

    pthread_mutex_lock(&g_buf_mu);
    const void *val = g_buf_table ? CFDictionaryGetValue(g_buf_table, (const void *)(uintptr_t)w_handle) : NULL;
    id<MTLBuffer> w_buf = val ? (__bridge id<MTLBuffer>)val : nil;
    pthread_mutex_unlock(&g_buf_mu);
    if (!w_buf) return 0;

    @autoreleasepool {
        @synchronized (g_queue) {
            return run_gemv_with_wbuf(pso, w_buf, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
        }
    }
}

int32_t inkling_metal_gemv(
    uint32_t ggml_ty,
    const uint8_t *w_ptr, size_t w_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows,
    uint32_t n_cols)
{
    if (!inkling_metal_init()) return 0;
    if (g_init_state != 1) return 0;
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
