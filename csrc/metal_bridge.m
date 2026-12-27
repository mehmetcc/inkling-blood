#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_f32 = nil;
static id<MTLComputePipelineState> g_pso_f16 = nil;
static id<MTLComputePipelineState> g_pso_bf16 = nil;
static id<MTLComputePipelineState> g_pso_q4_0 = nil;
static id<MTLComputePipelineState> g_pso_q8_0 = nil;
static id<MTLComputePipelineState> g_pso_q3_k = nil;
static id<MTLComputePipelineState> g_pso_q4_k = nil;
static id<MTLComputePipelineState> g_pso_q5_k = nil;
static id<MTLComputePipelineState> g_pso_q6_k = nil;
static int g_init_state = 0; // 0 = uninit, 1 = ok, -1 = failed

// Persistent handle table for single-copy unified-memory MTLBuffers
static pthread_mutex_t g_buf_mu = PTHREAD_MUTEX_INITIALIZER;
static CFMutableDictionaryRef g_buf_table = NULL;
static uint64_t g_next_handle = 1;
static uint64_t g_live_count = 0;
static uint64_t g_live_bytes = 0;

// Reusable shared input/output buffers (grown on demand, protected by @synchronized(g_queue))
static id<MTLBuffer> g_x_buf = nil;
static size_t g_x_cap = 0;
static id<MTLBuffer> g_o_buf = nil;
static size_t g_o_cap = 0;

// 1 simdgroup (32 lanes) cooperatively reduces each output row via simd_sum.
// Threadgroup size = 128 (4 rows/threadgroup) for coalesced unified-memory reads.
static NSString *const kInklingMsl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"inline float load_f16_le(device const uchar *p) {\n"
"    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);\n"
"    return float(as_type<half>(bits));\n"
"}\n"
"\n"
"inline float load_bf16_le(device const uchar *p) {\n"
"    uint bits = (uint(p[0]) | (uint(p[1]) << 8)) << 16;\n"
"    return as_type<float>(bits);\n"
"}\n"
"\n"
"inline void q4k_scale_min(uint j, device const uchar *scales, thread uchar &sc, thread uchar &mn) {\n"
"    if (j < 4) {\n"
"        sc = scales[j] & 63;\n"
"        mn = scales[j + 4] & 63;\n"
"    } else {\n"
"        sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);\n"
"        mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);\n"
"    }\n"
"}\n"
"\n"
"kernel void gemv_f32(\n"
"    device const float *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    device const float *row = W + (size_t)row_idx * (size_t)n_cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < n_cols; c += 32) {\n"
"        acc = fma(row[c], x[c], acc);\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0) out[out_off + row_idx] = acc;\n"
"}\n"
"\n"
"kernel void gemv_f16(\n"
"    device const half *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    device const half *row = W + (size_t)row_idx * (size_t)n_cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < n_cols; c += 32) {\n"
"        acc = fma(float(row[c]), x[c], acc);\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0) out[out_off + row_idx] = acc;\n"
"}\n"
"\n"
"kernel void gemv_bf16(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_cols * 2;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < n_cols; c += 32) {\n"
"        acc = fma(load_bf16_le(row + c * 2), x[c], acc);\n"
"    }\n"
"    acc = simd_sum(acc);\n"
"    if (lane == 0) out[out_off + row_idx] = acc;\n"
"}\n"
"\n"
"kernel void gemv_q8_0(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 32;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 34;\n"
"    float total = 0.0f;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 34;\n"
"        float d = load_f16_le(blk);\n"
"        float q = float(as_type<char>(blk[2 + lane]));\n"
"        total = fma(q * d, x[bi * 32 + lane], total);\n"
"    }\n"
"    total = simd_sum(total);\n"
"    if (lane == 0) out[out_off + row_idx] = total;\n"
"}\n"
"\n"
"kernel void gemv_q4_0(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 32;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 18;\n"
"    float total = 0.0f;\n"
"    uint half_lane = lane & 15;\n"
"    bool is_hi = (lane >= 16);\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 18;\n"
"        float d = load_f16_le(blk);\n"
"        uchar bv = blk[2 + half_lane];\n"
"        int qi = is_hi ? (int(bv >> 4) - 8) : (int(bv & 0x0F) - 8);\n"
"        total = fma(float(qi) * d, x[bi * 32 + lane], total);\n"
"    }\n"
"    total = simd_sum(total);\n"
"    if (lane == 0) out[out_off + row_idx] = total;\n"
"}\n"
"\n"
"kernel void gemv_q4_k(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 256;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 144;\n"
"    float sum = 0.0f;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 144;\n"
"        float d = load_f16_le(blk);\n"
"        float dmin = load_f16_le(blk + 2);\n"
"        device const uchar *scales = blk + 4;\n"
"        device const uchar *qs_base = blk + 16;\n"
"        uint xb_base = bi * 256;\n"
"        for (uint g = 0; g < 4; ++g) {\n"
"            uchar sc1, m1, sc2, m2;\n"
"            q4k_scale_min(g * 2, scales, sc1, m1);\n"
"            q4k_scale_min(g * 2 + 1, scales, sc2, m2);\n"
"            float d1 = d * float(sc1);\n"
"            float min1 = dmin * float(m1);\n"
"            float d2 = d * float(sc2);\n"
"            float min2 = dmin * float(m2);\n"
"            uchar q = qs_base[g * 32 + lane];\n"
"            uint xb = xb_base + g * 64;\n"
"            sum = fma(d1 * float(q & 0x0F) - min1, x[xb + lane], sum);\n"
"            sum = fma(d2 * float(q >> 4) - min2, x[xb + 32 + lane], sum);\n"
"        }\n"
"    }\n"
"    sum = simd_sum(sum);\n"
"    if (lane == 0) out[out_off + row_idx] = sum;\n"
"}\n"
"\n"
"kernel void gemv_q5_k(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 256;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 176;\n"
"    float sum = 0.0f;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 176;\n"
"        float d = load_f16_le(blk);\n"
"        float dmin = load_f16_le(blk + 2);\n"
"        device const uchar *scales = blk + 4;\n"
"        uchar h = blk[16 + lane];\n"
"        device const uchar *qs_base = blk + 48;\n"
"        uint xb_base = bi * 256;\n"
"        uchar u1 = 1, u2 = 2;\n"
"        for (uint g = 0; g < 4; ++g) {\n"
"            uchar sc1, m1, sc2, m2;\n"
"            q4k_scale_min(g * 2, scales, sc1, m1);\n"
"            q4k_scale_min(g * 2 + 1, scales, sc2, m2);\n"
"            float d1 = d * float(sc1);\n"
"            float min1 = dmin * float(m1);\n"
"            float d2 = d * float(sc2);\n"
"            float min2 = dmin * float(m2);\n"
"            uchar q = qs_base[g * 32 + lane];\n"
"            uchar hi0 = (h & u1) ? 16 : 0;\n"
"            uchar hi1 = (h & u2) ? 16 : 0;\n"
"            uint xb = xb_base + g * 64;\n"
"            sum = fma(d1 * float((q & 0x0F) + hi0) - min1, x[xb + lane], sum);\n"
"            sum = fma(d2 * float((q >> 4) + hi1) - min2, x[xb + 32 + lane], sum);\n"
"            u1 <<= 2;\n"
"            u2 <<= 2;\n"
"        }\n"
"    }\n"
"    sum = simd_sum(sum);\n"
"    if (lane == 0) out[out_off + row_idx] = sum;\n"
"}\n"
"\n"
"kernel void gemv_q3_k(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 256;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 110;\n"
"    float sum = 0.0f;\n"
"    uint hi_half = lane >= 16 ? 1 : 0;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 110;\n"
"        uchar hm = blk[lane];\n"
"        device const uchar *qs = blk + 32;\n"
"        device const uchar *sc = blk + 96;\n"
"        float d_all = load_f16_le(blk + 108);\n"
"        int sc_arr[16];\n"
"        for (uint j = 0; j < 4; ++j) {\n"
"            uchar b0 = sc[j], b1 = sc[j + 4], b2 = sc[j + 8];\n"
"            sc_arr[j]      = int((uint(b0 & 0x0F)) | (uint(b2 & 0x03) << 4)) - 32;\n"
"            sc_arr[j + 4]  = int((uint(b1 & 0x0F)) | (uint((b2 >> 2) & 0x03) << 4)) - 32;\n"
"            sc_arr[j + 8]  = int((uint(b0 >> 4))   | (uint((b2 >> 4) & 0x03) << 4)) - 32;\n"
"            sc_arr[j + 12] = int((uint(b1 >> 4))   | (uint((b2 >> 6) & 0x03) << 4)) - 32;\n"
"        }\n"
"        uint x_base = bi * 256;\n"
"        uchar m = 1;\n"
"        for (uint n = 0; n < 2; ++n) {\n"
"            uchar qbyte = qs[n * 32 + lane];\n"
"            uint xb = x_base + n * 128;\n"
"            for (uint s = 0; s < 4; ++s) {\n"
"                uint isc = n * 8 + s * 2 + hi_half;\n"
"                float dl = d_all * float(sc_arr[isc]);\n"
"                int qv = int((qbyte >> (s * 2)) & 3);\n"
"                int hv = (hm & m) ? 0 : 4;\n"
"                sum = fma(dl * float(qv - hv), x[xb + s * 32 + lane], sum);\n"
"                m <<= 1;\n"
"            }\n"
"        }\n"
"    }\n"
"    sum = simd_sum(sum);\n"
"    if (lane == 0) out[out_off + row_idx] = sum;\n"
"}\n"
"\n"
"kernel void gemv_q6_k(\n"
"    device const uchar *W [[buffer(0)]],\n"
"    device const float *x [[buffer(1)]],\n"
"    device float *out [[buffer(2)]],\n"
"    constant uint4 &dims [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    uint row_idx = tgid * 4 + sg_id;\n"
"    uint n_rows = dims.x;\n"
"    uint n_cols = dims.y;\n"
"    uint out_off = dims.z;\n"
"    if (row_idx >= n_rows) return;\n"
"    uint n_blocks = n_cols / 256;\n"
"    device const uchar *row = W + (size_t)row_idx * (size_t)n_blocks * 210;\n"
"    float sum = 0.0f;\n"
"    uint isc = lane / 16;\n"
"    for (uint bi = 0; bi < n_blocks; ++bi) {\n"
"        device const uchar *blk = row + (size_t)bi * 210;\n"
"        float d = load_f16_le(blk + 208);\n"
"        uint x_base = bi * 256;\n"
"        for (uint n = 0; n < 2; ++n) {\n"
"            device const uchar *ql = blk + n * 64;\n"
"            device const uchar *qh = blk + 128 + n * 32;\n"
"            device const uchar *sc = blk + 192 + n * 8;\n"
"            uint xb = x_base + n * 128;\n"
"            uchar ql0 = ql[lane];\n"
"            uchar ql1 = ql[lane + 32];\n"
"            uchar qhv = qh[lane];\n"
"            int q1 = int((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;\n"
"            int q2 = int((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;\n"
"            int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;\n"
"            int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;\n"
"            float s0 = float(as_type<char>(sc[isc]));\n"
"            float s1 = float(as_type<char>(sc[isc + 2]));\n"
"            float s2 = float(as_type<char>(sc[isc + 4]));\n"
"            float s3 = float(as_type<char>(sc[isc + 6]));\n"
"            sum = fma(d * s0 * float(q1), x[xb + lane], sum);\n"
"            sum = fma(d * s1 * float(q2), x[xb + lane + 32], sum);\n"
"            sum = fma(d * s2 * float(q3), x[xb + lane + 64], sum);\n"
"            sum = fma(d * s3 * float(q4), x[xb + lane + 96], sum);\n"
"        }\n"
"    }\n"
"    sum = simd_sum(sum);\n"
"    if (lane == 0) out[out_off + row_idx] = sum;\n"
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
        g_pso_f32  = make_pso(lib, @"gemv_f32");
        g_pso_f16  = make_pso(lib, @"gemv_f16");
        g_pso_bf16 = make_pso(lib, @"gemv_bf16");
        g_pso_q4_0 = make_pso(lib, @"gemv_q4_0");
        g_pso_q8_0 = make_pso(lib, @"gemv_q8_0");
        g_pso_q3_k = make_pso(lib, @"gemv_q3_k");
        g_pso_q4_k = make_pso(lib, @"gemv_q4_k");
        g_pso_q5_k = make_pso(lib, @"gemv_q5_k");
        g_pso_q6_k = make_pso(lib, @"gemv_q6_k");
        if (!g_pso_f32 || !g_pso_f16 || !g_pso_bf16 || !g_pso_q4_0 || !g_pso_q8_0 ||
            !g_pso_q3_k || !g_pso_q4_k || !g_pso_q5_k || !g_pso_q6_k) {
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
        case 8:  return g_pso_q8_0;
        case 11: return g_pso_q3_k;
        case 12: return g_pso_q4_k;
        case 13: return g_pso_q5_k;
        case 14: return g_pso_q6_k;
        case 30: return g_pso_bf16;
        default: return nil;
    }
}

static int ensure_io_bufs(size_t x_bytes, size_t o_bytes) {
    if (x_bytes > g_x_cap) {
        g_x_buf = [g_device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        g_x_cap = g_x_buf ? x_bytes : 0;
    }
    if (o_bytes > g_o_cap) {
        g_o_buf = [g_device newBufferWithLength:o_bytes options:MTLResourceStorageModeShared];
        g_o_cap = g_o_buf ? o_bytes : 0;
    }
    return (g_x_buf != nil && g_o_buf != nil);
}

static void encode_gemv_op(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t out_off)
{
    uint32_t dims[4] = { n_rows, n_cols, out_off, 0 };
    [enc setComputePipelineState:pso];
    [enc setBuffer:w_buf offset:0 atIndex:0];
    [enc setBuffer:g_x_buf offset:0 atIndex:1];
    [enc setBuffer:g_o_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    NSUInteger n_tgs = ((NSUInteger)n_rows + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int32_t run_gemv_with_wbuf(
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_rows,
    uint32_t n_cols)
{
    if (!ensure_io_bufs(x_len * sizeof(float), out_len * sizeof(float))) return 0;
    memcpy([g_x_buf contents], x_ptr, (size_t)n_cols * sizeof(float));

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    encode_gemv_op(enc, pso, w_buf, n_rows, n_cols, 0);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return 0;

    memcpy(out_ptr, [g_o_buf contents], (size_t)n_rows * sizeof(float));
    return 1;
}

static id<MTLBuffer> lookup_handle_retained(uint64_t handle) {
    pthread_mutex_lock(&g_buf_mu);
    const void *val = g_buf_table ? CFDictionaryGetValue(g_buf_table, (const void *)(uintptr_t)handle) : NULL;
    id<MTLBuffer> buf = val ? (__bridge id<MTLBuffer>)val : nil;
    pthread_mutex_unlock(&g_buf_mu);
    return buf;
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

    @autoreleasepool {
        id<MTLBuffer> w_buf = lookup_handle_retained(w_handle);
        if (!w_buf) return 0;
        @synchronized (g_queue) {
            return run_gemv_with_wbuf(pso, w_buf, x_ptr, x_len, out_ptr, out_len, n_rows, n_cols);
        }
    }
}

/// Dispatch `n_ops` (up to 6) GEMVs sharing the same input vector `x` inside a SINGLE
/// MTLCommandBuffer & single GPU wait, writing packed results into `out_ptr`.
int32_t inkling_metal_gemv_batch(
    const uint32_t *tys, size_t tys_len,
    const uint64_t *handles, size_t handles_len,
    const uint32_t *rows, size_t rows_len,
    const uint32_t *offs, size_t offs_len,
    const float *x_ptr, size_t x_len,
    float *out_ptr, size_t out_len,
    uint32_t n_cols,
    uint32_t total_out)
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
            if (!psos[i] || !bufs[i] || rows[i] == 0) return 0;
            if ((size_t)offs[i] + (size_t)rows[i] > out_len) return 0;
        }
        @synchronized (g_queue) {
            if (!ensure_io_bufs(x_len * sizeof(float), (size_t)total_out * sizeof(float))) return 0;
            memcpy([g_x_buf contents], x_ptr, (size_t)n_cols * sizeof(float));

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (size_t i = 0; i < n_ops; ++i) {
                encode_gemv_op(enc, psos[i], bufs[i], rows[i], n_cols, offs[i]);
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

// ============================================================================
// Hardware multi-thread concurrency verification helper
// ============================================================================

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
            job->ok = 0;
            break;
        }
        for (uint32_t r = 0; r < job->n_rows; ++r) {
            if (fabsf(out[r] - job->expected[r]) > 1e-3f) {
                job->ok = 0;
                break;
            }
        }
        if (!job->ok) break;
    }
    free(out);
    return NULL;
}

/// Spawns 4 OS threads issuing overlapping Metal GEMVs with distinct matrices and
/// distinct inputs simultaneously on real GPU hardware. Returns 1 iff all match CPU.
int32_t inkling_metal_concurrent_selfcheck(void) {
    if (!inkling_metal_init()) return 0;
    const uint32_t n_rows = 32;
    const uint32_t n_cols = 128;
    const int n_threads = 4;

    float *ws[4];
    float *xs[4];
    float *refs[4];
    uint64_t hs[4];
    ConcurrentJob jobs[4];
    pthread_t tids[4];

    for (int t = 0; t < n_threads; ++t) {
        ws[t] = (float *)malloc(n_rows * n_cols * sizeof(float));
        xs[t] = (float *)malloc(n_cols * sizeof(float));
        refs[t] = (float *)malloc(n_rows * sizeof(float));
        for (uint32_t c = 0; c < n_cols; ++c) {
            xs[t][c] = sinf((float)(c * (t + 1) + t) * 0.13f);
        }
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

    for (int t = 0; t < n_threads; ++t) {
        pthread_create(&tids[t], NULL, concurrent_worker, &jobs[t]);
    }
    int32_t all_ok = 1;
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(tids[t], NULL);
        if (!jobs[t].ok) all_ok = 0;
    }
    for (int t = 0; t < n_threads; ++t) {
        inkling_metal_release_buf(hs[t]);
        free(ws[t]);
        free(xs[t]);
        free(refs[t]);
    }
    return all_ok;
}
