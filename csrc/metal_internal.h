#ifndef INKLING_METAL_INTERNAL_H
#define INKLING_METAL_INTERNAL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

// Shared Metal device, queue, and compiled pipeline state objects (defined in metal_gemv.m)
extern id<MTLDevice> g_device;
extern id<MTLCommandQueue> g_queue;
extern id<MTLComputePipelineState> g_pso_f32;
extern id<MTLComputePipelineState> g_pso_f16;
extern id<MTLComputePipelineState> g_pso_bf16;
extern id<MTLComputePipelineState> g_pso_q4_0;
extern id<MTLComputePipelineState> g_pso_q5_0;
extern id<MTLComputePipelineState> g_pso_q8_0;
extern id<MTLComputePipelineState> g_pso_q2_k;
extern id<MTLComputePipelineState> g_pso_q3_k;
extern id<MTLComputePipelineState> g_pso_q4_k;
extern id<MTLComputePipelineState> g_pso_q5_k;
extern id<MTLComputePipelineState> g_pso_q6_k;
extern id<MTLComputePipelineState> g_pso_iq2_xxs;
extern id<MTLComputePipelineState> g_pso_iq2_xs;
extern id<MTLComputePipelineState> g_pso_iq3_xxs;
extern id<MTLComputePipelineState> g_pso_iq4_nl;
extern id<MTLComputePipelineState> g_pso_iq3_s;
extern id<MTLComputePipelineState> g_pso_iq2_s;
extern id<MTLComputePipelineState> g_pso_iq4_xs;
extern id<MTLComputePipelineState> g_pso_nvfp4;
extern id<MTLComputePipelineState> g_pso_situ;
extern id<MTLComputePipelineState> g_pso_situ_const;
extern id<MTLComputePipelineState> g_pso_accum;
extern id<MTLComputePipelineState> g_pso_nvfp4_gate_up_situ;
extern id<MTLComputePipelineState> g_pso_nvfp4_down_accum;
extern int g_init_state;

// Profiling counters (defined in metal_gemv.m)
extern uint64_t g_moe_gpu_hw_ns;
extern uint64_t g_all_gpu_hw_ns;

// Shared scratch buffers & pending async MoE cmd (defined in metal_gemv.m, guarded by @synchronized(g_queue))
extern id<MTLBuffer> g_x_buf;
extern size_t g_x_cap;
extern id<MTLBuffer> g_o_buf;
extern size_t g_o_cap;
extern id<MTLBuffer> g_moe_gu_buf;
extern size_t g_moe_gu_cap;
extern id<MTLBuffer> g_moe_act_buf;
extern size_t g_moe_act_cap;
extern id<MTLBuffer> g_moe_dn_buf;
extern size_t g_moe_dn_cap;
extern id<MTLCommandBuffer> g_pending_moe_cmd;

// Shader parameter layouts
typedef struct { uint32_t n_ff; uint32_t k; float beta; float linear_beta; float gu_scales[16]; } SituParams;
typedef struct { uint32_t n_ff; uint32_t n_tok; float beta; float linear_beta; float scale; uint32_t pad0; uint32_t pad1; uint32_t pad2; } SituConstParams;
typedef struct { uint32_t d; uint32_t k; uint32_t add_to_out; uint32_t pad1; float weights[16]; } AccumParams;
typedef struct { uint32_t n_ff; uint32_t d; uint32_t k; uint32_t pad0; float beta; float linear_beta; float gu_scales[8]; } MoeNvfp4GateUpParams;
typedef struct { uint32_t d; uint32_t n_ff; uint32_t k; uint32_t add_to_out; float weights[8]; } MoeNvfp4DownParams;

// Cross-unit APIs
int32_t inkling_metal_init(void);
uint64_t inkling_metal_register_buf(const uint8_t *data, size_t len);
void inkling_metal_release_buf(uint64_t handle);
int inkling_lookup_handle_slice(uint64_t handle, id<MTLBuffer> __strong *out_buf, uint64_t *out_off, uint64_t *out_len);

static inline void record_cmd_gpu_time(id<MTLCommandBuffer> cmd, int is_moe) {
    if (!cmd) return;
    CFTimeInterval s = cmd.GPUStartTime;
    CFTimeInterval e = cmd.GPUEndTime;
    if (e > s) {
        uint64_t ns = (uint64_t)((e - s) * 1e9);
        g_all_gpu_hw_ns += ns;
        if (is_moe) g_moe_gpu_hw_ns += ns;
    }
}

static inline id<MTLComputePipelineState> pso_for_ty(uint32_t ggml_ty) {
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
        case 16: return g_pso_iq2_xxs;
        case 17: return g_pso_iq2_xs;
        case 18: return g_pso_iq3_xxs;
        case 20: return g_pso_iq4_nl;
        case 21: return g_pso_iq3_s;
        case 22: return g_pso_iq2_s;
        case 23: return g_pso_iq4_xs;
        case 30: return g_pso_bf16;
        case 40: return g_pso_nvfp4;
        default: return nil;
    }
}

static inline int ensure_buf(id<MTLBuffer> __strong *slot, size_t *cap, size_t need) {
    if (need > *cap) {
        *slot = [g_device newBufferWithLength:need options:MTLResourceStorageModeShared];
        *cap = *slot ? need : 0;
    }
    return (*slot != nil);
}

static inline NSUInteger tgs_for_rows(uint32_t ggml_ty, uint32_t n_rows) {
    // Q8_0 (8), Q4_K (12), Q6_K (14), NVFP4 (40) use NR=2 rows/simdgroup -> 8 rows/threadgroup
    if (ggml_ty == 8 || ggml_ty == 12 || ggml_ty == 14 || ggml_ty == 40) {
        return ((NSUInteger)n_rows + 7) / 8;
    }
    return ((NSUInteger)n_rows + 3) / 4;
}

static inline void encode_gemm_op(
    id<MTLComputeCommandEncoder> enc,
    uint32_t ggml_ty,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> w_buf,
    NSUInteger w_byte_off,
    id<MTLBuffer> x_buf,
    NSUInteger x_byte_off,
    id<MTLBuffer> o_buf,
    NSUInteger o_byte_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t out_off,
    uint32_t out_stride,
    uint32_t n_tokens)
{
    uint32_t dims[4] = { n_rows, n_cols, out_off, out_stride };
    [enc setComputePipelineState:pso];
    [enc setBuffer:w_buf offset:w_byte_off atIndex:0];
    [enc setBuffer:x_buf offset:x_byte_off atIndex:1];
    [enc setBuffer:o_buf offset:o_byte_off atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    NSUInteger n_tgs = tgs_for_rows(ggml_ty, n_rows);
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, (NSUInteger)n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

#endif // INKLING_METAL_INTERNAL_H
