// Apple Silicon Accelerate (AMX / vDSP / vecLib) acceleration for Inkling-Blood
// hot F32 operations (loop_control, MoE router, Block AttnRes mix, relative-position
// sink attention, RMSNorm) plus macOS memory health telemetry & F_NOCACHE I/O.

#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/sysctl.h>
#include <mach/mach.h>

// ---------------- System Memory Health & I/O Telemetry ----------------

/// Exact physical memory footprint of this process (matches macOS Activity Monitor "Memory").
uint64_t inkling_sys_phys_footprint(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        return (uint64_t)vm_info.phys_footprint;
    }
    return 0;
}

/// Total physical unified memory installed on this Mac (bytes).
uint64_t inkling_sys_total_ram(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) == 0) {
        return mem;
    }
    return 0;
}

/// Conservative swap-free available RAM right now (bytes) via Mach `HOST_VM_INFO64`.
/// Counts free + speculative + purgeable + clean file-backed pages, minus 1.5 GB OS headroom.
uint64_t inkling_sys_available_ram(void) {
    vm_size_t page_size = 16384;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    uint64_t reclaimable = ((uint64_t)vm.free_count
        + (uint64_t)vm.speculative_count
        + (uint64_t)vm.purgeable_count
        + (uint64_t)vm.external_page_count) * (uint64_t)page_size;
    uint64_t reserve = 1536ULL * 1024ULL * 1024ULL; // keep 1.5 GB breathing room for macOS
    return (reclaimable > reserve) ? (reclaimable - reserve) : 0;
}

/// Disable macOS Unified Buffer Cache (F_NOCACHE) on an expert-streaming fd so
/// read-only MoE streaming never bloats inactive/purgeable OS file cache RAM.
int32_t inkling_fd_set_nocache(int32_t fd) {
    if (fd < 0) return 0;
    return (fcntl(fd, F_NOCACHE, 1) == 0) ? 1 : 0;
}

// ---------------- Thread-Local Scratch for Zero-Alloc AMX Ops ----------------

typedef struct {
    float *buf;
    size_t cap;
} TlsBuf;

static _Thread_local TlsBuf g_tls_a = { NULL, 0 };
static _Thread_local TlsBuf g_tls_b = { NULL, 0 };
static _Thread_local TlsBuf g_tls_c = { NULL, 0 };

static float *tls_ensure(TlsBuf *slot, size_t n) {
    if (n > slot->cap) {
        size_t next = n < 4096 ? 4096 : n + (n >> 1);
        float *p = (float *)realloc(slot->buf, next * sizeof(float));
        if (!p) return NULL;
        slot->buf = p;
        slot->cap = next;
    }
    return slot->buf;
}

// ---------------- Accelerate / AMX Hot Kernels ----------------

/// Fast F32 GEMV `out = W @ x` using Apple M3 AMX (`cblas_sgemv`).
/// Used for MoE router (`128 x 2304`) and dense F32 projections with <2us latency.
void inkling_accel_sgemv(
    const float *W, size_t w_len,
    const float *x, size_t x_len,
    float *out, size_t out_len,
    uint64_t n_rows, uint64_t n_cols)
{
    if (!W || !x || !out || n_rows == 0 || n_cols == 0) return;
    if (w_len < n_rows * n_cols || x_len < n_cols || out_len < n_rows) return;
    cblas_sgemv(
        CblasRowMajor, CblasNoTrans,
        (int)n_rows, (int)n_cols,
        1.0f, W, (int)n_cols,
        x, 1,
        0.0f, out, 1);
}

/// Fast RMSNorm using Apple vDSP (`out = x * inv_rms * gamma`, or no gamma if gamma_len == 0).
void inkling_accel_rms_norm(
    const float *x, size_t x_len,
    const float *gamma, size_t gamma_len,
    float *out, size_t out_len,
    float eps)
{
    if (!x || !out || x_len == 0 || out_len < x_len) return;
    float ss = 0.0f;
    vDSP_svesq(x, 1, &ss, (vDSP_Length)x_len);
    float inv = 1.0f / sqrtf(ss / (float)x_len + eps);
    vDSP_vsmul(x, 1, &inv, out, 1, (vDSP_Length)x_len);
    if (gamma && gamma_len >= x_len) {
        vDSP_vmul(out, 1, gamma, 1, out, 1, (vDSP_Length)x_len);
    }
}

/// Fused cross-pass loop controller on Apple M3 AMX (`cblas_sgemv` + `vvtanhf`):
/// `cat = rms_norm([cur; msg])`
/// `gate = ctrl_down @ cat`
/// `gain = tanh(ctrl_gain @ gate)`
/// `forget = tanh(ctrl_forget @ gate)`
/// `out = (1 - forget) * cur + gain * msg`
void inkling_accel_loop_control(
    const float *cur, size_t cur_len,
    const float *msg, size_t msg_len,
    const float *ctrl_down, size_t dn_len,
    const float *ctrl_gain, size_t gn_len,
    const float *ctrl_forget, size_t fg_len,
    float *out, size_t out_len,
    uint64_t n_embd, uint64_t rank, float eps)
{
    if (!cur || !msg || !ctrl_down || !ctrl_gain || !ctrl_forget || !out) return;
    uint64_t two_d = 2 * n_embd;
    if (cur_len < n_embd || msg_len < n_embd || out_len < n_embd) return;
    if (dn_len < rank * two_d || gn_len < n_embd * rank || fg_len < n_embd * rank) return;

    float *cat = tls_ensure(&g_tls_a, (size_t)(two_d + rank));
    float *gain_buf = tls_ensure(&g_tls_b, (size_t)n_embd);
    float *forg_buf = tls_ensure(&g_tls_c, (size_t)n_embd);
    if (!cat || !gain_buf || !forg_buf) return;
    float *gate = cat + two_d;

    float ss0 = 0.0f, ss1 = 0.0f;
    vDSP_svesq(cur, 1, &ss0, (vDSP_Length)n_embd);
    vDSP_svesq(msg, 1, &ss1, (vDSP_Length)n_embd);
    float inv_c = 1.0f / sqrtf(ss0 / (float)n_embd + eps);
    float inv_m = 1.0f / sqrtf(ss1 / (float)n_embd + eps);
    vDSP_vsmul(cur, 1, &inv_c, cat, 1, (vDSP_Length)n_embd);
    vDSP_vsmul(msg, 1, &inv_m, cat + n_embd, 1, (vDSP_Length)n_embd);

    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)rank, (int)two_d, 1.0f, ctrl_down, (int)two_d, cat, 1, 0.0f, gate, 1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n_embd, (int)rank, 1.0f, ctrl_gain, (int)rank, gate, 1, 0.0f, gain_buf, 1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n_embd, (int)rank, 1.0f, ctrl_forget, (int)rank, gate, 1, 0.0f, forg_buf, 1);

    int nd = (int)n_embd;
    vvtanhf(gain_buf, gain_buf, &nd);
    vvtanhf(forg_buf, forg_buf, &nd);
    for (uint64_t i = 0; i < n_embd; ++i) {
        out[i] = (1.0f - forg_buf[i]) * cur[i] + gain_buf[i] * msg[i];
    }
}

/// Fused Block Attention Residuals (`attn_res_mix`) using vDSP + AMX `cblas_sgemv`.
void inkling_accel_attn_res_mix(
    const float *blocks, size_t blocks_len,
    const float *cur, size_t cur_len,
    const float *queries, size_t queries_len,
    float *out, size_t out_len,
    uint64_t n_blocks, uint64_t n_embd, uint64_t n_queries, float eps)
{
    if (!cur || !queries || !out || n_embd == 0 || n_queries == 0) return;
    if (cur_len < n_embd || blocks_len < n_blocks * n_embd || queries_len < n_queries * n_embd || out_len < n_queries * n_embd) return;

    uint64_t n_states = n_blocks + 1;
    float *states = tls_ensure(&g_tls_a, (size_t)(n_states * n_embd));
    float *scores = tls_ensure(&g_tls_b, (size_t)n_states);
    if (!states || !scores) return;

    // Normalize blocks in reverse order [b_{n-1}, ..., b_0] then cur
    for (uint64_t i = 0; i < n_blocks; ++i) {
        const float *src = blocks + (n_blocks - 1 - i) * n_embd;
        float *dst = states + i * n_embd;
        float ss = 0.0f;
        vDSP_svesq(src, 1, &ss, (vDSP_Length)n_embd);
        float inv = 1.0f / sqrtf(ss / (float)n_embd + eps);
        vDSP_vsmul(src, 1, &inv, dst, 1, (vDSP_Length)n_embd);
    }
    {
        float *dst = states + n_blocks * n_embd;
        float ss = 0.0f;
        vDSP_svesq(cur, 1, &ss, (vDSP_Length)n_embd);
        float inv = 1.0f / sqrtf(ss / (float)n_embd + eps);
        vDSP_vsmul(cur, 1, &inv, dst, 1, (vDSP_Length)n_embd);
    }

    float scale = 1.0f / sqrtf((float)n_embd);
    int ns = (int)n_states;
    for (uint64_t q = 0; q < n_queries; ++q) {
        const float *qv = queries + q * n_embd;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, ns, (int)n_embd, scale, states, (int)n_embd, qv, 1, 0.0f, scores, 1);
        float mx = scores[0];
        for (int s = 1; s < ns; ++s) {
            if (scores[s] > mx) mx = scores[s];
        }
        for (int s = 0; s < ns; ++s) scores[s] -= mx;
        vvexpf(scores, scores, &ns);
        float sum = 0.0f;
        vDSP_sve(scores, 1, &sum, (vDSP_Length)ns);
        float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        vDSP_vsmul(scores, 1, &inv_s, scores, 1, (vDSP_Length)ns);
        // out[q] = states^T @ scores
        cblas_sgemv(CblasRowMajor, CblasTrans, ns, (int)n_embd, 1.0f, states, (int)n_embd, scores, 1, 0.0f, out + q * n_embd, 1);
    }
}

/// Accelerated relative-position attention with learned sink logit using AMX `cblas_sgemv` + `vvexpf`.
void inkling_accel_rel_pos_attn(
    const float *q_head, size_t q_len,
    const float *r_head, size_t r_len,
    const float *rel_bias, size_t rb_len,
    const float *k_hist, size_t kh_len,
    const float *v_hist, size_t vh_len,
    float *out_head, size_t out_len,
    uint64_t n_rel, uint64_t n_extent, float sink_t,
    uint64_t head_dim, uint64_t pos_q, uint64_t k_start, uint64_t k_end)
{
    if (!q_head || !r_head || !rel_bias || !k_hist || !v_hist || !out_head) return;
    if (q_len < head_dim || r_len < n_rel || out_len < head_dim) return;
    if (k_end <= k_start) {
        memset(out_head, 0, (size_t)head_dim * sizeof(float));
        return;
    }
    uint64_t n_keys = k_end - k_start;
    if (kh_len < n_keys * head_dim || vh_len < n_keys * head_dim || rb_len < n_extent * n_rel) return;

    float *scores = tls_ensure(&g_tls_a, (size_t)n_keys);
    float *rb_dot = tls_ensure(&g_tls_b, (size_t)n_extent);
    if (!scores || !rb_dot) return;

    float scale = 1.0f / sqrtf((float)head_dim);
    // 1) scores[0..n_keys) = (K @ q) * scale   via AMX!
    cblas_sgemv(
        CblasRowMajor, CblasNoTrans,
        (int)n_keys, (int)head_dim,
        scale, k_hist, (int)head_dim,
        q_head, 1,
        0.0f, scores, 1);

    // 2) Precompute relative bias dot products for distances < min(n_extent, pos_q - k_start + 1)
    uint64_t max_dist = (pos_q >= k_start) ? (pos_q - k_start + 1) : 1;
    uint64_t active_ext = (max_dist < n_extent) ? max_dist : n_extent;
    if (active_ext > 0 && n_rel > 0) {
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans,
            (int)active_ext, (int)n_rel,
            1.0f, rel_bias, (int)n_rel,
            r_head, 1,
            0.0f, rb_dot, 1);
    }

    // 3) Add relative bias - sink_t and track max (initialized to 0 for sink term)
    float max_s = 0.0f;
    for (uint64_t i = 0; i < n_keys; ++i) {
        uint64_t pos_k = k_start + i;
        uint64_t dist = (pos_q >= pos_k) ? (pos_q - pos_k) : 0;
        float b = (dist < active_ext) ? rb_dot[dist] : 0.0f;
        float s = scores[i] + b - sink_t;
        scores[i] = s;
        if (s > max_s) max_s = s;
    }

    // 4) Softmax with sink logit term exp(-max_s)
    float neg_max = -max_s;
    vDSP_vsadd(scores, 1, &neg_max, scores, 1, (vDSP_Length)n_keys);
    int nk = (int)n_keys;
    vvexpf(scores, scores, &nk);
    float sum_e = 0.0f;
    vDSP_sve(scores, 1, &sum_e, (vDSP_Length)n_keys);
    float denom = expf(-max_s) + sum_e;
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    vDSP_vsmul(scores, 1, &inv_d, scores, 1, (vDSP_Length)n_keys);

    // 5) out_head = V^T @ weights   via AMX!
    cblas_sgemv(
        CblasRowMajor, CblasTrans,
        (int)n_keys, (int)head_dim,
        1.0f, v_hist, (int)head_dim,
        scores, 1,
        0.0f, out_head, 1);
}

/// Fast C/NEON causal short convolution step (static + optional dynamic per-head taps).
/// Identical math to `causal_short_conv_step` in `engine/ops.blood`, eliminating ~320K scalar
/// channel iterations/token from Blood loops.
void inkling_accel_short_conv(
    const float *cur, size_t cur_len,
    const float *static_w, size_t w_len,
    float *history, size_t hist_len,
    uint64_t hist_off,
    const float *dyn_taps, size_t dyn_len,
    uint64_t n_conv, uint64_t n_heads,
    float *out, size_t out_len)
{
    if (!cur || !static_w || !history || !out || n_conv < 2) return;
    uint64_t n_ch = cur_len;
    uint64_t past_len = n_conv - 1;
    if (out_len < n_ch || w_len < n_ch * n_conv || hist_off + n_ch * past_len > hist_len) return;
    int has_dyn = (dyn_taps && dyn_len > 0 && n_heads > 0) ? 1 : 0;
    float inv_denom = 1.0f / sqrtf((float)((has_dyn ? 2 : 1) * n_conv + 1));
    uint64_t head_ch = has_dyn ? (n_ch / n_heads) : 1;

    if (!has_dyn && n_conv == 4) {
        // Fast unrolled specialization for Inkling 2's n_conv = 4 (past_len = 3)
        float *h = history + hist_off;
        for (uint64_t ch = 0; ch < n_ch; ++ch) {
            float c = cur[ch];
            float h0 = h[0], h1 = h[1], h2 = h[2];
            const float *w = static_w + ch * 4;
            float acc = fmaf(h0, w[0], fmaf(h1, w[1], fmaf(h2, w[2], c * w[3])));
            out[ch] = (c + acc) * inv_denom;
            h[0] = h1; h[1] = h2; h[2] = c;
            h += 3;
        }
        return;
    }

    for (uint64_t ch = 0; ch < n_ch; ++ch) {
        float *h = history + hist_off + ch * past_len;
        const float *w = static_w + ch * n_conv;
        float c = cur[ch];
        float acc = 0.0f;
        for (uint64_t t = 0; t < past_len; ++t) acc = fmaf(h[t], w[t], acc);
        acc = fmaf(c, w[past_len], acc);
        if (has_dyn) {
            const float *tp = dyn_taps + (ch / head_ch) * n_conv;
            acc = fmaf(c, tp[0], acc);
            for (uint64_t lag = 1; lag < n_conv; ++lag) {
                acc = fmaf(h[past_len - lag], tp[lag], acc);
            }
        }
        out[ch] = (c + acc) * inv_denom;
        for (uint64_t t = 0; t + 1 < past_len; ++t) h[t] = h[t + 1];
        h[past_len - 1] = c;
    }
}
