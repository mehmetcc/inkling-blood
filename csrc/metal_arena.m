#include "metal_internal.h"

// ---------------- Chunked Releasable MTLBuffer Slab Arena + O(1) Handle Table ----------------
// Replaces ~2,400 individual expert MTLBuffers with ~120-185 32MB homogeneous chunks
// (each independently releasable to macOS the instant its live_slots hits 0!).

#define MAX_HANDLES 65536
#define MAX_ARENA_CHUNKS 512
#define ARENA_CHUNK_TARGET_BYTES (32ULL * 1024ULL * 1024ULL)

typedef struct {
    id<MTLBuffer> buf;
    uint64_t slot_stride;
    uint32_t n_slots;
    uint32_t live_slots;
    uint64_t used_mask;
} ArenaChunk;

typedef struct {
    id<MTLBuffer> buf;      // strong ref if chunk_id < 0; mirrored chunk buf if chunk_id >= 0
    uint64_t byte_offset;
    uint64_t byte_len;
    int32_t chunk_id;       // >= 0 for arena-backed expert slabs; -1 for standalone pinned weights
    int32_t slot_idx;
    uint32_t active;
} HandleEntry;

static pthread_mutex_t g_buf_mu = PTHREAD_MUTEX_INITIALIZER;
static HandleEntry g_handles[MAX_HANDLES];
static uint32_t g_free_stack[MAX_HANDLES];
static uint32_t g_free_top = 0;
static uint32_t g_next_slot = 1;
static ArenaChunk g_chunks[MAX_ARENA_CHUNKS];
static uint64_t g_live_count = 0;
static uint64_t g_live_bytes = 0;
static uint64_t g_live_chunks = 0;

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

uint64_t inkling_metal_arena_chunks(void) {
    pthread_mutex_lock(&g_buf_mu);
    uint64_t c = g_live_chunks;
    pthread_mutex_unlock(&g_buf_mu);
    return c;
}

static uint32_t alloc_handle_slot_locked(void) {
    if (g_free_top > 0) {
        return g_free_stack[--g_free_top];
    }
    if (g_next_slot < MAX_HANDLES) {
        return g_next_slot++;
    }
    return 0;
}

static void free_handle_slot_locked(uint32_t idx) {
    if (idx > 0 && idx < MAX_HANDLES && g_free_top < MAX_HANDLES) {
        g_free_stack[g_free_top++] = idx;
    }
}

static inline uint64_t align_up_4k(uint64_t v) {
    return (v + 4095ULL) & ~4095ULL;
}

/// Register an immutable pinned weight matrix in a standalone untracked shared MTLBuffer.
uint64_t inkling_metal_register_buf(const uint8_t *data, size_t len) {
    if (!inkling_metal_init()) return 0;
    if (g_init_state != 1 || !data || len == 0) return 0;
    @autoreleasepool {
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [g_device newBufferWithBytes:data length:len options:opts];
        if (!buf) return 0;
        pthread_mutex_lock(&g_buf_mu);
        uint32_t h = alloc_handle_slot_locked();
        if (h == 0) {
            pthread_mutex_unlock(&g_buf_mu);
            return 0;
        }
        g_handles[h].buf = buf;
        g_handles[h].byte_offset = 0;
        g_handles[h].byte_len = (uint64_t)len;
        g_handles[h].chunk_id = -1;
        g_handles[h].slot_idx = -1;
        g_handles[h].active = 1;
        g_live_count += 1;
        g_live_bytes += (uint64_t)len;
        pthread_mutex_unlock(&g_buf_mu);
        return (uint64_t)h;
    }
}

/// Sub-allocate an expert slab from a homogeneous 32 MB chunked MTLBuffer arena.
/// Packs ~10 NVFP4 gate_up or ~21 NVFP4 down slabs into ONE MTLBuffer (1 residency entry!),
/// while allowing empty chunks to be released back to macOS on elastic shrink!
uint64_t inkling_metal_alloc_buf(uint64_t len) {
    if (!inkling_metal_init()) return 0;
    if (g_init_state != 1 || len == 0) return 0;
    uint64_t stride = align_up_4k(len);
    uint64_t max_buf = (uint64_t)[g_device maxBufferLength];

    pthread_mutex_lock(&g_buf_mu);
    uint32_t h = alloc_handle_slot_locked();
    if (h == 0) {
        pthread_mutex_unlock(&g_buf_mu);
        return 0;
    }

    // 1) Look for an existing chunk matching `stride` with a free slot (lowest index first
    //    so upper chunks drain cleanly when shrinking!)
    int32_t chosen_chunk = -1;
    int32_t chosen_slot = -1;
    for (int32_t ci = 0; ci < MAX_ARENA_CHUNKS; ++ci) {
        if (g_chunks[ci].buf && g_chunks[ci].slot_stride == stride && g_chunks[ci].live_slots < g_chunks[ci].n_slots) {
            uint64_t full_mask = (g_chunks[ci].n_slots == 64) ? ~0ULL : ((1ULL << g_chunks[ci].n_slots) - 1ULL);
            uint64_t free_bits = (~g_chunks[ci].used_mask) & full_mask;
            if (free_bits != 0) {
                chosen_chunk = ci;
                chosen_slot = __builtin_ctzll(free_bits);
                break;
            }
        }
    }

    // 2) If no matching chunk has space, create a new releasable arena chunk
    if (chosen_chunk < 0) {
        int32_t empty_ci = -1;
        for (int32_t ci = 0; ci < MAX_ARENA_CHUNKS; ++ci) {
            if (!g_chunks[ci].buf) { empty_ci = ci; break; }
        }
        if (empty_ci >= 0 && stride <= max_buf) {
            uint64_t target = (stride >= 65536ULL) ? ARENA_CHUNK_TARGET_BYTES : (stride * 16ULL);
            if (target > max_buf) target = max_buf;
            uint32_t n_slots = (uint32_t)(target / stride);
            if (n_slots < 1) n_slots = 1;
            if (n_slots > 64) n_slots = 64;
            uint64_t chunk_bytes = (uint64_t)n_slots * stride;
            pthread_mutex_unlock(&g_buf_mu);
            id<MTLBuffer> new_buf = nil;
            @autoreleasepool {
                MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
                new_buf = [g_device newBufferWithLength:(NSUInteger)chunk_bytes options:opts];
            }
            pthread_mutex_lock(&g_buf_mu);
            if (new_buf) {
                // Re-find an empty slot in case another thread claimed empty_ci
                int32_t ci = (!g_chunks[empty_ci].buf) ? empty_ci : -1;
                if (ci < 0) {
                    for (int32_t k = 0; k < MAX_ARENA_CHUNKS; ++k) {
                        if (!g_chunks[k].buf) { ci = k; break; }
                    }
                }
                if (ci >= 0) {
                    g_chunks[ci].buf = new_buf;
                    g_chunks[ci].slot_stride = stride;
                    g_chunks[ci].n_slots = n_slots;
                    g_chunks[ci].live_slots = 0;
                    g_chunks[ci].used_mask = 0;
                    g_live_chunks += 1;
                    chosen_chunk = ci;
                    chosen_slot = 0;
                }
            }
        }
    }

    if (chosen_chunk >= 0 && chosen_slot >= 0) {
        g_chunks[chosen_chunk].used_mask |= (1ULL << chosen_slot);
        g_chunks[chosen_chunk].live_slots += 1;
        g_handles[h].buf = g_chunks[chosen_chunk].buf;
        g_handles[h].byte_offset = (uint64_t)chosen_slot * stride;
        g_handles[h].byte_len = len;
        g_handles[h].chunk_id = chosen_chunk;
        g_handles[h].slot_idx = chosen_slot;
        g_handles[h].active = 1;
        g_live_count += 1;
        g_live_bytes += len;
        pthread_mutex_unlock(&g_buf_mu);
        return (uint64_t)h;
    }

    // Fallback: standalone MTLBuffer if all 256 arena chunks are occupied
    pthread_mutex_unlock(&g_buf_mu);
    id<MTLBuffer> sbuf = nil;
    @autoreleasepool {
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        sbuf = [g_device newBufferWithLength:(NSUInteger)len options:opts];
    }
    pthread_mutex_lock(&g_buf_mu);
    if (!sbuf) {
        free_handle_slot_locked(h);
        pthread_mutex_unlock(&g_buf_mu);
        return 0;
    }
    g_handles[h].buf = sbuf;
    g_handles[h].byte_offset = 0;
    g_handles[h].byte_len = len;
    g_handles[h].chunk_id = -1;
    g_handles[h].slot_idx = -1;
    g_handles[h].active = 1;
    g_live_count += 1;
    g_live_bytes += len;
    pthread_mutex_unlock(&g_buf_mu);
    return (uint64_t)h;
}

/// Return the arena chunk index of a handle (or -1 if standalone) so elastic shrink
/// can prefer draining upper chunks cleanly back to macOS.
int32_t inkling_metal_handle_chunk(uint64_t handle) {
    if (handle == 0 || handle >= MAX_HANDLES) return -1;
    pthread_mutex_lock(&g_buf_mu);
    int32_t ci = g_handles[handle].active ? g_handles[handle].chunk_id : -1;
    pthread_mutex_unlock(&g_buf_mu);
    return ci;
}

void inkling_metal_release_buf(uint64_t handle) {
    if (handle == 0 || handle >= MAX_HANDLES) return;
    id<MTLBuffer> drop_buf = nil;
    id<MTLBuffer> drop_chunk = nil;
    pthread_mutex_lock(&g_buf_mu);
    if (g_handles[handle].active) {
        uint64_t blen = g_handles[handle].byte_len;
        int32_t ci = g_handles[handle].chunk_id;
        int32_t si = g_handles[handle].slot_idx;
        drop_buf = g_handles[handle].buf;
        g_handles[handle].buf = nil;
        g_handles[handle].byte_offset = 0;
        g_handles[handle].byte_len = 0;
        g_handles[handle].chunk_id = -1;
        g_handles[handle].slot_idx = -1;
        g_handles[handle].active = 0;
        if (g_live_count > 0) g_live_count -= 1;
        if (g_live_bytes >= blen) g_live_bytes -= blen; else g_live_bytes = 0;
        if (ci >= 0 && ci < MAX_ARENA_CHUNKS && si >= 0 && si < 64) {
            g_chunks[ci].used_mask &= ~(1ULL << si);
            if (g_chunks[ci].live_slots > 0) g_chunks[ci].live_slots -= 1;
            if (g_chunks[ci].live_slots == 0 && g_chunks[ci].buf) {
                drop_chunk = g_chunks[ci].buf;
                g_chunks[ci].buf = nil;
                g_chunks[ci].slot_stride = 0;
                g_chunks[ci].n_slots = 0;
                g_chunks[ci].used_mask = 0;
                if (g_live_chunks > 0) g_live_chunks -= 1;
            }
        }
        free_handle_slot_locked((uint32_t)handle);
    }
    pthread_mutex_unlock(&g_buf_mu);
    // Release ObjC references outside mutex
    drop_buf = nil;
    drop_chunk = nil;
}

void inkling_metal_trim_scratch(void) {
    if (g_init_state != 1 || !g_queue) return;
    @synchronized (g_queue) {
        if (g_pending_moe_cmd) {
            [g_pending_moe_cmd waitUntilCompleted];
            g_pending_moe_cmd = nil;
        }
        g_x_buf = nil; g_x_cap = 0;
        g_o_buf = nil; g_o_cap = 0;
        g_moe_gu_buf = nil; g_moe_gu_cap = 0;
        g_moe_act_buf = nil; g_moe_act_cap = 0;
        g_moe_dn_buf = nil; g_moe_dn_cap = 0;
    }
}

int32_t inkling_metal_open_nocache(const char *path, size_t path_len) {
    if (!path || path_len == 0 || path_len >= 4096) return -1;
    char cpath[4096];
    memcpy(cpath, path, path_len);
    cpath[path_len] = '\0';
    int fd = open(cpath, O_RDONLY);
    if (fd >= 0) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
    return (int32_t)fd;
}

void inkling_metal_close_fd(int32_t fd) {
    if (fd >= 0) close(fd);
}

static int pread_exact(int fd, void *dst, size_t len, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, off + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

int inkling_lookup_handle_slice(uint64_t handle, id<MTLBuffer> __strong *out_buf, uint64_t *out_off, uint64_t *out_len) {
    if (handle == 0 || handle >= MAX_HANDLES) return 0;
    pthread_mutex_lock(&g_buf_mu);
    if (!g_handles[handle].active || !g_handles[handle].buf) {
        pthread_mutex_unlock(&g_buf_mu);
        return 0;
    }
    *out_buf = g_handles[handle].buf;
    *out_off = g_handles[handle].byte_offset;
    if (out_len) *out_len = g_handles[handle].byte_len;
    pthread_mutex_unlock(&g_buf_mu);
    return 1;
}

/// Zero-copy parallel pread directly into unified-memory MTLBuffer arena slots.
int32_t inkling_metal_pread_batch(
    int32_t fd,
    const uint64_t *handles, size_t h_len,
    const uint64_t *offsets, size_t o_len,
    const uint64_t *lengths, size_t l_len)
{
    if (fd < 0 || !handles || !offsets || !lengths) return 0;
    size_t n = h_len;
    if (n == 0 || n > 32 || o_len < n || l_len < n) return 0;
    @autoreleasepool {
        id<MTLBuffer> bufs[32];
        void *ptrs[32];
        for (size_t i = 0; i < n; ++i) {
            uint64_t boff = 0, blen = 0;
            if (!inkling_lookup_handle_slice(handles[i], &bufs[i], &boff, &blen) || blen < lengths[i]) return 0;
            ptrs[i] = (uint8_t *)[bufs[i] contents] + boff;
        }
        if (n == 1) {
            return pread_exact(fd, ptrs[0], (size_t)lengths[0], (off_t)offsets[0]);
        }
        void **ptrs_p = ptrs;
        __block int32_t all_ok = 1;
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            if (!pread_exact(fd, ptrs_p[idx], (size_t)lengths[idx], (off_t)offsets[idx])) {
                __atomic_store_n(&all_ok, 0, __ATOMIC_RELAXED);
            }
        });
        return all_ok;
    }
}

