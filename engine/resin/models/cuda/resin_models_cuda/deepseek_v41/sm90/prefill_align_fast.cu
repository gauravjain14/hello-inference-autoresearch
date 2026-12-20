// 2-launch deterministic multi-CTA counting-sort MoE route alignment for Hopper (sm_90a).
//
// Replaces the 7-launch CUB torch.sort path in vllm_moe.py:352-375 for numel > 2048
// (up to 49,152+ routes at M=8192, top_k=6). Produces bit-for-bit identical sorted_ids,
// expert_ids, num_padded, and optional scatter_idx to det_large (routes inside each local
// expert segment appear in strictly ascending route-index order).
//
// Pass 1: per-CTA SMEM histogram -> global cta_hist[G, num_local] + route_local[numel]
//         + optional scatter_idx[numel] + parallel init of sorted_ids and expert_ids.
// Pass 2: L2-resident prefix sum of cta_hist -> per-warp deterministic __match_any_sync
//         counting & ascending scatter with zero global atomics and zero torch.sort.
//
// PDL-ready: both kernels execute griddepcontrol.wait / griddepcontrol.launch_dependents.

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kMaxLocalExperts = 512;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8

__device__ __forceinline__ void gdc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void gdc_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__global__ __launch_bounds__(kThreads)
void prefill_align_pass1_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    const int32_t* __restrict__ valid_rows_ptr,
    int32_t* __restrict__ cta_hist,       // [G, num_local]
    int16_t* __restrict__ route_local,    // [numel]
    int32_t* __restrict__ sorted_ids,     // [max_padded] -> filled with numel
    int32_t* __restrict__ expert_ids,     // [max_blocks] -> filled with -1
    int32_t* __restrict__ scatter_idx,    // [numel] or nullptr
    int32_t numel,
    int32_t num_experts,
    int32_t num_local,
    int32_t max_padded,
    int32_t max_blocks,
    int32_t top_k,
    int32_t chunk
) {
    gdc_wait();
    __shared__ int32_t s_hist[kMaxLocalExperts];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    for (int e = tid; e < num_local; e += kThreads) {
        s_hist[e] = 0;
    }
    __syncthreads();

    int32_t limit = numel;
    if (valid_rows_ptr != nullptr) {
        int32_t vr = *valid_rows_ptr;
        int64_t lim64 = (vr <= 0) ? 0LL : static_cast<int64_t>(vr) * static_cast<int64_t>(top_k);
        limit = (lim64 >= static_cast<int64_t>(numel)) ? numel : static_cast<int32_t>(lim64);
    }

    const int r_start = bid * chunk;
    const int r_end = min(r_start + chunk, numel);

    for (int r = r_start + tid; r < r_end; r += kThreads) {
        int32_t local = -1;
        if (r < limit) {
            int32_t id = topk_ids[r];
            if (id >= 0 && id < num_experts) {
                local = expert_map[id];
            }
        }
        route_local[r] = static_cast<int16_t>(local);
        if (scatter_idx != nullptr) {
            scatter_idx[r] = (local >= 0) ? r : -1;
        }
        if (local >= 0) {
            atomicAdd(&s_hist[local], 1);
        }
    }
    __syncthreads();

    int32_t* hist_row = cta_hist + bid * num_local;
    for (int e = tid; e < num_local; e += kThreads) {
        hist_row[e] = s_hist[e];
    }

    // Parallel initialization of sorted_ids = numel and expert_ids = -1 (eliminates 2 torch.full launches)
    const int gtid = bid * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    for (int i = gtid; i < max_padded; i += gstride) {
        sorted_ids[i] = numel;
    }
    for (int i = gtid; i < max_blocks; i += gstride) {
        expert_ids[i] = -1;
    }
    gdc_launch_dependents();
}

__global__ __launch_bounds__(kThreads)
void prefill_align_pass2_prefix_scatter_kernel(
    const int32_t* __restrict__ cta_hist,     // [G, num_local]
    const int16_t* __restrict__ route_local,  // [numel]
    int32_t* __restrict__ sorted_ids,         // [max_padded]
    int32_t* __restrict__ expert_ids,         // [max_blocks]
    int32_t* __restrict__ num_padded_out,     // [1]
    int32_t numel,
    int32_t num_local,
    int32_t block_size,
    int32_t chunk
) {
    gdc_wait();
    extern __shared__ int32_t smem[];
    // Layout in dynamic SMEM:
    //   s_total[num_local]
    //   s_cta_prefix[num_local]
    //   s_start[num_local]
    //   s_warp_hist[kWarps * num_local]
    int32_t* s_total = smem;
    int32_t* s_cta_prefix = s_total + num_local;
    int32_t* s_start = s_cta_prefix + num_local;
    int32_t* s_warp_hist = s_start + num_local;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_ctas = gridDim.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 1. Reduce per-CTA histograms (L2-resident) to total counts and exclusive CTA prefix
    for (int e = tid; e < num_local; e += kThreads) {
        int32_t tot = 0;
        int32_t pref = 0;
        for (int b = 0; b < num_ctas; ++b) {
            int32_t c = cta_hist[b * num_local + e];
            if (b < bid) pref += c;
            tot += c;
        }
        s_total[e] = tot;
        s_cta_prefix[e] = pref;
    }
    __syncthreads();

    // 2. Exclusive prefix sum of padded expert counts (warp 0 handles up to 512 experts cleanly)
    __shared__ int32_t s_total_padded;
    if (warp_id == 0) {
        int32_t running = 0;
        for (int base = 0; base < num_local; base += 32) {
            int e = base + lane;
            int32_t padded = 0;
            if (e < num_local) {
                int32_t c = s_total[e];
                padded = ((c + block_size - 1) / block_size) * block_size;
            }
            int32_t val = padded;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int32_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
                if (lane >= off) val += up;
            }
            if (e < num_local) {
                s_start[e] = running + val - padded;
            }
            running += __shfl_sync(0xFFFFFFFFu, val, 31);
        }
        if (lane == 0) {
            s_total_padded = running;
        }
    }
    __syncthreads();

    // 3. CTA 0 writes num_padded and expert_ids block table
    if (bid == 0) {
        if (tid == 0) {
            *num_padded_out = s_total_padded;
        }
        for (int e = tid; e < num_local; e += kThreads) {
            int32_t b0 = s_start[e] / block_size;
            int32_t nb = (s_total[e] + block_size - 1) / block_size;
            for (int j = 0; j < nb; ++j) {
                expert_ids[b0 + j] = e;
            }
        }
    }

    // 4. Zero per-warp local histograms
    const int wh_size = kWarps * num_local;
    for (int i = tid; i < wh_size; i += kThreads) {
        s_warp_hist[i] = 0;
    }
    __syncthreads();

    // 5. Partition this CTA's contiguous slice [r_start, r_end) into 8 contiguous per-warp slices
    const int r_start = bid * chunk;
    const int r_end = min(r_start + chunk, numel);
    const int cta_len = max(0, r_end - r_start);
    const int warp_chunk = (cta_len + kWarps - 1) / kWarps;
    const int w_start = min(r_start + warp_id * warp_chunk, r_end);
    const int w_end = min(w_start + warp_chunk, r_end);

    int32_t* my_wh = s_warp_hist + warp_id * num_local;
    for (int pos = w_start; pos < w_end; pos += 32) {
        int r = pos + lane;
        int32_t local = (r < w_end) ? static_cast<int32_t>(route_local[r]) : -1;
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, local);
        if (local >= 0 && lane == (__ffs(peers) - 1)) {
            my_wh[local] += __popc(peers);
        }
    }
    __syncthreads();

    // 6. Exclusive prefix sum across warps 0..7 for each local expert -> exact starting write cursor
    for (int e = tid; e < num_local; e += kThreads) {
        int32_t cur = s_start[e] + s_cta_prefix[e];
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            int32_t c = s_warp_hist[w * num_local + e];
            s_warp_hist[w * num_local + e] = cur;
            cur += c;
        }
    }
    __syncthreads();

    // 7. Deterministic ascending scatter within each warp's contiguous sub-slice (zero atomics!)
    const uint32_t lt_mask = (1u << lane) - 1u;
    for (int pos = w_start; pos < w_end; pos += 32) {
        int r = pos + lane;
        int32_t local = (r < w_end) ? static_cast<int32_t>(route_local[r]) : -1;
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, local);
        int32_t base = (local >= 0) ? my_wh[local] : 0;
        __syncwarp();
        if (local >= 0) {
            int32_t rank = __popc(peers & lt_mask);
            sorted_ids[base + rank] = r;
            if (lane == (__ffs(peers) - 1)) {
                my_wh[local] = base + __popc(peers);
            }
        }
        __syncwarp();
    }
    gdc_launch_dependents();
}

}  // namespace

extern "C" {

int launch_prefill_align_fast(
    const void* topk_ids_ptr,
    const void* expert_map_ptr,
    const void* valid_rows_ptr,
    void* cta_hist_ptr,
    void* route_local_ptr,
    void* sorted_ids_ptr,
    void* expert_ids_ptr,
    void* num_padded_ptr,
    void* scatter_idx_ptr,
    int32_t numel,
    int32_t num_experts,
    int32_t num_local,
    int32_t block_size,
    int32_t max_padded,
    int32_t max_blocks,
    int32_t top_k,
    int32_t num_ctas,
    int32_t use_pdl,
    cudaStream_t stream
) {
    if (num_local <= 0 || num_local > kMaxLocalExperts || block_size <= 0 || num_ctas <= 0) {
        return -1;
    }
    const int32_t chunk = (numel + num_ctas - 1) / num_ctas;

    cudaLaunchConfig_t cfg1 = {};
    cfg1.gridDim = dim3(num_ctas, 1, 1);
    cfg1.blockDim = dim3(kThreads, 1, 1);
    cfg1.dynamicSmemBytes = 0;
    cfg1.stream = stream;
    cudaLaunchAttribute attr1[1];
    if (use_pdl) {
        attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr1[0].val.programmaticStreamSerializationAllowed = 1;
        cfg1.attrs = attr1;
        cfg1.numAttrs = 1;
    }

    cudaError_t err = cudaLaunchKernelEx(
        &cfg1,
        prefill_align_pass1_hist_kernel,
        static_cast<const int32_t*>(topk_ids_ptr),
        static_cast<const int32_t*>(expert_map_ptr),
        static_cast<const int32_t*>(valid_rows_ptr),
        static_cast<int32_t*>(cta_hist_ptr),
        static_cast<int16_t*>(route_local_ptr),
        static_cast<int32_t*>(sorted_ids_ptr),
        static_cast<int32_t*>(expert_ids_ptr),
        static_cast<int32_t*>(scatter_idx_ptr),
        numel, num_experts, num_local, max_padded, max_blocks, top_k, chunk
    );
    if (err != cudaSuccess) return 100 + static_cast<int>(err);

    const size_t smem2 = static_cast<size_t>((3 + kWarps) * num_local) * sizeof(int32_t);
    cudaLaunchConfig_t cfg2 = {};
    cfg2.gridDim = dim3(num_ctas, 1, 1);
    cfg2.blockDim = dim3(kThreads, 1, 1);
    cfg2.dynamicSmemBytes = smem2;
    cfg2.stream = stream;
    cudaLaunchAttribute attr2[1];
    if (use_pdl) {
        attr2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr2[0].val.programmaticStreamSerializationAllowed = 1;
        cfg2.attrs = attr2;
        cfg2.numAttrs = 1;
    }

    err = cudaLaunchKernelEx(
        &cfg2,
        prefill_align_pass2_prefix_scatter_kernel,
        static_cast<const int32_t*>(cta_hist_ptr),
        static_cast<const int16_t*>(route_local_ptr),
        static_cast<int32_t*>(sorted_ids_ptr),
        static_cast<int32_t*>(expert_ids_ptr),
        static_cast<int32_t*>(num_padded_ptr),
        numel, num_local, block_size, chunk
    );
    return (err == cudaSuccess) ? 0 : 200 + static_cast<int>(err);
}

}  // extern "C"
