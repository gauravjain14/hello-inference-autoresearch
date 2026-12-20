// Exact Hopper sm_90a block-32 FP8 WGMMA (128x192 persistent TMA + SMEM-staged FP32 scales).
//
// Computes out[M, N] (BF16) = act_quant(x[M, K]) @ W[N, K]^T with per-row, per-32-K UE8M0
// activation scales and per-32x32-block UE8M0 weight scales.
//
// Precision invariant: every 32-K block executes wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3
// with scale_d=0 (clearing Hopper's 22-bit internal WGMMA accumulator on every scale block), then
// promotes into full FP32 registers: acc_fp32 += d_wgmma * (sx[m, kb] * sw[n/32, kb]).
//
// PDL-ready: both kernels execute griddepcontrol.wait before reading inputs and
// griddepcontrol.launch_dependents on completion when launched with programmatic stream serialization.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void gdc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void gdc_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float pow2_ue8m0(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// ---------------------------------------------------------------------------
// Kernel 1: Vectorized BF16 [M, K] -> FP8 E4M3 [M, K] + UE8M0 [K/32, M]
// Exact match to k3_fp8_gemm.py _quant_rows / TileLang fast_round_scale.
// ---------------------------------------------------------------------------
__global__ void act_quant_bf16_to_fp8_ue8m0_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ sx_col,
    int M, int K, int stride_x
) {
    gdc_wait();
    const int num_kb = K >> 5;
    const int lane = threadIdx.x & 7;
    const int block_in_cta = threadIdx.x >> 3;
    const int g_block = blockIdx.x * 32 + block_in_cta;
    const int total_blocks = M * num_kb;
    if (g_block >= total_blocks) return;

    const int row = g_block / num_kb;
    const int kb = g_block - row * num_kb;
    const int k_base = (kb << 5) + (lane << 2);

    const uint2 raw = *reinterpret_cast<const uint2*>(x + static_cast<int64_t>(row) * stride_x + k_base);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);

    const uint32_t subwarp_mask = 0xffu << (threadIdx.x & 24);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(subwarp_mask, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(subwarp_mask, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(subwarp_mask, amax, 4, 8));
    amax = fmaxf(amax, 1e-4f);

    constexpr float kInv448 = 1.0f / 448.0f;
    const uint32_t bits = __float_as_uint(amax * kInv448);
    const uint32_t e = ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1u : 0u);
    const float inv_scale = __uint_as_float((254u - e) << 23);

    auto clamp448 = [](float v) -> float { return fminf(fmaxf(v, -448.0f), 448.0f); };
    uint32_t packed = 0;
    uint8_t* p = reinterpret_cast<uint8_t*>(&packed);
    p[0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamp448(f0.x * inv_scale), __NV_SATFINITE, __NV_E4M3));
    p[1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamp448(f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
    p[2] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamp448(f1.x * inv_scale), __NV_SATFINITE, __NV_E4M3));
    p[3] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamp448(f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
    *reinterpret_cast<uint32_t*>(q + static_cast<int64_t>(row) * K + k_base) = packed;

    if (lane == 0) {
        sx_col[static_cast<int64_t>(kb) * M + row] = static_cast<uint8_t>(e);
    }
    gdc_launch_dependents();
}

// ---------------------------------------------------------------------------
// SM90 PTX primitives (TMA, mbarrier, reg realloc, WGMMA m64n192k32 E4M3)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <uint32_t RegCount>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount));
}

template <uint32_t RegCount>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount));
}

__device__ __forceinline__ void bar_sync_128(int bar_id) {
    asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t phase) {
    uint32_t addr = smem_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra.uni DONE;\n"
        "bra.uni LAB_WAIT;\n"
        "DONE:\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* dst_smem, const CUtensorMap* tma_desc, uint64_t* bar, int32_t c0, int32_t c1
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(smem_u32(dst_smem)), "l"(tma_desc), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(uint32_t smem_addr) {
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((smem_addr & 0x3ffffu) >> 4);
    desc |= (static_cast<uint64_t>(1024u >> 4) << 32);  // SBO = 1024 bytes (128B swizzle)
    desc |= (1ULL << 62);                                // layout = 128B swizzle
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_m64n192k32_e4m3_zero(float (&d)[96], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
        "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
        "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, "
        "%96, %97, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "l"(desc_a), "l"(desc_b));
}

__device__ __forceinline__ void decode_tile_swizzled(int tile_idx, int num_m_tiles, int num_n_tiles, int& tm, int& tn) {
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_n_tiles;
    const int group_id = tile_idx / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m_tiles - first_m, GROUP_M);
    const int in_group = tile_idx - group_id * num_pid_in_group;
    tm = first_m + (in_group % group_size_m);
    tn = in_group / group_size_m;
}

__device__ __forceinline__ void promote_n192(
    float (&acc)[96], const float (&d)[96], float sa0, float sa1, const float (&sb)[6]
) {
    #pragma unroll
    for (int jn = 0; jn < 6; ++jn) {
        const float sc0 = sa0 * sb[jn];
        const float sc1 = sa1 * sb[jn];
        const int base = jn * 16;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int o = base + b * 4;
            acc[o + 0] = fmaf(d[o + 0], sc0, acc[o + 0]);
            acc[o + 1] = fmaf(d[o + 1], sc0, acc[o + 1]);
            acc[o + 2] = fmaf(d[o + 2], sc1, acc[o + 2]);
            acc[o + 3] = fmaf(d[o + 3], sc1, acc[o + 3]);
        }
    }
}

__device__ __forceinline__ void store_tile_64x192(
    const float (&acc)[96], __nv_bfloat16* sC_wg, __nv_bfloat16* out,
    int M, int N, int m_base, int n_base, int wg_id, int tid_in_wg
) {
    constexpr int BN = 192;
    constexpr int STRIDE = 200;
    const int warp_id = tid_in_wg >> 5, lane_id = tid_in_wg & 31;
    const int group_id = lane_id >> 2, t_in_g = lane_id & 3;
    const int r0 = warp_id * 16 + group_id, r1 = r0 + 8;

    #pragma unroll
    for (int b = 0; b < 24; ++b) {
        const int c = b * 8 + t_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sC_wg[r0 * STRIDE + c]) = __floats2bfloat162_rn(acc[b * 4 + 0], acc[b * 4 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&sC_wg[r1 * STRIDE + c]) = __floats2bfloat162_rn(acc[b * 4 + 2], acc[b * 4 + 3]);
    }
    bar_sync_128(wg_id + 1);

    const bool full_n = (n_base + BN <= N);
    const bool aligned_out = ((reinterpret_cast<uintptr_t>(out + n_base) & 15u) == 0u) && ((N & 7) == 0);
    constexpr int kChunksPerRow = BN / 8;  // 24
    constexpr int kTotalChunks = 64 * kChunksPerRow;
    #pragma unroll
    for (int idx = tid_in_wg; idx < kTotalChunks; idx += 128) {
        const int r = idx / kChunksPerRow;
        const int col8 = (idx - r * kChunksPerRow) * 8;
        const int gm = m_base + r;
        const int g_col = n_base + col8;
        if (gm < M) {
            if (full_n && aligned_out) {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * N + g_col) =
                    *reinterpret_cast<const uint4*>(&sC_wg[r * STRIDE + col8]);
            } else if (g_col + 8 <= N && ((reinterpret_cast<uintptr_t>(out + g_col) & 15u) == 0u) && ((N & 7) == 0)) {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * N + g_col) =
                    *reinterpret_cast<const uint4*>(&sC_wg[r * STRIDE + col8]);
            } else {
                for (int j = 0; j < 8; ++j) {
                    if (g_col + j < N) {
                        out[static_cast<int64_t>(gm) * N + g_col + j] = sC_wg[r * STRIDE + col8 + j];
                    }
                }
            }
        }
    }
    bar_sync_128(wg_id + 1);
}

// ---------------------------------------------------------------------------
// Kernel 2: Persistent 128x192 Block-32 FP8 WGMMA (4-stage TMA + SMEM scales)
// ---------------------------------------------------------------------------
template <int STAGES>
struct Smem128x192 {
    alignas(1024) uint8_t sA[STAGES][128 * 128];
    alignas(1024) uint8_t sB[STAGES][192 * 128];
    alignas(128) float sSx[STAGES][4][128];
    alignas(128) float sSw[STAGES][4][6];
    alignas(128) __nv_bfloat16 sC[2][64 * 200];
    alignas(8) uint64_t full_bar[STAGES];
    alignas(8) uint64_t empty_bar[STAGES];
};

template <int STAGES>
__global__ __launch_bounds__(384, 1)
void block32_fp8_wgmma_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const uint8_t* __restrict__ sx_col,
    const uint8_t* __restrict__ sw_row,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<Smem128x192<STAGES>*>(smem_raw);
    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int tid_in_wg = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&smem.full_bar[s], 128);
            mbarrier_init(&smem.empty_bar[s], 256);
        }
        fence_mbarrier_init_cluster();
    }
    __syncthreads();
    gdc_wait();

    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = (N + 191) / 192;
    const int total_tiles = num_m_tiles * num_n_tiles;
    const int num_k_stages = (K + 127) >> 7;
    const int num_kb = K >> 5;
    const int num_nb = (N + 31) >> 5;

    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        int stage = 0;
        int issued = 0;
        uint32_t empty_phase = 1;
        constexpr uint32_t kTxBytes = 128 * 128 + 192 * 128;
        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
            int tm, tn;
            decode_tile_swizzled(tile_idx, num_m_tiles, num_n_tiles, tm, tn);
            const int m_coord = tm << 7;
            const int n_coord = tn * 192;
            const int nb0 = n_coord >> 5;
            const int gm = m_coord + tid_in_wg;
            const bool vm = (gm < M);
            for (int ks = 0; ks < num_k_stages; ++ks) {
                if (issued >= STAGES) {
                    mbarrier_wait_parity(&smem.empty_bar[stage], empty_phase);
                }
                const int k_coord = ks << 7;
                const int kb0 = ks << 2;
                if (tid_in_wg == 0) {
                    mbarrier_expect_tx(&smem.full_bar[stage], kTxBytes);
                    tma_load_2d(smem.sA[stage], &tma_a, &smem.full_bar[stage], k_coord, m_coord);
                    tma_load_2d(smem.sB[stage], &tma_b, &smem.full_bar[stage], k_coord, n_coord);
                }
                #pragma unroll
                for (int k_sub = 0; k_sub < 4; ++k_sub) {
                    const int kb = kb0 + k_sub;
                    smem.sSx[stage][k_sub][tid_in_wg] =
                        (vm && kb < num_kb) ? pow2_ue8m0(sx_col[static_cast<int64_t>(kb) * M + gm]) : 0.0f;
                }
                if (tid_in_wg < 24) {
                    const int k_sub = tid_in_wg / 6;
                    const int jn = tid_in_wg - k_sub * 6;
                    const int kb = kb0 + k_sub;
                    const int nb = nb0 + jn;
                    smem.sSw[stage][k_sub][jn] =
                        (nb < num_nb && kb < num_kb) ? pow2_ue8m0(sw_row[static_cast<int64_t>(nb) * num_kb + kb]) : 0.0f;
                }
                mbarrier_arrive(&smem.full_bar[stage]);
                ++issued;
                if (++stage == STAGES) {
                    stage = 0;
                    empty_phase ^= 1u;
                }
            }
        }
    } else {
        warpgroup_reg_alloc<232>();
        const int warp_id = tid_in_wg >> 5;
        const int lane_id = tid_in_wg & 31;
        const int group_id = lane_id >> 2;
        const int smem_r0 = wg_id * 64 + warp_id * 16 + group_id;
        const int smem_r1 = smem_r0 + 8;
        const uint64_t desc_a0 = make_wgmma_desc_sw128(smem_u32(smem.sA[0] + wg_id * (64 * 128)));
        const uint64_t desc_b0 = make_wgmma_desc_sw128(smem_u32(smem.sB[0]));
        constexpr uint64_t kStageStrideA = (128ULL * 128ULL) >> 4;
        constexpr uint64_t kStageStrideB = (192ULL * 128ULL) >> 4;
        int stage = 0;
        uint32_t full_phase = 0;
        float d[96];
        #pragma unroll
        for (int i = 0; i < 96; ++i) d[i] = 0.0f;

        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
            int tm, tn;
            decode_tile_swizzled(tile_idx, num_m_tiles, num_n_tiles, tm, tn);
            const int m_base = (tm << 7) + wg_id * 64;
            const int n_base = tn * 192;
            float acc[96];
            #pragma unroll
            for (int i = 0; i < 96; ++i) acc[i] = 0.0f;
            const int full_stages = K >> 7;
            for (int ks = 0; ks < num_k_stages; ++ks) {
                mbarrier_wait_parity(&smem.full_bar[stage], full_phase);
                const uint64_t da = desc_a0 + static_cast<uint64_t>(stage) * kStageStrideA;
                const uint64_t db = desc_b0 + static_cast<uint64_t>(stage) * kStageStrideB;
                const int limit = (ks < full_stages) ? 4 : (num_kb - (ks << 2));
                #pragma unroll
                for (int k_sub = 0; k_sub < 4; ++k_sub) {
                    if (ks == full_stages && k_sub >= limit) break;
                    wgmma_fence();
                    wgmma_m64n192k32_e4m3_zero(d, da + (k_sub << 1), db + (k_sub << 1));
                    wgmma_commit_group();
                    const float sa0 = smem.sSx[stage][k_sub][smem_r0];
                    const float sa1 = smem.sSx[stage][k_sub][smem_r1];
                    const float sb[6] = {
                        smem.sSw[stage][k_sub][0], smem.sSw[stage][k_sub][1], smem.sSw[stage][k_sub][2],
                        smem.sSw[stage][k_sub][3], smem.sSw[stage][k_sub][4], smem.sSw[stage][k_sub][5]
                    };
                    wgmma_wait_group<0>();
                    if (k_sub == limit - 1) {
                        mbarrier_arrive(&smem.empty_bar[stage]);
                    }
                    promote_n192(acc, d, sa0, sa1, sb);
                }
                if (++stage == STAGES) {
                    stage = 0;
                    full_phase ^= 1u;
                }
            }
            store_tile_64x192(acc, smem.sC[wg_id], out, M, N, m_base, n_base, wg_id, tid_in_wg);
        }
    }
    gdc_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 3: Vectorized 128-bit FP8 E4M3 + UE8M0 [32x32] -> BF16 weight dequant
// Zero-division 2D grid, PDL-ready, zero persistent HBM weight cache bloat.
// ---------------------------------------------------------------------------
__global__ void dequant_weight_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sw_row,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    gdc_wait();
    const int k_vec = K >> 4;  // 16 elements per thread (half of one 32-element scale block)
    const int kv = blockIdx.x * 32 + threadIdx.x;
    const int n = blockIdx.y * 8 + threadIdx.y;
    if (n >= N || kv >= k_vec) return;

    const int nb = n >> 5;
    const int kb = kv >> 1;
    const int num_kb = K >> 5;
    const float sc = pow2_ue8m0(sw_row[static_cast<int64_t>(nb) * num_kb + kb]);

    const int64_t off = (static_cast<int64_t>(n) * k_vec + kv) << 4;
    const uint4 raw = *reinterpret_cast<const uint4*>(w + off);
    const __nv_fp8x2_storage_t* p2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw);
    __nv_bfloat162 o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(p2[i], __NV_E4M3);
        const float2 f2 = __half22float2(h2);
        o[i] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + off);
    dst[0] = *reinterpret_cast<const uint4*>(&o[0]);
    dst[1] = *reinterpret_cast<const uint4*>(&o[4]);
    gdc_launch_dependents();
}

int build_tma_2d(CUtensorMap* out_map, const void* ptr, int rows, int cols, uint32_t box_rows) {
    cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols)};
    cuuint32_t box_dim[2] = {128u, box_rows};
    cuuint32_t elem_strides[2] = {1u, 1u};
    return static_cast<int>(cuTensorMapEncodeTiled(
        out_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        global_dim, global_strides, box_dim, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

}  // namespace

extern "C" {

int launch_act_quant_bf16_to_fp8_ue8m0(
    const void* x_ptr, void* q_ptr, void* sx_col_ptr,
    int M, int K, int stride_x, int use_pdl, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return -1;
    const int total_blocks = M * (K >> 5);
    const int grid_x = (total_blocks + 31) / 32;
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid_x);
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, act_quant_bf16_to_fp8_ue8m0_kernel,
        static_cast<const __nv_bfloat16*>(x_ptr),
        static_cast<uint8_t*>(q_ptr),
        static_cast<uint8_t*>(sx_col_ptr),
        M, K, stride_x));
}

int launch_block32_fp8_wgmma(
    const void* q_x_ptr, const void* sx_col_ptr,
    const void* w_ptr, const void* sw_row_ptr, void* out_ptr,
    int M, int N, int K, int num_sms, int use_pdl, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    CUtensorMap ta, tb;
    if (int r = build_tma_2d(&ta, q_x_ptr, M, K, 128u)) return 1000 + r;
    if (int r = build_tma_2d(&tb, w_ptr, N, K, 192u)) return 2000 + r;

    constexpr size_t kSmem = sizeof(Smem128x192<4>);
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaError_t err = cudaFuncSetAttribute(
            block32_fp8_wgmma_kernel<4>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem));
        if (err != cudaSuccess) return static_cast<int>(err);
        s_attr_set = true;
    }

    const int tiles = ((M + 127) / 128) * ((N + 191) / 192);
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(tiles < num_sms ? tiles : num_sms);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, block32_fp8_wgmma_kernel<4>,
        ta, tb,
        static_cast<const uint8_t*>(sx_col_ptr),
        static_cast<const uint8_t*>(sw_row_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, K));
}

int launch_dequant_weight_fp8_to_bf16(
    const void* w_ptr, const void* sw_row_ptr, void* out_ptr,
    int N, int K, int use_pdl, cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    const int k_vec = K >> 4;
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((k_vec + 31) / 32, (N + 7) / 8);
    cfg.blockDim = dim3(32, 8);
    cfg.stream = stream;
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, dequant_weight_fp8_to_bf16_kernel,
        static_cast<const uint8_t*>(w_ptr),
        static_cast<const uint8_t*>(sw_row_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        N, K));
}

}  // extern "C"
