"""Hopper SM90 warp-specialized TMA + WGMMA FP8 MoE prefill pipeline for Qwen4.

Replaces the generic 4-warp Triton tl.dot stand-in (qwen4/moe.py) and PyTorch argsort
route alignment for prefill token counts (T > MAX_DECODE_ROWS, or any T >= 1 when called
directly) with a zero-host-sync, CUDA-graph-capturable, PDL-ready SM90a pipeline:

1. Dense cuBLAS BF16 GEMMs for router logits ([T, 256]) and merged shared-expert gate+up
   ([T, 1024], via Qwen4MLP.gate_up_weight).
2. Packed BF16-ordered uint32 warp router top-8 + softmax renorm using Hopper
   ``__reduce_max_sync`` (``qwen4_router_topk_kernel``, 1 warp/token, parallel 8-lane
   softmax and coalesced output writes) + vectorized 128-bit ``uint4`` group-128 FP8 input
   quant, shared_expert_gate dot + BF16 sigmoid, and shared-expert SwiGLU
   (``qwen4_quant_shswiglu_kernel``, 256 threads/CTA).
3. Dense cuBLAS BF16 GEMM for shared-expert down projection ([T, 2048]).
4. Deterministic 3-kernel ``__match_any_sync`` GPU histogram route-align (``align_hist``,
   ``align_scan``, ``align_scatter``): zero atomics, zero host syncs, fixed padded capacity
   depending only on T, bit-identical to stable argsort ordering, also emitting coalesced
   ``inv_perm`` and ``topk_w_sorted``.
5. Hopper SM90 warp-specialized TMA + WGMMA W13 grouped GEMM (``wgmma.m64n128k32.f32.e4m3.e4m3``,
   double-buffered per-tile SMEM scale preloads via 16B ``cp.async.cg``, precomputed row
   pointers, fused BF16-rounded SwiGLU + single-pass group-128 FP8 quant epilogue, and async
   SWIZZLE_128B 2D TMA store):
   - T <= 2048: ``BM = 64`` (minimizes expert padding when routes/expert <= 64).
   - T > 2048:  ``BM = 128`` (2 consumer WGs share B_gate & B_up, doubling L2 weight reuse,
     zero cross-WG epilogue sync, zero register spills).
6. Hopper SM90 warp-specialized TMA + WGMMA W2 grouped GEMM (``m64n128k32``, WG2
   double-buffered SMEM preloading of ``aq_scale``, ``w2_scale``, and ``topk_w_sorted`` for
   zero global loads in consumers, and async SWIZZLE_128B 2D TMA store to ``down_sorted``):
   - T <= 2048: ``BM = 64, BN = 256`` (STAGES = 4, ``wait_group 1`` ping-pong).
   - T > 2048:  ``BM = 128, BN = 256`` (STAGES = 3, N_TILES = 8, cutting ``aq`` L2 reads 2x).
7. Vectorized ``combine_routes_shared``: deterministic slot-ordered FP32 sum of 8 routes
   gathered via ``inv_perm``, rounded to BF16, fused with BF16-rounded gated shared-expert output.

Controlled by ``RESIN_QWEN4_MOE_PREFILL``: ``"reference"`` (default) or ``"fused"``.
"""

from __future__ import annotations

import ctypes
import os
import struct
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

HIDDEN, EXPERTS, INTER, TOPK, GROUP = 2048, 256, 512, 8, 128
FP8_MAX = 448.0
BM_SMALL = 64
BM_LARGE = 128
BM_LARGE_THRESHOLD = 2048
NUM_ALIGN_CTAS = 64
ALIGN_WARPS_PER_CTA = 4
ALIGN_TOTAL_WARPS = NUM_ALIGN_CTAS * ALIGN_WARPS_PER_CTA  # 256

MODE_ENV = "RESIN_QWEN4_MOE_PREFILL"
MODES = ("reference", "fused")

# Dynamic SMEM sizes (must match layouts in _CUDA_SRC; +1024 for runtime 1024B alignment).
_W13_BM64_SMEM_BYTES = 205184 + 1024
_W2_BM64_SMEM_BYTES = 200832 + 1024
_W13_BM128_SMEM_BYTES = 229760 + 1024
_W2_BM128_SMEM_BYTES = 186496 + 1024


def prefill_mode() -> str:
    """The MoE prefill path chosen by RESIN_QWEN4_MOE_PREFILL (default: 'reference'); unknown values are errors."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


def select_block_m(rows: int) -> int:
    """Row tile size chosen purely from T (graph-invariant)."""
    if rows < 0:
        raise ValueError(f"rows must be non-negative, got {rows}")
    return BM_LARGE if rows > BM_LARGE_THRESHOLD else BM_SMALL


_CUDA_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

struct alignas(64) TmaDesc {
    uint64_t data[16];
};

__device__ __forceinline__ void pdl_wait(int pdl) {
#if __CUDA_ARCH__ >= 900
    if (pdl) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
    (void)pdl;
#endif
}

__device__ __forceinline__ void pdl_trigger(int pdl) {
#if __CUDA_ARCH__ >= 900
    if (pdl) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
    (void)pdl;
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t x) {
    return __uint_as_float(((uint32_t)x) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint16_t y;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float lo, float hi) {
    uint32_t y;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(y) : "f"(lo), "f"(hi));
    return y;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float lo, float hi) {
    uint16_t y;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(y) : "f"(lo), "f"(hi));
    return y;
}

__device__ __forceinline__ float round_bf16(float x) {
    return bf16_to_f32(f32_to_bf16_rn(x));
}

__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t h, bool& bad) {
    uint16_t abs_h = h & 0x7FFFu;
    if (abs_h > 0x7F80u || h == 0x7F80u) {
        bad = true;
        return 0u;
    }
    if (abs_h == 0u) h = 0u;  // canonicalize -0.0 == +0.0
    return (h & 0x8000u) ? (uint16_t)(~h) : (uint16_t)(h ^ 0x8000u);
}

__device__ __forceinline__ float ord_to_f32(uint16_t ord) {
    uint16_t h = (ord & 0x8000u) ? (uint16_t)(ord ^ 0x8000u) : (uint16_t)(~ord);
    return bf16_to_f32(h);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_addr), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t smem_addr, const void* gmem_ptr, int valid_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(valid_bytes) : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_4_pred(uint32_t smem_addr, const void* gmem_ptr, int valid_bytes) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(valid_bytes) : "memory"
    );
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_addr) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_addr, const void* tma_desc, uint32_t mbar_addr,
    int32_t c0, int32_t c1, int32_t c2
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5}], [%2];\n"
        :: "r"(smem_addr), "l"(tma_desc), "r"(mbar_addr),
           "r"(c0), "r"(c1), "r"(c2)
        : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_addr, const void* tma_desc, uint32_t mbar_addr,
    int32_t c0, int32_t c1
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(smem_addr), "l"(tma_desc), "r"(mbar_addr),
           "r"(c0), "r"(c1)
        : "memory"
    );
}

__device__ __forceinline__ void tma_store_2d(
    const void* tma_desc, uint32_t smem_addr, int32_t c0, int32_t c1
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%2, %3}], [%1];\n"
        :: "l"(tma_desc), "r"(smem_addr), "r"(c0), "r"(c1)
        : "memory"
    );
}

__device__ __forceinline__ uint64_t make_smem_desc_128b(uint32_t smem_addr) {
    uint64_t desc = (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
    desc |= (1ULL << 16);
    desc |= (64ULL << 32);
    desc |= (1ULL << 62);
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k32_e4m3(float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

__device__ __forceinline__ void promote64(float acc[64], const float d[64], float sc0, float sc1) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc[4 * j + 0] = fmaf(d[4 * j + 0], sc0, acc[4 * j + 0]);
        acc[4 * j + 1] = fmaf(d[4 * j + 1], sc0, acc[4 * j + 1]);
        acc[4 * j + 2] = fmaf(d[4 * j + 2], sc1, acc[4 * j + 2]);
        acc[4 * j + 3] = fmaf(d[4 * j + 3], sc1, acc[4 * j + 3]);
    }
}

__device__ __forceinline__ void wgmma_k128_n128(float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    wgmma_m64n128k32_e4m3<0>(d, desc_a + 0ULL, desc_b + 0ULL);
    wgmma_m64n128k32_e4m3<1>(d, desc_a + 2ULL, desc_b + 2ULL);
    wgmma_m64n128k32_e4m3<1>(d, desc_a + 4ULL, desc_b + 4ULL);
    wgmma_m64n128k32_e4m3<1>(d, desc_a + 6ULL, desc_b + 6ULL);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

// ============================================================================
// Stage 1a: Packed BF16-ordered uint32 warp router top-8 + softmax renorm
// Grid: (ceil(T / 8),), Block: 256 threads (8 warps = 8 tokens per CTA)
// Uses Hopper __reduce_max_sync and parallel 8-lane softmax + coalesced writes.
// ============================================================================
struct RouterTopkParams {
    uint64_t router_logits;  // [T, 256] bf16
    uint64_t topk_ids;       // [T, 8] i32
    uint64_t topk_w;         // [T, 8] f32
    int32_t T;
    int32_t pdl;
};

extern "C" __global__ void __launch_bounds__(256) qwen4_router_topk_kernel(const RouterTopkParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;

    pdl_wait(p.pdl);

    if (t < p.T) {
        // Coalesced 16-byte load: each lane loads 8 consecutive BF16 logits (256 = 32 * 8).
        const uint4 raw = reinterpret_cast<const uint4*>(p.router_logits)[(int64_t)t * 32 + lane];
        const uint16_t hs[8] = {
            (uint16_t)(raw.x & 0xFFFFu), (uint16_t)(raw.x >> 16),
            (uint16_t)(raw.y & 0xFFFFu), (uint16_t)(raw.y >> 16),
            (uint16_t)(raw.z & 0xFFFFu), (uint16_t)(raw.z >> 16),
            (uint16_t)(raw.w & 0xFFFFu), (uint16_t)(raw.w >> 16),
        };
        bool lane_bad = false;
        const int base_idx = lane * 8;
        uint32_t pk[8];
        uint32_t cur_p = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t ord = bf16_to_ord(hs[j], lane_bad);
            // Higher logit wins; on exact tie, lower expert index has higher (256 - idx) in [1, 256] (> 0 sentinel).
            uint32_t v = ((uint32_t)ord << 9) | (uint32_t)(256 - (base_idx + j));
            pk[j] = v;
            cur_p = (v > cur_p) ? v : cur_p;
        }
        const bool any_bad = (__ballot_sync(0xFFFFFFFFu, lane_bad) != 0u);
        uint32_t my_win = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t best = __reduce_max_sync(0xFFFFFFFFu, cur_p);
            if (lane == k) my_win = best;
            const int win_idx = 256 - (int)(best & 0x1FFu);
            if ((win_idx >> 3) == lane && k < 7) {
                pk[win_idx & 7] = 0u;
                cur_p = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    cur_p = (pk[j] > cur_p) ? pk[j] : cur_p;
                }
            }
        }
        // Softmax normalization factor Z cancels under norm_topk_prob=True; compute exp on top-8 only.
        float my_val = (lane < 8) ? ord_to_f32((uint16_t)(my_win >> 9)) : 0.0f;
        const float peak = __shfl_sync(0xFFFFFFFFu, my_val, 0);
        float my_exp = (lane < 8) ? __expf(my_val - peak) : 0.0f;
        float wsum = my_exp;
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
        if (lane < 8) {
            const bool bad_w = any_bad || !(wsum > 0.0f && isfinite(wsum));
            const float nan_f = __int_as_float(0x7fc00000);
            reinterpret_cast<int*>(p.topk_ids)[(int64_t)t * 8 + lane] = 256 - (int)(my_win & 0x1FFu);
            reinterpret_cast<float*>(p.topk_w)[(int64_t)t * 8 + lane] = bad_w ? nan_f : __fdiv_rn(my_exp, wsum);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) pdl_trigger(p.pdl);
}

// ============================================================================
// Stage 1b: Vectorized group-128 FP8 input quant + shared_gate dot + shared SwiGLU
// Grid: (T,), Block: 256 threads (16 half-warps = 16 groups of 128, 128-bit uint4 loads)
// ============================================================================
struct QuantShSwigluParams {
    uint64_t hidden;         // [T, 2048] bf16
    uint64_t shared_gate_w;  // [1, 2048] bf16
    uint64_t sh_gate_up;     // [T, 1024] bf16
    uint64_t xq;             // [T, 2048] e4m3
    uint64_t xs;             // [T, 16] f32
    uint64_t sh_act;         // [T, 512] bf16
    uint64_t sh_gate_sig;    // [T] bf16
    int32_t T;
    int32_t pdl;
};

extern "C" __global__ void __launch_bounds__(256) qwen4_quant_shswiglu_kernel(const QuantShSwigluParams p) {
    const int t = blockIdx.x;
    if (t >= p.T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = tid >> 4;      // 0..15
    const int glane = tid & 15;      // 0..15 (16 threads * 8 elems = 128)

    // Preload immutable weight (shared_gate_w) via 128-bit uint4 before PDL wait.
    const uint4 sg_w = reinterpret_cast<const uint4*>(p.shared_gate_w)[tid];
    const float w0 = bf16_to_f32((uint16_t)(sg_w.x & 0xFFFFu));
    const float w1 = bf16_to_f32((uint16_t)(sg_w.x >> 16));
    const float w2 = bf16_to_f32((uint16_t)(sg_w.y & 0xFFFFu));
    const float w3 = bf16_to_f32((uint16_t)(sg_w.y >> 16));
    const float w4 = bf16_to_f32((uint16_t)(sg_w.z & 0xFFFFu));
    const float w5 = bf16_to_f32((uint16_t)(sg_w.z >> 16));
    const float w6 = bf16_to_f32((uint16_t)(sg_w.w & 0xFFFFu));
    const float w7 = bf16_to_f32((uint16_t)(sg_w.w >> 16));

    pdl_wait(p.pdl);

    __shared__ float s_sg_dot[8];

    const uint4 xr = reinterpret_cast<const uint4*>(p.hidden)[(int64_t)t * 256 + tid];
    const float x0 = bf16_to_f32((uint16_t)(xr.x & 0xFFFFu));
    const float x1 = bf16_to_f32((uint16_t)(xr.x >> 16));
    const float x2 = bf16_to_f32((uint16_t)(xr.y & 0xFFFFu));
    const float x3 = bf16_to_f32((uint16_t)(xr.y >> 16));
    const float x4 = bf16_to_f32((uint16_t)(xr.z & 0xFFFFu));
    const float x5 = bf16_to_f32((uint16_t)(xr.z >> 16));
    const float x6 = bf16_to_f32((uint16_t)(xr.w & 0xFFFFu));
    const float x7 = bf16_to_f32((uint16_t)(xr.w >> 16));

    float dot = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, fmaf(x3, w3,
                fmaf(x4, w4, fmaf(x5, w5, fmaf(x6, w6, x7 * w7)))))));
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
        fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7)))
    );
    // Half-warp reduction for group-128 amax, full-warp reduction for shared_gate dot.
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
    if (lane == 0) s_sg_dot[warp] = dot;

    const float amax_clamped = fmaxf(amax, 1e-10f);
    const float scale = __fdiv_rn(amax_clamped, 448.0f);
    const float inv_scale = __fdiv_rn(448.0f, amax_clamped);
    uint2 qout;
    const uint16_t p01 = f32x2_to_e4m3x2_rn(
        fminf(fmaxf(x0 * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(x1 * inv_scale, -448.0f), 448.0f)
    );
    const uint16_t p23 = f32x2_to_e4m3x2_rn(
        fminf(fmaxf(x2 * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(x3 * inv_scale, -448.0f), 448.0f)
    );
    const uint16_t p45 = f32x2_to_e4m3x2_rn(
        fminf(fmaxf(x4 * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(x5 * inv_scale, -448.0f), 448.0f)
    );
    const uint16_t p67 = f32x2_to_e4m3x2_rn(
        fminf(fmaxf(x6 * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(x7 * inv_scale, -448.0f), 448.0f)
    );
    qout.x = (uint32_t)p01 | (((uint32_t)p23) << 16);
    qout.y = (uint32_t)p45 | (((uint32_t)p67) << 16);
    reinterpret_cast<uint2*>(p.xq)[(int64_t)t * 256 + tid] = qout;
    if (glane == 0) {
        reinterpret_cast<float*>(p.xs)[(int64_t)t * 16 + group] = scale;
    }

    // Vectorized 32-bit (2x BF16) shared-expert SwiGLU (256 threads * 2 = 512 cols).
    const uint32_t* sh_row32 = reinterpret_cast<const uint32_t*>(p.sh_gate_up) + (int64_t)t * 512;
    const uint32_t gr = sh_row32[tid];
    const uint32_t ur = sh_row32[256 + tid];
    const float g0 = bf16_to_f32((uint16_t)(gr & 0xFFFFu));
    const float g1 = bf16_to_f32((uint16_t)(gr >> 16));
    const float u0 = bf16_to_f32((uint16_t)(ur & 0xFFFFu));
    const float u1 = bf16_to_f32((uint16_t)(ur >> 16));
    const float s0 = round_bf16(__fdividef(g0, 1.0f + __expf(-g0))) * u0;
    const float s1 = round_bf16(__fdividef(g1, 1.0f + __expf(-g1))) * u1;
    reinterpret_cast<uint32_t*>(p.sh_act)[(int64_t)t * 256 + tid] = f32x2_to_bf16x2_rn(s0, s1);

    __syncthreads();
    if (warp == 0) {
        float sg_total = (lane < 8) ? s_sg_dot[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sg_total += __shfl_xor_sync(0xFFFFFFFFu, sg_total, off);
        }
        if (lane == 0) {
            float logit = round_bf16(sg_total);
            float sig = __fdiv_rn(1.0f, 1.0f + expf(-logit));
            reinterpret_cast<uint16_t*>(p.sh_gate_sig)[t] = f32_to_bf16_rn(sig);
            pdl_trigger(p.pdl);
        }
    }
}

// ============================================================================
// Stage 2: Deterministic 3-kernel __match_any_sync GPU histogram route-align
// 64 CTAs x 4 warps = 256 warps; also emits coalesced inv_perm & topk_w_sorted.
// ============================================================================
struct AlignParams {
    uint64_t topk_ids;      // [routes] i32
    uint64_t topk_w;        // [routes] f32
    uint64_t warp_hist;     // [256, 256] i32
    uint64_t expert_start;  // [256] i32
    uint64_t sorted_ids;    // [capacity] i32
    uint64_t inv_perm;      // [routes] i32
    uint64_t topk_w_sorted; // [capacity] f32
    uint64_t expert_ids;    // [max_blocks] i32
    uint64_t padded_rows;   // [1] i32
    int32_t routes;
    int32_t bm_shift;
    int32_t pdl;
    int32_t _pad;
};

extern "C" __global__ void __launch_bounds__(128) align_hist_kernel(const AlignParams p) {
    const int tid = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int warp_id = blockIdx.x * 4 + warp_in_cta;

    __shared__ int s_hist[4][256];
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
        s_hist[warp_in_cta][i] = 0;
    }
    __syncwarp();

    pdl_wait(p.pdl);

    const int chunk = (p.routes + 255) >> 8;
    const int r_start = warp_id * chunk;
    const int r_end = (r_start + chunk < p.routes) ? (r_start + chunk) : p.routes;
    const int* ids = reinterpret_cast<const int*>(p.topk_ids);

    for (int base = r_start; base < r_end; base += 32) {
        const int r = base + lane;
        const bool active = (r < r_end);
        const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
        if (active) {
            const int e = ids[r];
            const uint32_t peer_mask = __match_any_sync(active_mask, e);
            const int leader = __ffs(peer_mask) - 1;
            if (lane == leader) {
                s_hist[warp_in_cta][e] += __popc(peer_mask);
            }
        }
        __syncwarp();
    }

    int* out_row = reinterpret_cast<int*>(p.warp_hist) + warp_id * 256;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
        out_row[i] = s_hist[warp_in_cta][i];
    }
    __syncthreads();
    if (tid == 0) pdl_trigger(p.pdl);
}

extern "C" __global__ void __launch_bounds__(1024) align_scan_kernel(const AlignParams p) {
    const int tid = threadIdx.x;
    const int e = tid & 255;
    const int seg = tid >> 8;  // 0..3 (4 threads/expert scan 64 warps each)

    pdl_wait(p.pdl);

    int* wh = reinterpret_cast<int*>(p.warp_hist);
    const int w_lo = seg * 64;
    int seg_sum = 0;
    #pragma unroll 4
    for (int w = 0; w < 64; ++w) {
        seg_sum += wh[(w_lo + w) * 256 + e];
    }
    __shared__ int s_seg[4][256];
    s_seg[seg][e] = seg_sum;
    __syncthreads();

    int seg_off = 0;
    if (seg >= 1) seg_off += s_seg[0][e];
    if (seg >= 2) seg_off += s_seg[1][e];
    if (seg >= 3) seg_off += s_seg[2][e];
    int running = seg_off;
    #pragma unroll 4
    for (int w = 0; w < 64; ++w) {
        int idx = (w_lo + w) * 256 + e;
        int c = wh[idx];
        wh[idx] = running;
        running += c;
    }

    __shared__ int s_warp_tot[8];
    __shared__ int s_ends[256];
    __shared__ int s_pad_start[256];
    __shared__ int s_pad_end[256];
    if (tid < 256) {
        const int count = s_seg[0][e] + s_seg[1][e] + s_seg[2][e] + s_seg[3][e];
        const int bm = 1 << p.bm_shift;
        const int padded = ((count + bm - 1) >> p.bm_shift) << p.bm_shift;
        const int warp = e >> 5;
        const int lane = e & 31;
        int val = padded;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, val, off);
            if (lane >= off) val += up;
        }
        s_pad_end[e] = val;
        if (lane == 31) s_warp_tot[warp] = val;
    }
    __syncthreads();

    if (tid < 32) {
        int wt = (tid < 8) ? s_warp_tot[tid] : 0;
        int w_scan = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
            if (tid >= off) w_scan += up;
        }
        if (tid < 8) s_warp_tot[tid] = w_scan - wt;
    }
    __syncthreads();

    if (tid < 256) {
        const int count = s_seg[0][e] + s_seg[1][e] + s_seg[2][e] + s_seg[3][e];
        const int bm = 1 << p.bm_shift;
        const int padded = ((count + bm - 1) >> p.bm_shift) << p.bm_shift;
        const int end_pos = s_warp_tot[e >> 5] + s_pad_end[e];
        const int start_pos = end_pos - padded;
        s_ends[e] = end_pos >> p.bm_shift;
        s_pad_start[e] = start_pos + count;
        s_pad_end[e] = end_pos;
        reinterpret_cast<int*>(p.expert_start)[e] = start_pos;
        if (e == 255) {
            reinterpret_cast<int*>(p.padded_rows)[0] = end_pos;
        }
    }
    __syncthreads();

    // 32 warps cooperatively fill all 256 expert padding tails (100% coalesced).
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    int* sorted_ids = reinterpret_cast<int*>(p.sorted_ids);
    float* tw_sorted = reinterpret_cast<float*>(p.topk_w_sorted);
    for (int ex = warp_id; ex < 256; ex += 32) {
        const int ps = s_pad_start[ex];
        const int pe = s_pad_end[ex];
        for (int s = ps + lane; s < pe; s += 32) {
            sorted_ids[s] = p.routes;
            tw_sorted[s] = 0.0f;
        }
    }

    const int total_blocks = s_ends[255];
    int* expert_ids = reinterpret_cast<int*>(p.expert_ids);
    for (int b = tid; b < total_blocks; b += 1024) {
        int lo = 0, hi = 255;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (s_ends[mid] <= b) lo = mid + 1;
            else hi = mid;
        }
        expert_ids[b] = lo;
    }
    __syncthreads();
    if (tid == 0) pdl_trigger(p.pdl);
}

extern "C" __global__ void __launch_bounds__(128) align_scatter_kernel(const AlignParams p) {
    const int tid = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int warp_id = blockIdx.x * 4 + warp_in_cta;

    __shared__ int s_off[4][256];

    pdl_wait(p.pdl);

    const int* wh = reinterpret_cast<const int*>(p.warp_hist) + warp_id * 256;
    const int* estart = reinterpret_cast<const int*>(p.expert_start);
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
        s_off[warp_in_cta][i] = estart[i] + wh[i];
    }
    __syncwarp();

    const int chunk = (p.routes + 255) >> 8;
    const int r_start = warp_id * chunk;
    const int r_end = (r_start + chunk < p.routes) ? (r_start + chunk) : p.routes;
    const int* ids = reinterpret_cast<const int*>(p.topk_ids);
    const float* tw = reinterpret_cast<const float*>(p.topk_w);
    int* sorted_ids = reinterpret_cast<int*>(p.sorted_ids);
    int* inv_perm = reinterpret_cast<int*>(p.inv_perm);
    float* tw_sorted = reinterpret_cast<float*>(p.topk_w_sorted);

    for (int base = r_start; base < r_end; base += 32) {
        const int r = base + lane;
        const bool active = (r < r_end);
        const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
        if (active) {
            const int e = ids[r];
            const float w = tw[r];
            const uint32_t peer_mask = __match_any_sync(active_mask, e);
            const int lane_rank = __popc(peer_mask & ((1u << lane) - 1u));
            const int peer_cnt = __popc(peer_mask);
            const int leader = __ffs(peer_mask) - 1;
            const int base_off = s_off[warp_in_cta][e];
            __syncwarp(active_mask);
            if (lane == leader) {
                s_off[warp_in_cta][e] = base_off + peer_cnt;
            }
            __syncwarp(active_mask);
            const int sp = base_off + lane_rank;
            sorted_ids[sp] = r;
            inv_perm[r] = sp;
            tw_sorted[sp] = w;
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid == 0) pdl_trigger(p.pdl);
}

// ============================================================================
// Stage 3a: W13 BM=64 (T <= 2048) — WG0=gate, WG1=up, WG2=producer
// Double-buffered SMEM scale preload (s_as[2][64][16] + s_bs[2][32]),
// precomputed src_base[4] & dst_off[4], m64n128k32, fast s_gate32 handoff.
// ============================================================================
struct W13Params {
    uint64_t xq;           // [T, 2048] e4m3
    uint64_t xs;           // [T, 16] f32
    uint64_t w13_scale;    // [256, 8, 16] f32
    uint64_t sorted_ids;   // [capacity] i32
    uint64_t expert_ids;   // [max_blocks] i32
    uint64_t padded_rows;  // [1] i32
    uint64_t aq_scale;     // [capacity, 4] f32
    int32_t routes;
    int32_t pdl;
};

extern "C" __global__ void __launch_bounds__(384, 1) w13_tma_wgmma_bm64(
    const __grid_constant__ TmaDesc desc_w13,
    const __grid_constant__ TmaDesc desc_aq,
    const W13Params p
) {
    constexpr int STAGES = 4;
    constexpr int K_ITERS = 16;
    constexpr int N_TILES = 4;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t base_addr     = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t s_A_base      = base_addr;                  // 4 * 8192  = 32768
    const uint32_t s_Bg_base     = s_A_base + 32768u;          // 4 * 16384 = 65536
    const uint32_t s_Bu_base     = s_Bg_base + 65536u;         // 4 * 16384 = 65536
    const uint32_t s_gate_base   = s_Bu_base + 65536u;         // 16384
    const uint32_t s_aq_base     = s_gate_base + 16384u;       // 2 * 8192  = 16384
    const uint32_t s_as_base     = s_aq_base + 16384u;         // 2 * 4096  = 8192 ([64, 16] f32)
    const uint32_t s_bs_base     = s_as_base + 8192u;          // 2 * 128   = 256 ([2, 16] f32)
    const uint32_t mbar_a_base   = s_bs_base + 256u;           // 32
    const uint32_t mbar_b_base   = mbar_a_base + 32u;          // 32
    const uint32_t mbar_e_base   = mbar_b_base + 32u;          // 32
    const uint32_t mbar_mf_base  = mbar_e_base + 32u;          // 16
    const uint32_t mbar_me_base  = mbar_mf_base + 16u;         // 16

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(mbar_a_base + s * 8u, 128u);
            mbar_init(mbar_b_base + s * 8u, 1u);
            mbar_init(mbar_e_base + s * 8u, 2u);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            mbar_init(mbar_mf_base + m * 8u, 128u);
            mbar_init(mbar_me_base + m * 8u, 256u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    pdl_wait(p.pdl);

    const int total_blocks = reinterpret_cast<const int*>(p.padded_rows)[0] >> 6;
    const int total_tiles = total_blocks * N_TILES;
    if (total_tiles == 0) {
        if (tid == 0) pdl_trigger(p.pdl);
        return;
    }

    const uint8_t* xq = reinterpret_cast<const uint8_t*>(p.xq);
    const float* xs = reinterpret_cast<const float*>(p.xs);
    const float* w13_scale = reinterpret_cast<const float*>(p.w13_scale);
    const int* sorted_ids = reinterpret_cast<const int*>(p.sorted_ids);
    const int* expert_ids = reinterpret_cast<const int*>(p.expert_ids);
    float* aq_scale = reinterpret_cast<float*>(p.aq_scale);

    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        const int row_base = ltid >> 3;
        const int col16 = ltid & 7;
        const uint32_t swiz_col16_base = (uint32_t)((col16 ^ (row_base & 7)) * 16);
        int pipe_step = 0;
        int t_idx = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 2;
            const int n_blk = tile & 3;
            const int e = expert_ids[m_block];
            const int ms = t_idx & 1;
            if (t_idx >= 2) {
                mbar_wait(mbar_me_base + ms * 8u, ((t_idx >> 1) - 1) & 1);
            }

            const uint8_t* src_base[4];
            int vbytes[4];
            const uint32_t as_addr = s_as_base + (uint32_t)(ms * 4096);
            #pragma unroll
            for (int r_step = 0; r_step < 4; ++r_step) {
                int r = r_step * 16 + row_base;
                int route = sorted_ids[m_block * 64 + r];
                bool valid = (route < p.routes);
                int tok = valid ? (route >> 3) : 0;
                src_base[r_step] = xq + (int64_t)tok * 2048 + col16 * 16;
                vbytes[r_step] = valid ? 16 : 0;
                if (col16 < 4) {
                    int swiz_c = col16 ^ (r & 3);
                    cp_async_cg_16_pred(
                        as_addr + (uint32_t)(r * 64 + swiz_c * 16),
                        xs + (int64_t)tok * 16 + col16 * 4,
                        valid ? 16 : 0
                    );
                }
            }
            if (ltid < 8) {
                const uint32_t bs_addr = s_bs_base + (uint32_t)(ms * 128);
                int is_up = ltid >> 2;
                int c4 = ltid & 3;
                cp_async_cg_16_pred(
                    bs_addr + (uint32_t)(ltid * 16),
                    w13_scale + ((e * 8 + (is_up ? (4 + n_blk) : n_blk)) * 16 + c4 * 4),
                    16
                );
            }
            cp_async_mbar_arrive(mbar_mf_base + ms * 8u);

            for (int k = 0; k < K_ITERS; ++k) {
                const int s = pipe_step & 3;
                if (pipe_step >= STAGES) {
                    mbar_wait(mbar_e_base + s * 8u, ((pipe_step >> 2) - 1) & 1);
                }
                if (ltid == 0) {
                    const uint32_t mb = mbar_b_base + s * 8u;
                    mbar_arrive_expect_tx(mb, 32768u);
                    tma_load_3d(s_Bg_base + s * 16384u, &desc_w13, mb, k * 128, n_blk * 128, e);
                    tma_load_3d(s_Bu_base + s * 16384u, &desc_w13, mb, k * 128, 512 + n_blk * 128, e);
                }
                const uint32_t stage_a = s_A_base + s * 8192u + (uint32_t)(row_base * 128) + swiz_col16_base;
                const int k_off = k * 128;
                #pragma unroll
                for (int r_step = 0; r_step < 4; ++r_step) {
                    cp_async_cg_16_pred(stage_a + (uint32_t)(r_step * 2048), src_base[r_step] + k_off, vbytes[r_step]);
                }
                cp_async_mbar_arrive(mbar_a_base + s * 8u);
                ++pipe_step;
            }
            ++t_idx;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int warp = ltid >> 5;
        const int lane = ltid & 31;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int r0 = warp * 16 + group_id;
        const int r1 = r0 + 8;
        const int r0_xor = (r0 & 3) << 2;
        const int r1_xor = (r1 & 3) << 2;

        const uint32_t my_B_base = (wg == 0) ? s_Bg_base : s_Bu_base;
        uint32_t* s_gate32 = reinterpret_cast<uint32_t*>(smem_raw + (s_gate_base - smem_u32(smem_raw)));
        int pipe_step = 0;
        int t_idx = 0;
        int ep_buf = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 2;
            const int n_blk = tile & 3;
            const int ms = t_idx & 1;
            const uint32_t mphase = (t_idx >> 1) & 1;
            mbar_wait(mbar_mf_base + ms * 8u, mphase);
            const float* s_as = reinterpret_cast<const float*>(
                smem_raw + ((s_as_base + (uint32_t)(ms * 4096)) - smem_u32(smem_raw))
            );
            const float* s_bs = reinterpret_cast<const float*>(
                smem_raw + ((s_bs_base + (uint32_t)(ms * 128) + (uint32_t)(wg * 64)) - smem_u32(smem_raw))
            );

            float acc[64], mma_d[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

            for (int k = 0; k < K_ITERS; ++k) {
                const int s = pipe_step & 3;
                const uint32_t phase = (pipe_step >> 2) & 1;

                mbar_wait(mbar_a_base + s * 8u, phase);
                mbar_wait(mbar_b_base + s * 8u, phase);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

                const float bs = s_bs[k];
                const float sc0 = s_as[r0 * 16 + (k ^ r0_xor)] * bs;
                const float sc1 = s_as[r1 * 16 + (k ^ r1_xor)] * bs;
                const uint64_t desc_a = make_smem_desc_128b(s_A_base + s * 8192u);
                const uint64_t desc_b = make_smem_desc_128b(my_B_base + s * 16384u);

                wgmma_k128_n128(mma_d, desc_a, desc_b);
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                if (ltid == 0) mbar_arrive(mbar_e_base + s * 8u);
                promote64(acc, mma_d, sc0, sc1);
                ++pipe_step;
            }
            mbar_arrive(mbar_me_base + ms * 8u);

            if (wg == 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_gate32[(j * 2 + 0) * 128 + ltid] = f32x2_to_bf16x2_rn(acc[4 * j + 0], acc[4 * j + 1]);
                    s_gate32[(j * 2 + 1) * 128 + ltid] = f32x2_to_bf16x2_rn(acc[4 * j + 2], acc[4 * j + 3]);
                }
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                asm volatile("bar.sync 2, 256;\n" ::: "memory");
            } else {
                asm volatile("bar.sync 1, 256;\n" ::: "memory");

                float amax0 = 0.0f, amax1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t g01 = s_gate32[(j * 2 + 0) * 128 + ltid];
                    const uint32_t g23 = s_gate32[(j * 2 + 1) * 128 + ltid];
                    const float g0 = bf16_to_f32((uint16_t)(g01 & 0xFFFFu));
                    const float g1 = bf16_to_f32((uint16_t)(g01 >> 16));
                    const float g2 = bf16_to_f32((uint16_t)(g23 & 0xFFFFu));
                    const float g3 = bf16_to_f32((uint16_t)(g23 >> 16));
                    const float u0 = round_bf16(acc[4 * j + 0]);
                    const float u1 = round_bf16(acc[4 * j + 1]);
                    const float u2 = round_bf16(acc[4 * j + 2]);
                    const float u3 = round_bf16(acc[4 * j + 3]);
                    const float a0 = round_bf16(__fdividef(g0, 1.0f + __expf(-g0)) * u0);
                    const float a1 = round_bf16(__fdividef(g1, 1.0f + __expf(-g1)) * u1);
                    const float a2 = round_bf16(__fdividef(g2, 1.0f + __expf(-g2)) * u2);
                    const float a3 = round_bf16(__fdividef(g3, 1.0f + __expf(-g3)) * u3);
                    acc[4 * j + 0] = a0;
                    acc[4 * j + 1] = a1;
                    acc[4 * j + 2] = a2;
                    acc[4 * j + 3] = a3;
                    amax0 = fmaxf(amax0, fmaxf(fabsf(a0), fabsf(a1)));
                    amax1 = fmaxf(amax1, fmaxf(fabsf(a2), fabsf(a3)));
                }
                asm volatile("bar.sync 2, 256;\n" ::: "memory");

                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));

                const float am0 = fmaxf(amax0, 1e-10f);
                const float am1 = fmaxf(amax1, 1e-10f);
                const float sc0 = __fdiv_rn(am0, 448.0f);
                const float sc1 = __fdiv_rn(am1, 448.0f);
                const float isc0 = __fdiv_rn(448.0f, am0);
                const float isc1 = __fdiv_rn(448.0f, am1);
                if (tid_in_grp == 0) {
                    aq_scale[(int64_t)(m_block * 64 + r0) * 4 + n_blk] = sc0;
                    aq_scale[(int64_t)(m_block * 64 + r1) * 4 + n_blk] = sc1;
                }

                if (ltid == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                }
                asm volatile("bar.sync 3, 128;\n" ::: "memory");

                const uint32_t out_smem_addr = s_aq_base + (uint32_t)(ep_buf * 8192);
                uint8_t* s_aq_ptr = smem_raw + (out_smem_addr - smem_u32(smem_raw));
                const uint32_t swiz_r0 = (uint32_t)((r0 & 7) << 4);
                const uint32_t swiz_r1 = (uint32_t)((r1 & 7) << 4);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float q0 = fminf(fmaxf(acc[4 * j + 0] * isc0, -448.0f), 448.0f);
                    const float q1 = fminf(fmaxf(acc[4 * j + 1] * isc0, -448.0f), 448.0f);
                    const float q2 = fminf(fmaxf(acc[4 * j + 2] * isc1, -448.0f), 448.0f);
                    const float q3 = fminf(fmaxf(acc[4 * j + 3] * isc1, -448.0f), 448.0f);
                    const uint16_t p01 = f32x2_to_e4m3x2_rn(q0, q1);
                    const uint16_t p23 = f32x2_to_e4m3x2_rn(q2, q3);
                    const uint16_t p01_hi = (uint16_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)p01, 1);
                    const uint16_t p23_hi = (uint16_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)p23, 1);
                    if ((tid_in_grp & 1) == 0) {
                        const uint32_t col = (uint32_t)(8 * j + 2 * tid_in_grp);
                        *reinterpret_cast<uint32_t*>(s_aq_ptr + r0 * 128 + (col ^ swiz_r0)) =
                            (uint32_t)p01 | (((uint32_t)p01_hi) << 16);
                        *reinterpret_cast<uint32_t*>(s_aq_ptr + r1 * 128 + (col ^ swiz_r1)) =
                            (uint32_t)p23 | (((uint32_t)p23_hi) << 16);
                    }
                }

                asm volatile("bar.sync 3, 128;\n" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (ltid == 0) {
                    tma_store_2d(&desc_aq, out_smem_addr, n_blk * 128, m_block * 64);
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
                ep_buf ^= 1;
            }
            ++t_idx;
        }
        if (wg == 1 && ltid == 0) {
            asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
        }
        asm volatile("bar.sync 4, 256;\n" ::: "memory");
        if (wg == 0 && ltid == 0) pdl_trigger(p.pdl);
    }
}

// ============================================================================
// Stage 3b: W13 BM=128 (T > 2048) — WG0=rows 0..63, WG1=rows 64..127, WG2=producer
// Double-buffered SMEM scale preload (s_as[2][128][16] + s_bs[2][32]),
// precomputed src_base[8], m64n128k32, in-place SwiGLU + FP8 quant + TMA store.
// ============================================================================
extern "C" __global__ void __launch_bounds__(384, 1) w13_tma_wgmma_bm128(
    const __grid_constant__ TmaDesc desc_w13,
    const __grid_constant__ TmaDesc desc_aq,
    const W13Params p
) {
    constexpr int STAGES = 4;
    constexpr int K_ITERS = 16;
    constexpr int N_TILES = 4;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t base_addr     = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t s_A_base      = base_addr;                  // 4 * 16384 = 65536
    const uint32_t s_Bg_base     = s_A_base + 65536u;          // 4 * 16384 = 65536
    const uint32_t s_Bu_base     = s_Bg_base + 65536u;         // 4 * 16384 = 65536
    const uint32_t s_aq0_base    = s_Bu_base + 65536u;         // 8192
    const uint32_t s_aq1_base    = s_aq0_base + 8192u;         // 8192
    const uint32_t s_as_base     = s_aq1_base + 8192u;         // 2 * 8192  = 16384 ([128, 16] f32)
    const uint32_t s_bs_base     = s_as_base + 16384u;         // 2 * 128   = 256 ([2, 16] f32)
    const uint32_t mbar_a_base   = s_bs_base + 256u;           // 32
    const uint32_t mbar_b_base   = mbar_a_base + 32u;          // 32
    const uint32_t mbar_e_base   = mbar_b_base + 32u;          // 32
    const uint32_t mbar_mf_base  = mbar_e_base + 32u;          // 16
    const uint32_t mbar_me_base  = mbar_mf_base + 16u;         // 16

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(mbar_a_base + s * 8u, 128u);
            mbar_init(mbar_b_base + s * 8u, 1u);
            mbar_init(mbar_e_base + s * 8u, 2u);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            mbar_init(mbar_mf_base + m * 8u, 128u);
            mbar_init(mbar_me_base + m * 8u, 256u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    pdl_wait(p.pdl);

    const int total_blocks = reinterpret_cast<const int*>(p.padded_rows)[0] >> 7;
    const int total_tiles = total_blocks * N_TILES;
    if (total_tiles == 0) {
        if (tid == 0) pdl_trigger(p.pdl);
        return;
    }

    const uint8_t* xq = reinterpret_cast<const uint8_t*>(p.xq);
    const float* xs = reinterpret_cast<const float*>(p.xs);
    const float* w13_scale = reinterpret_cast<const float*>(p.w13_scale);
    const int* sorted_ids = reinterpret_cast<const int*>(p.sorted_ids);
    const int* expert_ids = reinterpret_cast<const int*>(p.expert_ids);
    float* aq_scale = reinterpret_cast<float*>(p.aq_scale);

    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        const int row_base = ltid >> 3;
        const int col16 = ltid & 7;
        const uint32_t swiz_col16_base = (uint32_t)((col16 ^ (row_base & 7)) * 16);
        int pipe_step = 0;
        int t_idx = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 2;
            const int n_blk = tile & 3;
            const int e = expert_ids[m_block];
            const int ms = t_idx & 1;
            if (t_idx >= 2) {
                mbar_wait(mbar_me_base + ms * 8u, ((t_idx >> 1) - 1) & 1);
            }

            const uint8_t* src_base[8];
            int vbytes[8];
            const uint32_t as_addr = s_as_base + (uint32_t)(ms * 8192);
            #pragma unroll
            for (int r_step = 0; r_step < 8; ++r_step) {
                int r = r_step * 16 + row_base;
                int route = sorted_ids[m_block * 128 + r];
                bool valid = (route < p.routes);
                int tok = valid ? (route >> 3) : 0;
                src_base[r_step] = xq + (int64_t)tok * 2048 + col16 * 16;
                vbytes[r_step] = valid ? 16 : 0;
                if (col16 < 4) {
                    int swiz_c = col16 ^ (r & 3);
                    cp_async_cg_16_pred(
                        as_addr + (uint32_t)(r * 64 + swiz_c * 16),
                        xs + (int64_t)tok * 16 + col16 * 4,
                        valid ? 16 : 0
                    );
                }
            }
            if (ltid < 8) {
                const uint32_t bs_addr = s_bs_base + (uint32_t)(ms * 128);
                int is_up = ltid >> 2;
                int c4 = ltid & 3;
                cp_async_cg_16_pred(
                    bs_addr + (uint32_t)(ltid * 16),
                    w13_scale + ((e * 8 + (is_up ? (4 + n_blk) : n_blk)) * 16 + c4 * 4),
                    16
                );
            }
            cp_async_mbar_arrive(mbar_mf_base + ms * 8u);

            for (int k = 0; k < K_ITERS; ++k) {
                const int s = pipe_step & 3;
                if (pipe_step >= STAGES) {
                    mbar_wait(mbar_e_base + s * 8u, ((pipe_step >> 2) - 1) & 1);
                }
                if (ltid == 0) {
                    const uint32_t mb = mbar_b_base + s * 8u;
                    mbar_arrive_expect_tx(mb, 32768u);
                    tma_load_3d(s_Bg_base + s * 16384u, &desc_w13, mb, k * 128, n_blk * 128, e);
                    tma_load_3d(s_Bu_base + s * 16384u, &desc_w13, mb, k * 128, 512 + n_blk * 128, e);
                }
                const uint32_t stage_a = s_A_base + s * 16384u + (uint32_t)(row_base * 128) + swiz_col16_base;
                const int k_off = k * 128;
                #pragma unroll
                for (int r_step = 0; r_step < 8; ++r_step) {
                    cp_async_cg_16_pred(stage_a + (uint32_t)(r_step * 2048), src_base[r_step] + k_off, vbytes[r_step]);
                }
                cp_async_mbar_arrive(mbar_a_base + s * 8u);
                ++pipe_step;
            }
            ++t_idx;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int warp = ltid >> 5;
        const int lane = ltid & 31;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int r0 = warp * 16 + group_id;
        const int r1 = r0 + 8;
        const int wg_row_off = wg * 64;
        const int r0_xor = (r0 & 3) << 2;
        const int r1_xor = (r1 & 3) << 2;
        const uint32_t my_aq_base = (wg == 0) ? s_aq0_base : s_aq1_base;
        uint8_t* s_aq_ptr = smem_raw + (my_aq_base - smem_u32(smem_raw));
        int pipe_step = 0;
        int t_idx = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 2;
            const int n_blk = tile & 3;
            const int ms = t_idx & 1;
            const uint32_t mphase = (t_idx >> 1) & 1;
            mbar_wait(mbar_mf_base + ms * 8u, mphase);
            const float* s_as = reinterpret_cast<const float*>(
                smem_raw + ((s_as_base + (uint32_t)(ms * 8192)) - smem_u32(smem_raw))
            );
            const float* s_bs = reinterpret_cast<const float*>(
                smem_raw + ((s_bs_base + (uint32_t)(ms * 128)) - smem_u32(smem_raw))
            );

            float acc_g[64], acc_u[64], mma_d[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

            for (int k = 0; k < K_ITERS; ++k) {
                const int s = pipe_step & 3;
                const uint32_t phase = (pipe_step >> 2) & 1;
                mbar_wait(mbar_a_base + s * 8u, phase);
                mbar_wait(mbar_b_base + s * 8u, phase);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

                const float as0 = s_as[(wg_row_off + r0) * 16 + (k ^ r0_xor)];
                const float as1 = s_as[(wg_row_off + r1) * 16 + (k ^ r1_xor)];
                const float bsg = s_bs[k];
                const float bsu = s_bs[16 + k];
                const float sg0 = as0 * bsg, sg1 = as1 * bsg;
                const float su0 = as0 * bsu, su1 = as1 * bsu;

                const uint64_t desc_a = make_smem_desc_128b(s_A_base + s * 16384u + wg * 8192u);
                const uint64_t desc_g = make_smem_desc_128b(s_Bg_base + s * 16384u);
                const uint64_t desc_u = make_smem_desc_128b(s_Bu_base + s * 16384u);

                wgmma_k128_n128(mma_d, desc_a, desc_g);
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                promote64(acc_g, mma_d, sg0, sg1);

                wgmma_k128_n128(mma_d, desc_a, desc_u);
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                if (ltid == 0) mbar_arrive(mbar_e_base + s * 8u);
                promote64(acc_u, mma_d, su0, su1);
                ++pipe_step;
            }
            mbar_arrive(mbar_me_base + ms * 8u);

            // Fused SwiGLU (in-place into acc_g) + single-pass FP8 group-128 quant + 2D TMA store.
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float g0 = round_bf16(acc_g[4 * j + 0]), g1 = round_bf16(acc_g[4 * j + 1]);
                const float g2 = round_bf16(acc_g[4 * j + 2]), g3 = round_bf16(acc_g[4 * j + 3]);
                const float u0 = round_bf16(acc_u[4 * j + 0]), u1 = round_bf16(acc_u[4 * j + 1]);
                const float u2 = round_bf16(acc_u[4 * j + 2]), u3 = round_bf16(acc_u[4 * j + 3]);
                const float a0 = round_bf16(__fdividef(g0, 1.0f + __expf(-g0)) * u0);
                const float a1 = round_bf16(__fdividef(g1, 1.0f + __expf(-g1)) * u1);
                const float a2 = round_bf16(__fdividef(g2, 1.0f + __expf(-g2)) * u2);
                const float a3 = round_bf16(__fdividef(g3, 1.0f + __expf(-g3)) * u3);
                acc_g[4 * j + 0] = a0; acc_g[4 * j + 1] = a1;
                acc_g[4 * j + 2] = a2; acc_g[4 * j + 3] = a3;
                amax0 = fmaxf(amax0, fmaxf(fabsf(a0), fabsf(a1)));
                amax1 = fmaxf(amax1, fmaxf(fabsf(a2), fabsf(a3)));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));

            const float am0 = fmaxf(amax0, 1e-10f);
            const float am1 = fmaxf(amax1, 1e-10f);
            const float sc0 = __fdiv_rn(am0, 448.0f);
            const float sc1 = __fdiv_rn(am1, 448.0f);
            const float isc0 = __fdiv_rn(448.0f, am0);
            const float isc1 = __fdiv_rn(448.0f, am1);
            if (tid_in_grp == 0) {
                aq_scale[(int64_t)(m_block * 128 + wg_row_off + r0) * 4 + n_blk] = sc0;
                aq_scale[(int64_t)(m_block * 128 + wg_row_off + r1) * 4 + n_blk] = sc1;
            }

            if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");

            const uint32_t swiz_r0 = (uint32_t)((r0 & 7) << 4);
            const uint32_t swiz_r1 = (uint32_t)((r1 & 7) << 4);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t p01 = f32x2_to_e4m3x2_rn(
                    fminf(fmaxf(acc_g[4 * j + 0] * isc0, -448.0f), 448.0f),
                    fminf(fmaxf(acc_g[4 * j + 1] * isc0, -448.0f), 448.0f)
                );
                const uint16_t p23 = f32x2_to_e4m3x2_rn(
                    fminf(fmaxf(acc_g[4 * j + 2] * isc1, -448.0f), 448.0f),
                    fminf(fmaxf(acc_g[4 * j + 3] * isc1, -448.0f), 448.0f)
                );
                const uint16_t p01_hi = (uint16_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)p01, 1);
                const uint16_t p23_hi = (uint16_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)p23, 1);
                if ((tid_in_grp & 1) == 0) {
                    const uint32_t col = (uint32_t)(8 * j + 2 * tid_in_grp);
                    *reinterpret_cast<uint32_t*>(s_aq_ptr + r0 * 128 + (col ^ swiz_r0)) =
                        (uint32_t)p01 | (((uint32_t)p01_hi) << 16);
                    *reinterpret_cast<uint32_t*>(s_aq_ptr + r1 * 128 + (col ^ swiz_r1)) =
                        (uint32_t)p23 | (((uint32_t)p23_hi) << 16);
                }
            }
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            if (ltid == 0) {
                tma_store_2d(&desc_aq, my_aq_base, n_blk * 128, m_block * 128 + wg_row_off);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            ++t_idx;
        }
        if (ltid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
        asm volatile("bar.sync 3, 256;\n" ::: "memory");
        if (wg == 0 && ltid == 0) pdl_trigger(p.pdl);
    }
}

// ============================================================================
// Stage 4a: W2 BM=64, BN=256 (T <= 2048) — WG0=cols 0..127, WG1=cols 128..255
// m64n128k32 wait_group 1 ping-pong, WG2 SMEM metadata preload, 2D TMA store.
// ============================================================================
struct W2Params {
    uint64_t aq_scale;       // [capacity, 4] f32
    uint64_t w2_scale;       // [256, 16, 4] f32
    uint64_t expert_ids;     // [max_blocks] i32
    uint64_t padded_rows;    // [1] i32
    uint64_t topk_w_sorted;  // [capacity] f32
    int32_t routes;
    int32_t pdl;
};

extern "C" __global__ void __launch_bounds__(384, 1) w2_tma_wgmma_bm64(
    const __grid_constant__ TmaDesc desc_aq,
    const __grid_constant__ TmaDesc desc_w2,
    const __grid_constant__ TmaDesc desc_down,
    const W2Params p
) {
    constexpr int STAGES = 4;
    constexpr int K_ITERS = 4;
    constexpr int N_TILES = 8;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t base_addr     = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t s_A_base      = base_addr;                  // 4 * 8192  = 32768
    const uint32_t s_B0_base     = s_A_base + 32768u;          // 4 * 16384 = 65536
    const uint32_t s_B1_base     = s_B0_base + 65536u;         // 4 * 16384 = 65536
    const uint32_t s_out0_base   = s_B1_base + 65536u;         // 2 * 8192  = 16384
    const uint32_t s_out1_base   = s_out0_base + 16384u;       // 2 * 8192  = 16384
    const uint32_t s_meta_base   = s_out1_base + 16384u;       // 2 * 2048  = 4096
    const uint32_t mbar_f_base   = s_meta_base + 4096u;        // 32
    const uint32_t mbar_e_base   = mbar_f_base + 32u;          // 32
    const uint32_t mbar_mf_base  = mbar_e_base + 32u;          // 16
    const uint32_t mbar_me_base  = mbar_mf_base + 16u;         // 16

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(mbar_f_base + s * 8u, 1u);
            mbar_init(mbar_e_base + s * 8u, 2u);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            mbar_init(mbar_mf_base + m * 8u, 128u);
            mbar_init(mbar_me_base + m * 8u, 2u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    pdl_wait(p.pdl);

    const int total_blocks = reinterpret_cast<const int*>(p.padded_rows)[0] >> 6;
    const int total_tiles = total_blocks * N_TILES;
    if (total_tiles == 0) {
        if (tid == 0) pdl_trigger(p.pdl);
        return;
    }

    const float* aq_scale = reinterpret_cast<const float*>(p.aq_scale);
    const float* w2_scale = reinterpret_cast<const float*>(p.w2_scale);
    const int* expert_ids = reinterpret_cast<const int*>(p.expert_ids);
    const float* topk_w_sorted = reinterpret_cast<const float*>(p.topk_w_sorted);

    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int pipe_step = 0;
        int t_idx = 0;
        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 3;
            const int n_tile = tile & 7;
            const int e = expert_ids[m_block];
            const int ms = t_idx & 1;
            if (t_idx >= 2) {
                mbar_wait(mbar_me_base + ms * 8u, ((t_idx >> 1) - 1) & 1);
            }
            const uint32_t m_addr = s_meta_base + (uint32_t)(ms * 2048);
            if (ltid < 64) {
                cp_async_cg_16_pred(m_addr + (uint32_t)(ltid * 16), aq_scale + (int64_t)(m_block * 64 + ltid) * 4, 16);
                cp_async_ca_4_pred(m_addr + 1024u + (uint32_t)(ltid * 4), topk_w_sorted + m_block * 64 + ltid, 4);
            } else if (ltid < 66) {
                int half = ltid - 64;
                cp_async_cg_16_pred(
                    m_addr + 1280u + (uint32_t)(half * 16),
                    w2_scale + ((e * 16 + n_tile * 2 + half) * 4),
                    16
                );
            }
            cp_async_mbar_arrive(mbar_mf_base + ms * 8u);

            if (ltid == 0) {
                #pragma unroll
                for (int k = 0; k < K_ITERS; ++k) {
                    const int s = pipe_step & 3;
                    if (pipe_step >= STAGES) {
                        mbar_wait(mbar_e_base + s * 8u, ((pipe_step >> 2) - 1) & 1);
                    }
                    const uint32_t mf = mbar_f_base + s * 8u;
                    mbar_arrive_expect_tx(mf, 40960u);
                    tma_load_2d(s_A_base  + s * 8192u,  &desc_aq, mf, k * 128, m_block * 64);
                    tma_load_3d(s_B0_base + s * 16384u, &desc_w2, mf, k * 128, n_tile * 256, e);
                    tma_load_3d(s_B1_base + s * 16384u, &desc_w2, mf, k * 128, n_tile * 256 + 128, e);
                    ++pipe_step;
                }
            }
            ++t_idx;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int warp = ltid >> 5;
        const int lane = ltid & 31;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int r0 = warp * 16 + group_id;
        const int r1 = r0 + 8;
        const uint32_t my_B_base = (wg == 0) ? s_B0_base : s_B1_base;
        const uint32_t my_out_base = (wg == 0) ? s_out0_base : s_out1_base;
        int pipe_step = 0;
        int t_idx = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 3;
            const int n_tile = tile & 7;
            const int ms = t_idx & 1;
            const uint32_t mphase = (t_idx >> 1) & 1;
            mbar_wait(mbar_mf_base + ms * 8u, mphase);
            const float* s_as_all = reinterpret_cast<const float*>(
                smem_raw + ((s_meta_base + (uint32_t)(ms * 2048)) - smem_u32(smem_raw))
            );
            const float* s_tw = s_as_all + 256;
            const float* s_bs = s_as_all + 320 + wg * 4;

            float acc[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
            float mma_d0[64], mma_d1[64];
            int prev_s = 0;
            float prev_sc0 = 0.0f, prev_sc1 = 0.0f;

            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                const int s = pipe_step & 3;
                const uint32_t phase = (pipe_step >> 2) & 1;
                mbar_wait(mbar_f_base + s * 8u, phase);
                const float bs = s_bs[k];
                const float sc0 = s_as_all[r0 * 4 + k] * bs;
                const float sc1 = s_as_all[r1 * 4 + k] * bs;
                const uint64_t desc_a = make_smem_desc_128b(s_A_base + s * 8192u);
                const uint64_t desc_b = make_smem_desc_128b(my_B_base + s * 16384u);
                if ((k & 1) == 0) {
                    wgmma_k128_n128(mma_d0, desc_a, desc_b);
                    if (k > 0) {
                        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
                        if (ltid == 0) mbar_arrive(mbar_e_base + prev_s * 8u);
                        promote64(acc, mma_d1, prev_sc0, prev_sc1);
                    }
                } else {
                    wgmma_k128_n128(mma_d1, desc_a, desc_b);
                    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
                    if (ltid == 0) mbar_arrive(mbar_e_base + prev_s * 8u);
                    promote64(acc, mma_d0, prev_sc0, prev_sc1);
                }
                prev_s = s;
                prev_sc0 = sc0;
                prev_sc1 = sc1;
                ++pipe_step;
            }
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            if (ltid == 0) mbar_arrive(mbar_e_base + prev_s * 8u);
            promote64(acc, mma_d1, prev_sc0, prev_sc1);

            const float w0 = s_tw[r0];
            const float w1 = s_tw[r1];
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            if (ltid == 0) mbar_arrive(mbar_me_base + ms * 8u);

            const int byte_col_off = (n_tile * 2 + wg) * 256;
            uint8_t* s_out0 = smem_raw + (my_out_base - smem_u32(smem_raw));
            uint8_t* s_out1 = s_out0 + 8192;
            const uint32_t swiz_r0 = (uint32_t)((r0 & 7) << 4);
            const uint32_t swiz_r1 = (uint32_t)((r1 & 7) << 4);

            if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t bcol = (uint32_t)(16 * j + 4 * tid_in_grp);
                *reinterpret_cast<uint32_t*>(s_out0 + r0 * 128 + (bcol ^ swiz_r0)) =
                    f32x2_to_bf16x2_rn(acc[4 * j + 0] * w0, acc[4 * j + 1] * w0);
                *reinterpret_cast<uint32_t*>(s_out0 + r1 * 128 + (bcol ^ swiz_r1)) =
                    f32x2_to_bf16x2_rn(acc[4 * j + 2] * w1, acc[4 * j + 3] * w1);
            }
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            if (ltid == 0) {
                tma_store_2d(&desc_down, my_out_base, byte_col_off, m_block * 64);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }

            if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t bcol = (uint32_t)(16 * j + 4 * tid_in_grp);
                *reinterpret_cast<uint32_t*>(s_out1 + r0 * 128 + (bcol ^ swiz_r0)) =
                    f32x2_to_bf16x2_rn(acc[32 + 4 * j + 0] * w0, acc[32 + 4 * j + 1] * w0);
                *reinterpret_cast<uint32_t*>(s_out1 + r1 * 128 + (bcol ^ swiz_r1)) =
                    f32x2_to_bf16x2_rn(acc[32 + 4 * j + 2] * w1, acc[32 + 4 * j + 3] * w1);
            }
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            if (ltid == 0) {
                tma_store_2d(&desc_down, my_out_base + 8192u, byte_col_off + 128, m_block * 64);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            ++t_idx;
        }
        if (ltid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
        asm volatile("bar.sync 3, 256;\n" ::: "memory");
        if (wg == 0 && ltid == 0) pdl_trigger(p.pdl);
    }
}

// ============================================================================
// Stage 4b: W2 BM=128, BN=256 (T > 2048) — WG0=rows 0..63, WG1=rows 64..127
// STAGES=3, N_TILES=8 (cuts aq L2 reads 2x), m64n128k32, WG2 SMEM metadata preload
// (aq_scale, topk_w_sorted, w2_scale -> zero LDGs in consumers), 2D TMA store.
// ============================================================================
extern "C" __global__ void __launch_bounds__(384, 1) w2_tma_wgmma_bm128(
    const __grid_constant__ TmaDesc desc_aq,
    const __grid_constant__ TmaDesc desc_w2,
    const __grid_constant__ TmaDesc desc_down,
    const W2Params p
) {
    constexpr int STAGES = 3;
    constexpr int K_ITERS = 4;
    constexpr int N_TILES = 8;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t base_addr     = (smem_u32(smem_raw) + 1023u) & ~1023u;
    const uint32_t s_A_base      = base_addr;                  // 3 * 16384 = 49152
    const uint32_t s_B0_base     = s_A_base + 49152u;          // 3 * 16384 = 49152
    const uint32_t s_B1_base     = s_B0_base + 49152u;         // 3 * 16384 = 49152
    const uint32_t s_out0_base   = s_B1_base + 49152u;         // 2 * 8192  = 16384
    const uint32_t s_out1_base   = s_out0_base + 16384u;       // 2 * 8192  = 16384
    const uint32_t s_meta_base   = s_out1_base + 16384u;       // 2 * 3072  = 6144
    const uint32_t mbar_f_base   = s_meta_base + 6144u;        // 24
    const uint32_t mbar_e_base   = mbar_f_base + 24u;          // 24
    const uint32_t mbar_mf_base  = mbar_e_base + 24u;          // 16
    const uint32_t mbar_me_base  = mbar_mf_base + 16u;         // 16

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(mbar_f_base + s * 8u, 1u);
            mbar_init(mbar_e_base + s * 8u, 2u);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            mbar_init(mbar_mf_base + m * 8u, 128u);
            mbar_init(mbar_me_base + m * 8u, 2u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    pdl_wait(p.pdl);

    const int total_blocks = reinterpret_cast<const int*>(p.padded_rows)[0] >> 7;
    const int total_tiles = total_blocks * N_TILES;
    if (total_tiles == 0) {
        if (tid == 0) pdl_trigger(p.pdl);
        return;
    }

    const float* aq_scale = reinterpret_cast<const float*>(p.aq_scale);
    const float* w2_scale = reinterpret_cast<const float*>(p.w2_scale);
    const int* expert_ids = reinterpret_cast<const int*>(p.expert_ids);
    const float* topk_w_sorted = reinterpret_cast<const float*>(p.topk_w_sorted);

    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int s = 0;
        uint32_t phase = 0u;
        int pipe_step = 0;
        int t_idx = 0;
        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 3;
            const int n_tile = tile & 7;
            const int e = expert_ids[m_block];
            const int ms = t_idx & 1;
            if (t_idx >= 2) {
                mbar_wait(mbar_me_base + ms * 8u, ((t_idx >> 1) - 1) & 1);
            }
            const uint32_t m_addr = s_meta_base + (uint32_t)(ms * 3072);
            cp_async_cg_16_pred(m_addr + (uint32_t)(ltid * 16), aq_scale + (int64_t)(m_block * 128 + ltid) * 4, 16);
            cp_async_ca_4_pred(m_addr + 2048u + (uint32_t)(ltid * 4), topk_w_sorted + m_block * 128 + ltid, 4);
            if (ltid < 2) {
                cp_async_cg_16_pred(
                    m_addr + 2560u + (uint32_t)(ltid * 16),
                    w2_scale + ((e * 16 + n_tile * 2 + ltid) * 4),
                    16
                );
            }
            cp_async_mbar_arrive(mbar_mf_base + ms * 8u);

            if (ltid == 0) {
                #pragma unroll
                for (int k = 0; k < K_ITERS; ++k) {
                    if (pipe_step >= STAGES) {
                        mbar_wait(mbar_e_base + s * 8u, phase ^ 1u);
                    }
                    const uint32_t mf = mbar_f_base + s * 8u;
                    mbar_arrive_expect_tx(mf, 49152u);
                    tma_load_2d(s_A_base  + s * 16384u,         &desc_aq, mf, k * 128, m_block * 128);
                    tma_load_2d(s_A_base  + s * 16384u + 8192u, &desc_aq, mf, k * 128, m_block * 128 + 64);
                    tma_load_3d(s_B0_base + s * 16384u,         &desc_w2, mf, k * 128, n_tile * 256, e);
                    tma_load_3d(s_B1_base + s * 16384u,         &desc_w2, mf, k * 128, n_tile * 256 + 128, e);
                    ++pipe_step;
                    if (++s == STAGES) { s = 0; phase ^= 1u; }
                }
            }
            ++t_idx;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int warp = ltid >> 5;
        const int lane = ltid & 31;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int r0 = warp * 16 + group_id;
        const int r1 = r0 + 8;
        const int wg_row_off = wg * 64;
        int s = 0;
        uint32_t phase = 0u;
        int t_idx = 0;

        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int m_block = tile >> 3;
            const int n_tile = tile & 7;
            const int ms = t_idx & 1;
            const uint32_t mphase = (t_idx >> 1) & 1;
            mbar_wait(mbar_mf_base + ms * 8u, mphase);
            const float* s_as_all = reinterpret_cast<const float*>(
                smem_raw + ((s_meta_base + (uint32_t)(ms * 3072)) - smem_u32(smem_raw))
            );
            const float* s_tw = s_as_all + 512;
            const float* s_bs0 = s_as_all + 640;
            const float* s_bs1 = s_as_all + 644;

            float acc0[64], acc1[64], mma_d[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

            #pragma unroll
            for (int k = 0; k < K_ITERS; ++k) {
                mbar_wait(mbar_f_base + s * 8u, phase);
                const float as0 = s_as_all[(wg_row_off + r0) * 4 + k];
                const float as1 = s_as_all[(wg_row_off + r1) * 4 + k];
                const float bs0 = s_bs0[k];
                const float bs1 = s_bs1[k];
                const uint64_t desc_a = make_smem_desc_128b(s_A_base + s * 16384u + wg * 8192u);
                const uint64_t desc_b0 = make_smem_desc_128b(s_B0_base + s * 16384u);
                const uint64_t desc_b1 = make_smem_desc_128b(s_B1_base + s * 16384u);

                wgmma_k128_n128(mma_d, desc_a, desc_b0);
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                promote64(acc0, mma_d, as0 * bs0, as1 * bs0);

                wgmma_k128_n128(mma_d, desc_a, desc_b1);
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                if (ltid == 0) mbar_arrive(mbar_e_base + s * 8u);
                promote64(acc1, mma_d, as0 * bs1, as1 * bs1);
                if (++s == STAGES) { s = 0; phase ^= 1u; }
            }

            const float w0 = s_tw[wg_row_off + r0];
            const float w1 = s_tw[wg_row_off + r1];
            if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
            else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
            if (ltid == 0) mbar_arrive(mbar_me_base + ms * 8u);

            const int byte_col_base = n_tile * 512;
            const uint32_t my_out_base = (wg == 0) ? s_out0_base : s_out1_base;
            uint8_t* s_out0 = smem_raw + (my_out_base - smem_u32(smem_raw));
            uint8_t* s_out1 = s_out0 + 8192;
            const uint32_t swiz_r0 = (uint32_t)((r0 & 7) << 4);
            const uint32_t swiz_r1 = (uint32_t)((r1 & 7) << 4);

            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const float* ap = (blk == 0) ? acc0 : acc1;
                if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
                else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t bcol = (uint32_t)(16 * j + 4 * tid_in_grp);
                    *reinterpret_cast<uint32_t*>(s_out0 + r0 * 128 + (bcol ^ swiz_r0)) =
                        f32x2_to_bf16x2_rn(ap[4 * j + 0] * w0, ap[4 * j + 1] * w0);
                    *reinterpret_cast<uint32_t*>(s_out0 + r1 * 128 + (bcol ^ swiz_r1)) =
                        f32x2_to_bf16x2_rn(ap[4 * j + 2] * w1, ap[4 * j + 3] * w1);
                }
                if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
                else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (ltid == 0) {
                    tma_store_2d(&desc_down, my_out_base, byte_col_base + blk * 256, m_block * 128 + wg_row_off);
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }

                if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
                else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t bcol = (uint32_t)(16 * j + 4 * tid_in_grp);
                    *reinterpret_cast<uint32_t*>(s_out1 + r0 * 128 + (bcol ^ swiz_r0)) =
                        f32x2_to_bf16x2_rn(ap[32 + 4 * j + 0] * w0, ap[32 + 4 * j + 1] * w0);
                    *reinterpret_cast<uint32_t*>(s_out1 + r1 * 128 + (bcol ^ swiz_r1)) =
                        f32x2_to_bf16x2_rn(ap[32 + 4 * j + 2] * w1, ap[32 + 4 * j + 3] * w1);
                }
                if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
                else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (ltid == 0) {
                    tma_store_2d(&desc_down, my_out_base + 8192u, byte_col_base + blk * 256 + 128, m_block * 128 + wg_row_off);
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
            }
            ++t_idx;
        }
        if (ltid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
        asm volatile("bar.sync 3, 256;\n" ::: "memory");
        if (wg == 0 && ltid == 0) pdl_trigger(p.pdl);
    }
}

// ============================================================================
// Stage 5: Vectorized deterministic slot-ordered combine + gated shared add
// Gathers down_sorted via inv_perm[t*8 + k] in deterministic slot order.
// Grid: (T,), Block: 256 threads (each thread handles 8 BF16 cols = 16 bytes)
// ============================================================================
struct CombineParams {
    uint64_t down_sorted;  // [capacity, 2048] bf16
    uint64_t inv_perm;     // [T, 8] i32
    uint64_t sh_down;      // [T, 2048] bf16
    uint64_t sh_gate_sig;  // [T] bf16
    uint64_t out;          // [T, 2048] bf16
    int32_t T;
    int32_t pdl;
};

extern "C" __global__ void __launch_bounds__(256) combine_routes_shared_kernel(const CombineParams p) {
    const int t = blockIdx.x;
    if (t >= p.T) return;
    const int tid = threadIdx.x;

    pdl_wait(p.pdl);

    __shared__ int s_sp[8];
    if (tid < 8) {
        s_sp[tid] = reinterpret_cast<const int*>(p.inv_perm)[(int64_t)t * 8 + tid];
    }
    __syncthreads();

    const uint4* down4 = reinterpret_cast<const uint4*>(p.down_sorted) + tid;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 v = down4[(int64_t)s_sp[k] * 256];
        acc[0] += bf16_to_f32((uint16_t)(v.x & 0xFFFFu));
        acc[1] += bf16_to_f32((uint16_t)(v.x >> 16));
        acc[2] += bf16_to_f32((uint16_t)(v.y & 0xFFFFu));
        acc[3] += bf16_to_f32((uint16_t)(v.y >> 16));
        acc[4] += bf16_to_f32((uint16_t)(v.z & 0xFFFFu));
        acc[5] += bf16_to_f32((uint16_t)(v.z >> 16));
        acc[6] += bf16_to_f32((uint16_t)(v.w & 0xFFFFu));
        acc[7] += bf16_to_f32((uint16_t)(v.w >> 16));
    }

    const float sg = bf16_to_f32(reinterpret_cast<const uint16_t*>(p.sh_gate_sig)[t]);
    const uint4 sh = reinterpret_cast<const uint4*>(p.sh_down)[(int64_t)t * 256 + tid];
    const float sh_f[8] = {
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.x & 0xFFFFu))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.x >> 16))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.y & 0xFFFFu))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.y >> 16))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.z & 0xFFFFu))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.z >> 16))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.w & 0xFFFFu))),
        round_bf16(sg * bf16_to_f32((uint16_t)(sh.w >> 16))),
    };

    uint4 res;
    res.x = f32x2_to_bf16x2_rn(round_bf16(acc[0]) + sh_f[0], round_bf16(acc[1]) + sh_f[1]);
    res.y = f32x2_to_bf16x2_rn(round_bf16(acc[2]) + sh_f[2], round_bf16(acc[3]) + sh_f[3]);
    res.z = f32x2_to_bf16x2_rn(round_bf16(acc[4]) + sh_f[4], round_bf16(acc[5]) + sh_f[5]);
    res.w = f32x2_to_bf16x2_rn(round_bf16(acc[6]) + sh_f[6], round_bf16(acc[7]) + sh_f[7]);

    reinterpret_cast<uint4*>(p.out)[(int64_t)t * 256 + tid] = res;
    __syncthreads();
    if (tid == 0) pdl_trigger(p.pdl);
}
"""


def _import_cuda_bindings():
    try:
        from cuda.bindings import driver, nvrtc

        return driver, nvrtc
    except ImportError:
        from cuda import cuda as driver, nvrtc  # type: ignore[no-redef]

        return driver, nvrtc


def _cu_check(driver, res):
    err = res[0] if isinstance(res, tuple) else res
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    if not isinstance(res, tuple) or len(res) <= 1:
        return None
    return res[1] if len(res) == 2 else res[1:]


def _nvrtc_check(nvrtc, res):
    err = res[0] if isinstance(res, tuple) else res
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC error {err}")
    if not isinstance(res, tuple) or len(res) <= 1:
        return None
    return res[1] if len(res) == 2 else res[1:]


class _Sm90MoeRuntime:
    """NVRTC-compiled SM90a TMA+WGMMA MoE prefill kernels and TMA descriptor builder."""

    def __init__(self) -> None:
        self._driver = None
        self._nvrtc = None
        self._per_dev: dict[int, dict[str, Any]] = {}
        self._has_launch_ex = False
        self._pdl_cfg = None
        self._sm_count: dict[int, int] = {}
        self._tma_cache: dict[tuple, Any] = {}

    def _ensure(self, dev_idx: int | None = None) -> dict[str, Any]:
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        cached = self._per_dev.get(dev_idx)
        if cached is not None:
            _cu_check(self._driver, self._driver.cuCtxSetCurrent(cached["ctx"]))
            return cached
        driver, nvrtc = _import_cuda_bindings()
        self._driver = driver
        self._nvrtc = nvrtc
        _cu_check(driver, driver.cuInit(0))
        dev = _cu_check(driver, driver.cuDeviceGet(dev_idx))
        ctx = _cu_check(driver, driver.cuDevicePrimaryCtxRetain(dev))
        _cu_check(driver, driver.cuCtxSetCurrent(ctx))
        major, minor = torch.cuda.get_device_capability(dev_idx)
        if major < 9:
            raise RuntimeError(f"qwen4 moe_prefill requires Hopper sm_90a+, got sm_{major}{minor}")
        arch = "--gpu-architecture=compute_90a"
        prog = _nvrtc_check(
            nvrtc, nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode(), b"qwen4_moe_prefill.cu", 0, [], [])
        )
        err, = nvrtc.nvrtcCompileProgram(prog, 1, [arch.encode()])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            log_sz = _nvrtc_check(nvrtc, nvrtc.nvrtcGetProgramLogSize(prog))
            buf = b" " * log_sz
            _nvrtc_check(nvrtc, nvrtc.nvrtcGetProgramLog(prog, buf))
            raise RuntimeError(f"NVRTC compile failed:\n{buf.decode(errors='replace')}")
        ptx_sz = _nvrtc_check(nvrtc, nvrtc.nvrtcGetPTXSize(prog))
        ptx = b" " * ptx_sz
        _nvrtc_check(nvrtc, nvrtc.nvrtcGetPTX(prog, ptx))
        _nvrtc_check(nvrtc, nvrtc.nvrtcDestroyProgram(prog))
        mod = _cu_check(driver, driver.cuModuleLoadData(ptx))

        fns = {
            "ctx": ctx,
            "mod": mod,
            "router_topk": _cu_check(driver, driver.cuModuleGetFunction(mod, b"qwen4_router_topk_kernel")),
            "quant_shswiglu": _cu_check(driver, driver.cuModuleGetFunction(mod, b"qwen4_quant_shswiglu_kernel")),
            "align_hist": _cu_check(driver, driver.cuModuleGetFunction(mod, b"align_hist_kernel")),
            "align_scan": _cu_check(driver, driver.cuModuleGetFunction(mod, b"align_scan_kernel")),
            "align_scatter": _cu_check(driver, driver.cuModuleGetFunction(mod, b"align_scatter_kernel")),
            "w13_bm64": _cu_check(driver, driver.cuModuleGetFunction(mod, b"w13_tma_wgmma_bm64")),
            "w13_bm128": _cu_check(driver, driver.cuModuleGetFunction(mod, b"w13_tma_wgmma_bm128")),
            "w2_bm64": _cu_check(driver, driver.cuModuleGetFunction(mod, b"w2_tma_wgmma_bm64")),
            "w2_bm128": _cu_check(driver, driver.cuModuleGetFunction(mod, b"w2_tma_wgmma_bm128")),
            "combine": _cu_check(driver, driver.cuModuleGetFunction(mod, b"combine_routes_shared_kernel")),
        }

        for key, smem in (
            ("w13_bm64", _W13_BM64_SMEM_BYTES),
            ("w13_bm128", _W13_BM128_SMEM_BYTES),
            ("w2_bm64", _W2_BM64_SMEM_BYTES),
            ("w2_bm128", _W2_BM128_SMEM_BYTES),
        ):
            _cu_check(
                driver,
                driver.cuFuncSetAttribute(
                    fns[key],
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem,
                ),
            )

        self._sm_count[dev_idx] = torch.cuda.get_device_properties(dev_idx).multi_processor_count

        if not self._per_dev:
            self._has_launch_ex = hasattr(driver, "cuLaunchKernelEx") and hasattr(
                driver.CUlaunchAttributeID, "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION"
            )
            if self._has_launch_ex:
                attr_pdl = driver.CUlaunchAttribute()
                attr_pdl.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
                attr_pdl.value.programmaticStreamSerializationAllowed = 1
                cfg = driver.CUlaunchConfig()
                cfg.gridDimY, cfg.gridDimZ = 1, 1
                cfg.blockDimY, cfg.blockDimZ = 1, 1
                cfg.attrs = [attr_pdl]
                cfg.numAttrs = 1
                self._pdl_cfg = cfg
            else:
                self._pdl_cfg = None

        self._per_dev[dev_idx] = fns
        return fns

    def make_tma_desc(
        self,
        ptr: int,
        global_dim: tuple[int, ...],
        global_strides: tuple[int, ...],
        box_dim: tuple[int, ...],
        *,
        cache_key: tuple | None = None,
    ):
        """Encode a 128B-swizzled UINT8 TMA tensor map, strictly validating alignment and strides."""
        if cache_key is not None:
            cached = self._tma_cache.get(cache_key)
            if cached is not None:
                return cached
        if ptr % 16 != 0:
            raise ValueError(f"TMA base pointer {ptr:#x} is not 16-byte aligned")
        for s in global_strides:
            if s % 16 != 0:
                raise ValueError(f"TMA global stride {s} is not a multiple of 16 bytes")
        if box_dim[0] > 128 or box_dim[0] % 16 != 0:
            raise ValueError(f"TMA SWIZZLE_128B box_dim[0]={box_dim[0]} must be 16..128 bytes")
        driver = self._driver
        rank = len(global_dim)
        u32 = getattr(driver, "cuuint32_t", int)
        u64 = getattr(driver, "cuuint64_t", int)
        tma_map = _cu_check(
            driver,
            driver.cuTensorMapEncodeTiled(
                driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                u32(rank),
                ptr,
                [u64(x) for x in global_dim],
                [u64(x) for x in global_strides],
                [u32(x) for x in box_dim],
                [u32(1) for _ in range(rank)],
                driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
                driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ),
        )
        if cache_key is not None:
            if len(self._tma_cache) > 1024:
                self._tma_cache.clear()
            self._tma_cache[cache_key] = tma_map
        return tma_map

    def _launch(
        self,
        fn,
        grid_x: int,
        block_x: int,
        smem_bytes: int,
        stream_ptr: int,
        arg_ptrs,
        pdl: bool,
    ):
        driver = self._driver
        if pdl and self._pdl_cfg is not None:
            cfg = self._pdl_cfg
            cfg.gridDimX = grid_x
            cfg.blockDimX = block_x
            cfg.sharedMemBytes = smem_bytes
            cfg.hStream = stream_ptr
            _cu_check(driver, driver.cuLaunchKernelEx(cfg, fn, arg_ptrs, 0))
        else:
            _cu_check(
                driver,
                driver.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, smem_bytes, stream_ptr, arg_ptrs, 0),
            )

    def run_moe_prefill(
        self,
        hidden: Tensor,
        gate_w: Tensor,
        shared_gate_w: Tensor,
        sh_gate_up_w: Tensor,
        sh_down_w: Tensor,
        w13: Tensor,
        w13_scale: Tensor,
        w2: Tensor,
        w2_scale: Tensor,
        *,
        pdl: bool = False,
    ) -> Tensor:
        dev_idx = hidden.device.index if hidden.device.index is not None else torch.cuda.current_device()
        fns = self._ensure(dev_idx)
        rows = hidden.shape[0]
        if rows == 0:
            return torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=hidden.device)

        sm_count = self._sm_count[dev_idx]
        pdl_flag = 1 if (pdl and self._has_launch_ex) else 0
        routes = rows * TOPK
        bm = select_block_m(rows)
        bm_shift = 7 if bm == BM_LARGE else 6
        capacity = ((routes + EXPERTS * (bm - 1) + bm - 1) // bm) * bm
        max_blocks = capacity // bm
        device = hidden.device
        bf16, fp8, f32, i32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.int32

        # Stage 1a: cuBLAS BF16 dense projections (aligned N=256 and merged N=1024).
        router_logits = F.linear(hidden, gate_w)
        sh_gate_up = F.linear(hidden, sh_gate_up_w)

        xq = torch.empty((rows, HIDDEN), dtype=fp8, device=device)
        xs = torch.empty((rows, HIDDEN // GROUP), dtype=f32, device=device)
        topk_ids = torch.empty((rows, TOPK), dtype=i32, device=device)
        topk_w = torch.empty((rows, TOPK), dtype=f32, device=device)
        sh_act = torch.empty((rows, INTER), dtype=bf16, device=device)
        sh_gate_sig = torch.empty((rows,), dtype=bf16, device=device)

        stream = torch.cuda.current_stream(device).cuda_stream

        # Stage 1b: Packed u32 warp router top-8 + softmax renorm (__reduce_max_sync).
        rt_buf = ctypes.create_string_buffer(
            struct.pack("<QQQii", router_logits.data_ptr(), topk_ids.data_ptr(), topk_w.data_ptr(), rows, pdl_flag)
        )
        self._launch(
            fns["router_topk"], (rows + 7) // 8, 256, 0, stream, (ctypes.c_void_p * 1)(ctypes.addressof(rt_buf)), pdl
        )

        # Stage 1c: Vectorized 128-bit FP8 input quant + shared_gate dot + shared SwiGLU (256 threads).
        qs_buf = ctypes.create_string_buffer(
            struct.pack(
                "<QQQQQQQii",
                hidden.data_ptr(),
                shared_gate_w.data_ptr(),
                sh_gate_up.data_ptr(),
                xq.data_ptr(),
                xs.data_ptr(),
                sh_act.data_ptr(),
                sh_gate_sig.data_ptr(),
                rows,
                pdl_flag,
            )
        )
        self._launch(
            fns["quant_shswiglu"], rows, 256, 0, stream, (ctypes.c_void_p * 1)(ctypes.addressof(qs_buf)), pdl
        )

        # Stage 1d: cuBLAS BF16 shared-expert down projection (aligned N=2048).
        sh_down = F.linear(sh_act, sh_down_w)
        del router_logits, sh_gate_up, sh_act

        # Stage 2: Deterministic 3-kernel __match_any_sync GPU histogram route-align + inv_perm + topk_w_sorted.
        warp_hist = torch.empty((ALIGN_TOTAL_WARPS, EXPERTS), dtype=i32, device=device)
        expert_start = torch.empty((EXPERTS,), dtype=i32, device=device)
        sorted_ids = torch.empty((capacity,), dtype=i32, device=device)
        inv_perm = torch.empty((routes,), dtype=i32, device=device)
        topk_w_sorted = torch.empty((capacity,), dtype=f32, device=device)
        expert_ids = torch.empty((max_blocks,), dtype=i32, device=device)
        padded_rows = torch.empty((1,), dtype=i32, device=device)

        al_buf = ctypes.create_string_buffer(
            struct.pack(
                "<QQQQQQQQQiiii",
                topk_ids.data_ptr(),
                topk_w.data_ptr(),
                warp_hist.data_ptr(),
                expert_start.data_ptr(),
                sorted_ids.data_ptr(),
                inv_perm.data_ptr(),
                topk_w_sorted.data_ptr(),
                expert_ids.data_ptr(),
                padded_rows.data_ptr(),
                routes,
                bm_shift,
                pdl_flag,
                0,
            )
        )
        al_args = (ctypes.c_void_p * 1)(ctypes.addressof(al_buf))
        self._launch(fns["align_hist"], NUM_ALIGN_CTAS, 128, 0, stream, al_args, pdl)
        self._launch(fns["align_scan"], 1, 1024, 0, stream, al_args, pdl)
        self._launch(fns["align_scatter"], NUM_ALIGN_CTAS, 128, 0, stream, al_args, pdl)
        del topk_ids, topk_w, warp_hist, expert_start

        # Stage 3: SM90 TMA+WGMMA W13 grouped GEMM + SwiGLU + FP8 quant + async TMA store.
        aq = torch.empty((capacity, INTER), dtype=fp8, device=device)
        aq_scale = torch.empty((capacity, INTER // GROUP), dtype=f32, device=device)

        desc_w13 = self.make_tma_desc(
            w13.data_ptr(),
            (HIDDEN, 2 * INTER, EXPERTS),
            (HIDDEN, 2 * INTER * HIDDEN),
            (128, 128, 1),
            cache_key=(dev_idx, "w13", w13.data_ptr()),
        )
        desc_aq = self.make_tma_desc(
            aq.data_ptr(),
            (INTER, capacity),
            (INTER,),
            (128, 64),
        )
        w13_buf = ctypes.create_string_buffer(
            struct.pack(
                "<QQQQQQQii",
                xq.data_ptr(),
                xs.data_ptr(),
                w13_scale.data_ptr(),
                sorted_ids.data_ptr(),
                expert_ids.data_ptr(),
                padded_rows.data_ptr(),
                aq_scale.data_ptr(),
                routes,
                pdl_flag,
            )
        )
        w13_args = (ctypes.c_void_p * 3)(
            desc_w13.getPtr(),
            desc_aq.getPtr(),
            ctypes.addressof(w13_buf),
        )
        is_large = bm == BM_LARGE
        w13_fn = fns["w13_bm128"] if is_large else fns["w13_bm64"]
        w13_smem = _W13_BM128_SMEM_BYTES if is_large else _W13_BM64_SMEM_BYTES
        w13_grid = min(sm_count, max_blocks * (INTER // GROUP))
        self._launch(w13_fn, w13_grid, 384, w13_smem, stream, w13_args, pdl)
        del xq, xs, sorted_ids

        # Stage 4: SM90 TMA+WGMMA W2 grouped GEMM + SMEM metadata preload + 2D TMA store.
        down_sorted = torch.empty((capacity, HIDDEN), dtype=bf16, device=device)
        desc_w2 = self.make_tma_desc(
            w2.data_ptr(),
            (INTER, HIDDEN, EXPERTS),
            (INTER, HIDDEN * INTER),
            (128, 128, 1),
            cache_key=(dev_idx, "w2", w2.data_ptr()),
        )
        desc_down = self.make_tma_desc(
            down_sorted.data_ptr(),
            (HIDDEN * 2, capacity),
            (HIDDEN * 2,),
            (128, 64),
        )
        w2_buf = ctypes.create_string_buffer(
            struct.pack(
                "<QQQQQii",
                aq_scale.data_ptr(),
                w2_scale.data_ptr(),
                expert_ids.data_ptr(),
                padded_rows.data_ptr(),
                topk_w_sorted.data_ptr(),
                routes,
                pdl_flag,
            )
        )
        w2_args = (ctypes.c_void_p * 4)(
            desc_aq.getPtr(),
            desc_w2.getPtr(),
            desc_down.getPtr(),
            ctypes.addressof(w2_buf),
        )
        w2_fn = fns["w2_bm128"] if is_large else fns["w2_bm64"]
        w2_smem = _W2_BM128_SMEM_BYTES if is_large else _W2_BM64_SMEM_BYTES
        w2_grid = min(sm_count, max_blocks * (HIDDEN // 256))
        self._launch(w2_fn, w2_grid, 384, w2_smem, stream, w2_args, pdl)
        del aq, aq_scale, expert_ids, padded_rows, topk_w_sorted

        # Stage 5: Deterministic slot-ordered combine via inv_perm fused with gated shared-expert output.
        out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)
        comb_buf = ctypes.create_string_buffer(
            struct.pack(
                "<QQQQQii",
                down_sorted.data_ptr(),
                inv_perm.data_ptr(),
                sh_down.data_ptr(),
                sh_gate_sig.data_ptr(),
                out.data_ptr(),
                rows,
                pdl_flag,
            )
        )
        self._launch(
            fns["combine"], rows, 256, 0, stream, (ctypes.c_void_p * 1)(ctypes.addressof(comb_buf)), pdl
        )
        return out


_RUNTIME = _Sm90MoeRuntime()


def _check(name: str, tensor: Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tensor.device != device
    ):
        raise ValueError(
            f"moe_prefill: {name} must be contiguous {dtype} {shape} on {device}, "
            f"got {tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
        )


def block_operands_prefill(block: Any) -> tuple[Tensor, ...]:
    """A Qwen4SparseMoeBlock's weights in moe_prefill's argument order (using merged shared gate_up_weight)."""
    shared, experts = block.shared_expert, block.experts
    gate_up = getattr(shared, "gate_up_weight", None)
    if gate_up is None:
        gate_up = torch.cat((shared.gate_proj.weight, shared.up_proj.weight), dim=0)
    return (
        block.gate.weight,
        block.shared_expert_gate.weight,
        gate_up,
        shared.down_proj.weight,
        experts.w13,
        experts.w13_scale,
        experts.w2,
        experts.w2_scale,
    )


def moe_prefill(
    hidden: Tensor,
    gate_w: Tensor,
    shared_gate_w: Tensor,
    sh_gate_up_w: Tensor,
    sh_down_w: Tensor,
    w13: Tensor,
    w13_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    *,
    pdl: bool = False,
) -> Tensor:
    """Qwen4 MoE block output (routed top-8 FP8 experts + gated shared expert), BF16 [T, 2048]."""
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
        raise ValueError(f"moe_prefill: hidden must be [T, {HIDDEN}], got {tuple(hidden.shape)}")
    if not hidden.is_cuda:
        raise ValueError(f"moe_prefill: requires CUDA tensors, got {hidden.device}")
    rows = hidden.shape[0]
    device = hidden.device
    bf16, fp8, f32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32
    _check("hidden", hidden, (rows, HIDDEN), bf16, device)
    _check("gate_w", gate_w, (EXPERTS, HIDDEN), bf16, device)
    _check("shared_gate_w", shared_gate_w, (1, HIDDEN), bf16, device)
    _check("sh_gate_up_w", sh_gate_up_w, (2 * INTER, HIDDEN), bf16, device)
    _check("sh_down_w", sh_down_w, (HIDDEN, INTER), bf16, device)
    _check("w13", w13, (EXPERTS, 2 * INTER, HIDDEN), fp8, device)
    _check("w13_scale", w13_scale, (EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), f32, device)
    _check("w2", w2, (EXPERTS, HIDDEN, INTER), fp8, device)
    _check("w2_scale", w2_scale, (EXPERTS, HIDDEN // GROUP, INTER // GROUP), f32, device)
    return _RUNTIME.run_moe_prefill(
        hidden, gate_w, shared_gate_w, sh_gate_up_w, sh_down_w, w13, w13_scale, w2, w2_scale, pdl=pdl
    )


def warmup_moe_prefill(device: torch.device | str) -> None:
    """Compile and cache the SM90a NVRTC module outside live serving traffic."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"warmup_moe_prefill requires a CUDA device, got {dev}")
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _RUNTIME._ensure(dev_idx)


__all__ = [
    "BM_LARGE",
    "BM_LARGE_THRESHOLD",
    "BM_SMALL",
    "EXPERTS",
    "GROUP",
    "HIDDEN",
    "INTER",
    "MODE_ENV",
    "MODES",
    "TOPK",
    "block_operands_prefill",
    "moe_prefill",
    "prefill_mode",
    "select_block_m",
    "warmup_moe_prefill",
]
