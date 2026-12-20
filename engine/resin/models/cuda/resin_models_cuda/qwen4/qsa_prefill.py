"""Fused Hopper SM90 QSA prefill attention with sigmoid output gate (RESIN_QWEN4_QSA_PREFILL=fused).

Replaces the reference prompt path (``attention.block_keys``, FP32 ``indexing.select_blocks``,
``indexing.sparse_pages`` CSR, FlashInfer FA2 decode wrapper, and separate ``sigmoid_gate``)
with an adaptive Hopper SM90 pipeline that speeds up both short cached-tail continuations
and long-prompt prefills monotonically:

1. ``_block_keys_kernel`` (Triton): single-launch 4-token FP32 mean -> BF16 -> one-centered
   RMSNorm -> BF16 -> partial NeoX RoPE -> BF16 (supports ``SHIFT=0`` for target, ``SHIFT=1``
   for MTP).
2. ``_qsa_score_wgmma_kernel`` (Triton): adaptive ``BM=16`` (N<=128, M=64 WGMMA) / ``BM=32``
   (N>128, M=128 WGMMA) BF16-TC FP32-accumulate scoring ``sum_h relu(q_h . k_block) / sqrt(d)``
   in L2-resident <=16 MiB chunks with runtime ``num_splits`` saturating >=264 CTAs.
3. ``qsa_topk512_radix`` / ``qsa_topk512_radix_sorted`` (NVRTC CUDA, 512 threads, ``float4``
   vectorized): exact FP32 radix top-k with deterministic lowest-index-first tie-breaking.
   The union path uses the 2-pass unordered kernel (emits ``> T1`` in Pass 2 and finishes in
   SMEM with zero extra global reads); the direct-unit path uses the strictly-ascending sorted
   kernel for bit-exact determinism and L2 locality without ``torch.sort``.
4. Adaptive block-sparse attention + fused BF16 ``sigmoid(gate)`` epilogue:
   - ``N <= 16``: direct-unit Split-KV (``_qsa_direct_split_kernel`` + ``_qsa_direct_merge_kernel``),
     reading ``selected[q, top]`` straight from 128-token KV units with zero union overhead.
   - ``16 < N <= 32``: causal-bounded ``BQ=8`` (M=64 WGMMA) Split-KV
     (``qsa_build_union_8`` + ``_qsa_union_split_kernel`` + ``_qsa_direct_merge_kernel``)
     to saturate all 132 H200 SMs.
   - ``32 < N <= 512``: causal-bounded ``BQ=8`` (M=64 WGMMA) single-pass
     (``qsa_build_union_8`` + ``_qsa_union_attn_kernel``) with fused ``sigmoid(gate)``.
   - ``N > 512``: causal-bounded ``BQ=16`` (M=128 WGMMA) single-pass
     (``qsa_build_union_16`` + ``_qsa_union_attn_kernel``) with fused ``sigmoid(gate)``.

Every Triton kernel puts all runtime integer/stride arguments in ``do_not_specialize`` and
``warmup_qsa_prefill`` pre-compiles all constexpr specializations at startup, eliminating live
Triton JIT stalls during serving. Kernel sources take no postponed annotations.
"""

import ctypes
import math
import os
import struct

import torch
import triton
import triton.language as tl
from torch import Tensor

MODE_ENV = "RESIN_QWEN4_QSA_PREFILL"
MODES = ("reference", "fused")
PAGE_TOKENS = 128
LOG2E = 1.4426950408889634

DIRECT_SPLIT_MAX_Q = 16
BQ8_SPLIT_MAX_Q = 32
BQ8_MAX_Q = 512
ENTRIES = 8
QUERY_ROWS = 16
TARGET_PROGRAMS = 264
MERGE_SLICE = 32
SCORE_CHUNK_MB = 16

PDL_KERNELS = {
    "_block_keys_kernel": (),
    "_qsa_score_wgmma_kernel": (),
    "_qsa_direct_split_kernel": (),
    "_qsa_direct_fused_kernel": (),
    "_qsa_direct_merge_kernel": (),
    "_qsa_union_attn_kernel": (),
    "_qsa_union_split_kernel": (),
}


def prefill_mode() -> str:
    """The QSA prefill attention chosen by RESIN_QWEN4_QSA_PREFILL (unset: "reference"); unknown values are errors."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ void pdl_wait(int pdl) {
#if __CUDA_ARCH__ >= 900
    if (pdl) asm volatile("griddepcontrol.wait;\n");
#else
    (void)pdl;
#endif
}

__device__ __forceinline__ void pdl_trigger(int pdl) {
#if __CUDA_ARCH__ >= 900
    if (pdl) asm volatile("griddepcontrol.launch_dependents;\n");
#else
    (void)pdl;
#endif
}

__device__ __forceinline__ uint32_t float_to_ord(float x) {
    if (!(x > 0.0f)) return 0u;
    return __float_as_uint(x);
}

template <int N_BINS>
__device__ __forceinline__ void find_radix_threshold_512(
    const uint32_t* __restrict__ hist,
    int target,
    int tid,
    int* s_warp_tot,
    int* s_warp_base,
    int* s_T,
    int* s_gt
) {
    constexpr int PER_T = N_BINS / 512;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int local_sum = 0;
    #pragma unroll
    for (int j = 0; j < PER_T; ++j) {
        int orig = (N_BINS - 1) - (tid * PER_T + j);
        local_sum += (int)hist[orig];
    }
    int incl = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp_tot[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < 16) ? s_warp_tot[lane] : 0;
        int w_incl = v;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane < 16) s_warp_base[lane] = w_incl - v;
    }
    __syncthreads();
    int base = s_warp_base[warp] + (incl - local_sum);
    #pragma unroll
    for (int j = 0; j < PER_T; ++j) {
        int orig = (N_BINS - 1) - (tid * PER_T + j);
        int c = (int)hist[orig];
        int next = base + c;
        if (base < target && next >= target) {
            *s_T = orig;
            *s_gt = base;
        }
        base = next;
    }
    __syncthreads();
}

struct TopkParams {
    uint64_t scores;
    uint64_t positions;
    uint64_t out_selected;
    int64_t score_stride;
    int32_t M;
    int32_t q_offset;
    int32_t NB;
    int32_t top;
    int32_t block;
    int32_t pdl;
};

// Fast 2-pass float4-vectorized exact FP32 radix top-k (unordered emit for union builder).
// Pass 1: 11-bit histogram -> T1. Pass 2: emit > T1 directly + buffer == T1 in SMEM -> finish in SMEM.
extern "C" __global__ void __launch_bounds__(512) qsa_topk512_radix(const TopkParams p) {
    const int row_idx = blockIdx.x;
    if (row_idx >= p.M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int top = p.top;
    pdl_wait(p.pdl);
    const long long pos = reinterpret_cast<const long long*>(p.positions)[p.q_offset + row_idx];
    int complete = (int)((pos + 1LL) / (long long)p.block);
    if (complete > p.NB) complete = p.NB;
    int* out_row = reinterpret_cast<int*>(p.out_selected) + (size_t)(p.q_offset + row_idx) * top;

    if (complete <= top) {
        for (int j = tid; j < top; j += 512) {
            out_row[j] = (j < complete) ? j : 0x7FFFFFFF;
        }
        pdl_trigger(p.pdl);
        return;
    }

    const float* row = reinterpret_cast<const float*>(p.scores) + (size_t)row_idx * p.score_stride;
    const int vec_n = complete >> 2;
    const int tail_start = vec_n << 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_val[4096];
    __shared__ int s_cand_idx[4096];
    __shared__ int s_warp_tot[16];
    __shared__ int s_warp_base[16];
    __shared__ int s_T1, s_gt1, s_T2, s_gt2, s_T3, s_gt3;
    __shared__ int s_out_cnt, s_cand_cnt, s_chunk_tot;

    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0u;
    if (tid == 0) { s_out_cnt = 0; s_cand_cnt = 0; }
    __syncthreads();

    for (int i = tid; i < vec_n; i += 512) {
        float4 v = row4[i];
        atomicAdd(&s_hist[float_to_ord(v.x) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.y) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.z) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.w) >> 20], 1u);
    }
    for (int b = tail_start + tid; b < complete; b += 512) {
        atomicAdd(&s_hist[float_to_ord(row[b]) >> 20], 1u);
    }
    __syncthreads();

    find_radix_threshold_512<2048>(s_hist, top, tid, s_warp_tot, s_warp_base, &s_T1, &s_gt1);
    const uint32_t T1 = (uint32_t)s_T1;
    const int rem1 = top - s_gt1;
    const int eq1 = (int)s_hist[T1];
    __syncthreads();

    for (int i = tid; i < 1024; i += 512) s_hist[i] = 0u;
    __syncthreads();

    const bool use_smem_cand = (eq1 <= 4096);
    for (int i = tid; i < vec_n; i += 512) {
        float4 v = row4[i];
        uint32_t us[4] = {
            float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)
        };
        int b0 = i << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t u = us[k];
            uint32_t b1 = u >> 20;
            if (b1 > T1) {
                int dst = atomicAdd(&s_out_cnt, 1);
                if (dst < top) out_row[dst] = b0 + k;
            } else if (b1 == T1) {
                atomicAdd(&s_hist[(u >> 10) & 0x3FFu], 1u);
                if (use_smem_cand) {
                    int c = atomicAdd(&s_cand_cnt, 1);
                    s_cand_val[c] = u;
                    s_cand_idx[c] = b0 + k;
                }
            }
        }
    }
    for (int b = tail_start + tid; b < complete; b += 512) {
        uint32_t u = float_to_ord(row[b]);
        uint32_t b1 = u >> 20;
        if (b1 > T1) {
            int dst = atomicAdd(&s_out_cnt, 1);
            if (dst < top) out_row[dst] = b;
        } else if (b1 == T1) {
            atomicAdd(&s_hist[(u >> 10) & 0x3FFu], 1u);
            if (use_smem_cand) {
                int c = atomicAdd(&s_cand_cnt, 1);
                s_cand_val[c] = u;
                s_cand_idx[c] = b;
            }
        }
    }
    __syncthreads();

    find_radix_threshold_512<1024>(s_hist, rem1, tid, s_warp_tot, s_warp_base, &s_T2, &s_gt2);
    const uint32_t T2 = (uint32_t)s_T2;
    const int rem2 = rem1 - s_gt2;
    __syncthreads();

    for (int i = tid; i < 1024; i += 512) s_hist[i] = 0u;
    __syncthreads();

    if (use_smem_cand) {
        const int n_cand = s_cand_cnt;
        for (int c = tid; c < n_cand; c += 512) {
            uint32_t u = s_cand_val[c];
            uint32_t b2 = (u >> 10) & 0x3FFu;
            if (b2 > T2) {
                int dst = atomicAdd(&s_out_cnt, 1);
                if (dst < top) out_row[dst] = s_cand_idx[c];
            } else if (b2 == T2) {
                atomicAdd(&s_hist[u & 0x3FFu], 1u);
            }
        }
        __syncthreads();

        find_radix_threshold_512<1024>(s_hist, rem2, tid, s_warp_tot, s_warp_base, &s_T3, &s_gt3);
        const uint32_t T3 = (uint32_t)s_T3;
        const int rem3 = rem2 - s_gt3;
        const int eq3 = (int)s_hist[T3];
        __syncthreads();

        if (rem3 >= eq3) {
            // Take all elements with == T3 directly from SMEM (zero extra global reads!)
            for (int c = tid; c < n_cand; c += 512) {
                uint32_t u = s_cand_val[c];
                if (((u >> 10) & 0x3FFu) == T2 && (u & 0x3FFu) >= T3) {
                    int dst = atomicAdd(&s_out_cnt, 1);
                    if (dst < top) out_row[dst] = s_cand_idx[c];
                }
            }
            pdl_trigger(p.pdl);
            return;
        }

        for (int c = tid; c < n_cand; c += 512) {
            uint32_t u = s_cand_val[c];
            if (((u >> 10) & 0x3FFu) == T2 && (u & 0x3FFu) > T3) {
                int dst = atomicAdd(&s_out_cnt, 1);
                if (dst < top) out_row[dst] = s_cand_idx[c];
            }
        }
        __syncthreads();

        // Exact lowest-index-first tie-breaking when rem3 < eq3
        int rem_left = rem3;
        const uint32_t thresh = (T1 << 20) | (T2 << 10) | T3;
        for (int base = 0; base < complete && rem_left > 0; base += 512) {
            int b = base + tid;
            bool is_tie = (b < complete) && (float_to_ord(row[b]) == thresh);
            unsigned int bal = __ballot_sync(0xFFFFFFFFu, is_tie);
            int lane_off = __popc(bal & ((1u << lane) - 1u));
            if (lane == 0) s_warp_tot[warp] = __popc(bal);
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 16) ? s_warp_tot[lane] : 0;
                int w_incl = v;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                    if (lane >= off) w_incl += up;
                }
                if (lane < 16) s_warp_base[lane] = w_incl - v;
                if (lane == 15) s_chunk_tot = w_incl;
            }
            __syncthreads();
            if (is_tie) {
                int rank = s_warp_base[warp] + lane_off;
                if (rank < rem_left) {
                    int dst = atomicAdd(&s_out_cnt, 1);
                    if (dst < top) out_row[dst] = b;
                }
            }
            rem_left -= s_chunk_tot;
            __syncthreads();
        }
    } else {
        for (int i = tid; i < vec_n; i += 512) {
            float4 v = row4[i];
            uint32_t us[4] = {
                float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)
            };
            int b0 = i << 2;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t u = us[k];
                if ((u >> 20) == T1) {
                    uint32_t b2 = (u >> 10) & 0x3FFu;
                    if (b2 > T2) {
                        int dst = atomicAdd(&s_out_cnt, 1);
                        if (dst < top) out_row[dst] = b0 + k;
                    } else if (b2 == T2) {
                        atomicAdd(&s_hist[u & 0x3FFu], 1u);
                    }
                }
            }
        }
        for (int b = tail_start + tid; b < complete; b += 512) {
            uint32_t u = float_to_ord(row[b]);
            if ((u >> 20) == T1) {
                uint32_t b2 = (u >> 10) & 0x3FFu;
                if (b2 > T2) {
                    int dst = atomicAdd(&s_out_cnt, 1);
                    if (dst < top) out_row[dst] = b;
                } else if (b2 == T2) {
                    atomicAdd(&s_hist[u & 0x3FFu], 1u);
                }
            }
        }
        __syncthreads();

        find_radix_threshold_512<1024>(s_hist, rem2, tid, s_warp_tot, s_warp_base, &s_T3, &s_gt3);
        const uint32_t T3 = (uint32_t)s_T3;
        const int rem3 = rem2 - s_gt3;
        __syncthreads();

        for (int b = tid; b < complete; b += 512) {
            uint32_t u = float_to_ord(row[b]);
            if ((u >> 20) == T1 && ((u >> 10) & 0x3FFu) == T2 && (u & 0x3FFu) > T3) {
                int dst = atomicAdd(&s_out_cnt, 1);
                if (dst < top) out_row[dst] = b;
            }
        }
        __syncthreads();

        int rem_left = rem3;
        const uint32_t thresh = (T1 << 20) | (T2 << 10) | T3;
        for (int base = 0; base < complete && rem_left > 0; base += 512) {
            int b = base + tid;
            bool is_tie = (b < complete) && (float_to_ord(row[b]) == thresh);
            unsigned int bal = __ballot_sync(0xFFFFFFFFu, is_tie);
            int lane_off = __popc(bal & ((1u << lane) - 1u));
            if (lane == 0) s_warp_tot[warp] = __popc(bal);
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 16) ? s_warp_tot[lane] : 0;
                int w_incl = v;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                    if (lane >= off) w_incl += up;
                }
                if (lane < 16) s_warp_base[lane] = w_incl - v;
                if (lane == 15) s_chunk_tot = w_incl;
            }
            __syncthreads();
            if (is_tie) {
                int rank = s_warp_base[warp] + lane_off;
                if (rank < rem_left) {
                    int dst = atomicAdd(&s_out_cnt, 1);
                    if (dst < top) out_row[dst] = b;
                }
            }
            rem_left -= s_chunk_tot;
            __syncthreads();
        }
    }
    pdl_trigger(p.pdl);
}

// Strictly-ascending deterministic FP32 radix top-k for direct-unit attention (no torch.sort needed).
extern "C" __global__ void __launch_bounds__(512) qsa_topk512_radix_sorted(const TopkParams p) {
    const int row_idx = blockIdx.x;
    if (row_idx >= p.M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int top = p.top;
    pdl_wait(p.pdl);
    const long long pos = reinterpret_cast<const long long*>(p.positions)[p.q_offset + row_idx];
    int complete = (int)((pos + 1LL) / (long long)p.block);
    if (complete > p.NB) complete = p.NB;
    int* out_row = reinterpret_cast<int*>(p.out_selected) + (size_t)(p.q_offset + row_idx) * top;

    if (complete <= top) {
        for (int j = tid; j < top; j += 512) {
            out_row[j] = (j < complete) ? j : 0x7FFFFFFF;
        }
        pdl_trigger(p.pdl);
        return;
    }

    const float* row = reinterpret_cast<const float*>(p.scores) + (size_t)row_idx * p.score_stride;
    const int vec_n = complete >> 2;
    const int tail_start = vec_n << 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_val[4096];
    __shared__ int s_warp_tot[16];
    __shared__ int s_warp_base[16];
    __shared__ int s_T1, s_gt1, s_T2, s_gt2, s_T3, s_gt3;
    __shared__ int s_cand_cnt, s_chunk_tot, s_chunk_ties;

    for (int i = tid; i < 2048; i += 512) s_hist[i] = 0u;
    if (tid == 0) { s_cand_cnt = 0; }
    __syncthreads();

    for (int i = tid; i < vec_n; i += 512) {
        float4 v = row4[i];
        atomicAdd(&s_hist[float_to_ord(v.x) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.y) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.z) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.w) >> 20], 1u);
    }
    for (int b = tail_start + tid; b < complete; b += 512) {
        atomicAdd(&s_hist[float_to_ord(row[b]) >> 20], 1u);
    }
    __syncthreads();

    find_radix_threshold_512<2048>(s_hist, top, tid, s_warp_tot, s_warp_base, &s_T1, &s_gt1);
    const uint32_t T1 = (uint32_t)s_T1;
    const int rem1 = top - s_gt1;
    const int eq1 = (int)s_hist[T1];
    __syncthreads();

    for (int i = tid; i < 1024; i += 512) s_hist[i] = 0u;
    __syncthreads();

    const bool use_smem_cand = (eq1 <= 4096);
    for (int i = tid; i < vec_n; i += 512) {
        float4 v = row4[i];
        uint32_t us[4] = {
            float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)
        };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t u = us[k];
            if ((u >> 20) == T1) {
                atomicAdd(&s_hist[(u >> 10) & 0x3FFu], 1u);
                if (use_smem_cand) {
                    int c = atomicAdd(&s_cand_cnt, 1);
                    s_cand_val[c] = u;
                }
            }
        }
    }
    for (int b = tail_start + tid; b < complete; b += 512) {
        uint32_t u = float_to_ord(row[b]);
        if ((u >> 20) == T1) {
            atomicAdd(&s_hist[(u >> 10) & 0x3FFu], 1u);
            if (use_smem_cand) {
                int c = atomicAdd(&s_cand_cnt, 1);
                s_cand_val[c] = u;
            }
        }
    }
    __syncthreads();

    find_radix_threshold_512<1024>(s_hist, rem1, tid, s_warp_tot, s_warp_base, &s_T2, &s_gt2);
    const uint32_t T2 = (uint32_t)s_T2;
    const int rem2 = rem1 - s_gt2;
    __syncthreads();

    for (int i = tid; i < 1024; i += 512) s_hist[i] = 0u;
    __syncthreads();

    if (use_smem_cand) {
        const int n_cand = s_cand_cnt;
        for (int c = tid; c < n_cand; c += 512) {
            uint32_t u = s_cand_val[c];
            if (((u >> 10) & 0x3FFu) == T2) {
                atomicAdd(&s_hist[u & 0x3FFu], 1u);
            }
        }
    } else {
        for (int i = tid; i < vec_n; i += 512) {
            float4 v = row4[i];
            uint32_t us[4] = {
                float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)
            };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t u = us[k];
                if ((u >> 20) == T1 && ((u >> 10) & 0x3FFu) == T2) {
                    atomicAdd(&s_hist[u & 0x3FFu], 1u);
                }
            }
        }
        for (int b = tail_start + tid; b < complete; b += 512) {
            uint32_t u = float_to_ord(row[b]);
            if ((u >> 20) == T1 && ((u >> 10) & 0x3FFu) == T2) {
                atomicAdd(&s_hist[u & 0x3FFu], 1u);
            }
        }
    }
    __syncthreads();

    find_radix_threshold_512<1024>(s_hist, rem2, tid, s_warp_tot, s_warp_base, &s_T3, &s_gt3);
    const uint32_t T3 = (uint32_t)s_T3;
    int tie_rem = rem2 - s_gt3;
    const uint32_t thresh = (T1 << 20) | (T2 << 10) | T3;
    __syncthreads();

    int out_cnt = 0;
    for (int base = 0; base < complete && out_cnt < top; base += 512) {
        int b = base + tid;
        uint32_t u = (b < complete) ? float_to_ord(row[b]) : 0u;
        bool take = (b < complete) && (u > thresh);

        if (tie_rem > 0) {
            bool is_eq = (b < complete) && (u == thresh);
            unsigned int eq_bal = __ballot_sync(0xFFFFFFFFu, is_eq);
            int eq_lane = __popc(eq_bal & ((1u << lane) - 1u));
            if (lane == 0) s_warp_tot[warp] = __popc(eq_bal);
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 16) ? s_warp_tot[lane] : 0;
                int w_incl = v;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                    if (lane >= off) w_incl += up;
                }
                if (lane < 16) s_warp_base[lane] = w_incl - v;
                if (lane == 15) s_chunk_ties = w_incl;
            }
            __syncthreads();
            if (is_eq) {
                int rank = s_warp_base[warp] + eq_lane;
                if (rank < tie_rem) take = true;
            }
            int chunk_ties = s_chunk_ties;
            tie_rem = (tie_rem > chunk_ties) ? (tie_rem - chunk_ties) : 0;
            __syncthreads();
        }

        unsigned int bal = __ballot_sync(0xFFFFFFFFu, take);
        int lane_off = __popc(bal & ((1u << lane) - 1u));
        if (lane == 0) s_warp_tot[warp] = __popc(bal);
        __syncthreads();
        if (warp == 0) {
            int v = (lane < 16) ? s_warp_tot[lane] : 0;
            int w_incl = v;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (lane >= off) w_incl += up;
            }
            if (lane < 16) s_warp_base[lane] = w_incl - v;
            if (lane == 15) s_chunk_tot = w_incl;
        }
        __syncthreads();
        if (take) {
            int dst = out_cnt + s_warp_base[warp] + lane_off;
            if (dst < top) out_row[dst] = b;
        }
        out_cnt += s_chunk_tot;
        __syncthreads();
    }
    pdl_trigger(p.pdl);
}

struct UnionParams {
    uint64_t selected;
    uint64_t positions;
    uint64_t units;
    uint64_t union_kv_rows;
    uint64_t union_masks;
    uint64_t union_counts;
    int32_t N;
    int32_t NB;
    int32_t top;
    int32_t max_union;
    int32_t stripe_blocks;
    int32_t layer;
    int32_t rows_per_unit;
    int32_t block;
    int32_t page;
    int32_t pdl;
};

template <int BQ, typename MaskT>
__device__ __forceinline__ void build_union_impl(const UnionParams p, uint32_t* smem_words) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_base = group * BQ;
    if (q_base >= p.N) return;
    const int nq = (q_base + BQ <= p.N) ? BQ : (p.N - q_base);

    pdl_wait(p.pdl);

    const int* sel = reinterpret_cast<const int*>(p.selected);
    const long long* pos_arr = reinterpret_cast<const long long*>(p.positions);
    const int* units = reinterpret_cast<const int*>(p.units);
    int* out_kv_rows = reinterpret_cast<int*>(p.union_kv_rows) + (size_t)group * p.max_union;
    MaskT* out_masks = reinterpret_cast<MaskT*>(p.union_masks) + (size_t)group * p.max_union;
    int* out_cnt = reinterpret_cast<int*>(p.union_counts);

    const int stripe = p.stripe_blocks;
    const int blocks_per_word = (BQ == 8) ? 4 : 2;
    const int mask_shift = (BQ == 8) ? 3 : 4;
    const uint32_t mask_bits = (BQ == 8) ? 0xFFu : 0xFFFFu;
    const int blocks_per_page = p.page / p.block;

    __shared__ int s_limits[BQ];
    __shared__ int s_group_nb;
    __shared__ int s_total;
    __shared__ int s_warp_tot[8];
    __shared__ int s_warp_base[8];
    __shared__ int s_chunk_tot;

    if (tid == 0) {
        s_total = 0;
        s_group_nb = 0;
    }
    __syncthreads();

    if (tid < BQ) {
        if (tid < nq) {
            int comp = (int)((pos_arr[q_base + tid] + 1LL) / (long long)p.block);
            if (comp > p.NB) comp = p.NB;
            s_limits[tid] = (comp < p.top) ? comp : p.top;
            atomicMax(&s_group_nb, comp);
        } else {
            s_limits[tid] = 0;
        }
    }
    __syncthreads();

    // Bound stripe scan to the group's causal upper bound (cuts causal prefill scan in half!)
    const int group_nb = s_group_nb;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = nq * p.top;

    for (int s0 = 0; s0 < group_nb; s0 += stripe) {
        int s_len = group_nb - s0;
        if (s_len > stripe) s_len = stripe;
        int w_len = (s_len + blocks_per_word - 1) / blocks_per_word;
        for (int i = tid; i < w_len; i += 256) smem_words[i] = 0u;
        __syncthreads();

        for (int idx = tid; idx < total_pairs; idx += 256) {
            int q = idx / p.top;
            int k = idx - q * p.top;
            if (k < s_limits[q]) {
                int b = sel[(size_t)(q_base + q) * p.top + k];
                int rel = b - s0;
                if ((unsigned int)rel < (unsigned int)s_len) {
                    int w = rel / blocks_per_word;
                    int slot = rel - w * blocks_per_word;
                    uint32_t bit = 1u << (slot * (1 << mask_shift) + q);
                    atomicOr(&smem_words[w], bit);
                }
            }
        }
        __syncthreads();

        for (int base = 0; base < s_len; base += 256) {
            int rel = base + tid;
            uint32_t m = 0u;
            if (rel < s_len) {
                int w = rel / blocks_per_word;
                int slot = rel - w * blocks_per_word;
                m = (smem_words[w] >> (slot * (1 << mask_shift))) & mask_bits;
            }
            bool nz = (m != 0u);
            unsigned int ballot = __ballot_sync(0xFFFFFFFFu, nz);
            int lane_off = __popc(ballot & ((1u << lane) - 1u));
            if (lane == 0) s_warp_tot[warp] = __popc(ballot);
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 8) ? s_warp_tot[lane] : 0;
                int w_incl = v;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                    if (lane >= off) w_incl += up;
                }
                if (lane < 8) s_warp_base[lane] = w_incl - v;
                if (lane == 7) s_chunk_tot = w_incl;
            }
            __syncthreads();
            if (nz) {
                int dst = s_total + s_warp_base[warp] + lane_off;
                int blk = s0 + rel;
                int page_idx = blk / blocks_per_page;
                int blk_in_page = blk - page_idx * blocks_per_page;
                int base_row = (units[page_idx] + p.layer) * p.rows_per_unit + blk_in_page * p.block;
                out_kv_rows[dst] = base_row;
                out_masks[dst] = (MaskT)m;
            }
            __syncthreads();
            if (tid == 0) s_total += s_chunk_tot;
            __syncthreads();
        }
    }
    if (tid == 0) out_cnt[group] = s_total;
    pdl_trigger(p.pdl);
}

extern "C" __global__ void __launch_bounds__(256) qsa_build_union_8(const UnionParams p) {
    extern __shared__ uint32_t smem_words[];
    build_union_impl<8, unsigned char>(p, smem_words);
}

extern "C" __global__ void __launch_bounds__(256) qsa_build_union_16(const UnionParams p) {
    extern __shared__ uint32_t smem_words[];
    build_union_impl<16, uint16_t>(p, smem_words);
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


class _CudaMod:
    def __init__(self):
        self._driver = None
        self._nvrtc = None
        self._per_dev: dict[int, tuple] = {}
        self._has_launch_ex = False
        self._pdl_cfg = None

    def _ensure(self):
        dev_idx = torch.cuda.current_device()
        cached = self._per_dev.get(dev_idx)
        if cached is not None:
            _cu_check(self._driver, self._driver.cuCtxSetCurrent(cached[0]))
            return cached
        driver, nvrtc = _import_cuda_bindings()
        self._driver = driver
        self._nvrtc = nvrtc
        _cu_check(driver, driver.cuInit(0))
        dev = _cu_check(driver, driver.cuDeviceGet(dev_idx))
        ctx = _cu_check(driver, driver.cuDevicePrimaryCtxRetain(dev))
        _cu_check(driver, driver.cuCtxSetCurrent(ctx))
        major, minor = torch.cuda.get_device_capability(dev_idx)
        arch = f"--gpu-architecture=compute_{major}{minor}"
        prog = _nvrtc_check(nvrtc, nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode(), b"qsa_prefill.cu", 0, [], []))
        err, = nvrtc.nvrtcCompileProgram(prog, 2, [arch.encode(), b"--use_fast_math"])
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
        fn_topk = _cu_check(driver, driver.cuModuleGetFunction(mod, b"qsa_topk512_radix"))
        fn_topk_sorted = _cu_check(driver, driver.cuModuleGetFunction(mod, b"qsa_topk512_radix_sorted"))
        fn_union8 = _cu_check(driver, driver.cuModuleGetFunction(mod, b"qsa_build_union_8"))
        fn_union16 = _cu_check(driver, driver.cuModuleGetFunction(mod, b"qsa_build_union_16"))
        for fn in (fn_union8, fn_union16):
            _cu_check(
                driver,
                driver.cuFuncSetAttribute(
                    fn,
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    65536,
                ),
            )
        if not self._per_dev:
            self._has_launch_ex = hasattr(driver, "cuLaunchKernelEx") and hasattr(
                driver.CUlaunchAttributeID, "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION"
            )
            if self._has_launch_ex:
                cfg = driver.CUlaunchConfig()
                cfg.gridDimY, cfg.gridDimZ = 1, 1
                cfg.blockDimY, cfg.blockDimZ = 1, 1
                attr = driver.CUlaunchAttribute()
                attr.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
                attr.value.programmaticStreamSerializationAllowed = 1
                cfg.attrs = [attr]
                cfg.numAttrs = 1
                self._pdl_cfg = cfg
            else:
                self._pdl_cfg = None
        entry = (ctx, mod, fn_topk, fn_topk_sorted, fn_union8, fn_union16)
        self._per_dev[dev_idx] = entry
        return entry

    def _launch(self, fn, grid_x, block_x, smem_bytes, stream_ptr, arg_ptrs, pdl: bool):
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

    def launch_topk(
        self,
        grid_x,
        scores_ptr,
        pos_ptr,
        out_ptr,
        score_stride,
        M,
        q_offset,
        NB,
        top,
        block,
        pdl: bool,
        *,
        sorted_output: bool = False,
    ):
        _, _, fn_topk, fn_topk_sorted, _, _ = self._ensure()
        raw = struct.pack(
            "<QQQqiiiiii",
            scores_ptr,
            pos_ptr,
            out_ptr,
            score_stride,
            M,
            q_offset,
            NB,
            top,
            block,
            1 if (pdl and self._has_launch_ex) else 0,
        )
        buf = ctypes.create_string_buffer(raw)
        arg_ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        stream = torch.cuda.current_stream().cuda_stream
        fn = fn_topk_sorted if sorted_output else fn_topk
        self._launch(fn, grid_x, 512, 0, stream, arg_ptrs, pdl)

    def launch_union(
        self,
        bq,
        grid_x,
        sel_ptr,
        pos_ptr,
        units_ptr,
        ukv_ptr,
        um_ptr,
        uc_ptr,
        N,
        NB,
        top,
        max_union,
        stripe,
        layer,
        rows_per_unit,
        block,
        page,
        pdl: bool,
    ):
        _, _, _, _, fn_union8, fn_union16 = self._ensure()
        raw = struct.pack(
            "<QQQQQQiiiiiiiiii",
            sel_ptr,
            pos_ptr,
            units_ptr,
            ukv_ptr,
            um_ptr,
            uc_ptr,
            N,
            NB,
            top,
            max_union,
            stripe,
            layer,
            rows_per_unit,
            block,
            page,
            1 if (pdl and self._has_launch_ex) else 0,
        )
        buf = ctypes.create_string_buffer(raw)
        arg_ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        smem_bytes = stripe if bq == 8 else stripe * 2
        fn = fn_union8 if bq == 8 else fn_union16
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(fn, grid_x, 256, smem_bytes, stream, arg_ptrs, pdl)


_MOD = _CudaMod()


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit(do_not_specialize=("layer_rows", "num_blocks"))
def _block_keys_kernel(
    index_rows_ptr,
    page_rows_ptr,
    layer_rows,
    norm_w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_blocks,
    eps,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    TILE: tl.constexpr,
    SHIFT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tile = tl.program_id(0)
    blocks = tile * TILE + tl.arange(0, TILE)
    live = blocks < num_blocks
    HALF: tl.constexpr = ROTARY // 2
    d0 = tl.arange(0, HALF)
    d1 = HALF + tl.arange(0, HALF)
    dr = ROTARY + tl.arange(0, DIM - ROTARY)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    p0 = tl.zeros([TILE, HALF], dtype=tl.float32)
    p1 = tl.zeros([TILE, HALF], dtype=tl.float32)
    pr = tl.zeros([TILE, DIM - ROTARY], dtype=tl.float32)
    for offset in tl.static_range(BLOCK):
        tok = blocks * BLOCK + offset + SHIFT
        base = tl.load(page_rows_ptr + (tok // PAGE), mask=live, other=0)
        addr = (base + layer_rows + (tok % PAGE)).to(tl.int64)[:, None] * DIM
        p0 += tl.load(index_rows_ptr + addr + d0[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        p1 += tl.load(index_rows_ptr + addr + d1[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        pr += tl.load(index_rows_ptr + addr + dr[None, :], mask=live[:, None], other=0.0).to(tl.float32)

    p0 = _round_bf16(p0 * (1.0 / BLOCK))
    p1 = _round_bf16(p1 * (1.0 / BLOCK))
    pr = _round_bf16(pr * (1.0 / BLOCK))

    sq = tl.sum(p0 * p0, axis=1) + tl.sum(p1 * p1, axis=1) + tl.sum(pr * pr, axis=1)
    inv = tl.rsqrt(sq * (1.0 / DIM) + eps)

    w0 = 1.0 + tl.load(norm_w_ptr + d0).to(tl.float32)
    w1 = 1.0 + tl.load(norm_w_ptr + d1).to(tl.float32)
    wr = 1.0 + tl.load(norm_w_ptr + dr).to(tl.float32)

    n0 = _round_bf16(p0 * inv[:, None] * w0[None, :])
    n1 = _round_bf16(p1 * inv[:, None] * w1[None, :])
    nr = _round_bf16(pr * inv[:, None] * wr[None, :])

    a0 = blocks.to(tl.int64)[:, None] * ROTARY + d0[None, :]
    a1 = blocks.to(tl.int64)[:, None] * ROTARY + d1[None, :]
    c0 = tl.load(cos_ptr + a0, mask=live[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + a0, mask=live[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + a1, mask=live[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + a1, mask=live[:, None], other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    r0 = _round_bf16(_round_bf16(n0 * c0) + _round_bf16(-n1 * s0))
    r1 = _round_bf16(_round_bf16(n1 * c1) + _round_bf16(n0 * s1))

    out_base = blocks.to(tl.int64)[:, None] * DIM
    tl.store(out_ptr + out_base + d0[None, :], r0.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + d1[None, :], r1.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + dr[None, :], nr.to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=("score_stride", "q_offset", "M_chunk", "NB", "num_splits"))
def _qsa_score_wgmma_kernel(
    iq_ptr,
    k_block_ptr,
    positions_ptr,
    scores_ptr,
    score_stride,
    q_offset,
    M_chunk,
    NB,
    num_splits,
    inv_sqrt,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IDX_H: tl.constexpr,
    IDX_D: tl.constexpr,
    BLOCK: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_ids = pid_m * BM + tl.arange(0, BM)
    m_valid = m_ids < M_chunk

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    pos_q = tl.load(positions_ptr + q_offset + m_ids, mask=m_valid, other=0)
    comp_q = (pos_q + 1) // BLOCK
    max_comp = tl.minimum(tl.max(tl.where(m_valid, comp_q, 0), axis=0), NB)

    q_rows = tl.arange(0, BM * IDX_H)
    q_m = pid_m * BM + q_rows // IDX_H
    q_valid = q_m < M_chunk
    d_idx = tl.arange(0, IDX_D)
    q_addr = ((q_offset + pid_m * BM) * IDX_H + q_rows).to(tl.int64)[:, None] * IDX_D + d_idx[None, :]
    q_tile = tl.load(iq_ptr + q_addr, mask=q_valid[:, None], other=0.0)

    n_tiles = tl.cdiv(max_comp, BN)
    m_row_base = m_ids.to(tl.int64)[:, None] * score_stride
    for tile_idx in tl.range(pid_s, n_tiles, num_splits, num_stages=STAGES):
        b_ids = tile_idx * BN + tl.arange(0, BN)
        b_valid = b_ids < max_comp
        k_tile = tl.load(
            k_block_ptr + b_ids.to(tl.int64)[:, None] * IDX_D + d_idx[None, :],
            mask=b_valid[:, None],
            other=0.0,
        )
        s4 = tl.dot(q_tile, tl.trans(k_tile))
        s4 = tl.maximum(s4, 0.0)
        s = tl.sum(tl.reshape(s4, [BM, IDX_H, BN]), axis=1) * inv_sqrt
        tl.store(
            scores_ptr + m_row_base + b_ids[None, :],
            s,
            mask=m_valid[:, None] & b_valid[None, :],
        )

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=(
        "selected_stride",
        "layer",
        "top",
        "num_splits",
        "split_entries",
        "q_row_stride",
        "q_head_stride",
        "unit_stride",
        "token_stride",
    )
)
def _qsa_direct_split_kernel(
    query_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    selected_ptr,
    selected_stride,
    positions_ptr,
    part_out_ptr,
    part_lse_ptr,
    layer,
    scale_log2,
    q_row_stride,
    q_head_stride,
    unit_stride,
    token_stride,
    top,
    num_splits,
    split_entries,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    ENTRIES_STEP: tl.constexpr,
    QUERY_ROWS_PAD: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group: tl.constexpr = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS_PAD)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES_STEP * BLOCK)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    reach = tl.load(positions_ptr + row) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, top)
    entries = count + (tail > 0).to(count.dtype)
    first = split * split_entries
    stop = tl.minimum(first + split_entries, entries)

    q_off = row.to(tl.int64) * q_row_stride + (kv_head * group + heads).to(tl.int64) * q_head_stride
    q = tl.load(query_ptr + q_off[:, None] + dims[None, :], mask=head_ok[:, None], other=0.0)
    m_i = tl.full([QUERY_ROWS_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS_PAD], tl.float32)
    acc = tl.zeros([QUERY_ROWS_PAD, DIM], tl.float32)

    for start in tl.range(first, stop, ENTRIES_STEP, num_stages=STAGES):
        entry = start + lanes // BLOCK
        offset = lanes % BLOCK
        chosen = entry < count
        blk = tl.load(selected_ptr + row.to(tl.int64) * selected_stride + entry, mask=chosen, other=0)
        blk = tl.where(chosen, blk, complete)
        valid = (entry < stop) & (chosen | (offset < tail))
        tok = blk * BLOCK + offset
        unit = tl.load(units_ptr + tok // PAGE, mask=valid, other=0) + layer
        addr = unit.to(tl.int64) * unit_stride + (tok % PAGE).to(tl.int64) * token_stride + kv_head * DIM
        k = tl.load(keys_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    has = stop > first
    lse = tl.where(has, m_i + tl.math.log2(l_i), float("-inf"))
    slot = (row.to(tl.int64) * HEADS + (kv_head * group + heads).to(tl.int64)) * num_splits + split
    tl.store(part_lse_ptr + slot, lse, mask=head_ok)
    tl.store(part_out_ptr + slot[:, None] * DIM + dims[None, :], acc / l_i[:, None], mask=head_ok[:, None] & has)


@triton.jit(
    do_not_specialize=(
        "selected_stride",
        "layer",
        "top",
        "q_row_stride",
        "q_head_stride",
        "g_row_stride",
        "g_head_stride",
        "out_row_stride",
        "unit_stride",
        "token_stride",
    )
)
def _qsa_direct_fused_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    selected_ptr,
    selected_stride,
    positions_ptr,
    out_ptr,
    layer,
    scale_log2,
    q_row_stride,
    q_head_stride,
    g_row_stride,
    g_head_stride,
    out_row_stride,
    unit_stride,
    token_stride,
    top,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    ENTRIES_STEP: tl.constexpr,
    QUERY_ROWS_PAD: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    group: tl.constexpr = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS_PAD)
    head_ok = heads < group
    head_global = kv_head * group + heads
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES_STEP * BLOCK)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    reach = tl.load(positions_ptr + row) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, top)
    entries = count + (tail > 0).to(count.dtype)

    q_off = row.to(tl.int64) * q_row_stride + head_global.to(tl.int64) * q_head_stride
    q = tl.load(query_ptr + q_off[:, None] + dims[None, :], mask=head_ok[:, None], other=0.0)
    m_i = tl.full([QUERY_ROWS_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS_PAD], tl.float32)
    acc = tl.zeros([QUERY_ROWS_PAD, DIM], tl.float32)

    for start in tl.range(0, entries, ENTRIES_STEP, num_stages=STAGES):
        entry = start + lanes // BLOCK
        offset = lanes % BLOCK
        chosen = entry < count
        blk = tl.load(selected_ptr + row.to(tl.int64) * selected_stride + entry, mask=chosen, other=0)
        blk = tl.where(chosen, blk, complete)
        valid = (entry < entries) & (chosen | (offset < tail))
        tok = blk * BLOCK + offset
        unit = tl.load(units_ptr + tok // PAGE, mask=valid, other=0) + layer
        addr = unit.to(tl.int64) * unit_stride + (tok % PAGE).to(tl.int64) * token_stride + kv_head * DIM
        k = tl.load(keys_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    g_off = row.to(tl.int64) * g_row_stride + head_global.to(tl.int64) * g_head_stride
    raw_g_t = tl.load(gate_ptr + g_off[:, None] + dims[None, :], mask=head_ok[:, None], other=0.0)
    raw_g = raw_g_t.to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    attended = (acc / l_i[:, None]).to(raw_g_t.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw_g))).to(raw_g_t.dtype).to(tl.float32)
    out_off = row.to(tl.int64) * out_row_stride + head_global.to(tl.int64) * DIM
    tl.store(out_ptr + out_off[:, None] + dims[None, :], (attended * sig).to(raw_g_t.dtype), mask=head_ok[:, None])


@triton.jit(do_not_specialize=("gate_row_stride", "gate_head_stride", "out_row_stride", "num_splits"))
def _qsa_direct_merge_kernel(
    part_out_ptr,
    part_lse_ptr,
    gate_ptr,
    out_ptr,
    gate_row_stride,
    gate_head_stride,
    out_row_stride,
    num_splits,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    SLICE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    program = tl.program_id(0)
    row = program // HEADS
    head = program % HEADS
    dims = tl.program_id(1) * SLICE + tl.arange(0, SLICE)
    splits = tl.arange(0, SPLITS_POW2)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    lse = tl.load(
        part_lse_ptr + program.to(tl.int64) * num_splits + splits,
        mask=splits < num_splits,
        other=float("-inf"),
    )
    live = lse > float("-inf")
    top_lse = tl.max(lse, axis=0)
    w = tl.where(live, tl.math.exp2(lse - top_lse), 0.0)
    partial = tl.load(
        part_out_ptr + (program.to(tl.int64) * num_splits + splits)[:, None] * DIM + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    acc = tl.sum(w[:, None] * partial, axis=0) / tl.sum(w, axis=0)
    raw = tl.load(gate_ptr + row.to(tl.int64) * gate_row_stride + head.to(tl.int64) * gate_head_stride + dims)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    attended = acc.to(raw.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw.to(tl.float32)))).to(raw.dtype).to(tl.float32)
    tl.store(
        out_ptr + row.to(tl.int64) * out_row_stride + head.to(tl.int64) * DIM + dims,
        (attended * sig).to(raw.dtype),
    )


@triton.jit(
    do_not_specialize=(
        "N",
        "layer",
        "max_union",
        "q_row_stride",
        "q_head_stride",
        "g_row_stride",
        "g_head_stride",
        "kv_unit_stride",
        "out_row_stride",
    )
)
def _qsa_union_attn_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    union_kv_rows_ptr,
    union_masks_ptr,
    union_counts_ptr,
    positions_ptr,
    out_ptr,
    N,
    layer,
    max_union,
    q_row_stride,
    q_head_stride,
    g_row_stride,
    g_head_stride,
    kv_unit_stride,
    out_row_stride,
    scale_log2,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KV_TOK_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    BQ: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    group = tl.program_id(0)
    kv_head = tl.program_id(1)
    G: tl.constexpr = HEADS // KV_HEADS
    M: tl.constexpr = BQ * G
    BN: tl.constexpr = BN_BLOCKS * BLOCK

    q_lanes = tl.arange(0, M)
    q_local = q_lanes // G
    h_local = q_lanes % G
    q_global = group * BQ + q_local
    q_valid = q_global < N
    head_global = kv_head * G + h_local
    dims = tl.arange(0, DIM)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    q_off = q_global.to(tl.int64) * q_row_stride + head_global.to(tl.int64) * q_head_stride
    q = tl.load(query_ptr + q_off[:, None] + dims[None, :], mask=q_valid[:, None], other=0.0)

    m_i = tl.full([M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M], dtype=tl.float32)
    acc = tl.zeros([M, DIM], dtype=tl.float32)

    u_count = tl.load(union_counts_ptr + group)
    q_bit = (1 << q_local).to(tl.int32)
    lanes = tl.arange(0, BN)
    blk_lane = lanes // BLOCK
    t_off = lanes % BLOCK
    ub_base = group.to(tl.int64) * max_union
    full_end = (u_count // BN_BLOCKS) * BN_BLOCKS
    kv_head_off = kv_head * DIM

    for u0 in tl.range(0, full_end, BN_BLOCKS, num_stages=STAGES):
        u_idx = u0 + blk_lane
        kv_base_row = tl.load(union_kv_rows_ptr + ub_base + u_idx)
        bmask = tl.load(union_masks_ptr + ub_base + u_idx).to(tl.int32) & 0xFFFF
        kv_addr = (kv_base_row + t_off).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :])
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :])

        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where((bmask[None, :] & q_bit[:, None]) != 0, s, float("-inf"))

        row_max = tl.max(s, axis=1)
        has_any = row_max > float("-inf")
        m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
        p = tl.math.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if full_end < u_count:
        u_idx = full_end + blk_lane
        u_valid = u_idx < u_count
        kv_base_row = tl.load(union_kv_rows_ptr + ub_base + u_idx, mask=u_valid, other=0)
        bmask = tl.load(union_masks_ptr + ub_base + u_idx, mask=u_valid, other=0).to(tl.int32) & 0xFFFF
        kv_addr = (kv_base_row + t_off).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :], mask=u_valid[:, None], other=0.0)
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :], mask=u_valid[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * scale_log2
        keep = ((bmask[None, :] & q_bit[:, None]) != 0) & u_valid[None, :]
        s = tl.where(keep, s, float("-inf"))

        row_max = tl.max(s, axis=1)
        has_any = row_max > float("-inf")
        m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
        p = tl.math.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    t_lanes = tl.arange(0, BQ * BLOCK)
    t_q = t_lanes // BLOCK
    t_off_t = t_lanes % BLOCK
    t_q_global = group * BQ + t_q
    t_q_valid = t_q_global < N
    t_pos = tl.load(positions_ptr + t_q_global, mask=t_q_valid, other=0)
    t_tail = (t_pos + 1) % BLOCK
    t_blk = (t_pos + 1) // BLOCK
    t_valid = t_q_valid & (t_off_t < t_tail)
    if tl.max(t_valid.to(tl.int32), axis=0) > 0:
        t_tok = t_blk * BLOCK + t_off_t
        t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
        t_addr = t_unit.to(tl.int64) * kv_unit_stride + (t_tok % PAGE).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
        kt = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        vt = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        st = tl.dot(q, tl.trans(kt)) * scale_log2
        t_keep = (q_local[:, None] == t_q[None, :]) & t_valid[None, :]
        st = tl.where(t_keep, st, float("-inf"))
        row_max = tl.max(st, axis=1)
        has_any = row_max > float("-inf")
        m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
        pt = tl.math.exp2(st - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(pt, axis=1)
        acc = acc * alpha[:, None] + tl.dot(pt.to(vt.dtype), vt)
        m_i = m_new

    g_off = q_global.to(tl.int64) * g_row_stride + head_global.to(tl.int64) * g_head_stride
    raw_g_t = tl.load(gate_ptr + g_off[:, None] + dims[None, :], mask=q_valid[:, None], other=0.0)
    raw_g = raw_g_t.to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    attended = (acc / l_i[:, None]).to(raw_g_t.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw_g))).to(raw_g_t.dtype).to(tl.float32)
    out_off = q_global.to(tl.int64) * out_row_stride + head_global.to(tl.int64) * DIM
    tl.store(out_ptr + out_off[:, None] + dims[None, :], (attended * sig).to(raw_g_t.dtype), mask=q_valid[:, None])


@triton.jit(
    do_not_specialize=(
        "N",
        "layer",
        "max_union",
        "num_splits",
        "q_row_stride",
        "q_head_stride",
        "kv_unit_stride",
    )
)
def _qsa_union_split_kernel(
    query_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    union_kv_rows_ptr,
    union_masks_ptr,
    union_counts_ptr,
    positions_ptr,
    part_out_ptr,
    part_lse_ptr,
    N,
    layer,
    max_union,
    num_splits,
    q_row_stride,
    q_head_stride,
    kv_unit_stride,
    scale_log2,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KV_TOK_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    BQ: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    group = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    G: tl.constexpr = HEADS // KV_HEADS
    M: tl.constexpr = BQ * G
    BN: tl.constexpr = BN_BLOCKS * BLOCK

    q_lanes = tl.arange(0, M)
    q_local = q_lanes // G
    h_local = q_lanes % G
    q_global = group * BQ + q_local
    q_valid = q_global < N
    head_global = kv_head * G + h_local
    dims = tl.arange(0, DIM)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    q_off = q_global.to(tl.int64) * q_row_stride + head_global.to(tl.int64) * q_head_stride
    q = tl.load(query_ptr + q_off[:, None] + dims[None, :], mask=q_valid[:, None], other=0.0)

    u_count = tl.load(union_counts_ptr + group)
    tiles_total = tl.cdiv(u_count, BN_BLOCKS)
    tiles_per_split = tl.cdiv(tiles_total, num_splits)
    t_start = split * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, tiles_total)
    u_start = t_start * BN_BLOCKS
    u_end = tl.minimum(t_end * BN_BLOCKS, u_count)

    m_i = tl.full([M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M], dtype=tl.float32)
    acc = tl.zeros([M, DIM], dtype=tl.float32)

    q_bit = (1 << q_local).to(tl.int32)
    lanes = tl.arange(0, BN)
    blk_lane = lanes // BLOCK
    t_off = lanes % BLOCK
    ub_base = group.to(tl.int64) * max_union
    kv_head_off = kv_head * DIM
    full_end = (u_end // BN_BLOCKS) * BN_BLOCKS

    if u_start < full_end:
        for u0 in tl.range(u_start, full_end, BN_BLOCKS, num_stages=STAGES):
            u_idx = u0 + blk_lane
            kv_base_row = tl.load(union_kv_rows_ptr + ub_base + u_idx)
            bmask = tl.load(union_masks_ptr + ub_base + u_idx).to(tl.int32) & 0xFFFF
            kv_addr = (kv_base_row + t_off).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
            k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :])
            v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :])

            s = tl.dot(q, tl.trans(k)) * scale_log2
            s = tl.where((bmask[None, :] & q_bit[:, None]) != 0, s, float("-inf"))

            row_max = tl.max(s, axis=1)
            has_any = row_max > float("-inf")
            m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
            p = tl.math.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    if full_end < u_end and u_start <= full_end:
        u_idx = full_end + blk_lane
        u_valid = u_idx < u_end
        kv_base_row = tl.load(union_kv_rows_ptr + ub_base + u_idx, mask=u_valid, other=0)
        bmask = tl.load(union_masks_ptr + ub_base + u_idx, mask=u_valid, other=0).to(tl.int32) & 0xFFFF
        kv_addr = (kv_base_row + t_off).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :], mask=u_valid[:, None], other=0.0)
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :], mask=u_valid[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * scale_log2
        keep = ((bmask[None, :] & q_bit[:, None]) != 0) & u_valid[None, :]
        s = tl.where(keep, s, float("-inf"))

        row_max = tl.max(s, axis=1)
        has_any = row_max > float("-inf")
        m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
        p = tl.math.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if split == 0:
        t_lanes = tl.arange(0, BQ * BLOCK)
        t_q = t_lanes // BLOCK
        t_off_t = t_lanes % BLOCK
        t_q_global = group * BQ + t_q
        t_q_valid = t_q_global < N
        t_pos = tl.load(positions_ptr + t_q_global, mask=t_q_valid, other=0)
        t_tail = (t_pos + 1) % BLOCK
        t_blk = (t_pos + 1) // BLOCK
        t_valid = t_q_valid & (t_off_t < t_tail)
        if tl.max(t_valid.to(tl.int32), axis=0) > 0:
            t_tok = t_blk * BLOCK + t_off_t
            t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
            t_addr = t_unit.to(tl.int64) * kv_unit_stride + (t_tok % PAGE).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
            kt = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            vt = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            st = tl.dot(q, tl.trans(kt)) * scale_log2
            t_keep = (q_local[:, None] == t_q[None, :]) & t_valid[None, :]
            st = tl.where(t_keep, st, float("-inf"))
            row_max = tl.max(st, axis=1)
            has_any = row_max > float("-inf")
            m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
            pt = tl.math.exp2(st - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(pt, axis=1)
            acc = acc * alpha[:, None] + tl.dot(pt.to(vt.dtype), vt)
            m_i = m_new

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    has = l_i > 0.0
    lse = tl.where(has, m_i + tl.math.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    slot = (q_global.to(tl.int64) * HEADS + head_global.to(tl.int64)) * num_splits + split
    tl.store(part_lse_ptr + slot, lse, mask=q_valid)
    tl.store(
        part_out_ptr + slot[:, None] * DIM + dims[None, :],
        acc / tl.where(has, l_i, 1.0)[:, None],
        mask=q_valid[:, None] & has[:, None],
    )


def _direct_split_plan(rows: int, kv_heads: int, top: int) -> tuple[int, int]:
    entries = top + 1
    wanted = max(1, TARGET_PROGRAMS // (rows * kv_heads))
    split_entries = triton.cdiv(triton.cdiv(entries, wanted), ENTRIES) * ENTRIES
    return split_entries, triton.cdiv(entries, split_entries)


def _union_splits(n: int, nb: int) -> int:
    if nb <= 0 or n > BQ8_SPLIT_MAX_Q:
        return 1
    return 8


def qsa_select_blocks_fused(
    index_query: Tensor,
    index_rows: Tensor,
    page_rows: Tensor,
    positions: Tensor,
    k_norm_weight: Tensor,
    block_cos: Tensor,
    block_sin: Tensor,
    layer: int,
    *,
    block: int = 4,
    top_blocks: int = 512,
    eps: float = 1e-6,
    shift: int = 0,
    pdl: bool = False,
    sorted_output: bool = False,
) -> Tensor:
    """Fused block-key build + BF16-TC scoring + exact FP32 radix top-k -> int32 ``[N, top]``."""
    n, idx_heads, idx_dim = index_query.shape
    nb, rotary = block_cos.shape
    device = index_query.device
    top = min(top_blocks, nb)
    if n == 0 or nb == 0:
        return torch.empty((n, max(top, 1)), dtype=torch.int32, device=device)

    positions_i64 = positions if positions.dtype == torch.int64 and positions.is_contiguous() else positions.to(torch.int64).contiguous()
    page_rows_c = page_rows if page_rows.dtype == torch.int64 and page_rows.is_contiguous() else page_rows.to(torch.int64).contiguous()
    index_query_c = index_query if index_query.is_contiguous() else index_query.contiguous()
    k_norm_c = k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()
    cos_c = block_cos if block_cos.is_contiguous() else block_cos.contiguous()
    sin_c = block_sin if block_sin.is_contiguous() else block_sin.contiguous()
    launch = {"launch_pdl": True} if pdl else {}

    k_block = torch.empty((nb, idx_dim), dtype=index_query.dtype, device=device)
    _block_keys_kernel[(triton.cdiv(nb, 16),)](
        index_rows,
        page_rows_c,
        layer * PAGE_TOKENS,
        k_norm_c,
        cos_c,
        sin_c,
        k_block,
        nb,
        eps,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        DIM=idx_dim,
        ROTARY=rotary,
        TILE=16,
        SHIFT=shift,
        USE_PDL=pdl,
        num_warps=4,
        **launch,
    )

    selected = torch.empty((n, top), dtype=torch.int32, device=device)
    score_bm = 16 if n <= 128 else 32
    score_bn = 128
    score_stride = triton.cdiv(nb, 32) * 32
    max_rows_l2 = max(score_bm, ((SCORE_CHUNK_MB * 1024 * 1024) // 4) // score_stride)
    q_chunk = min(n, (max_rows_l2 // score_bm) * score_bm) if n > score_bm else n
    scores_buf = torch.empty((q_chunk, score_stride), dtype=torch.float32, device=device)
    inv_sqrt = 1.0 / math.sqrt(idx_dim)
    n_tiles_max = triton.cdiv(nb, score_bn)

    for q0 in range(0, n, q_chunk):
        m_cur = min(q_chunk, n - q0)
        m_blocks = triton.cdiv(m_cur, score_bm)
        num_splits = min(n_tiles_max, max(1, triton.cdiv(TARGET_PROGRAMS, m_blocks)))
        _qsa_score_wgmma_kernel[(m_blocks, num_splits)](
            index_query_c,
            k_block,
            positions_i64,
            scores_buf,
            score_stride,
            q0,
            m_cur,
            nb,
            num_splits,
            inv_sqrt,
            BM=score_bm,
            BN=score_bn,
            IDX_H=idx_heads,
            IDX_D=idx_dim,
            BLOCK=block,
            STAGES=2,
            USE_PDL=pdl,
            num_warps=4 if score_bm == 16 else 8,
            **launch,
        )
        _MOD.launch_topk(
            m_cur,
            scores_buf.data_ptr(),
            positions_i64.data_ptr(),
            selected.data_ptr(),
            score_stride,
            m_cur,
            q0,
            nb,
            top,
            block,
            pdl,
            sorted_output=sorted_output,
        )
    return selected


def qsa_prefill(
    query: Tensor,
    gate: Tensor,
    index_query: Tensor,
    keys: Tensor,
    values: Tensor,
    index_rows: Tensor,
    units: Tensor,
    page_rows: Tensor,
    positions: Tensor,
    k_norm_weight: Tensor,
    block_cos: Tensor,
    block_sin: Tensor,
    layer: int,
    *,
    scale: float,
    block: int = 4,
    top_blocks: int = 512,
    eps: float = 1e-6,
    pdl: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Gated QSA prefill attention over one cache row's sparse prompt queries:
    ``[N, H * D] = bf16(bf16(attention(query)) * bf16(sigmoid(gate)))``.
    """
    if not query.is_cuda:
        raise ValueError("qsa_prefill requires CUDA tensors")
    if query.ndim != 3 or gate.shape != query.shape:
        raise ValueError(f"query {tuple(query.shape)} and gate {tuple(gate.shape)} must be matching [N, H, D]")
    n, heads, dim = query.shape
    _, page, kv_heads, key_dim = keys.shape
    if key_dim != dim or dim < MERGE_SLICE or dim & (dim - 1) or heads % kv_heads:
        raise ValueError(f"unsupported QSA prefill geometry heads={heads} kv_heads={kv_heads} dim={dim}")
    group = heads // kv_heads
    if group & (group - 1) or group < 1 or group > QUERY_ROWS:
        raise ValueError(f"QSA prefill requires power-of-two GQA group size <= {QUERY_ROWS}, got {group}")
    if page != PAGE_TOKENS or PAGE_TOKENS % block or block & (block - 1):
        raise ValueError(f"QSA prefill requires {PAGE_TOKENS}-token pages and power-of-two block size")
    if values.shape != keys.shape or values.stride() != keys.stride():
        raise ValueError("keys and values views disagree")
    if keys.stride(3) != 1 or keys.stride(2) != dim:
        raise ValueError("KV heads must be contiguous rows of head_dim")
    if query.stride(2) != 1 or gate.stride(2) != 1:
        raise ValueError("query and gate must have unit dim stride")
    if query.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        raise ValueError("qsa_prefill requires BF16 query, gate, keys and values")
    if values.dtype != torch.bfloat16 or index_query.dtype != torch.bfloat16 or index_rows.dtype != torch.bfloat16:
        raise ValueError("qsa_prefill requires BF16 values, index_query and index_rows")
    if index_query.ndim != 3 or index_query.shape[0] != n:
        raise ValueError(f"index_query {tuple(index_query.shape)} disagrees with query rows {n}")
    idx_heads, idx_dim = index_query.shape[1], index_query.shape[2]
    if idx_heads & (idx_heads - 1) or idx_dim & (idx_dim - 1):
        raise ValueError(f"unsupported indexer geometry idx_heads={idx_heads} idx_dim={idx_dim}")
    if index_rows.ndim != 2 or index_rows.shape[1] != idx_dim or not index_rows.is_contiguous():
        raise ValueError("index_rows must be contiguous [rows, idx_dim]")
    if positions.shape != (n,):
        raise ValueError(f"positions {tuple(positions.shape)} must be [{n}]")
    if units.ndim != 1 or page_rows.ndim != 1:
        raise ValueError("units and page_rows must be 1D per-page tables for a single cache row")
    if block_cos.ndim != 2 or block_sin.shape != block_cos.shape:
        raise ValueError("block_cos and block_sin must be matching [NB, rotary]")
    nb, rotary = block_cos.shape
    rem = idx_dim - rotary
    if rotary & (rotary - 1) or rotary < 2 or rem <= 0 or (rem & (rem - 1)):
        raise ValueError(f"unsupported partial rotary width {rotary} for idx_dim {idx_dim}")
    if k_norm_weight.shape != (idx_dim,):
        raise ValueError(f"k_norm_weight {tuple(k_norm_weight.shape)} must be [{idx_dim}]")
    if top_blocks < 1:
        raise ValueError(f"top_blocks must be positive, got {top_blocks}")

    if out is None:
        out = torch.empty((n, heads * dim), dtype=query.dtype, device=query.device)
    else:
        if out.shape != (n, heads * dim) or out.dtype != query.dtype or out.device != query.device:
            raise ValueError(f"out {tuple(out.shape)} {out.dtype} disagrees with expected ({n}, {heads * dim})")
        if out.stride(1) != 1:
            raise ValueError("out must have unit column stride")
    if n == 0:
        return out

    device = query.device
    positions_i64 = positions if positions.dtype == torch.int64 and positions.is_contiguous() else positions.to(torch.int64).contiguous()
    units_i32 = units if units.dtype == torch.int32 and units.is_contiguous() else units.to(torch.int32).contiguous()
    kv_tok_stride = keys.stride(1)
    if keys.stride(0) % kv_tok_stride != 0:
        raise ValueError("KV unit stride must be a multiple of token stride")
    rows_per_unit = keys.stride(0) // kv_tok_stride
    launch = {"launch_pdl": True} if pdl else {}
    top = min(top_blocks, nb)

    use_direct = n <= DIRECT_SPLIT_MAX_Q
    selected = qsa_select_blocks_fused(
        index_query,
        index_rows,
        page_rows,
        positions_i64,
        k_norm_weight,
        block_cos,
        block_sin,
        layer,
        block=block,
        top_blocks=top_blocks,
        eps=eps,
        shift=0,
        pdl=pdl,
        sorted_output=use_direct,
    )

    if use_direct:
        split_entries, splits = _direct_split_plan(n, kv_heads, top)
        if splits == 1:
            _qsa_direct_fused_kernel[(n, kv_heads)](
                query,
                gate,
                keys,
                values,
                units_i32,
                selected,
                selected.stride(0),
                positions_i64,
                out,
                layer,
                scale * LOG2E,
                query.stride(0),
                query.stride(1),
                gate.stride(0),
                gate.stride(1),
                out.stride(0),
                keys.stride(0),
                kv_tok_stride,
                top,
                HEADS=heads,
                KV_HEADS=kv_heads,
                DIM=dim,
                BLOCK=block,
                PAGE=PAGE_TOKENS,
                ENTRIES_STEP=ENTRIES,
                QUERY_ROWS_PAD=QUERY_ROWS,
                STAGES=2,
                USE_PDL=pdl,
                num_warps=4,
                **launch,
            )
            return out
        part_out = torch.empty((n, heads, splits, dim), dtype=torch.float32, device=device)
        part_lse = torch.empty((n, heads, splits), dtype=torch.float32, device=device)
        warps, stages = (8, 1) if n <= 2 else (4, 2)
        _qsa_direct_split_kernel[(n, kv_heads, splits)](
            query,
            keys,
            values,
            units_i32,
            selected,
            selected.stride(0),
            positions_i64,
            part_out,
            part_lse,
            layer,
            scale * LOG2E,
            query.stride(0),
            query.stride(1),
            keys.stride(0),
            kv_tok_stride,
            top,
            splits,
            split_entries,
            HEADS=heads,
            KV_HEADS=kv_heads,
            DIM=dim,
            BLOCK=block,
            PAGE=PAGE_TOKENS,
            ENTRIES_STEP=ENTRIES,
            QUERY_ROWS_PAD=QUERY_ROWS,
            STAGES=stages,
            USE_PDL=pdl,
            num_warps=warps,
            **launch,
        )
        _qsa_direct_merge_kernel[(n * heads, dim // MERGE_SLICE)](
            part_out,
            part_lse,
            gate,
            out,
            gate.stride(0),
            gate.stride(1),
            out.stride(0),
            splits,
            HEADS=heads,
            DIM=dim,
            SPLITS_POW2=triton.next_power_of_2(splits),
            SLICE=MERGE_SLICE,
            USE_PDL=pdl,
            num_warps=2,
            **launch,
        )
        return out

    # Q-grouped SM90 WGMMA: BQ=8 (M=64) for 16 < N <= 512, BQ=16 (M=128) for N > 512.
    if n <= BQ8_MAX_Q:
        bq, bn_blocks, num_warps = 8, 16, 4
        mask_dtype = torch.uint8
        max_stripe = 65536
    else:
        bq, bn_blocks, num_warps = 16, 16, 8
        mask_dtype = torch.int16
        max_stripe = 32768

    num_groups = triton.cdiv(n, bq)
    if nb > 0:
        max_union = min(nb, bq * top)
        union_kv_rows = torch.empty((num_groups, max_union), dtype=torch.int32, device=device)
        union_masks = torch.empty((num_groups, max_union), dtype=mask_dtype, device=device)
        union_counts = torch.empty((num_groups,), dtype=torch.int32, device=device)
        stripe_blocks = min(max(triton.cdiv(nb, 128) * 128, 128), max_stripe)
        _MOD.launch_union(
            bq,
            num_groups,
            selected.data_ptr(),
            positions_i64.data_ptr(),
            units_i32.data_ptr(),
            union_kv_rows.data_ptr(),
            union_masks.data_ptr(),
            union_counts.data_ptr(),
            n,
            nb,
            top,
            max_union,
            stripe_blocks,
            layer,
            rows_per_unit,
            block,
            PAGE_TOKENS,
            pdl,
        )
    else:
        max_union = 1
        union_kv_rows = torch.empty((num_groups, 1), dtype=torch.int32, device=device)
        union_masks = torch.empty((num_groups, 1), dtype=mask_dtype, device=device)
        union_counts = torch.zeros((num_groups,), dtype=torch.int32, device=device)

    attn_splits = _union_splits(n, nb)
    if attn_splits > 1:
        part_out = torch.empty((n, heads, attn_splits, dim), dtype=torch.float32, device=device)
        part_lse = torch.empty((n, heads, attn_splits), dtype=torch.float32, device=device)
        _qsa_union_split_kernel[(num_groups, kv_heads, attn_splits)](
            query,
            keys,
            values,
            units_i32,
            union_kv_rows,
            union_masks,
            union_counts,
            positions_i64,
            part_out,
            part_lse,
            n,
            layer,
            max_union,
            attn_splits,
            query.stride(0),
            query.stride(1),
            keys.stride(0),
            scale * LOG2E,
            HEADS=heads,
            KV_HEADS=kv_heads,
            DIM=dim,
            KV_TOK_STRIDE=kv_tok_stride,
            BLOCK=block,
            PAGE=PAGE_TOKENS,
            BQ=bq,
            BN_BLOCKS=bn_blocks,
            STAGES=2,
            USE_PDL=pdl,
            num_warps=num_warps,
            **launch,
        )
        _qsa_direct_merge_kernel[(n * heads, dim // MERGE_SLICE)](
            part_out,
            part_lse,
            gate,
            out,
            gate.stride(0),
            gate.stride(1),
            out.stride(0),
            attn_splits,
            HEADS=heads,
            DIM=dim,
            SPLITS_POW2=triton.next_power_of_2(attn_splits),
            SLICE=MERGE_SLICE,
            USE_PDL=pdl,
            num_warps=2,
            **launch,
        )
        return out

    _qsa_union_attn_kernel[(num_groups, kv_heads)](
        query,
        gate,
        keys,
        values,
        units_i32,
        union_kv_rows,
        union_masks,
        union_counts,
        positions_i64,
        out,
        n,
        layer,
        max_union,
        query.stride(0),
        query.stride(1),
        gate.stride(0),
        gate.stride(1),
        keys.stride(0),
        out.stride(0),
        scale * LOG2E,
        HEADS=heads,
        KV_HEADS=kv_heads,
        DIM=dim,
        KV_TOK_STRIDE=kv_tok_stride,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        BQ=bq,
        BN_BLOCKS=bn_blocks,
        STAGES=2,
        USE_PDL=pdl,
        num_warps=num_warps,
        **launch,
    )
    return out


def warmup_qsa_prefill(
    device,
    *,
    heads: int = 16,
    kv_heads: int = 2,
    dim: int = 256,
    idx_heads: int = 4,
    idx_dim: int = 128,
    rotary: int = 64,
    block: int = 4,
    top_blocks: int = 512,
    scale: float = 256**-0.5,
    pdl: bool = False,
    include_shift: bool = False,
) -> None:
    """Pre-compile NVRTC and every Triton constexpr specialization used by ``qsa_prefill``
    (and ``qsa_select_blocks_fused`` for shifted MTP) on tiny dummy buffers so no serving
    request incurs first-call JIT latency."""
    dev = torch.device(device)
    kv_pages = 18  # covers NB=512 (2048 tokens) -> exercises every split count
    page_elems = PAGE_TOKENS * kv_heads * dim
    storage = torch.zeros((kv_pages + 1, 2 * page_elems), dtype=torch.bfloat16, device=dev)
    shape = (kv_pages + 1, PAGE_TOKENS, kv_heads, dim)
    stride = (2 * page_elems, kv_heads * dim, dim, 1)
    keys = torch.as_strided(storage.view(-1), shape, stride, storage_offset=0)
    values = torch.as_strided(storage.view(-1), shape, stride, storage_offset=page_elems)
    units = torch.arange(kv_pages, dtype=torch.int32, device=dev)
    index_rows = torch.zeros(((kv_pages + 1) * PAGE_TOKENS, idx_dim), dtype=torch.bfloat16, device=dev)
    page_rows = torch.arange(kv_pages + 1, dtype=torch.int64, device=dev) * PAGE_TOKENS
    k_norm_w = torch.zeros((idx_dim,), dtype=torch.bfloat16, device=dev)

    # Exercise all constexpr branches:
    # - Direct split: n in {1, 2, 4, 8, 16} (covers warps=8/stages=1, warps=4/stages=2, SPLITS_POW2 up to 128)
    # - Direct fused: n=1, nb=1 (splits=1)
    # - BQ=8 split: n=24 (splits=8)
    # - BQ=8 single-pass: n=48 (BM=16, BQ=8), n=160 (BM=32, BQ=8)
    # - BQ=16 single-pass: n=520 (BM=32, BQ=16)
    for n, nb in (
        (1, 1),
        (1, 512),
        (2, 512),
        (3, 512),
        (6, 512),
        (12, 512),
        (16, 12),
        (16, 20),
        (24, 512),
        (48, 512),
        (160, 512),
        (520, 512),
    ):
        q = torch.zeros((n, heads, dim), dtype=torch.bfloat16, device=dev)
        g = torch.zeros((n, heads, 2 * dim), dtype=torch.bfloat16, device=dev)[..., dim:]
        iq = torch.zeros((n, idx_heads, idx_dim), dtype=torch.bfloat16, device=dev)
        pos = torch.full((n,), nb * block - 1, dtype=torch.int64, device=dev)
        cos = torch.ones((nb, rotary), dtype=torch.bfloat16, device=dev)
        sin = torch.zeros((nb, rotary), dtype=torch.bfloat16, device=dev)
        qsa_prefill(
            q, g, iq, keys, values, index_rows, units, page_rows, pos, k_norm_w, cos, sin, 0,
            scale=scale, block=block, top_blocks=top_blocks, eps=1e-6, pdl=pdl,
        )
    if include_shift:
        for n in (16, 160):
            iq = torch.zeros((n, idx_heads, idx_dim), dtype=torch.bfloat16, device=dev)
            pos = torch.full((n,), 63, dtype=torch.int64, device=dev)
            cos = torch.ones((16, rotary), dtype=torch.bfloat16, device=dev)
            sin = torch.zeros((16, rotary), dtype=torch.bfloat16, device=dev)
            qsa_select_blocks_fused(
                iq, index_rows, page_rows, pos, k_norm_w, cos, sin, 0,
                block=block, top_blocks=top_blocks, eps=1e-6, shift=1, pdl=False, sorted_output=True,
            )
    torch.cuda.synchronize(dev)


def qsa_topk_radix_sorted(
    scores: Tensor,
    positions: Tensor,
    block: int,
    top: int,
    *,
    pdl: bool = False,
) -> Tensor:
    """Complete-bounded strictly-ascending FP32 radix top-k via NVRTC ``qsa_topk512_radix_sorted``.

    Scans only ``complete = min((pos + 1) // block, scores.shape[1])`` blocks per row (CUDA-graph safe).
    """
    if not (scores.is_cuda and positions.is_cuda):
        raise ValueError("qsa_topk_radix_sorted requires CUDA tensors")
    if scores.ndim != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError(f"scores must be 2D FP32 with unit column stride, got {scores.shape} {scores.dtype}")
    rows, num_blocks = scores.shape
    if rows > 1 and scores.stride(0) % 4 != 0:
        raise ValueError(f"scores row stride {scores.stride(0)} must be a multiple of 4 for float4 loads")
    if positions.shape != (rows,) or positions.dtype != torch.int64 or not positions.is_contiguous():
        raise ValueError(f"positions must be contiguous int64 [{rows}], got {positions.shape} {positions.dtype}")
    if top < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    selected = torch.empty((rows, top), dtype=torch.int32, device=scores.device)
    if rows > 0:
        _MOD.launch_topk(
            rows,
            scores.data_ptr(),
            positions.data_ptr(),
            selected.data_ptr(),
            scores.stride(0),
            rows,
            0,
            num_blocks,
            top,
            block,
            pdl,
            sorted_output=True,
        )
    return selected


def warmup_topk_radix(device) -> None:
    """Ensure the NVRTC radix top-k module is compiled on ``device`` outside serving traffic."""
    with torch.cuda.device(device):
        _MOD._ensure()


__all__ = [
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "prefill_mode",
    "qsa_prefill",
    "qsa_select_blocks_fused",
    "qsa_topk_radix_sorted",
    "warmup_qsa_prefill",
    "warmup_topk_radix",
]
