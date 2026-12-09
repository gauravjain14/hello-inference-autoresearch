"""Fused Hopper SM90 QSA prefill candidate (v2) for kar/tasks/kernels-r19-2.

Uses the exact winning v2 kernels from qsa_prefill.py:
- _block_keys_kernel (single-launch BF16 pooled+RMSNorm+partial-RoPE block keys)
- _qsa_score_wgmma_kernel (adaptive BM=16/32 BF16-TC FP32-accum, L2-resident <=16MB chunks, runtime num_splits)
- qsa_topk512_radix (512-thread float4 2-pass exact FP32 radix top-k) + sorted variant for direct-unit
- causal-bounded qsa_build_union_8/16 + adaptive 4-tier attention (Direct Split <=16, BQ=8 Split <=32, BQ=8 <=512, BQ=16 >512)
"""
import ctypes
import math
import struct

import torch
import triton
import triton.language as tl

HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP_BLOCKS = 512
PAGE = 128
EPS = 1e-6
SCALE = HEAD_DIM**-0.5
LOG2E = 1.4426950408889634

DIRECT_SPLIT_MAX_Q = 16
BQ8_SPLIT_MAX_Q = 32
BQ8_MAX_Q = 512
ENTRIES = 8
QUERY_ROWS = 16
TARGET_PROGRAMS = 264
MERGE_SLICE = 32
SCORE_CHUNK_MB = 16

_CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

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
};

extern "C" __global__ void __launch_bounds__(512) qsa_topk512_radix(const TopkParams p) {
    const int row_idx = blockIdx.x;
    if (row_idx >= p.M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int top = p.top;
    const long long pos = reinterpret_cast<const long long*>(p.positions)[p.q_offset + row_idx];
    int complete = (int)((pos + 1LL) / (long long)p.block);
    if (complete > p.NB) complete = p.NB;
    int* out_row = reinterpret_cast<int*>(p.out_selected) + (size_t)(p.q_offset + row_idx) * top;

    if (complete <= top) {
        for (int j = tid; j < top; j += 512) out_row[j] = (j < complete) ? j : 0x7FFFFFFF;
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
    for (int b = tail_start + tid; b < complete; b += 512) atomicAdd(&s_hist[float_to_ord(row[b]) >> 20], 1u);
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
        uint32_t us[4] = {float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)};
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
            for (int c = tid; c < n_cand; c += 512) {
                uint32_t u = s_cand_val[c];
                if (((u >> 10) & 0x3FFu) == T2 && (u & 0x3FFu) >= T3) {
                    int dst = atomicAdd(&s_out_cnt, 1);
                    if (dst < top) out_row[dst] = s_cand_idx[c];
                }
            }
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
        for (int b = tid; b < complete; b += 512) {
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
}

extern "C" __global__ void __launch_bounds__(512) qsa_topk512_radix_sorted(const TopkParams p) {
    const int row_idx = blockIdx.x;
    if (row_idx >= p.M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int top = p.top;
    const long long pos = reinterpret_cast<const long long*>(p.positions)[p.q_offset + row_idx];
    int complete = (int)((pos + 1LL) / (long long)p.block);
    if (complete > p.NB) complete = p.NB;
    int* out_row = reinterpret_cast<int*>(p.out_selected) + (size_t)(p.q_offset + row_idx) * top;

    if (complete <= top) {
        for (int j = tid; j < top; j += 512) out_row[j] = (j < complete) ? j : 0x7FFFFFFF;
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
    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();

    for (int i = tid; i < vec_n; i += 512) {
        float4 v = row4[i];
        atomicAdd(&s_hist[float_to_ord(v.x) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.y) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.z) >> 20], 1u);
        atomicAdd(&s_hist[float_to_ord(v.w) >> 20], 1u);
    }
    for (int b = tail_start + tid; b < complete; b += 512) atomicAdd(&s_hist[float_to_ord(row[b]) >> 20], 1u);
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
        uint32_t us[4] = {float_to_ord(v.x), float_to_ord(v.y), float_to_ord(v.z), float_to_ord(v.w)};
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
            if (((u >> 10) & 0x3FFu) == T2) atomicAdd(&s_hist[u & 0x3FFu], 1u);
        }
    } else {
        for (int b = tid; b < complete; b += 512) {
            uint32_t u = float_to_ord(row[b]);
            if ((u >> 20) == T1 && ((u >> 10) & 0x3FFu) == T2) atomicAdd(&s_hist[u & 0x3FFu], 1u);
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
            if (is_eq && (s_warp_base[warp] + eq_lane < tie_rem)) take = true;
            int ct = s_chunk_ties;
            tie_rem = (tie_rem > ct) ? (tie_rem - ct) : 0;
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
};

template <int BQ, typename MaskT>
__device__ __forceinline__ void build_union_impl(const UnionParams p, uint32_t* smem_words) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_base = group * BQ;
    if (q_base >= p.N) return;
    const int nq = (q_base + BQ <= p.N) ? BQ : (p.N - q_base);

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

    if (tid == 0) { s_total = 0; s_group_nb = 0; }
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
                    atomicOr(&smem_words[w], 1u << (slot * (1 << mask_shift) + q));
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
                out_kv_rows[dst] = (units[page_idx] + p.layer) * p.rows_per_unit + blk_in_page * p.block;
                out_masks[dst] = (MaskT)m;
            }
            __syncthreads();
            if (tid == 0) s_total += s_chunk_tot;
            __syncthreads();
        }
    }
    if (tid == 0) out_cnt[group] = s_total;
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
        from cuda import cuda as driver, nvrtc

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
        self._mod = None
        self._ctx = None
        self._fn_topk = None
        self._fn_topk_sorted = None
        self._fn_union8 = None
        self._fn_union16 = None

    def _ensure(self):
        if self._mod is not None:
            _cu_check(self._driver, self._driver.cuCtxSetCurrent(self._ctx))
            return
        driver, nvrtc = _import_cuda_bindings()
        self._driver = driver
        self._nvrtc = nvrtc
        _cu_check(driver, driver.cuInit(0))
        dev = _cu_check(driver, driver.cuDeviceGet(torch.cuda.current_device()))
        self._ctx = _cu_check(driver, driver.cuDevicePrimaryCtxRetain(dev))
        _cu_check(driver, driver.cuCtxSetCurrent(self._ctx))
        major, minor = torch.cuda.get_device_capability()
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
        self._mod = _cu_check(driver, driver.cuModuleLoadData(ptx))
        self._fn_topk = _cu_check(driver, driver.cuModuleGetFunction(self._mod, b"qsa_topk512_radix"))
        self._fn_topk_sorted = _cu_check(driver, driver.cuModuleGetFunction(self._mod, b"qsa_topk512_radix_sorted"))
        self._fn_union8 = _cu_check(driver, driver.cuModuleGetFunction(self._mod, b"qsa_build_union_8"))
        self._fn_union16 = _cu_check(driver, driver.cuModuleGetFunction(self._mod, b"qsa_build_union_16"))
        for fn in (self._fn_union8, self._fn_union16):
            _cu_check(
                driver,
                driver.cuFuncSetAttribute(
                    fn,
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    65536,
                ),
            )

    def launch_topk(self, grid_x, scores_ptr, pos_ptr, out_ptr, score_stride, M, q_offset, NB, top, block, *, sorted_output=False):
        self._ensure()
        raw = struct.pack("<QQQqiiiii4x", scores_ptr, pos_ptr, out_ptr, score_stride, M, q_offset, NB, top, block)
        buf = ctypes.create_string_buffer(raw)
        arg_ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        stream = torch.cuda.current_stream().cuda_stream
        fn = self._fn_topk_sorted if sorted_output else self._fn_topk
        _cu_check(self._driver, self._driver.cuLaunchKernel(fn, grid_x, 1, 1, 512, 1, 1, 0, stream, arg_ptrs, 0))

    def launch_union(
        self, bq, grid_x, sel_ptr, pos_ptr, units_ptr, ukv_ptr, um_ptr, uc_ptr,
        N, NB, top, max_union, stripe, layer, rows_per_unit, block, page,
    ):
        self._ensure()
        raw = struct.pack(
            "<QQQQQQiiiiiiiii4x",
            sel_ptr, pos_ptr, units_ptr, ukv_ptr, um_ptr, uc_ptr,
            N, NB, top, max_union, stripe, layer, rows_per_unit, block, page,
        )
        buf = ctypes.create_string_buffer(raw)
        arg_ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        smem_bytes = stripe if bq == 8 else stripe * 2
        fn = self._fn_union8 if bq == 8 else self._fn_union16
        stream = torch.cuda.current_stream().cuda_stream
        _cu_check(self._driver, self._driver.cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, smem_bytes, stream, arg_ptrs, 0))


_MOD = _CudaMod()


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit(do_not_specialize=("layer_rows", "num_blocks"))
def _block_keys_kernel(
    index_rows_ptr, page_rows_ptr, layer_rows, norm_w_ptr, cos_ptr, sin_ptr, out_ptr, num_blocks, eps,
    BLOCK: tl.constexpr, PAGE: tl.constexpr, DIM: tl.constexpr, ROTARY: tl.constexpr, TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    blocks = tile * TILE + tl.arange(0, TILE)
    live = blocks < num_blocks
    HALF: tl.constexpr = ROTARY // 2
    d0 = tl.arange(0, HALF)
    d1 = HALF + tl.arange(0, HALF)
    dr = ROTARY + tl.arange(0, DIM - ROTARY)

    p0 = tl.zeros([TILE, HALF], dtype=tl.float32)
    p1 = tl.zeros([TILE, HALF], dtype=tl.float32)
    pr = tl.zeros([TILE, DIM - ROTARY], dtype=tl.float32)
    for offset in tl.static_range(BLOCK):
        tok = blocks * BLOCK + offset
        base = tl.load(page_rows_ptr + (tok // PAGE), mask=live, other=0)
        addr = (base + layer_rows + (tok % PAGE)).to(tl.int64)[:, None] * DIM
        p0 += tl.load(index_rows_ptr + addr + d0[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        p1 += tl.load(index_rows_ptr + addr + d1[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        pr += tl.load(index_rows_ptr + addr + dr[None, :], mask=live[:, None], other=0.0).to(tl.float32)

    p0 = _round_bf16(p0 * (1.0 / BLOCK))
    p1 = _round_bf16(p1 * (1.0 / BLOCK))
    pr = _round_bf16(pr * (1.0 / BLOCK))
    inv = tl.rsqrt((tl.sum(p0 * p0, axis=1) + tl.sum(p1 * p1, axis=1) + tl.sum(pr * pr, axis=1)) * (1.0 / DIM) + eps)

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

    r0 = _round_bf16(_round_bf16(n0 * c0) + _round_bf16(-n1 * s0))
    r1 = _round_bf16(_round_bf16(n1 * c1) + _round_bf16(n0 * s1))

    out_base = blocks.to(tl.int64)[:, None] * DIM
    tl.store(out_ptr + out_base + d0[None, :], r0.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + d1[None, :], r1.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + dr[None, :], nr.to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=("score_stride", "q_offset", "M_chunk", "NB", "num_splits"))
def _qsa_score_wgmma_kernel(
    iq_ptr, k_block_ptr, positions_ptr, scores_ptr,
    score_stride, q_offset, M_chunk, NB, num_splits, inv_sqrt,
    BM: tl.constexpr, BN: tl.constexpr, IDX_H: tl.constexpr, IDX_D: tl.constexpr, BLOCK: tl.constexpr, STAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_ids = pid_m * BM + tl.arange(0, BM)
    m_valid = m_ids < M_chunk
    pos_q = tl.load(positions_ptr + q_offset + m_ids, mask=m_valid, other=0)
    max_comp = tl.minimum(tl.max(tl.where(m_valid, (pos_q + 1) // BLOCK, 0), axis=0), NB)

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
        k_tile = tl.load(k_block_ptr + b_ids.to(tl.int64)[:, None] * IDX_D + d_idx[None, :], mask=b_valid[:, None], other=0.0)
        s4 = tl.maximum(tl.dot(q_tile, tl.trans(k_tile)), 0.0)
        s = tl.sum(tl.reshape(s4, [BM, IDX_H, BN]), axis=1) * inv_sqrt
        tl.store(scores_ptr + m_row_base + b_ids[None, :], s, mask=m_valid[:, None] & b_valid[None, :])


@triton.jit(do_not_specialize=("selected_stride", "layer", "top", "num_splits", "split_entries", "q_row_stride", "q_head_stride", "unit_stride", "token_stride"))
def _qsa_direct_split_kernel(
    query_ptr, keys_ptr, values_ptr, units_ptr, selected_ptr, selected_stride, positions_ptr, part_out_ptr, part_lse_ptr,
    layer, scale_log2, q_row_stride, q_head_stride, unit_stride, token_stride, top, num_splits, split_entries,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr,
    ENTRIES_STEP: tl.constexpr, QUERY_ROWS_PAD: tl.constexpr, STAGES: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group: tl.constexpr = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS_PAD)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES_STEP * BLOCK)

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
        s = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has = stop > first
    lse = tl.where(has, m_i + tl.math.log2(l_i), float("-inf"))
    slot = (row.to(tl.int64) * HEADS + (kv_head * group + heads).to(tl.int64)) * num_splits + split
    tl.store(part_lse_ptr + slot, lse, mask=head_ok)
    tl.store(part_out_ptr + slot[:, None] * DIM + dims[None, :], acc / l_i[:, None], mask=head_ok[:, None] & has)


@triton.jit(do_not_specialize=("selected_stride", "layer", "top", "q_row_stride", "q_head_stride", "g_row_stride", "g_head_stride", "out_row_stride", "unit_stride", "token_stride"))
def _qsa_direct_fused_kernel(
    query_ptr, gate_ptr, keys_ptr, values_ptr, units_ptr, selected_ptr, selected_stride, positions_ptr, out_ptr,
    layer, scale_log2, q_row_stride, q_head_stride, g_row_stride, g_head_stride, out_row_stride, unit_stride, token_stride, top,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr,
    ENTRIES_STEP: tl.constexpr, QUERY_ROWS_PAD: tl.constexpr, STAGES: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    group: tl.constexpr = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS_PAD)
    head_ok = heads < group
    head_global = kv_head * group + heads
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES_STEP * BLOCK)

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
        s = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    g_off = row.to(tl.int64) * g_row_stride + head_global.to(tl.int64) * g_head_stride
    raw_g_t = tl.load(gate_ptr + g_off[:, None] + dims[None, :], mask=head_ok[:, None], other=0.0)
    attended = (acc / l_i[:, None]).to(raw_g_t.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw_g_t.to(tl.float32)))).to(raw_g_t.dtype).to(tl.float32)
    out_off = row.to(tl.int64) * out_row_stride + head_global.to(tl.int64) * DIM
    tl.store(out_ptr + out_off[:, None] + dims[None, :], (attended * sig).to(raw_g_t.dtype), mask=head_ok[:, None])


@triton.jit(do_not_specialize=("gate_row_stride", "gate_head_stride", "out_row_stride", "num_splits"))
def _qsa_direct_merge_kernel(
    part_out_ptr, part_lse_ptr, gate_ptr, out_ptr, gate_row_stride, gate_head_stride, out_row_stride, num_splits,
    HEADS: tl.constexpr, DIM: tl.constexpr, SPLITS_POW2: tl.constexpr, SLICE: tl.constexpr,
):
    program = tl.program_id(0)
    row = program // HEADS
    head = program % HEADS
    dims = tl.program_id(1) * SLICE + tl.arange(0, SLICE)
    splits = tl.arange(0, SPLITS_POW2)
    lse = tl.load(part_lse_ptr + program.to(tl.int64) * num_splits + splits, mask=splits < num_splits, other=float("-inf"))
    live = lse > float("-inf")
    top_lse = tl.max(lse, axis=0)
    w = tl.where(live, tl.math.exp2(lse - top_lse), 0.0)
    partial = tl.load(part_out_ptr + (program.to(tl.int64) * num_splits + splits)[:, None] * DIM + dims[None, :], mask=live[:, None], other=0.0)
    acc = tl.sum(w[:, None] * partial, axis=0) / tl.sum(w, axis=0)
    raw = tl.load(gate_ptr + row.to(tl.int64) * gate_row_stride + head.to(tl.int64) * gate_head_stride + dims)
    attended = acc.to(raw.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw.to(tl.float32)))).to(raw.dtype).to(tl.float32)
    tl.store(out_ptr + row.to(tl.int64) * out_row_stride + head.to(tl.int64) * DIM + dims, (attended * sig).to(raw.dtype))


@triton.jit(do_not_specialize=("N", "layer", "max_union", "q_row_stride", "q_head_stride", "g_row_stride", "g_head_stride", "kv_unit_stride", "out_row_stride"))
def _qsa_union_attn_kernel(
    query_ptr, gate_ptr, keys_ptr, values_ptr, units_ptr, union_kv_rows_ptr, union_masks_ptr, union_counts_ptr, positions_ptr, out_ptr,
    N, layer, max_union, q_row_stride, q_head_stride, g_row_stride, g_head_stride, kv_unit_stride, out_row_stride, scale_log2,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, KV_TOK_STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr,
    BQ: tl.constexpr, BN_BLOCKS: tl.constexpr, STAGES: tl.constexpr,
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
        s = tl.where((bmask[None, :] & q_bit[:, None]) != 0, tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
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
        keep = ((bmask[None, :] & q_bit[:, None]) != 0) & u_valid[None, :]
        s = tl.where(keep, tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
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
    t_valid = t_q_valid & (t_off_t < ((t_pos + 1) % BLOCK))
    if tl.max(t_valid.to(tl.int32), axis=0) > 0:
        t_tok = ((t_pos + 1) // BLOCK) * BLOCK + t_off_t
        t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
        t_addr = t_unit.to(tl.int64) * kv_unit_stride + (t_tok % PAGE).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
        kt = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        vt = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        st = tl.where((q_local[:, None] == t_q[None, :]) & t_valid[None, :], tl.dot(q, tl.trans(kt)) * scale_log2, float("-inf"))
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
    attended = (acc / l_i[:, None]).to(raw_g_t.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-raw_g_t.to(tl.float32)))).to(raw_g_t.dtype).to(tl.float32)
    out_off = q_global.to(tl.int64) * out_row_stride + head_global.to(tl.int64) * DIM
    tl.store(out_ptr + out_off[:, None] + dims[None, :], (attended * sig).to(raw_g_t.dtype), mask=q_valid[:, None])


@triton.jit(do_not_specialize=("N", "layer", "max_union", "num_splits", "q_row_stride", "q_head_stride", "kv_unit_stride"))
def _qsa_union_split_kernel(
    query_ptr, keys_ptr, values_ptr, units_ptr, union_kv_rows_ptr, union_masks_ptr, union_counts_ptr, positions_ptr,
    part_out_ptr, part_lse_ptr, N, layer, max_union, num_splits, q_row_stride, q_head_stride, kv_unit_stride, scale_log2,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, KV_TOK_STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr,
    BQ: tl.constexpr, BN_BLOCKS: tl.constexpr, STAGES: tl.constexpr,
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
            s = tl.where((bmask[None, :] & q_bit[:, None]) != 0, tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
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
        keep = ((bmask[None, :] & q_bit[:, None]) != 0) & u_valid[None, :]
        s = tl.where(keep, tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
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
        t_valid = t_q_valid & (t_off_t < ((t_pos + 1) % BLOCK))
        if tl.max(t_valid.to(tl.int32), axis=0) > 0:
            t_tok = ((t_pos + 1) // BLOCK) * BLOCK + t_off_t
            t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
            t_addr = t_unit.to(tl.int64) * kv_unit_stride + (t_tok % PAGE).to(tl.int64) * KV_TOK_STRIDE + kv_head_off
            kt = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            vt = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            st = tl.where((q_local[:, None] == t_q[None, :]) & t_valid[None, :], tl.dot(q, tl.trans(kt)) * scale_log2, float("-inf"))
            row_max = tl.max(st, axis=1)
            has_any = row_max > float("-inf")
            m_new = tl.where(has_any, tl.maximum(m_i, row_max), m_i)
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(has_any & (m_i > float("-inf")), tl.math.exp2(m_i - m_safe), 1.0)
            pt = tl.math.exp2(st - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(pt, axis=1)
            acc = acc * alpha[:, None] + tl.dot(pt.to(vt.dtype), vt)
            m_i = m_new

    has = l_i > 0.0
    lse = tl.where(has, m_i + tl.math.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    slot = (q_global.to(tl.int64) * HEADS + head_global.to(tl.int64)) * num_splits + split
    tl.store(part_lse_ptr + slot, lse, mask=q_valid)
    tl.store(part_out_ptr + slot[:, None] * DIM + dims[None, :], acc / tl.where(has, l_i, 1.0)[:, None], mask=q_valid[:, None] & has[:, None])


def _split_plan(rows: int, kv_heads: int, top: int) -> tuple[int, int]:
    entries = top + 1
    wanted = max(1, TARGET_PROGRAMS // (rows * kv_heads))
    split_entries = triton.cdiv(triton.cdiv(entries, wanted), ENTRIES) * ENTRIES
    return split_entries, triton.cdiv(entries, split_entries)


def kernel_fn(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    n, heads, dim = query.shape
    _, page, kv_heads, _ = keys.shape
    nb, rotary = block_cos.shape
    device = query.device
    out = torch.empty((n, heads * dim), dtype=query.dtype, device=device)
    if n == 0:
        return out

    positions_i64 = positions if positions.dtype == torch.int64 and positions.is_contiguous() else positions.to(torch.int64).contiguous()
    units_i32 = units if units.dtype == torch.int32 and units.is_contiguous() else units.to(torch.int32).contiguous()
    page_rows_c = page_rows if page_rows.dtype == torch.int64 and page_rows.is_contiguous() else page_rows.to(torch.int64).contiguous()
    index_query_c = index_query if index_query.is_contiguous() else index_query.contiguous()
    k_norm_c = k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()
    cos_c = block_cos if block_cos.is_contiguous() else block_cos.contiguous()
    sin_c = block_sin if block_sin.is_contiguous() else block_sin.contiguous()

    kv_tok_stride = keys.stride(1)
    rows_per_unit = keys.stride(0) // kv_tok_stride
    top = min(TOP_BLOCKS, nb)
    use_direct = n <= DIRECT_SPLIT_MAX_Q

    if nb > 0:
        k_block = torch.empty((nb, IDX_DIM), dtype=query.dtype, device=device)
        _block_keys_kernel[(triton.cdiv(nb, 16),)](
            index_rows, page_rows_c, layer * PAGE, k_norm_c, cos_c, sin_c, k_block, nb, EPS,
            BLOCK=BLOCK, PAGE=PAGE, DIM=IDX_DIM, ROTARY=rotary, TILE=16, num_warps=4,
        )
        selected = torch.empty((n, top), dtype=torch.int32, device=device)
        score_bm = 16 if n <= 128 else 32
        score_bn = 128
        score_stride = triton.cdiv(nb, 32) * 32
        max_rows_l2 = max(score_bm, ((SCORE_CHUNK_MB * 1024 * 1024) // 4) // score_stride)
        q_chunk = min(n, (max_rows_l2 // score_bm) * score_bm) if n > score_bm else n
        scores_buf = torch.empty((q_chunk, score_stride), dtype=torch.float32, device=device)
        inv_sqrt = 1.0 / math.sqrt(IDX_DIM)
        n_tiles_max = triton.cdiv(nb, score_bn)

        for q0 in range(0, n, q_chunk):
            m_cur = min(q_chunk, n - q0)
            m_blocks = triton.cdiv(m_cur, score_bm)
            num_splits = min(n_tiles_max, max(1, triton.cdiv(TARGET_PROGRAMS, m_blocks)))
            _qsa_score_wgmma_kernel[(m_blocks, num_splits)](
                index_query_c, k_block, positions_i64, scores_buf, score_stride, q0, m_cur, nb, num_splits, inv_sqrt,
                BM=score_bm, BN=score_bn, IDX_H=IDX_HEADS, IDX_D=IDX_DIM, BLOCK=BLOCK, STAGES=2,
                num_warps=4 if score_bm == 16 else 8,
            )
            _MOD.launch_topk(
                m_cur, scores_buf.data_ptr(), positions_i64.data_ptr(), selected.data_ptr(),
                score_stride, m_cur, q0, nb, top, BLOCK, sorted_output=use_direct,
            )
    else:
        selected = torch.empty((n, 1), dtype=torch.int32, device=device)

    if use_direct:
        split_entries, splits = _split_plan(n, kv_heads, top)
        if splits == 1:
            _qsa_direct_fused_kernel[(n, kv_heads)](
                query, gate, keys, values, units_i32, selected, selected.stride(0), positions_i64, out,
                layer, SCALE * LOG2E, query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
                out.stride(0), keys.stride(0), kv_tok_stride, top,
                HEADS=heads, KV_HEADS=kv_heads, DIM=dim, BLOCK=BLOCK, PAGE=PAGE,
                ENTRIES_STEP=ENTRIES, QUERY_ROWS_PAD=QUERY_ROWS, STAGES=2, num_warps=4,
            )
            return out
        part_out = torch.empty((n, heads, splits, dim), dtype=torch.float32, device=device)
        part_lse = torch.empty((n, heads, splits), dtype=torch.float32, device=device)
        warps, stages = (8, 1) if n <= 2 else (4, 2)
        _qsa_direct_split_kernel[(n, kv_heads, splits)](
            query, keys, values, units_i32, selected, selected.stride(0), positions_i64, part_out, part_lse,
            layer, SCALE * LOG2E, query.stride(0), query.stride(1), keys.stride(0), kv_tok_stride,
            top, splits, split_entries,
            HEADS=heads, KV_HEADS=kv_heads, DIM=dim, BLOCK=BLOCK, PAGE=PAGE,
            ENTRIES_STEP=ENTRIES, QUERY_ROWS_PAD=QUERY_ROWS, STAGES=stages, num_warps=warps,
        )
        _qsa_direct_merge_kernel[(n * heads, dim // MERGE_SLICE)](
            part_out, part_lse, gate, out, gate.stride(0), gate.stride(1), out.stride(0), splits,
            HEADS=heads, DIM=dim, SPLITS_POW2=triton.next_power_of_2(splits), SLICE=MERGE_SLICE, num_warps=2,
        )
        return out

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
            bq, num_groups, selected.data_ptr(), positions_i64.data_ptr(), units_i32.data_ptr(),
            union_kv_rows.data_ptr(), union_masks.data_ptr(), union_counts.data_ptr(),
            n, nb, top, max_union, stripe_blocks, layer, rows_per_unit, BLOCK, PAGE,
        )
    else:
        max_union = 1
        union_kv_rows = torch.empty((num_groups, 1), dtype=torch.int32, device=device)
        union_masks = torch.empty((num_groups, 1), dtype=mask_dtype, device=device)
        union_counts = torch.zeros((num_groups,), dtype=torch.int32, device=device)

    attn_splits = 8 if (nb > 0 and n <= BQ8_SPLIT_MAX_Q) else 1
    if attn_splits > 1:
        part_out = torch.empty((n, heads, attn_splits, dim), dtype=torch.float32, device=device)
        part_lse = torch.empty((n, heads, attn_splits), dtype=torch.float32, device=device)
        _qsa_union_split_kernel[(num_groups, kv_heads, attn_splits)](
            query, keys, values, units_i32, union_kv_rows, union_masks, union_counts, positions_i64, part_out, part_lse,
            n, layer, max_union, attn_splits, query.stride(0), query.stride(1), keys.stride(0), SCALE * LOG2E,
            HEADS=heads, KV_HEADS=kv_heads, DIM=dim, KV_TOK_STRIDE=kv_tok_stride, BLOCK=BLOCK, PAGE=PAGE,
            BQ=bq, BN_BLOCKS=bn_blocks, STAGES=2, num_warps=num_warps,
        )
        _qsa_direct_merge_kernel[(n * heads, dim // MERGE_SLICE)](
            part_out, part_lse, gate, out, gate.stride(0), gate.stride(1), out.stride(0), attn_splits,
            HEADS=heads, DIM=dim, SPLITS_POW2=triton.next_power_of_2(attn_splits), SLICE=MERGE_SLICE, num_warps=2,
        )
        return out

    _qsa_union_attn_kernel[(num_groups, kv_heads)](
        query, gate, keys, values, units_i32, union_kv_rows, union_masks, union_counts, positions_i64, out,
        n, layer, max_union, query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
        keys.stride(0), out.stride(0), SCALE * LOG2E,
        HEADS=heads, KV_HEADS=kv_heads, DIM=dim, KV_TOK_STRIDE=kv_tok_stride, BLOCK=BLOCK, PAGE=PAGE,
        BQ=bq, BN_BLOCKS=bn_blocks, STAGES=2, num_warps=num_warps,
    )
    return out
