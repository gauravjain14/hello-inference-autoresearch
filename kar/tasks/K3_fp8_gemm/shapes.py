"""Real engine projections (per H200; attention is replicated on every DP rank, so every GPU runs them all).
Decode/verify rows m = batch per DP rank x 6 (DSpark K=5 verify): b1 = 6, b8 = 48, b32 = 192, b64 = 384; prefill
chunks of 2,048 rows.

  qakv   merged Q-A + KV  (wq_a 1280 | wkv 512 rows)      n 1792,  k 5120, attn_norm prologue
  qb     Q-B              (64 heads x 512)                n 32768, k 1280, q_norm prologue      (35 of 43 layers)
  qbidx  Q-B + index Q-B  (32768 | 32 x 128)              n 36864, k 1280, q_norm prologue      (8 index layers)
  oa     grouped O-A      (8 groups x 1024, K 4096 each)  g 8, n 1024, k 4096, no norm
  ob     O-B                                              n 5120,  k 8192, no norm
  w13    shared expert w1 | w3 merged                     n 4608,  k 5120, ffn_norm prologue
  w2     shared expert down                               n 5120,  k 2304, no norm

Weights follow each projection's share of the per-step FP8 weight stream (Q-B 27%, O-B 26%, O-A 21%, w13 15%,
w2 7%, Q-A+KV 6%), spread over the batch sizes, with Q-A+KV and one prefill shape added for coverage."""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


QAKV = dict(n=1792, k=5120, norm=True, act="resid")
QB = dict(n=32768, k=1280, norm=True, act="qa")
QBIDX = dict(n=36864, k=1280, norm=True, act="qa")
OA = dict(g=8, n=1024, k=4096, act="attn")
OB = dict(n=5120, k=8192, act="oa")
W13 = dict(n=4608, k=5120, norm=True, act="resid")
W2 = dict(n=5120, k=2304, act="swiglu")

SCORED = [
    _s("qakv_b1_m6", 1, m=6, **QAKV),
    _s("qb_b1_m6", 2, m=6, **QB),
    _s("oa_b1_m6", 2, m=6, **OA),
    _s("ob_b8_m48", 2, m=48, **OB),
    _s("w13_b8_m48", 2, m=48, **W13),
    _s("qbidx_b32_m192", 1, m=192, **QBIDX),
    _s("oa_b32_m192", 2, m=192, **OA),
    _s("w2_b32_m192", 1, m=192, **W2),
    _s("ob_b64_m384", 2, m=384, **OB),
    _s("qakv_b64_m384", 1, m=384, **QAKV),
    _s("qb_prefill_m2048", 1, m=2048, **QB),
    # Prequantized inputs (lane M's decode profile: low-N FP8 GEMMs are ~44-51% of decode busy time): the producer's
    # epilogue emits block-32 FP8, the GEMM reads 1 B/element and skips the cast.
    _s("ob_b1_m6_fp8in", 2, m=6, fp8_in=True, **OB),
    _s("oa_b8_m48_fp8in", 1, m=48, fp8_in=True, **OA),
    _s("w2_b1_m6_fp8in", 1, m=6, fp8_in=True, **W2),
]

NEARBY = [
    _s("qakv_m1", 1, m=1, **QAKV),
    _s("w2_m7", 1, m=7, **W2),
    _s("oa_m33", 1, m=33, **OA),
    _s("small_m5_n384_k512_norm", 1, m=5, n=384, k=512, norm=True, act="resid"),
    _s("w13_m24_edge_rows", 1, m=24, edge="rows", **W13),
    _s("ob_m12_edge_rows", 1, m=12, edge="rows", **OB),
    _s("qb_m521", 1, m=521, **QB),
    _s("ob_m13_fp8in_edge_rows", 1, m=13, edge="rows", fp8_in=True, **OB),
]
