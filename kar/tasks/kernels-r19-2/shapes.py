"""Shapes from Qwen4-35B-A3B-FP8 AgentX + 36K prefill regimes.

Covers BOTH:
- Short/medium AgentX cache-hit continuation turns (Q=64, 256, 1024, 2048 at ctx=4K, 16K, 36K)
  where prior SM90 WGMMA regressed p90 TTFT due to small-Q SM starvation and Triton JIT stalls.
- Cold long-prompt prefill (Q=4096 @ ctx=4K, Q=34813 @ ctx=2051 for the 36,864-token regime).
"""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("cont_64_ctx16k", 2, n_queries=64, context=16384, overlap="realistic"),
    _s("cont_256_ctx36k", 2, n_queries=256, context=36864, overlap="realistic"),
    _s("cont_1024_ctx16k", 2, n_queries=1024, context=16384, overlap="realistic"),
    _s("prefill_4k_ctx4k", 1, n_queries=4096, context=4096, overlap="realistic"),
    _s("prefill_36k_ctx0", 3, n_queries=34813, context=2051, overlap="realistic"),
]

NEARBY = [
    _s("edge_single_q", 1, n_queries=1, context=2051, overlap="realistic"),
    _s("edge_tail17", 1, n_queries=17, context=2051, overlap="realistic"),
    _s("edge_dense_pos0", 1, n_queries=12, context=0, overlap="realistic"),
    _s("edge_nonaligned", 1, n_queries=133, context=4097, overlap="realistic"),
    _s("edge_low_overlap", 1, n_queries=256, context=4096, overlap="low"),
]
