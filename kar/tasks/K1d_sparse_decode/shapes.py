"""DeepSeek-V4.1 sparse MLA decode/verify at 100k context (the lead, 2026-12-04): rows = users x (K+1), K = 5 drafts
(the profile's draft_tokens 5): 16 rows (16 users, one row each), 96 (16 users verifying), 192 (32 users verifying),
on C1 and C2 layers; 64 heads (attention-DP shard), the 128-row FP8 window plus the indexer's top-512 FP4 rows. Every
key of a row is attended here (a CP4 rank attends a quarter of them: the quarter shapes)."""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("decode_b16_q1_c1_100k", 1, batch=16, q=1, ext="fp4", ctx=102400),
    _s("verify_b16_c1_100k", 1, batch=16, q=6, ext="fp4", ctx=102400),
    _s("verify_b32_c1_100k", 2, batch=32, q=6, ext="fp4", ctx=102400),
    _s("verify_b32_c2_100k", 2, batch=32, q=6, ext="fp4", ctx=102400, ratio=2),
]

NEARBY = [
    _s("verify_b32_c1_100k_quarter", 1, batch=32, q=6, ext="fp4", ctx=102400, width=128),
    _s("verify_b2_empty", 1, batch=2, q=4, ext="fp4", ctx=8192, edge="empty"),
    _s("verify_b2_sink", 1, batch=2, q=4, ext="fp4", ctx=16384, ratio=2, edge="sink"),
]
