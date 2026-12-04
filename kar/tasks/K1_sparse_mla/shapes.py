"""Real engine shapes. Decode/verify rows = batch per DP rank x (K+1) with DSpark K=5 (AgentX golden setting); compressed layers (38 of 40)
read the 128-row FP8 window plus the indexer's top-512 FP4 rows. C1 layers (20-39): 128 compressed tokens per page;
C2 layers (2-19): 64. Prefill: one 2,048-token chunk at 64K context."""

def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("verify_b1_c1_32k", 3, batch=1, q=6, ext="fp4", ctx=32768),
    _s("verify_b8_c1_32k", 2, batch=8, q=6, ext="fp4", ctx=32768),
    _s("verify_b32_c2_64k", 2, batch=32, q=6, ext="fp4", ctx=65536, ratio=2),
    _s("verify_b64_c1_128k", 2, batch=64, q=6, ext="fp4", ctx=131072),
    _s("draft_b32_fp8", 1, batch=32, q=6, ext="fp8", ctx=32768, width=8),
    _s("prefill_2048_c1_64k", 2, batch=1, q=2048, ext="fp4", ctx=65536),
    # AgentX is prefill-heavy at long context (median input 142k): the lead asked for 8k / 32k / 114k chunks.
    _s("prefill_2048_c1_8k", 1, batch=1, q=2048, ext="fp4", ctx=8192),
    _s("prefill_2048_c2_32k", 1, batch=1, q=2048, ext="fp4", ctx=32768, ratio=2),
    _s("prefill_2048_c1_114k", 2, batch=1, q=2048, ext="fp4", ctx=116736),
]

NEARBY = [
    _s("swa_only_b3", 1, batch=3, q=4, ext="none", ctx=4096),
    _s("verify_b5_q7_early", 1, batch=5, q=7, ext="fp4", ctx=300, ratio=2),
    _s("verify_b2_empty", 1, batch=2, q=4, ext="fp4", ctx=8192, edge="empty"),
    _s("verify_b3_peaky", 1, batch=3, q=4, ext="fp4", ctx=16384, edge="peaky"),
    _s("verify_b2_sink", 1, batch=2, q=4, ext="fp4", ctx=16384, ratio=2, edge="sink"),
    _s("prefill_160_c2", 1, batch=1, q=160, ext="fp4", ctx=9000, ratio=2),
    _s("verify_b1_q1", 1, batch=1, q=1, ext="fp4", ctx=777),
]
