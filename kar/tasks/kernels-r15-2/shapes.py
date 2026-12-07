"""Decode rows per step in the served workload (fixed ISL 2048 / OSL 256 at concurrency 1, 8, 16; decode batch p50 1, 8
and 16 per the run's step mix): every decode query sits at position 2048-2303, past the dense limit (2050), so it
attends 512 selected blocks + its tail (2048-2051 tokens). One call = one of the 10 full-attention layers of a decode
step. The lane's target regime is decode b1 @4k (weight 3)."""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("decode_b1", 3, rows=1, base=2176, spread=1),
    _s("decode_b8", 2, rows=8, base=2048, spread=256),
    _s("decode_b16", 2, rows=16, base=2048, spread=256),
]

NEARBY = [
    _s("b1_dense_short", 1, rows=1, base=101, spread=1),       # complete 25 <= 512: every block, tail 2
    _s("b2_tail_only", 1, rows=2, base=1, spread=3),            # positions 1, 2: no complete block
    _s("b3_no_tail", 1, rows=3, base=2047, spread=1),           # (p+1) % 4 == 0
    _s("b5_8k", 1, rows=5, base=8000, spread=200),
    _s("b1_32k", 1, rows=1, base=32765, spread=1),
    _s("b12_sharp", 1, rows=12, base=2050, spread=250, edge="sharp"),
    _s("b13", 1, rows=13, base=1500, spread=1100),              # dense and sparse rows in one batch
    _s("b32", 1, rows=32, base=2048, spread=256),
]
