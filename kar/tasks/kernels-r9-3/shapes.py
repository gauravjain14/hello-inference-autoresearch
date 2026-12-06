"""Decode rows per step in the served workload (fixed ISL 2048 / OSL 256 at concurrency 1, 8, 16; decode batch p50
1, 8 and 16 per the run's step mix). One call = one of the 30 GDN layers of one decode step. The target regime of this
lane is decode b16 (weight 3)."""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("decode_b1", 2, rows=1),
    _s("decode_b8", 2, rows=8),
    _s("decode_b16", 3, rows=16),
]

NEARBY = [
    _s("b2", 1, rows=2),
    _s("b5", 1, rows=5),
    _s("b12_saturate", 1, rows=12, edge="saturate"),
    _s("b13", 1, rows=13),
    _s("b32", 1, rows=32),
]
