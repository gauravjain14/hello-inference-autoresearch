"""Prompt tokens per prefill forward in the served workload (fixed ISL 2048 / OSL 256 at concurrency 1, 8, 16): one
2048-token prompt read alone, and the 8192-token packed chunk of the lane's regime (prefill 8192 tok, 523 ms
measured vs 47.8 ms floor). One call = one of the 81 hyper-connections of a prefill forward (2 per layer x 40 + the
final mixer)."""


def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("prefill_2048", 2, rows=2048),
    _s("prefill_8192", 3, rows=8192),
]

NEARBY = [
    _s("t1", 1, rows=1),
    _s("t17", 1, rows=17),
    _s("t300_zero_rows", 1, rows=300, edge="zero_rows"),
    _s("t1000_large", 1, rows=1000, edge="large"),
    _s("t4100", 1, rows=4100),
]
