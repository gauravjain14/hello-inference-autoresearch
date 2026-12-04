"""Collectives split into transfer and waiting for the slowest rank (arc/comm_skew.py), and the overhead loop's H7 site
with its levers (arc/overhead_levers.py L8-L10)."""
from __future__ import annotations

import gzip
import json

from arc import comm_skew as C
from arc import overhead_levers as OL
from arc import overhead_loop as O

US = 1000


def rec(rank, durs, offset_ns=0):
    """One rank's recording: compute, then an all-reduce of the given durations (us), each step; its own clock base."""
    kernels, t = [], offset_ns
    for d in durs:
        kernels.append([t, 200 * US, 0, 7])
        kernels.append([t + 200 * US, d * US, 1, 7])
        t += 400 * US
    return {"rank": rank, "names": ["moe_expert_gemm", "ncclDevKernel_AllReduce_Sum_f32_RING_LL"], "kernels": kernels}


def test_the_shortest_duration_is_the_transfer_and_the_rest_is_waiting_whatever_the_clocks(tmp_path):
    a = rec(0, [100, 40, 100])        # rank 0 arrived early twice (it waited 60 us), last once
    b = rec(1, [40, 100, 40], offset_ns=137 * US)  # another clock base, as measured on DeepSeek B-1
    for r, x in ((0, a), (1, b)):
        (tmp_path / f"prof_3_rank{r}.json.gz").write_bytes(gzip.compress(json.dumps(x).encode()))
    res = C.split(C.load(tmp_path, 3), steps=3)
    c = res["collectives"]["ncclDevKernel_AllReduce_Sum_f32_RING_LL"]
    assert c["instances"] == 3 and c["unmatched"] == [0, 0] and c["arrived_last"] == {0: 1, 1: 2}
    assert c["per_rank"][0] == {"wait_ms": 0.04, "transfer_ms": 0.04} and c["per_rank"][1] == {"wait_ms": 0.02, "transfer_ms": 0.04}
    assert "moe_expert_gemm" not in res["collectives"] and C.totals(res)[0]["wait_share"] == 0.5


def test_waiting_inside_collectives_is_a_site_with_its_levers():
    comm = {"steps": 40, "totals": {0: {"wait_ms": 2.738, "transfer_ms": 2.706}, 1: {"wait_ms": 3.35, "transfer_ms": 2.706}},
            "collectives": {"ncclDevKernel_AllReduce_Sum_f32_RING_LL": {"instances": 1677, "arrived_last": {0: 441, 1: 358},
                                                                          "per_rank": {0: {"wait_ms": 2.72, "transfer_ms": 1.67},
                                                                                       1: {"wait_ms": 3.33, "transfer_ms": 1.67}}}}}
    r = {"scenario": {"id": "D3", "kind": "decode", "batch": 32, "prompt_tokens": 512},
         "windows": [{"k": 2, "step_ms": [59.1] * 10, "recorded": {"comm_split": comm, "ranks": [
             {"rank": 0, "kernels": 1000, "busy_ms": 57.28, "gap_ms": 0.69, "span_ms": 58.0}]}}]}
    h7 = next(s for s in O.sites([r]) if s["kind"] == "H7")
    assert h7["lost_ms"] == 3.044 and h7["evidence"]["transfer_us_per_call"] == 64.5
    assert [lv for lv, _ in OL.applicable(h7)] == ["L8", "L9"]  # 64.5 us per call: not latency-bound by the rule
    assert OL.LEVERS["L8"]["lane"] == "runtime" and OL.LEVERS["L10"]["kinds"] == ("H7",)
