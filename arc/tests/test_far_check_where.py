"""The far-check's per-position analysis (infra/bench/inkling_far_check_worker.where): token j's logprob comes from
query row j - 1, which has max(0, j - 1024) keys in the far region."""
import numpy as np

from infra.bench.inkling_far_check_worker import where


def test_largest_differences_carry_their_query_row_chunk_place_and_far_keys():
    single = np.full(10_000, -1.0)
    single[0] = np.nan
    mode = single.copy()
    mode[5] -= 3.0
    mode[9_000] += 0.7
    got = where(single, mode, 4096, 8192, top=2)
    assert got["largest"][0] == {"token": 5, "query": 4, "in_chunk": 4, "in_chunk_of_8192": 4, "far_keys": 0,
                                 "d": -3.0, "single": -1.0, "mode": -4.0}
    assert got["largest"][1]["in_chunk"] == 8_999 % 4096 and got["largest"][1]["far_keys"] == 9_000 - 1024
    assert got["by_far_keys"]["0"]["signed_mean"] < 0 and got["by_far_keys"]["8192+"]["over_0.5"] == 0
