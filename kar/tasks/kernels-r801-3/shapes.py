"""Shapes drawn from Qwen4-35B-A3B-FP8 prefill 36864 tok, 16k, 4k, and prefix-cache resume regimes.

Model geometry: H=16, KV_H=2 (GQA=8), D=256, H_idx=4, D_idx=128, ROTARY=64, BLOCK=4, TOP=512, PAGE=128.
Dense limit is (512 + 1) * 4 - 2 = 2050, so sparse queries start at max(context, 2051).
"""

SCORED = [
    {"name": "prefill_4k", "weight": 1.0, "args": {"context": 0, "seq_len": 4096}},
    {"name": "prefill_16k", "weight": 2.0, "args": {"context": 0, "seq_len": 16384}},
    {"name": "prefill_36k", "weight": 4.0, "args": {"context": 0, "seq_len": 36864}},
    {"name": "resume_16k_2k", "weight": 2.0, "args": {"context": 16384, "seq_len": 2048}},
]

NEARBY = [
    {"name": "odd_4099", "args": {"context": 0, "seq_len": 4099}},
    {"name": "resume_odd_3072_515", "args": {"context": 3072, "seq_len": 515}},
    {"name": "short_tail_2055", "args": {"context": 2051, "seq_len": 19}},
]
