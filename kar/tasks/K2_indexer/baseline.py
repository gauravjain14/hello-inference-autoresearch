"""Baseline: the reference itself (fp32 torch, one request at a time; it never holds more than a chunk of logits). The
Hopper stand-in this kernel replaces (torch RoPE + TileLang fp4_act_quant of the index query, the Triton FP4 paged MQA
logits kernel writing a dense [rows, capacity] logits buffer, candidate_mask for CED consumers, DeepSelect top-512,
and for the source candidate_block_max + DeepSelect top-2048) needs the engine image; kar/bench/standins_k2.py runs
it on these same inputs (BF16 logits as the engine runs it today, and fp32) and DESCRIPTION.md records its time."""
from reference import reference as kernel_fn  # noqa: F401
