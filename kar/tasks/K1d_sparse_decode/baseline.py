"""Baseline: the reference itself (fp32 torch). The Hopper stand-in this kernel replaces (torch Q-RoPE, TileLang
unpack_kv gather of every row to BF16, FlashMLA 15f13e5 sm90 sparse prefill kernel, torch inverse RoPE) needs the
engine image; it is timed there on these same inputs (see DESCRIPTION.md)."""
from reference import reference as kernel_fn  # noqa: F401
