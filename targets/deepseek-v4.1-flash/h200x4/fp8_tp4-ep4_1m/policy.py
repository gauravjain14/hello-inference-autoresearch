"""Target-local KV-publish, prefill-chunk, and overlap policy for:
DeepSeek-V4.1-Flash · 4× H200 · FP8 · TP4+EP4 · 1M context (`neon-tp4-v15`).

Self-contained by design (copy-over-couple): editing or removing this target never affects any
other compiled target.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeepSeekH200x4Policy:
    gpu_hbm_gb: float = 141.0
    gmu: float = 0.92
    prefill_chunk_tokens: int = 8192
    prefill_budget_while_decoding: int = 8192
    max_batch_tokens: int = 16384
    decode_turns: tuple[int, bool] = (8, True)
    window_publish: bool = True
    continuation_tail_overlap: bool = True
    fast_tp_control: bool = True
    metrics_interval_secs: int = 5
    host_tier_pinned_gb: int = 100
    broadcast_chunk_bytes: int = 64 << 20  # 64 MiB cap when optional host tier is active
    attn_tp: int = 4
    cp: int = 1
    ep: int = 4

    def validate(self) -> list[str]:
        """Check target-specific invariants before launching 4× H200 jobs."""
        errors: list[str] = []
        if self.cp != 1:
            errors.append("Replicated TP4 KV & window-publish assumes cp == 1")
        if self.prefill_budget_while_decoding < self.prefill_chunk_tokens:
            errors.append(
                f"prefill_budget_while_decoding ({self.prefill_budget_while_decoding}) "
                f"< prefill_chunk_tokens ({self.prefill_chunk_tokens}) silently caps steady-state chunks"
            )
        if self.max_batch_tokens < self.prefill_chunk_tokens:
            errors.append("max_batch_tokens must be >= prefill_chunk_tokens")
        headroom_gb = self.gpu_hbm_gb * (1.0 - self.gmu)
        if headroom_gb < 4.0:
            errors.append(f"gmu={self.gmu} leaves only {headroom_gb:.2f} GB/GPU (< 4.0 GB safety floor)")
        if self.broadcast_chunk_bytes > (256 << 20):
            errors.append("broadcast_chunk_bytes exceeds 256 MiB peak staging cap")
        return errors


DEFAULT_POLICY = DeepSeekH200x4Policy()
