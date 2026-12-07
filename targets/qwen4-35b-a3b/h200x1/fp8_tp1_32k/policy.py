"""Target-local compiled runtime policy for:
Qwen4-35B-A3B-FP8 · 1× H200 · FP8 · TP1 · 32K/40K context (`turbo-v5`).

Self-contained by design (copy-over-couple): editing or removing this target never affects any
other compiled target.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen4H200x1Policy:
    gpu_hbm_gb: float = 141.0
    gmu: float = 0.94
    max_context: int = 40960
    max_batch: int = 16
    draft_tokens: int = 2
    spec_max_batch: int = 16
    state_block_tokens: int = 2048
    short_prefill_max_tokens: int = 16
    short_prefill_batches: tuple[int, ...] = (1, 2, 4, 8, 16)
    chunk_prefill_tokens: int = 2048
    chunk_prefill_batches: tuple[int, ...] = (1, 2, 3, 4)
    mixed_batch_graph_partition: bool = True
    moe_decode_mode: str = "fused"
    qsa_decode_mode: str = "split"
    decode_pdl: bool = True
    gdn_fused_verify: bool = True
    gdn_verify_pdl: bool = True

    def validate(self) -> list[str]:
        """Verify compiled Qwen4 invariants before launch on 1× H200."""
        errors: list[str] = []
        if self.draft_tokens != 2:
            errors.append(f"draft_tokens={self.draft_tokens}: k=2 is optimal for Qwen4 MTP (k=3 regresses lm_head cost)")
        if self.spec_max_batch < self.max_batch:
            errors.append(f"spec_max_batch ({self.spec_max_batch}) < max_batch ({self.max_batch}) disables c=8/16 SpecDec")
        if self.state_block_tokens != self.chunk_prefill_tokens:
            errors.append("state_block_tokens must match chunk_prefill_tokens for zero-wave graphed chunk prefill")
        if self.max_batch not in self.short_prefill_batches:
            errors.append("short_prefill_batches must cover max_batch to prevent eager tail fallbacks")
        headroom_gb = self.gpu_hbm_gb * (1.0 - self.gmu)
        if headroom_gb < 6.0:
            errors.append(f"gmu={self.gmu} leaves only {headroom_gb:.2f} GB (< 6.0 GB activation/graph floor)")
        return errors


DEFAULT_POLICY = Qwen4H200x1Policy()
