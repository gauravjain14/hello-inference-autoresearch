"""Target-local compiled runtime policy for:
Qwen4-35B-A3B-FP8 · 1× H200 · FP8 · TP1 · 131K AgentX multi-turn traces.

Self-contained by design (copy-over-couple): independent static build for long-context
multi-turn coding traffic, cleanly decoupled from the 2K short-context target.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen4H200x1AgentX131KPolicy:
    gpu_hbm_gb: float = 141.0
    gmu: float = 0.92
    max_context: int = 131072
    max_batch: int = 16
    draft_tokens: int = 2
    spec_max_batch: int = 16
    mtp_prefix_persist: bool = True
    state_block_tokens: int = 512
    chunk_prefill_tokens: int = 36864
    moe_decode_mode: str = "fused"
    qsa_decode_mode: str = "split"
    decode_pdl: bool = True

    def validate(self) -> list[str]:
        """Verify compiled Qwen4 131K AgentX invariants before launch on 1× H200."""
        errors: list[str] = []
        if self.max_context < 131072:
            errors.append(f"max_context={self.max_context} < 131072 truncates AgentX multi-turn traces")
        if self.draft_tokens != 2:
            errors.append(f"draft_tokens={self.draft_tokens}: k=2 is optimal for Qwen4 bundled MTP")
        if not self.mtp_prefix_persist:
            errors.append("mtp_prefix_persist must be True to keep SpecDec active on >90% warm AgentX hits")
        headroom_gb = self.gpu_hbm_gb * (1.0 - self.gmu)
        if headroom_gb < 6.0:
            errors.append(f"gmu={self.gmu} leaves only {headroom_gb:.2f} GB (< 6.0 GB activation/graph floor)")
        return errors


DEFAULT_POLICY = Qwen4H200x1AgentX131KPolicy()
