"""4-Tier Tractable Verification Ladder for Arc Neon.

Stops Arc from wasting hours running full 3,600s benchmarks on every small experiment.
Every optimization climbs a strict cost-proportional ladder:
  - Tier 0 (< 3 s, 0 GPUs):   AST/syntax, unit tests, and KB rule-regression replay.
  - Tier 1 (20-45 s, 1-4 GPU): Isolated Mid-State Oracle (bit-exact/tol, CUDA graph replay, us & MBU%).
  - Tier 2 (3-5 min, 4 GPU):  Full-model step profile (b1..b16 + prefill) + 120s steady screen + 128-Q GSM8K smoke.
  - Tier 3 (Milestone ONLY):  Full 1,319-Q GSM8K quality gate + official 3,600s AgentX fixed benchmark.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from arc import formal_verify, rule_engine


@dataclass(frozen=True)
class VerificationTier:
    tier: float
    name: str
    max_wall_s: int
    gpus: int
    purpose: str
    pass_criteria: str


TIERS: list[VerificationTier] = [
    VerificationTier(
        tier=0,
        name="Local CPU & Rule Replay",
        max_wall_s=5,
        gpus=0,
        purpose="Python/Triton AST check, unit tests, and KB historical regression replay.",
        pass_criteria="0 test failures, 0 KB rule conflicts.",
    ),
    VerificationTier(
        tier=0.5,
        name="Formal Proof Gate (Z3 SMT + Lean 4 + PTX Scanner)",
        max_wall_s=10,
        gpus=0,
        purpose="Prove KV/GDN cache safety + multi-rank collective deadlock/.sys-fence/ping-pong/canonical-reduction & megakernel DAG reordering; run static PTX determinism scan & 0-ULP oracles.",
        pass_criteria="12/12 Z3 SMT UNSAT + 4/4 0-ULP/Scanner checks + 14/14 planted bug canaries caught + 11 Lean 4 theorems hashed.",
    ),
    VerificationTier(
        tier=1,
        name="Isolated Mid-State Oracle",
        max_wall_s=45,
        gpus=1,
        purpose="Test candidate fused/megakernel in isolation on target GPU shapes (b1, b16, prefill).",
        pass_criteria="accuracy_ok & graph_eq & replay_self_eq & geomean speedup >= 1.03x.",
    ),
    VerificationTier(
        tier=2,
        name="Tractable Full-Model Screen",
        max_wall_s=300,
        gpus=4,
        purpose="Full-model CUPTI step profile (b1..b16 + prefill) + 120s steady serving + 128-Q GSM8K smoke.",
        pass_criteria="Step wall improved (b1 or b16), 0 graph errors, smoke GSM8K >= 93%.",
    ),
    VerificationTier(
        tier=2.5,
        name="Async TensorLean PTX Proof (arXiv:2612.05654)",
        max_wall_s=120,
        gpus=0,
        purpose="Asynchronous CPU-only Lean 4 + SMT PTX equivalence verification for winning kernels (>=1.03x at Tier 1) prior to production release.",
        pass_criteria="0% serving overhead, 0 GPU overhead, ~40s median CPU proof certificate.",
    ),
    VerificationTier(
        tier=3,
        name="Milestone Official Gate",
        max_wall_s=4200,
        gpus=4,
        purpose="Full 1,319-Q GSM8K quality gate + official 3,600s --fresh AgentX sweep.",
        pass_criteria="Triggered ONLY when Tier-2 clears milestone threshold (>=5% step gain or beats reference).",
    ),
]


def recommend_tier(
    *,
    change_kind: str,
    scope_text: str = "",
    tier0_passed: bool = False,
    tier05_passed: bool = False,
    tier1_speedup: float | None = None,
    tier2_b16_delta_pct: float | None = None,
    beats_reference: bool = False,
) -> dict[str, Any]:
    """Select the cheapest valid verification tier; enforce Tier 0.5 formal proofs on any cache/GDN/specdec change."""
    policy = rule_engine.get_rule("tiered_verification_ladder_policy") or {}
    min_milestone_pct = float(policy.get("tier3_min_b16_improvement_pct", 5.0))
    by_tier = {t.tier: t for t in TIERS}

    if not tier0_passed:
        return {"next_tier": 0, "tier": asdict(by_tier[0]), "reason": "Run <5s CPU + rule replay gate first."}

    if formal_verify.requires_formal_gate(change_kind, scope_text) and not tier05_passed:
        return {
            "next_tier": 0.5,
            "tier": asdict(by_tier[0.5]),
            "reason": (
                "Mandatory Tier 0.5 Formal Proof Gate: change touches KV cache, tiered memory, "
                "GDN/linear-attention recurrent state, or speculative rollback — must clear Z3 SMT "
                "UNSAT proofs & 6/6 corruption canaries before GPU execution."
            ),
        }

    if change_kind in ("kernel", "megakernel", "fusion", "precision") and tier1_speedup is None:
        return {
            "next_tier": 1,
            "tier": asdict(by_tier[1]),
            "reason": "Run 30s isolated Mid-State Oracle first; reject broken/slow kernels before full model load.",
        }

    if tier1_speedup is not None and tier1_speedup < 1.02:
        return {
            "next_tier": -1,
            "tier": None,
            "reason": f"STOP & REVERT at Tier 1: isolated speedup {tier1_speedup:.3f}x < 1.02x (saved hours of GPU time).",
        }

    if tier2_b16_delta_pct is None:
        from arc import collective_verify

        t25 = (
            collective_verify.evaluate_tier25_tensorlean(kernel_name=scope_text or change_kind, tier1_speedup=tier1_speedup)
            if tier1_speedup is not None and tier1_speedup >= 1.03
            else None
        )
        return {
            "next_tier": 2,
            "tier": asdict(by_tier[2]),
            "async_tier25": t25,
            "reason": "Tier 1 passed; run 4-min full-model step profile + 120s screen + 128-Q smoke (async Tier 2.5 TensorLean queued on CPU).",
        }

    if beats_reference or abs(tier2_b16_delta_pct) >= min_milestone_pct:
        if tier2_b16_delta_pct < 0 or beats_reference:
            return {
                "next_tier": 3,
                "tier": asdict(by_tier[3]),
                "reason": (
                    f"MILESTONE REACHED (b16 {tier2_b16_delta_pct:+.1f}%, beats_ref={beats_reference}): "
                    "promote to full 1,319-Q GSM8K + official 3,600s AgentX sweep."
                ),
            }

    return {
        "next_tier": 1,
        "tier": asdict(by_tier[1]),
        "reason": (
            f"Keep iterating at Tier 1/2 (b16 delta {tier2_b16_delta_pct:+.1f}% < milestone {min_milestone_pct:.1f}%): "
            "stack next megakernel win before spending a 60-min official sweep."
        ),
    }


def ladder_summary() -> dict[str, Any]:
    return {
        "tiers": [asdict(t) for t in TIERS],
        "policy": rule_engine.get_rule("tiered_verification_ladder_policy"),
    }
