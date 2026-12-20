"""Speculative verification by rejection sampling, for every drafter.

Exact match (DeviceAcceptance.from_samples) keeps draft j only where it equals the target's own sample at j. Resin
draws both from one shared uniform per position (inverse CDF in vocabulary order), so at temperature > 0 a draft is
kept with probability sum_x |I_p(x) n I_q(x)| (I a token's CDF interval), below rejection sampling's sum_x min(p, q):
on Inkling-2-Mini's DSpark drafter at temperature 1, 2.31 against 2.63 tokens per verify block on the same requests
(docs/inkling_acceptance.md, runs/bench-1203/accept-ours-1203-222452.json).

Rejection sampling (Leviathan et al., 2023, "Fast Inference from Transformers via Speculative Decoding"): draft x_j,
drawn from q_j, is kept with probability min(1, p_j(x_j) / q_j(x_j)); at the first rejection the token is drawn from
normalize(max(0, p_j - q_j)); when every draft is kept the bonus is the target's own sample after the block. The
tokens emitted are distributed exactly as the target's, whatever the drafter.

Which rows use it: stochastic rows (temperature > 0) without a top-k or top-p filter. Greedy rows keep exact match,
which is already lossless and identical to before; filtered rows keep exact match too (their q would have to be the
sampler's filtered distribution, kept for a later change). Every random number is request-local and batch-invariant,
like the sampler's: Philox at the request's seed, at the column's sampling offset plus ACCEPT_STREAM (the test) or
RESIDUAL_STREAM (the replacement draw); the sampler itself uses only the offset (one draw per position), and a
position's offsets are consumed at most once in what is emitted.

On only with RESIN_SPEC_VERIFY=rejection (read at capture and at each eager step): a named setting turns it on after
its own quality gate.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from resin.backend.cuda.completion import DeviceAcceptance
    from resin.backend.cuda.sampling import SamplingTensors

RULE_ENV = "RESIN_SPEC_VERIFY"
TRITON_ENV = "RESIN_SPEC_VERIFY_TRITON"
REJECTION = "rejection"
ACCEPT_STREAM = 1  # offsets within a position's SAMPLING_OFFSET_STRIDE that the sampler never draws
RESIDUAL_STREAM = 2


def rule() -> str:
    """The verification rule this process runs: "rejection" or "exact" (the default)."""
    value = os.environ.get(RULE_ENV, "").strip().lower()
    if value in ("", "exact"):
        return "exact"
    if value != REJECTION:
        raise ValueError(f"{RULE_ENV} must be unset, 'exact' or '{REJECTION}', not {value!r}")
    return REJECTION


def triton_enabled() -> bool:
    """Whether CUDA ``decide`` uses the streaming Triton kernels (RESIN_SPEC_VERIFY_TRITON=1, default off)."""
    raw = os.environ.get(TRITON_ENV, "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{TRITON_ENV} must be '0' or '1', not {raw!r}")
    return raw == "1"


def decide_reference(
    drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    rejection_rows: torch.Tensor,
    u_accept: torch.Tensor,
    u_residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for ``decide`` (exact FP32 softmax + FP64 residual CDF)."""
    rows, width = drafts.shape
    if targets.shape != (rows, width + 1) or draft_logits.shape[:2] != (rows, width):
        raise ValueError("verification needs [rows, G] drafts, [rows, G, V] draft logits and [rows, G + 1] targets")
    vocab = draft_logits.shape[-1]
    exact = drafts == targets[:, :width]
    scale = temperatures.float().clamp_min(1e-6)[:, None, None]
    p = torch.softmax(target_logits[:, :width, :vocab].float() / scale, dim=-1)
    q = torch.softmax(draft_logits.float() / scale, dim=-1)
    index = drafts.long()[..., None]
    p_x = p.gather(-1, index).squeeze(-1)
    q_x = q.gather(-1, index).squeeze(-1)
    kept = torch.where(rejection_rows[:, None], u_accept.to(p_x.dtype) * q_x <= p_x, exact)
    accepted = kept.int().cumprod(1).sum(1).long()
    # the first rejected column (clamped: rows that kept every draft take the target's bonus below)
    first = accepted.clamp(max=max(width - 1, 0))
    pick = first[:, None, None].expand(rows, 1, vocab)
    residual = (p.gather(1, pick) - q.gather(1, pick)).squeeze(1).clamp_min(0).double()
    cdf = residual.cumsum(-1)
    total = cdf[:, -1:]
    draw = u_residual.gather(1, first[:, None]).double() * total
    replacement = torch.searchsorted(cdf, draw).clamp(max=vocab - 1).squeeze(1)
    # a rejected row's residual is never empty (p(x) < q(x) leaves mass elsewhere); guard the arithmetic anyway
    replacement = torch.where(total.squeeze(1) > 0, replacement, targets.gather(1, first[:, None]).squeeze(1))
    after = targets.gather(1, accepted[:, None]).squeeze(1)  # exact match's token, and every row's full-block bonus
    bonus = torch.where(rejection_rows & (accepted < width), replacement, after)
    return accepted, bonus


def decide(
    drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    rejection_rows: torch.Tensor,
    u_accept: torch.Tensor,
    u_residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(accepted drafts per row, the token after them) for one verify block.

    drafts [R, G] and targets [R, G + 1] are token ids (the targets the target's own samples); draft_logits [R, G, V]
    the logits each draft was sampled from, target_logits [R, G + 1, V] (or wider in V: the first V columns are used,
    both unpadded); temperatures [R]; rejection_rows [R] bool, the rows verified by rejection sampling (the others by
    exact match); u_accept [R, G] and u_residual [R, G] uniforms in (0, 1). No host synchronization."""
    rows, width = drafts.shape
    if targets.shape != (rows, width + 1) or draft_logits.shape[:2] != (rows, width):
        raise ValueError("verification needs [rows, G] drafts, [rows, G, V] draft logits and [rows, G + 1] targets")
    if draft_logits.is_cuda and target_logits.is_cuda and triton_enabled():
        from resin.backend.cuda.verification_triton import decide_triton

        return decide_triton(
            drafts,
            draft_logits,
            targets,
            target_logits,
            temperatures,
            rejection_rows,
            u_accept,
            u_residual,
        )
    return decide_reference(
        drafts,
        draft_logits,
        targets,
        target_logits,
        temperatures,
        rejection_rows,
        u_accept,
        u_residual,
    )


def philox_uniforms(seeds: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """The sampler's own request-local uniform at each (seed, offset), float64 (logits_sampling.request_uniforms)."""
    from resin.backend.cuda.logits_sampling import request_uniforms

    return request_uniforms(seeds, offsets)


def rejection_rows(tensors: SamplingTensors, vocab: int) -> torch.Tensor:
    """Stochastic rows at temperature > 0 with no top-k or top-p filter."""
    return (
        tensors.stochastic_mask
        & (tensors.temperatures > 0)
        & (tensors.top_ks >= vocab)
        & (tensors.top_ps >= 1.0)
    )


def verify(
    drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    positions: torch.Tensor,
    tensors: SamplingTensors,
    *,
    uniforms=philox_uniforms,
) -> DeviceAcceptance:
    """The verify block's DeviceAcceptance by rejection sampling where it applies (see the module docstring).
    `tensors` holds the rows' sampling policy with the block's first column's offsets."""
    from resin.backend.cuda.completion import DeviceAcceptance
    from resin.backend.sampling import SAMPLING_OFFSET_STRIDE

    rows, width = drafts.shape
    target_logits = target_logits.reshape(rows, width + 1, target_logits.shape[-1])
    columns = tensors.offsets[:, None] + SAMPLING_OFFSET_STRIDE * torch.arange(width, device=drafts.device)[None, :]
    seeds = tensors.seeds[:, None].expand_as(columns)
    accepted, bonus = decide(
        drafts,
        draft_logits,
        targets,
        target_logits,
        tensors.temperatures,
        rejection_rows(tensors, draft_logits.shape[-1]),
        uniforms(seeds, columns + ACCEPT_STREAM),
        uniforms(seeds, columns + RESIDUAL_STREAM),
    )
    return DeviceAcceptance.from_decision(drafts, targets, accepted, bonus, positions)


__all__ = [
    "RULE_ENV",
    "TRITON_ENV",
    "REJECTION",
    "decide",
    "decide_reference",
    "philox_uniforms",
    "rejection_rows",
    "rule",
    "triton_enabled",
    "verify",
]
