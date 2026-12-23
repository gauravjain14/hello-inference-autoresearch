"""Configurable agent roster for Arc: orchestrator model + allowed subagent model types & caps.

Allows any operator or run to declare in one JSON file:
  - `orchestrator`: which backend/model powers the Chief Architect & Researcher (e.g. Claude Opus 5.6)
  - `reviewer`: optional reviewer backend/model (defaults to `orchestrator`)
  - `max_total_agents`: global cap on concurrent coding subagents per round
  - `subagents`: one or more allowed worker model types, each with its own `max_count` cap

When multiple subagent types are listed, the orchestrator is free to choose the mix/ratio across
allowed types (via `subagent` on its proposals), while `assign_subagents()` strictly enforces both
each type's `max_count` and the global `max_total_agents` limit. When only one subagent type is
listed (e.g. DeepSeek-V4.1-Flash-1214), every coding lane uses that type strictly.

Discovery order (`load_roster(rid)`):
  1. `ARC_ROSTER_CONFIG` environment variable (path to JSON file)
  2. `runs/<rid>/agent_roster.json` (per-run hot-reloadable override)
  3. `spec.lanes.roster_config` in `runs/<rid>/spec.json`
  4. `state/agent_roster.json` (workstation default)
  5. None -> legacy `ARC_ORCHESTRATOR_BACKEND` / `ARC_AGENT_BACKEND` / `ARC_AGENT_MIX` env vars
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from arc.gpu_lease import ROOT

_BACKEND_ALIASES: dict[str, str] = {
    "claude": "claude",
    "anthropic": "claude",
    "opus": "claude",
    "sonnet": "claude",
    "dsh": "dsh",
    "deepseek": "dsh",
    "deepseek-harness": "dsh",
    "ds": "dsh",
    "ds41f": "dsh",
    "agy": "agy",
    "neon": "agy",
    "antigravity": "agy",
    "gemini": "agy",
    "codex": "codex",
    "astra": "codex",
    "gpt": "codex",
    "openai": "codex",
}
VALID_BACKENDS = frozenset({"claude", "dsh", "agy", "codex"})


def normalize_backend(name: str) -> str:
    raw = str(name or "").strip().lower()
    norm = _BACKEND_ALIASES.get(raw, raw)
    if norm not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {name!r}; expected one of {sorted(VALID_BACKENDS)}")
    return norm


class OrchestratorConfig(BaseModel):
    backend: str = Field(..., description="CLI backend: claude | agy | dsh | codex")
    model: str | None = Field(None, description="Model ID passed to the CLI (e.g. claude-opus-5-6)")
    effort: str | None = Field(None, description="Reasoning/effort level (e.g. high, xhigh, max)")
    provider: str | None = Field(None, description="Provider hint for dsh (openrouter | deepseek)")
    base_url: str | None = Field(None, description="Optional OpenAI-compatible base URL override for dsh")
    api_key_env: str | None = Field(None, description="Optional env var name holding API key for dsh")

    @field_validator("backend")
    @classmethod
    def _val_backend(cls, v: str) -> str:
        return normalize_backend(v)


class SubagentConfig(BaseModel):
    id: str = Field(..., min_length=1, max_length=80, description="Unique roster ID for this subagent type")
    backend: str = Field(..., description="CLI backend: dsh | claude | agy | codex")
    model: str | None = Field(None, description="Model slug (e.g. deepseek/deepseek-v4.1-flash-1214)")
    effort: str | None = Field(None, description="Reasoning/effort level (high | xhigh | max)")
    reasoning: str | None = Field(None, description="Alias for effort (used by dsh)")
    provider: str | None = Field(None, description="Provider hint for dsh (openrouter | deepseek)")
    base_url: str | None = Field(None, description="Optional OpenAI-compatible base URL override for dsh")
    api_key_env: str | None = Field(None, description="Optional env var name holding API key for dsh")
    max_count: int = Field(1, ge=1, le=32, description="Maximum concurrent lanes of this model type")
    preferred_lanes: list[str] = Field(default_factory=list, description="Optional lanes this model type prefers")
    notes: str | None = Field(None, description="Optional human/orchestrator description of strengths")

    @field_validator("backend")
    @classmethod
    def _val_backend(cls, v: str) -> str:
        return normalize_backend(v)

    @property
    def effective_effort(self) -> str | None:
        return (self.reasoning or self.effort or "").strip() or None


class AgentRosterConfig(BaseModel):
    orchestrator: OrchestratorConfig
    reviewer: OrchestratorConfig | None = None
    max_total_agents: int = Field(3, ge=1, le=32)
    subagents: list[SubagentConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_roster(self) -> "AgentRosterConfig":
        seen: set[str] = set()
        for s in self.subagents:
            key = s.id.strip().lower()
            if key in seen:
                raise ValueError(f"Duplicate subagent id in roster: {s.id!r}")
            seen.add(key)
        return self

    def effective_reviewer(self) -> OrchestratorConfig:
        return self.reviewer or self.orchestrator

    def effective_max_agents(self) -> int:
        cap_sum = sum(int(s.max_count) for s in self.subagents)
        return max(1, min(int(self.max_total_agents), cap_sum))

    def by_id(self) -> dict[str, SubagentConfig]:
        return {s.id.strip().lower(): s for s in self.subagents}

    def match_subagent(self, hint: str | None) -> SubagentConfig | None:
        """Resolve an orchestrator's requested subagent hint by id, model slug, or unique backend."""
        if not hint:
            return None
        q = str(hint).strip().lower()
        if not q:
            return None
        for s in self.subagents:
            if s.id.strip().lower() == q:
                return s
        for s in self.subagents:
            if s.model and s.model.strip().lower() == q:
                return s
        norm = _BACKEND_ALIASES.get(q)
        if norm:
            matches = [s for s in self.subagents if s.backend == norm]
            if len(matches) == 1:
                return matches[0]
        return None

    def summary_dict(self) -> dict[str, Any]:
        rev = self.effective_reviewer()
        return {
            "orchestrator": {
                "backend": self.orchestrator.backend,
                "model": self.orchestrator.model,
                "effort": self.orchestrator.effort,
            },
            "reviewer": {
                "backend": rev.backend,
                "model": rev.model,
                "effort": rev.effort,
            },
            "max_total_agents": self.max_total_agents,
            "effective_max_agents": self.effective_max_agents(),
            "subagents": [
                {
                    "id": s.id,
                    "backend": s.backend,
                    "model": s.model,
                    "effort": s.effective_effort,
                    "max_count": s.max_count,
                    "preferred_lanes": list(s.preferred_lanes),
                }
                for s in self.subagents
            ],
        }


def resolve_roster_path(rid: str | None = None, *, root: Path = ROOT) -> Path | None:
    """Locate the active agent roster JSON file for `rid`, or None if unconfigured."""
    env_p = os.environ.get("ARC_ROSTER_CONFIG", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if not p.is_absolute():
            p = root / p
        return p if p.is_file() else None

    if rid:
        run_p = root / "runs" / rid / "agent_roster.json"
        if run_p.is_file():
            return run_p
        spec_p = root / "runs" / rid / "spec.json"
        if spec_p.is_file():
            try:
                sp = json.loads(spec_p.read_text(encoding="utf-8"))
                cfg_ref = ((sp.get("lanes") or {}).get("roster_config") or "").strip()
                if cfg_ref:
                    p = Path(cfg_ref).expanduser()
                    if not p.is_absolute():
                        p = root / p
                    if p.is_file():
                        return p
            except (OSError, ValueError):
                pass

    global_p = root / "state" / "agent_roster.json"
    if global_p.is_file():
        return global_p
    return None


def load_roster(rid: str | None = None, *, root: Path = ROOT) -> AgentRosterConfig | None:
    """Load and validate the active AgentRosterConfig for `rid`, or return None if not configured."""
    p = resolve_roster_path(rid, root=root)
    if p is None:
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return AgentRosterConfig.model_validate(raw)


def format_roster_for_prompt(roster: AgentRosterConfig) -> str:
    """Render the allowed subagent roster for the Chief Architect / orchestrator prompt."""
    eff_max = roster.effective_max_agents()
    lines = [
        f"ALLOWED SUBAGENT ROSTER (max_total_agents={eff_max}):",
    ]
    for s in roster.subagents:
        pref = f", preferred_lanes={','.join(s.preferred_lanes)}" if s.preferred_lanes else ""
        eff = f", effort={s.effective_effort}" if s.effective_effort else ""
        note = f" — {s.notes}" if s.notes else ""
        lines.append(
            f"  - id=`{s.id}` | backend={s.backend} | model={s.model or 'default'}{eff} | max_count={s.max_count}{pref}{note}"
        )
    if len(roster.subagents) == 1:
        only = roster.subagents[0]
        lines.append(
            f"STRICT POLICY: Only `{only.id}` is permitted for subagent lanes. "
            f"Set `\"subagent\": \"{only.id}\"` on each proposal (up to {eff_max} concurrent lanes)."
        )
    else:
        lines.append(
            f"FLEXIBLE RATIO POLICY: You may freely choose the ratio across the allowed subagent IDs above by setting "
            f"`\"subagent\": \"<id>\"` on each proposal, subject to each type's `max_count` and total <= {eff_max}."
        )
    return "\n".join(lines)


def assign_subagents(
    roster: AgentRosterConfig,
    proposed: list[tuple[str, dict[str, Any]]],
) -> tuple[list[tuple[str, dict[str, Any], SubagentConfig]], list[str]]:
    """Enforce roster caps & assign each staffed lane to an allowed SubagentConfig.

    Returns (assigned_triples, audit_notes). Any lanes exceeding `effective_max_agents()` are trimmed,
    orchestrator-requested `subagent` hints are honored within each type's `max_count`, and remaining
    slots are filled respecting `preferred_lanes` and remaining per-type capacity.
    """
    notes: list[str] = []
    cap_total = roster.effective_max_agents()
    capped = list(proposed[:cap_total])
    if len(proposed) > cap_total:
        notes.append(f"trimmed {len(proposed)} proposed lanes to roster max_total_agents={cap_total}")

    used: dict[str, int] = {s.id: 0 for s in roster.subagents}
    chosen: list[SubagentConfig | None] = [None] * len(capped)

    # Pass 1: Honor valid orchestrator-requested subagent hints within per-type max_count
    for i, (name, pk) in enumerate(capped):
        req = pk.get("subagent") or pk.get("agent_type") or pk.get("backend_id")
        if not req:
            continue
        spec = roster.match_subagent(str(req))
        if spec is None:
            notes.append(f"{name}: requested disallowed subagent {req!r}; reassigning from allowed roster")
            continue
        if used[spec.id] < spec.max_count:
            chosen[i] = spec
            used[spec.id] += 1
        else:
            notes.append(f"{name}: requested {spec.id!r} already at max_count={spec.max_count}; reassigning")

    # Pass 2: Assign remaining slots honoring preferred_lanes, then balanced remaining capacity
    for i, (name, pk) in enumerate(capped):
        if chosen[i] is not None:
            continue
        lane = str(pk.get("lane") or "").strip().lower()
        avail = [s for s in roster.subagents if used[s.id] < s.max_count]
        if not avail:
            break
        pref = [s for s in avail if lane and lane in [x.strip().lower() for x in s.preferred_lanes]]
        pool = pref or avail
        # Pick the eligible type with the fewest assigned so far (preserving roster order on ties)
        pick = min(pool, key=lambda s: (used[s.id], -s.max_count))
        chosen[i] = pick
        used[pick.id] += 1

    out: list[tuple[str, dict[str, Any], SubagentConfig]] = []
    for (name, pk), spec in zip(capped, chosen):
        if spec is not None:
            out.append((name, pk, spec))
    return out, notes
