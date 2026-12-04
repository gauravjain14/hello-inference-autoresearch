"""The kernel loop's settings (arc/kernel_loop.py, docs/kernel_loop.md): spec.kernel_loop."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class KernelLoop(BaseModel):
    """The stack writes, runs, gates and merges kernel tasks by itself. Off by default until it has been proven on a GPU."""
    enabled: bool = False
    max_open: int = Field(2, ge=1, le=8)  # kernel tasks open at once
    agents_per_task: int = Field(3, ge=1, le=8)  # kar agents on one task at once, sharing kar's own board
    max_rounds: int = Field(12, ge=1, le=1000)
    max_tasks_per_gap: int = Field(8, ge=1, le=100)
    no_progress_rounds: int = Field(3, ge=1, le=20)  # attempts in a row without an accepted gain end a gap's tasks
    max_attempts: int = Field(2, ge=1, le=5)  # runs of one task when kar is cut off or fails, and tries at a reference
    min_gain_pct: float = Field(2.0, gt=0, le=50)  # of the site's time, and at least twice the measured noise
    min_lost_s_per_h: float = Field(10.0, ge=0)  # a gap that costs less of each served hour gets no task
    floor_tol: float = Field(0.10, gt=0, le=0.5)  # closed: measured within this of its probed floor
    budget_usd: float | None = Field(None, gt=0)  # GPU money for the loop; None: 30% of the run's budget
    kar_minutes: int = Field(60, ge=1, le=60)
    profile_max_age_h: float = Field(24.0, gt=0)  # an older profile is measured again before it is ranked
    # stage v1's records (the profile phase's folder of D*.json; absolute, or relative to the repository): the first
    # ranking and the site map come from them when they measured this engine (arc/kernel_v1.py, docs/v2_deepseek.md)
    profile_from: str | None = Field(None, max_length=1024)
    # stage v2: the prompt of the engine job's step profile, as long as stage v1's scenario D1 (1 user, 512 tokens), so
    # before and after are the same scenario as the v1 records (infra/launcher/resin_worker.py decode_regime)
    step_prompt_tokens: int = Field(512, ge=16, le=1_000_000)
    # stage v2: the users of the step profile's decode windows, as stage v1's scenarios D1 and D3 (1 and 32 users), so a
    # kernel is judged where the engine runs it with few rows and with many
    step_batches: list[int] = Field(default_factory=lambda: [1, 32], min_length=1, max_length=4)
    # stage v2: prompt reading too, one prompt chunk read at each of these depths (tokens of history), as v1's P
    # scenarios: on agentic traffic (prompts of about 130k tokens) prompt reading sets TTFT and stalls every reply
    step_prefill_depths: list[int] = Field(default_factory=lambda: [122_880], max_length=4)
    # stage v2: decode windows at the served traffic's own shapes, [[users, context tokens], ...] (each request with a
    # history of its own, read before the window): attention and indexer costs at 100k-200k tokens are not those at
    # 512. When set, these replace step_batches and step_prompt_tokens for the decode windows
    step_decode: list[list[int]] = Field(default_factory=list, max_length=6)
    # stage v2: the served traffic's measured time per regime, the regime weights of the ranking: a traffic-shares file
    # of the fixed benchmark (arc/time_accounting.py traffic_shares: decode, mixed and prompt-only time by users and
    # context). None: the v0 point and the prompt chunks (Orchestrator.v2_traffic)
    traffic_from: str | None = Field(None, max_length=1024)
    # stage v2's end-to-end check: once a kernel is kept, these loads of the fixed benchmark (docs/benchmark_fixed.md, in
    # its order) on stock and on the kept engine, same job and mode, back to back; [] turns it off
    benchmark_loads: list[int] = Field(default_factory=lambda: [16], max_length=8)
    # a blind test (the owner, 2026-12-04): the loop's authors must reach a result without seeing a known one. Their clones
    # hold one commit with no history: the base engine with `stock_paths` taken from `stock_commit` (the code before the
    # known result) and every other file matching `deny` (case-insensitive regexes) left out; their KB view leaves out
    # findings whose id contains a `kb_exclude` entry or whose claim matches `deny`. Recorded in the run's ledger as the
    # test's conditions. {"stock_commit", "stock_paths": [...], "deny": [...], "kb_exclude": [...], "reason"}
    blind: dict | None = None

    @field_validator("blind")
    @classmethod
    def _blind(cls, v: dict | None) -> dict | None:
        if v is None:
            return v
        if not v.get("stock_commit") or not v.get("deny") or not v.get("reason"):
            raise ValueError("kernel_loop.blind needs stock_commit, deny (regexes) and reason")
        import re
        for rx in v["deny"]:  # used by git grep -E (POSIX) and Python re alike: the common subset only
            re.compile(rx)
            if "(?" in rx or "\\b" in rx or "\\d" in rx or "\\w" in rx:
                raise ValueError(f"kernel_loop.blind.deny {rx!r}: use POSIX extended syntax ([0-9], [ _-], (a|b)), no (?...) or \\b")
        return v

    @field_validator("step_decode")
    @classmethod
    def _shapes(cls, v: list[list[int]]) -> list[list[int]]:
        for x in v:
            if len(x) != 2 or not 1 <= x[0] <= 64 or not 16 <= x[1] <= 1_000_000:
                raise ValueError(f"step_decode entry {x}: [users 1-64, context tokens 16-1,000,000]")
        return v


class OverheadLoop(BaseModel):
    """Stage v3 (docs/v3_overheads.md): overhead sites from the profile phase's records proposed as levers to the lanes
    that change the host path and the step's structure. Off by default until it has been proven on a GPU."""
    enabled: bool = False
    min_lost_s_per_h: float = Field(10.0, ge=0)  # a site that costs less of each served hour is recorded, not proposed
    max_sites: int = Field(6, ge=1, le=50)  # proposals per turn, largest first
    # the site gate's profile job (infra/launcher/job.py job_profile): the model's own params (job, context, max_batch,
    # setting, steps, limit_s, timeout_s, loads); the loop adds tag, only, shapes, variants, host_sampling and resin_src
    profile_job: dict | None = None
    # another run's id whose profile records (runs/<id>/profile/<tag>/) are read beside this run's own: a v3 run after
    # the v1 run (KernelLoop.profile_from is a folder of one job's records; this is a run)
    profile_run: str | None = Field(None, max_length=128, pattern=r"^[A-Za-z0-9][\w.\-]*$")
    # the run whose ledger holds the fixed benchmark's traffic shares (stream accounting, kind traffic_shares: the
    # benchmark lane writes them from the time accounting of its load), read when this run has none of its own
    traffic_run: str | None = Field(None, max_length=128, pattern=r"^[A-Za-z0-9][\w.\-]*$")
    # a traffic regime with at least this share of the benchmark's time and no measured scenario near it is measured
    # (the profile job at its shape) before sites are ranked
    cover_min_share: float = Field(0.02, ge=0, le=1)
