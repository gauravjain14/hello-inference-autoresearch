"""The decision step's settings (arc/decide.py, docs/decide.md): spec.decide."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Decide(BaseModel):
    """The run decides what to try and what to skip, from predictions. Off by default until it has been proven on a GPU."""
    enabled: bool = False
    k: int = Field(3, ge=1, le=10)  # changes tried per round
    budget_usd: float = Field(100.0, gt=0)  # GPU money one round's choices may cost
    layout_tries: int = Field(0, ge=0, le=12)  # GPU layouts the run may really try (0: predicted and written down only)
    layout_budget_usd: float = Field(200.0, gt=0)
