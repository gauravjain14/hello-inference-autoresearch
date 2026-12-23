"""Spend caps: what the run's agents spend, per agent and per run, and the owner's alerts as a cap comes near
(docs/launcher.md, the model-API proxy; GET /v1/runs/{id}/alerts).

Model-API spend is metered by the proxy (arc/model_proxy.py) from the `usage` of every response it forwards, priced
here, and kept in runs/<rid>/proxy/spend.jsonl (outside every sandbox), so a restarted orchestrator resumes the totals.
An agent's own report of its cost is never the cap's input: an agent stopped at its time limit reports nothing.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from arc import canonical
from arc.ledger import ROOT

# USD per million tokens: (input, output, cache read), by model id prefix (claude-api reference, prices of 2026-11-03).
# Cache writes cost 1.25x input (5-minute TTL) or 2x input (1-hour TTL); fast mode doubles every rate.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20), "claude-mythos-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25), "claude-mythos-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.00), "claude-mythos-5": (10.0, 50.0, 1.00),
    "claude-opus-5-6": (5.0, 25.0, 0.50), "claude-opus-5-5": (4.0, 20.0, 0.20), "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50), "claude-opus-4-7": (5.0, 25.0, 0.50), "claude-opus-4-6": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10), "claude-sonnet-5": (2.0, 10.0, 0.20), "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-5-5": (0.50, 2.50, 0.05),  # the long-prompt rate (over 100K tokens), so it is never under-counted
    "claude-haiku-4-5": (1.0, 5.0, 0.10),
}
APPROACH = 0.8  # the "approaching" alert fires at 80% of a cap, "reached" at 100%


def prices() -> dict[str, tuple[float, float, float]]:
    """The price table: the operator's state/operator.json "model_prices" ({prefix: [in, out, cache_read]}) over the
    defaults."""
    out = dict(PRICES)
    try:
        op = json.loads(canonical.state("operator.json", ROOT).read_text()).get("model_prices") or {}
        out.update({str(k): tuple(float(x) for x in v) for k, v in op.items() if isinstance(v, list) and len(v) == 3})
    except (OSError, ValueError, TypeError):
        pass
    return out


def price(model: str | None, table: dict | None = None) -> tuple[float, float, float]:
    """The rates for a model id (longest matching prefix); an unknown model is charged the highest rate of each kind."""
    table = table or prices()
    m = (model or "").lower()
    for k in sorted(table, key=len, reverse=True):
        if m.startswith(k):
            return table[k]
    return tuple(max(v[i] for v in table.values()) for i in range(3))  # type: ignore[return-value]


def _count(v) -> int:
    return max(0, int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def usd(model: str | None, usage: dict, speed: str | None = None, table: dict | None = None) -> float:
    """The cost of one response's usage block."""
    pin, pout, pread = price(model, table)
    n = {k: _count(usage.get(k)) for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                           "cache_read_input_tokens")}
    split = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
    hour = min(n["cache_creation_input_tokens"], _count(split.get("ephemeral_1h_input_tokens")))
    five = n["cache_creation_input_tokens"] - hour
    cost = (n["input_tokens"] * pin + five * pin * 1.25 + hour * pin * 2 + n["cache_read_input_tokens"] * pread
            + n["output_tokens"] * pout) / 1e6
    return cost * (2 if (speed or usage.get("speed")) == "fast" else 1)


class ApiMeter:
    """Model-API spend per agent for one run. Before forwarding a request the proxy reserves an upper bound of its
    cost (reserve); a request whose reservation does not fit under the agent's or the run's cap, with what is spent
    and what other requests in flight hold, is refused. When the response ends the reservation is settled: to the
    true cost when its usage is known, else to the reservation itself."""

    def __init__(self, log: Path, agent_cap: float, run_cap: float):
        self.log, self.agent_cap, self.run_cap = log, float(agent_cap), float(run_cap)
        self._lock = threading.Lock()
        self.by_agent: dict[str, float] = {}
        self.held: dict[str, float] = {}
        self.refused: set[str] = set()  # scopes ("agent:<name>:api", "run:api") a request was refused at
        log.parent.mkdir(parents=True, exist_ok=True)
        if log.exists():
            for ln in log.read_text(errors="replace").splitlines():
                try:
                    r = json.loads(ln)
                    self.by_agent[r["agent"]] = self.by_agent.get(r["agent"], 0.0) + float(r["usd"])
                except (ValueError, KeyError, TypeError):
                    continue

    def spent(self, agent: str | None = None) -> float:
        with self._lock:
            return self.by_agent.get(agent, 0.0) if agent else sum(self.by_agent.values())

    def cap_for(self, agent: str) -> float:
        """Per-agent model-API cap: full from-scratch model port and specdec/MTP bring-up lanes need higher headroom."""
        if agent.startswith(("port-", "specdec-")):
            return max(self.agent_cap * 2.5, 65.0)
        return self.agent_cap

    def run_cap_for(self, agent: str | None = None) -> float:
        has_port = (bool(agent) and agent.startswith("port-")) or any(
            k.startswith("port-") for k in self.by_agent
        )
        if has_port:
            return max(self.run_cap, self.run_cap + self.cap_for("port-"))
        return self.run_cap

    def reserve(self, agent: str, amount: float) -> str | None:
        """Hold `amount` for one request; returns why it is refused instead, holding nothing."""
        with self._lock:
            spent, held = self.by_agent.get(agent, 0.0), self.held.get(agent, 0.0)
            run = sum(self.by_agent.values()) + sum(self.held.values())
            acap = self.cap_for(agent)
            rcap = self.run_cap_for(agent)
            if spent + held + amount > acap:
                self.refused.add(f"agent:{agent}:api")
                return (f"budget_exhausted: {agent} has spent ${spent:.2f} and holds ${held:.2f} for requests in "
                        f"flight, of its ${acap:.2f} model-API budget; this request may cost up to "
                        f"${amount:.2f}")
            if run + amount > rcap:
                self.refused.add("run:api")
                return (f"budget_exhausted: the run's agents have spent or hold ${run:.2f} of the "
                        f"${rcap:.2f} model-API budget; this request may cost up to ${amount:.2f}")
            self.held[agent] = held + amount
            return None

    def settle(self, agent: str, held: float, model: str | None, usage: dict | None, basis: str) -> float:
        """Release a reservation and charge the request: its usage priced, or (usage None) the reservation."""
        cost = held if usage is None else usd(model, usage)
        rec = {"t": time.time(), "agent": agent, "model": model, "usd": round(cost, 6), "reserved": round(held, 6),
               "basis": basis, "estimated": usage is None,
               "usage": {k: v for k, v in (usage or {}).items() if isinstance(v, (int, float))}}
        with self._lock:
            self.held[agent] = max(0.0, self.held.get(agent, 0.0) - held)
            self.by_agent[agent] = self.by_agent.get(agent, 0.0) + cost
            with open(self.log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return cost


def alerts_due(scopes: list[tuple[str, float, float]], recorded: set[tuple[str, str]],
               refused: set[str] | frozenset = frozenset()) -> list[dict]:
    """The alerts to raise now: each scope (for example "agent:<name>:api", "run:api", "run:budget") at 80%
    ("approaching") and at 100% ("reached") of its cap, each once. A scope where a request was refused for its cap
    has reached it, whatever it has spent (a reservation is refused before the spend gets there)."""
    out = []
    for scope, spent, cap in scopes:
        if cap <= 0:
            continue
        for level, frac in (("approaching", APPROACH), ("reached", 1.0)):
            hit = spent >= cap * frac or scope in refused
            if hit and (scope, level) not in recorded:
                why = ("the cap is reached" if spent >= cap else "a request was refused at the cap") \
                    if level == "reached" else "approaching the cap"
                out.append({"level": level, "scope": scope, "spent_usd": round(spent, 4), "cap_usd": round(cap, 4),
                            "summary": f"{scope}: ${spent:.2f} of ${cap:.2f} spent ({spent / cap:.0%}), {why}"})
    return out
