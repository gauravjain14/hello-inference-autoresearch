"""Replica autoscaling for a launch endpoint (the lead, 2026-12-04 07:5x): the next thing a provider needs.

Replicas. An endpoint has `min_replicas` and `max_replicas` (min 1 today). Replica 0 is the stable app itself
(arc-<model>, on the launch warden's standing reservation); replica i >= 1 is its own app, arc-<model>-r<i>, the same
release deployed warm, reached over HTTPS with an internal key (as a canary's door is). Separate apps, not more
containers of the stable app: Modal's load balancer would pick the container, and the gateway could neither count a
container's requests in flight nor keep a conversation on the replica that holds its prefix.

Routing (gateway.Gateway, `pick`). The stable app's door is the router: for each request it picks among replica 0 (its
own engine) and the replicas in the pool (the price Dict's "replicas:<stable app>", read every POOL_READ_S) by least
requests in flight, with prefix-cache affinity: a request's conversation key (the request's `prompt_cache_key`, else
`user`, else the X-Session-Id header, else a hash of its first two messages) names a preferred replica by rendezvous
hashing, kept while that replica's in-flight count is within `slack` of the least loaded one (bounded-load affinity:
a hot conversation never piles onto one replica). The meter records the replica that answered. A replica being
drained is in the pool with "draining": it takes no new request, and its requests in flight finish.

Capacity (`capacity`). The scale signal is requests in flight per replica against the release's measured capacity:
the largest load (users) of its fixed-benchmark sweep whose TTFT p90 stays under the target the operator sets (the
sweep's loads are closed-loop: one user is one request in flight). A target no measured load meets gives capacity 1
and says so; capacity is never extrapolated past the sweep's largest load.

The policy (`Policy`, `Scaler.decide`), evaluated every `poll_s` on the router's in-flight counts:
  - up: when the in-flight requests per serving replica stay above `high` x capacity for `up_after_s`;
  - down: when the in-flight requests would fit in one replica fewer at or below `low` x capacity for `down_after_s`;
  - hysteresis: `high` (0.85) > `low` (0.5), so a load between them changes nothing; a change also needs its condition
    to hold for the whole `*_after_s`, and resets when it breaks;
  - cooldown: no change for `cooldown_s` after any change (a cold start is minutes; the new replica must be counted
    before the next decision);
  - always within [min_replicas, max_replicas].

Scaling up (launch.scale_up): a launch-class GPU lease for the new replica, had within `lease_wait_s`, else the
scale-up is refused and recorded (never over the 8-GPU cap: the lease is the cap); the lease is handed to a keeper
(arc.remote_end.keep), so it is held until Modal shows the replica's app ended even if the autoscaler dies; the
replica is deployed warm, checked (liveness, auth, readiness, the engine's read-back, a smoke), and only then joins
the pool. Its cold start (deploy start to its first answered /health) is measured and recorded (scale_up), and shown
on the endpoint's /v1/release and in the line's records.

Scaling down (launch.scale_down): the replica is marked draining in the pool (the router sends it nothing new after
its next read), its requests in flight are waited for (the router's count, up to `drain_s`), then its app is stopped
and its keeper releases the lease once Modal lists no container. Replica 0 (the stable app) is never scaled down.

Tests replay a load trace (in-flight requests per minute) through the scaler, with cold starts, leases that can be
refused and drains, before any GPU: arc/tests/test_autoscale.py.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

POOL_READ_S = 15.0  # how often the router reads the pool (a replica draining is seen within this)


# ---- capacity -----------------------------------------------------------------------------------------------------
def capacity(loads: list[dict], target_ttft_p90_s: float) -> dict:
    """The release's capacity per replica from its sweep: the largest load whose TTFT p90 is at or under the target.
    `loads`: the setting's valid fixed-benchmark points ({conc, p90_ttft, ...}, p90_ttft in seconds)."""
    ok = sorted(int(p["conc"]) for p in loads if p.get("p90_ttft") is not None and float(p["p90_ttft"]) <= target_ttft_p90_s)
    measured = sorted(int(p["conc"]) for p in loads)
    if not ok:
        return {"users": 1, "why": f"no measured load meets TTFT p90 <= {target_ttft_p90_s:g} s (loads {measured}): "
                                   "capacity 1 until one does", "met": False}
    return {"users": ok[-1], "met": True,
            "why": f"the largest measured load with TTFT p90 <= {target_ttft_p90_s:g} s is {ok[-1]} users "
                   f"(loads measured: {measured})"}


# ---- the policy ---------------------------------------------------------------------------------------------------
@dataclass
class Policy:
    min_replicas: int = 1
    max_replicas: int = 1
    capacity: int = 16              # requests in flight one replica serves within the TTFT target
    high: float = 0.85              # scale up above this share of capacity per replica ...
    low: float = 0.50               # ... down when one replica fewer would stay at or under this share
    up_after_s: float = 120.0
    down_after_s: float = 900.0
    cooldown_s: float = 600.0
    lease_wait_s: float = 120.0
    drain_s: float = 900.0

    def __post_init__(self):
        if not (0 < self.low < self.high <= 1.5):
            raise ValueError("needs 0 < low < high")
        if not (1 <= self.min_replicas <= self.max_replicas):
            raise ValueError("needs 1 <= min_replicas <= max_replicas")
        if self.capacity < 1:
            raise ValueError("capacity is at least 1")


@dataclass
class Scaler:
    policy: Policy
    since_up: float | None = None
    since_down: float | None = None
    last_change: float = -math.inf
    log: list = field(default_factory=list)

    def decide(self, now: float, serving: int, inflight: float, pending: int = 0) -> dict:
        """The action now: {"action": "up" | "down" | "hold", "why"}. `serving`: replicas taking requests (pending
        cold starts are counted as serving for the decision, so a cold start is not ordered twice); `inflight`: the
        requests in flight over all of them."""
        p = self.policy
        n = serving + pending
        per = inflight / max(1, serving)
        up_cond = per > p.high * p.capacity and n < p.max_replicas
        down_cond = n > p.min_replicas and pending == 0 and inflight <= p.low * p.capacity * (n - 1)
        self.since_up = (self.since_up if self.since_up is not None else now) if up_cond else None
        self.since_down = (self.since_down if self.since_down is not None else now) if down_cond else None
        cool = now - self.last_change < p.cooldown_s
        if up_cond and not cool and now - self.since_up >= p.up_after_s:
            return self._act(now, "up", f"{per:.1f} in flight per replica > {p.high:g} x {p.capacity} for "
                                        f"{now - self.since_up:.0f} s")
        if down_cond and not cool and now - self.since_down >= p.down_after_s:
            return self._act(now, "down", f"{inflight:.1f} in flight fits {n - 1} replica(s) at <= {p.low:g} x "
                                          f"{p.capacity} for {now - self.since_down:.0f} s")
        why = ("cooling down" if cool and (up_cond or down_cond) else
               "at max_replicas" if per > p.high * p.capacity and n >= p.max_replicas else
               "waiting for the condition to hold" if (up_cond or down_cond) else "within the band")
        return {"action": "hold", "why": why}

    def _act(self, now: float, action: str, why: str) -> dict:
        self.last_change, self.since_up, self.since_down = now, None, None
        self.log.append((now, action))
        return {"action": action, "why": why}

    def refused(self, now: float) -> None:
        """A scale-up whose lease was refused: the cooldown starts again, so it is not retried every poll."""
        self.last_change = now


# ---- routing ------------------------------------------------------------------------------------------------------
def conversation_key(body: dict | None, headers: dict | None = None) -> str | None:
    """The key a request's prefix cache follows: prompt_cache_key, else user, else X-Session-Id, else a hash of the
    first two messages (a conversation's opening is its prefix)."""
    body, headers = body or {}, {k.lower(): v for k, v in (headers or {}).items()}
    for k in ("prompt_cache_key", "user"):
        if isinstance(body.get(k), str) and body[k]:
            return f"{k}:{body[k]}"
    if headers.get("x-session-id"):
        return f"session:{headers['x-session-id']}"
    msgs = body.get("messages") if isinstance(body.get("messages"), list) else body.get("input")
    if isinstance(msgs, list) and msgs:
        import json
        return "prefix:" + hashlib.sha256(json.dumps(msgs[:2], sort_keys=True, default=str).encode()).hexdigest()[:16]
    if isinstance(msgs, str) and msgs:
        return "prefix:" + hashlib.sha256(msgs[:4096].encode()).hexdigest()[:16]
    return None


def _hrw(key: str, name: str) -> int:
    return int(hashlib.sha256(f"{key}|{name}".encode()).hexdigest()[:16], 16)


def pick(replicas: list[str], inflight: dict[str, int], conv: str | None, slack: int | None = None) -> str:
    """The replica for a request: the conversation's preferred one (rendezvous hashing) while its in-flight count is
    within `slack` of the least loaded one, else the least loaded (ties: the preferred order)."""
    if not replicas:
        raise ValueError("no replica")
    least = min(inflight.get(r, 0) for r in replicas)
    if slack is None:
        slack = max(2, math.ceil(0.25 * sum(inflight.get(r, 0) for r in replicas) / len(replicas)))
    order = sorted(replicas, key=lambda r: -_hrw(conv, r)) if conv else list(replicas)
    if conv and inflight.get(order[0], 0) <= least + slack:
        return order[0]
    return min(order, key=lambda r: inflight.get(r, 0))


# ---- a replayed trace --------------------------------------------------------------------------------------------
def replay(trace: list[tuple[float, float]], policy: Policy, cold_start_s: float, lease_ok=lambda t: True,
           drain_s: float = 60.0, step_s: float = 30.0) -> dict:
    """The scaler over a load trace [(t, requests in flight)] (held until the next point), with replicas that take
    `cold_start_s` to serve, leases that `lease_ok(t)` may refuse, and drains of `drain_s` before a replica's GPU is
    free. Returns the timeline: replicas serving and pending, GPUs held, the actions and refusals."""
    s = Scaler(policy)
    serving, pending, draining = policy.min_replicas, [], []
    out = {"timeline": [], "actions": [], "refused": [], "max_gpus": serving}
    t, end, i = trace[0][0], trace[-1][0], 0
    while t <= end:
        while i + 1 < len(trace) and trace[i + 1][0] <= t:
            i += 1
        load = trace[i][1]
        serving += sum(1 for r in pending if r <= t)
        pending = [r for r in pending if r > t]
        draining = [d for d in draining if d > t]
        d = s.decide(t, serving, load, len(pending))
        if d["action"] == "up":
            if lease_ok(t):
                pending.append(t + cold_start_s)
                out["actions"].append((t, "up"))
            else:
                s.refused(t)
                out["refused"].append(t)
        elif d["action"] == "down":
            serving -= 1
            draining.append(t + drain_s)
            out["actions"].append((t, "down"))
        gpus = serving + len(pending) + len(draining)
        out["max_gpus"] = max(out["max_gpus"], gpus)
        out["timeline"].append({"t": t, "load": load, "serving": serving, "pending": len(pending),
                                "draining": len(draining), "gpus": gpus,
                                "per_replica": load / max(1, serving)})
        t += step_s
    return out
