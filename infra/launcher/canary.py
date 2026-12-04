"""Canary roll-outs with automatic rollback, for the public phase of a launch endpoint (the lead, 2026-12-04 07:1x).
DESIGN AND DECISION LOGIC: routing and orchestration land after review (see "Not yet built" below).

Why: a blue/green roll-out moves all traffic at once; a release that is slower or fails more for real traffic is only
seen after everyone has it. A canary gives the new release a share of the keys first, compares what the gateway's meter
measures for both, and promotes or rolls back by a stated test, with every step recorded.

When it runs, and when it is refused (`preconditions`):
  - only for a public endpoint: the private endpoint (one owner key, a smoke key; launch.private_now) is rolled
    blue/green or stop-first, never canaried: there is no traffic to compare;
  - only with a spare GPU: the canary is a second app (its own release, its own container) beside the current one, on a
    launch-class lease of its own for the whole canary; without one it is refused, never a 9th GPU;
  - only for a release that could be swapped to by itself (launch_rule swappable or launchable, its suite passed).

Routing (gateway): the stable app's gateway reads the canary's config from the price Dict ("canary:<stable app>":
{version, url, share, salt, started}) once a minute, like the launch status. A request goes to the canary when its key's
bucket is below the share: bucket = the first 32 bits of sha256(salt + key id) / 2^32 (gateway.canary_bucket). By key, not by request: one
customer sees one release throughout (no flapping between versions inside a conversation or a prefix cache), and
raising the share only adds keys (a key on the canary at 5% stays on it at 25%). The salt is new per canary, so the
same customers are not always first. The gateway forwards a canary request to the canary app's URL with the canary's
internal key (never the customer's), and meters it as usual with "release": <version> on the record, so both arms are
measured by the same code at the same door.

What is compared (`compare`), per arm, over the requests of the current step's window, from the meter's records:
  - error rate: answers 5xx or cut off (status >= 500, or no status), per request;
  - TTFT: first_token_s per request (streamed and not);
  - ITL: itl_p50_s per streamed request (the request's own median gap between token chunks);
  - output sanity (the lead, 07:3x: latency and errors alone would pass a release that answers badly but fast), over
    the answered requests: the share of empty or whitespace-only answers (the meter's empty_answer), the stop-reason
    mix (finish_reason: length, stop, other) and the output-token lengths. This catches breakage only; the
    pre-deploy quality gate stays the quality check.
429s (limits) and 4xx (the client's) are not the release's and are left out. Routing is by key, so the arms are
different customers: each needs at least `min_keys` distinct keys before it is judged, so that one customer's
prompts do not decide. The canary app's own gateway meters the forwarded requests under its internal key ("canary"):
those records are internal and left out of usage and billing (the stable door's records carry the customer).

The test (stated before the data, `POLICY`):
  - error rate: one-sided two-proportion z-test that the canary's rate is higher, alpha 0.01, AND the difference at
    least 1 percentage point (a real, not only significant, loss);
  - TTFT and ITL: one-sided Mann-Whitney U test (normal approximation, tie-corrected) that the canary's values are
    larger, alpha 0.01, AND the canary's median above the current one's by more than 10%;
  - empty answers: one-sided two-proportion z-test, alpha 0.01, AND at least 1 point more;
  - stop-reason mix: chi-square test of homogeneity (length / stop / other), alpha 0.01, AND some reason's share moved
    by at least 5 points;
  - output-token lengths: two-sided Mann-Whitney U, alpha 0.01, AND the median moved by more than 20% either way;
  - each arm needs at least `min_requests` requests (200) from at least `min_keys` keys (20) and the step at least
    `min_window_s` (15 minutes); before that the verdict is "insufficient" and the step goes on (up to `max_step_s`,
    then rollback: a canary that cannot be judged is not promoted).
A regression on any metric is a rollback at once (no waiting for the window). Six metrics at alpha 0.01 each: at most
~6% chance per step that a release that is not worse is rolled back by chance (less with the materiality floors); that
is the price of a fast rollback.

The steps (`decide`): share 5% -> 25% -> 50% -> promote. At each step: "wait" (insufficient), "advance" (no
regression, enough data), "rollback" (a regression, or the step ran out of time), "promote" (the last step passed). A
promotion is a blue/green roll-out of the stable app to the canary's release (launch.roll_out), then the canary app is
stopped and its lease released; a rollback sets the share to 0 at once (the gateway's next minute), then stops the
canary app. Every step is a record in the launch line's releases stream: canary_started, canary_step (share, both
arms' counts, medians, rates, the test statistics and p-values, the verdict), canary_promoted or canary_rolled_back.

Not yet built (next, after this design is reviewed): the gateway's routing (the canary config read, the upstream
choice, "release" on the meter's record), and launch.canary(): its lease, deploy of the canary app, the step loop over
the meter's records (launch.usage_records), and the promotion or rollback.
"""
from __future__ import annotations

import hashlib
import math

POLICY = {
    "steps": (0.05, 0.25, 0.50),
    "alpha": 0.01,
    "min_requests": 200,
    "min_window_s": 15 * 60,
    "max_step_s": 4 * 3600,
    "error_rate_min_diff": 0.01,
    "latency_tolerance": 0.10,
    "min_keys": 20,                # distinct keys per arm: routing is by key, so each arm's customers must be many
    "empty_min_diff": 0.01,        # empty or whitespace-only answers: at least 1 point more
    "finish_min_diff": 0.05,       # stop-reason mix: some reason's share moved by at least 5 points
    "length_tolerance": 0.20,      # output tokens: the median moved by more than 20%, either way
}


# ---- routing ----------------------------------------------------------------------------------------------------
def bucket(key_id: str, salt: str) -> float:
    """A key's place in [0, 1) for this canary: the first 32 bits of sha256(salt + key id) (gateway.canary_bucket)."""
    return int(hashlib.sha256((salt + key_id).encode()).hexdigest()[:8], 16) / 2 ** 32


def to_canary(key_id: str, share: float, salt: str) -> bool:
    """Whether a key's requests go to the canary at this share."""
    return share > 0 and bucket(key_id, salt) < share


def preconditions(public: bool, spare_gpu: bool, swappable: bool, suite_ok: bool) -> str | None:
    """Why a canary may not start, or None."""
    if not public:
        return "the endpoint is private (no traffic to compare): roll it blue/green or stop-first instead"
    if not spare_gpu:
        return "no spare GPU: a canary is a second container beside the current one, on its own lease"
    if not swappable:
        return "the release could not be swapped to by itself (the launch rule)"
    if not suite_ok:
        return "the launcher's suite has not passed"
    return None


# ---- the test ---------------------------------------------------------------------------------------------------
def _phi_upper(z: float) -> float:
    """P(Z >= z) for a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def two_proportion(x1: int, n1: int, x2: int, n2: int) -> dict:
    """One-sided z-test that proportion 2 (the canary) is larger than proportion 1 (the current)."""
    if n1 == 0 or n2 == 0:
        return {"z": None, "p": None}
    p1, p2, pool = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"z": 0.0, "p": 1.0 if p2 <= p1 else 0.0, "p1": p1, "p2": p2}
    z = (p2 - p1) / se
    return {"z": z, "p": _phi_upper(z), "p1": p1, "p2": p2}


def mann_whitney_greater(a: list[float], b: list[float]) -> dict:
    """One-sided Mann-Whitney U test that values in `b` (the canary) tend to be larger than in `a` (the current):
    the normal approximation with the tie correction."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"u": None, "z": None, "p": None}
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i, ties = [0.0] * len(allv), 0, 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        ties += t ** 3 - t
        i = j + 1
    r2 = sum(r for r, (_, g) in zip(ranks, allv) if g == 1)
    u2 = r2 - n2 * (n2 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return {"u": u2, "z": 0.0, "p": 1.0}
    z = (u2 - mu - 0.5) / math.sqrt(var)  # continuity correction
    return {"u": u2, "z": round(z, 4), "p": _phi_upper(z)}


def mann_whitney_two_sided(a: list[float], b: list[float]) -> dict:
    """Two-sided Mann-Whitney U test (normal approximation, tie-corrected, continuity-corrected)."""
    g = mann_whitney_greater(a, b)
    if g["z"] is None:
        return g
    lo = mann_whitney_greater(b, a)
    return {**g, "p": min(1.0, 2 * min(g["p"], lo["p"]))}


def chi2_homogeneity(counts_a: dict, counts_b: dict) -> dict:
    """Chi-square test that two arms share one distribution over categories (those seen in either); its p for 1 or
    2 degrees of freedom in closed form (the stop-reason mix has at most three categories)."""
    cats = [k for k in sorted(set(counts_a) | set(counts_b)) if counts_a.get(k, 0) + counts_b.get(k, 0) > 0]
    na, nb = sum(counts_a.get(k, 0) for k in cats), sum(counts_b.get(k, 0) for k in cats)
    if len(cats) < 2 or na == 0 or nb == 0:
        return {"chi2": 0.0, "df": max(0, len(cats) - 1), "p": 1.0}
    n, x = na + nb, 0.0
    for k in cats:
        col = counts_a.get(k, 0) + counts_b.get(k, 0)
        for obs, row in ((counts_a.get(k, 0), na), (counts_b.get(k, 0), nb)):
            e = row * col / n
            x += (obs - e) ** 2 / e
    df = len(cats) - 1
    p = math.erfc(math.sqrt(x / 2)) if df == 1 else math.exp(-x / 2) if df == 2 else None
    return {"chi2": round(x, 4), "df": df, "p": p}


def _median(xs: list[float]) -> float | None:
    s = sorted(xs)
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def arm(records: list[dict]) -> dict:
    """One arm's measures from the meter's records (the release's own: 429s and other 4xx left out)."""
    rs = [r for r in records if not (r.get("status") is not None and 400 <= int(r["status"]) < 500)]
    errors = sum(1 for r in rs if r.get("status") is None or int(r["status"]) >= 500)
    ttft = [float(r["first_token_s"]) for r in rs if r.get("first_token_s") is not None]
    itl = [float(r["itl_p50_s"]) for r in rs if r.get("itl_p50_s") is not None]
    ok = [r for r in rs if r.get("status") == 200 and "empty_answer" in r]
    finish: dict = {}
    for r in ok:
        f = r.get("finish_reason")
        k = f if f in ("length", "stop") else "other"
        finish[k] = finish.get(k, 0) + 1
    return {"requests": len(rs), "errors": errors, "ttft": ttft, "itl": itl, "keys": len({r.get("key_id") for r in rs}),
            "answered": len(ok), "empty": sum(1 for r in ok if r.get("empty_answer")), "finish": finish,
            "output_tokens": [float(r["output_tokens"]) for r in ok if r.get("output_tokens") is not None]}


def compare(current: list[dict], canary: list[dict], window_s: float, policy: dict = POLICY) -> dict:
    """The canary against the current release over one step's window: per metric the test and whether it is a
    regression; the verdict "regression", "insufficient" or "ok"."""
    a, b = arm(current), arm(canary)
    out = {"current": {k: a[k] for k in ("requests", "errors", "keys", "answered", "empty", "finish")},
           "canary": {k: b[k] for k in ("requests", "errors", "keys", "answered", "empty", "finish")}, "metrics": {}}
    er = two_proportion(a["errors"], a["requests"], b["errors"], b["requests"])
    er_bad = (er["p"] is not None and er["p"] < policy["alpha"]
              and (er["p2"] - er["p1"]) >= policy["error_rate_min_diff"])
    out["metrics"]["error_rate"] = {**er, "regression": bool(er_bad)}
    for name in ("ttft", "itl"):
        t = mann_whitney_greater(a[name], b[name])
        ma, mb = _median(a[name]), _median(b[name])
        bad = (t["p"] is not None and t["p"] < policy["alpha"] and ma is not None and mb is not None
               and mb > ma * (1 + policy["latency_tolerance"]))
        out["metrics"][name] = {**t, "median_current": ma, "median_canary": mb, "n_current": len(a[name]),
                                "n_canary": len(b[name]), "regression": bool(bad)}
    # output sanity: breakage, not quality (the pre-deploy gate is the quality check)
    em = two_proportion(a["empty"], a["answered"], b["empty"], b["answered"])
    out["metrics"]["empty_answers"] = {**em, "regression": bool(
        em["p"] is not None and em["p"] < policy["alpha"] and (em["p2"] - em["p1"]) >= policy["empty_min_diff"])}
    fm = chi2_homogeneity(a["finish"], b["finish"])
    share = lambda d, k: d.get(k, 0) / max(1, sum(d.values()))  # noqa: E731
    moved = max([abs(share(a["finish"], k) - share(b["finish"], k)) for k in set(a["finish"]) | set(b["finish"])] or [0])
    out["metrics"]["finish_mix"] = {**fm, "largest_shift": round(moved, 4), "regression": bool(
        fm["p"] is not None and fm["p"] < policy["alpha"] and moved >= policy["finish_min_diff"])}
    ln = mann_whitney_two_sided(a["output_tokens"], b["output_tokens"])
    la, lb = _median(a["output_tokens"]), _median(b["output_tokens"])
    out["metrics"]["output_tokens"] = {**ln, "median_current": la, "median_canary": lb, "regression": bool(
        ln["p"] is not None and ln["p"] < policy["alpha"] and la and lb is not None
        and abs(lb / la - 1) > policy["length_tolerance"])}
    if any(m["regression"] for m in out["metrics"].values()):
        out["verdict"] = "regression"
    elif (a["requests"] < policy["min_requests"] or b["requests"] < policy["min_requests"]
          or a["keys"] < policy["min_keys"] or b["keys"] < policy["min_keys"]
          or window_s < policy["min_window_s"]):
        out["verdict"] = "insufficient"
    else:
        out["verdict"] = "ok"
    return out


def decide(step: int, cmp: dict, step_s: float, policy: dict = POLICY) -> str:
    """The action after a step's comparison: rollback, wait, advance or promote."""
    if cmp["verdict"] == "regression":
        return "rollback"
    if cmp["verdict"] == "insufficient":
        return "rollback" if step_s >= policy["max_step_s"] else "wait"
    return "promote" if step >= len(policy["steps"]) - 1 else "advance"
