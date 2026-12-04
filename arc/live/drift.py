"""Drift: is a window of live traffic really, and materially, different from the profile the engine was optimized on;
and is the engine slower than its own baseline on the same traffic (docs/live_loop.md, section 2).

Every threshold comes from the run's `live` settings (arc/spec.py, `Live`) or from the speed gate's own rule:

  real      two-sample Kolmogorov-Smirnov per dimension, Bonferroni over the dimensions tested;
            alpha_window = (window_s / false_trigger_days)^(1/k): with k consecutive windows needed, a stable stream
            raises a false alarm about once per false_trigger_days
  material  a median or p90 moves by shape_shift (log2 scale); the reuse share counts by the uncached tokens it
            implies; requests in flight beyond the largest point measured; a long-context share of at least
            1 - slo_percentile (the p90 is then set by traffic the engine was never measured on)
  n_min     the fewest requests at which the KS test, at its alpha, can see a material shift of the reference's own
            distribution: c(alpha)^2 * (1/n + 1/N_ref) <= D_mat^2; never below 10 / (1 - slo_percentile), so the
            p90 rests on at least 10 requests
  trusted   the share of lost records is at most D_mat / 2: dropped records alone cannot move a distribution by a
            material amount
  clear     every dimension back within half the threshold (log scale) for k trusted windows
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from arc.live.profile import DIMS

# floors on a log2 scale: one token, one in-flight request, one millisecond (aiperf schedules turns to the ms)
LOG_FLOOR = {"prompt_tokens": 1.0, "output_tokens": 1.0, "uncached_tokens": 1.0, "think_s": 1e-3,
             "start_gap_s": 1e-3, "inflight": 1.0}
EVERY_REQUEST = ("prompt_tokens", "output_tokens", "uncached_tokens")  # present on every request: they set n_min
UNCACHED_FLOOR = 1e-3  # (1 - reuse share) floor, so a fully reused profile still has a finite log
# The speed gate's practical-v1 rule (Orchestrator.judge): p90 interactivity down 3% or more, or p90 TTFT up more than
# 10%, is a regression there; the live check calls the same thing a regression.
GATE_INTVTY_PCT = 3.0
GATE_TTFT_RATIO = 1.10


@dataclass(frozen=True)
class Settings:
    window_s: float = 900.0
    false_trigger_days: float = 30.0
    hysteresis: int = 2
    shape_shift: float = 1.5
    slo_percentile: float = 90.0

    @classmethod
    def from_spec(cls, live) -> "Settings":
        return cls(window_s=live.window_s, false_trigger_days=live.false_trigger_days, hysteresis=live.hysteresis,
                   shape_shift=live.shape_shift, slo_percentile=live.slo_percentile)

    @property
    def alpha_window(self) -> float:
        return (self.window_s / (self.false_trigger_days * 86_400)) ** (1 / self.hysteresis)

    @property
    def shift(self) -> float:
        return math.log2(self.shape_shift)

    @property
    def floor_n(self) -> int:
        return math.ceil(round(10 / (1 - self.slo_percentile / 100), 9))  # round: 10 / (1 - 0.9) is 100.000...01

    @property
    def long_share(self) -> float:
        return 1 - self.slo_percentile / 100


# ---- statistics -----------------------------------------------------------------------------------------------------
def ks_distance(a: list[float], b: list[float]) -> float:
    """The two-sample KS statistic: the largest gap between the samples' empirical CDFs."""
    a, b = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] == x:
            i += 1
        while j < len(b) and b[j] == x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    return d


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic p-value of a KS distance between samples of n and m (Stephens' small-sample correction)."""
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    if lam < 0.2:
        return 1.0
    s = sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return min(1.0, max(0.0, 2 * s))


def c_alpha(alpha: float) -> float:
    return math.sqrt(-math.log(alpha / 2) / 2)


def n_needed(d_mat: float, alpha: float, n_ref: int) -> int | None:
    """Fewest live requests at which a KS test at alpha detects a shift of KS distance d_mat; None when the reference
    itself is too small for any window to show it."""
    room = (d_mat / c_alpha(alpha)) ** 2 - 1 / n_ref
    return math.ceil(1 / room) if room > 0 else None


def _z(p: float) -> float:
    """The standard normal quantile (Acklam's rational approximation, |error| < 1.2e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        return -_z(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def wilson_low(k: int, n: int, alpha: float) -> float:
    """One-sided lower confidence bound of a share k/n at level 1 - alpha."""
    if not n:
        return 0.0
    z = _z(1 - alpha)
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


# ---- one window against a reference ---------------------------------------------------------------------------------
def _log(dim: str, xs: list[float]) -> list[float]:
    f = LOG_FLOOR[dim]
    return [math.log2(max(x, f)) for x in xs]


def _measure(dim: str, ref: dict, live: dict, s: Settings, alpha: float) -> dict:
    r, l_ = ref["dims"][dim], live["dims"][dim]
    if dim == "reuse_share":  # counted by the uncached tokens it implies (what prefill computes)
        rs, ls = r["sample"], l_["sample"]
        d_mat = ks_distance(rs, [1 - (1 - x) / s.shape_shift for x in rs])
        ur, ul = (max(UNCACHED_FLOOR, 1 - p["prefix_reuse"]) for p in (ref, live))
        effect = abs(math.log2(ul / ur))
        refv, livev = ref["prefix_reuse"], live["prefix_reuse"]
    else:
        rs, ls = _log(dim, r["sample"]), _log(dim, l_["sample"])
        d_mat = ks_distance(rs, [x + s.shift for x in rs])
        f = LOG_FLOOR[dim]
        effect = max(abs(math.log2(max(l_[q], f)) - math.log2(max(r[q], f))) for q in ("p50", "p90"))
        refv, livev = {q: r[q] for q in ("p50", "p90")}, {q: l_[q] for q in ("p50", "p90")}
    need = n_needed(d_mat, alpha, r["n"]) if d_mat > 0 else None
    need = max(s.floor_n, need) if need is not None else None
    d = ks_distance(rs, ls)
    p = ks_pvalue(d, r["n"], l_["n"])
    enough = need is not None and l_["n"] >= need
    return {"name": dim, "ref": refv, "live": livev, "threshold": round(s.shift, 4), "effect": round(effect, 4),
            "ks": round(d, 4), "p_value": p, "alpha": alpha, "d_material": round(d_mat, 4), "n_min": need,
            "n": l_["n"], "enough": enough, "real": enough and p < alpha, "material": effect >= s.shift,
            "calm": effect < s.shift / 2}


def compare(ref: dict, live: dict, s: Settings, envelope: dict | None = None) -> dict:
    """One window's verdict against a reference profile: trusted, enough, drifted, calm, and every measure."""
    # the gap between session starts describes an open loop only: in a closed loop, a window that cuts long sessions
    # sees each one "start" at its edge, which is the window, not the traffic
    open_loop = ref["arrival"]["kind"] == live["arrival"]["kind"] == "open"
    dims = [d for d in DIMS if ref["dims"].get(d, {}).get("n") and live["dims"].get(d, {}).get("n")
            and (d != "start_gap_s" or open_loop)]
    long_ok = bool(ref.get("long_context") and live.get("long_context"))
    m = max(1, len(dims) + long_ok)
    alpha = s.alpha_window / m
    measures = [_measure(d, ref, live, s, alpha) for d in dims]
    if long_ok:  # the share of requests longer than any the engine was measured on
        n = live["requests"]
        share, ref_share = live["long_context"]["share"], ref["long_context"]["share"]
        low = wilson_low(round(share * n), n, alpha)
        measures.append({"name": "long_context_share", "ref": ref_share, "live": share, "threshold": s.long_share,
                         "effect": round(share, 4), "p_value": None, "alpha": alpha, "lower_bound": round(low, 4),
                         "n": n, "enough": n >= s.floor_n, "real": n >= s.floor_n and low > ref_share,
                         "material": share >= s.long_share,
                         "calm": share < s.long_share / 2 or low <= ref_share})  # clear, or no evidence above the ref
    inflight = live["dims"].get("inflight") or {}
    if envelope and envelope.get("conc") and inflight.get("n"):  # load beyond the largest point measured
        top = max(envelope["conc"])
        im = next((x for x in measures if x["name"] == "inflight"), None)
        measures.append({"name": "inflight_envelope", "ref": top, "live": inflight["p90"], "threshold": top,
                         "effect": inflight["p90"], "p_value": im["p_value"] if im else None, "alpha": alpha,
                         "n": inflight["n"], "enough": bool(im and im["enough"]), "real": bool(im and im["real"]),
                         "material": inflight["p90"] > top, "calm": inflight["p90"] <= top or not (im and im["real"])})
    every = [x for x in measures if x["name"] in EVERY_REQUEST]
    needs = [x["n_min"] for x in every]
    n_min = max(needs) if needs and None not in needs else None
    bad = sum(live.get("rejected", {}).values())
    total = bad + live["requests"] + sum(live.get("excluded", {}).values())
    loss = bad / total if total else 1.0
    d_mats = [x["d_material"] for x in measures if x.get("d_material")]
    trust_max = min(d_mats) / 2 if d_mats else 0.0
    trusted = live["requests"] > 0 and loss <= trust_max
    enough = n_min is not None and live["requests"] >= n_min
    drifted = trusted and enough and any(x["real"] and x["material"] for x in measures)
    calm = trusted and enough and all(x["calm"] for x in measures)
    why = ("no records" if not total else
           "no complete requests (every one aborted or failed)" if not live["requests"] else
           f"untrusted: {loss:.1%} of records lost, above {trust_max:.1%}" if not trusted else
           "the reference is too small to show a material shift" if n_min is None else
           f"too few requests: {live['requests']} of {n_min}" if not enough else
           "drifted: " + ", ".join(x["name"] for x in measures if x["real"] and x["material"]) if drifted else
           "calm" if calm else "between the clear and the alarm thresholds")
    return {"trusted": trusted, "enough": enough, "drifted": drifted, "calm": calm, "n_min": n_min,
            "requests": live["requests"], "loss_share": round(loss, 4), "trust_max": round(trust_max, 4),
            "alpha_window": s.alpha_window, "alpha_dim": alpha, "measures": measures, "why": why}


# ---- the engine against its own baseline, on the same traffic --------------------------------------------------------
def _stratum(r: dict, by_settings: bool = True, by_load: bool = True) -> tuple:
    """Prompt-length bin and the replica's load bin (powers of two); and the settings id, unless the two sides are
    told apart by it (a canary's records carry its own release id)."""
    return (math.ceil(math.log2(max(1, r["prompt_tokens"]))),
            1 << math.ceil(math.log2(r["in_flight_at_arrival"] + 1)) if by_load else None,
            r.get("settings_id") if by_settings else None)


def _p90(xs: list[float]) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * 0.9
    lo = int(k)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo)


def _mw_z(a: list[float], b: list[float]) -> float:
    """Mann-Whitney U as a z score (normal approximation, midranks for ties): positive when b runs larger than a."""
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    ranks, i = [0.0] * len(allv), 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    n1, n2 = len(a), len(b)
    u2 = sum(r for r, (_, g) in zip(ranks, allv) if g == 1) - n2 * (n2 + 1) / 2
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return (u2 - n1 * n2 / 2) / sd if sd else 0.0


def _itl(r: dict) -> float | None:
    v = (r.get("itl_ms") or {}).get("mean")
    return float(v) if v is not None else None


def latency(base: list[dict], live: list[dict], s: Settings, by_settings: bool = True, by_load: bool = True) -> dict:
    """Live latency against the engine's baseline, stratum by stratum (prompt-length bin, concurrency point,
    settings id), pooled with live request counts as weights. Regression by the speed gate's rule, when the slowdown
    is also real (Stouffer's z over the strata's Mann-Whitney tests, at alpha_window)."""
    groups: dict[tuple, tuple[list, list]] = {}
    for side, rows in ((0, base), (1, live)):
        for r in rows:
            groups.setdefault(_stratum(r, by_settings, by_load), ([], []))[side].append(r)
    strata, zs, ws, itl_logs, ttft_logs = [], [], [], [], []
    for key, (b, l_) in sorted(groups.items(), key=lambda kv: str(kv[0])):
        bi, li = [x for x in map(_itl, b) if x], [x for x in map(_itl, l_) if x]
        bt, lt = [r["ttft_s"] for r in b if r.get("ttft_s")], [r["ttft_s"] for r in l_ if r.get("ttft_s")]
        if min(len(bi), len(li)) < s.floor_n:
            continue
        w = len(li)
        z = _mw_z(bi, li)
        itl_ratio = _p90(li) / _p90(bi)
        ttft_ok = min(len(bt), len(lt)) >= s.floor_n
        ttft_ratio = _p90(lt) / _p90(bt) if ttft_ok else None
        strata.append({"stratum": list(key), "n_base": len(bi), "n_live": w, "itl_p90_ratio": round(itl_ratio, 4),
                       "ttft_p90_ratio": round(ttft_ratio, 4) if ttft_ratio else None, "z": round(z, 3),
                       "z_ttft": round(_mw_z(bt, lt), 3) if ttft_ok else None})
        zs.append(z * w)
        ws.append(w)
        itl_logs.append((w, math.log(itl_ratio)))
        if ttft_ratio:
            ttft_logs.append((w, math.log(ttft_ratio)))
    if not strata:
        return {"enough": False, "regression": False, "strata": [], "why": "no stratum has enough requests on both "
                                                                            "sides"}
    z = sum(zs) / math.sqrt(sum(w * w for w in ws))
    itl_ratio = math.exp(sum(w * x for w, x in itl_logs) / sum(w for w, _ in itl_logs))
    ttft_ratio = math.exp(sum(w * x for w, x in ttft_logs) / sum(w for w, _ in ttft_logs)) if ttft_logs else None
    intvty_pct = (1 / itl_ratio - 1) * 100
    real = z > _z(1 - s.alpha_window)
    slow_itl = real and intvty_pct <= -GATE_INTVTY_PCT
    # the gate rejects a TTFT rise above 10% at any concurrency point: here, in any stratum whose own test is
    # significant at alpha_window over the strata tested (Bonferroni)
    z_t = _z(1 - s.alpha_window / len(strata))
    bad_ttft = [x for x in strata if x["ttft_p90_ratio"] and x["ttft_p90_ratio"] > GATE_TTFT_RATIO
                and x["z_ttft"] is not None and x["z_ttft"] > z_t]
    why = (f"p90 interactivity {intvty_pct:+.1f}% (z {z:.1f})" + (f", p90 TTFT x{ttft_ratio:.2f}" if ttft_ratio else "")
           + (f"; p90 TTFT up more than {GATE_TTFT_RATIO - 1:.0%} in {len(bad_ttft)} strata" if bad_ttft else "")
           + " against the engine's own baseline")
    return {"enough": True, "regression": slow_itl or bool(bad_ttft), "real": real, "z": round(z, 3),
            "intvty_pct": round(intvty_pct, 2), "ttft_ratio": round(ttft_ratio, 4) if ttft_ratio else None,
            "ttft_strata": [x["stratum"] for x in bad_ttft], "strata": strata, "why": why}


# ---- the detector: windows in, alert records out --------------------------------------------------------------------
TITLES = {"drift": "Traffic changed", "regression": "Engine slower than its own baseline",
          "telemetry_degraded": "Live telemetry not usable", "live_unreadable": "Live traffic could not be read"}
# Where the watch phase writes each record the detector and Watch return. Alerts and their closing records go to the
# run's `alerts` stream, which runs.alerts() reads (an alert's id is `alert_id`: the reader sets `id` itself); the
# rest is the live loop's own account of each window.
STREAM = {**{k: "alerts" for k in (*TITLES, "alert_closed")},
          **{k: "live" for k in ("profile", "window", "alert_updated", "proposal_waiting", "reference_too_small")}}


class Detector:
    """Feeds one window at a time; returns the records to write (kind `window`, an alert kind, `alert_updated`,
    `alert_closed`). Opens at most one alert of each type at a time (latched), and the same traffic never opens a
    second one: a vetoed profile is acknowledged, and a drift must differ from it too. `state` is JSON and survives a
    restart (the watch phase stores it)."""

    def __init__(self, reference: dict, settings: Settings, envelope: dict | None = None, state: dict | None = None):
        self.s = settings
        self.envelope = envelope
        self.state = state or {"reference": reference, "acknowledged": [], "open": {}, "seq": 0, "streak": 0,
                               "calm": 0, "untrusted": 0, "trusted": 0, "slow": 0, "fast": 0}

    @property
    def reference(self) -> dict:
        return self.state["reference"]

    def _open(self, kind: str, summary: str, **kw) -> dict:
        st = self.state
        st["seq"] += 1
        aid = f"{kind}-{st['seq']}"
        st["open"][kind] = aid
        return {"kind": kind, "alert_id": aid, "title": TITLES[kind], "summary": summary[:600],
                "reference_profile": self.reference.get("id"), **kw}

    def _close(self, kind: str, why: str) -> list[dict]:
        aid = self.state["open"].pop(kind, None)
        return [{"kind": "alert_closed", "alert": aid, "type": kind, "why": why}] if aid else []

    def step(self, live: dict | None, latency_verdict: dict | None = None, idle: bool = False) -> list[dict]:
        """One window: its profile (None: the source could not be read), optionally the latency verdict, and
        whether the writer was alive but served nothing (idle: no evidence either way, and no alert). Each returned
        record goes to the stream STREAM names for its kind."""
        st, k, out = self.state, self.s.hysteresis, []
        if live is None:
            st["streak"] = st["calm"] = 0
            if "live_unreadable" not in st["open"]:
                out.append(self._open("live_unreadable", "the live telemetry source could not be read; no profile "
                                                         "is shown in place of the live one"))
            return out
        out += self._close("live_unreadable", "readable again")
        v = compare(self.reference, live, self.s, self.envelope)
        window = live.get("window")
        if idle:
            v = {**v, "why": "no traffic (the writer is alive and served nothing)"}
        out.append({"kind": "window", "profile": live.get("id"), "window": window,
                    **{x: v[x] for x in ("trusted", "enough", "drifted", "calm", "n_min", "requests", "loss_share",
                                         "trust_max", "why")}})
        if idle:
            st["streak"] = st["calm"] = 0
            return out
        if not v["trusted"]:
            st["streak"] = st["calm"] = st["trusted"] = 0
            st["untrusted"] += 1
            if st["untrusted"] >= k and "telemetry_degraded" not in st["open"]:
                out.append(self._open("telemetry_degraded", f"{k} windows in a row could not be trusted: {v['why']} "
                                                            f"(no traffic, a stopped writer, or lost records)",
                                      window=window, rejected=live.get("rejected"), live_profile=live.get("id")))
            return out
        st["untrusted"] = 0
        st["trusted"] += 1
        if st["trusted"] >= k:
            out += self._close("telemetry_degraded", f"{k} trusted windows in a row")
        out += self._latency(latency_verdict, window)
        if not v["enough"]:
            st["streak"] = st["calm"] = 0
            if v["n_min"] is None and not st.get("small_reference"):  # said once: no window can show a shift
                st["small_reference"] = True
                out.append({"kind": "reference_too_small", "reference_profile": self.reference.get("id"),
                            "why": "the reference profile has too few requests for any window to show a material "
                                   "shift; drift is not tested until the reference is rebuilt"})
            return out
        drifted = v["drifted"] and all(self._differs(a, live) for a in st["acknowledged"])
        st["streak"] = st["streak"] + 1 if drifted else 0
        st["calm"] = st["calm"] + 1 if v["calm"] else 0
        moved = [x for x in v["measures"] if x["real"] and x["material"]]
        if "drift" in st["open"]:
            if drifted:
                out.append({"kind": "alert_updated", "alert": st["open"]["drift"], "live_profile": live.get("id"),
                            "window": window, "measures": moved})
            elif st["calm"] >= k:
                out += self._close("drift", "drift_cleared")
        elif st["streak"] >= k:
            names = ", ".join(f"{x['name']} {x['effect']:.2f}" for x in moved)
            out.append(self._open("drift", f"live traffic differs from the profile the engine was optimized on, in "
                                           f"{k} windows in a row: {names}", measures=moved, window=window,
                                  live_profile=live.get("id")))
        return out

    def _differs(self, ack: dict, live: dict) -> bool:
        """Is this window drift against an acknowledged profile too? A profile too small to compare with blocks
        nothing: it can't show that the traffic is the same."""
        v = compare(ack, live, self.s, self.envelope)
        return v["drifted"] or v["n_min"] is None

    def _latency(self, v: dict | None, window) -> list[dict]:
        st, k = self.state, self.s.hysteresis
        if not v or not v.get("enough"):
            return []
        st["slow"] = st["slow"] + 1 if v["regression"] else 0
        st["fast"] = 0 if v["regression"] else st["fast"] + 1
        if st["slow"] >= k and "regression" not in st["open"]:
            return [self._open("regression", v["why"], window=window, measures=v["strata"])]
        if st["fast"] >= k:
            return self._close("regression", f"{k} windows within the gate's rule")
        return []

    def acknowledge(self, profile: dict, why: str = "vetoed") -> list[dict]:
        """The owner vetoed the re-run for this traffic: it no longer counts as drift, and the alert closes."""
        self.state["acknowledged"].append(profile)
        self.state["streak"] = 0
        return self._close("drift", why)

    def rebase(self, profile: dict) -> list[dict]:
        """A new engine is deployed for this profile: it becomes the reference, and what was acknowledged is moot."""
        self.state.update(reference=profile, acknowledged=[], streak=0, calm=0, small_reference=False)
        return self._close("drift", "rebased")


# ---- a canary against the current engine, on the same live traffic --------------------------------------------------
# New sessions are sent to the canary at random, with a fixed share. So sessions are what was randomized: the two sides
# are compared session by session, whatever load each engine then runs at (how busy it is depends on its own speed).
# The numbers below were stated before any live run used this judge (docs/live_loop.md, "The canary's judge").
SPLIT_ALPHA = 0.01  # a fair split is called short (or long) this often, each way
SPLIT_SHORT, SPLIT_MISS = 0.20, 0.05  # a canary that gets 20% less than its share passes as fair at most this often
LENGTH_SHIFT = 1.5  # replies this much longer or shorter (median or p90) are another behaviour, not a speed


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), exactly."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    lp, lq, ln = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    return min(1.0, sum(math.exp(ln - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def split(n_current: int, n_canary: int, share: float) -> dict:
    """Did the canary get its configured share of the new sessions? An exact binomial test, with chance allowed for.
    `enough`: there are enough sessions that a canary getting SPLIT_SHORT less than its share would be called short at
    least 1 - SPLIT_MISS of the time."""
    n = n_current + n_canary
    low = binom_cdf(n_canary, n, share) if n else 1.0
    high = 1.0 - binom_cdf(n_canary - 1, n, share) if n else 1.0
    za, zb = _z(1 - SPLIT_ALPHA), _z(1 - SPLIT_MISS)
    q = share * (1 - SPLIT_SHORT)
    need = math.ceil(((za * math.sqrt(share * (1 - share)) + zb * math.sqrt(q * (1 - q))) / (share - q)) ** 2)
    return {"sessions": [n_current, n_canary], "share": share, "got": round(n_canary / n, 4) if n else None,
            "need": need, "enough": n >= need, "short": low < SPLIT_ALPHA, "long": high < SPLIT_ALPHA,
            "fair": n >= need and low >= SPLIT_ALPHA and high >= SPLIT_ALPHA}


def new_sessions(recs: list[dict]) -> dict[str, list[dict]]:
    """The sessions that began among these records, with their requests: a conversation from before the canary was sent
    to the current engine by rule, not by chance, and is left out."""
    roots = {r["request_hash"] for r in recs if r.get("session_hash") == r["request_hash"]}
    out: dict[str, list[dict]] = {}
    for r in recs:
        if r.get("session_hash") in roots:
            out.setdefault(r["session_hash"], []).append(r)
    return out


def _session_z(cur: dict, can: dict, value) -> float:
    """Are the canary's sessions slower? Each request is ranked among all requests of its prompt-length bin, both sides
    together; a session's score is the mean rank of its requests; the two sides' sessions are compared by a rank test.
    Requests of one session are alike, so the session is what counts once."""
    rows = [(math.ceil(math.log2(max(1, r["prompt_tokens"]))), value(r), side, sid)
            for side, ss in ((0, cur), (1, can)) for sid, rs in ss.items() for r in rs if value(r) is not None]
    bins: dict[int, list] = {}
    for row in rows:
        bins.setdefault(row[0], []).append(row)
    score: dict[tuple, list[float]] = {}
    for rs in bins.values():
        rs.sort(key=lambda x: x[1])
        i, n = 0, len(rs)
        while i < n:
            j = i
            while j + 1 < n and rs[j + 1][1] == rs[i][1]:
                j += 1
            for k in range(i, j + 1):
                score.setdefault((rs[k][2], rs[k][3]), []).append(((i + j) / 2 + 0.5) / n)
            i = j + 1
    a = [sum(v) / len(v) for (side, _), v in score.items() if side == 0]
    b = [sum(v) / len(v) for (side, _), v in score.items() if side == 1]
    return _mw_z(a, b) if len(a) > 1 and len(b) > 1 else 0.0


def _ratio_p90(cur: dict, can: dict, value) -> float | None:
    """The canary's p90 over the current engine's, by prompt-length bin, weighted by the bin's canary requests."""
    out, w = 0.0, 0
    by: dict[int, tuple[list, list]] = {}
    for side, ss in ((0, cur), (1, can)):
        for rs in ss.values():
            for r in rs:
                if value(r):
                    by.setdefault(math.ceil(math.log2(max(1, r["prompt_tokens"]))), ([], []))[side].append(value(r))
    for a, b in by.values():
        if min(len(a), len(b)) >= 20:  # a p90 of fewer rests on one or two requests
            out, w = out + len(b) * math.log(_p90(b) / _p90(a)), w + len(b)
    return math.exp(out / w) if w else None


def _more(k1: int, n1: int, k2: int, n2: int, s: Settings) -> bool:
    """Is the second share really higher than the first? One-sided two-proportion z test at alpha_window."""
    if not n1 or not n2:
        return False
    p = (k1 + k2) / (n1 + n2)
    sd = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return bool(sd) and (k2 / n2 - k1 / n1) / sd > _z(1 - s.alpha_window)


def canary_window(current: list, canary: list, s: Settings, crashed: bool = False, share: float = 0.5,
                  door: dict | None = None) -> dict:
    """One canary verdict, in the fields arc/release.py's canary_step reads: {trusted, no_worse, regression,
    error_rate_higher, crashed, why}; `judged` says whether it is a verdict at all. Both sides are the same time's
    telemetry lines, split by release; `share` is the canary's configured share of new sessions; `door`:
    {"current": (failed, total), "canary": (failed, total)} as the front door counted replies.

    worse     more failed or aborted requests (either count); replies of another length; or slower by the gate's own
              limits (p90 interactivity down 3%, p90 first token up 10%, by prompt length) and significantly so over the
              sessions (a rank test at alpha_window). Slower is judged only when the canary did not get more than its
              share: more traffic would be an excuse
    no worse  trusted, a fair split, at least floor_n new sessions on each side, and none of the above. A canary whose
              share is under one half has the lighter load, so it is not called no worse (the loop raises its share)
    """
    from arc.live import records
    cur, can = records.clean(current), records.clean(canary)
    loss_max = 0.5 * _material_d([r["prompt_tokens"] for r in cur.records], s)
    a, b = new_sessions(cur.records), new_sessions(can.records)
    sp = split(len(a), len(b), share)
    n_a, n_b = sum(map(len, a.values())), sum(map(len, b.values()))
    lossy = max(cur.loss_share, can.loss_share) > loss_max
    enough = min(len(a), len(b)) >= s.floor_n and sp["enough"]

    def failed(c) -> tuple[int, int]:
        bad = sum(v for k, v in c.excluded.items())
        return bad, bad + len(c.records)
    (e1, n1), (e2, n2) = failed(cur), failed(can)
    d1, d2 = (door or {}).get("current", (0, 0)), (door or {}).get("canary", (0, 0))
    higher = _more(e1, n1, e2, n2, s) or _more(*d1, *d2, s)
    ttft = lambda r: r.get("ttft_s")  # noqa: E731
    z_t, z_i = _session_z(a, b, ttft), _session_z(a, b, _itl)
    r_t, r_i = _ratio_p90(a, b, ttft), _ratio_p90(a, b, _itl)
    intvty = (1 / r_i - 1) * 100 if r_i else None
    z_min = _z(1 - s.alpha_window / 2)  # two speeds are tested
    slow_t = r_t is not None and r_t > GATE_TTFT_RATIO and z_t > z_min
    slow_i = intvty is not None and intvty <= -GATE_INTVTY_PCT and z_i > z_min
    out_a, out_b = [r["output_tokens"] for rs in a.values() for r in rs], [r["output_tokens"] for rs in b.values() for r in rs]
    other = False
    if min(len(out_a), len(out_b)) >= s.floor_n:
        qa, qb = sorted(out_a), sorted(out_b)
        moved = any(abs(math.log2(max(1, qb[int(len(qb) * q)]) / max(1, qa[int(len(qa) * q)]))) >= math.log2(LENGTH_SHIFT)
                    for q in (0.1, 0.5, 0.9))
        other = moved and ks_pvalue(ks_distance(out_a, out_b), len(out_a), len(out_b)) < s.alpha_window
    slower = enough and not sp["long"] and (slow_t or slow_i)
    regression = not lossy and enough and (slower or other)
    unfair = sp["enough"] and (sp["short"] or sp["long"])
    trusted = not lossy and enough and not unfair
    no_worse = trusted and share >= 0.5 and not regression and not higher and not crashed
    speeds = (f"p90 first token x{r_t:.2f} (z {z_t:+.1f}), " if r_t else "") + \
        (f"p90 interactivity {intvty:+.1f}% (z {z_i:+.1f})" if intvty is not None else "")
    sides = f"canary {n_b} requests of {len(b)} new sessions, current {n_a} of {len(a)}"
    why = ("the canary crashed" if crashed else
           f"more failed requests: {e2}/{n2} of the canary's, {e1}/{n1} of the current engine's"
           + (f"; at the front door {d2[0]}/{d2[1]} and {d1[0]}/{d1[1]}" if door else "") if higher else
           f"replies of another length: median {sorted(out_b)[len(out_b) // 2]} tokens, the current engine's "
           f"{sorted(out_a)[len(out_a) // 2]}" if regression and other else
           f"slower: {speeds}, {sides}" if regression else
           f"untrusted: losses {cur.loss_share:.1%} and {can.loss_share:.1%}" if lossy else
           f"collecting: canary {len(b)}, current {len(a)} new sessions; {max(2 * s.floor_n, sp['need'])} in all are needed, and "
           f"{s.floor_n} on each side" if not enough else
           f"the split is not the configured one: {len(b)} of {len(a) + len(b)} new sessions, {share:.0%} was asked" if unfair else
           f"not slower, but its share ({share:.0%}) is the lighter load: {speeds}" if share < 0.5 else
           f"no worse: {speeds}, {sides}")
    judged = higher or (not lossy and enough and (regression or no_worse))
    return {"trusted": trusted or regression or (higher and not lossy), "no_worse": no_worse, "regression": regression,
            "error_rate_higher": higher, "crashed": crashed, "judged": judged, "unfair": unfair, "why": why, "split": sp,
            "speed": {"ttft_ratio": r_t and round(r_t, 4), "z_ttft": round(z_t, 2),
                      "intvty_pct": None if intvty is None else round(intvty, 2), "z_itl": round(z_i, 2)},
            "errors": {"current": [e1, n1], "canary": [e2, n2], "door": {"current": list(d1), "canary": list(d2)}}}


def _material_d(prompts: list[int], s: Settings) -> float:
    xs = _log("prompt_tokens", prompts)
    return ks_distance(xs, [x + s.shift for x in xs]) if xs else 0.0
