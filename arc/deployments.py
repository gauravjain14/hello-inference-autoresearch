"""A model's deployments, for the Deployments screen (GET /app/models/{slug}/deployments): every release the launch line
built (infra/launcher/launch.py, records in runs/launch-<model>*/ledger/releases.jsonl), each with its setting, engine,
the launch rule's verdict, its deploy, smoke test and when it served; which one is current; keys (names and ids only,
never a key); the price card; usage per key and day from the gateway's meter (pulled from its volume, cached).

Writes (POST, the operator token as steering takes it, each recorded by the launch code with who and why): price,
key add and revoke, and the launch status mark. A swap or a rollback starts a deploy on GPUs: the route records the
request and the launch line's own command does it (`python -m infra.launcher.launch swap|deploy`), so nothing here
starts GPU work by itself.
"""
from __future__ import annotations

import json
import time

from arc import stages_app

USAGE_TTL_S = 300.0
_usage_cache: dict = {}


def _raw(model: str) -> list[tuple[dict, dict]]:
    """Every launch record of this model with its file and line, the whole record (the page picks what it shows)."""
    stem = "launch-" + model.split("/")[-1].lower().replace(".", "-")
    out, seen = [], set()
    for h in stages_app.homes():
        for f in sorted(h.glob(f"runs/{stem}*/ledger/releases.jsonl")):
            for i, ln in enumerate(f.read_text().splitlines()):
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                r = x.get("rec", x) if isinstance(x, dict) else {}
                if isinstance(x, dict) and x.get("sha"):
                    r = {**r, "_sha": x["sha"]}
                key = r.get("_sha") or (r.get("kind"), r.get("version"), r.get("key_id"), r.get("t"))   # a copy has the same sha
                if key in seen:   # the same ledger in another home (a worktree's copy) is read once
                    continue
                seen.add(key)
                out.append((r, {"file": str(f.relative_to(h.parent)), "line": i + 1}))
    return sorted(out, key=lambda x: stages_app._t(x[0].get("t")) or 0)


def deployments(model: str) -> dict:
    raw = _raw(model)
    versions: dict = {}
    current = None
    price = None
    keys: dict = {}
    requests: list[dict] = []
    for r, src in raw:
        k, v = r.get("kind"), r.get("version")
        t = stages_app._t(r.get("t"))
        if k in ("key_added", "key_revoked"):
            kid = r.get("key_id")
            if kid:
                e = keys.setdefault(kid, {"id": kid, "name": r.get("name"), "added": None, "revoked": None})
                e["added" if k == "key_added" else "revoked"] = t
                e["name"] = e["name"] or r.get("name")
            continue
        if k in ("swap_requested", "rollback_requested"):
            requests.append({"kind": k, "setting": r.get("setting"), "version": v, "by": r.get("by"), "why": r.get("why"), "t": t, "pending": True,
                             "record": r.get("_sha"), "taken": None, "outcome": None, "outcome_why": None, "source": src})
            continue
        if r.get("request"):
            # the launch line's consumer (lane-launch-endpoint cd76da2e) names the request it answers by its record's sha:
            # request_taken, then the outcome (current, swap_failed or swap_refused), then request_done
            for q in requests:
                if q["record"] == r["request"]:
                    if k == "request_taken":
                        q["taken"] = t
                    elif k in ("current", "swap_failed", "swap_refused", "deploy_failed"):
                        q["outcome"] = {"current": "served", "swap_failed": "failed", "swap_refused": "refused", "deploy_failed": "failed"}[k]
                        q["outcome_why"] = r.get("summary") or r.get("reason")
                    elif k == "request_done":   # the consumer's last word: served when it swapped (the current record
                        q["pending"] = False    # roll_out writes does not name the request)
                        if r.get("swapped"):
                            q["outcome"] = "served"
                        elif not q["outcome"]:
                            q["outcome"] = "failed"
            if k in ("request_taken", "request_done"):
                continue
        if k == "price_set":
            price = {kk: r.get(kk) for kk in ("usd_per_1m_input", "usd_per_1m_cached_input", "usd_per_1m_output", "set_by", "why")} | {"t": t, "source": src}
            continue
        if not v:
            continue
        e = versions.setdefault(v, {"version": v, "setting": None, "engine_commit": None, "built": None, "deployed": None, "ready": None,
                                    "failed": None, "current_since": None, "stopped": None, "url": None, "smoke_ok": None, "launch_rule": None,
                                    "status": None, "swap_failed": None, "state": None, "smoke_t": None, "verdict": None, "events": []})
        e["events"].append({"kind": k, "t": t, "source": src})
        if k == "release_built":
            e.update(setting=r.get("setting"), engine_commit=r.get("engine_commit"), built=t,
                     launch_rule={kk: (r.get("launch_rule") or {}).get(kk) for kk in ("launchable", "swappable", "why", "status", "missing")})
        elif k == "deploy_started":
            e["deployed"] = t
        elif k == "deploy_ready":
            e.update(ready=t, url=r.get("url") or e["url"])
        elif k == "deploy_failed":
            e["failed"] = t
        elif k == "smoke":
            e["smoke_t"] = t
            e["smoke_ok"] = bool((r.get("result") or {}).get("ok") if isinstance(r.get("result"), dict) else r.get("ok"))
        elif k == "current":
            e["current_since"] = t
            e["url"] = r.get("url") or e["url"]
            current = v
        elif k in ("release_stopped", "rollback_done"):
            e["stopped"] = t
        elif k in ("swap_failed", "swap_refused"):
            e["swap_failed"] = t
        elif k == "endpoint":
            e["status"] = r.get("status")
            e["url"] = r.get("url") or e["url"]
    for e in versions.values():   # one word for where each version is, from its records only
        e["state"] = ("serving" if e["version"] == current else "stopped" if e["stopped"] else "swap failed" if e["swap_failed"]
                      else "deploy failed" if e["failed"] else "ready" if e["ready"] else "deploying" if e["deployed"] else "built")
    # the launch rule as it judges each setting now (launch.verdict: the owner's v4 sweep rule), not as the version's
    # build recorded it: a release built at 16 users stays "not a launch candidate" until its sweep holds
    verdicts = {st: _verdict(model, st) for st in {e["setting"] for e in versions.values() if e["setting"]}}
    for e in versions.values():
        e["verdict"] = verdicts.get(e["setting"])
    vs = sorted(versions.values(), key=lambda e: -(e["built"] or e["deployed"] or 0))
    prev = next((e["version"] for e in vs if e["version"] != current and e["current_since"]), None)   # the last one that served
    # open correctness findings on this line's releases (stream alerts, kind quality_alert; arc/alerts.py quality_open)
    findings = []
    try:
        from arc import alerts as A
        stem = "launch-" + model.split("/")[-1].lower().replace(".", "-")
        for o in A._quality_open():
            line, scope = o["subject"].split(":", 1)
            if o["firing"] and line.startswith(stem):
                findings.append({"scope": scope, "version": scope.split(":", 1)[1] if scope.startswith("release:") else None,
                                 "title": (o["evidence"][-1] or {}).get("title"), "first_title": (o["evidence"][0] or {}).get("title"),
                                 "since": stages_app._t((o["evidence"][0] or {}).get("t")), "records": len(o["evidence"]),
                                 "source": {"file": f"runs/{line}/ledger/alerts.jsonl", "records": [e.get("record") for e in o["evidence"]]}})
    except Exception:  # noqa: BLE001  (an unreadable stream is not a finding)
        findings = []
    ks = sorted(keys.values(), key=lambda k: -(k["added"] or 0))
    for k in ks:   # each key's limits and the gateway's counts, when the launch code has them (lane-launch-endpoint 6c9e7267)
        k["limits"] = key_limits(k["id"]) if not k["revoked"] else None
    return {"model": model, "current": current, "rollback_to": prev, "versions": vs,
            "keys": ks, "price": price, "requests": requests[::-1], "findings": findings,
            "usage": usage(), "how": {"swap": "python -m infra.launcher.launch swap <setting> --job <measured job>",
                                       "rollback": "python -m infra.launcher.launch swap <previous setting> (the previous release's setting and job)"}}


VERDICT_KEYS = ("launchable", "swappable", "status", "why", "measured", "missing", "required", "gate")


def _verdict(model: str, setting: str) -> dict:
    """launch.verdict for a setting, the fields the page reads; its error said when it cannot judge."""
    try:
        from infra.launcher import launch as L
        v = L.verdict(model, setting)
        return {k: v.get(k) for k in VERDICT_KEYS} | {"loads": [{kk: r.get(kk) for kk in ("users", "ratio", "ok")} for r in v.get("loads") or []],
                                                      "by": "infra/launcher/launch.py verdict"}
    except Exception as e:  # noqa: BLE001
        return {"launchable": None, "swappable": None, "status": None, "why": f"the launch rule could not judge it: {type(e).__name__}: {str(e)[:160]}",
                "measured": None, "missing": None, "required": None, "loads": [], "by": "infra/launcher/launch.py verdict"}


LIMIT_NAMES = ("requests_per_minute", "concurrent_requests", "tokens_per_day", "usd_per_day", "usd_per_month")
_limits_cache: dict = {}


def key_limits(key_id: str) -> dict | None:
    """A key's limits and the gateway's counts (launch.keys_limits, read only), cached for USAGE_TTL_S; None when the
    launch code has no limits yet; the error said when it cannot be read."""
    from infra.launcher import launch as L
    f = getattr(L, "keys_limits", None)
    if f is None:
        return None
    hit = _limits_cache.get(key_id)
    if hit and hit[0] > time.time() - USAGE_TTL_S:
        return hit[1]
    try:
        r = f(key_id)
        v = {"limits": r.get("limits") or {}, "counts": r.get("counts"), "error": None}
    except (Exception, SystemExit) as e:  # noqa: BLE001  (an unknown key or an unreadable store is said)
        v = {"limits": {}, "counts": None, "error": f"{type(e).__name__}: {str(e)[:160]}"}
    _limits_cache[key_id] = (time.time(), v)
    return v


def set_limits(model: str, key_id: str, body: dict, token: str) -> dict:
    """The owner's limits on one key (launch.keys_limits): a null value removes that limit; clear removes them all."""
    by, why = operator(token, body)
    L = _line(model)
    f = getattr(L, "keys_limits", None)
    if f is None:
        raise Refused(501, "per-key limits are not in this launch code yet (lane-launch-endpoint 6c9e7267)")
    limits = body.get("limits") or {}
    if not isinstance(limits, dict) or any(k not in LIMIT_NAMES for k in limits):
        raise Refused(400, f"limits are any of {', '.join(LIMIT_NAMES)}")
    try:
        out = f(key_id, limits=limits or None, by=by, why=why, clear=bool(body.get("clear")))
    except ValueError as e:
        raise Refused(400, str(e))
    except SystemExit as e:
        raise Refused(404, str(e) or f"no key {key_id}")
    _limits_cache.pop(key_id, None)
    return out


def meter_records() -> list[dict]:
    """The gateway meter's request records (launch.usage_records: its volume), read at most every USAGE_TTL_S; raises
    what the read raised (a caller says it, never guesses)."""
    now = time.time()
    if _usage_cache.get("rt", 0) > now - USAGE_TTL_S:
        return _usage_cache["recs"]
    from infra.launcher import launch as L
    recs = L.usage_records()
    _usage_cache.update(rt=now, recs=recs)
    return recs


def usage() -> dict:
    """Requests and tokens per key and day from the gateway's meter (launch.usage_records: the gateway volume), cached;
    with the error if it cannot be read (never a guess)."""
    now = time.time()
    if _usage_cache.get("t", 0) > now - USAGE_TTL_S:
        return _usage_cache["v"]
    try:
        recs = meter_records()
        days: dict = {}
        for r in recs:
            day = str(r.get("t") or "")[:10]
            kk = (r.get("key_name") or r.get("key_id") or "unknown", day)
            e = days.setdefault(kk, {"key": kk[0], "day": day, "requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0})
            e["requests"] += 1
            for f in ("prompt_tokens", "cached_tokens", "output_tokens"):
                e[f] += int(r.get(f) or 0)
        v = {"rows": sorted(days.values(), key=lambda e: (e["day"], e["key"]), reverse=True), "records": len(recs), "error": None,
             "source": "the gateway's meter (infra/launcher/gateway.py Meter; launch.usage_records)"}
    except Exception as e:  # noqa: BLE001  (an unreadable meter is said, with the error)
        v = {"rows": [], "records": 0, "error": f"{type(e).__name__}: {str(e)[:200]}", "source": "the gateway's meter"}
    _usage_cache.update(t=now, v=v)
    return v


# ---- writes: the owner's, with the operator token, each recorded by the launch code with who and why ----------------
class Refused(Exception):
    """A write the route answers with an HTTP status and a plain reason."""

    def __init__(self, status: int, why: str):
        super().__init__(why)
        self.status, self.why = status, why


KEY_NAME = r"^[a-z0-9][a-z0-9-]{1,39}$"


def operator(token: str, body: dict) -> tuple[str, str]:
    """Who acts and why: a signed-in member once accounts are on, else the operator token and an owner's name (the
    shared check, arc/accounts.authorise, which records the actor), and a reason."""
    from arc import accounts
    try:
        by = accounts.authorise(token, str(body.get("by") or "").strip(), "a deployment change")
    except PermissionError as e:
        raise Refused(403, str(e))
    why = str(body.get("why") or "").strip()[:500]
    if not why:
        raise Refused(422, "say why: it is recorded with the change")
    return by, why


def _line(model: str):
    from infra.launcher import launch as L
    if model != L.MODEL:
        raise Refused(409, f"the launch line serves {L.MODEL.split('/')[-1]} only; {model.split('/')[-1]} has no endpoint yet")
    return L


def set_price(model: str, body: dict, token: str) -> dict:
    by, why = operator(token, body)
    L = _line(model)
    try:
        inp, cached, out = (float(body[k]) for k in ("input", "cached", "output"))
    except (KeyError, TypeError, ValueError):
        raise Refused(422, "a price is three numbers in dollars per 1M tokens: input, cached input, output")
    if min(inp, cached, out) < 0 or max(inp, cached, out) > 1000:
        raise Refused(422, "each price is between $0 and $1,000 per 1M tokens")
    return L.price_set(inp, cached, out, by, why)


def add_key(model: str, body: dict, token: str) -> dict:
    """A new key for a client, returned once (the gateway stores its hash; the app never shows it again). A name in use
    is refused, so no existing key is read back."""
    import re
    by, why = operator(token, body)
    L = _line(model)
    name = str(body.get("name") or "").strip()
    if not re.match(KEY_NAME, name):
        raise Refused(422, "a key's name is 2 to 40 lowercase letters, digits or dashes")
    if any(k.get("name") == name for k in L.keys_list()):
        raise Refused(409, f"a key named {name} exists; revoke it or choose another name")
    entry = L.keys_add(name)
    L.record("key_note", key_id=entry["id"], name=name, by=by, why=why, summary=f"key {entry['id']} ({name}) added by {by}: {why}"[:600])
    return {**{k: entry.get(k) for k in ("id", "name", "created")}, "key": L.key_of(name),
            "note": "Shown once. Store it now: the app keeps only its hash."}


def revoke_key(model: str, key_id: str, body: dict, token: str) -> dict:
    by, why = operator(token, body)
    L = _line(model)
    if not L.keys_revoke(key_id):
        raise Refused(404, f"no key {key_id}")
    L.record("key_note", key_id=key_id, by=by, why=why, summary=f"key {key_id} revoked by {by}: {why}"[:600])
    return {"id": key_id, "revoked": True}


def request_swap(model: str, body: dict, token: str, *, rollback: bool = False) -> dict:
    """A swap (or a rollback to the version that served before) as a recorded request: refused here when the launch rule
    refuses the setting; the launch line's own command builds, deploys, smoke-tests and only then makes it current."""
    by, why = operator(token, body)
    L = _line(model)
    d = deployments(model)
    if rollback:
        to = d["rollback_to"]
        if not to:
            raise Refused(409, "no earlier version has served, so there is nothing to roll back to")
        v = next(x for x in d["versions"] if x["version"] == to)
        setting = v["setting"]
    else:
        setting = str(body.get("setting") or "")
        if not setting:
            raise Refused(422, "name the setting to serve")
    try:
        rule = L.verdict(model, setting)
    except Exception as e:  # noqa: BLE001  (the launch code's own words)
        raise Refused(409, f"the launch rule could not judge {setting}: {type(e).__name__}: {str(e)[:200]}")
    # swappable (the bench lane, Dec 4): gate passed and every measured load at or above vLLM; launchable needs the whole
    # sweep. A private swap needs swappable; older launch code has only launchable.
    if not rule.get("swappable", rule.get("launchable")) and not rollback:
        raise Refused(409, f"the launch rule refuses {setting}: {rule.get('why')}")
    kind = "rollback_requested" if rollback else "swap_requested"
    sha = L.record(kind, setting=setting, version=(to if rollback else None), by=by, why=why, launch_rule=rule,
                   summary=f"{'rollback to ' + to if rollback else 'swap to ' + setting} requested by {by}: {why}"[:600])
    return {"requested": kind, "setting": setting, "record": sha, "pending": True,
            "note": "The launch line builds, deploys and smoke-tests it; the current version serves until then."}
