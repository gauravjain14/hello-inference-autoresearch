"""Named engine settings of one model, read from a small data file (infra/launcher/deepseek_v41.json, inkling2_mini.json).

    launch(model, gpu, count, topology) -> None when the model has no settings file on these GPUs, else
        {"name", "gate", "env", "engine"}: the environment and the engine config the job starts with

Anything the file holds that is not listed here is an error, so a typing mistake never becomes a setting that silently
does nothing. A setting whose gate has not passed is refused with the reason."""
from __future__ import annotations

import json
import re
from pathlib import Path

FILES = (Path(__file__).parent / "deepseek_v41.json", Path(__file__).parent / "inkling2_mini.json")
KEYS = {"gate", "gate_facts", "from", "layout", "not_used", "env", "engine", "runner", "cp_runner", "scheduler", "decode_turns",
        "superseded", "engine_commits", "label"}  # superseded: earlier from/gate_facts of the same name, kept with why (never
# deleted); engine_commits: the engine commit the gate and load measured, and one with only bit-identical fixes after it
ENGINE = {"context", "max_batch", "chunk", "gmu", "draft_tokens", "prefix_cache", "enable_overlap", "checkpoint_interval",
          "prefix_cache_storage_gb", "prefix_cache_storage_policy"}  # the last two: a host-DRAM prefix tier (resin_worker)
RUNNER = {"swa_replay_mode", "swa_replay_tokens", "mixed_steps", "cp_partition", "cp_min_rows_per_rank", "draft_confidence"}
SCHEDULER = {"max_batch_tokens", "schedule_conservativeness", "mixed_steps", "mixed_decode_cost", "prefill_budget_while_decoding"}
ENV = re.compile(r"(ARC|RESIN)_[A-Z0-9_]+")


class SettingError(ValueError):
    """The settings file can't be used as it is."""


def _only(what: str, got: dict, allowed: set) -> None:
    bad = sorted(set(got) - allowed)
    if bad:
        raise SettingError(f"{what}: unknown {', '.join(bad)}")


def check(data: dict) -> dict:
    """The file's content, checked: every setting, not only the one in use."""
    _only("settings file", data, {"about", "model", "models", "gpu", "count", "layouts", "must_stay_off", "default", "settings"})
    if not data["layouts"] or any(not ({"attn_dp", "cp", "ep"} <= set(x) <= {"attn_dp", "attn_tp", "cp", "ep"}) for x in data["layouts"]):
        raise SettingError("layouts: each one is {attn_dp, cp, ep[, attn_tp]}")
    if data["default"] not in data["settings"]:
        raise SettingError(f"the default setting {data['default']!r} is not in the file")
    for name, s in data["settings"].items():
        _only(name, s, KEYS)
        for part, allowed in (("engine", ENGINE), ("runner", RUNNER), ("cp_runner", RUNNER), ("scheduler", SCHEDULER)):
            _only(f"{name}.{part}", s.get(part) or {}, allowed)
        bad = [k for k, v in (s.get("env") or {}).items() if not ENV.fullmatch(k) or not isinstance(v, str)]
        if bad:
            raise SettingError(f"{name}.env: {', '.join(bad)} is not an ARC_ or RESIN_ name with a text value")
        turns = s.get("decode_turns")
        if turns is not None and not (isinstance(turns, list) and len(turns) == 2 and isinstance(turns[0], int) and turns[0] >= 1
                                      and isinstance(turns[1], bool)):
            raise SettingError(f"{name}.decode_turns: {turns!r} is not [steps, true or false]")
        if not s.get("from"):
            raise SettingError(f"{name}: names no source")
        if s.get("layout") and s["layout"] not in data["layouts"]:
            raise SettingError(f"{name}.layout: {s['layout']} is not one of this model's")
        off = forbidden(data, s.get("env") or {})
        if off:
            raise SettingError(f"{name}.env: {off}")
        both = sorted(set(s.get("not_used") or {}) & set(s.get("env") or {}))
        if both:
            raise SettingError(f"{name}: {', '.join(both)} is listed as not used and is also set")
    return data


def forbidden(data: dict, env: dict) -> str | None:
    """Why this environment may not run this model (a switch that must stay off), or None."""
    for k, bad in (data.get("must_stay_off") or {}).items():
        if k in env and (bad == "*" or env[k] == bad):
            return f"{k}={env[k]} must stay off for {data['model']}"
    return None


def find(model: str, gpu: str, count: int) -> dict | None:
    want = model.strip().lower()
    for f in FILES:
        d = json.loads(f.read_text())
        aliases = {d["model"].lower(), *(str(x).lower() for x in (d.get("models") or []))}
        if want in aliases and d["gpu"] == gpu.upper() and int(d["count"]) == int(count):
            return check(d)  # only its own model depends on it: a mistake in this file never stops another model
    return None


def refusal(model: str, gpu: str, gpus: int, per_engine: int, topology: dict, name: str | None = None,
            gate_waiting_ok: bool = False) -> str | None:
    """Why this model may not start on this many GPUs with this split, or None. A model with no settings file has no rule
    here. name: a named setting of the file (a benchmark of it); default, the one in use."""
    try:
        d = find(model, gpu, per_engine)
    except (SettingError, KeyError, ValueError) as e:  # a broken file refuses its model; it never breaks the plan
        return f"the model's settings file can't be used: {e}"
    if d is None:
        return None
    name = name or d["default"]
    if name not in d["settings"]:
        return f"no setting {name!r}; there are: {', '.join(d['settings'])}"
    gate = d["settings"][name].get("gate")
    # gate_waiting_ok: a fixed-benchmark load of a setting whose gate is still running (ported from
    # lane-fixedbench-combined 866f3dc); its point is not counted until the gate passes (job.py job_resin)
    if gate != "passed" and not (gate_waiting_ok and gate == "waiting"):
        return f"setting {name!r} has not passed its gate (gate: {gate!r})"
    if gpus != per_engine:
        return f"{gpus // per_engine} engine copies: {d['model']} was only ever run as one copy on {d['count']} GPUs"
    got = {k: int(topology.get(k) or 1) for k in ("attn_dp", "attn_tp", "cp", "ep")}
    own = d["settings"][name].get("layout")
    allowed = [{**{"attn_tp": 1}, **x} for x in ([own] if own else d["layouts"])]  # a setting gated on one split runs on that split only
    if got not in allowed:
        ok = "; ".join(f"attn_dp {x['attn_dp']}, attn_tp {x['attn_tp']}, cp {x['cp']}, ep {x['ep']}" for x in allowed)
        return f"the split attn_dp {got['attn_dp']}, attn_tp {got['attn_tp']}, cp {got['cp']}, ep {got['ep']} is not one of this model's ({ok})"
    return None


def row_split(model: str, gpu: str, count: int | None) -> bool:
    """Whether the setting in use runs with one prompt's rows split over the GPUs (the plan then offers that split)."""
    try:
        d = find(model, gpu, count) if count else None
    except (SettingError, KeyError, ValueError):
        return False
    return bool(d and int((d["settings"][d["default"]].get("layout") or {}).get("cp") or 1) > 1)


def topology(model: str, gpu: str, count: int, preset: dict, name: str | None = None) -> dict:
    """The split a run with no planned layout starts with: the setting's own (name, else the one in use), else the
    preset's."""
    d = find(model, gpu, count)
    own = (d["settings"][name or d["default"]].get("layout") if d and (name or d["default"]) in d["settings"] else None) or {}
    return {**preset, **({"attn_tp": 1} if own else {}), **own}


def launch(model: str, gpu: str, count: int, topology: dict | None = None, name: str | None = None,
           show: bool = False) -> dict | None:
    """show: only to look at (a dry run): a setting that waits for its gate is returned instead of refused."""
    d = find(model, gpu, count)
    if d is None:
        return None
    name = name or d["default"]
    if name not in d["settings"]:
        raise SettingError(f"no setting {name!r}; there are: {', '.join(d['settings'])}")
    s = d["settings"][name]
    if s.get("gate") != "passed" and not show:
        raise SettingError(f"setting {name!r} has not passed its gate (gate: {s.get('gate')!r})")
    runner = {**(s.get("runner") or {}), **((s.get("cp_runner") or {}) if int((topology or {}).get("cp") or 1) > 1 else {})}
    extra = {k: v for k, v in (("runner_options", runner), ("scheduler", s.get("scheduler") or {}),
                               ("decode_turns", s.get("decode_turns"))) if v}
    return {"name": name, "gate": s["gate"], "env": dict(s.get("env") or {}), "engine": {**(s.get("engine") or {}), **extra}}
