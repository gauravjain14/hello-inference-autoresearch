"""The "built but off" audit (the lead, 2026-12-04 02:47): every RESIN_* switch the engine declares that no gated named
setting turns on, with its measured effect when a record holds one, raised as a candidate lever. DeepSeek's PDL
(RESIN_M_PDL) was built and off in every setting, and nothing in the app noticed.

    python -m arc.switch_audit --model deepseek-ai/DeepSeek-V4.1-Flash

A switch: a RESIN_* name the engine's own source (not its tests, scripts or deploy files) reads, with a value that turns
it on: from a declared default ("RESIN_X", "0") (on = "1"), a comparison with "1", or the source's own text
`RESIN_X=<value>`. Off: its default is off (declared "0", or unset). It belongs to a model when it is read only under that
model's directory, else to every model. A gated setting is one whose gate passed (infra/launcher/<model>.json); a switch
the settings file lists under must_stay_off is reported apart, never raised.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NAME = re.compile(r"RESIN_[A-Z0-9_]*[A-Z0-9]")
SKIP_DIRS = ("tests", "scripts", "deploy", "benches", "examples")
TUPLE = re.compile(r'(?:"(\w+)":\s*)?\("(RESIN_[A-Z0-9_]+)",\s*"([01])"\)')
CMP = re.compile(r'(RESIN_[A-Z0-9_]+)"\)?[^\n;]{0,80}?(?:==|!=)\s*"(1|0|true|on)"')
ASSIGN = re.compile(r"\b(RESIN_[A-Z0-9_]+)=(\w+)")
CONST = re.compile(r'^(\w+) = "(RESIN_[A-Z0-9_]+)"', re.M)  # FAR_FA = "RESIN_INKLING_FAR_FA", then environ.get(FAR_FA)
MODE = re.compile(r'environ\.get\(\s*"(RESIN_[A-Z0-9_]+)",\s*([^)\n]+?)\s*\)')  # a value with a computed default
# RESIN_* names the engine reads that are not feature switches: identity stamps, paths, telemetry, a debug override, and
# Metal preprocessor macros (the registry test, arc/tests/test_registry_switches.py, lists every other one)
NOT_SWITCHES = {
    "RESIN_ENGINE_COMMIT": "telemetry stamp: the engine commit a record came from",
    "RESIN_SETTINGS_ID": "telemetry stamp: the named setting a record came from",
    "RESIN_REQUEST_LOG": "a file path for the HTTP request log",
    "RESIN_ENGRAM_HOST_DIR": "a directory for DeepSeek's host engram tables",
    "RESIN_V41_INFERENCE_OVERRIDES": "a JSON override of DeepSeek's inference config for experiments, not a setting",
    "RESIN_ATTENTION_BODY": "a Metal preprocessor macro in the MLX attention source, not an environment variable",
    "RESIN_RELATIVE_BIAS": "a Metal preprocessor macro in the MLX attention source, not an environment variable",
}
TELEMETRY = "RESIN_TELEMETRY"  # the telemetry recorder's own settings (on/off, directory, rotation, sampling)
MODEL_DIRS = {"deepseek_v41": "deepseek-ai/DeepSeek-V4.1-Flash", "inkling2": "thinkingmachines/Inkling-2-Mini"}
LEVER = "turn on {name} (built, off in every gated setting)"


def _files(engine: Path):
    for f in sorted(list(engine.rglob("*.py")) + list(engine.rglob("*.rs"))):
        rel = f.relative_to(engine)
        if any(p in SKIP_DIRS for p in rel.parts) or f.name.startswith("test_"):
            continue
        yield f, rel


def declared(engine: Path) -> dict[str, dict]:
    """Each switch: its default, the value that turns it on, the files that read it (file:line), and the model(s)."""
    out: dict[str, dict] = {}
    for f, rel in _files(engine):
        text = f.read_text(errors="replace")
        if f.suffix == ".rs" and "#[cfg(test)]" in text:
            text = text.split("#[cfg(test)]", 1)[0]  # a crate's test module names switches only to set them
        lines = text.splitlines()
        for i, ln in enumerate(lines, 1):
            for n in set(NAME.findall(ln)):
                d = out.setdefault(n, {"name": n, "default": None, "on": None, "where": [], "models": set(),
                                       "about": None, "alias": None})
                if len(d["where"]) < 6:
                    d["where"].append(f"{rel}:{i}")
                d["models"].add(next((m for k, m in MODEL_DIRS.items() if k in rel.parts), "*"))
                if d["about"] is None and ("#" in ln or "//" in ln or '"""' in ln):
                    d["about"] = ln.strip()[:240]
        for m in TUPLE.finditer(text):
            d = out.get(m.group(2))
            if d:
                d["default"], d["on"] = m.group(3), ("1" if m.group(3) == "0" else "0")
                d["alias"] = d["alias"] or m.group(1)  # the engine's own short name for it (lane_m's "pdl")
        for m in CMP.finditer(text):
            d = out.get(m.group(1))
            if d and d["on"] is None:
                d["on"] = "1" if m.group(2) in ("1", "true", "on") else d["on"]
        for m in ASSIGN.finditer(text):
            d = out.get(m.group(1))
            if d and d["on"] is None and m.group(2) not in ("0", "off", "false"):
                # a one-letter placeholder (RESIN_X=n: a count) is a value the setting chooses, not a literal
                d["on"] = "(a value)" if re.fullmatch(r"[a-z]", m.group(2)) else m.group(2)
        for const, n in CONST.findall(text):
            d = out.get(n)
            m = re.search(rf"environ\.get\({const}\)\s*==\s*\"(\w+)\"", text)
            if d and d["on"] is None and m:
                d["on"] = m.group(1)
        for m in MODE.finditer(text):
            d = out.get(m.group(1))
            if d and d["on"] is None and not m.group(2).strip().startswith(('"0"', '"1"', '""')):
                d["on"], d["default"] = "(a value)", m.group(2).strip()[:80]
    for d in out.values():
        d["models"] = sorted(d["models"])
        if d["default"] is None and d["on"] is not None:
            d["default"] = "unset"
    return {k: v for k, v in out.items() if v["on"] is not None and k not in NOT_SWITCHES
            and not k.startswith(TELEMETRY)}


def settings(root: Path) -> dict[str, dict]:
    """model -> {settings: {name: {gate, env}}, must_stay_off, file}."""
    out = {}
    for f in sorted((root / "infra" / "launcher").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("model"):
            out[d["model"]] = {"settings": {k: {"gate": v.get("gate"), "env": dict(v.get("env") or {})}
                                            for k, v in (d.get("settings") or {}).items() if isinstance(v, dict)},
                               "must_stay_off": dict(d.get("must_stay_off") or {}), "file": str(f.relative_to(root))}
    return out


def _is_on(v, on) -> bool:
    return v is not None and (str(v) == str(on) or (on == "1" and str(v).lower() in ("1", "true", "on")))


def effects(name: str, root: Path, kb_findings: list | None = None, alias: str | None = None) -> list[dict]:
    """Records that measured the switch: KB findings naming it (or its short name, e.g. lane_m's "pdl", as a word), and
    lines naming it with a number in the docs that name the switch itself."""
    out = []
    word = re.compile(rf"\b{re.escape(alias)}\b", re.I) if alias and len(alias) >= 3 else None
    hit = lambda t: name in t or (word is not None and word.search(t) is not None)  # noqa: E731
    for f in kb_findings or []:
        if hit(json.dumps({"claim": f.get("claim"), "evidence": f.get("evidence")})):
            out.append({"kb": f.get("id"), "claim": str(f.get("claim"))[:300], "date": f.get("date")})
    for d in sorted((root / "docs").glob("*.md")):
        text = d.read_text(errors="replace")
        if name not in text:
            continue
        for i, ln in enumerate(text.splitlines(), 1):
            if hit(ln) and re.search(r"\d+(\.\d+)?\s*(ms|%|us|tok/s|x\b)", ln):
                out.append({"doc": f"docs/{d.name}:{i}", "line": ln.strip()[:300]})
    return out[:8]


def _kb(root: Path) -> list[dict]:
    rows = []
    for p in [root / "arc" / "kb" / "seed.jsonl"]:
        if p.exists():
            rows += [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    try:
        from arc.kb.store import store_path
        sp = store_path()
        if sp.exists():
            for ln in sp.read_text().splitlines():
                try:
                    rows.append(json.loads(ln)["rec"])
                except (ValueError, KeyError):
                    continue
    except Exception:  # noqa: BLE001 - the audit runs without the shared store
        pass
    return rows


def lane_of(name: str) -> str:
    if "SPEC" in name:
        return "specdec"
    if any(k in name for k in ("ATTENTION", "FAR_", "SHEAR", "BIAS")):
        return "kernels"
    if "STACK_" in name:
        return "sched"
    if any(k in name for k in ("_M_", "_KF_", "PDL", "FUSED")):
        return "step"
    return "runtime"


def audit(model: str, root: Path) -> dict:
    """The switches of `model` that are off by default and that no gated setting turns on, with their measured effects;
    the ones a gated setting turns on; the ones that must stay off."""
    decl = declared(root / "engine" / "resin")
    st = settings(root).get(model) or {"settings": {}, "must_stay_off": {}, "file": None}
    gated = {k: v for k, v in st["settings"].items() if v["gate"] == "passed"}
    kbf = _kb(root)
    off, on_somewhere, must = [], [], []
    for n, d in sorted(decl.items()):
        if not ({"*", model} & set(d["models"])):
            continue
        if d["default"] not in ("0", "unset"):
            continue  # on by default
        if n in st["must_stay_off"]:
            must.append({"name": n, "why": st["must_stay_off"][n]})
            continue
        turned = sorted(k for k, v in gated.items() if _is_on(v["env"].get(n), d["on"]))
        tried = sorted(k for k, v in st["settings"].items() if _is_on(v["env"].get(n), d["on"]) and k not in gated)
        row = {**d, "gated_settings_on": turned, "ungated_settings_on": tried,
               "effects": effects(n, root, kbf, d.get("alias")), "lane": lane_of(n)}
        (on_somewhere if turned else off).append(row)
    return {"model": model, "settings_file": st["file"], "gated": sorted(gated), "built_but_off": off,
            "on_in_a_gated_setting": [r["name"] for r in on_somewhere], "must_stay_off": must}


def propose(model: str, record, read, root: Path) -> list[str]:
    """Each built-but-off switch as a candidate lever (once): lever_proposed, source audit:built_but_off."""
    a = audit(model, root)
    have = {r.get("lever") for r in read("levers") if r.get("kind") == "lever_proposed"}
    out = []
    for r in a["built_but_off"]:
        lever = LEVER.format(name=r["name"])
        if lever in have:
            continue
        eff = "; ".join(e.get("claim") or e.get("line") or "" for e in r["effects"][:3]) or "not measured"
        record("levers", {"kind": "lever_proposed", "lever": lever, "lane": r["lane"], "phase": None, "regime": None,
                          "est_gain_pct": None, "status": "proposed", "source": "audit:built_but_off",
                          "targets": {f"config:{r['name']}": ""},
                          "evidence": (f"{r['name']} is read at {', '.join(r['where'][:3])}; default "
                                       f"{r['default']}, on with {r['name']}={r['on']}; no gated setting of "
                                       f"{a['settings_file']} turns it on (gated: {', '.join(a['gated']) or 'none'}"
                                       + (f"; ungated settings that do: {', '.join(r['ungated_settings_on'])}"
                                          if r["ungated_settings_on"] else "") + f"). Source: {r['about'] or '-'}. "
                                       f"Measured effect on record: {eff}")[:1500]})
        out.append(lever)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    res = audit(a.model, Path(__file__).resolve().parents[1])
    for r in res["built_but_off"]:
        r.pop("about", None)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
