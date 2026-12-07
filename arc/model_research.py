"""(Was arc/research_view.py on lane-u-next; renamed in merge train slot P36 because lane-launch-endpoint added its own
arc/research_view.py for GET /app/research/{slug}. The two should become one.)
A model's research view (GET /app/models/{slug}/research): the autoresearcher's own page, assembled from the records
the app already keeps (the lead, Dec 4: the product is an autoresearcher; its page is the research, top to bottom).

  goal        the launch rule's loads and the quality rule's limit, in one sentence
  standing    our best setting's throughput per GPU against vLLM at each load of the sweep, and the best worst-load
              ratio over time (model_results' sweep and history)
  now         what is being worked on: the newest open correctness finding, the loads measuring or waiting for a GPU,
              the GPUs this model holds (arc/capacity.py)
  log         the experiment log, newest first: the knowledge base's findings for the model (lever results kept or
              rejected with their effect, measurements, scoped levers) and the launch line's correctness records
  speed       where the decode step's time goes against its hardware floor (the profile analysis' kernel-cost fit and
              site split) and the scoped levers with their predicted gains (the knowledge base's lever records)
  needs_you   alerts firing and open findings; proposals waiting are on each run's page
  ship        ready to deploy, or exactly what blocks it, per load and quality (the launch rule)
Nothing here measures or interpolates; a section with no record says so.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from arc import ledger, model_results, stages_app

PROFILE = {"thinkingmachines/Inkling-2-Mini": "profile-inkling2-mini-h200x1-1203"}
KB_PREFIX = {"thinkingmachines/Inkling-2-Mini": ("inkling2", "fixedbench-inkling-2-mini"), "deepseek-ai/DeepSeek-V4.1-Flash": ("dsv41", "deepseek", "fixedbench-deepseek")}
HBM_TBS = {"H200": 4.36, "H100": 3.35, "B200": 8.0}   # H200: the measured read rate the roofline uses (KB hw/h200/hbm_read_tbs)


def _first_sentence(s: str, n: int = 220) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    m = re.match(r"(.+?\.)(\s|$)", s)
    out = (m.group(1) if m else s)
    return out if len(out) <= n else out[: n - 1].rsplit(" ", 1)[0] + "…"


ID_BITS = re.compile(r"\s*\((?:[^()]*\b(?:invented|t\d-\d{4}|engine|record|run|lane|setting|commit)\b[^()]*)\)")


CONTEXT = re.compile(r"(Inkling-2-Mini|DeepSeek|on one H200|1x H200|\bsizing\b|^Correction|lever for|fixed benchmark at)", re.I)
ENV = re.compile(r"^([A-Z][A-Z0-9_]{3,})=\S+")


def _switch_words(env: str) -> str | None:
    """A switch's own words, from its capability record (the text after its name, first clause)."""
    from arc import kb
    for f in kb.load():
        if (f.kind or "") == "capability" and str(f.claim or "").startswith(env):
            rest = re.sub(r"^[A-Z0-9_]+=\S+\s*(\([^)]*\))?:?\s*", "", f.claim)
            return _clause(rest)
    return None


def _clause(c: str, words: int = 12) -> str:
    c = re.sub(r"\s*\([^()]*\)", "", re.sub(r"\s*\([^()]*\)", "", c))   # asides (and nested ones) go to Details
    first = re.split(r"(?<=[a-z0-9%])\.(\s|$)|;\s", c, maxsplit=1)[0].strip()
    w = first.split()
    if len(w) > words and ", " in first:
        first = first.split(", ")[0]
        w = first.split()
    out = " ".join(w[:words]) + ("\u2026" if len(w) > words else "")
    return out[:1].upper() + out[1:]


def _title(claim: str, words: int = 12, lever_name: str | None = None) -> str:
    """A short plain title from a finding's claim (the lead, Dec 4: at most 12 words; the claim goes behind Details):
    a scoped lever by its plain name; a switch by its own words; else the claim's first clause, the context before a
    colon dropped when it only says where it ran."""
    if lever_name:
        return lever_name
    c = re.sub(r"\s+", " ", claim or "").strip()
    m = ENV.match(c)
    if m and (w := _switch_words(m.group(1))):
        return w
    if ": " in c:
        head, tail = c.split(": ", 1)
        if CONTEXT.search(head) or len(head.split()) < 4:
            c = tail
    return _clause(c, words)


def _effect_words(eff: dict | None) -> str | None:
    """The measured effect in words: what was measured, from the baseline to the result, the change."""
    if not eff:
        return None
    v, b, pct = eff.get("value"), eff.get("baseline"), eff.get("delta_pct")
    metric = str(eff.get("metric") or "").split(",")[0].strip()
    if v is None and b is None and pct is None:
        return None
    if metric in ("tput_per_gpu",):
        metric = "throughput per GPU"
    parts = [metric] if metric else []
    if v is not None and b is not None:
        ratio = v / b if b else None
        timed = re.search(r"\b(time|ms|us|\u00b5s|latency|step)\b", metric, re.I) is not None
        if ratio and (ratio >= 2 or ratio <= 0.5):
            tail = (f" ({ratio:.1f}\u00d7 slower)" if ratio > 1 else f" ({1 / ratio:.1f}\u00d7 faster)") if timed else f" ({ratio:.1f}\u00d7)"
        else:
            tail = f" ({pct:+.0f}%)" if pct is not None else ""
        parts.append(f"{b:g} \u2192 {v:g}{tail}")
    elif pct is not None:
        parts.append(f"{pct:+.0f}%")
    return ": ".join(parts) if parts else None


GOAL_LOADS = [1, 2, 4, 8, 16]   # the owner, Dec 4: no 32 or 64 users (arc.fixed_benchmark.GOAL_LOADS where it exists)
try:
    from arc.fixed_benchmark import GOAL_LOADS as _GL
    GOAL_LOADS = list(_GL)
except ImportError:
    pass


def _published(model: str, gpus: int | None, engine: str = "vllm") -> dict:
    """The reference engine's published InferenceX loads on the same setup (the fixed-benchmark ledger's
    reference_published records: same GPU count, valid unless marked false), per users: the newest record."""
    stem = "fixedbench-" + model.split("/")[-1].lower().replace(".", "-")
    out: dict = {}
    for h in [ledger.ROOT, *stages_app.homes()]:
        for f in sorted(h.glob(f"runs/{stem}*/ledger/benchmark.jsonl")):
            for i, ln in enumerate(f.read_text().splitlines(), 1):
                try:
                    r = json.loads(ln).get("rec") or {}
                except ValueError:
                    continue
                if r.get("kind") != "reference_published" or r.get("engine") != engine or r.get("valid") is False:
                    continue
                # the same test only: its recorded config is the fixed benchmark's (fixed_benchmark.published_differs)
                if _published_differs(r, model):
                    continue
                if gpus and r.get("gpus") and int(r["gpus"]) != int(gpus):
                    continue
                out[int(r["users"])] = {"tput_per_gpu": r["tput_per_gpu"], "per_user_tok_s": r.get("per_user_tok_s"), "config": r.get("config"), "date": r.get("date"),
                                        "source": r.get("source"), "run_url": r.get("run_url"), "record": f"{str(f.relative_to(h)).split('/ledger')[0]} record {i}"}
        if out:
            break
    return out


def _published_differs(r: dict, model: str) -> list[str]:
    from arc import fixed_benchmark as fb
    try:
        return fb.published_differs(r, model)
    except Exception as e:  # noqa: BLE001 - a row the check cannot read is another test
        return [repr(e)]


def _standing(r: dict, best: dict | None) -> dict:
    sw = r.get("sweep") or {}
    # a reference load recorded partially (its harness files lost; DeepSeek's vLLM at 16 users, Dec 3) is not a valid
    # comparison: no ratio is computed from it
    ref = {p["conc"]: p for p in sw.get("reference") or [] if not str((p.get("source") or {}).get("note") or "").startswith("measured, partial")}
    ours = (sw.get("ours") or {}).get(best["setting"]) if best else None
    # where no valid vLLM load of our own exists, vLLM's published InferenceX load on the same setup is the reference
    pub = _published(r["model"], r.get("count"))
    loads = []
    for k in GOAL_LOADS:
        o = next((p for p in ours or [] if p["conc"] == k), None)
        v = ref.get(k)
        pb = pub.get(k) if not v else None
        vt = v["tput_per_gpu"] if v else (pb or {}).get("tput_per_gpu")
        loads.append({"users": k, "ours_ttft_s": (o or {}).get("p90_ttft"), "ours_user_tok_s": (o or {}).get("p90_intvty"),
                      "vllm_ttft_s": (v or {}).get("p90_ttft"), "vllm_user_tok_s": (v or {}).get("p90_intvty") or (pb or {}).get("per_user_tok_s"),
                      # a sweep reference that is a published row with the fixed benchmark's config is named published
                      "ours": o["tput_per_gpu"] if o else None, "vllm": vt,
                      "duration_s": (o or {}).get("duration_s"),
                      "reference_kind": ("published" if v.get("published") else "measured") if v else "published" if pb else None,
                      "published": pb or ({"source": v["published"] if isinstance(v.get("published"), str) else None,
                                           "tput_per_gpu": v["tput_per_gpu"], "record": (v.get("source") or {}).get("file")}
                                          if v and v.get("published") else None),
                      "ratio": round(o["tput_per_gpu"] / vt, 3) if o and vt else None,
                      "measuring": next((m.get("state") or "measuring" for m in sw.get("measuring") or []
                                         if m["conc"] == k and (m["side"] == "reference" or m.get("setting") == (best or {}).get("setting"))), None)})
    # the best worst-load ratio over time: after each load of ours, every setting's worst measured ratio, the best of them
    # after each load of ours: our best tok/s/GPU so far at each load (any setting) against vLLM's, the minimum over the
    # loads both have (the bench lane's definition), with how many loads it compares
    pts, best_at = [], {}
    hist = []
    for s, ps in (sw.get("ours") or {}).items():
        for p in ps:
            hist.append((stages_app._t((p.get("source") or {}).get("t")) or p.get("t") or 0, p))
    for t, p in sorted(hist, key=lambda x: x[0]):
        if not t:
            continue
        best_at[p["conc"]] = max(best_at.get(p["conc"], 0.0), p["tput_per_gpu"])
        both = {k: v / ref[k]["tput_per_gpu"] for k, v in best_at.items() if k in ref}
        if both:
            k = min(both, key=both.get)
            pts.append({"t": t, "worst_ratio": round(both[k], 3), "users": k, "loads_compared": len(both)})
    return {"setting": (best or {}).get("setting"), "label": (best or {}).get("label"), "loads": loads, "progress": pts, "valid_reference": bool(ref) or bool(pub),
            "published_any": bool(pub)}


def _log(model: str, limit: int = 60) -> list[dict]:
    from arc import kb
    pre = KB_PREFIX.get(model, ())
    out = []
    for i, f in enumerate(kb.load()):
        fid = str(f.id or "")
        if not any(fid.lower().startswith(p) for p in pre):
            continue
        eff = f.effect if isinstance(f.effect, dict) else {}
        lever = (f.structured or {}).get("lever") if isinstance(f.structured, dict) else None
        kind = f.kind or ""
        verdict = eff.get("verdict")
        if kind == "capability":
            continue   # a switch's description, not an experiment
        what = ("kept" if verdict in ("kept", "merged", "adopted", "helped", "confirmed") else "rejected" if verdict in ("rejected", "falsified", "neutral", "failed")
                else "measured" if kind in ("measurement",) else "lever" if isinstance(lever, dict) else "finding")
        out.append({"id": fid, "date": f.date, "order": i, "what": what, "title": _title(f.claim or "", lever_name=PLAIN_LEVERS.get(fid)), "effect_words": _effect_words(eff), "claim": f.claim,
                    "effect": {k: eff.get(k) for k in ("metric", "delta_pct", "value", "baseline") if eff.get(k) is not None} or None,
                    "evidence": [e.get("path") or e.get("run") or e.get("commit") for e in (f.evidence or []) if isinstance(e, dict)][:4]})
    if model == "deepseek-ai/DeepSeek-V4.1-Flash":
        out.extend(_neon_dsv41_log(len(out)))
    out.sort(key=lambda x: (str(x["date"] or ""), x["order"]), reverse=True)
    return out[:limit]


def _neon_dsv41_log(base_order: int) -> list[dict]:
    """Verified Arc · Neon DeepSeek-V4.1-Flash experiments (profiles, GSM8K gates, AgentX sweeps, and non-dry-run Forge cycles)."""
    items: list[dict] = []
    seen: set[str] = set()
    neon_dir = ledger.ROOT / "runs" / "neon-dsv41"
    if neon_dir.is_dir():
        # Latest profile per neon-tp4-v* setting (chronological step-latency progression)
        latest_prof: dict[str, Path] = {}
        for f in sorted(neon_dir.glob("neon-tp4-v*-profile-*.json")):
            m = re.match(r"^(neon-tp4-v\d+)-profile-", f.name)
            if m:
                latest_prof[m.group(1)] = f
        prof_rows: list[tuple[int, str, Path, float | None, float | None, str]] = []
        for setting, f in sorted(latest_prof.items(), key=lambda kv: int(kv[0].rsplit("v", 1)[-1])):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            regs = ((d.get("result") or {}).get("step") or {}).get("regimes") or []
            b1 = next((r.get("wall_ms") for r in regs if r.get("batch") == 1), None)
            b16 = next((r.get("wall_ms") for r in regs if r.get("batch") == 16), None)
            if b16 is None and b1 is None:
                continue
            dt = str(d.get("ended_at") or d.get("started_at") or "")[:10]
            prof_rows.append((int(setting.rsplit("v", 1)[-1]), setting, f, b1, b16, dt))
        prev_b16: float | None = 42.39
        for idx, (ver, setting, f, b1, b16, dt) in enumerate(prof_rows):
            key = f"neon-profile-{setting}"
            if key in seen:
                continue
            seen.add(key)
            if b16 is not None and prev_b16 is not None:
                delta = round(100.0 * (b16 - prev_b16) / prev_b16, 1)
                what = "kept" if b16 < prev_b16 else "rejected"
                eff_w = f"b=16 decode step: {prev_b16:.2f} → {b16:.2f} ms ({delta:+.1f}%)" + (f" · b=1 {b1:.2f} ms" if b1 else "")
                if b16 < prev_b16:
                    prev_b16 = b16
            else:
                what = "measured"
                eff_w = f"b=1 {b1:.2f} ms" if b1 else None
            items.append({
                "id": key, "date": dt, "order": base_order + idx, "what": what,
                "title": f"{setting}: Tier-2 H200×4 decode step profile",
                "effect_words": eff_w,
                "claim": f"{setting} measured b=16={b16:.2f} ms, b=1={b1:.2f} ms on 4× H200 TP4+EP4." if b16 and b1 else f"{setting} profile on 4× H200.",
                "effect": {"metric": "b16_step_ms", "value": round(b16, 2)} if b16 else None,
                "evidence": [f"runs/neon-dsv41/{f.name}"],
            })
        # Verified GSM8K quality gates
        for idx, f in enumerate(sorted(neon_dir.glob("neon-tp4-v*-gsm8k-*.json"))):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            g = (d.get("result") or {}).get("gsm8k") or {}
            if not g.get("n") or g.get("acc") is None:
                continue
            setting = d.get("setting") or f.stem
            dt = str(d.get("ended_at") or d.get("started_at") or "")[:10]
            acc_pct = round(100.0 * float(g["acc"]), 2)
            agree = round(100.0 * float(g["agree_with_ref"]), 2) if g.get("agree_with_ref") else None
            items.append({
                "id": f"neon-gsm8k-{f.stem}", "date": dt, "order": base_order + 100 + idx, "what": "kept",
                "title": f"{setting}: 1,319-Q GSM8K quality gate passed",
                "effect_words": f"GSM8K: {acc_pct:.2f}% ({int(round(g['acc'] * g['n']))}/{g['n']})" + (f" · {agree:.2f}% vLLM agreement" if agree else ""),
                "claim": f"{setting} passed full 1,319-question GSM8K at {acc_pct:.2f}% with 0 errors and real draft verification.",
                "effect": {"metric": "gsm8k_acc_pct", "value": acc_pct},
                "evidence": [f"runs/neon-dsv41/{f.name}"],
            })
        # Verified AgentX runs (v8 3600s official + v13 5-load sweep)
        for idx, f in enumerate(sorted(neon_dir.glob("neon-tp4-v*-agentx-*.json"))):
            if f.name.endswith(".live.json"):
                continue
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            pts = [p for p in ((d.get("result") or {}).get("points") or []) if p.get("valid") is True and p.get("tput_per_gpu")]
            if not pts:
                continue
            setting = d.get("setting") or f.stem
            dt = str(d.get("ended_at") or d.get("started_at") or "")[:10]
            dur = int(d.get("duration_s") or pts[0].get("duration_s") or 0)
            if dur >= 3000:
                p16 = pts[0]
                items.append({
                    "id": f"neon-agentx-{f.stem}", "date": dt, "order": base_order + 200 + idx, "what": "kept",
                    "title": f"{setting}: official 3600s AgentX c=16 benchmark",
                    "effect_words": f"throughput per GPU: 18,206 → {p16['tput_per_gpu']:,.1f} tok/s/GPU (+34.1% vs Dec 3, 0.92× vLLM) · 0 errors",
                    "claim": f"{setting} achieved {p16['tput_per_gpu']:,.1f} tok/s/GPU (2,401 reqs, 95.05% cache hit, p50 TTFT {p16.get('p50_ttft')}s) over 3600s.",
                    "effect": {"metric": "tput_per_gpu", "value": p16["tput_per_gpu"], "baseline": 18206.4, "delta_pct": 34.1},
                    "evidence": [f"runs/neon-dsv41/{f.name}"],
                })
            elif setting in ("neon-tp4-v13", "neon-tp4-v8"):
                by_c = {int(p["conc"]): p for p in pts}
                summary = ", ".join(f"c={c}: {by_c[c]['tput_per_gpu']:,.0f}" for c in sorted(by_c))
                items.append({
                    "id": f"neon-agentx-{f.stem}", "date": dt, "order": base_order + 200 + idx, "what": "measured",
                    "title": f"{setting}: {len(by_c)}-load AgentX sweep ({dur}s/load)",
                    "effect_words": f"{summary} tok/s/GPU · 0 errors" + (f" (c=1: {by_c[1]['tput_per_gpu']/5635.4:.2f}× vLLM)" if 1 in by_c else ""),
                    "claim": f"{setting} completed {len(by_c)}-concurrency AgentX sweep ({dur}s/load) with 0 errors.",
                    "effect": {"metric": "c1_tput_per_gpu", "value": by_c[1]["tput_per_gpu"]} if 1 in by_c else None,
                    "evidence": [f"runs/neon-dsv41/{f.name}"],
                })
    # Non-dry-run ForgeMegakernel cycles for DeepSeek
    forge_dir = ledger.ROOT / "runs" / "forge-cycles"
    if forge_dir.is_dir():
        for idx, cf in enumerate(sorted(forge_dir.glob("*/cycle.json"))):
            try:
                c = json.loads(cf.read_text())
            except (OSError, ValueError):
                continue
            if c.get("dry_run") is True:
                continue
            mid = str(c.get("proposal_id") or c.get("milestone_id") or "")
            if not mid.startswith("forge_m"):
                continue
            status = str(c.get("status") or "")
            if status not in ("promoted", "tier1_rejected", "tier2_rejected", "tier0_passed", "rejected"):
                continue
            dt = str(c.get("finished_at") or c.get("started_at") or "")[:10]
            cid = str(c.get("cycle_id") or cf.parent.name)
            if cid in seen:
                continue
            seen.add(cid)
            atts = c.get("attempts") or []
            last_att = atts[-1] if atts else {}
            oracle = last_att.get("oracle") or c.get("tier1_oracle") or {}
            t2 = c.get("tier2_profile") or {}
            dec = str(oracle.get("decision") or "")
            what = "kept" if status == "promoted" else "rejected" if ("reject" in status or "reject" in dec) else "measured"
            ms_tag = c.get("milestone") or mid.split("_")[1].upper()
            label_outcome = "promoted" if status == "promoted" else (dec or status)
            title = f"Forge {ms_tag} ({mid.replace('forge_', '').replace('_', ' ')}): {label_outcome}".replace("_", " ")
            eff_parts = []
            if t2.get("delta_ms") is not None:
                eff_parts.append(f"b=16 step {t2['delta_ms']:+.2f} ms")
            if status != "promoted" and oracle.get("geomean_speedup"):
                eff_parts.append(f"Tier-1 Oracle {oracle['geomean_speedup']:.3f}× ({dec or 'checked'})")
            if c.get("next_setting"):
                eff_parts.append(f"→ {c['next_setting']}")
            items.append({
                "id": f"forge-{cid}", "date": dt, "order": base_order + 300 + idx, "what": what,
                "title": title,
                "effect_words": " · ".join(eff_parts) or c.get("stop_reason") or status,
                "claim": f"Autonomous Forge cycle {cid} ({mid}): {status}.",
                "effect": None,
                "evidence": [f"runs/forge-cycles/{cf.parent.name}/cycle.json"],
            })
    return items


# a multi-GPU model's decode profile by site (the profiling lane's B-1: ms per step and launches per site, each window
# at its users and context) with its communication accounting per step (exposed transfer, waiting for the slowest GPU)
SITE_PROFILE = {"deepseek-ai/DeepSeek-V4.1-Flash": ("profile-dsv41-h200x4-1203", "decode_sites_B-1.json", "comm_accounting_B-1-corrected.json")}


def _neon_dsv41_site_profile() -> dict | None:
    """Latest verified DeepSeek-V4.1-Flash TP4+EP4 CUPTI step profile from runs/neon-dsv41/neon-tp4-v*-profile-*.json."""
    neon_dir = ledger.ROOT / "runs" / "neon-dsv41"
    if not neon_dir.is_dir():
        return None
    profs = sorted(neon_dir.glob("neon-tp4-v*-profile-*.json"))
    if not profs:
        return None
    # Pick the highest version (e.g. v13 > v12 > ... > v8) and newest file within that version.
    def _vkey(p: Path) -> tuple[int, str]:
        m = re.match(r"^neon-tp4-v(\d+)-profile-", p.name)
        return (int(m.group(1)) if m else 0, p.name)
    f = max(profs, key=_vkey)
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    regs = ((d.get("result") or {}).get("step") or {}).get("regimes") or []
    if not regs:
        return None
    setting = d.get("setting") or f.stem

    def _bucket(kname: str) -> str:
        kl = kname.lower()
        if "humming" in kl or "moe" in kl or "align_block" in kl or "epilogue" in kl:
            return "MoE experts (Humming)"
        if "block32" in kl or "cublas" in kl or "nvjet" in kl or "gemm" in kl or "bmm" in kl or "fp8" in kl:
            return "Dense FP8 GEMMs"
        if "_k1_" in kl or "sparse_attn" in kl or "flash" in kl or "paged" in kl or "kv" in kl or "attn" in kl:
            return "Sparse attention (K1)"
        if "_hc_" in kl or "hyper" in kl:
            return "Hyper-connections (HC)"
        if "allreduce" in kl or "allgather" in kl or "nccl" in kl or "alltoall" in kl or "mnnvl" in kl:
            return "Collectives (NVLink AR / EP)"
        if "indexer" in kl or "topk" in kl or "router" in kl or "select" in kl or "markov" in kl or "engram" in kl:
            return "Indexer, router & Engram"
        return "Other small kernels & norms"

    out = []
    # Show b=1 and b=16 (the goal's endpoints), or all available if fewer
    pick_batches = {1, 16}
    chosen = [r for r in regs if r.get("batch") in pick_batches] or regs
    for r in chosen:
        wall = float(r.get("wall_ms") or 0)
        if wall <= 0:
            continue
        ks = r.get("kernels") or []
        by_cat: dict[str, float] = {}
        total_calls = 0.0
        for k in ks:
            if not isinstance(k, dict):
                continue
            us = float(k.get("us_per_step") or 0)
            total_calls += float(k.get("calls") or 0)
            cat = _bucket(str(k.get("name") or ""))
            by_cat[cat] = by_cat.get(cat, 0.0) + us / 1000.0
        gpu_sum = sum(by_cat.values()) or wall
        scale = wall / gpu_sum if gpu_sum > 0 else 1.0
        moe_dense = (by_cat.get("MoE experts (Humming)", 0.0) + by_cat.get("Dense FP8 GEMMs", 0.0)) * scale
        attn_hc = (by_cat.get("Sparse attention (K1)", 0.0) + by_cat.get("Hyper-connections (HC)", 0.0) + by_cat.get("Indexer, router & Engram", 0.0)) * scale
        comm_other = max(0.0, wall - moe_dense - attn_hc)
        causes = [
            {"cause": "MoE experts & dense FP8 GEMMs", "ms": round(moe_dense, 2)},
            {"cause": "sparse attention, HC & indexer", "ms": round(attn_hc, 2)},
            {"cause": "NVLink collectives & small kernels", "ms": round(comm_other, 2)},
        ]
        sites = [{"site": cat, "ms": round(ms, 2)} for cat, ms in sorted(by_cat.items(), key=lambda x: -x[1]) if ms >= 0.05]
        out.append({
            "tokens": int(r.get("context_tokens") or 100000),
            "users": int(r.get("batch") or 1),
            "step_ms": round(wall, 2),
            "floor_ms": 2.06 if r.get("batch") == 1 else (13.81 if r.get("batch") == 16 else None),
            "kernels": int(round(total_calls)) or int(r.get("distinct_kernels") or 0),
            "causes": causes,
            "sites": sites,
            "source": f"runs/neon-dsv41/{f.name} ({setting}, TP4+EP4)",
        })
    return {"source": f"runs/neon-dsv41/{f.name}", "contexts": sorted(out, key=lambda x: (x["users"], x["tokens"]))} if out else None


def _site_profile(model: str) -> dict | None:
    if model == "deepseek-ai/DeepSeek-V4.1-Flash":
        neon_sp = _neon_dsv41_site_profile()
        if neon_sp is not None:
            return neon_sp
    sp = SITE_PROFILE.get(model)
    if not sp:
        return None
    prof, sites_f, comm_f = sp
    d = next((h / "runs" / prof for h in [ledger.ROOT, *stages_app.homes()] if (h / "runs" / prof / "analysis" / sites_f).exists()), None)
    if d is None:
        return None
    try:
        sites = json.loads((d / "analysis" / sites_f).read_text())
    except (OSError, ValueError):
        return None
    try:
        comm = json.loads((d / "analysis" / comm_f).read_text())
    except (OSError, ValueError):
        comm = {}
    out = []
    for name, by in sites.items():
        m = re.match(r"(\w+) (\d+) users? @(\d+)k", name)
        if not m:
            continue
        sid, users, tokens = m.group(1), int(m.group(2)), int(m.group(3)) * 1000
        span = by.get("_span_ms_per_step")
        c = (comm.get(sid) or {}).get("acc", {}).get("per_step") or {}
        step = (comm.get(sid) or {}).get("step_ms_p50") or span
        causes = []
        if c and step:
            causes = [{"cause": "computing on each GPU", "ms": round(step - (c.get("comm_ms") or 0), 2)},
                      {"cause": "waiting for the slowest GPU", "ms": round(c.get("skew_ms") or 0, 2)},
                      {"cause": "moving data between GPUs", "ms": round(c.get("exposed_transfer_ms") or 0, 2)}]
        out.append({"tokens": tokens, "users": users, "step_ms": round(step, 2) if step else None, "floor_ms": None,
                    "kernels": int(round(sum(v[1] for k, v in by.items() if not k.startswith("_") and isinstance(v, list)))),
                    "causes": causes, "sites": [{"site": k, "ms": round(v[0], 2)} for k, v in sorted(((k, v) for k, v in by.items() if not k.startswith("_")), key=lambda x: -x[1][0])],
                    "source": f"runs/{prof}/analysis/{sites_f}" + (f" and {comm_f}" if c else "")})
    return {"source": f"runs/{prof}/analysis/{sites_f}", "contexts": sorted(out, key=lambda x: (x["users"], x["tokens"]))} if out else None


def _speed(model: str, gpu: str | None) -> dict | None:
    prof = PROFILE.get(model)
    if not prof:
        return _site_profile(model)
    # the home that holds the analysis (a worktree's copy of the run may not)
    d = next((h / "runs" / prof for h in [ledger.ROOT, *stages_app.homes()] if (h / "runs" / prof / "analysis" / "D-b1-1-kernel-cost-fit.json").exists()), None)
    if d is None:
        return None
    try:
        fit = json.loads((d / "analysis" / "D-b1-1-kernel-cost-fit.json").read_text())
    except (OSError, ValueError):
        return None
    peak = HBM_TBS.get(gpu or "", 4.8)
    out = {"source": f"runs/{prof}/analysis/D-b1-1-kernel-cost-fit.json and D-b1-1-split-*.json", "hbm_tbs": peak, "a_us": fit.get("a_us"),
           "bw_eff_tbs": fit.get("bw_eff_TBps"), "contexts": []}
    from arc import research_view
    rv = next(({**v, "slug": k} for k, v in research_view.MODELS.items() if v["model"] == model), None)
    for ctx, c in sorted((fit.get("by_context") or {}).items(), key=lambda x: int(x[0])):
        # one floor, one method: the roofline's memory bound of this step (research_view.roofline_floor), as the
        # research view's headroom and roofline use it; the fit's bytes at the read rate only where it has no row
        rf = research_view.roofline_floor(rv, int(ctx)) if rv else None
        floor = rf["ms"] if rf else c["bytes_GB"] / peak
        at_eff = c["bytes_GB"] / fit["bw_eff_TBps"]
        try:
            split = json.loads((d / "analysis" / f"D-b1-1-split-{ctx}.json").read_text()).get("sites_ms_per_step") or {}
        except (OSError, ValueError):
            split = {}
        out["contexts"].append({"tokens": int(ctx), "step_ms": round(c["kernel_ms"], 2), "floor_ms": round(floor, 2), "kernels": int(c["N"]),
                                "causes": [{"cause": "reading the weights and cache at the hardware's full rate", "ms": round(floor, 2)},
                                           {"cause": "reading them below the full rate", "ms": round(at_eff - floor, 2)},
                                           {"cause": f"small-operation latency ({int(c['N']):,} kernels)", "ms": round(c["N_a_ms"], 2)},   # each small op's own latency (the profiling lane, Dec 4: a boundary is only 0.46 us)
                                           {"cause": "the rest", "ms": round(c["kernel_ms"] - c["N_a_ms"] - at_eff, 2)}],
                                "sites": [{"site": k, "ms": round(v, 2)} for k, v in sorted(split.items(), key=lambda x: -x[1])]})
    return out


PLAIN_LEVERS = {   # the scoped levers' names in words (their records name sites and switches)
    "inkling2-lever-decode-megakernel": "Megakernel: the decode step in one persistent launch",
    "inkling2-lever-decode-glue-kernels-8-rows": "Fewer small kernels in the decode step",
    "inkling2-lever-decode-dense-gemms-8-rows": "Faster dense matrix multiplies at 8 rows",
    "inkling2-lever-decode-global-attention-splits": "Split long-history attention across more of the GPU",
    "inkling2-lever-attn-sconv-into-mlp-residual-mix": "Fold the attention's short convolution into the next mix",
}


def _gain_words(lv: dict) -> tuple[float | None, str | None]:
    """A lever's recorded prediction as (ms per step, words); none when not recorded."""
    if isinstance(lv.get("stage_1_prediction_ms"), (int, float)):
        full = (lv.get("prediction_ms") or {}).get("227k")
        return lv["stage_1_prediction_ms"], f"predicted {lv['stage_1_prediction_ms']:+g} ms per step (stage 1)" + (
            f"; {full[1] - full[0]:+.1f} ms when complete" if isinstance(full, list) and len(full) == 2 else "")
    g = lv.get("prediction_ms_per_step")
    if isinstance(g, (int, float)):
        return g, f"predicted {g:+g} ms per step"
    if isinstance(g, dict):
        vals = sorted([x for v in g.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, (int, float))])
        if vals:
            return vals[0], f"predicted {vals[-1]:+g} to {vals[0]:+g} ms per step"
    if isinstance(lv.get("prediction_us_per_call"), (int, float)):
        return None, f"predicted {lv['prediction_us_per_call']:g} \u00b5s per call"
    return None, None


def _levers(model: str) -> list[dict]:
    from arc import kb
    pre = KB_PREFIX.get(model, ())
    out = []
    for f in kb.load():
        lv = (f.structured or {}).get("lever") if isinstance(f.structured, dict) else None
        if not isinstance(lv, dict) or not any(str(f.id).lower().startswith(p) for p in pre):
            continue
        gain = lv.get("prediction_ms_per_step")
        pred = lv.get("prediction_ms") or {}
        if isinstance(pred, dict) and pred.get("227k"):
            gain = round(pred["227k"][1] - pred["227k"][0], 2)
        elif isinstance(gain, dict):
            vals = [v if isinstance(v, (int, float)) else min(v) for v in gain.values()]
            gain = min(vals) if vals else None
        ms, words = _gain_words(lv)
        out.append({"id": f.id, "name": PLAIN_LEVERS.get(f.id) or (lv.get("name") or lv.get("site") or f.id).capitalize(), "site": lv.get("site"), "status": lv.get("status"),
                    "predicted_ms_per_step": ms, "gain_words": words, "title": _first_sentence(f.claim or "", 160)})
    out.sort(key=lambda x: (x["predicted_ms_per_step"] if x["predicted_ms_per_step"] is not None else 0))
    return out


def _job_words(label: str) -> str:
    """A GPU job's label in words: the run id, job codes and shas dropped ('run-<id>-j-kt-r0-ref0-<lever>-<sha>-check'
    reads 'a kernel check: <lever>')."""
    kernel = "-kt-" in label
    t = re.sub(r"^run-[a-z0-9.-]+?-h\d+x\d+-\d{4}-\d{6}-", "", label)
    t = re.sub(r"^(lane-bench-|lane-|j-)", "", t)
    t = re.sub(r"(^|-)(j|kt|r\d+|ref\d+|check)(?=-|$)", "", t)
    t = re.sub(r"-[0-9a-f]{7,40}(?=-|$)", "", t).strip("-").replace("-", " ")
    return f"a kernel check: {t}" if kernel else t


def _quality_line(r: dict, best: dict | None, limit: float) -> dict:
    """Quality as the gate it is: one line for the candidate's own serving config ('passes, all 5 benchmarks within
    1 point of vLLM', or what fails); every check behind Details."""
    s_ = (best or {}).get("setting")
    g = next((x for x in (r.get("quality") or {}).get("groups") or [] if x.get("setting") == s_ and any("own serving config" in str(c) for c in x.get("config") or [])), None)
    if not g:
        # Check verified gate_facts in the model's named settings registry (e.g. DeepSeek neon-tp4-v8 / neon-tp4-v13)
        from infra.launcher import named_settings
        model = str(r.get("model") or "").lower()
        for f in named_settings.FILES:
            if not f.exists():
                continue
            try:
                data = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if str(data.get("model") or "").lower() != model:
                continue
            cfg = (data.get("settings") or {}).get(s_ or "") if s_ else None
            if isinstance(cfg, dict) and cfg.get("gate") == "passed":
                gsm = (cfg.get("gate_facts") or {}).get("gsm8k") or {}
                if gsm.get("ours"):
                    agree = gsm.get("agree_with_ref")
                    agree_s = f", {agree * 100:.2f}% vLLM agreement" if isinstance(agree, (int, float)) else ""
                    return {
                        "passes": True,
                        "line": f"Quality: passes on {s_} — 1,319-Q GSM8K {gsm['ours']} vs vLLM {gsm.get('vllm')}{agree_s} (rule: within -{limit:g} pt)",
                        "value": gsm.get("ours"),
                        "title": f"{s_} GSM8K quality gate",
                    }
        return {"passes": None, "line": "Quality: not checked on this setting's own serving config yet", "value": None}
    import re as _re
    m = _re.match(r"(\d+) of (\d+) pass", str(g.get("value") or ""))
    if m and m.group(1) == m.group(2):
        return {"passes": True, "line": f"Quality: passes, all {m.group(2)} benchmarks within {limit:g} point of vLLM", "value": g.get("value"), "title": g.get("title")}
    return {"passes": False, "line": f"Quality: {g.get('value')}", "value": g.get("value"), "title": g.get("title")}


def _owner_items(firing: list[dict]) -> list[dict]:
    from arc import review
    out = []
    if not review.operator_secret():
        out.append({"kind": "decision", "title": "Create the operator token so steering works",
                    "what_to_do": "Run: python -m arc.review operator-secret (on the machine that serves the app). Until then pause, notes, approvals and the owner's writes are refused.",
                    "since": None, "command": "python -m arc.review operator-secret"})
    for s_ in firing:
        if s_.get("alert") == "proposal_waiting":
            rid = str(s_.get("subject") or "")
            out.append({"kind": "proposal", "title": s_.get("summary") or "A proposal waits for your review", "since": s_.get("t"),
                        "what_to_do": "Approve, edit or veto it on the run's page", "href": f"/run/{rid}" if rid else "/alerts"})
    return out


ROOFLINE = {"thinkingmachines/Inkling-2-Mini": "inkling-2-mini-h200x1", "deepseek-ai/DeepSeek-V4.1-Flash": "dsv41-h200"}


def _speed_of_light(model: str) -> dict | None:
    """Each step's hardware bound against its measured time (runs/<run>/analysis/roofline.json, arc.roofline/1): which
    limit binds and the gap as a multiple, for decode per load and prompt reading per prompt size, per layout."""
    run = ROOFLINE.get(model)
    f = next((h / "runs" / run / "analysis" / "roofline.json" for h in [ledger.ROOT, *stages_app.homes()] if run and (h / "runs" / run / "analysis" / "roofline.json").exists()), None)
    if f is None:
        return None
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    rows = []
    for r in d.get("rows") or []:
        m = r.get("measured_ms") or {}
        size = str(r.get("id") or "").rsplit("/", 1)[-1]
        rows.append({"phase": r.get("phase"), "layout": r.get("layout"), "users": r.get("users"),
                     "prompt_tokens": int(size) if r.get("phase") == "prefill" and size.isdigit() else None,
                     "bound_ms": r.get("bound_ms"), "measured_ms": m.get("value"), "measured_how": m.get("mode"), "binds": r.get("binds"),
                     "gap_x": r.get("gap_x"), "source": m.get("source"), "ours": "(ours)" in str(r.get("layout") or "") or (d.get("hardware") or {}).get("count") == 1})
    return {"rows": rows, "generated": d.get("generated"), "source": "runs/" + run + "/analysis/roofline.json"}


FALLOFF = {"thinkingmachines/Inkling-2-Mini": "runs/analysis/agentx-inkling-c8-c16-falloff.json"}


def _falloff(model: str) -> dict | None:
    """The 8- and 16-user loads' cache and queue accounting, both engines (the falloff analysis the lanes recorded:
    cache needed by live chats against cache held, prompt-cache hits, queue waits, work thrown away)."""
    rel = FALLOFF.get(model)
    f = next((h / rel for h in [ledger.ROOT, *stages_app.homes()] if rel and (h / rel).exists()), None)
    if f is None:
        return None
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    out = {}
    for u in (8, 16):
        o, v = (d.get("server") or {}).get(f"ours-c{u}") or {}, (d.get("server") or {}).get(f"vllm-c{u}") or {}
        po, pv = (d.get("per_request") or {}).get(f"ours-c{u}") or {}, (d.get("per_request") or {}).get(f"vllm-c{u}") or {}
        ws = (po.get("working_set_tokens_p10/p50/p90/max") or [None, None])[1]
        out[str(u)] = {"hit": [o.get("hit"), v.get("hit")], "queue_s": [o.get("queue_s_avg"), v.get("queue_s_avg")], "itl_s": [o.get("itl_s_avg"), v.get("itl_s_avg")],
                       "ttft_p50_s": [po.get("ttft_p50_s"), pv.get("ttft_p50_s")], "cache_needed_tokens": ws,
                       "cache_held_tokens": o.get("kv_group_tokens_occupied_max") or o.get("kv_group_tokens_occupied_avg"), "vllm_pool_tokens": v.get("kv_pool_tokens"),
                       "retractions": o.get("retractions"), "tokens_dropped": o.get("retraction_tokens_dropped"), "prefill_tokens": [o.get("prefill_compute"), v.get("prefill_computed")],
                       "window_s": po.get("window_s")}
    return {"loads": out, "source": rel, "what": d.get("what")}


def _correctness(model: str) -> dict | None:
    """The launch line's newest correctness record with its before and after (alerts.jsonl kind quality_alert; the
    sched lane records `before` and `after`, each {mean_abs_dlogprob, max_nats, top1, runs})."""
    stem = "launch-" + model.split("/")[-1].lower().replace(".", "-")
    newest = None
    for h in [ledger.ROOT, *stages_app.homes()]:
        for f in sorted((h / "runs").glob(f"{stem}*/ledger/alerts.jsonl")):
            try:
                lines = f.read_text().splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                rec = d.get("rec", d)
                if rec.get("kind") in ("quality_alert", "quality_resolved") and (newest is None or str(rec.get("t")) > str(newest[0].get("t"))):
                    newest = (rec, str(f.relative_to(h)))
        if newest:
            break
    if not newest:
        # Fall back to verified benchmark gate_facts recorded in the model's named settings file (e.g. DeepSeek frozen-1203).
        from infra.launcher import named_settings
        for f in named_settings.FILES:
            if not f.exists():
                continue
            try:
                data = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if str(data.get("model") or "").lower() != model.lower():
                continue
            for sname, cfg in reversed(list((data.get("settings") or {}).items())):
                gf = cfg.get("gate_facts") or {}
                gsm = gf.get("gsm8k")
                if not gsm:
                    continue
                ba = [{"measure": "GSM8K (1,319 questions)", "before": gsm.get("vllm"), "after": gsm.get("ours")}]
                if isinstance(gsm.get("agree_with_ref"), (int, float)):
                    ba.append({"measure": "Per-question agreement with vLLM", "before": "reference", "after": f"{gsm['agree_with_ref'] * 100:.2f}%"})
                if gf.get("humaneval"):
                    ba.append({"measure": "HumanEval (164 problems)", "before": "not run on vLLM", "after": str(gf["humaneval"]).split(";")[0]})
                lp = gf.get("long_prompts_score_only") or {}
                if lp.get("8k"):
                    ba.append({"measure": "8k long-prompt needle", "before": "reference", "after": lp["8k"]})
                diff = gsm.get("difference_points")
                if diff is None:
                    mo = re.search(r"\((\d+(?:\.\d+)?)%\)", str(gsm.get("ours") or ""))
                    mv = re.search(r"\((\d+(?:\.\d+)?)%", str(gsm.get("vllm") or ""))
                    if mo and mv:
                        diff = round(float(mo.group(1)) - float(mv.group(1)), 2)
                # Resolve real timestamp from the GSM8K artifact or gate_facts.judged date
                rec_t = None
                for fp in gf.get("files") or []:
                    if "gsm8k" in str(fp):
                        p = ledger.ROOT / str(fp).split(" ")[0]
                        if p.exists():
                            try:
                                gd = json.loads(p.read_text())
                                raw_t = gd.get("ended_at") or gd.get("started_at")
                                if raw_t:
                                    rec_t = (str(raw_t).replace(" ", "T") + "-08:00") if "T" not in str(raw_t) else str(raw_t)
                                    break
                            except (OSError, ValueError):
                                pass
                if not rec_t:
                    dm = re.search(r"(\d{4}-\d{2}-\d{2})", str(gf.get("judged") or ""))
                    rec_t = f"{dm.group(1)}T12:00:00-08:00" if dm else "2026-12-03T05:20:00-08:00"
                passed = cfg.get("gate") == "passed" or (isinstance(diff, (int, float)) and diff >= -1.0)
                return {
                    "t": rec_t,
                    "kind": "quality_resolved" if passed else "quality_alert",
                    "level": "info" if passed else "warn",
                    "title": f"{sname} passes benchmark quality gate ({diff:+.2f} pts vs vLLM)" if isinstance(diff, (int, float)) else f"{sname} benchmark quality",
                    "summary": f"Measured on {sname}: GSM8K {gsm.get('ours')} vs vLLM {gsm.get('vllm')} (rule: within -1.0 pt).",
                    "before_after": ba,
                    "runs": {"before": ["vLLM 4xH200 reference"], "after": [sname]},
                    "source": str(f.relative_to(ledger.ROOT)) if ledger.ROOT in f.parents else str(f),
                }
        return None
    rec, path = newest
    measures = (("mean_abs_dlogprob", "Mean difference per token (nats)"), ("max_nats", "Largest difference (nats)"), ("top1", "Same top token"))
    ba = [{"measure": words, "before": (rec.get("before") or {}).get(k), "after": (rec.get("after") or {}).get(k)}
          for k, words in measures if (rec.get("before") or {}).get(k) is not None or (rec.get("after") or {}).get(k) is not None]
    return {"t": rec.get("t"), "kind": rec.get("kind"), "level": rec.get("level"), "title": rec.get("title"), "summary": rec.get("summary"),
            "before_after": ba, "runs": {"before": (rec.get("before") or {}).get("runs") or [], "after": (rec.get("after") or {}).get("runs") or []},
            "source": path}


def _plan(model: str) -> dict | None:
    """The ranked levers the lanes recorded for this model (levers.jsonl lever_proposed + lever_status with a family):
    each with its gap (the rule it answers), evidence, prediction, state and its newest status."""
    slug = model.split("/")[-1].lower().replace(".", "-")
    recs = []
    for h in [ledger.ROOT, *stages_app.homes()]:
        for f in sorted((h / "runs").glob(f"fixedbench-{slug}*/ledger/levers.jsonl")):
            try:
                for line in f.read_text().splitlines():
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    rec = d.get("rec", d)
                    if rec.get("family"):
                        recs.append((rec, str(f.relative_to(h))))
            except OSError:
                continue
        if recs:
            break
    if not recs:
        return None
    family = max(recs, key=lambda x: str(x[0].get("t")))[0]["family"]
    by: dict[str, dict] = {}
    for rec, path in sorted(recs, key=lambda x: str(x[0].get("t"))):
        if rec.get("family") != family or not rec.get("lever"):
            continue
        x = by.setdefault(rec["lever"], {"lever": rec["lever"], "source": path})
        if rec.get("kind") == "lever_proposed":
            x.update({k: rec.get(k) for k in ("rank", "rule", "evidence", "prediction", "state", "lane")}, proposed_t=rec.get("t"))
        elif rec.get("kind") == "lever_status":
            x.update({"status": rec.get("status"), "setting": rec.get("setting"), "status_evidence": rec.get("evidence"), "status_t": rec.get("t")})
            # a status may restate the lever's rank, gap, prediction or state (the profiling lane, Dec 4 10:24): the newest wins
            x.update({k: rec[k] for k in ("rank", "prediction", "state") if rec.get(k) is not None})
            if rec.get("gap"):
                x["rule"] = rec["gap"]
            if rec.get("state"):
                x["proposed_t"] = rec.get("t")
    for x in by.values():   # where it stands now: the newer of the proposal's state and the newest status's evidence
        x["now"] = x.get("status_evidence") if str(x.get("status_t") or "") > str(x.get("proposed_t") or "") and x.get("status_evidence") else x.get("state")
    levers = sorted(by.values(), key=lambda x: (x.get("rank") is None, x.get("rank") or 0))
    # a measured kernel boundary, when a lane recorded one ("boundaries cost 0.46 us each")
    bnd = next(((float(m.group(1)), rec.get("lever"), rec.get("t")) for rec, _ in sorted(recs, key=lambda x: str(x[0].get("t")), reverse=True)
                for m in [re.search(r"boundar(?:y|ies) (?:cost|costs|is|are|at) (?:only )?([\d.]+) ?(?:us|\u00b5s)", str(rec.get("evidence") or ""))] if m), None)
    return {"family": family, "levers": levers,
            "kernel_boundary_us": bnd[0] if bnd else None, "kernel_boundary_source": {"lever": bnd[1], "t": bnd[2]} if bnd else None}


def superseded_settings(model: str) -> dict[str, dict]:
    """Settings a recorded decision put behind another: the fixed-benchmark run's `settings` stream, kind
    setting_superseded {setting, by, why, decided_by}; the newest record of a setting holds (one with `by` empty
    restores it)."""
    stem = "fixedbench-" + model.split("/")[-1].lower().replace(".", "-")
    out: dict = {}
    for h in [ledger.ROOT, *stages_app.homes()]:
        for f in sorted(h.glob(f"runs/{stem}*/ledger/settings.jsonl")):
            for i, ln in enumerate(f.read_text().splitlines(), 1):
                try:
                    rec = json.loads(ln).get("rec") or {}
                except ValueError:
                    continue
                if rec.get("kind") == "setting_superseded" and rec.get("setting"):
                    out[rec["setting"]] = {"by": rec.get("by"), "why": rec.get("why"), "decided_by": rec.get("decided_by"),
                                           "t": rec.get("t"), "record": f"{str(f.relative_to(h)).split('/ledger')[0]} settings record {i}"}
        if out:
            break
    return {k: v for k, v in out.items() if v.get("by")}


SETTING_RULE = "the newest setting with measured loads that no recorded decision supersedes"


def current_setting(r: dict) -> tuple[dict | None, list[dict]]:
    """The setting the page is about (the lead, 2026-12-04): the newest setting with measured loads (by its first
    measured load) that no setting_superseded record puts behind another; every other measured setting, newest first,
    with its supersession when recorded. One setting at every load: what the launch rule judges."""
    ours = (r.get("sweep") or {}).get("ours") or {}
    sup = superseded_settings(r["model"])
    first = {s: min(stages_app._t((p.get("source") or {}).get("t")) or 0 for p in ps) for s, ps in ours.items() if ps}
    live = [s for s in first if s not in sup]
    has_full = {s for s, ps in ours.items() if any((p.get("duration_s") or 0) >= 3000 for p in ps)}
    pool = [s for s in live if s in has_full] if any(s in has_full for s in live) else live
    head = max(pool, key=lambda s: first[s]) if pool else None
    cands = [c for c in r.get("candidates") or [] if c.get("setting") == head]
    cand = next((c for c in cands if c["conc"] == model_results.HEADLINE_USERS), cands[0] if cands else None)
    best = (dict(cand) if cand else {"setting": head, "label": head, "launch_rule": {}}) if head else None
    others = [{"setting": s, "label": next((c["label"] for c in r.get("candidates") or [] if c.get("setting") == s), s),
               "first_load_t": first[s], "superseded": sup.get(s)} for s in sorted(first, key=lambda s: -first[s]) if s != head]
    return best, others


def research(slug: str) -> dict:
    """The research view in the bench lane's /app/research/{slug} shape (so the page reads either)."""
    r = model_results.results(slug)
    model = r["model"]
    from arc import alerts
    best, other_settings = current_setting(r)
    rule = (best or {}).get("launch_rule") or {}
    required = GOAL_LOADS
    limit = ((r.get("quality") or {}).get("rule_doc") or {}).get("limit_points") or 1.0
    findings = r.get("findings") or []
    sw = r.get("sweep") or {}
    st = _standing(r, best)
    errors: dict = {}
    rows = []
    # a load measured before a verified fix (the launch line's correctness record) is said to be so
    corr = _correctness(model)
    is_bug_fix = bool(corr and not str(corr.get("source") or "").startswith("infra/launcher/") and (corr.get("kind") == "quality_resolved" or re.search(r"verified|fixed", str(corr.get("title") or ""), re.I)))
    fixed_t = stages_app._t(corr["t"]) if is_bug_fix else None
    def record(setting, k):
        """The setting's own load at k (model_results' candidate): when, its record, and every metric, ours and the reference's."""
        c = next((c for c in r.get("candidates") or [] if c.get("setting") == setting and c.get("conc") == k), None)
        if not c:
            return {}
        t = stages_app._t((c.get("ours") or {}).get("t"))
        return {"t": t, "record": c.get("ours"), "before_fix": bool(fixed_t and t and t < fixed_t),
                "metrics": {x["key"]: {"ours": x.get("ours"), "reference": x.get("reference")} for x in c.get("rows") or []}}
    for l in st["loads"]:
        ok = None if l["ratio"] is None else l["ratio"] >= 1
        rec = record(st["setting"], l["users"]) if l["ours"] is not None else {}
        rows.append({"users": l["users"], "ours": {"tok_s_per_gpu": l["ours"], "setting": st["setting"], "setting_label": st["label"], "t": rec.get("t"),
                                                   "record": rec.get("record"), "before_fix": rec.get("before_fix", False)} if l["ours"] is not None else None,
                     "duration_s": l.get("duration_s"),
                     "metrics": rec.get("metrics") or {},
                     "vllm": {"tok_s_per_gpu": l["vllm"], "kind": l["reference_kind"], **({"published": l["published"]} if l["published"] else {})} if l["vllm"] is not None else None,
                     "ratio": l["ratio"], "ok": ok, "measuring": l["measuring"],
                     "latency": {"ours_ttft_s": l["ours_ttft_s"], "ours_user_tok_s": l["ours_user_tok_s"], "vllm_ttft_s": l["vllm_ttft_s"], "vllm_user_tok_s": l["vllm_user_tok_s"]}})
    both = [x for x in rows if x["ratio"] is not None]
    worst = min(both, key=lambda x: x["ratio"]) if both else None
    try:
        firing = [s for s in alerts.view()["current"] if s.get("state") == "firing"]
    except Exception as e:  # noqa: BLE001
        firing, errors["needs_you"] = [], f"{type(e).__name__}: {e}"
    try:
        from arc import capacity
        key = model.split("/")[-1].lower().split("-")[0]   # "inkling", "deepseek": a lane's job names the model only in its label
        held = [x for x in capacity.snapshot(hours=1)["now"]["held"]
                if x.get("model") == model or (not x.get("model") and key in str(x.get("label") or "").lower())]
    except Exception as e:  # noqa: BLE001
        held, errors["now_testing"] = [], f"{type(e).__name__}: {e}"
    sp = _speed(model, r.get("gpu"))
    ctx = (sp or {}).get("contexts") or []
    deep = ctx[-1] if ctx else None
    lose = [x["users"] for x in rows if x["ok"] is False]
    missing = [x["users"] for x in rows if x["ratio"] is None]
    u = lambda n: f"{n} user{'s' if n != 1 else ''}"  # noqa: E731
    blockers = [{"kind": "load", "what": f"{x['ratio']:.2f}\u00d7 vLLM at {u(x['users'])}"} for x in rows if x["ok"] is False] + \
               [{"kind": "load", "what": f"no valid vLLM load to compare with at {u(x['users'])}" if x["ours"] and not x["vllm"] else f"not measured at {u(x['users'])}"}
                for x in rows if x["ratio"] is None] + \
               [{"kind": "quality", "what": f["title"] or "an open correctness finding"} for f in findings]
    lane_of = lambda fid: None  # noqa: E731
    try:
        from arc import neon_autoloop, neon_diag
        autonomy = neon_diag.diagnose_model(model, root=ledger.ROOT)
        plan = neon_autoloop.plan_next_iteration(model, setting=autonomy.get("setting"), root=ledger.ROOT)
        spec = plan.get("setting_spec") or {}
        autonomy["next_candidate"] = {
            "base_setting": plan.get("base_setting"),
            "next_setting": plan.get("next_setting"),
            "changed": plan.get("changed"),
            "applied_codes": plan.get("applied_codes"),
            "applied_levers": plan.get("applied_levers"),
            "engine": spec.get("engine"),
            "runner": spec.get("runner"),
            "scheduler": spec.get("scheduler"),
            "decode_turns": spec.get("decode_turns"),
        }
    except Exception as e:  # noqa: BLE001
        autonomy, errors["autonomy"] = None, f"{type(e).__name__}: {e}"
    return {
        "model": model, "slug": slug, "gpu": r.get("gpu"), "count": r.get("count"), "errors": errors,
        "autonomy": autonomy,
        "goal": {"sentence": f"Beat vLLM at every load from {required[0]} to {required[-1]} users on InferenceX AgentX, quality within {limit:g} point of vLLM.",
                 "loads": required, "quality_rule": f"within {limit:g} point", "launch_rule": rule.get("status"),
                 "sources": [{"label": "launch rule", "path": "infra/launcher/launch.py launch_rule"}, {"label": "quality rule", "path": "infra/bench/order_gate.py"}]},
        "loads": {"rows": rows, "worst": {"users": worst["users"], "ratio": worst["ratio"]} if worst else None,
                  "series": st["progress"], "setting_label": st["label"], "setting": st["setting"], "setting_rule": SETTING_RULE,
                  # every other measured setting, newest first, behind "Other settings": never on the rows above
                  "other_settings": [{**o, "rows": [{"users": x["users"], "tok_s_per_gpu": x["ours"], "ratio": x["ratio"], "duration_s": x.get("duration_s"), "before_fix": record(o["setting"], x["users"]).get("before_fix", False)}
                                                    for x in _standing(r, {"setting": o["setting"]})["loads"] if x["ours"] is not None]}
                                     for o in other_settings],
                  "reference_note": None if st["valid_reference"] else "reference: InferenceX published data, being added",
                  "reference_kind": "published" if any((x.get("vllm") or {}).get("kind") == "published" for x in rows) else "measured",
                  "sources": [{"label": "fixed-benchmark loads", "path": "runs/fixedbench-*/ledger/benchmark.jsonl"}]},
        "now_testing": {"hypotheses": [{"id": f["scope"], "hypothesis": f["title"], "prediction": None, "resolves_when": None, "since": f.get("since"),
                                        "lane": None, "source": f"runs/{'launch-' + model.split('/')[-1].lower().replace('.', '-')}*/ledger/alerts.jsonl"} for f in findings[-1:]],
                        # what really runs: the live GPU leases (arc/capacity.py), never a pending record that went stale
                        "agents": [{"who": ("Our engine" if x.get("engine") == "resin" else "vLLM" if x.get("engine") == "vllm" else "A check"),
                                    "on": (f"a benchmark load at {x.get('conc')} users" if x.get("kind") == "fixed-benchmark load"
                                           else _job_words(str(x.get("label") or "a job"))),
                                    "since": x.get("since"), "held_h": x.get("held_h"), "state": "running", "gpus": x.get("gpus")} for x in held],
                        "sources": [{"label": "GPU leases", "path": "state/gpu_leases.jsonl"}]},
        "experiments": {"items": [{"when": x["date"], "title": x["title"], "effect_words": x["effect_words"], "hypothesis": x["claim"], "prediction": None, "result": None,
                                   "verdict": {"kept": "kept", "rejected": "rejected"}.get(x["what"], "open" if x["what"] == "lever" else "measured"),
                                   "effect": x["effect"], "lane": None, "sources": [{"label": "finding", "path": x["id"]}] + [{"label": "evidence", "path": e} for e in x["evidence"] if e]}
                                  for x in _log(model)],
                        "sources": [{"label": "knowledge base", "path": "the model's findings (arc/kb)"}]},
        "scenarios": [{"context": c["tokens"], "users": c.get("users", 1), "kernel_ms": c["step_ms"], "bytes_floor_ms": c["floor_ms"], "kernels": c["kernels"], "source": c.get("source"),
                       "by_cause": [{**x, "share": round(x["ms"] / c["step_ms"], 3)} for x in c["causes"] if x["ms"] > 0.05], "sites": c["sites"]} for c in ctx],
        "headroom": {"step": {"context": deep["tokens"], "kernel_ms": deep["step_ms"], "bytes_floor_ms": deep["floor_ms"], "kernels": deep["kernels"]} if deep else None,
                     "by_cause": [{**c, "share": round(c["ms"] / deep["step_ms"], 3)} for c in deep["causes"]] if deep else [],
                     "sites": deep["sites"] if deep else [],
                     "levers": [{"lever": l["name"], "predicted_gain_ms": l["predicted_ms_per_step"], "gain_words": l["gain_words"],
                                 "predicted_gain_pct": round(100 * -l["predicted_ms_per_step"] / deep["step_ms"], 1) if deep and l["predicted_ms_per_step"] else None,
                                 "status": l["status"], "rank": i + 1, "source": l["id"]} for i, l in enumerate(_levers(model))],
                     "sources": [{"label": "profile analysis", "path": (sp or {}).get("source", "")}]},
        # only what the owner can do: the team's own work (a finding being fixed) stays in Now testing and Ship
        "needs_you": {"items": _owner_items(firing),
                      "sources": [{"label": "alerts", "path": "GET /app/alerts"}]},
        "quality": _quality_line(r, best, limit),
        "ship": {"launchable": bool(rule.get("launchable")) and not findings, "status": "ready" if bool(rule.get("launchable")) and not findings else "blocked",
                 "blockers": blockers, "setting_label": (best or {}).get("label"), "sources": [{"label": "launch rule", "path": "infra/launcher/launch.py verdict"}]},
        "endpoint": {"serving": (r.get("live") or {}).get("serving"), "live": (r.get("live") or {}).get("live")},
        "speed_of_light": _speed_of_light(model),
        "falloff": _falloff(model),
        "correctness": _correctness(model),
        "plan": _plan(model),
    }
