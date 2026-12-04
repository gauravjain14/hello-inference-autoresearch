"""The capability registry: what the template engine (Resin main) can already do, per op or feature, model family and
architecture, and how to turn it on (docs/kb.md, "Capabilities").

A capability is a KB finding of kind `capability` (arc/kb/store.py); this module is its schema and its matcher. Its `structured` part:
    capability   id, e.g. "attention.prefill.vllm_sparse_mla", "scheduler.overlap"
    requires     model features it needs, e.g. {"attention": "sparse_mla"} or {"moe": true}; {} for any model
    switch       how to turn it on: {"env": {VAR: value}, "config": {arc_engine.json key: value}}
    implementation  where it lives (module or kernel)
    measured     {"metric", "value", "baseline", "unit"} (the evidence links are the finding's)
    fidelity     {"status": "passed" | "pending" | "failed"}; "passed" also cites "proof": {run, stream, index, sha}, the
                 gate record that passed it, which arc/kb/proof.py checks every time (docs/registry_proof.md)
    ran          the kernels the engine must report it ran, {phase: kernel} (lane A's attention_used): only that report,
                 never a setting or an agent's word, says the capability ran
The model's features (model_features) also select the knowledge-base findings that apply to a run (feature_tags,
matched against a finding's `features` scope in arc/kb/store.py).
    origin       "resin" (the template's own) | "ours" | "ported:<engine>"
    status       "default" (on in the template) | "available" | "experimental" | "rejected"
    covers       regular expressions: a lever whose text matches one is already done when this is enabled
The finding's scope says where it holds (family, arch, engine; "*" for any).

At plan time the orchestrator reads the model's features (model_features), matches them (match), turns on what
applies and records every decision; time accounting then finds the gaps, and lanes start only for those. A capability
is turned on only where its proof holds for this exact model, GPU type and count; proven elsewhere, it is a prior to
re-verify.
"""
from __future__ import annotations

import re

from arc.kb import proof, store

ORIGINS = ("resin", "ours")
STATUSES = ("default", "available", "experimental", "rejected")
FIDELITY = ("passed", "pending", "failed")  # "passed" is only a claim: proof.check() decides


def validate(s: dict) -> list[str]:
    """Problems with a capability's structured part."""
    errs = []
    if not isinstance(s.get("capability"), str) or not re.fullmatch(r"[a-z0-9_.]+", s.get("capability") or ""):
        errs.append("capability: a dotted id of [a-z0-9_.]")
    sw = s.get("switch")
    if not isinstance(sw, dict) or set(sw) - {"env", "config"} or not all(isinstance(v, dict) for v in sw.values()):
        errs.append("switch: {'env': {...}, 'config': {...}}")
    elif any(not isinstance(k, str) or not isinstance(v, str) for k, v in (sw.get("env") or {}).items()):
        errs.append("switch.env: string names and values")
    if not isinstance(s.get("requires", {}), dict):
        errs.append("requires: a dict of model features")
    o = s.get("origin")
    if not (o in ORIGINS or (isinstance(o, str) and o.startswith("ported:"))):
        errs.append("origin: resin, ours or ported:<engine>")
    if s.get("status") not in STATUSES:
        errs.append(f"status: one of {STATUSES}")
    if _status(s) not in FIDELITY:
        errs.append(f"fidelity.status: one of {FIDELITY}")
    elif _status(s) == "passed" and proof.cited(s) is None:
        errs.append(f"fidelity: passed cites proof {{{', '.join(proof.KEYS)}}}, the gate record that passed it")
    r = s.get("ran")
    if r is not None and not (isinstance(r, dict) and all(isinstance(k, str) and isinstance(v, str) and v
                                                          for k, v in r.items())):
        errs.append("ran: {phase: kernel}, the kernels the engine must report it ran")
    for c in s.get("covers") or []:
        try:
            re.compile(c)
        except (re.error, TypeError):
            errs.append(f"covers: {str(c)[:40]!r} is not a regular expression")
    return errs


def _status(s: dict):
    fid = s.get("fidelity")
    return fid.get("status") if isinstance(fid, dict) else None


def model_features(cfg: dict) -> dict:
    """The features capabilities and knowledge-base findings are matched on, read from a Hugging Face config.

    attention: "mla" when keys and values share one latent row per token (a `kv_lora_rank`, or one KV head behind a
    low-rank query path, as DeepSeek-V4.1 stores it), "sparse_mla" when such attention also has a sparse indexer;
    otherwise "gqa" (fewer KV heads than query heads) or "mha". prefix_state: the engine keeps per-sequence state
    besides the KV prefix (a sliding window, a convolution or recurrent state, compressed history), so resuming a
    cached prefix needs a saved snapshot of that state."""
    cfg = cfg or {}
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    heads = text.get("num_attention_heads")
    kv = text.get("num_key_value_heads") or heads
    sparse = any(k in text for k in ("index_topk", "index_n_heads", "indexer"))
    latent = bool(text.get("kv_lora_rank")) or (kv == 1 and bool(text.get("q_lora_rank")))
    if latent:
        attention = "sparse_mla" if sparse else "mla"
    else:
        attention = "gqa" if heads and kv and kv < heads else "mha"
    layer_types = [str(t) for t in text.get("layer_types") or []]
    experts = next((text[k] for k in ("num_local_experts", "n_routed_experts", "num_experts") if text.get(k)), 0)
    q = cfg.get("quantization_config") or text.get("quantization_config") or {}
    sliding = (text.get("use_sliding_window") is not False
               and bool(text.get("sliding_window") or text.get("sliding_window_size") or text.get("local_layer_ids")
                        or "sliding_attention" in layer_types))
    recurrent = (any(text.get(k) for k in ("sconv_kernel_size", "conv_kernel", "linear_conv_kernel_dim",
                                            "ssm_state_size", "mamba_d_state"))
                 or any(t in ("linear_attention", "mamba", "recurrent", "conv") for t in layer_types))
    compressed = any(r for r in text.get("compress_ratios") or [])
    return {
        "family": str(cfg.get("model_type") or text.get("model_type") or "").removesuffix("_text") or None,
        "attention": attention,
        "indexer": sparse,
        "sliding_window": sliding,
        "recurrent_state": recurrent,
        "prefix_state": sliding or recurrent or compressed,
        "drafter": bool(text.get("num_nextn_predict_layers") or text.get("dspark_block_size")
                        or text.get("mtp_num_hidden_layers")),
        "looped": bool(text.get("loop_config")),
        "moe": bool(experts),
        "experts": int(experts or 0),
        "experts_per_token": int(text.get("num_experts_per_tok") or text.get("experts_per_token") or 0),
        "quant": (q.get("quant_method") or q.get("format") or None) if isinstance(q, dict) else None,
        "layers": int(text.get("num_hidden_layers") or 0),
    }


def feature_tags(feats: dict | None, gpus: int | None = None) -> list[str] | None:
    """The tags a knowledge-base finding's `features` scope is matched against (store.FEATURE_TAGS): the model's
    features, plus single_gpu or multi_gpu from the deployment's GPU count. None when the model's features are not
    known; then no finding is filtered out on features."""
    if not feats or not feats.get("family"):
        return None
    t = {"moe" if feats.get("moe") else "dense", feats.get("attention") or "mha"}
    t |= {tag for tag, key in (("sparse_attention", "indexer"), ("sliding_window", "sliding_window"),
                               ("recurrent_state", "recurrent_state"), ("prefix_state", "prefix_state"),
                               ("drafter", "drafter"), ("looped", "looped"), ("quantized", "quant")) if feats.get(key)}
    if gpus:
        t.add("multi_gpu" if gpus > 1 else "single_gpu")
    unknown = t - set(store.FEATURE_TAGS)
    if unknown:  # a tag no finding can be matched on is an error, never silently dropped
        raise ValueError(f"feature tags {sorted(unknown)} are not in store.FEATURE_TAGS")
    return sorted(t)


def _scope_text(v) -> str:
    """A scope value for a reason: a list reads as its members joined by '/'."""
    return "/".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)


def _requires_ok(req: dict, feats: dict) -> str | None:
    for k, v in (req or {}).items():
        have = feats.get(k)
        if isinstance(v, list) and have not in v or not isinstance(v, list) and have != v:
            return f"needs {k}={v} (the model has {k}={have})"
    return None


def match(feats: dict, *, arch: str | None, hardware: str | None, engine: str = "resin",
          findings: list | None = None, model: str | None = None, gpus: int | None = None,
          engine_commit: str | None = None) -> dict:
    """{"enabled": [...], "skipped": [...], "reverify": [...], "switch": {"env": {...}, "config": {...}}} for a run of
    `model` on `gpus` x `hardware`. Enabled: the entries whose proof holds for this exact model, GPU type and count
    (arc/kb/proof.py), turned on as priors. Skipped: every other entry, with the reason; "reverify" names those proven
    for another model or GPU, priors to re-verify, never on. Each entry carries the capability's id, claim, origin,
    measured speed, evidence and `proof` ({"state": "proven" | "reverify" | "unproven", "why", ...})."""
    rows = [f for f in (findings if findings is not None else store.load()) if f.kind == "capability"]
    out: dict = {"enabled": [], "skipped": [], "reverify": [], "switch": {"env": {}, "config": {}}}
    corpus = proof.Corpus()  # every run's ledger, read once for all the entries
    for f in sorted(rows, key=lambda f: f.structured.get("capability", "")):
        s = f.structured
        entry = {"id": f.id, "capability": s.get("capability"), "claim": f.claim, "origin": s.get("origin"),
                 "status": s.get("status"), "measured": s.get("measured"), "fidelity": s.get("fidelity"),
                 "switch": s.get("switch"), "ran": s.get("ran"), "evidence": f.evidence,
                 "covers": s.get("covers") or [], "scope": f.scope}
        why, pf = None, None
        if not f.matches(engine=engine):
            why = f"engine {f.scope.get('engine')} only"
        elif not f.matches(family=feats.get("family")):
            why = f"{_scope_text(f.scope.get('family'))} only"
        elif not f.matches(arch=arch, hardware=hardware):
            why = f"{_scope_text(f.scope.get('arch') or f.scope.get('hardware'))} only"
        else:
            why = _requires_ok(s.get("requires") or {}, feats)
        if why is None and s.get("status") in ("experimental", "rejected"):
            why = f"status {s['status']}: not turned on automatically"
        if why is None and _status(s) != "passed":
            why = (f"fidelity {_status(s)}: not turned on by the registry until a gate passes it"
                   if _status(s) in FIDELITY else "fidelity: not a valid status")
        elif why is None:
            pf = proof.check(s, family=feats.get("family"), model=model, gpu=hardware, gpus=gpus, engine=engine,
                             engine_commit=engine_commit, corpus=corpus)
            why = {"proven": None, "reverify": pf["why"]}.get(pf["state"], f"fidelity passed, not proven: {pf['why']}")
        entry["proof"] = pf or {"state": "unproven", "why": why}
        if why:
            out["skipped"].append({**entry, "why": why})
            if pf and pf["state"] == "reverify":
                out["reverify"].append(entry["capability"])
            continue
        out["enabled"].append(entry)
        for kind in ("env", "config"):
            out["switch"][kind].update((s.get("switch") or {}).get(kind) or {})
    return out


def covered(lever: str, enabled: list[dict]) -> dict | None:
    """The enabled capability that already does what a lever proposes, if one does. Patterns are anchored to the
    capability itself: a lever that goes past it (a rewrite, a fused or custom kernel, a new driver) is a gap, and
    time accounting decides whether it is worth a lane."""
    for c in enabled:
        if any(re.search(p, lever or "", re.I) for p in c.get("covers") or []):
            return c
    return None


def text(m: dict, limit: int = 12) -> str:
    """The match for an agent's brief: what is on, what exists but is off here and why."""
    on = [f"- ON  {c['capability']} ({c['origin']}): {c['claim'][:160]}" for c in m["enabled"][:limit]]
    off = [f"- off {c['capability']} ({c['origin']}): {c['why']}" for c in m["skipped"][:limit]]
    return "\n".join(on + off) or "- (no capabilities recorded)"
