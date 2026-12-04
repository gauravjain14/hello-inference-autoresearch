"""The fixed benchmark's own request messages, made by the installed harness's code (run by /opt/agentx/bin/python in the
engine image; imports nothing of ours).

It parses the same `agentx profile` flags the benchmark passes (infra/launcher/loadgen.py argv, kind "agentx"), builds the
run plan and seed the way `aiperf profile` does (aiperf/cli_commands/profile.py, cli_runner._make_benchmark_run), seeds
aiperf's random generators, loads the tokenizer as the dataset manager does, and asks aiperf's public-dataset composer for
the conversations (aiperf/dataset/composer/public.py -> loader semianalysis_cc_traces_weka -> weka_trace.py). Nothing of
the harness is copied: if the harness changes, this follows it.

    /opt/agentx/bin/python agentx_prompts.py spec.json out.json

spec: {model, tokenizer (the path the benchmark passes), context, dataset, mode: "structure" | "prompts",
       targets: [{"id", "tokens", "n"}]}
"""
from __future__ import annotations

import asyncio
import json
import sys
import time


def conversations(spec: dict):
    from agentx_cli import app

    tokens = ["profile", "--scenario", "agentx", "--url", "http://127.0.0.1:9", "--model", spec["model"],
              "--tokenizer", spec["tokenizer"], "--concurrency", "1", "--benchmark-duration", "3600",
              "--tokenizer-trust-remote-code", "--output-artifact-dir", "/tmp/agentx_prompts_artifacts"]
    if spec.get("context") and int(spec["context"]) < 1_000_000:  # as loadgen.argv: FULL_CONTEXT
        tokens += ["--max-context-length", str(spec["context"])]
    tokens += ["--public-dataset", spec["dataset"]]
    _cmd, bound, _rest = app.parse_args(tokens)
    cli_config = bound.arguments["cli_config"]

    from aiperf.cli_runner import _make_benchmark_run
    from aiperf.common import random_generator as rng
    from aiperf.common.environment import Environment
    from aiperf.common.scenario import get_scenario
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.config.flags.resolver import resolve_config
    from aiperf.config.loader import build_benchmark_plan
    from aiperf.orchestrator.orchestrator import resolve_run_seed
    from aiperf.plugin import plugins
    from aiperf.plugin.enums import ComposerType, PluginType

    config = resolve_config(cli_config, cli_config.config_file)
    plan = build_benchmark_plan(config)
    seed = resolve_run_seed(plan, plan.variations[0])
    run = _make_benchmark_run(plan.configs[0], random_seed=seed, variables=plan.variables)
    rng.reset()
    rng.init(run.random_seed)
    scenario = config.benchmark.scenario
    defaults = get_scenario(scenario).environment_defaults if scenario else {}
    with Environment.defaults(defaults):
        model_name = run.cfg.get_model_names()[0]
        tc = run.cfg.tokenizer
        tok = Tokenizer.from_pretrained(tc.get_tokenizer_name_for_model(model_name), trust_remote_code=tc.trust_remote_code,
                                        revision=tc.revision, resolve_alias=tc.should_resolve_alias)
        composer = plugins.get_class(PluginType.DATASET_COMPOSER, ComposerType.PUBLIC)(run=run, tokenizer=tok)
        t0 = time.time()
        convs = asyncio.run(composer.create_dataset_async())
    try:
        target = run.cfg.get_cache_bust_target()
    except Exception as e:  # noqa: BLE001
        target = f"unknown: {e!r}"
    _RUN["run"], _RUN["tok"], _RUN["target"] = run, tok, target
    return {"seed": run.random_seed, "scenario": scenario, "tokenizer": tc.get_tokenizer_name_for_model(model_name),
            "seconds": round(time.time() - t0, 1), "cache_bust_target": str(target),
            "apply_chat_template_in_harness": bool(getattr(tc, "apply_chat_template", False))}, convs


_RUN: dict = {}


def trace_inputs(dataset_repo: str) -> dict:
    """(trace id, request index) -> the trace's own input length, from the same cached dataset."""
    from datasets import load_dataset

    d = load_dataset(dataset_repo, split="train")
    return {(row["id"], i): r.get("in") for row in d for i, r in enumerate(row["requests"])}


def templated(tok, messages: list, system=None, tools=None) -> list[int]:
    """Messages through the model's chat template, as an OpenAI-compatible server applies it (text, then token ids)."""
    msgs = list(messages)
    if system:
        msgs = [{"role": "system", "content": system if isinstance(system, str) else json.dumps(system)}] + msgs
    kw = {"tools": tools} if tools else {}
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    return tok(text, add_special_tokens=False)["input_ids"]


def lengths(spec: dict, convs, sample: int) -> dict:
    """The harness's requests against the trace's input lengths. In the trace's context mode (deltas_with_responses)
    a turn holds only its new messages; the request is every earlier message, the server's earlier replies (their
    lengths are the earlier turns' max_tokens) and this turn's. First turns have no replies: their tokens are exact."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["tokenizer"], trust_remote_code=True)
    want = trace_inputs("semianalysisai/cc-traces-weka-062126")
    modes: dict = {}
    first = []
    for c in convs:
        modes[c.context_mode] = modes.get(c.context_mode, 0) + 1
        t = c.turns[0]
        if len(first) < sample * 25:
            first.append({"kind": t.source_kind, "templated": len(templated(tok, t.raw_messages or [], t.raw_system,
                                                                             t.raw_tools)),
                          "trace_in": want.get((t.source_trace_id, t.source_outer_idx))})
    chains = []
    for c in [c for c in convs if c.is_root][:3]:
        hist, replies, rows = [], 0, []
        for i, t in enumerate(c.turns):
            hist += list(t.raw_messages or [])
            n = len(templated(tok, hist, t.raw_system, t.raw_tools)) + replies
            rows.append({"turn": i, "built": n, "trace_in": want.get((t.source_trace_id, t.source_outer_idx))})
            hist.append({"role": "assistant", "content": ""})  # the server's reply: its length is counted apart
            replies += int(t.max_tokens or 0)
        chains.append(rows)
    return {"context_modes": modes, "first_turns": first, "chains": chains}


APPROX = "replies approximate (deltas_with_responses)"
EXACT = "exact first turn"


def filler(tok, n: int) -> str:
    """Text of about `n` tokens in place of a reply the server wrote in the benchmark (its content is the model's own,
    not knowable offline; its length is the turn's max_tokens, which the server generates in full: ignore_eos)."""
    base = tok("The reply continues with the next step of the work, reading files and writing code. ",
               add_special_tokens=False)["input_ids"]
    ids = (base * (n // len(base) + 1))[:n]
    return tok.decode(ids)


def request(tok, conv, k: int) -> tuple[list[int], str]:
    """The k-th request of a conversation as the benchmark sends it (deltas_with_responses): every earlier turn's new
    messages, each followed by the server's reply (here filler of the recorded length), then turn k's new messages,
    with turn k's system prompt and tools, through the chat template."""
    start = max([j for j in range(k + 1) if conv.turns[j].reset_context] or [0])  # a reset starts a fresh history
    msgs = []
    for t in conv.turns[start:k]:
        msgs += list(t.raw_messages or [])
        msgs.append({"role": "assistant", "content": filler(tok, int(t.max_tokens or 0))})
    t = conv.turns[k]
    msgs += list(t.raw_messages or [])
    return templated(tok, msgs, t.raw_system, t.raw_tools), (EXACT if k == 0 else APPROX)


def _proxy(t, trace_in) -> float:
    """A cheap length to preselect by: the trace's own input length, else characters / 3.6."""
    if trace_in:
        return float(trace_in)
    chars = sum(len(json.dumps(m)) for m in (t.raw_messages or [])) + len(json.dumps(t.raw_system or "")) + \
        len(json.dumps(t.raw_tools or ""))
    return chars / 3.6


def prompts(spec: dict, convs) -> dict:
    """For each target {id, tokens, n}: n requests whose built length is closest to `tokens`. First turns are exact
    (nothing of the server's in them) and are taken first when within 5%; later turns fill in, their earlier replies
    approximate. Candidates are preselected by a cheap length (the trace's own, else characters), then built."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["tokenizer"], trust_remote_code=True)
    want = trace_inputs("semianalysisai/cc-traces-weka-062126")
    index = []
    for c in convs:
        for k, t in enumerate(c.turns):
            ti = want.get((t.source_trace_id, t.source_outer_idx))
            index.append((c, k, ti, _proxy(t, ti) if k == 0 or ti else None))
    out = {"targets": {}, "length_match": {EXACT: [], APPROX: []}}
    for tg in spec["targets"]:
        L, n = int(tg["tokens"]), int(tg["n"])
        firsts = sorted((x for x in index if x[1] == 0 and x[3]), key=lambda x: abs(x[3] - L))[: 3 * n + 8]
        later = sorted((x for x in index if x[1] > 0 and x[3]), key=lambda x: abs(x[3] - L))[: 2 * n + 4]
        built = []
        for c, k, trace_in, _ in firsts + later:
            ids, kind = request(tok, c, k)
            built.append({"ids": ids, "kind": kind, "conversation": c.session_id, "turn": k, "built": len(ids),
                          "trace_in": trace_in})
            if trace_in:
                out["length_match"][kind].append([len(ids), trace_in])
        exact = sorted((b for b in built if b["kind"] == EXACT and abs(b["built"] - L) <= 0.05 * L),
                       key=lambda b: abs(b["built"] - L))
        rest = sorted((b for b in built if b not in exact), key=lambda b: abs(b["built"] - L))
        picks = (exact + rest)[:n]
        for b in picks:  # what the built length is made of: the harness's text, and the server's chat template
            c = next(x for x in convs if x.session_id == b["conversation"])
            if b["turn"] == 0:
                t = c.turns[0]
                b["message_tokens"] = sum(len(tok(m["content"] if isinstance(m.get("content"), str) else
                                                  json.dumps(m.get("content")), add_special_tokens=False)["input_ids"])
                                          for m in (t.raw_messages or []))
                b["template_and_system_tokens"] = b["built"] - b["message_tokens"]
        out["targets"][str(tg["id"])] = picks
    out["wire"] = {"cache_bust_target": str(_RUN.get("target")), "harness_applies_chat_template":
                   bool(getattr(_RUN["run"].cfg.tokenizer, "apply_chat_template", False)) if _RUN.get("run") else None,
                   "note": "the harness sends chat messages and the server applies the model's chat template, so the "
                           "template's tokens are in the request the engine reads; no cache-bust marker is added when "
                           "the target is none"}
    return out


def decompose(spec: dict, convs, sample: int) -> dict:
    """Where a first turn's built length differs from the trace's: its messages' own tokens, the system prompt's, the
    tools', the chat template's, and the harness's cache-bust marker (added when the request is sent)."""
    from transformers import AutoTokenizer

    from aiperf.common.enums import CacheBustTarget
    from aiperf.timing.strategies.cache_bust import estimate_marker_token_cost

    tok = AutoTokenizer.from_pretrained(spec["tokenizer"], trust_remote_code=True)
    want = trace_inputs("semianalysisai/cc-traces-weka-062126")
    target = _RUN.get("target")
    marker = (estimate_marker_token_cost(target, _RUN["tok"]) if isinstance(target, CacheBustTarget)
              and target != CacheBustTarget.NONE else 0)
    enc = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    rows = []
    for c in convs:
        t = c.turns[0]
        ti = want.get((t.source_trace_id, t.source_outer_idx))
        if not ti:
            continue
        content = sum(enc(m["content"]) if isinstance(m.get("content"), str) else enc(json.dumps(m.get("content")))
                      for m in (t.raw_messages or []))
        system = enc(t.raw_system) if isinstance(t.raw_system, str) else (enc(json.dumps(t.raw_system)) if t.raw_system else 0)
        tools = enc(json.dumps(t.raw_tools)) if t.raw_tools else 0
        built = len(templated(tok, t.raw_messages or [], t.raw_system, t.raw_tools))
        rows.append({"trace_in": ti, "built": built, "content": content, "system": system, "tools": tools,
                     "messages": len(t.raw_messages or []), "template_and_rest": built - content - system - tools})
        if len(rows) >= sample:
            break
    return {"cache_bust_target": str(target), "marker_tokens": marker, "rows": rows}


def _shape(v, depth=0):
    if hasattr(v, "model_dump"):
        v = v.model_dump()
    if isinstance(v, dict):
        return {k: _shape(x, depth + 1) for k, x in list(v.items())[:30]} if depth < 4 else "dict"
    if isinstance(v, list):
        return [f"list[{len(v)}]", _shape(v[0], depth + 1) if v and depth < 4 else None]
    if isinstance(v, str):
        return f"str[{len(v)}]"
    return f"{type(v).__name__}:{v}" if isinstance(v, (int, float, bool)) or v is None else type(v).__name__


def main(spec_path: str, out_path: str) -> None:
    import importlib.metadata as md

    spec = json.load(open(spec_path))
    info, convs = conversations(spec)
    info.update(harness=md.version("agentx-harness"), conversations=len(convs), turns=sum(len(c.turns) for c in convs))
    out = {"info": info}
    if spec.get("mode", "structure") == "structure":
        out["conversation0"] = _shape(convs[0])
        out["turn0"] = _shape(convs[0].turns[0])
        out["turn_last"] = _shape(convs[0].turns[-1])
    if spec.get("mode") == "lengths":
        out["lengths"] = lengths(spec, convs, int(spec.get("sample", 40)))
    if spec.get("mode") == "prompts":
        out.update(prompts(spec, convs))
    if spec.get("mode") == "decompose":
        out["decompose"] = decompose(spec, convs, int(spec.get("sample", 40)))
    json.dump(out, open(out_path, "w"), default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
