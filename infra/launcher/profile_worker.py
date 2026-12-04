"""Runs the profile phase's scenarios on a Resin engine that is loaded and warm (docs/profile_phase.md). Any model:
it only submits token ids and takes engine steps. Every driver calls run(); the lead (rank 0) submits and records the
windows, other drivers take the same steps with nothing of their own (as resin_worker.decode_regime does).

Each scenario writes a record: what ran (settings, steps, tokens), the driver's wall time per step, and the windows of the
recorder (profile_recorder) on every GPU. The split by kernel group is made afterwards, from the saved recordings
(arc.profile_phase), so the raw files are the evidence."""
from __future__ import annotations

import json
import os
import time

TEXT = ("The history of measurement is a history of standards: the length of a rod kept in a vault, the swing of a "
        "pendulum, the vibration of an atom. Each new standard made the last one look rough. ")


def prompt_ids(tok, n: int, salt: int) -> list[int]:
    """`n` token ids of plain English text, made different per request by a leading number, so no request shares a
    prefix with another."""
    ids = tok.encode(f"Request {salt}. " + TEXT * 4).ids
    base = tok.encode(TEXT).ids
    while len(ids) < n:
        ids += base
    return ids[:n]


def _counters(engine) -> dict:
    """This rank's runner counters (RunnerMetrics: drafts, accepted drafts, verify rows, time and graph passes by kind)."""
    try:
        eng = engine.local if hasattr(engine, "local") else engine
        runner = eng.metrics_snapshot().runner
        d = runner.as_dict() if runner is not None else {}
    except Exception:  # noqa: BLE001 - a counter that can't be read is absent, never guessed
        return {}
    out = {k: float(d[k]) for k in ("spec_draft_tokens", "spec_accepted_tokens", "spec_verify_rows") if k in d}
    for name in ("forward_execution_seconds", "cuda_graph_passes"):
        for k, v in (d.get(name) or {}).items():
            out[f"{name}:{k}"] = float(v)
    return out


def acceptance(delta: dict) -> float | None:
    """Tokens per verify row in a window: 1 + accepted drafts / verify rows (each row emits its accepted drafts and one
    more). None without verify rows."""
    rows = delta.get("spec_verify_rows")
    return 1 + delta.get("spec_accepted_tokens", 0) / rows if rows else None


def fit(engine, local, n: int, context: int) -> tuple[int, str | None]:
    """How many of `n` requests of `context` tokens this replica's free cache holds (the engine's own layout); and why fewer,
    if fewer."""
    try:
        eng = local(engine)
        layout, free = eng.cache_layout, eng.cache_free_parent_count
    except Exception:  # noqa: BLE001
        return n, None
    if layout is None or free is None or n == 0:
        return n, None
    k = n
    while k > 0 and layout.estimated_parent_count([context] * k) > free:
        k -= 1
    return k, None if k == n else (f"the free cache ({free} parents) holds {k} of {n} requests of {context} tokens "
                                   f"({layout.estimated_parent_count([context] * n)} parents needed)")


def _delta(a: dict, b: dict) -> dict:
    return {k: b[k] - a.get(k, 0) for k in b}


class OutOfTime(Exception):
    """A scenario did not reach its window within its time limit (the record says so; the next scenario runs)."""


def share(n: int, driver: int, drivers: int) -> int:
    """This replica's part of `n` requests spread over `drivers` replicas (the first ones take one more)."""
    return n // drivers + (1 if driver < n % drivers else 0)


SETTLE_STEPS = 1  # steps at a window's start that are recorded but not counted


class Prompts:
    """Where each request's tokens come from: the benchmark's own requests (a file the CPU step built,
    infra/launcher/agentx_prompts.py: {targets: {"<tokens>": [{ids, kind, conversation, turn, built, trace_in}]}}),
    else plain English text (prompt_ids). Requests of one length take the file's picks in turn."""

    def __init__(self, path: str | None, tok):
        self.tok, self.path, self.by_len, self.next = tok, path, {}, {}
        if path:
            with open(path) as f:
                self.by_len = {int(k): v for k, v in json.load(f)["targets"].items()}

    def ids(self, n: int, salt: int) -> tuple[list[int], dict]:
        picks = self.by_len.get(int(n))
        if not picks:
            return prompt_ids(self.tok, n, salt), {"kind": "repeated English text", "tokens": n}
        i = self.next.get(n, 0)
        self.next[n] = i + 1
        b = picks[i % len(picks)]
        return b["ids"], {k: b[k] for k in ("kind", "conversation", "turn", "built", "trace_in")}


def run(engine, SamplingParams, tok, scenarios: list[dict], folder: str, world: int, lead: bool, agree, local,
        steps: int = 40, limit_s: float = 300.0, driver: int = 0, drivers: int = 1, site_steps: int = 0,
        prompt_file: str | None = None) -> list[dict]:
    """Every scenario in order; returns the records (lead only; other drivers return []). A scenario that has not reached
    its window after `limit_s` seconds stops: its record says how far it got, measured, and the next one runs."""
    import torch

    k = [0]
    out = []

    def step_n(n):
        walls, events = [], 0
        for _ in range(n):
            t = time.perf_counter()
            events += len(engine.step() or [])
            walls.append(time.perf_counter() - t)
        torch.cuda.synchronize()
        return {"steps": n, "events": events, "step_ms": [round(w * 1e3, 3) for w in walls]}

    def settled(n, settle=SETTLE_STEPS):
        """`settle` steps inside the window first, not counted (the analysis leaves out kernels before the mark): a
        window's first launches under the profiler can stall (2026-12-03, Inkling: one step of 359 ms in D1 and one of
        2,532 ms in T1, against medians under 9 ms)."""
        first = step_n(settle) if settle else {"step_ms": []}
        mark = time.time_ns()  # after step_n's synchronize: the settle steps' kernels have ended
        c0 = _counters(engine)
        out = step_n(n)
        out.update(trim_before_ns=mark, settle_steps=settle, settle_step_ms=first["step_ms"],
                   counted_counters=_delta(c0, _counters(engine)))  # the counted steps' own drafts and verify rows
        return out

    def recorded(meta, fn):
        """A window on every GPU around fn (lead), or the same steps without a window (other drivers)."""
        if not lead:
            fn()
            return None
        import profile_recorder
        if current_env:  # a variant scenario: every rank sets these variables for the window (profile_recorder)
            meta = {**meta, "env": dict(current_env)}  # a copy: the next variant clears and refills current_env
        before = _counters(engine)
        rec = profile_recorder.window(folder, k[0], world, fn, meta)
        whole = _delta(before, _counters(engine))
        rec["counters"] = rec.pop("counted_counters", None) or whole
        rec["acceptance_length"] = acceptance(rec["counters"])
        k[0] += 1
        return rec

    fitted: dict = {}
    sources: dict = {}
    prompts = Prompts(prompt_file, tok)

    def submit(n, prompt, out_tokens, salt, role="requests"):
        """`n` requests over the whole engine: each replica (driver) submits its share, as a server spreads them, and no
        more than its free cache holds (fitted says what was asked and what ran)."""
        mine = share(n, driver, drivers)
        run_n, why = fit(engine, local, mine, prompt + 2048) if mine else (0, None)
        fitted[role] = {"asked": mine, "ran": run_n, "why": why}
        leases = []
        for i in range(run_n):
            ids, src = prompts.ids(prompt, salt + 100 * driver + i)
            sources.setdefault(role, []).append(src)
            leases.append(engine.submit(ids, sampling_params=SamplingParams(
                max_output_tokens=out_tokens, temperature=0.0, stop_token_ids=[])))
        return leases

    def finish(leases):
        for lease in leases:
            engine.cancel(lease)
        while engine.has_work():
            engine.step()
        local(engine).clear_prefix_cache()

    def until_all_decoding(leases, n):
        """Step until every request this replica submitted has its first token (all prompts read), or time is up."""
        seen, taken, t = set(), 0, time.time()
        while engine.has_work():
            for e in engine.step() or []:
                seen.add(e.request_id)
            taken += 1
            if agree(engine, len(seen) < len(leases)) is False:
                return taken
            if agree(engine, time.time() - t > limit_s):
                raise OutOfTime(f"{len(seen)} of {n} requests had a first token after {taken} steps and {limit_s:.0f} s")
        return taken

    salt = 1000
    current_env: dict = {}
    for s in scenarios:
        rec = {"scenario": s, "windows": []}
        current_env.clear()
        current_env.update(s.get("env") or {})
        if s.get("env"):
            rec["variant_note"] = "the variant's variables are set in every engine process for each window only" + (
                "; decode steps replay CUDA graphs captured before the variant, so a switch read when a kernel is "
                "launched does not change the captured kernels" if s["kind"] in ("decode", "mixed") else "")
        t0 = time.time()
        try:
            if s["kind"] == "decode" and s.get("same_as"):
                rec["same_as"] = s["same_as"]
            elif s["kind"] == "decode":
                leases = submit(s["batch"], s["prompt_tokens"], 100_000, salt)
                rec["steps_to_first_tokens"] = until_all_decoding(leases, s["batch"])
                step_n(5)  # steady state
                w = recorded({"what": "decode"}, lambda: settled(steps))
                rec["windows"].append(w)
                if site_steps:  # then which code launched each kernel: graphs off, Python stacks; sites only, no times
                    rec["sites_window"] = recorded({"what": "sites: decode with CUDA graphs off", "eager": True,
                                                    "pairs_with": (w or {}).get("k")}, lambda: step_n(site_steps))
                finish(leases)
            elif s["kind"] == "prefill":
                leases = submit(s["batch"], s["prompt_tokens"], 1, salt)
                n_win = int(s.get("windows", 1))
                # one window around one step at evenly spaced points of the read; the read's length is not known ahead,
                # so windows go at steps 1, 1+gap, ... with gap from the chunk count the engine reports after the first
                chunk = int(s.get("chunk") or 4096)
                total = max(1, -(-s["prompt_tokens"] * s["batch"] // chunk))
                at = sorted({max(0, int((i + 0.5) * total / n_win)) for i in range(n_win)})
                taken, done = 0, False
                # a variant's first call of its kernels compiles them (Inkling run 3: P2@release-farloop's first window,
                # 1,104 ms with 695 ms of GPU idle): one step with the switch set before the first timed window, recorded
                # apart (warm_windows) and never counted; a read too short to have such a step says so
                warm = bool(s.get("env"))
                if warm and min(at) == 0:
                    rec["warm_up"] = "none: the first timed window is the read's first step"
                    warm = False
                while not done:
                    if taken in at:
                        rec["windows"].append(recorded({"what": "prefill step", "step_index": taken, "of_about": total},
                                                       lambda: step_n(1)))
                    elif warm and taken < min(at):
                        rec.setdefault("warm_windows", []).append(recorded(
                            {"what": "variant warm-up step (not counted)", "warm": True, "step_index": taken}, lambda: step_n(1)))
                        warm = False
                    else:
                        engine.step()
                    taken += 1
                    done = not engine.has_work()
                rec["steps_taken"] = taken
                finish(leases)
            elif s["kind"] == "mixed":
                # the replies' own context: 512 tokens unless the scenario says (reply_tokens: replies that hold a long
                # history, as the benchmark's do, while another prompt is read)
                leases = submit(s["batch"], int(s.get("reply_tokens") or 512), 100_000, salt, "replies")
                until_all_decoding(leases, s["batch"])
                step_n(5)
                long = submit(1, s["prompt_tokens"], 1, salt + 500, "long_prompt")
                # no longer than the long prompt's read, so every step of the window has prompt work in it
                n_mixed = min(steps, max(1, -(-s["prompt_tokens"] // int(s.get("chunk") or 4096))))
                rec["windows"].append(recorded({"what": "decode while one long prompt is read"},
                                               lambda: settled(max(1, n_mixed - SETTLE_STEPS))))
                finish(leases + long)
            elif s["kind"] == "queue":
                t_sub = time.perf_counter()
                leases = submit(s["batch"], s["prompt_tokens"], 64, salt)
                first: dict = {}
                taken = 0
                while engine.has_work() and taken < 100_000:
                    for e in engine.step() or []:
                        first.setdefault(e.request_id, time.perf_counter() - t_sub)
                    taken += 1
                    if agree(engine, len(first) < share(s["batch"], driver, drivers)) is False:
                        break
                waits = sorted(first.values())
                if lead and waits:
                    rec["time_to_first_token_s"] = {"n": len(waits), "p50": waits[len(waits) // 2],
                                                    "p90": waits[min(len(waits) - 1, int(0.9 * len(waits)))],
                                                    "max": waits[-1]}
                rec["steps_taken"] = taken
                finish(leases)
            else:
                rec["not_run"] = f"unknown kind {s['kind']!r}"
        except OutOfTime as why:
            rec["not_finished"] = str(why)
            finish(leases if "leases" in locals() else [])
        except Exception as error:  # noqa: BLE001 - a scenario that fails is recorded, the next one still runs
            rec["error"] = f"{type(error).__name__}: {error}"[:1000]
        rec["seconds"] = round(time.time() - t0, 1)
        if sources:  # where every request's tokens came from (the benchmark's own requests, or plain text)
            rec["prompt_source"] = {"file": prompt_file, "requests": {r: v for r, v in sources.items()}}
            sources.clear()
        if fitted:  # the scenario's batch (a mixed scenario's replies), and every submission's fit when there are several
            rec["batch_on_this_replica"] = dict(fitted.get("replies") or fitted.get("requests") or next(iter(fitted.values())))
            if len(fitted) > 1:
                rec["fits"] = dict(fitted)
            fitted.clear()
        salt += 1000
        out.append(rec)
        if lead:
            with open(os.path.join(folder, "records.json"), "w") as f:
                json.dump(out, f, default=str)
    return out if lead else []
