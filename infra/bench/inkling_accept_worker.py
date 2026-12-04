"""The acceptance check (docs/inkling_acceptance.md): one engine, the fixed benchmark's own request prompts, the same
requests at each temperature in turn; per temperature, the drafter's acceptance length = 1 + accepted drafts per verify block
(the runner's SpeculativeStats, as the server's resin:spec_accepted_tokens / resin:spec_verify_rows and
arc.agentx_metrics count it, and as vLLM's acceptance length is defined). Replies ignore stop tokens and run to max_tokens, as AgentX's ignore_eos.

Then, with `estimate`, the same temperatures again with decode run eagerly (the same sampler, seeds and offsets as the
graphs) and the draft and target distributions read at every verify block: per block, along the drafts actually
proposed, the expected accepted drafts under three verification rules on the same distributions (Estimator):
  coupled    Resin's rule: draft j and target j are drawn by inverse CDF in vocabulary order from ONE shared uniform
             (the same request seed and offset + j x SAMPLING_OFFSET_STRIDE), kept on an exact match;
             P(match | draft x) = |I_p(x) n I_q(x)| / q(x), I the token's CDF interval
  rejection  rejection sampling (Leviathan et al. 2023): min(1, p(x)/q(x))
  independent independently drawn samples, kept on an exact match: p(x)
At temperature 0 all three are argmax agreement. The coupled estimate must reproduce the measured (eager) acceptance:
that checks the method; the rejection estimate is what rejection sampling would give this drafter on these requests.

With RESIN_SPEC_VERIFY set in its environment (the caller's), the engine verifies by that rule; the record names the
rule the engine read and, per temperature, each reply's tokens' sha256 (and the tokens at temperature 0), so runs under
two rules can be compared reply by reply (greedy replies must be identical: resin.backend.cuda.verification).

  config: {checkpoint, engine (a named setting's), prompts (agentx_prompts' file), target, n, max_tokens, temperatures,
           out, estimate (bool)}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback


class Estimator:
    """Wraps the runner's eager sampler: keeps each draft step's logits and token, and at the verify step scores the
    block under each rule (see the module's docstring). Sums are over verify blocks (one per decoding row per step)."""

    RULES = ("coupled", "rejection", "independent")

    def __init__(self, runner, gamma: int):
        self.runner, self.gamma, self.orig = runner, gamma, runner._sample
        self.temperature = 1.0
        self.reset()
        runner._sample = self.sample

    def reset(self) -> None:
        self.drafts: list = []
        self.blocks = 0
        self.sum = {r: 0.0 for r in self.RULES}
        self.sumsq = {r: 0.0 for r in self.RULES}
        self.alpha = {r: [0.0] * self.gamma for r in ("rejection", "independent")}
        self.skipped = 0

    def sample(self, values, plan, step=None):
        out = self.orig(values, plan, step)
        if step is not None:
            self.drafts.append((values, out.clone()))
        else:
            self.score(values)
            self.drafts = []
        return out

    def score(self, logits) -> None:
        import torch
        g = self.gamma
        if len(self.drafts) != g:
            self.skipped += 1
            return
        q_logits = torch.stack([d[0] for d in self.drafts], 1).float()  # rows, gamma, vocab
        x = torch.stack([d[1].reshape(-1) for d in self.drafts], 1).long()  # rows, gamma
        rows, vocab = q_logits.shape[0], q_logits.shape[-1]
        p_logits = logits.reshape(rows, -1, logits.shape[-1])[:, :g, :vocab].float()
        if self.temperature <= 0:
            hit = (p_logits.argmax(-1) == x).double()
            c = {r: hit for r in self.RULES}
        else:
            p = torch.softmax(p_logits / self.temperature, -1)
            q = torch.softmax(q_logits / self.temperature, -1)
            px = p.gather(-1, x[..., None]).squeeze(-1).double()
            qx = q.gather(-1, x[..., None]).squeeze(-1).double().clamp_min(1e-30)
            fp = p.double().cumsum(-1).gather(-1, x[..., None]).squeeze(-1)
            fq = q.double().cumsum(-1).gather(-1, x[..., None]).squeeze(-1)
            overlap = (torch.minimum(fp, fq) - torch.maximum(fp - px, fq - qx)).clamp_min(0)
            c = {"coupled": (overlap / qx).clamp(max=1), "rejection": (px / qx).clamp(max=1), "independent": px}
            for j, v in enumerate(torch.minimum(p, q).sum(-1).double().sum(0).tolist()):
                self.alpha["rejection"][j] += v
            for j, v in enumerate((p * q).sum(-1).double().sum(0).tolist()):
                self.alpha["independent"][j] += v
        for r in self.RULES:
            e = c[r].cumprod(1).sum(1)  # expected accepted drafts per block, along the drafts proposed
            self.sum[r] += float(e.sum())
            self.sumsq[r] += float((e * e).sum())
        self.blocks += rows

    def result(self) -> dict:
        n = max(1, self.blocks)
        out = {"blocks": self.blocks, "skipped_steps": self.skipped}
        for r in self.RULES:
            mean = self.sum[r] / n
            var = max(0.0, self.sumsq[r] / n - mean * mean)
            out[r] = {"acceptance_length": round(1 + mean, 4), "stderr": round((var / n) ** 0.5, 4)}
        out["alpha_per_position"] = {r: [round(v / n, 4) for v in a] for r, a in self.alpha.items()} \
            if self.temperature > 0 else "temperature 0: argmax agreement"
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out: dict = {"temperatures": {}}
    try:
        import torch
        from deploy.models import create_runner, get_model, prepare_runtime
        from resin import Engine, SamplingParams, SchedulerConfig
        from resin.backend.cuda import verification
        out["rule"] = verification.rule()
        t0 = time.time()
        e = cfg["engine"]
        spec = get_model("inkling2-mini")
        torch.cuda.set_device(0)
        prepare_runtime(spec)
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=e["context"],
                               max_batch_size=e["max_batch"], prefill_chunk_size=e["chunk"],
                               draft_tokens=e["draft_tokens"], gpu_memory_utilization=e["gmu"])
        runner.capture_cuda_graphs()
        bt = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
        engine = Engine(runner, max_running_requests=e["max_batch"], context_length=e["context"],
                        prefix_cache=e.get("prefix_cache", True), enable_overlap=e.get("enable_overlap", True),
                        scheduler_config=SchedulerConfig(max_batch_tokens=bt, prefill_chunk_size=e["chunk"]))
        rows = json.load(open(cfg["prompts"]))["targets"][cfg["target"]][: cfg["n"]]
        out.update(ready_s=round(time.time() - t0, 1), device=torch.cuda.get_device_name(0), prompts=len(rows),
                   prompt_tokens=[len(r["ids"]) for r in rows],
                   prompt_kinds=sorted({r.get("kind") for r in rows}))
        passes = [("graphs", t) for t in cfg["temperatures"]]
        if cfg.get("estimate"):
            passes += [("eager", t) for t in cfg["temperatures"]]
        est = None
        for mode, temp in passes:
            if mode == "eager" and est is None:  # decode eagerly from here: the same sampler, seeds and offsets
                runner._graph_forward = lambda *a, **k: None
                est = Estimator(runner, e["draft_tokens"])
            if est is not None:
                est.temperature = float(temp)
                est.reset()
            before = dict(runner.speculative_stats())  # the runner's counters (inkling2/cuda.py speculative_stats)
            leases = [engine.submit(r["ids"], sampling_params=SamplingParams(
                max_output_tokens=cfg["max_tokens"], temperature=float(temp), stop_token_ids=[])) for r in rows]
            t, steps = time.perf_counter(), 0
            while engine.has_work():
                engine.step()
                steps += 1
            after = dict(runner.speculative_stats())
            d = {k: after[k] - before[k] for k in ("blocks", "drafts", "accepted", "emitted")}
            replies = [list(map(int, lease.take_result())) for lease in leases]
            tokens = sum(len(r) for r in replies)
            shas = [hashlib.sha256(json.dumps(r).encode()).hexdigest()[:16] for r in replies]
            key = str(temp) if mode == "graphs" else f"{temp} eager"
            out["temperatures"][key] = {
                **d, "acceptance_length": round(1 + d["accepted"] / d["blocks"], 4) if d["blocks"] else None,
                "accepted_per_draft": round(d["accepted"] / d["drafts"], 4) if d["drafts"] else None,
                "tokens": tokens, "steps": steps, "seconds": round(time.perf_counter() - t, 1), "reply_sha256": shas,
                **({"replies": replies} if float(temp) == 0.0 else {}),
                **({"estimate": est.result()} if est is not None else {})}
            print(f"[accept] T={key}: {json.dumps(out['temperatures'][key])}", flush=True)
            engine.clear_prefix_cache()  # each temperature reads its prompts the same way
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:1500]
        out["traceback"] = traceback.format_exc()[-3000:]
    json.dump(out, open(cfg["out"], "w"), indent=1, default=str)
    print(f"[accept] done error={out.get('error')}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
