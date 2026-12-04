"""Calibrate the lossy KL budget (docs/quantization.md): a BF16 model against its FP8 version and planted scale bugs.

Loads a Hugging Face causal LM in BF16 and converts its linears with the engine's own FP8 code
(engine/resin/models/cuda/resin_models_cuda/fp8.py: torch._scaled_mm on CUDA, the same rounding emulated on CPU). It
then scores fixed text, teacher-forced, against the BF16 logits. One JSON row per variant: correct FP8, then three
planted bugs with the load check bypassed (BUGS). Each row has the full-vocabulary KL(BF16 || variant) per token, k3
on the actual next tokens (the gate's estimator), and top-1 agreement; the correct FP8 row adds the load check's
report. The budget goes between correct FP8's KL and the smallest bug's.

    python infra/launcher/fp8_calibrate.py --model <hf dir> --text docs/fidelity_gate.md --text arc/spec.py \
        --tokens 384 --device cpu --out fp8_calibration.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUGS = ("mid-depth down_proj scale x4", "every scale x448/240 (the E4M3FNUZ max)",
        "every scale on its neighbour's channel")


def compare(ids: list, ref: list, got: list) -> dict:
    """KL(ref || got) per token over the full vocabulary, k3 on each sequence's actual next tokens, top-1 agreement."""
    kl = k3 = top1 = 0.0
    n = n_next = 0
    for seq, p_logits, q_logits in zip(ids, ref, got):
        lp, lq = p_logits.float().log_softmax(-1), q_logits.float().log_softmax(-1)
        kl += float((lp.exp() * (lp - lq)).sum())
        nxt = seq.reshape(-1)[1:, None]
        log_ratio = (lq[:-1].gather(1, nxt) - lp[:-1].gather(1, nxt)).squeeze(1)
        k3 += float((log_ratio.exp() - 1 - log_ratio).sum())
        top1 += float((lp.argmax(-1) == lq.argmax(-1)).sum())
        n, n_next = n + lp.shape[0], n_next + lp.shape[0] - 1
    return {"tokens": n, "kl_mean": kl / n, "k3_actual_mean": k3 / max(n_next, 1), "top1_agree": top1 / n}


def plant(model, bug: str, fp8) -> None:
    """One of BUGS, applied to a model whose linears are already FP8."""
    named = [(name, m) for name, m in model.named_modules() if isinstance(m, fp8.Fp8Linear)]
    if bug == BUGS[0]:
        downs = [m for name, m in named if name.endswith("down_proj")]
        downs[len(downs) // 2].weight_scale.mul_(4)
    elif bug == BUGS[1]:
        for _, m in named:
            m.weight_scale.mul_(448 / 240)
    elif bug == BUGS[2]:
        for _, m in named:
            m.weight_scale.copy_(m.weight_scale.roll(1, dims=0))
    else:
        raise ValueError(f"unknown bug {bug!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="a Hugging Face checkpoint directory (BF16)")
    ap.add_argument("--text", action="append", required=True, help="a text file to score (repeatable)")
    ap.add_argument("--tokens", type=int, default=384, help="tokens per text")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-fast-accum", action="store_true", help="exact FP8 accumulation in _scaled_mm")
    ap.add_argument("--out", required=True, help="JSON lines, appended")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "engine" / "resin" / "models" / "cuda"))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from resin_models_cuda import fp8

    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(a.device).eval()
    ids = [torch.tensor(tok(Path(t).read_text()).input_ids[:a.tokens], device=a.device)[None] for t in a.text]

    def logits(model) -> list:
        with torch.no_grad():
            return [model(i).logits[0].float().cpu() for i in ids]

    ref = logits(base)
    settings = fp8.Fp8Settings(fast_accum=not a.no_fast_accum)
    for variant in ("correct FP8", *BUGS):
        model = copy.deepcopy(base)
        report = fp8.prepare_fp8_modules(model, settings)
        if variant in BUGS:
            plant(model, variant, fp8)
        row = {"model": a.model, "device": a.device, "fast_accum": settings.fast_accum, "variant": variant,
               **compare([i.cpu() for i in ids], ref, logits(model)),
               **({"load_check": report} if variant not in BUGS else {})}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        del model


if __name__ == "__main__":
    main()
