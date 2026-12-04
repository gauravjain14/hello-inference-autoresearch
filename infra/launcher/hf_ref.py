"""The Hugging Face Transformers reference (docs/bringup_g1.md): the oracle and the accuracy eval for a model no vLLM
build loads, written as the vLLM reference writes them (infra/launcher/vllm_app.reference), so the fidelity gate and
its band (fidelity.ab_band) read them unchanged. It runs in the reference app's image; it is not a serving engine, so
it gives no performance bar.

Its noise band is its own: pass A scores each sequence alone, pass B scores them again padded together in batches
(other shapes, other kernels). Teacher-forced log-probs at position t are the distribution of token t given the tokens
before it, vLLM's prompt_logprobs convention; position 0 has none.
"""
from __future__ import annotations

import numpy as np


def servable(path: str) -> dict:
    """CPU: does this image's Transformers load the checkpoint as a causal LM? Its own config loader, and a model class
    for the config in AutoModelForCausalLM's mapping (no trust_remote_code: no code from the checkpoint runs)."""
    import transformers
    from transformers import AutoConfig
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    out: dict = {"engine": "transformers", "version": transformers.__version__, "commit": None}
    try:
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
    except Exception as e:  # noqa: BLE001
        return {**out, "ok": False, "stage": "config", "cause": f"{type(e).__name__}: {' '.join(str(e).split())}"[:600]}
    mt = getattr(cfg, "model_type", None)
    archs = list(getattr(cfg, "architectures", None) or [])
    base = {**out, "model_type": mt, "architectures": archs}
    if mt not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return {**base, "ok": False, "stage": "registry",
                "cause": f"Transformers {transformers.__version__} has no causal-LM class for model type {mt!r}"}
    return {**base, "ok": True, "stage": "registry", "cause": None,
            "model_class": MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[mt]}


def score(model, seqs: list[list[int]], k: int, pad_id: int, chunk: int = 4096) -> list[tuple]:
    """Teacher-forced top-k ids, their log-probs and the actual token's log-prob per position, for sequences scored
    together, right-padded (padding after a causal sequence changes nothing before it). Log-softmax in fp32, in chunks
    of positions so a long row's vocabulary-wide log-probs never exist all at once."""
    import torch

    n = max(len(s) for s in seqs)
    dev = model.get_input_embeddings().weight.device
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    out = []
    for i, s in enumerate(seqs):
        size = len(s)
        tid = np.full((size, k), -1, dtype=np.int32)
        lps = np.full((size, k), -np.inf, dtype=np.float32)
        actual = np.full(size, np.nan, dtype=np.float32)
        nxt = torch.tensor(s[1:], dtype=torch.long, device=logits.device)
        for a in range(0, size - 1, chunk):
            b = min(size - 1, a + chunk)
            lp = torch.log_softmax(logits[i, a:b].float(), dim=-1)
            top = lp.topk(k, dim=-1)
            tid[a + 1:b + 1] = top.indices.cpu().numpy()
            lps[a + 1:b + 1] = top.values.cpu().numpy()
            actual[a + 1:b + 1] = lp.gather(-1, nxt[a:b, None])[:, 0].cpu().numpy()
        out.append((tid, lps, actual))
    return out


def batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Pass B's batches: rows of similar length together, at most `budget` padded tokens each. A row too long to pair
    is scored alone, as in pass A, and contributes no noise to the band."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out: list[list[int]] = []
    for i in order:
        if out and (len(out[-1]) + 1) * lengths[i] <= budget:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def generate(model, prompts: list[list[int]], max_new: int, pad_id: int, eos_ids: set[int],
             batch: int = 1) -> list[tuple[list[int], str]]:
    """Greedy continuations: (generated ids up to and including the first end-of-sequence id, finish reason). batch 1
    for the oracle (each continuation exactly as the model alone gives it); larger, left-padded, for GSM8K."""
    import torch

    dev = model.get_input_embeddings().weight.device
    res: list = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for j in range(0, len(order), batch):
        idx = order[j:j + batch]
        n = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prompts[i]
            ids[r, n - len(p):] = torch.tensor(p, dtype=torch.long)
            att[r, n - len(p):] = 1
        with torch.no_grad():
            g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new,
                               do_sample=False, pad_token_id=pad_id, eos_token_id=sorted(eos_ids) or None)
        for r, i in enumerate(idx):
            new = g[r, n:].tolist()
            cut = next((t + 1 for t, x in enumerate(new) if x in eos_ids), None)
            res[i] = (new[:cut], "stop") if cut else (new, "length")
    return res
