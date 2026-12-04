"""CPU check: which planted mutations does test_gated_attention_matches_dense_on_this_architecture detect?

Replays the test's inputs (seed 281 for every case is not reproduced exactly; each case uses its own seed), computes the
dense reference and mutated variants on CPU, and applies the test's tolerance (rtol 0.02, atol 0.002). Mutations:
window off by one (-1, +1), no sink, LSE in log2, LSE from unscaled scores.
"""
import json
import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

torch.set_num_threads(min(24, os.cpu_count() or 8))


def dense(q, relative, keys, values, lengths, tokens, window, G, window_shift=0):
    """Per-row dense attention on CPU: output [B,T,H,D], lse [B,T,H] (natural, scaled scores), lse_raw (unscaled)."""
    out, lse, lse_raw = [], [], []
    win = None if window is None else window + window_shift
    for b, L in enumerate(lengths):
        pos = torch.arange(L - tokens, L)
        k_idx = torch.arange(L)
        k = keys[b][:L].repeat_interleave(G, 1)  # [L, H, D]
        v = values[b][:L].repeat_interleave(G, 1)
        raw = torch.einsum("thd,khd->thk", q[b], k)
        dist = pos[:, None] - k_idx[None, :]
        bias = relative[b].gather(-1, dist.clamp(0, 1023)[:, None, :].expand(-1, q.shape[2], -1))
        bias = bias * ((dist >= 0) & (dist < 1024))[:, None, :]
        visible = dist >= 0
        if win is not None:
            visible = visible & (dist <= win)
        scaled = (raw / math.sqrt(128) + bias).masked_fill(~visible[:, None, :], -torch.inf)
        unscaled = (raw + bias).masked_fill(~visible[:, None, :], -torch.inf)
        out.append(torch.einsum("thk,khd->thd", scaled.softmax(-1), v))
        lse.append(scaled.logsumexp(-1))
        lse_raw.append(unscaled.logsumexp(-1))
    return torch.stack(out), torch.stack(lse), torch.stack(lse_raw)


def gated(output, lse, gate, sinks):
    return (output * gate.sigmoid() * (lse - sinks).sigmoid()[..., None]).bfloat16().float()


def detected(actual, expected):
    tol = 0.002 + 0.02 * expected.abs()
    return bool(((actual - expected).abs() > tol).any())


def run_case(heads, kv, tokens, window, history, seed):
    torch.manual_seed(seed)
    G = heads // kv
    lengths = [max(h, tokens + 1) for h in history]
    B = len(lengths)
    maxlen = max(lengths)
    keys = torch.randn(B, maxlen, kv, 128).bfloat16().float()
    values = torch.randn(B, maxlen, kv, 128).bfloat16().float()
    q = (torch.randn(B, tokens, heads, 128).bfloat16() * 0.2).float()
    relative = (torch.randn(B, tokens, heads, 1024).bfloat16() * 0.05).float()
    gate = torch.randn(B, tokens, heads, 128).bfloat16().float()
    sinks = (torch.randn(B, tokens, heads) * 2 + 7).bfloat16().float()
    res = {}
    for step in range(2):
        if step:
            lengths = [x - 1 for x in lengths]
            q = q * -0.75
            relative = relative * -0.5
            gate = gate + 0.125
        out, lse, lse_raw = dense(q, relative, keys, values, lengths, tokens, window, G)
        ok = gated(out, lse, gate, sinks)
        muts = {
            "no_sink": gated(out, lse, gate, torch.full_like(sinks, -1e9)),
            "lse_log2": gated(out, lse / math.log(2), gate, sinks),
            "lse_unscaled": gated(out, lse_raw, gate, sinks),
        }
        if window is not None:
            for shift, name in ((-1, "window_minus1"), (1, "window_plus1")):
                o2, l2, _ = dense(q, relative, keys, values, lengths, tokens, window, G, shift)
                muts[name] = gated(o2, l2, gate, sinks)
        for name, val in muts.items():
            res[name] = res.get(name, False) or detected(val, ok)
    return res


CASES = []
for window in (None, 1023):
    for tokens in (1, 8, 136, 1100):
        for heads, kv in ((24, 8), (6, 1)):
            for history in ((1151, 1153), (40, 4099, 2000, 97)):
                CASES.append((heads, kv, tokens, window, history))

rows = []
for i, (heads, kv, tokens, window, history) in enumerate(CASES):
    r = run_case(heads, kv, tokens, window, history, seed=1000 + i)
    rows.append(dict(heads=heads, kv=kv, tokens=tokens, window=window, history=list(history), **r))
    print(json.dumps(rows[-1]), flush=True)
names = ("no_sink", "lse_log2", "lse_unscaled", "window_minus1", "window_plus1")
for n in names:
    app = [r for r in rows if n in r]
    print(n, f"{sum(r[n] for r in app)}/{len(app)} detected; missed:",
          [(r["heads"], r["tokens"], r["window"], r["history"]) for r in app if not r[n]][:6])
