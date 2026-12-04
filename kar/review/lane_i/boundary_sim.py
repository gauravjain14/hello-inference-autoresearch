"""CPU simulation of the window-boundary test: one query per row, matching keys at distance 1023 (visible) and 1024
(masked); every other key zero. Checks the test's detection of window +-1 at the test tolerance."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.manual_seed(0)
for heads, kv in ((24, 8), (6, 1)):
    G = heads // kv
    lengths = [1300, 2000, 5000]
    for shift in (0, -1, 1):
        out_all = []
        for L in lengths:
            q = torch.randn(heads, 128).bfloat16().float()
            k = torch.zeros(L, kv, 128); v = torch.randn(L, kv, 128).bfloat16().float()
            pos = L - 1
            for dist in (1023, 1024):  # the KV head's key matches the mean of its G queries, scaled to dominate
                k[pos - dist] = torch.stack([q[g * G:g * G + G].mean(0) for g in range(kv)]) * 50
            keys, vals = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)  # [L, heads, 128]
            raw = torch.einsum("hd,khd->hk", q, keys) / 128 ** 0.5
            dist = pos - torch.arange(L)
            vis = (dist >= 0) & (dist <= 1023 + shift)
            p = raw.masked_fill(~vis, -torch.inf).softmax(-1)
            out_all.append(torch.einsum("hk,khd->hd", p, vals))
        out = torch.stack(out_all)
        if shift == 0:
            ref = out
            print(f"heads={heads} max weight at dist1023:", )
        else:
            tol = 0.002 + 0.02 * ref.abs()
            print(f"heads={heads} shift={shift:+d} detected={bool(((out-ref).abs()>tol).any())} max|diff|={float((out-ref).abs().max()):.3f}")
