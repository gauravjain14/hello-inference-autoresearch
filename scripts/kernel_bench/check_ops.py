"""Evaluate the equations in ops.py literally, in FP64, and compare them with each reference.py's exact().

The code below follows the TeX symbol by symbol and shares no code with reference.py except the number-format helpers
(v41fmt, k2fmt) and mxfp8/dequant functions that the equations name Q, FP8^-1 and FP4^-1. exact() keeps the BF16
rounding points of the checkpoint, so agreement is to BF16 precision, not to FP64.

Usage: /home/gaurav/anaconda3/bin/python scripts/kernel_bench/check_ops.py ~/Work/Compilers/inference-and-kernels-bench/h200/benchmarks
"""
import importlib
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops  # noqa: E402

ROOT = Path(sys.argv[1]).expanduser()
D = torch.float64
bf = lambda t: t.to(torch.bfloat16).to(D)  # noqa: E731


def task(name):
    d = ROOT / name
    for m in ("inputs", "reference", "v41fmt", "k2fmt", "routing"):
        sys.modules.pop(m, None)
    sys.path.insert(0, str(d))
    out = importlib.import_module("inputs"), importlib.import_module("reference")
    sys.path.pop(0)
    return out


def shape(name, op_id, i, got, **sym):
    """The shape printed on the page, with its symbols filled in, is the shape of the tensor just computed."""
    text = next(o for o in ops.KERNELS[name]["ops"] if o["id"] == op_id)["results"][i]["shape"]
    for k, v in sym.items():
        text = text.replace(k, str(v))
    want = [int(x) for x in text.split(" × ")]
    assert list(got) == want, (name, op_id, list(got), want)


def close(name, got, want, tol):
    err = float((got.to(D) - want.to(D)).norm() / want.to(D).norm())
    assert err < tol, (name, err)
    print(f"  {name:34s} relative difference {err:.1e}")


def qsa():
    t = "qwen4/prefill_qsa_attention"
    I, R = task(t)
    N, ctx = 40, 3001
    a = I.make(3, N, ctx, device="cpu")
    q, z, qi, keys, vals, idx, units, prow, pos, kw, bc, bs, layer = a
    L, nb = ctx + N, (ctx + N) // 4
    tok = torch.arange(L)
    k_idx = idx[prow[tok // 128].long() + layer * 128 + tok % 128].to(D)
    K, V = (c[units[tok // 128].long() + layer, tok % 128].to(D) for c in (keys, vals))
    m = bf(k_idx[:nb * 4].view(nb, 4, 128).sum(1) / 4)
    m = bf(m / (m.square().mean(-1, keepdim=True) + 1e-6).sqrt() * (1 + kw.to(D)))
    # The reference rotates in BF16 arithmetic, so every product is rounded too. In FP64 a few near-ties at the
    # top-512 cutoff would swap, which is a difference in rounding and not in the equation.
    x, y = m[:, :32], m[:, 32:64]
    c, s = bc[:, :32].to(D), bs[:, :32].to(D)
    kb = torch.cat((bf(bf(x * c) + bf(-y * s)), bf(bf(y * c) + bf(x * s)), m[:, 64:]), -1)
    shape(t, "pool", 0, kb.shape, **{"⌊L/4⌋": nb})
    S = sum(F.relu(qi[:, h].to(D) @ kb.T) for h in range(4)) / math.sqrt(128)
    shape(t, "score", 0, S.shape, **{"⌊L/4⌋": nb, "N": N})
    out = torch.zeros(N, 16, 256, dtype=D)
    for i in range(N):
        p = int(pos[i])
        B = S[i, :(p + 1) // 4].topk(512).indices
        T = torch.cat([4 * B + j for j in range(4)] + [torch.arange(4 * ((p + 1) // 4), p + 1)])
        for h in range(16):
            out[i, h] = torch.softmax(K[T, h // 8] @ q[i, h].to(D) / math.sqrt(256), 0) @ V[T, h // 8]
    shape(t, "select", 0, (N, len(B)), N=N)
    shape(t, "attend", 0, out.shape, N=N)
    Y = out.reshape(N, 4096) * torch.sigmoid(z.reshape(N, 4096).to(D))
    shape(t, "gate", 0, Y.shape, N=N)
    close(t, Y, R.exact(*a), 1e-12)


def gdn():
    t = "qwen4/decode_gdn_recurrent"
    I, R = task(t)
    B = 3
    a = I.make(5, B, device="cpu")
    x, w_in, cw, A, dl, nw, w_out, S, cs = (v.to(D) for v in a)
    p = bf(x @ w_in.T)
    shape(t, "proj", 0, p.shape, B=B)
    u, z, al, be = p[:, :8192], p[:, 8192:12288], p[:, 12288:12320], p[:, 12320:]
    U = torch.stack([cs[..., 0], cs[..., 1], cs[..., 2], u])
    mix = bf(F.silu(bf(sum(cw[:, 0, j] * U[j] for j in range(4)))))
    shape(t, "conv", 0, mix.shape, B=B)
    q, k, v = mix[:, :2048].view(B, 16, 128), mix[:, 2048:4096].view(B, 16, 128), mix[:, 4096:].view(B, 32, 128)
    norm = lambda r: (r.square().sum() + 1e-6).sqrt()  # noqa: E731
    o, S1 = torch.zeros(B, 32, 128, dtype=D), torch.zeros_like(S)
    for b in range(B):
        for h in range(32):
            kh, qh = k[b, h // 2] / norm(k[b, h // 2]), q[b, h // 2] / (math.sqrt(128) * norm(q[b, h // 2]))
            Sb = torch.exp(-torch.exp(A[h]) * F.softplus(al[b, h] + dl[h])) * S[b, h]
            S1[b, h] = Sb + torch.outer(kh, bf(torch.sigmoid(be[b, h])) * (v[b, h] - Sb.T @ kh))
            o[b, h] = bf(S1[b, h].T @ qh)
    shape(t, "state", 1, S1.shape, B=B)
    shape(t, "state", 2, o.shape, B=B)
    n = bf(nw * bf(o / (o.square().mean(-1, keepdim=True) + 1e-6).sqrt()))
    y = bf(bf(n * torch.sigmoid(z.view(B, 32, 128))).reshape(B, 4096) @ w_out.T)
    shape(t, "out", 0, y.shape, B=B)
    e = R.exact(*a)
    close(t + " y", y, e[:, :2048], 1e-9)
    close(t + " S", S1.reshape(B, -1), e[:, 26624:], 1e-12)


def q128(x):
    g = x.to(torch.float32).view(*x.shape[:-1], -1, 128)
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448
    return ((g / s).clamp(-448, 448).to(torch.float8_e4m3fn).to(D) * s.to(D)).view(x.shape)


def fp8_moe(t, seed, args, parts, out):
    I, R = task(t)
    a = I.make(seed, **args, device="cpu")
    x, Wr, Ws, Gs, Us, Ds, w13, s13, w2, s2 = parts(a)
    N = x.shape[0]
    X = x.to(D)
    big = lambda w, s: w.to(D) * s.to(D).repeat_interleave(128, 0).repeat_interleave(128, 1)  # noqa: E731
    p = torch.softmax(bf(X @ Wr.to(D).T), -1)
    w, E = p.topk(8, -1)
    w = w / w.sum(-1, keepdim=True)
    shape(t, "route", 0, w.shape, N=N)
    act = bf(bf(F.silu(bf(X @ Gs.to(D).T))) * bf(X @ Us.to(D).T))
    s = bf(bf(torch.sigmoid(bf(X @ Ws.to(D).T))) * bf(act @ Ds.to(D).T))
    shape(t, "shared", 0, s.shape, N=N)
    xh, y = q128(x), torch.zeros(N, 2048, dtype=D)
    for i in range(N):
        for j, e in enumerate(E[i].tolist()):
            W = big(w13[e], s13[e])
            G, U = W[:512], W[512:]
            u = q128(bf(F.silu(bf(xh[i] @ G.T)) * bf(xh[i] @ U.T)))
            y[i] += bf(w[i, j] * (u @ big(w2[e], s2[e]).T))
    shape(t, "w13", 0, (N * E.shape[1], u.shape[0]), **{"8N": 8 * N})
    shape(t, "w2", 0, y.shape, N=N)
    a = [v.to(D) if v.dtype == torch.float8_e4m3fn else v for v in a]      # torch cannot index FP8 on the CPU
    close(t, out(s + bf(y)), R.exact(*a), 1e-12)


def mla(t, args):
    I, R = task(t)
    a = I.make(7, **args, device="cpu")
    q, pos, cs, win, wi, ext, ei, sink, scale = a
    assert abs(scale - 1 / math.sqrt(512)) < 1e-12 and wi.shape[1] == 128 and ei.shape[1] == 512
    import v41fmt as V
    n = q.shape[0]
    def rope(v, sign):
        c, s = cs[pos.long(), None, :32].to(D), sign * cs[pos.long(), None, 32:].to(D)
        out, re, im = v.clone(), v[..., 448::2], v[..., 449::2]
        out[..., 448::2], out[..., 449::2] = re * c - im * s, re * s + im * c
        return out
    qt = rope(q.to(D), 1)
    shape(t, "rope", 0, qt.shape, R=n)
    C = torch.cat([V.dequant_rows(V.gather_rows(c_, i_).reshape(-1, c_.shape[-1]), D).view(n, -1, 512)
                   for c_, i_ in ((win, wi), (ext, ei))], 1)
    ok = torch.cat((wi, ei), 1) >= 0
    shape(t, "gather", 0, C.shape, R=n)
    o = torch.zeros(n, 64, 512, dtype=D)
    for r in range(n):
        c = C[r][ok[r]]
        ea = torch.exp(qt[r] @ c.T / math.sqrt(512))
        o[r] = ea @ c / (torch.exp(sink.to(D)) + ea.sum(-1))[:, None]
    shape(t, "attend", 0, o.shape, R=n)
    y = rope(o, -1)
    shape(t, "out", 0, y.shape, R=n)
    close(t, y, R.exact(*a), 1e-6)


def indexer(mode):
    t = "deepseek/prefill_fp4_indexer"
    I, R = task(t)
    a = I.make(9, batch=1, next_n=6, ctx=20000, ratio=1, mode=mode, device="cpu")
    q, pos, cs, om, cache, table, lens, next_n, source, cand = a
    import k2fmt as K
    n, T = q.shape[0], cache.shape[1]
    qt = K.fp4_fake_quant(K.rope_q(q, pos, cs)).to(D)
    shape(t, "query", 0, qt.shape, R=n)
    out = []
    for r in range(n):
        v = torch.arange(int(lens[r]))
        if cand.shape[1]:
            c = cand[r][cand[r] >= 0].long()
            v = (8 * c[:, None] + torch.arange(8)).flatten()
            v = v[v < lens[r]]
        k = K.dequant_keys(cache, table[r, v // T], v % T, D)
        s = sum(om[r, h].to(D) * F.relu(k @ qt[r, h]) for h in range(32))
        y = s.topk(512).values
        if mode == "source":
            b = F.pad(s, (0, -len(s) % 8), value=-math.inf).view(-1, 8).amax(-1)
            b[-1] = R.BIG                                      # the block being written is always a candidate
            y = torch.cat((y, b.topk(2048).values))
        out.append(y)
    y = torch.stack(out)
    shape(t, "select", 0, y[:, :512].shape, R=n)
    e = R.exact(*a)
    if mode == "source":
        shape(t, "select", 1, y[:, 512:].shape, R=n)
        close(f"{t} blocks", y[:, 513:], e[:, 513:], 1e-12)
    close(f"{t} {mode}", y[:, :512], e[:, :512], 1e-12)


def mxfp4():
    t = "deepseek/decode_mxfp4_moe"
    I, R = task(t)
    a = I.make(4, tokens=24, device="cpu")
    x, idx, w, w13, s13, w2, s2, start = a
    n, Q = x.shape[0], lambda v: R.mxfp8(v, D)
    xh, y, routes = Q(x), torch.zeros(x.shape[0], 5120, dtype=D), 0
    shape(t, "group", 0, xh.shape, R=n)
    for r in range(n):
        for j, e in enumerate(idx[r].tolist()):
            if not start <= e < start + w13.shape[0]:
                continue
            W = R.dequant_fp4(w13[e - start], s13[e - start], D)
            U, G = W[:2304], W[2304:]
            u = Q(w[r, j].to(D) * F.silu((xh[r] @ G.T).clamp(max=10)) * (xh[r] @ U.T).clamp(-10, 10))
            y[r] += u @ R.dequant_fp4(w2[e - start], s2[e - start], D).T
            routes += 1
    shape(t, "w13", 0, (routes, u.shape[0]), **{"|L|": routes})
    shape(t, "w2", 0, y.shape, R=n)
    close(t, y, R.exact(*a), 1e-6)


def layer():
    """The whole layer on one GPU (no all-reduce: the sum over g has one term), chained as the graph draws it."""
    t = "deepseektp4/full_decoder_layer"
    I, R = task(t)
    st, ca, W, meta = I.make(2, rows=2, next_n=1, ctx=4096, ced=False, device="cpu")
    import k2fmt as K
    import v41fmt as V
    n = 2
    Q = lambda v: R.mxfp8(v, D)  # noqa: E731
    w8 = lambda w, s: w.to(D) * torch.exp2(s.to(D) - 127).repeat_interleave(32, -1)  # noqa: E731
    lin = lambda x, w, s: bf(Q(bf(x))) @ w8(w, s).T  # noqa: E731
    rms = lambda x, w: x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * w.to(D)  # noqa: E731
    X = st.residual.to(D)
    pi, beta, C = (v.to(D) for v in (st.pre_attn, st.post_attn, st.comb_attn))

    def collapse(norm):
        return rms(sum(pi[:, m, None] * X[:, m] for m in range(4)), norm)

    def expand(y, fn, scale, base):
        new = torch.stack([beta[:, j, None] * y + sum(C[:, m, j, None] * X[:, m] for m in range(4)) for j in range(4)], 1)
        flat = new.flatten(1)
        mix = flat @ fn.to(D).T / (flat.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        return new, R._hc_split_sinkhorn(mix, scale.to(D), base.to(D))

    h = collapse(W.attn_norm_w)
    shape(t, "hc", 0, h.shape, R=n)
    ql = rms(lin(h, W.wq_a_w, W.wq_a_s), W.q_norm_w)
    qt = K.index_query(lin(ql, W.idx_wq_b_w, W.idx_wq_b_s).bfloat16().view(n, 32, 128), st.positions, ca.cos_sin).to(D)
    om = h @ W.idx_w_proj.to(D).T / math.sqrt(128 * 32)
    P, a = ca.index_cache.shape[1], torch.zeros(n, 5120, dtype=D)
    rot = lambda v, inv=False: V.rope(v, st.positions, ca.cos_sin, inverse=inv)  # noqa: E731
    q = rot(lin(ql, W.wq_b_w, W.wq_b_s).view(n, 16, 512))
    o = torch.zeros(n, 16, 512, dtype=D)
    for r in range(n):
        v = torch.arange(int(st.lengths[r]))
        page = st.index_block_table[r, v // P].long()
        k = K.dequant_keys(ca.index_cache, page, v % P, D)
        top = sum(om[r, i] * F.relu(k @ qt[r, i]) for i in range(32)).topk(min(512, len(v))).indices
        win = st.win_idx[r][st.win_idx[r] >= 0]
        c = torch.cat((V.dequant_rows(V.gather_rows(ca.win_cache, win), D),
                       V.dequant_rows(V.gather_rows(ca.ext_cache, page[top] * P + top % P), D)))
        ea = torch.exp(q[r] @ c.T / math.sqrt(512))
        o[r] = ea @ c / (torch.exp(W.attn_sink.to(D)) + ea.sum(-1))[:, None]
    shape(t, "index", 0, (n, len(top)), R=n)
    g = rot(o, True).reshape(n, 2, 4096)
    a = lin(torch.cat([lin(g[:, i], W.wo_a_w[i], W.wo_a_s[i]) for i in range(2)], -1), W.wo_b_w, W.wo_b_s)
    shape(t, "mla", 0, a.shape, R=n)
    X, (pi, beta, C) = expand(a, W.hc_ffn_fn, W.hc_ffn_scale, W.hc_ffn_base)
    shape(t, "hc", 1, X.shape, R=n)
    h = collapse(W.ffn_norm_w)
    p = F.softplus(h @ W.gate_w.to(D).T).sqrt()
    E = (p + W.gate_bias.to(D)).topk(6).indices
    w = p.gather(1, E)
    w = 1.5 * w / w.sum(-1, keepdim=True)
    xh, y = bf(Q(bf(h))), torch.zeros(n, 5120, dtype=D)
    glu = lambda x, G, U: F.silu((x @ G.T).clamp(max=10)) * (x @ U.T).clamp(-10, 10)  # noqa: E731
    for i in range(n):
        for j, e in enumerate((E[i] - meta.start).tolist()):
            if 0 <= e < 96:
                m = R.dequant_fp4_b32(W.w13[e], W.s13[e], D)
                y[i] += Q(w[i, j] * glu(xh[i], m[2304:], m[:2304])) @ R.dequant_fp4_b32(W.w2[e], W.s2[e], D).T
    shape(t, "moe", 0, y.shape, R=n)
    s = Q(glu(xh, w8(W.sw1, W.sw1_s), w8(W.sw3, W.sw3_s))) @ w8(W.sw2, W.sw2_s).T
    shape(t, "shared", 0, s.shape, R=n)
    X, coef = expand(y + s, W.hc_next_fn, W.hc_next_scale, W.hc_next_base)
    e = R.exact(st, ca, W, meta)
    close(t, X, e[0], 4e-3)                                  # res_out is returned in BF16
    for name, m, x in zip(("pi", "beta", "C"), coef, e[1:]):
        close(f"{t} {name}", m, x, 1e-6)


if __name__ == "__main__":
    torch.manual_seed(0)
    which = sys.argv[2:] or ["qsa", "gdn", "pmoe", "dmoe", "pmla", "dmla", "idx", "mxfp4", "layer"]
    run = {
        "qsa": qsa, "gdn": gdn, "mxfp4": mxfp4, "layer": layer,
        "pmoe": lambda: fp8_moe("qwen4/prefill_fp8_moe", 1, dict(tokens=8, routing="uniform"),
                                lambda a: (a[0], a[1][1024:1280], a[1][1280:1281], a[1][:512], a[1][512:1024], *a[2:]), bf),
        "dmoe": lambda: fp8_moe("qwen4/decode_fp8_moe", 1, dict(rows=6), lambda a: a, lambda y: y),
        "pmla": lambda: mla("deepseek/prefill_sparse_mla", dict(batch=1, q=6, ext="fp4", ctx=8192)),
        "dmla": lambda: mla("deepseek/decode_sparse_mla", dict(batch=2, q=6, ext="fp4", ctx=8192)),
        "idx": lambda: [indexer(m) for m in ("dense", "source", "ced")],
    }
    for k in which:
        run[k]()
