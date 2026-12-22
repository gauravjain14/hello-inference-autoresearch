r"""What each benchmark kernel computes, written the way a paper would: equations, tensor shapes and a dataflow graph.

Everything here was written from the task's reference.py. check_ops.py evaluates the same equations in FP64 on small
inputs and compares them with reference.py's own exact().

op:    id, name, and one or more (TeX, shape, format) results. The format is what the reference hands to the next op.
where: the symbols the equations use, with TeX between dollar signs.
graph: nodes (id, kind, text, sub, column, row) and edges (from, to, symbol, shape, route).
         kind   op   a numbered step; the id is the op's id, or "id:n" when a step is drawn more than once
                io   an input or output tensor          mem  a cache or state that stays in memory
         route  h    right side to left side            v    straight up or down
                hv   right, then up or down into it     vh   up or down, then right into it
                over / under   around the row, above or below it          v2  a tensor that is read and written back
"""
from __future__ import annotations


def op(id, name, *results):
    return {"id": id, "name": name, "results": [dict(zip(("tex", "shape", "fmt"), r)) for r in results]}


def graph(nodes, edges):
    return {"nodes": [dict(zip(("id", "kind", "text", "sub", "c", "r"), n)) for n in nodes],
            "edges": [dict(zip(("a", "b", "sym", "shape", "route"), e)) for e in edges]}


ROUTE_EQ = (r"p_i=\mathrm{softmax}\left(x_iW_{r}^{\top}\right),\quad E_i=\underset{e}{\mathrm{top8}}\;p_{ie},"
            r"\quad w_{ie}=\frac{p_{ie}}{\sum_{e'\in E_i}p_{ie'}}")
SHARED_EQ = (r"s_i=\sigma\left(x_iW_{s}^{\top}\right)\left[\mathrm{SiLU}\left(x_iG_{s}^{\top}\right)\odot "
             r"x_iU_{s}^{\top}\right]D_{s}^{\top}")
MLA_OPS = [
    op("rope", "Query RoPE", (r"\tilde{q}_{rh}=\mathrm{RoPE}_{p_r}\left(q_{rh}\right)", "R × 64 × 512", "BF16")),
    op("gather", "Gather KV", (r"C_r=\left[\,\mathrm{FP8}^{-1}\left(K^{win}[W_r]\right)\,;\;"
                               r"\mathrm{FP4}^{-1}\left(K^{ext}[I_r]\right)\right]", "R × 640 × 512", "FP32")),
    op("attend", "Attention", (r"o_{rh}=\frac{\sum_{t}e^{a_{rht}}\,c_{rt}}{e^{\lambda_h}+\sum_{t}e^{a_{rht}}},\quad "
                               r"a_{rht}=\frac{\tilde{q}_{rh}^{\top}c_{rt}}{\sqrt{512}}", "R × 64 × 512", "BF16")),
    op("out", "Inverse RoPE", (r"y_{rh}=\mathrm{RoPE}_{p_r}^{-1}\left(o_{rh}\right)", "R × 64 × 512", "BF16")),
]
MLA_WHERE = [
    r"$R$ query rows",
    r"$p_r$ position of row $r$",
    r"$c_{rt}$ row $t$ of $C_r$, used as both key and value",
    r"$K^{win},K^{ext}$ FP8 window cache and FP4 compressed cache",
    r"$W_r$ its 128 most recent tokens",
    r"$I_r$ its 512 rows picked by the indexer",
    r"$\lambda_h$ attention sink of head $h$",
]
MLA_GRAPH = graph(
    [("q", "io", "q", "R×64×512", 0, 0), ("rope", "op", "", "last 64 dims", 1, 0), ("attend", "op", "", "one KV head", 2, 0),
     ("out", "op", "", "last 64 dims", 3, 0), ("y", "io", "y", "R×64×512", 4, 0),
     ("kv", "mem", "KV cache", "FP8 + FP4 pages", 0, 1), ("gather", "op", "", "decode to values", 1, 1)],
    [("q", "rope", "", "", "h"), ("rope", "attend", "q̃", "R×64×512", "h"), ("attend", "out", "o", "R×64×512", "h"),
     ("out", "y", "", "", "h"), ("kv", "gather", "", "", "h"), ("gather", "attend", "C", "R×640×512", "hv")])

KERNELS = {
    "qwen4/prefill_qsa_attention": dict(
        reference="PyTorch",
        does="Each new token scores 4-token blocks of the KV cache, keeps the best 512, and attends only to those.",
        ops=[
            op("pool", "Block keys", (r"\bar{k}_b=\mathrm{RoPE}\left(\mathrm{RMSNorm}\left(\frac{1}{4}\sum_{t\in b}"
                                      r"k_t^{idx}\right)\right)", "⌊L/4⌋ × 128", "BF16")),
            op("score", "Score", (r"s_{ib}=\frac{1}{\sqrt{128}}\sum_{h=1}^{4}\mathrm{ReLU}\left(\bar{q}_{ih}^{\top}"
                                  r"\bar{k}_b\right)", "N × ⌊L/4⌋", "FP32")),
            op("select", "Select", (r"B_i=\underset{b<\lfloor(p_i+1)/4\rfloor}{\mathrm{top512}}\;s_{ib}", "N × 512", "indices")),
            op("attend", "Sparse attention",
               (r"a_{ih}=\sum_{t\in T_i}\underset{t\in T_i}{\mathrm{softmax}}\left(\frac{q_{ih}^{\top}k_{t,g(h)}}"
                r"{\sqrt{256}}\right)v_{t,g(h)}", "N × 16 × 256", "BF16")),
            op("gate", "Gate", (r"y_i=a_i\odot\sigma\left(z_i\right)", "N × 4096", "BF16")),
        ],
        where=[
            r"$N$ new tokens",
            r"$\bar{q},q,z$ index query, attention query and gate input",
            r"$L$ cached + new tokens",
            r"$p_i$ position of token $i$",
            r"$T_i$ tokens in the blocks $B_i$, plus the unfinished block up to $p_i$",
            r"$g(h)=\lfloor h/8\rfloor$ KV head shared by 8 query heads",
        ],
        graph=graph(
            [("k", "mem", "Index keys", "L×128", 0, 1), ("pool", "op", "", "", 1, 1), ("score", "op", "", "4 heads", 2, 1),
             ("select", "op", "", "top-512", 3, 1), ("attend", "op", "", "16 Q, 2 KV heads", 4, 1), ("gate", "op", "", "", 5, 1),
             ("y", "io", "y", "N×4096", 6, 1), ("qi", "io", "q̄", "N×4×128", 2, 0), ("q", "io", "q", "N×16×256", 4, 0),
             ("z", "io", "z", "N×4096", 5, 0), ("kv", "mem", "KV cache", "L×2×256, BF16", 4, 2)],
            [("k", "pool", "", "", "h"), ("pool", "score", "k̄", "⌊L/4⌋×128", "h"), ("score", "select", "s", "N×⌊L/4⌋", "h"),
             ("select", "attend", "B", "N×512", "h"), ("attend", "gate", "a", "N×4096", "h"), ("gate", "y", "", "", "h"),
             ("qi", "score", "", "", "v"), ("q", "attend", "", "", "v"), ("z", "gate", "", "", "v"), ("kv", "attend", "", "", "v")])),
    "qwen4/prefill_fp8_moe": dict(
        reference="Triton",
        does="Every prompt token goes to 8 of 256 FP8 experts and one shared expert.",
        ops=[
            op("route", "Route", (ROUTE_EQ, "N × 8", "FP32")),
            op("shared", "Shared expert", (SHARED_EQ, "N × 2048", "BF16")),
            op("scatter", "Group tokens", (r"\hat{x}_i=Q\left(x_i\right),\quad \pi=\underset{(i,e)}{\mathrm{argsort}}\;e",
                                           "8N", "indices")),
            op("w13", "W13 + SwiGLU", (r"u_{ie}=Q\left(\mathrm{SiLU}\left(\hat{x}_iG_e^{\top}\right)\odot "
                                       r"\hat{x}_iU_e^{\top}\right),\quad e\in E_i", "8N × 512", "FP8")),
            op("w2", "W2 + combine", (r"y_i=s_i+\sum_{e\in E_i}w_{ie}\,u_{ie}D_e^{\top}", "N × 2048", "BF16")),
        ],
        where=[
            r"$N$ prompt tokens",
            r"$Q$ FP8 rounding, one scale per 128 values",
            r"$G,U,D$ gate, up and down weights: FP8 for experts $e$, BF16 for the shared expert $s$",
            r"W13 is $G$ and $U$ stored together; W2 is $D$",
        ],
        graph=graph(
            [("x", "io", "x", "N×2048", 0, 1), ("route", "op", "", "256 experts, top-8", 1, 1), ("scatter", "op", "", "sort routes by e", 2, 1),
             ("w13", "op", "", "256×1024×2048 FP8", 3, 1), ("w2", "op", "", "256×2048×512 FP8", 4, 1), ("y", "io", "y", "N×2048", 5, 1),
             ("shared", "op", "", "BF16", 2, 0)],
            [("x", "route", "", "", "h"), ("route", "scatter", "E", "N×8", "h"), ("scatter", "w13", "x̂, π", "8N", "h"),
             ("w13", "w2", "u", "8N×512", "h"), ("w2", "y", "", "", "h"), ("x", "shared", "", "", "vh"),
             ("shared", "w2", "s", "N×2048", "hv"), ("route", "w2", "w", "N×8", "under")])),
    "qwen4/decode_fp8_moe": dict(
        reference="PyTorch",
        does="The expert layer during generation: 1 to 64 tokens, each sent to 8 of 256 experts and one shared expert.",
        ops=[
            op("route", "Route", (ROUTE_EQ, "N × 8", "FP32")),
            op("shared", "Shared expert", (SHARED_EQ, "N × 2048", "BF16")),
            op("w13", "W13 + SwiGLU", (r"u_{ie}=Q\left(\mathrm{SiLU}\left(Q(x_i)\,G_e^{\top}\right)\odot "
                                       r"Q(x_i)\,U_e^{\top}\right),\quad e\in E_i", "8N × 512", "FP8")),
            op("w2", "W2 + combine", (r"y_i=s_i+\sum_{e\in E_i}w_{ie}\,u_{ie}D_e^{\top}", "N × 2048", "BF16")),
        ],
        where=[
            r"$N$ tokens in the step, 1 to 64",
            r"$Q$ FP8 rounding, one scale per 128 values",
            r"$G,U,D$ gate, up and down weights: FP8 for experts $e$, BF16 for the shared expert $s$",
            r"W13 is $G$ and $U$ stored together; W2 is $D$",
        ],
        graph=graph(
            [("x", "io", "x", "N×2048", 0, 1), ("route", "op", "", "256 experts, top-8", 1, 1), ("w13", "op", "", "256×1024×2048 FP8", 2, 1),
             ("w2", "op", "", "256×2048×512 FP8", 3, 1), ("y", "io", "y", "N×2048", 4, 1), ("shared", "op", "", "BF16", 2, 0)],
            [("x", "route", "", "", "h"), ("route", "w13", "E", "N×8", "h"), ("w13", "w2", "u", "8N×512", "h"),
             ("w2", "y", "", "", "h"), ("x", "shared", "", "", "vh"), ("shared", "w2", "s", "N×2048", "hv"),
             ("route", "w2", "w", "N×8", "under")])),
    "qwen4/decode_gdn_recurrent": dict(
        reference="PyTorch",
        does="Linear attention during generation: each sequence reads and rewrites a 2 MB recurrent state every token.",
        ops=[
            op("proj", "Input projection", (r"\left[u,z,\alpha,\beta\right]=x\,W_{in}^{\top}", "B × 12352", "BF16")),
            op("conv", "Causal conv", (r"\left[q,k,v\right]=\mathrm{SiLU}\left(\sum_{j=0}^{3}c_j\odot u_{\tau-3+j}\right)",
                                       "B × 8192", "BF16")),
            op("state", "Recurrent state",
               (r"\bar{S}_h=\exp\left(-e^{A_h}\,\mathrm{softplus}(\alpha_h+\delta_h)\right)S_h", "", ""),
               (r"S_h\leftarrow\bar{S}_h+\hat{k}_h\left[\sigma(\beta_h)\left(v_h-\bar{S}_h^{\top}\hat{k}_h\right)\right]^{\top}",
                "B × 32 × 128 × 128", "FP32"),
               (r"o_h=S_h^{\top}\hat{q}_h", "B × 32 × 128", "BF16")),
            op("out", "Norm + output", (r"y=\left[\mathrm{RMSNorm}(o)\odot\sigma(z)\right]W_{out}^{\top}", "B × 2048", "BF16")),
        ],
        where=[
            r"$B$ sequences, one new token each",
            r"$\tau$ current step",
            r"$\hat{k}=k/\lVert k\rVert$",
            r"$\hat{q}=q/(\sqrt{128}\,\lVert q\rVert)$",
            r"$h$ one of 32 state heads; each $q$ and $k$ head serves two",
            r"$c_j,A,\delta$ learned",
        ],
        graph=graph(
            [("x", "io", "x", "B×2048", 0, 1), ("proj", "op", "", "12352×2048 BF16", 1, 1), ("conv", "op", "", "4 taps, depthwise", 2, 1),
             ("state", "op", "", "32 heads", 3, 1), ("out", "op", "", "2048×4096 BF16", 4, 1), ("y", "io", "y", "B×2048", 5, 1),
             ("win", "mem", "Conv window", "B×8192×3, BF16", 2, 2), ("S", "mem", "State S", "B×32×128×128, FP32", 3, 2)],
            [("x", "proj", "", "", "h"), ("proj", "conv", "u", "B×8192", "h"), ("conv", "state", "q, k, v", "B×8192", "h"),
             ("state", "out", "o", "B×4096", "h"), ("out", "y", "", "", "h"), ("proj", "state", "α, β", "B×64", "over"),
             ("proj", "out", "z", "B×4096", "over"), ("win", "conv", "", "", "v2"), ("S", "state", "", "", "v2")])),
    "deepseek/prefill_sparse_mla": dict(
        reference="PyTorch",
        does="64-head latent attention over 128 recent tokens plus 512 selected ones, read from FP8 and FP4 cache pages.",
        ops=MLA_OPS, where=MLA_WHERE, graph=MLA_GRAPH),
    "deepseek/prefill_fp4_indexer": dict(
        reference="PyTorch",
        does="Scores every earlier token with 32 heads of FP4 keys and keeps the best 512 for sparse attention.",
        ops=[
            op("query", "Prepare query", (r"\tilde{q}_{rh}=Q_{4}\left(\mathrm{RoPE}_{p_r}\left(q_{rh}\right)\right)",
                                          "R × 32 × 128", "FP4")),
            op("score", "Score keys", (r"s_{rt}=\sum_{h=1}^{32}\omega_{rh}\,\mathrm{ReLU}\left(\tilde{q}_{rh}^{\top}k_t\right),"
                                       r"\quad t\in V_r", "R × |V|", "FP32")),
            op("select", "Select", (r"y_r=\underset{t\in V_r}{\mathrm{top512}}\;s_{rt}", "R × 512", "FP32"),
               (r"y'_r=\underset{b}{\mathrm{top2048}}\;\max_{t\in b}s_{rt}\quad\mathrm{(C1\ source\ only)}", "R × 2048", "FP32")),
        ],
        where=[
            r"$R$ query rows",
            r"$Q_4$ FP4 rounding, one power-of-two scale per 32 values",
            r"$V_r$ keys row $r$ may see: all earlier ones, or 2048 candidate blocks (CED)",
            r"$b$ block of 8 keys",
            r"$\omega_{rh}$ head weight",
        ],
        graph=graph(
            [("q", "io", "q", "R×32×128", 0, 1), ("query", "op", "", "BF16 → FP4", 1, 1), ("score", "op", "", "32 heads, one key", 2, 1),
             ("select", "op", "", "top-512", 3, 1), ("y", "io", "y", "R×512", 4, 1), ("w", "io", "ω", "R×32", 2, 0),
             ("k", "mem", "Index keys", "FP4, 68 B per key", 2, 2)],
            [("q", "query", "", "", "h"), ("query", "score", "q̃", "R×32×128", "h"), ("score", "select", "s", "R×|V|", "h"),
             ("select", "y", "", "", "h"), ("w", "score", "", "", "v"), ("k", "score", "", "", "v")])),
    "deepseek/decode_sparse_mla": dict(
        reference="PyTorch",
        does="Sparse latent attention for one token or a few draft tokens per sequence.",
        ops=MLA_OPS, where=MLA_WHERE, graph=MLA_GRAPH),
    "deepseek/decode_mxfp4_moe": dict(
        reference="PyTorch",
        does="One GPU's share of a 384-expert layer with 4-bit weights. Each token picks 6 experts.",
        ops=[
            op("group", "Group tokens", (r"\hat{x}_r=Q\left(x_r\right),\quad L_r=\left\{e\in E_r:e\ \mathrm{on\ this\ GPU}\right\}",
                                         "R × 5120", "MXFP8")),
            op("w13", "W13 + SwiGLU",
               (r"u_{re}=Q\left(w_{re}\,\mathrm{SiLU}\left(\min(\hat{x}_rG_e^{\top},10)\right)\odot "
                r"\mathrm{clip}_{\pm10}\left(\hat{x}_rU_e^{\top}\right)\right)", "|L| × 2304", "MXFP8")),
            op("w2", "W2 + combine", (r"y_r=\sum_{e\in L_r}u_{re}D_e^{\top}", "R × 5120", "FP32")),
        ],
        where=[
            r"$R$ rows sent to this GPU",
            r"$E_r,w_{re}$ the 6 experts of row $r$ and their weights",
            r"$Q$ MXFP8 rounding, one power-of-two scale per 32 values",
            r"$G,U,D$ gate, up and down weights in MXFP4; W13 stores $U$ and $G$, W2 is $D$",
            r"ETP4: every GPU holds a quarter (576) of the 2304 columns of all 384 experts",
        ],
        graph=graph(
            [("x", "io", "x", "R×5120", 0, 1), ("group", "op", "", "quantise, sort by e", 1, 1), ("w13", "op", "", "4608×5120 FP4 each", 2, 1),
             ("w2", "op", "", "5120×2304 FP4 each", 3, 1), ("y", "io", "y", "R×5120", 4, 1), ("e", "io", "E, w", "R×6", 1, 0)],
            [("x", "group", "", "", "h"), ("group", "w13", "x̂, L", "R×5120", "h"), ("w13", "w2", "u", "|L|×2304", "h"),
             ("w2", "y", "", "", "h"), ("e", "group", "", "", "v")])),
    "deepseektp4/full_decoder_layer": dict(
        reference="PyTorch",
        does="One whole DeepSeek decoder layer on four GPUs, including both all-reduces.",
        ops=[
            op("hc", "Hyper-connections",
               (r"h=\mathrm{RMSNorm}\left(\sum_{j=1}^{4}\pi_jX_j\right)", "R × 5120", "BF16"),
               (r"X_n\leftarrow\beta_n\,y+\sum_{j=1}^{4}C_{jn}X_j", "R × 4 × 5120", "BF16")),
            op("index", "FP4 indexer", (r"I_r=\underset{t\in V_r}{\mathrm{top512}}\;\sum_{h=1}^{32}\omega_{rh}\,"
                                        r"\mathrm{ReLU}\left(\tilde{q}_{rh}^{\top}k_t\right)", "R × 512", "indices")),
            op("mla", "Sparse attention", (r"a^{(g)}=\mathrm{MLA}^{(g)}\left(h;\,W_r\cup I_r\right)W_{oa}^{(g)\top}W_{ob}^{(g)\top}",
                                           "R × 5120", "FP32")),
            op("ar1", "All-reduce", (r"y=\sum_{g=1}^{4}a^{(g)}", "R × 5120", "BF16")),
            op("moe", "Routed experts", (r"m_r^{(g)}=\sum_{e\in E_r\cap g}Q\left(w_{re}\,\mathrm{SwiGLU}_e\left(Q(h_r)\right)\right)"
                                         r"D_e^{\top}", "R × 5120", "FP32")),
            op("shared", "Shared expert", (r"s_r^{(g)}=Q\left(\mathrm{SwiGLU}_s^{(g)}\left(Q(h_r)\right)\right)D_s^{(g)\top}",
                                           "R × 5120", "FP32")),
            op("ar2", "All-reduce", (r"y=\sum_{g=1}^{4}\left(m^{(g)}+s^{(g)}\right)", "R × 5120", "BF16")),
        ],
        where=[
            r"$R$ rows",
            r"$g$ GPU: 16 of 64 attention heads, 96 of 384 experts, a quarter of the shared expert",
            r"$\pi,\beta,C$ per-row mixing weights computed from $X$; $C$ is balanced by 20 Sinkhorn steps",
            r"$E_r,w_r$ top-6 experts of row $r$ and their weights",
            r"$Q$ MXFP8 rounding",
            r"$W_r\cup I_r$ 128 recent and 512 indexed KV rows",
            r"$\mathrm{MLA}$ steps 1 to 4 of the sparse MLA kernel",
        ],
        graph=graph(
            [("x", "io", "X", "R×4×5120", 0, 1), ("hc:1", "op", "", "4 streams → 1", 1, 1), ("index", "op", "", "every GPU, all rows", 2, 0),
             ("mla", "op", "", "16 heads per GPU", 3, 1), ("ar1", "op", "", "4 GPUs", 4, 1), ("hc:2", "op", "", "1 → 4 streams", 5, 1),
             ("xm", "io", "X", "R×4×5120", 6, 1), ("kv", "mem", "KV cache", "FP8 + FP4 pages", 3, 2),
             ("x2", "io", "X", "R×4×5120", 0, 3.6), ("hc:3", "op", "", "4 streams → 1", 1, 3.6), ("moe", "op", "", "96 experts, MXFP4", 3, 3.1),
             ("shared", "op", "", "576 columns, FP8", 3, 4.1), ("ar2", "op", "", "4 GPUs", 4, 3.6), ("hc:4", "op", "", "1 → 4 streams", 5, 3.6),
             ("xo", "io", "X", "R×4×5120", 6, 3.6)],
            [("x", "hc:1", "", "", "h"), ("hc:1", "mla", "h", "R×5120", "h"), ("hc:1", "index", "", "", "vh"),
             ("index", "mla", "I", "R×512", "hv"), ("mla", "ar1", "a", "R×5120", "h"), ("ar1", "hc:2", "y", "R×5120", "h"),
             ("hc:2", "xm", "", "", "h"), ("kv", "mla", "", "", "v"),
             ("x2", "hc:3", "", "", "h"), ("hc:3", "moe", "h", "R×5120", "h"), ("hc:3", "shared", "", "", "h"),
             ("moe", "ar2", "m", "R×5120", "h"), ("shared", "ar2", "s", "R×5120", "h"), ("ar2", "hc:4", "y", "R×5120", "h"),
             ("hc:4", "xo", "", "", "h")])),
}
