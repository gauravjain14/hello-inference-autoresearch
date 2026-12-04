"""How long one request really takes on each GPU layout, and how many saved conversations fit in memory.

The older cost model (cost.py) gives a prompt all the GPUs of an engine, so every layout looked equally fast. Here a
prompt uses only the GPUs its layout gives it:

  ADP4   four copies of the attention work, one per GPU. One prompt runs on ONE GPU; the other three wait.
  CP4    one copy. Each prompt's rows are split over all FOUR GPUs.
  TP4    one copy. Each prompt's heads are split over all FOUR GPUs.

Time of one prompt step (a step reads one chunk of the prompt):
  for each prompt in the step:  launch_ms                 starting about 4,200 small GPU programs from Python
                              + attn_us x rows / GPUs the prompt uses
  plus once per step:           moe_us x (all rows in the step) / GPUs that share the experts
  The step waits for the slowest GPU. A prompt needs ceil(tokens / chunk) steps, plus one short last step.

Memory: every saved point of a conversation keeps the sliding-window rows of one whole chunk. The formula below is the
engine's own (docs/hopper_port_scope.md): 2 x (chunk + 256) / 128 slabs of 3.24 MB. CP and TP keep a full copy of the
cache on every GPU, so four GPUs hold no more conversations than one. ADP gives each GPU its own share.

Every number used here is fitted or measured; validate() prints each one against the truth.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

TRUTH = Path(__file__).parent / "fixtures" / "measured_layouts.json"
SLAB = 3_244_032  # bytes (measured_layouts.json "engine")
DROP_S = 0.62  # shape of how drops fall as the cache keeps conversations longer, fitted to one run (4,096-chunk stack c16)
ALPHA = 0.6  # how the hit rate falls when conversations outgrow memory. Set from ONE run (stack-1203 c16: 42.7%), so
# that run's hit rate is not a test of the model; its thrash verdict and the layout order are
ADP_OVERLAP = 0.17  # share of the other attention copies that also have prompt work at AgentX c16 (lane E: 33-42% of steps)
# every AgentX prediction came out 16% to 30% too high on the three runs there are; the cause is not known. This brings the
# average to the measured one (leaving out one run at a time, the errors are -4%, -6% and +11%)
AGENTX_X = 0.825
COLD = 0.10  # share of prompt tokens that belong to a conversation's first turn, never in the cache (measured at c16)
AL = 3.51  # tokens one decode step yields
# 5% of requests carry 57% of the tokens that must be read (measured at c16, docs/lane_e_prefill_steps.md): prompts differ
# a lot in size, so a queue is longer than its average suggests. (0.05 x 11.4^2 + 0.95 x 0.453^2) - 1:
SPREAD = 5.7


@dataclass(frozen=True)
class Layout:
    """One way to split the model over the GPUs of an engine."""
    name: str
    gpus: int = 4
    groups: int = 1  # independent attention copies (ADP4: 4; CP4 and TP4: 1)
    per_request: int = 4  # GPUs that share one prompt's attention work
    chunk: int = 2048
    kernels: str = "lc"  # which kernel set the engine runs: "lc" (launch candidate) or "stack"
    checkpoint: int | None = None  # tokens between saved points; None: one saved point per request
    budget: int | None = None  # most prompt tokens one step reads while users decode (None: a whole chunk)
    decode_turns: int = 1  # decode steps between two prompt steps while both have work
    tail_step: bool = True  # whether a prompt's last tokens take a step of their own (a switch can remove it)
    host_gb: float = 0.0  # a host-memory tier that keeps dropped conversations (0: none)

    @property
    def cache_copies(self) -> int:
        """How many GPUs hold their own separate share of the cache. CP and TP repeat the whole cache."""
        return self.groups if self.groups > 1 else 1


LAYOUTS = {
    "ADP4": Layout("ADP4", groups=4, per_request=1),
    "CP4": Layout("CP4", groups=1, per_request=4),
    "DP2CP2": Layout("DP2CP2", groups=2, per_request=2),
    "TP4": Layout("TP4", groups=1, per_request=4),
}


def layout(name: str, chunk: int = 2048, kernels: str = "lc", checkpoint: int | None = None,
           budget: int | None = None, decode_turns: int = 1, tail_step: bool = True, host_gb: float = 0.0) -> Layout:
    return replace(LAYOUTS[name], chunk=chunk, kernels=kernels, checkpoint=checkpoint, budget=budget,
                   decode_turns=decode_turns, tail_step=tail_step, host_gb=host_gb)


@dataclass(frozen=True)
class Terms:
    """The fitted numbers for one engine. Every one can be refitted from measurements (fit, refit)."""
    launch_ms: float  # one prompt, one prompt step: starting the GPU programs
    attn_us: float  # one row of prompt on one GPU
    moe_us: float  # one row of prompt on one GPU, expert part
    tail_ms: float = 140.0  # the last short step of a prompt: replaying the window rows (measured with turns: 131 to 151 ms on CP4)
    split_ms: float = 0.0  # extra per prompt step for each further GPU a prompt is split over (none seen so far)
    decode0_ms: float = 22.0  # decode step with one row on an engine copy
    decode_row_ms: float = 1.8  # each further row on the same copy
    decode_x: dict = field(default_factory=lambda: {"lc": 1.0})  # decode speed of each kernel set
    launch_x: dict = field(default_factory=lambda: {"lc": 1.0})  # launch count kept by each kernel set
    attn_x: dict = field(default_factory=lambda: {"lc": 1.0})  # attention time kept by each kernel set
    source: str = ""
    n_fit: int = 0

    def key(self, kernels: str, table: str) -> float:
        return getattr(self, table).get(kernels, 1.0)


CTX_US = 1.3e-4  # microseconds per row per token of context (lane E: 1.3e-10 s), so 100k context adds 13 us


def prompt_rows(t: Terms, g: Layout, ctx: float) -> float:
    """Microseconds one prompt row costs on one GPU, with `ctx` tokens already read."""
    return t.attn_us * t.key(g.kernels, "attn_x") + CTX_US * ctx


def prompt_step_ms(t: Terms, g: Layout, seqs: int, chunk: int | None = None, ctx: float = 0.0) -> float:
    """One prompt step that reads `chunk` tokens of each of `seqs` prompts. Copies take prompts in turn; the step waits
    for the copy with the most. Inside a copy the prompts' programs run one after another."""
    chunk = chunk or g.chunk
    per_copy = math.ceil(seqs / g.groups)
    launch = t.launch_ms * t.key(g.kernels, "launch_x")
    rows = chunk / g.per_request
    attn = rows * prompt_rows(t, g, ctx) / 1e3
    moe = t.moe_us * (seqs * chunk) / (g.gpus * 1e3)  # the experts are shared by every GPU
    return per_copy * (launch + attn + t.split_ms * (g.per_request - 1)) + moe


def prompt_s(t: Terms, g: Layout, tokens: int, n: int = 1) -> float:
    """Seconds until `n` identical prompts arriving together are all read (no cache)."""
    chunks = math.ceil(tokens / g.chunk)
    total = 0.0
    for i in range(chunks):
        last = tokens - i * g.chunk
        size = min(g.chunk, last)
        total += prompt_step_ms(t, g, n, size, ctx=i * g.chunk)
    tail = t.tail_ms if g.tail_step else 0.0
    return (total + math.ceil(n / g.groups) * tail) / 1e3  # plus the short last step of each prompt


def decode_step_ms(t: Terms, g: Layout, rows: int) -> float:
    per_copy = math.ceil(rows / g.groups)
    return (t.decode0_ms + t.decode_row_ms * (per_copy - 1)) * t.key(g.kernels, "decode_x")


# ---- memory ---------------------------------------------------------------------------------------------------
def entry_bytes(chunk: int) -> float:
    """One saved point: the window rows of one chunk (the engine's slab formula)."""
    return 2 * math.ceil((chunk + 256) / 128) * SLAB


@dataclass
class Cache:
    footprint_mb: float  # memory one conversation keeps
    pool_gb: float  # memory there is, on all GPUs together
    resident: float  # conversations that fit
    working: float  # conversations that need to be resident
    thrash: bool
    hit: float
    why: str


def footprint_bytes(ctx: int, g: Layout, kv_per_token: float) -> float:
    """Memory one conversation of `ctx` tokens keeps: its KV rows plus every saved point."""
    points = math.ceil(ctx / g.checkpoint) + 1 if g.checkpoint else 1
    return points * entry_bytes(g.chunk) + ctx * kv_per_token


def cache(g: Layout, ctx: int, conversations: int, pool_gb_per_gpu: float, kv_per_token: float,
          healthy_hit: float) -> Cache:
    """Whether the conversations that need to stay in memory fit. A CP or TP layout repeats the whole cache on every
    GPU, so it only has one GPU's worth of room."""
    foot = footprint_bytes(ctx, g, kv_per_token)
    pool = pool_gb_per_gpu * 1e9 * g.cache_copies
    resident = pool / foot
    thrash = resident < conversations
    ratio = min(1.0, resident / conversations)
    hit = healthy_hit * (ratio ** ALPHA if thrash else 1.0)
    return Cache(foot / 1e6, pool / 1e9, resident, conversations, thrash, hit,
                 f"one conversation keeps {foot / 1e6:,.0f} MB; {resident:,.0f} of {conversations} fit in "
                 f"{pool / 1e9:.0f} GB" + (": it thrashes" if thrash else ""))


# ---- one AgentX load ------------------------------------------------------------------------------------------
@dataclass
class Load:
    tok_s_gpu: float
    qps: float
    ttft_s: float
    cache: Cache
    uncached_tokens: float
    engine_busy_s: float  # engine time one request's prompt takes
    drop: float  # share of requests whose conversation was dropped from the cache before its next turn
    residence_s: float  # how long the cache keeps a conversation
    active: float  # replies being written at once
    why: str


def inserted_bytes(g: Layout, new_tokens: float, kv_per_token: float) -> float:
    """Memory one request adds to the cache: one saved point per distance, each with a whole chunk of window rows, and
    the rows of the new tokens."""
    points = math.ceil(new_tokens / g.checkpoint) + 1 if g.checkpoint else 1
    return points * entry_bytes(g.chunk) + new_tokens * kv_per_token


def agentx(t: Terms, g: Layout, isl: float, osl: float, think_s: float, hit: float, conc: int, pool_gb: float,
           kv_per_token: float) -> Load:
    """A closed loop of `conc` conversations: each sends its whole context, waits `think_s`, sends the next turn. The
    cache drops the conversation that waited longest, so a conversation is lost when its wait between turns is longer
    than the time the cache keeps one (pool size over the speed at which new data arrives)."""
    healthy = hit * (1 - COLD)
    c = cache(g, int(isl), conc, pool_gb, kv_per_token, healthy)
    pool = pool_gb * 1e9 * g.cache_copies
    busy = replace(g, chunk=min(g.chunk, g.budget or g.chunk))  # users are decoding: the prompt budget applies
    qps, gap, uncached, drop = conc / (think_s + 30.0), think_s + 30.0, isl * (1 - healthy), 0.0
    for _ in range(600):
        kept = (pool / (qps * inserted_bytes(g, uncached, kv_per_token)) if qps > 0 else 1e9)
        drop = math.exp(-((kept / gap) ** DROP_S)) if not g.host_gb else 0.0  # a host tier keeps what the GPU drops
        new_uncached = max(1.0, isl * ((1 - healthy) + drop * healthy))
        uncached = 0.8 * uncached + 0.2 * new_uncached
        pf = prompt_s(t, busy, int(uncached), 1)  # engine time to read it, alone
        s_pf = pf / (1 + ADP_OVERLAP * (g.groups - 1))  # several copies can read at once (only some of the time)
        n_steps = math.ceil(uncached / busy.chunk) + 1
        one = prompt_step_ms(t, busy, 1, ctx=isl / 2)
        share_top = one / (one + g.decode_turns * decode_step_ms(t, g, 4))  # decode steps follow every prompt step
        share = min(share_top, qps * s_pf)
        active, step = 1.0, t.decode0_ms
        for _ in range(60):  # users decoding at once, and the step that serves them all
            step = decode_step_ms(t, g, max(1, round(active)))
            decode_s = osl / AL * step / 1e3 / (1 - share)  # decode steps run in the time prompts leave over
            active = 0.5 * active + 0.5 * max(1.0, min(conc, qps * decode_s))
        u = min(0.95, share / share_top)  # how full the prompt side is
        wait = u / (1 - u) * (1 + SPREAD) / 2 * s_pf  # for the prompts ahead of this one
        ttft = pf + n_steps * g.decode_turns * step / 1e3 + wait
        gap = think_s + ttft + decode_s  # time between a conversation's turns
        new_qps = min(conc / gap, share_top * 0.95 / s_pf)
        if abs(new_qps - qps) < 1e-7 and abs(new_uncached - uncached) < 1e-3:
            break
        qps = 0.8 * qps + 0.2 * new_qps
    c = replace(c, hit=(1 - uncached / isl), thrash=drop > 0.3, why=c.why.replace(": it thrashes", "") +
                (f"; kept {kept:,.0f} s, turns come every {gap:.0f} s" + (": it thrashes" if drop > 0.3 else "")))
    return Load(tok_s_gpu=AGENTX_X * qps * (isl + osl) / g.gpus, qps=qps, ttft_s=ttft, cache=c, uncached_tokens=uncached, engine_busy_s=s_pf,
                drop=drop, residence_s=kept, active=active, why=c.why)


def agentx_shape(conc: int):
    """AgentX's shape at a load, with the prompt size the three measured runs really had (136,000 tokens per request, from
    request counts; the published runs' median was 150,000)."""
    from arc.planner.workload import AGENTX
    return replace(AGENTX.at(conc), isl=truth()["agentx_shape"]["tokens_per_request"] - AGENTX.at(conc).osl)


# ---- fitting --------------------------------------------------------------------------------------------------
def truth() -> dict:
    return json.loads(TRUTH.read_text())


def _prompt_layout(row: dict) -> Layout:
    if row.get("geometry"):  # a layout by its own numbers: {gpus, groups, per_request}
        return Layout(row["layout"], chunk=row["chunk"], kernels=row["kernels"], **row["geometry"])
    return layout(row["layout"], row["chunk"], row["kernels"])


def fit(rows: list[dict], decode: list[dict], start: "Terms | None" = None) -> Terms:
    """The prompt terms that match `rows` and the decode terms that match `decode` (least squares on the error as a
    fraction). Pass only the rows it may learn from. The `stack` prompt terms are never fitted: apply_features works
    them out from savings measured one feature at a time."""
    from scipy.optimize import least_squares
    base = start or Terms(100.0, 70.0, 15.0)
    lc = [r for r in rows if r["kernels"] == "lc" or r.get("own")]  # own: measured on the engine being modelled

    def at(x) -> Terms:
        return replace(base, launch_ms=x[0], attn_us=x[1], moe_us=x[2], split_ms=x[3])

    def resid(x):
        t = at(x)
        miss = [math.log(max(prompt_s(t, _prompt_layout(r), r["tokens"], r["n"]), 1e-3) / r["measured_s"]) for r in lc]
        # a light pull to where it started: one or two rows cannot move every number, and the extra cost of a split
        # stays near its old value until a split layout says otherwise
        pull = 0.05 * np.log(np.maximum(x[:3], 1e-6) / np.array([base.launch_ms, base.attn_us, base.moe_us]))
        return np.concatenate([miss, pull, [0.002 * (x[3] - base.split_ms)]])

    if lc:
        x0 = [base.launch_ms, base.attn_us, base.moe_us, max(0.01, base.split_ms)]
        x = least_squares(resid, x0, bounds=([1, 1, 0.1, 0], [1000, 600, 400, 1000])).x
    else:
        x = [base.launch_ms, base.attn_us, base.moe_us, base.split_ms]
    t = replace(at(x), n_fit=len(lc))

    dlc = [r for r in decode if r["kernels"] == "lc" or r.get("own")]
    if dlc:
        groups = [(r.get("geometry") or {}).get("groups") or LAYOUTS[r["layout"]].groups for r in dlc]
        a = np.array([[1.0, math.ceil(r["rows"] / k) - 1] for r, k in zip(dlc, groups)])
        b = np.array([r["measured_ms"] for r in dlc])
        if len({float(v) for v in a[:, 1]}) == 1:  # one batch size only: it says nothing about the cost of a further row
            sol = np.array([float(np.mean(b)) - t.decode_row_ms * a[0, 1], t.decode_row_ms])
        else:
            sol = np.linalg.lstsq(a, b, rcond=None)[0]
        t = replace(t, decode0_ms=float(sol[0]), decode_row_ms=float(max(0.0, sol[1])))
    stack_d1 = [r for r in decode if r["kernels"] == "stack" and r["rows"] == 1]
    if stack_d1:
        base1 = t.decode0_ms
        t = replace(t, decode_x={**t.decode_x, "stack": stack_d1[0]["measured_ms"] / base1})
    return t


def apply_features(t: Terms, features: dict) -> Terms:
    """The launch candidate's terms plus what each of the stack's features was measured to save on its own."""
    attn_saved = sum(features[f]["ms_per_2048_rows_saved"] for f in ("prefill_hc", "prefill_router_gemm")) / 2.048  # us per row
    launch_saved = features["skip_placeholder"]["launch_share_saved"]
    return replace(t, launch_x={**t.launch_x, "stack": 1.0 - launch_saved},
                   attn_x={**t.attn_x, "stack": max(0.05, (t.attn_us - attn_saved) / t.attn_us)})


# ---- how sure is a prediction ---------------------------------------------------------------------------------
TRUST_PCT = 30.0  # an error band wider than this: the number is shown but never decides alone
FLOOR_BAND = 10.0  # no band is narrower: two runs of the same test differ by about this much


def rid(r: dict) -> str:
    """A short name of one measured row."""
    return f"{r['layout']} {r['kernels']} chunk {r.get('chunk', '-')} x{r.get('n', r.get('rows', 1))}"


def terms(tr: dict | None = None) -> Terms:
    """The terms fitted from the rows marked `fit`, with the stack's measured savings applied."""
    tr = tr or truth()
    t = fit([r for r in tr["prompts"] if r["role"] == "fit"], [r for r in tr["decode"] if r["role"] == "fit"])
    return replace(apply_features(t, tr["features"]), source="measured_layouts.json, rows marked fit")


def band(tr: dict | None = None) -> float:
    """The error band of a prompt prediction, in percent: twice the typical error on rows the fit never saw."""
    tr = tr or truth()
    t = terms(tr)
    errs = [prompt_s(t, _prompt_layout(r), r["tokens"], r["n"]) / r["measured_s"] - 1 for r in tr["prompts"]
            if r["role"] != "fit"]
    return max(FLOOR_BAND, 200 * math.sqrt(sum(e * e for e in errs) / max(1, len(errs))))


def doubt(g: Layout, tr: dict | None = None) -> tuple[float, list[str]]:
    """(error band in percent, why it is wide) for a prompt prediction on this layout."""
    tr = tr or truth()
    b, why = band(tr), []
    seen = [r for r in tr["prompts"] if r["kernels"] == g.kernels] or tr["prompts"]
    if g.name not in {r["layout"] for r in tr["prompts"]}:
        b, why = b + 25, why + [f"no {g.name} run was ever measured"]
    chunks = [r["chunk"] for r in seen]
    if not min(chunks) <= g.chunk <= max(chunks):
        steps_away = abs(math.log2(g.chunk / min(chunks, key=lambda c: abs(math.log2(c / g.chunk)))))
        b, why = b + 10 * steps_away, why + [f"chunk {g.chunk:,} is outside the measured {min(chunks):,} to "
                                             f"{max(chunks):,} with these kernels"]
    if g.kernels not in {r["kernels"] for r in tr["prompts"]}:
        b, why = b + 20, why + [f"kernel set {g.kernels} was never measured"]
    return b, why


# ---- the table --------------------------------------------------------------------------------------------------
def validate(tr: dict | None = None) -> list[dict]:
    """Every measured number next to the prediction: {what, role, measured, predicted, err_pct, limit_pct, ok}."""
    tr = tr or truth()
    t, lim, out = terms(tr), tr["tolerances"], []

    def add(what, role, unit, measured, predicted, limit):
        e = 100 * (predicted / measured - 1)
        out.append({"what": what, "role": role, "unit": unit, "measured": round(measured, 2),
                    "predicted": round(predicted, 2), "err_pct": round(e, 1), "limit_pct": limit, "ok": abs(e) <= limit})

    for r in tr["prompts"]:
        add(f"{r['n']} prompt(s) of 100k at once: {r['layout']}, chunk {r['chunk']:,}, {r['kernels']} kernels", r["role"],
            "s", r["measured_s"], prompt_s(t, _prompt_layout(r), r["tokens"], r["n"]), lim["prompt_pct"])
    for r in tr["decode"]:
        add(f"decode step, {r['rows']} user(s): {r['layout']}, {r['kernels']} kernels", r["role"], "ms", r["measured_ms"],
            decode_step_ms(t, layout(r["layout"], kernels=r["kernels"]), r["rows"]), lim["decode_pct"])
    for r in tr["agentx_c16"]:
        load = c16(t, layout(r["layout"], r["chunk"], r["kernels"], r["checkpoint"], r.get("budget"),
                           r.get("decode_turns", 1)), tr)
        add(f"AgentX 16 users: {r['layout']}, chunk {r['chunk']:,}, {r['kernels']} kernels", r["role"], "tok/s/GPU",
            r["measured_tok_s_gpu"], load.tok_s_gpu, lim["agentx_pct"])
        out[-1].update(thrash_predicted=load.cache.thrash, thrash_measured=r["thrash"],
                       hit_predicted=round(load.cache.hit, 3), hit_measured=r.get("measured_hit"), why=load.why)
    for r in tr["entry_mb"]:
        add(f"size of one saved point, chunk {r['chunk']:,}", "formula", "MB", r["measured"], entry_bytes(r["chunk"]) / 1e6, 10)
    return out


def c16(t: Terms, g: Layout, tr: dict | None = None, conc: int = 16) -> Load:
    """AgentX at 16 users on this layout (the published shape of that load)."""
    tr = tr or truth()
    s = agentx_shape(conc)
    return agentx(t, g, s.isl, s.osl, s.think_s, s.prefix_hit, conc, tr["engine"]["pool_gb_per_gpu"], 1584.0)
