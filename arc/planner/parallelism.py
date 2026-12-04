"""Every way to split one model over a machine's GPUs: the best possible step time, the memory each GPU needs, the messages
between GPUs, and whether our engine can run it (docs/parallelism.md; stage v0.5 of docs/researcher_spec.md).

The axes:
  tp      tensor parallel: the GPUs of one attention copy share every matrix (each holds a slice)
  sp      sequence parallel (the engine calls it cp, context parallel): one prompt's rows split over GPUs
  dp      data-parallel attention: separate attention copies, each serving its own users
  ep      expert parallel: the experts of a layer split over this many GPUs. "wide EP" when the group is larger than one
          machine's NVLink domain, or 16 GPUs or more
  pp      pipeline: the layers split into stages, one after another
  deep EP the expert messages sent with DeepEP-style kernels (rows in FP8 on the way out) instead of plain NCCL
and the machine: GPUs inside one NVLink domain talk fast; GPUs in different machines talk through network cards on PCIe.

For each split, three lower bounds in ms (none can be beaten): memory (bytes one GPU must read / its read bandwidth),
compute (FLOPs one GPU must do / its peak) and network (bytes one GPU must send / its link speed). They are calculated,
never measured. Next to them a projection: the larger of memory and compute, plus every message's measured time (the probe's
tables, per message size and GPU count). A decode step's messages are small, so their time is set by delay, not bandwidth.
Where no table exists (more than 4 GPUs, other GPUs, between machines) the projection says "not measured".

Work model: every weight a step touches is read once per layer visit (Inkling runs layers 6-17 three times); experts are
picked uniformly at random (a skewed pick touches fewer, so the expert part of the memory bound could be lower). Rows of a
decode step are copied on every GPU of an attention copy; rows of a prompt are split over sp."""
from __future__ import annotations

import datetime as _dt
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from arc.planner import hardware as hwcat
from arc.planner import model as pmodel

SCHEMA = "arc.parallelism/1"
ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).parent / "fixtures"
CONTEXT = 100_000  # tokens of context per user in the long-context decode rows (an AgentX conversation; measured_layouts.json: 137k mean)
SHORT = 1_000  # tokens of context per user in the short-context decode rows (what the engine's own step timing uses)
CHUNK = 4096  # prompt tokens per prefill step: the engine's frozen setting
GMU = 0.85  # share of a GPU's memory the engine may use (its gpu_memory_utilization)
DECODE_USERS = (1, 16, 32, 64)  # 32: frozen-1203's max batch (the profiler's full-batch scenarios)
PROMPTS = (8_192, 100_000, 1_000_000)
PP_CHOICES = (1, 2, 3, 4, 6, 8, 9)
RUNNER_LINE = {"deepseek_v41": "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/cuda.py:323",
               "inkling2": "engine/resin/models/cuda/resin_models_cuda/inkling2/cuda.py:107"}
NO_PP = "engine/resin/resin/_resin.pyi:871 (Parallelism: world_size, attn_dp, attn_tp, cp, ep; no pipeline axis)"
ONE_MACHINE = "infra/launcher/resin_app.py:59 (one job runs on one machine: GPU = 'H200:N')"
NO_DEEPEP = "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/embedding.py:17 (the engine's own transport, not DeepEP)"


# ---- the machines ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Machine:
    key: str
    label: str
    gpu: str
    gpus: int
    domain: int  # GPUs that talk over NVLink at full speed
    between: str  # what joins one domain to the next


MACHINES = {m.key: m for m in (
    Machine("h200x1", "1x H200", "H200", 1, 1, "none"),
    Machine("h200x2", "2x H200 in one machine (NVLink)", "H200", 2, 2, "none"),
    Machine("h200x4", "4x H200 in one machine (NVLink)", "H200", 4, 4, "none"),
    Machine("h200x8", "8x H200 in one machine (NVLink)", "H200", 8, 8, "none"),
    Machine("h200x72", "72x H200: 9 machines of 8, joined by network cards on PCIe", "H200", 72, 8, "network card on PCIe"),
    Machine("gb200x72", "72 GPUs in one NVLink domain (GB200 NVL72)", "GB200-NVL72", 72, 72, "none"),
)}


def machine_for(gpu: str, count: int) -> Machine:
    """The machine a run's spec describes: its GPU type and count; NVLink inside the catalog's domain size."""
    dom = min(count, hwcat.get(gpu).domain)
    between = "none" if count <= dom else "network card on PCIe"
    label = f"{count}x {gpu}" + ("" if between == "none" else f" in {count // dom} machines of {dom}")
    return Machine(f"{gpu.lower()}x{count}", label, gpu, count, dom, between)


# ---- the hardware numbers -------------------------------------------------------------------------------------------
def hardware(mach: Machine) -> dict:
    """Per-GPU quantities and the measured message tables, each with where it came from (arc.hwprofile)."""
    from arc import hwprofile, kb
    from arc.spec import GPUS
    recs = kb.load()
    count = min(mach.gpus, mach.domain)
    known = mach.gpu in GPUS
    q = hwprofile.resolve(mach.gpu, count, hwprofile.measured(mach.gpu, count, max_age_days=3650, recs=recs)) if known else {}
    cat = hwcat.get(mach.gpu)

    def one(name: str, cat_value) -> dict:
        e = q.get(name) or {}
        if e.get("source") == "measured" and e.get("value") is not None:
            return {"value": e["value"], "label": "measured", "finding_id": e.get("ref"), "source": f"knowledge base finding {e.get('ref')}"}
        return {"value": cat_value, "label": "datasheet" if cat_value is not None else "unknown", "finding_id": None,
                "source": "arc/planner/hardware.py, vendor datasheet" if cat_value is not None else "not known"}

    out = {"hbm_read_tbs": one("hbm_read_tbs", cat.hbm_tbs), "bf16_tflops": one("bf16_tflops", cat.tflops.get("bf16")),
           "fp8_tflops": one("fp8_tflops", cat.tflops.get("fp8")),
           "hbm_gb": {"value": cat.hbm_gb, "label": "datasheet", "finding_id": None, "source": "arc/planner/hardware.py (memory size)"},
           "link_in_gbs": one("alltoall_gbs", cat.scaleup_gbs),
           "link_out_gbs": {"value": cat.scaleout_gbs, "label": "datasheet", "finding_id": None,
                            "source": "arc/planner/hardware.py (network card per GPU, between machines)"}}
    if mach.gpus <= 1:
        out["link_in_gbs"] = {"value": None, "label": "unknown", "finding_id": None, "source": "one GPU: no links"}
    # the probe's per-message tables, by GPU count: {"4": [{"bytes", "allreduce": {"us", "graph_us"}, ...}]}
    tables, found = {}, None
    for name in ("allreduce_gbs", "alltoall_gbs"):
        f = next((r for r in reversed(recs) if r.id == hwprofile.finding_id(mach.gpu, 4, name) and (r.structured or {}).get("hw", {}).get("table")), None)
        if f:
            tables, found = f.structured["hw"]["table"], f.id
            break
    out["tables"], out["tables_finding"] = tables, found
    return out


def _rate(hw: dict, q: str) -> float | None:
    v = hw[q]["value"]
    return None if v is None else v * (1e12 if q in ("hbm_read_tbs", "bf16_tflops", "fp8_tflops") else 1e9)


def interp_us(table: list[dict], op: str, size: float) -> tuple[float | None, str]:
    """A message's measured time at `size` bytes per GPU: the CUDA-graph time when the table has it for every size up to
    16 MB, else the time of a call made from Python ("eager"); a log-log line between the measured sizes; below the
    smallest size, the smallest size's time."""
    small = [r for r in table if r["bytes"] <= (16 << 20)]
    kind = "graph" if small and all((r.get(op) or {}).get("graph_us") for r in small) else "eager"
    pts = sorted((r["bytes"], (r.get(op) or {}).get("graph_us" if kind == "graph" and r["bytes"] <= (16 << 20) else "us"))
                 for r in table if (r.get(op) or {}).get("us"))
    pts = [(b, t) for b, t in pts if t]
    if not pts:
        return None, "not measured"
    if size <= pts[0][0]:
        return pts[0][1], kind
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if size <= b1:
            w = math.log(size / b0) / math.log(b1 / b0)
            return math.exp(math.log(t0) + w * (math.log(t1) - math.log(t0))), kind
    return pts[-1][1] * size / pts[-1][0], kind


# ---- the model's work -------------------------------------------------------------------------------------------------
@dataclass
class Work:
    name: str
    family: str
    hidden: int
    vocab: int
    visits: list  # per layer visit, in order: (dense bytes, all experts' bytes, one expert's parameters, dense parameters)
    experts: int
    active: int
    head_bytes: float
    other_bytes: float  # held on the GPU but not read per step (embeddings, vision)
    draft: dict  # {"k", "layers", "dense_bytes", "expert_bytes", "experts", "active"}
    host_bytes: float  # tables the engine keeps in host memory (DeepSeek's Engram)
    tail: tuple | None  # (first layer that runs only on a prompt's last rows, those rows): DeepSeek's bounded replay
    dense_fp8: bool  # dense matmuls at FP8 (else BF16)
    attn: pmodel.Attention = field(repr=False)
    source: str = ""
    # the weights the GPUs hold, per stored layer: (dense bytes, all experts' bytes). None: one per visit (no loop). A looped
    # model (Inkling) visits some layers several times per step but stores them once.
    stored: list | None = None
    # what the engine allocates per request (capacity, not reads), when it differs from the attention's own read model:
    # {"per_token", "fixed", "source"}. None: the attention's kv_bytes_per_token and kv_fixed_per_seq.
    cache: dict | None = None
    chunk: int = 0  # prompt tokens per prefill step in the engine's setting for this model; 0: CHUNK


INKLING_CHUNK = 8192  # infra/launcher/inkling2_mini.json (engine chunk 8192); resin_models_cuda/inkling2/cache.py PREFILL_CHUNK_SIZE


def inkling_cache(spec_attn: pmodel.Attention, chunk: int = INKLING_CHUNK) -> dict:
    """Inkling's cache as the engine allocates it (engine/resin/models/cuda/resin_models_cuda/inkling2/cache.py, layout():
    a local layer keeps window + max(chunk, draft width) - 1 tokens, not the window; the drafter's 1 global and 2 local
    layers keep their own cache (config mtp_config: 3 layers, local_layer_ids [0, 2]). Reads per step stay the window."""
    row = 2 * 8 * 128 * 2  # K and V, 8 KV heads of 128, BF16 (config text_config; README: KV in BF16)
    globals_, locals_ = 8 + 1, 40 + 2  # target visits (config loop_config, local_layer_ids) + drafter layers
    keep = 1024 + max(chunk, 8) - 1
    return {"per_token": globals_ * row, "fixed": locals_ * keep * row, "keep_tokens_per_local_layer": keep,
            "source": "engine/resin/models/cuda/resin_models_cuda/inkling2/cache.py layout() (local retention = window + "
                      "max(chunk, draft width) - 1); config mtp_config (drafter: 1 global and 2 local layers)"}


def work(model: str) -> Work:
    """From the checkpoint's own tensor sizes where we have them (DeepSeek, Inkling), else the planner's model spec."""
    from arc.planner import roofline as R
    from arc.planner import roofline_inkling as RI
    if "DeepSeek-V4.1" in model:
        m, spec = R.Model(), pmodel.from_fixture("DeepSeek-V4.1-Flash")
        lay = [m.file["layers"][f"layers.{i}"] for i in range(R.LAYERS)]
        visits = [(x["dense_other"] + x["shared"], x["experts"], m.expert_params, x["dense_other"] + x["shared"]) for x in lay]
        mtp = [m.file["layers"][f"mtp.{i}"] for i in range(3)]
        draft = {"k": R.K, "layers": 3, "dense_bytes": sum(x["dense_other"] + x["shared"] for x in mtp), "expert_bytes": mtp[0]["experts"],
                 "experts": 128, "active": 3}
        return Work("DeepSeek-V4.1-Flash", "deepseek_v41", 5120, 129280, visits, 384, 6, m.head, m.file["other"]["embed"], draft,
                    sum(x.get("engram_table", 0) for x in m.file["layers"].values()), (R.FULL_LAYERS, R.TAIL_ROWS), True, spec.attention,
                    "arc/planner/fixtures/deepseek_v41_weights.json (checkpoint tensor headers)")
    if "Inkling-2" in model:
        m, spec = RI.Model(), pmodel.from_fixture("Inkling-2-Mini")
        order = list(range(6)) + [i for _ in range(3) for i in range(6, 18)] + list(range(18, 24))  # config loop_config
        visits = [(m.layers[i]["dense"], m.layers[i]["experts"], m.layers[i]["expert_params"], m.layers[i]["dense"] / 2) for i in order]
        draft = {"k": RI.K, "layers": 3, "dense_bytes": m.other["mtp"], "expert_bytes": 0.0, "experts": 0, "active": 0}
        return Work("Inkling-2-Mini", "inkling2", 2304, RI.VOCAB, visits, 128, 8, m.other["unembed"], m.other["embed"] + m.other["vision"],
                    draft, 0.0, None, False, spec.attention, "arc/planner/fixtures/inkling_weights.json (checkpoint tensor headers)",
                    stored=[(x["dense"], x["experts"]) for x in m.layers], cache=inkling_cache(spec.attention),
                    chunk=INKLING_CHUNK)
    spec = pmodel.load(model)
    n = spec.n_layers
    eparams = spec.moe.expert_bytes / 0.53 if spec.moe else 0.0
    dense_layer = spec.dense_bytes / n
    visits = [(dense_layer, spec.routed_bytes / n, eparams, dense_layer / (1 if spec.precision.get("dense") == "fp8" else 2))] * n
    d = spec.drafter
    return Work(spec.name, spec.family, spec.hidden, spec.vocab, visits, spec.moe.experts if spec.moe else 0, spec.moe.active if spec.moe else 0,
                0.0, 0.0, {"k": d.draft_tokens if d else 0, "layers": 0, "dense_bytes": 0, "expert_bytes": 0, "experts": 0, "active": 0},
                spec.host_bytes, None, spec.precision.get("dense") == "fp8", spec.attention, f"planner model spec ({spec.weights_source})")


def distinct(picks: float, n: int) -> float:
    """Expected number of different experts among `picks` uniform choices out of `n`."""
    return n * (1 - (1 - 1 / n) ** picks) if n and picks else 0.0


# ---- the splits ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Split:
    tp: int
    sp: int
    dp: int
    ep: int
    pp: int
    deep_ep: bool = False
    # sequence parallel as our engine does it ("CP"): a prompt's rows are split, but decode rows and the whole cache are
    # copied on every GPU of the group (engine/resin/resin/_resin.pyi:871: "CP shards prefill and replicates decode").
    # False: the cache is split over the group and a decode step adds the GPUs' partial attention outputs.
    cp_copy: bool = False

    @property
    def copy(self) -> int:
        """GPUs of one attention copy."""
        return self.tp * self.sp

    @property
    def gpus(self) -> int:
        return self.tp * self.sp * self.dp * self.pp

    def name(self, mach: Machine) -> str:
        parts = [f"TP{self.tp}" if self.tp > 1 else "", (f"CP{self.sp}" if self.cp_copy else f"SP{self.sp}") if self.sp > 1 else "",
                 f"DP{self.dp}" if self.dp > 1 else "",
                 f"PP{self.pp}" if self.pp > 1 else ""]
        wide = self.ep > mach.domain or self.ep >= 16
        e = "" if self.ep == 1 else ("wide EP" if wide else "EP") + str(self.ep) + (" (deep EP)" if self.deep_ep else "")
        return " x ".join(p for p in parts + [e] if p) or "1 GPU"


def splits(mach: Machine, moe: bool) -> list[Split]:
    """Every combination that uses all the machine's GPUs. tp and sp stay inside one NVLink domain; dp and pp may cross
    machines. ep holds whole attention copies, or sits inside one; it takes the copy's size, the domain's or the stage's
    (plus 2, 4, 8, 16, 36, 72 where they divide). Where the experts span several copies, a deep-EP variant too."""
    out = []
    for pp in (p for p in PP_CHOICES if mach.gpus % p == 0):
        stage = mach.gpus // pp
        for tp in (t for t in (1, 2, 4, 8) if stage % t == 0 and t <= mach.domain):
            for sp in (s for s in (1, 2, 4, 8) if (stage // tp) % s == 0 and tp * s <= mach.domain):
                dp = stage // (tp * sp)
                eps = [1]
                if moe:
                    eps = sorted({e for e in range(1, stage + 1) if stage % e == 0 and (e % (tp * sp) == 0 or (tp * sp) % e == 0)
                                  and e in {1, tp * sp, min(mach.domain, stage), stage, 2, 4, 8, 16, 36, 72}})
                for ep in eps:
                    for cp_copy in ((False, True) if sp > 1 else (False,)):
                        out.append(Split(tp, sp, dp, ep, pp, cp_copy=cp_copy))
                        if ep > tp * sp:
                            out.append(Split(tp, sp, dp, ep, pp, deep_ep=True, cp_copy=cp_copy))
    return out


# ---- one split, one phase -------------------------------------------------------------------------------------------
def stage_visits(w: Work, s: Split) -> list:
    """The busiest pipeline stage's layer visits (stages hold whole layers; the first ones take the remainder)."""
    return w.visits[: math.ceil(len(w.visits) / s.pp)]


def messages(w: Work, s: Split, mach: Machine, hw: dict, rows: float, prompt: bool, layers: int, draft_rows: float,
             draft_layers: int) -> dict:
    """The messages of one step: what kind, between how many GPUs, how big, how many; their bound (bytes / link speed) and
    their measured projection."""
    msgs = []

    def add(kind: str, group: int, nbytes: float, count: int) -> None:
        if group > 1 and count and nbytes > 0:
            across = 0.0 if group <= mach.domain else (group - mach.domain) / (group - 1)
            msgs.append({"kind": kind, "gpus": group, "bytes_per_gpu": round(nbytes), "count": count, "across_machines": round(across, 3)})

    for r, n, active, experts in ((rows, layers, w.active, w.experts), (draft_rows, draft_layers, w.draft["active"], w.draft["experts"])):
        if not n or not r:
            continue
        if s.ep > 1 and experts:
            if s.ep <= s.copy and not (prompt and s.sp > 1):
                # every GPU of the expert group holds the same rows: each runs its experts, one all-reduce adds the parts
                # (FP32, as the engine does it: experts.py replicated_experts)
                add("all-reduce", s.ep, r * w.hidden * 4, n)
            else:  # rows differ between GPUs: each row goes to the GPUs that own its experts, and comes back
                own = r / (s.sp if prompt else s.copy)
                reach = (s.ep - 1) * (1 - (1 - 1 / s.ep) ** active)  # other GPUs a row's experts sit on
                buf = own * reach * w.hidden * s.ep / (s.ep - 1)  # an all-to-all buffer whose sent part is own x reach x row
                add("all-to-all", s.ep, buf * (1.03 if s.deep_ep else 2.0), n)  # out: FP8 with scales (deep EP) or BF16
                add("all-to-all", s.ep, buf * 2.0, n)  # back: BF16
        if s.tp > 1:  # the attention output is summed over the TP GPUs; so is the MLP's unless the experts did it above
            add("all-reduce", s.tp, r * w.hidden * 2, n * (1 if 1 < s.ep <= s.copy else 2))
        if s.sp > 1 and not prompt and not s.cp_copy:  # decode: each GPU attends over its share of the cache; the parts are added
            add("all-reduce", s.sp, r * w.hidden * 4, n)
    if s.sp > 1 and prompt:  # a prompt: every GPU needs the cache entries of every earlier row
        add("all-gather", s.sp, rows / s.sp * w.attn.kv_bytes_per_token, 1)
    if s.pp > 1:
        add("point-to-point", 2, rows * w.hidden * 2, s.pp - 1)
    bound = proj = model_ms = 0.0
    measured = True  # no messages: nothing to measure
    rate_in = (hw["link_in_gbs"]["value"] or 0) * 1e9
    rate_out = (hw["link_out_gbs"]["value"] or 0) * 1e9
    for m in msgs:
        g = m["gpus"]
        sent = m["bytes_per_gpu"] * (2 * (g - 1) / g if m["kind"] == "all-reduce" else (g - 1) / g if m["kind"] != "point-to-point" else 1)
        t = (sent * (1 - m["across_machines"]) / rate_in if rate_in else 0) + (sent * m["across_machines"] / rate_out if rate_out else 0)
        m["bound_ms"] = round(t * m["count"] * 1e3, 4)
        bound += m["bound_ms"]
        table = (hw.get("tables") or {}).get(str(g)) if mach.gpu == "H200" and g <= 4 and not m["across_machines"] else None
        op = {"all-reduce": "allreduce", "all-to-all": "alltoall", "all-gather": "allgather", "point-to-point": "alltoall"}[m["kind"]]
        us, kind = interp_us(table, op, m["bytes_per_gpu"]) if table else (None, "not measured")
        m["measured_us_each"], m["measured_kind"] = (None if us is None else round(us, 2)), kind
        # the comm model (arc/planner/comm_model.py): latency + bus bytes / bandwidth, calibrated in the graph
        from arc.planner import comm_model as cm
        c = cm.call_us(m["kind"], g, m["bytes_per_gpu"], cm.rate_for(m["kind"], g, hw, mach.gpu), m["across_machines"])
        m["model"] = {k: c[k] for k in ("latency_us", "bandwidth_us", "us", "basis")}
        model_ms += c["us"] * m["count"] / 1e3
        if us is None:
            measured = False
            proj += m["bound_ms"]
        else:
            proj += us * m["count"] / 1e3
    return {"messages": msgs, "bound_ms": round(bound, 4), "projected_ms": round(proj, 4), "measured": measured,
            "comm_model_ms": round(model_ms, 4)}


def step(w: Work, s: Split, mach: Machine, hw: dict, phase: str, size: int, ctx: int = CONTEXT) -> dict:
    """The bounds and the projection of one decode step (size = users, each with `ctx` tokens of context) or one whole prompt
    read alone (size = tokens)."""
    lay = stage_visits(w, s)
    bw, f8, b16 = _rate(hw, "hbm_read_tbs"), _rate(hw, "fp8_tflops"), _rate(hw, "bf16_tflops")
    dense_rate = f8 if w.dense_fp8 else b16  # an FP8 model's attention and index scoring may run at FP8 too: the faster
    # rate keeps the bound a bound
    kv_split = (1 if s.cp_copy else s.sp) * (1 if w.attn.replicated_under_tp else s.tp)  # a one-head cache (MLA) can't be split by TP
    frac = len(lay) / len(w.visits)
    if phase == "decode":
        users = math.ceil(size / s.dp)  # the busiest attention copy
        rows = (w.draft["k"] + 1) * users
        # rows reaching one expert group: the users of the copies it serves (copies without users send nothing)
        group_rows = (w.draft["k"] + 1) * min(size, users * max(1, s.ep // s.copy))
        read = sum(d / s.tp + distinct(group_rows * w.active, w.experts) / w.experts * e / s.ep if w.experts else d / s.tp
                   for d, e, _, _ in lay)
        read += (w.head_bytes + w.draft["dense_bytes"]) / s.tp
        if w.draft["experts"]:
            read += w.draft["layers"] * distinct(w.draft["k"] * users * w.draft["active"], w.draft["experts"]) / w.draft["experts"] \
                * w.draft["expert_bytes"] / s.ep
        kv = users * (w.attn.read_fixed_per_seq + ctx * w.attn.read_bytes_per_token) * frac / kv_split
        fl_dense = sum(2 * dp * rows / s.copy for *_, dp in lay)
        fl_exp = sum(2 * w.active * ep_ * group_rows / s.ep for _, _, ep_, _ in lay) if w.experts else 0.0
        fl_attn = rows * (w.attn.flops_per_query_fixed + ctx * w.attn.flops_per_query_per_ctx) * frac / s.copy
        fl_head = 2 * w.vocab * w.hidden * rows / s.tp
        ex = messages(w, s, mach, hw, rows, False, len(lay), w.draft["k"] * users, w.draft["layers"] if s.pp == 1 else 0)
        stages = s.pp  # one step passes every stage in turn
    else:
        C = w.chunk or CHUNK  # the model's own prompt chunk where its engine setting differs (Inkling: 8,192)
        T, chunk = size, min(C, size)
        steps = math.ceil(T / C)
        tail_from, tail_rows = w.tail or (len(w.visits), 0)
        full = [v for i, v in enumerate(lay) if i < tail_from]
        rest = [v for i, v in enumerate(lay) if i >= tail_from]
        touched = lambda r: (distinct(r * w.active, w.experts) / w.experts) if w.experts else 0.0  # noqa: E731
        read = steps * sum(d / s.tp + touched(chunk) * e / s.ep for d, e, _, _ in full)
        read += sum(d / s.tp + touched(tail_rows) * e / s.ep for d, e, _, _ in rest) + w.head_bytes / s.tp
        kv = (w.attn.read_bytes_per_token * T * steps / 2 + w.attn.read_fixed_per_seq * steps) * frac / kv_split
        fl_dense = sum(2 * dp * T / s.copy for *_, dp in full) + sum(2 * dp * tail_rows / s.copy for *_, dp in rest)
        fl_exp = (sum(2 * w.active * ep_ * T / s.ep for _, _, ep_, _ in full) + sum(2 * w.active * ep_ * tail_rows / s.ep for _, _, ep_, _ in rest)
                  if w.experts else 0.0)
        fl_attn = (w.attn.flops_per_query_fixed * T + w.attn.flops_per_query_per_ctx * T * T / 2) * frac / s.copy
        fl_head = 2 * w.vocab * w.hidden / s.tp
        one = messages(w, s, mach, hw, chunk, True, len(full), 0, 0)
        ex = {**one, "bound_ms": round(one["bound_ms"] * steps, 4), "projected_ms": round(one["projected_ms"] * steps, 4),
              "comm_model_ms": round(one["comm_model_ms"] * steps, 4), "per_chunk": True}
        stages = s.pp if T <= C else 1  # a long prompt fills the pipeline: its stages work on different chunks at once
    vals = {"memory": None if not bw else (read + kv) / bw * 1e3 * stages,
            "compute": None if not (dense_rate and b16 and f8) else
            (fl_dense / dense_rate + fl_exp / f8 + fl_attn / dense_rate + fl_head / b16) * 1e3 * stages,
            "network": ex["bound_ms"]}
    known = {k: v for k, v in vals.items() if v is not None}
    binds = max(known, key=known.get)
    busy = max(known.get("memory", 0.0), known.get("compute", 0.0))
    return {"bounds_ms": {k: None if v is None else round(v, 4) for k, v in vals.items()}, "bound_ms": round(known[binds], 4), "binds": binds,
            "projected_ms": round(busy + ex["projected_ms"], 4), "messages_ms": ex["projected_ms"], "messages_measured": ex["measured"],
            "comm_model_ms": ex.get("comm_model_ms"),
            "read_gb_per_gpu": round((read + kv) / 1e9, 3), "cache_read_gb_per_gpu": round(kv / 1e9, 3),
            "tflop_per_gpu": round((fl_dense + fl_exp + fl_attn + fl_head) / 1e12, 4), "messages": ex["messages"]}


def one_step(w: Work, s: Split, mach: Machine, hw: dict, users: int = 0, ctx: int = 0, rows: int = 0, depth: int = 0,
             last: bool = False) -> dict:
    """The bounds of ONE engine step of any shape: `users` replies decoding (each with `ctx` tokens of context and the
    model's drafts), and/or `rows` prompt tokens read at `depth` tokens into their prompt (`last`: the prompt's final
    chunk, whose last row goes through the vocabulary head). The same formulas as step(); a pure decode step
    one_step(users=u, ctx=c) equals step("decode", u, c). Each bound is also split into its parts, so a profile can hold
    each kernel group to its own part: memory into dense weights, experts, cache and head+drafter; compute into dense,
    experts, attention and head. Calculated, never measured."""
    if not (users or rows):
        raise ValueError("a step reads prompt rows or decodes replies, or both")
    lay = stage_visits(w, s)
    bw, f8, b16 = _rate(hw, "hbm_read_tbs"), _rate(hw, "fp8_tflops"), _rate(hw, "bf16_tflops")
    dense_rate = f8 if w.dense_fp8 else b16
    kv_split = (1 if s.cp_copy else s.sp) * (1 if w.attn.replicated_under_tp else s.tp)
    frac = len(lay) / len(w.visits)
    du = math.ceil(users / s.dp) if users else 0  # the busiest attention copy
    drows = (w.draft["k"] + 1) * du
    group_rows = (w.draft["k"] + 1) * min(users, du * max(1, s.ep // s.copy)) if users else 0
    touched = lambda r: (distinct(r * w.active, w.experts) / w.experts) if w.experts and r else 0.0  # noqa: E731
    mem = {"dense": sum(d / s.tp for d, *_ in lay),
           "experts": sum(touched(group_rows + rows) * e / s.ep for _, e, _, _ in lay),
           "cache": 0.0, "head_and_drafter": 0.0}
    if users:
        mem["head_and_drafter"] += (w.head_bytes + w.draft["dense_bytes"]) / s.tp
        if w.draft["experts"]:
            mem["head_and_drafter"] += w.draft["layers"] * touched_d(w, du) * w.draft["expert_bytes"] / s.ep
        mem["cache"] += du * (w.attn.read_fixed_per_seq + ctx * w.attn.read_bytes_per_token) * frac / kv_split
    if rows:
        if last and not users:
            mem["head_and_drafter"] += w.head_bytes / s.tp
        mem["cache"] += (w.attn.read_fixed_per_seq + (depth + rows) * w.attn.read_bytes_per_token) * frac / kv_split
    fl = {"dense": sum(2 * dp * (drows + rows) / s.copy for *_, dp in lay),
          "experts": sum(2 * w.active * ep_ * (group_rows + rows) / s.ep for _, _, ep_, _ in lay) if w.experts else 0.0,
          "attention": (drows * (w.attn.flops_per_query_fixed + ctx * w.attn.flops_per_query_per_ctx)
                        + rows * (w.attn.flops_per_query_fixed + (depth + rows / 2) * w.attn.flops_per_query_per_ctx)) * frac / s.copy,
          "head": 2 * w.vocab * w.hidden * (drows + (1 if rows and last else 0)) / s.tp}
    rate = {"dense": dense_rate, "experts": f8, "attention": dense_rate, "head": b16}
    ex_bound = ex_proj = 0.0
    msgs, measured = [], True
    if users:
        e = messages(w, s, mach, hw, drows, False, len(lay), w.draft["k"] * du, w.draft["layers"] if s.pp == 1 else 0)
        ex_bound, ex_proj, msgs, measured = e["bound_ms"], e["projected_ms"], e["messages"], e["measured"]
    if rows:
        e = messages(w, s, mach, hw, rows, True, len(lay), 0, 0)
        ex_bound, ex_proj, msgs, measured = (ex_bound + e["bound_ms"], ex_proj + e["projected_ms"], msgs + e["messages"],
                                             measured and e["measured"])
    stages = s.pp
    parts = {"memory": None if not bw else {k: v / bw * 1e3 * stages for k, v in mem.items()},
             "compute": None if not (dense_rate and b16 and f8) else {k: v / rate[k] * 1e3 * stages for k, v in fl.items()}}
    vals = {"memory": None if parts["memory"] is None else sum(parts["memory"].values()),
            "compute": None if parts["compute"] is None else sum(parts["compute"].values()), "network": ex_bound}
    known = {k: v for k, v in vals.items() if v is not None}
    binds = max(known, key=known.get)
    busy = max(known.get("memory", 0.0), known.get("compute", 0.0))
    return {"shape": {"users": users, "ctx": ctx, "rows": rows, "depth": depth, "last": last},
            "bounds_ms": {k: None if v is None else round(v, 4) for k, v in vals.items()}, "bound_ms": round(known[binds], 4),
            "binds": binds, "parts_ms": {q: None if p is None else {k: round(v, 4) for k, v in p.items()} for q, p in parts.items()},
            "projected_ms": round(busy + ex_proj, 4), "messages_ms": round(ex_proj, 4), "messages_measured": measured,
            "read_gb_per_gpu": round(sum(mem.values()) / 1e9, 3), "tflop_per_gpu": round(sum(fl.values()) / 1e12, 4),
            "messages": msgs}


def touched_d(w: Work, users: int) -> float:
    """Share of the drafter's experts one decode step touches (its k rows per user)."""
    return distinct(w.draft["k"] * users * w.draft["active"], w.draft["experts"]) / w.draft["experts"] if w.draft["experts"] else 0.0


def fit(w: Work, s: Split, hw: dict) -> dict:
    """Weights per GPU, room left for the cache, and how many users at CONTEXT tokens fit per attention copy. Weights are
    counted once per stored layer (a looped model visits some layers several times but holds them once); the cache per user
    is what the engine allocates (Work.cache) where that differs from the attention's own reads."""
    held = w.stored if w.stored is not None else [(d, e) for d, e, _, _ in w.visits]
    held = held[: math.ceil(len(held) / s.pp)]  # the busiest stage's layers
    weights = sum(d / s.tp + e / s.ep for d, e in held) + (w.head_bytes + w.other_bytes + w.draft["dense_bytes"]) / s.tp
    weights += w.draft["layers"] * w.draft["expert_bytes"] / s.ep if w.draft["experts"] else 0.0
    room = hw["hbm_gb"]["value"] * 1e9 * GMU - weights
    share = (1 if s.cp_copy else s.sp) * (1 if w.attn.replicated_under_tp else s.tp)
    per_tok, fixed = ((w.cache["per_token"], w.cache["fixed"]) if w.cache else (w.attn.kv_bytes_per_token, w.attn.kv_fixed_per_seq))
    per_user = (fixed + CONTEXT * per_tok) / share
    users = int(room // per_user) if room > 0 else 0
    return {"weights_gb": round(weights / 1e9, 2), "cache_room_gb": round(room / 1e9, 2), "fits": room > 0,
            "cache_gb_per_user_at_context": round(per_user / 1e9, 3), "cache_source": (w.cache or {}).get("source") or "the attention model (config)",
            "users_at_context_per_copy": users, "users_at_context": users * s.dp, "host_tables_gb": round(w.host_bytes / 1e9, 1)}


def engine(w: Work, s: Split, mach: Machine) -> dict:
    """Can our engine (Resin, through the product's job) run this split today, and the line that decides it."""
    from infra.launcher import registry
    caps = registry.parallel_capabilities(w.family) or {}
    line = RUNNER_LINE.get(w.family, "infra/launcher/registry.py")
    checks = [(s.pp > 1, "the engine has no pipeline stages", NO_PP),
              (mach.gpus > mach.domain, "the product starts one machine per job; no engine spans machines", ONE_MACHINE),
              (s.tp > 1 and not caps.get("attn_tp"), "no tensor-parallel attention for this model (attn_tp=False)", line),
              (s.sp > 1 and not caps.get("cp"), "no sequence (context) parallel for this model", line),
              (s.sp > 1 and not s.cp_copy, "the engine's context parallel copies the cache on every GPU; it does not split it (SP)", NO_PP.split(" (")[0]),
              (s.dp > 1 and not caps.get("attn_dp"), "no data-parallel attention for this model", line),
              (s.ep > 1 and not caps.get("ep"), "no expert parallel for this model", line),
              (s.deep_ep, "no DeepEP-style kernels in the engine", NO_DEEPEP)]
    if w.family == "deepseek_v41":
        from infra.launcher import named_settings
        why = (named_settings.refusal("deepseek-ai/DeepSeek-V4.1-Flash", mach.gpu, mach.gpus, mach.gpus,
                                      {"attn_dp": s.dp, "cp": s.sp, "ep": s.ep, "attn_tp": s.tp})
               if mach.gpu == "H200" else "the product has DeepSeek only on H200")
        checks.append((bool(why), f"the product refuses it: {why}", "infra/launcher/deepseek_v41.json"))
    elif w.family != "deepseek_v41" and mach.gpus <= mach.domain:
        # the product's own verdict for this model, GPU and count (deploy.models presets and QUALIFICATIONS, through the
        # registry): never a line kept here by hand (it said "refused" for Inkling on H200 after its quality gate passed)
        rr = _registry_verdict(w.name, mach.gpu, s.gpus)
        if rr is not None and not rr.get("supported"):
            checks.append((True, f"the product does not offer it: {rr.get('reason')}", "infra/launcher/registry.py resin_runner"))
    for bad, why, where in checks:
        if bad:
            return {"can": False, "why": why, "where": where}
    return {"can": True, "why": "the engine and the product accept this split", "where": line}


REPOS = {"Inkling-2-Mini": "thinkingmachines/Inkling-2-Mini", "DeepSeek-V4.1-Flash": "deepseek-ai/DeepSeek-V4.1-Flash"}


def _registry_verdict(name: str, gpu: str, gpus: int) -> dict | None:
    """resin_runner's answer for this model on `gpus` GPUs of this type; None when the registry can't be read."""
    try:
        from infra.launcher.registry import resin_runner
        return resin_runner(REPOS.get(name, name), gpu, gpus)
    except Exception:  # noqa: BLE001 - the table still says what the engine itself supports
        return None


def reason(w: Work, s: Split, r: dict) -> str:
    """Plain sentences about why this split is fast or slow, from its own numbers."""
    if not r["fit"]["fits"]:
        return f"Does not fit: {r['fit']['weights_gb']} GB of weights per GPU leaves no room for the cache."
    d = r["decode_short"]["1"]
    parts = [f"One user: limited by {d['binds']}; each GPU reads {d['read_gb_per_gpu']:.1f} GB per step"]
    if s.tp > 1 and w.attn.replicated_under_tp:
        parts.append(f"TP{s.tp} splits the weights, but every GPU keeps the whole cache (one key-value head)")
    if s.pp > 1:
        parts.append(f"PP{s.pp} spreads the weights, but each step still goes through all {s.pp} stages one after another")
    if d["messages"]:
        n = sum(m["count"] for m in d["messages"])
        cross = any(m["across_machines"] for m in d["messages"])
        parts.append(f"{n} messages per step: {d['messages_ms']:.2f} ms ({'measured times' if d['messages_measured'] else 'not measured, bandwidth only'})"
                     + ("; some go between machines over the network" if cross else ""))
    if s.sp > 1:
        parts.append(f"{'CP' if s.cp_copy else 'SP'}{s.sp} splits a long prompt's work (1M tokens: at least {r['prefill']['1000000']['bound_ms'] / 1e3:.1f} s)")
    return ". ".join(parts) + "."


def analyse(model: str, mach: Machine, hw: dict | None = None, wk: Work | None = None) -> dict:
    """Every split of `model` on `mach`, and the best ones per phase and size."""
    wk = wk or work(model)
    hw = hw or hardware(mach)
    rows = []
    for s in splits(mach, bool(wk.experts)):
        r = {"id": f"{mach.key}/{s.name(mach)}", "name": s.name(mach), "split": {**asdict(s), "gpus": s.gpus}}
        r["fit"] = fit(wk, s, hw)
        r["runs_today"] = engine(wk, s, mach)
        r["decode"] = {str(u): step(wk, s, mach, hw, "decode", u) for u in DECODE_USERS}
        r["decode_short"] = {str(u): step(wk, s, mach, hw, "decode", u, SHORT) for u in DECODE_USERS}
        r["prefill"] = {str(t): step(wk, s, mach, hw, "prefill", t) for t in PROMPTS}
        r["reason"] = reason(wk, s, r)
        rows.append(r)
    best = {}
    ok = [r for r in rows if r["fit"]["fits"]]
    for phase, sizes in (("decode", DECODE_USERS), ("decode_short", DECODE_USERS), ("prefill", PROMPTS)):
        for z in sizes:
            by_b = sorted(ok, key=lambda r: r[phase][str(z)]["bound_ms"])
            by_p = sorted(ok, key=lambda r: r[phase][str(z)]["projected_ms"])
            runs = [r for r in by_p if r["runs_today"]["can"]]
            best[f"{phase}/{z}"] = {"by_bound": [r["id"] for r in by_b[:5]], "by_projection": [r["id"] for r in by_p[:5]],
                                    "engine_best": runs[0]["id"] if runs else None}
    return {"machine": asdict(mach), "model": wk.name, "work_source": wk.source, "hardware": {k: v for k, v in hw.items() if k != "tables"},
            "rows": rows, "best": best}


# ---- the check against a measured profile ---------------------------------------------------------------------------
def nccl_check(hw: dict) -> dict:
    """CP4 + EP4 at 1 user: the messages this model predicts for one decode step, against the engine's measured profile
    (arc/planner/fixtures/nccl_profile_1203.json)."""
    prof = json.loads((FIX / "nccl_profile_1203.json").read_text())
    wk, mach = work("deepseek-ai/DeepSeek-V4.1-Flash"), MACHINES["h200x4"]
    r = step(wk, Split(1, 4, 1, 4, 1, cp_copy=True), mach, hw, "decode", 1, SHORT)
    msgs = r["messages"]
    count = sum(m["count"] for m in msgs)
    return {"layout": "CP4 x EP4 (the engine's way: decode rows and the cache copied on all 4 GPUs), 1 user, 5 drafts",
            "predicted": {"messages": msgs, "count": count, "ms_with_probe_times": r["messages_ms"],
                          "ms_with_in_graph_median": round(count * prof["median_us_in_graph"] / 1e3, 3)},
            "measured": prof}


# ---- outputs ----------------------------------------------------------------------------------------------------------
PLAN = [("deepseek-ai/DeepSeek-V4.1-Flash", k) for k in ("h200x4", "h200x8", "h200x72", "gb200x72")] + \
    [("thinkingmachines/Inkling-2-Mini", k) for k in ("h200x1", "h200x2", "h200x4")]


def build(plan: list | None = None, now: str | None = None) -> dict:
    hws: dict = {}
    out = []
    for model, key in plan or PLAN:
        mach = MACHINES[key] if isinstance(key, str) else key
        hws.setdefault(mach.key, hardware(mach))
        out.append(analyse(model, mach, hws[mach.key]))
    return {"schema": SCHEMA, "generated": now or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None,
            "assumptions": [f"a decode step: each user has {CONTEXT:,} tokens of context (long) or {SHORT:,} (short), and the model's own drafts (DeepSeek 5, Inkling 7)",
                            f"a prompt is read alone, {CHUNK:,} tokens per step; DeepSeek's layers 21-39 run on its last 140 rows only (the engine's replay)",
                            "experts are picked uniformly at random (skewed picks touch fewer experts)",
                            "messages do not overlap other work (measured: 0.0% overlap in the engine's decode profile)",
                            "each message also carries the comm model's cost (latency + bus bytes / bandwidth, the all-reduce "
                            "calibrated inside the CUDA graph on profile B-1; arc/planner/comm_model.py, docs/comm_model.md); "
                            "a step's sum is comm_model_ms",
                            "SP splits the cache over its GPUs and adds their partial attention outputs each decode step; CP is SP as our engine does it: "
                            "the prompt is split, decode rows and the whole cache are copied on every GPU",
                            "not modelled: the engine's 2 small broadcasts per decode step (measured about 4.5 µs each)",
                            "between machines: the network card's datasheet speed, 50 GB/s per GPU; no delay measured there",
                            "GB200 NVL72: datasheet numbers only; we have never measured that hardware"],
            "nccl_check": nccl_check(hws.get("h200x4") or hardware(MACHINES["h200x4"])), "analyses": out}


def _s(ms: float) -> str:
    return f"{ms:.2f} ms" if ms < 100 else f"{ms / 1e3:.2f} s"


def markdown(d: dict, top: int = 6, data: str = "runs/analysis/parallelism.json") -> str:
    c = d["nccl_check"]
    p, m = c["predicted"], c["measured"]
    L = ["# Parallelism: every split, its limits, and whether our engine runs it", "",
         f"Built by `arc/planner/parallelism.py` at {d['generated']} (commit {d['commit']}). Bounds are calculated. Message times are measured "
         f"where the probe has a table, else marked \"not measured\". All the numbers: `{data}`.", "",
         "## The message model, checked against the engine", "",
         f"{c['layout']}. Calculated: {p['count']} messages per step ({', '.join(sorted({x['kind'] for x in p['messages']}))}, "
         f"{p['messages'][0]['bytes_per_gpu']:,} bytes each): {p['ms_with_probe_times']} ms with the probe's times, "
         f"{p['ms_with_in_graph_median']} ms with the median time inside a CUDA graph.", "",
         f"Measured ({m['source']}): {m['all_reduce_per_step']} all-reduces and {m['broadcast_per_step']} broadcasts per step; "
         f"{m['ms_per_step_by_rank']} ms per step by GPU; median {m['median_us_in_graph']} µs each; {m['overlap_pct']}% overlapped by other work.", "",
         f"My first estimate was {m['first_estimate']['ms']} ms ({m['first_estimate']['count']} messages x {m['first_estimate']['us_each']} µs). "
         f"Wrong: {m['what_was_wrong']}", ""]
    for a in d["analyses"]:
        L += [f"## {a['model']} on {a['machine']['label']}", ""]
        L.append("Hardware: " + "; ".join(f"{k} {v['value']} ({v['label']}{', ' + v['finding_id'] if v.get('finding_id') else ''})"
                                         for k, v in a["hardware"].items() if isinstance(v, dict)) + ".")
        L += ["", "| split | fits: weights per GPU, users at 100k | engine runs it | 1 user, short context: bound (limit) / projected | 1 user, 100k context: bound | 64 users, 100k: bound | 100k prompt | 1M prompt | why |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        rows = sorted(a["rows"], key=lambda r: (not r["fit"]["fits"], r["decode_short"]["1"]["projected_ms"]))
        shown = [r for r in rows if r["runs_today"]["can"]][:top] + [r for r in rows if not r["runs_today"]["can"]][:top]
        for r in shown:
            d1, dl, d64 = r["decode_short"]["1"], r["decode"]["1"], r["decode"]["64"]
            L.append(f"| {r['name']} | {'yes' if r['fit']['fits'] else 'no'}: {r['fit']['weights_gb']} GB, {r['fit']['users_at_context']} | "
                     f"{'yes' if r['runs_today']['can'] else 'no: ' + r['runs_today']['why'] + ' (' + r['runs_today']['where'] + ')'} | "
                     f"{_s(d1['bound_ms'])} ({d1['binds']}) / {_s(d1['projected_ms'])}{'' if d1['messages_measured'] else ' (messages not measured)'} | "
                     f"{_s(dl['bound_ms'])} | {_s(d64['bound_ms'])} | {_s(r['prefill']['100000']['bound_ms'])} | {_s(r['prefill']['1000000']['bound_ms'])} | {r['reason']} |")
        b = a["best"]
        L += ["", f"Best 1-user step (short context) by bound: {(b['decode_short/1']['by_bound'] or ['none'])[0]}; by projection: "
                  f"{(b['decode_short/1']['by_projection'] or ['none'])[0]}; best the engine runs: {b['decode_short/1']['engine_best'] or 'none'}. Best at 64 users by bound: {(b['decode/64']['by_bound'] or ['none'])[0]}. "
                  f"Best 1M-token prompt by bound: {(b['prefill/1000000']['by_bound'] or ['none'])[0]}.", ""]
    L += ["## Assumptions", ""] + [f"- {x}" for x in d["assumptions"]]
    return "\n".join(L) + "\n"


def main() -> int:
    d = build()
    out = ROOT / "runs" / "analysis" / "parallelism.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    (ROOT / "docs" / "parallelism.md").write_text(markdown(d))
    print(f"{sum(len(a['rows']) for a in d['analyses'])} splits -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
