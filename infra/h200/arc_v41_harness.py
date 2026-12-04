"""DeepSeek-V4.1-Flash on Hopper with Resin: rank processes for full-model runs inside the `arc-resin-h200` app.

Each rank builds the sm90 runner (Hopper stand-ins, host Engram), captures CUDA graphs and joins the attention-DP
engine. Drivers then
  1. run the offline teacher-forced parity pass on the vLLM oracle token ids (Engine API: prompt logprobs with the
     top-1 alternative, greedy generation with top-5 logprobs), writing one JSON file per driver;
  2. serve HTTP (Resin's Rust frontend on :8100; /v1/completions is added by the proxy in arc_v41_proxy.py).
Imported by spawned workers, so this module must stay importable without Modal.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash"
RAW_PREFIX = "<<ARC_TOKEN_IDS>>"


@dataclass
class RunConfig:
    model_path: str
    out_dir: str
    world_size: int = 4
    attn_dp: int = 4
    ep: int = 4
    context: int = 163840
    max_batch: int = 32
    chunk: int = 2048
    draft: int = 3
    gmu: float = 0.85
    swa_replay_mode: str = "off"
    swa_replay_tokens: int = 140  # Resin's default; vLLM v0.33 replays the model's sliding window (128)
    max_batch_tokens: int = 0  # scheduler cap on tokens per step; 0 = runner default (max_batch x chunk)
    host_cache_gb: float = 0.0  # Resin's host-DRAM prefix tier (MemoryCacheStorage) per DP rank; 0 = off
    host_cache_policy: str = "write_through"  # or "write_through_selective" (Resin's default)
    checkpoint_interval: int = 0  # prefix_cache_checkpoint_interval: retain SWA checkpoints every N tokens
    prefill_graph: str = "breakable"
    decode_graph: str = "full"
    http_port: int = 8100
    oracle: str | None = None  # path of oracle.json (vLLM) or None
    parity_rows: list[int] | None = None
    inference_overrides: dict = field(default_factory=dict)
    serve_http: bool = True
    smoke_prompts: int = 0  # >0: synthetic smoke requests instead of the oracle
    synthetic_al: float | None = None  # AgentX golden AL (drafts + bonus); None = lossless verification
    agentx: bool = False  # serve in AgentX mode: no stop tokens (ignore_eos), plain-text parser
    fidelity: dict | None = None  # {"vllm_dir": <run dir with run_a/row*.npz>, "k": 64, "rows": [...]}
    timeline: dict | None = None  # {"configs": [[per_rank, ctx], ...], "decode_steps": n, ...} -> run_timeline
    count_graph_nodes: bool = False  # keep captured cudaGraph_t objects and count their nodes (perf notes)
    profile_prefill: bool = False  # torch.profiler kernel census of one eager prefill (perf notes)
    # Lane M decode benchmark: one request per driver, then direct replays of its decode graph.
    bench_tokens: int = 0  # >0: decode this many tokens per driver, then benchmark the graph
    bench_prompt: int = 2565
    bench_replays: int = 40
    bench_profiles: int = 3
    profile_phases: bool = False  # DSpark phase events inside the decode graph (draft / verify / commit)
    graph_shapes: list | None = None  # explicit decode graph shapes [[batch, width], ...] (default: all buckets)


def log(rank, message):
    print(f"[rank {rank} {time.strftime('%H:%M:%S')}] {message}", flush=True)


def make_runner(cfg: RunConfig, device: str, groups):
    from resin.backend.cuda.graphs import default_decode_graph_shapes
    from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

    shapes = (
        default_decode_graph_shapes(cfg.context, speculative=bool(cfg.draft), max_batch_size=cfg.max_batch)
        if cfg.decode_graph != "disabled" else ()
    )
    if cfg.graph_shapes and cfg.decode_graph != "disabled":
        shapes = tuple(tuple(int(x) for x in shape) for shape in cfg.graph_shapes)
    return DeepSeekV41CudaRunner(
        cfg.model_path,
        device=device,
        parallel_groups=groups,
        max_seq_len=cfg.context,
        max_batch_size=cfg.max_batch,
        speculative_draft_tokens=cfg.draft,
        prefill_chunk_size=cfg.chunk,
        expert_backend="flashinfer",
        gpu_memory_utilization=cfg.gmu,
        cuda_graph_prefill=cfg.prefill_graph,
        cuda_graph_decode=cfg.decode_graph,
        cuda_graph_decode_shapes=shapes,
        swa_replay_mode=cfg.swa_replay_mode,
        swa_replay_tokens=cfg.swa_replay_tokens,
        profile_graph_phases=cfg.profile_phases or bool(cfg.timeline),
    )


# ------------------------------------------------------------------------------------------------ parity pass


def _tokenizer(cfg):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(cfg.model_path) / "tokenizer.json"))


def _vllm_generated_ids(tok, row):
    """Recover vLLM's generated token ids: re-encode its text and accept only if the per-token strings agree with
    the oracle's logprobs.tokens list. Returns (ids or None, reason)."""
    lp = row.get("logprobs") or {}
    tokens = lp.get("tokens") or []
    if not tokens:
        return None, "no generated tokens in oracle"
    ids = tok.encode(row["text"], add_special_tokens=False).ids
    decoded = [tok.decode([i], skip_special_tokens=False) for i in ids]
    if len(ids) == len(tokens) and decoded == tokens:
        return ids, "exact"
    if len(ids) == len(tokens):
        return ids, "length-match"
    return None, f"retokenized {len(ids)} != oracle {len(tokens)}"


def _drain(engine, watch=None):
    """Step until no driver has work (has_work is a collective vote, so every driver loops together)."""
    events = []
    while engine.has_work():
        for event in engine.step():
            if watch is not None and event.request_id == watch:
                lp = event.logprobs
                events.append((event.token_id, None if lp is None else lp.logprob,
                               None if lp is None else [list(x) for x in lp.top_logprobs]))
    return events


def run_parity(cfg: RunConfig, engine, recipe, driver: int, drivers: int, rank: int):
    """Lockstep rounds: in each round every driver submits at most one request, then all drivers drain together."""
    from resin import SamplingParams

    tok = _tokenizer(cfg)
    rows = json.load(open(cfg.oracle)) if cfg.oracle else []
    indices = list(range(len(rows))) if cfg.parity_rows is None else [i for i in cfg.parity_rows if i < len(rows)]
    mine = [i for n, i in enumerate(indices) if n % drivers == driver]
    rounds = (len(indices) + drivers - 1) // drivers
    stop = list(recipe.stop_token_ids)
    results = []
    for round_index in range(rounds):
        row = rows[mine[round_index]] if round_index < len(mine) else None
        record = None
        if row is not None:
            prompt = [int(x) for x in row["prompt_ids"]]
            gen_ids, gen_reason = _vllm_generated_ids(tok, row)
            n_gen = len((row.get("logprobs") or {}).get("tokens") or []) or 256
            record = {"index": mine[round_index], "id": row.get("id"), "n_prompt": len(prompt),
                      "gen_reason": gen_reason, "vllm_gen_ids": gen_ids, "rank": rank}
        # R2: teacher-forced scoring of the prompt plus vLLM's greedy continuation (when recoverable).
        t0 = time.time()
        lease = None
        if record is not None:
            lease = engine.submit(prompt + (gen_ids or []), sampling_params=SamplingParams(
                max_output_tokens=0, prompt_logprobs=True, prompt_top_logprobs=1, temperature=0.0))
        _drain(engine)
        if record is not None:
            scores = lease.prompt_logprobs or []
            record["forced_logprobs"] = [None if s is None else s.logprob for s in scores]
            record["forced_top1"] = [None if s is None or not s.top_logprobs else list(s.top_logprobs[0])
                                     for s in scores]
            record["forced_s"] = round(time.time() - t0, 2)
        # R1: greedy generation from the prompt alone, with real speculative verification.
        t0 = time.time()
        lease = None
        if record is not None:
            lease = engine.submit(prompt, sampling_params=SamplingParams(
                max_output_tokens=n_gen, stop_token_ids=stop, temperature=0.0, logprobs=True, top_logprobs=5))
        events = _drain(engine, None if lease is None else lease.request_id)
        if record is not None:
            generated = lease.take_result()
            record["greedy_ids"] = list(generated)
            record["greedy_logprobs"] = [e[1] for e in events]
            record["greedy_top5"] = [e[2] for e in events]
            record["greedy_text"] = tok.decode(list(generated), skip_special_tokens=False)
            record["greedy_s"] = round(time.time() - t0, 2)
            record["cached_tokens"] = lease.cached_tokens
            results.append(record)
            log(rank, f"parity row {record['index']} ({record['id']}, {record['n_prompt']} tok): forced "
                      f"{record['forced_s']}s greedy {record['greedy_s']}s, {len(generated)} tokens")
            with open(f"{cfg.out_dir}/parity_driver{driver}.json", "w") as f:
                json.dump(results, f)
    return results


def run_fidelity(cfg: RunConfig, engine, driver: int, drivers: int, rank: int) -> dict:
    """Fidelity gate, our side: score vLLM's teacher-forced sequences with our top-k AND our logprobs on vLLM's own
    top-k ids at every position (exact KL support), one request per driver per lockstep round."""
    import glob

    import numpy as np

    from resin import SamplingParams

    f = cfg.fidelity
    k = int(f.get("k", 64))
    src = f"{f['vllm_dir']}/run_a"
    rows = sorted(int(Path(x).stem.removeprefix("row")) for x in glob.glob(f"{src}/row*.npz"))
    if f.get("rows") is not None:
        rows = [r for r in rows if r in set(f["rows"])]
    if f.get("max_tokens"):  # merge gate (a): top-64 KL on rows up to 8k tokens; long rows use parity top-1
        lengths = {s["index"]: s["n"] for s in json.load(open(f"{f['vllm_dir']}/sequences.json"))}
        rows = [r for r in rows if lengths.get(r, 0) <= int(f["max_tokens"])]
    mine = [r for n, r in enumerate(rows) if n % drivers == driver]
    rounds = (len(rows) + drivers - 1) // drivers
    out_dir = f"{cfg.out_dir}/fidelity_ours"
    os.makedirs(out_dir, exist_ok=True)
    done = []
    from resin_models_cuda.deepseek_v41 import hopper

    # Discrete-choice probes recompute every index layer's logits in FP32 (and the router in FP64) on every eager
    # prefill chunk: on the 114k row that exceeded the 600 s driver-vote timeout (gate batch1, 2026-12-02). Opt-in.
    if os.environ.get("ARC_FIDELITY_PROBES") == "1":
        os.environ["ARC_DISCRETE_PROBE"] = "1"
    hopper.PROBE_STATS.clear()
    for round_index in range(rounds):
        lease = None
        if round_index < len(mine):
            index = mine[round_index]
            ref = np.load(f"{src}/row{index}.npz")
            tokens = ref["tokens"].tolist()
            targets = [[]] + [[int(x) for x in row if x >= 0] for row in ref["ids"][1:]]
            t0 = time.time()
            lease = engine.submit(tokens, sampling_params=SamplingParams(
                max_output_tokens=0, prompt_logprobs=True, prompt_top_logprobs=k, temperature=0.0),
                prompt_target_logprobs=targets)
        _drain(engine)
        if lease is not None:
            scores = lease.prompt_logprobs or []
            n = len(tokens)
            actual = np.full(n, np.nan, dtype=np.float32)
            top_ids = np.full((n, k), -1, dtype=np.int32)
            top_lps = np.full((n, k), -np.inf, dtype=np.float32)
            tgt_lps = np.full((n, k), -np.inf, dtype=np.float32)
            for t, sc in enumerate(scores):
                if sc is None:
                    continue
                actual[t] = sc.logprob
                for j, (tid, lp) in enumerate(sc.top_logprobs[:k]):
                    top_ids[t, j], top_lps[t, j] = tid, lp
                tmap = dict(sc.target_logprobs)
                for j, tid in enumerate(ref["ids"][t]):
                    if tid >= 0 and int(tid) in tmap:
                        tgt_lps[t, j] = tmap[int(tid)]
            np.savez_compressed(f"{out_dir}/row{index}.npz", actual=actual, top_ids=top_ids, top_lps=top_lps,
                                tgt_lps=tgt_lps, tokens=np.asarray(tokens, dtype=np.int32))
            done.append({"index": index, "n": n, "s": round(time.time() - t0, 1)})
            log(rank, f"fidelity row {index}: {n} tokens in {done[-1]['s']}s")
    os.environ.pop("ARC_DISCRETE_PROBE", None)
    probes = {name: dict(v) for name, v in hopper.PROBE_STATS.items()}
    with open(f"{out_dir}/discrete_probe_rank{rank}.json", "w") as handle:
        json.dump(probes, handle, indent=1)
    gen = run_fidelity_generation(cfg, engine, mine, rounds, src, out_dir, k, rank)
    return {"rows": done, "discrete_probe": probes, "generation": gen}


def run_fidelity_generation(cfg: RunConfig, engine, mine, rounds, src, out_dir, k, rank) -> list[dict]:
    """Decode-path fidelity: greedy generation from each prompt with top-k logprobs on every generated token, through
    the engine's real prefill (its SWA replay mode) and decode (DSpark verify, lossless). Compared with vLLM's own
    greedy generation (vllm_fidelity gen passes) on the positions where both histories are still identical."""
    import numpy as np

    from resin import SamplingParams

    steps = int(cfg.fidelity.get("gen_tokens", 128))
    if not steps:
        return []
    done = []
    for round_index in range(rounds):
        lease = None
        if round_index < len(mine):
            index = mine[round_index]
            ref = np.load(f"{src}/row{index}.npz")
            prompt = ref["tokens"][: int(ref["n_prompt"])].tolist()
            t0 = time.time()
            lease = engine.submit(prompt, sampling_params=SamplingParams(
                max_output_tokens=steps, temperature=0.0, logprobs=True, top_logprobs=k, stop_token_ids=[]),
                cache_salt=f"fidelity-gen-{index}-{time.time()}")
        events = _drain(engine, watch=None if lease is None else lease.request_id)
        if lease is not None:
            ids = np.asarray([e[0] for e in events], dtype=np.int32)
            top_ids = np.full((len(events), k), -1, dtype=np.int32)
            top_lps = np.full((len(events), k), -np.inf, dtype=np.float32)
            for t, (_, _, top) in enumerate(events):
                for j, (tid, lp) in enumerate((top or [])[:k]):
                    top_ids[t, j], top_lps[t, j] = tid, lp
            np.savez_compressed(f"{out_dir}/gen_row{index}.npz", ids=ids, top_ids=top_ids, top_lps=top_lps,
                                n_prompt=len(prompt))
            done.append({"index": index, "n": int(len(ids)), "s": round(time.time() - t0, 1)})
            log(rank, f"fidelity gen row {index}: {len(ids)} tokens in {done[-1]['s']}s")
    return done


HOST_TIER_PROMPTS = (  # (oracle row, start, stop): eight 3k-7k-token prompts from three documents, two per driver
    (18, 0, 7286), (19, 0, 7000), (20, 0, 7000), (19, 10000, 16000),
    (20, 20000, 24000), (20, 40000, 46000), (18, 0, 3000), (20, 60000, 65000))


def host_cache_control(cfg: RunConfig, engine, rank: int, tier, driver: int, drivers: int) -> dict:
    """Host-DRAM prefix tier check (lead, 2026-12-02), lockstep on every driver, several prompts per driver.

    Per prompt, each leg in its own cache namespace, 64 greedy tokens with top-5 logprobs:
      fresh1, fresh2  no prefix hit (fresh2 vs fresh1 is the measured run-to-run floor)
      gpu             the bare prompt first (1 output token keeps the prompt-end checkpoint), then a GPU prefix hit
      host            the bare prompt first (write-through to host), GPU prefix cache cleared, then a host restore
      corrupt         as host, with one byte of a stored history payload flipped in host memory (negative control)
    Bytes: ChecksumStorage hashes each stored region on the device at store and each loaded region on the device
    after load; host legs must verify every loaded region exactly, the corrupt leg must report a mismatch.
    Numerics: top-5 logprobs on the positions whose contexts are still identical, host vs fresh1 judged against
    max(fresh2 vs fresh1, gpu vs fresh1), since repeats are not bit-identical under ADP4 on long prompts."""
    from arc_host_tier_check import compare_paths, summarize
    from resin import SamplingParams

    local = getattr(engine, "local", engine)
    rows = json.load(open(cfg.oracle)) if cfg.oracle else None
    prompts = [list(rows[i]["prompt_ids"])[a:b] if rows else list(range(1000 + a, 1000 + b)) for i, a, b in
               HOST_TIER_PROMPTS]
    mine = [p for n, p in enumerate(prompts) if n % drivers == driver]
    rounds = (len(prompts) + drivers - 1) // drivers

    def generate(prompt, salt, tokens=64):
        lease = None
        if prompt is not None:
            lease = engine.submit(prompt, sampling_params=SamplingParams(
                max_output_tokens=tokens, temperature=0.0, logprobs=True, top_logprobs=5, stop_token_ids=[]),
                cache_salt=salt)
        events = _drain(engine, None if lease is None else lease.request_id)
        return None if lease is None else {"events": events, "cached": lease.cached_tokens}

    def settle():
        for _ in range(100):  # write-through stores retire (and are hashed) before the GPU copy goes
            pending = (getattr(local.metrics_snapshot(), "cache", None) or {}).get("storage_pending", 0)
            if not pending:
                return
            time.sleep(0.1)

    tier.armed = True
    out = []
    try:
        for round_index in range(rounds):
            prompt = mine[round_index] if round_index < len(mine) else None
            tag = f"tier-check-{rank}-{round_index}"
            legs, checks = {}, {}
            for leg in ("fresh1", "fresh2", "gpu", "host", "corrupt"):
                tier.reset()
                if leg in ("gpu", "host", "corrupt"):
                    tier.corrupt_next_store = leg == "corrupt"
                    generate(prompt, f"{tag}-{leg}", tokens=1)
                    settle()
                    if leg != "gpu":
                        local.clear_prefix_cache()
                legs[leg] = generate(prompt, f"{tag}-{leg}")
                checks[leg] = {k: (list(v) if isinstance(v, list) else v) for k, v in tier.stats.items()}
            if prompt is None:
                continue
            e = {k: v["events"] for k, v in legs.items()}
            out.append({
                "prompt_tokens": len(prompt), "cached": {k: v["cached"] for k, v in legs.items()},
                "bytes": {k: checks[k] for k in ("host", "corrupt")},
                "fresh2_vs_fresh1": compare_paths(e["fresh1"], e["fresh2"]),
                "gpu_vs_fresh1": compare_paths(e["fresh1"], e["gpu"]),
                "host_vs_fresh1": compare_paths(e["fresh1"], e["host"]),
                "host_vs_gpu": compare_paths(e["gpu"], e["host"])})
    finally:
        tier.armed, tier.corrupt_next_store = False, False
        tier.reset()
    floor_ff = summarize([o["fresh2_vs_fresh1"] for o in out])
    floor_gf = summarize([o["gpu_vs_fresh1"] for o in out])
    host_f = summarize([o["host_vs_fresh1"] for o in out])
    host_g = summarize([o["host_vs_gpu"] for o in out])

    def within(stat):
        bound = {q: max([x for x in (floor_ff[q], floor_gf[q]) if x is not None], default=0.0) for q in ("mean", "p99")}
        return all(stat[q] is not None and stat[q] <= 1.5 * bound[q] + 1e-3 for q in ("mean", "p99"))

    host_bytes = [o["bytes"]["host"] for o in out]
    corrupt_bytes = [o["bytes"]["corrupt"] for o in out]
    result = {
        "prompts": [{k: v for k, v in o.items() if k not in ("fresh2_vs_fresh1", "gpu_vs_fresh1", "host_vs_fresh1",
                                                              "host_vs_gpu")}
                    | {k: {"positions": o[k]["positions"], "first_divergence": o[k]["first_divergence"],
                           "max": max(o[k]["max_abs_dlogprob"], default=None)}
                       for k in ("fresh2_vs_fresh1", "gpu_vs_fresh1", "host_vs_fresh1", "host_vs_gpu")}
                    for o in out],
        "floor_fresh2_vs_fresh1": floor_ff, "floor_gpu_vs_fresh1": floor_gf, "host_vs_fresh1": host_f,
        "host_vs_gpu": host_g,
        "checks": {
            "gpu_leg_hits": bool(out) and all(o["cached"]["gpu"] > 0 for o in out),
            "host_leg_restores": bool(out) and all(o["cached"]["host"] > 0 for o in out),
            "host_bytes_exact": bool(out) and all(b["verified"] > 0 and b["mismatch"] == 0 and b["unverified"] == 0
                                                  and b["host_mismatch"] == 0 and not b["errors"]
                                                  for b in host_bytes),
            "negative_control_caught": bool(out) and all(b["corrupted"] == 1 and b["mismatch"] >= 1
                                                         for b in corrupt_bytes),
            "host_numerics_within_floor": bool(out) and within(host_f)}}
    result["pass"] = all(result["checks"].values())
    log(rank, f"host tier check: pass={result['pass']} {result['checks']} floor {floor_ff} gpu {floor_gf} "
              f"host {host_f} cached {[o['cached'] for o in out]}")
    return result


def check_synthetic_al(cfg: RunConfig, runner, engine, rank: int) -> dict:
    """Enable the golden AL, then measure it on one 512-token generation per driver (lockstep)."""
    from resin import SamplingParams

    before = dict(runner.speculative_stats)
    runner.set_synthetic_acceptance(cfg.synthetic_al)
    tok = _tokenizer(cfg)
    prompt = tok.encode("Write a long Python module that implements a JSON parser with tests.").ids
    lease = engine.submit(prompt, sampling_params=SamplingParams(max_output_tokens=512, temperature=1.0,
                                                                stop_token_ids=[]))
    _drain(engine)
    n = len(lease.take_result())
    after = dict(runner.speculative_stats)
    blocks = after["blocks"] - before["blocks"]
    emitted = after["emitted"] - before["emitted"]
    out = {"target_al": cfg.synthetic_al, "tokens": n, "blocks": blocks, "emitted": emitted,
           "measured_al": round(emitted / max(blocks, 1), 3)}
    log(rank, f"synthetic AL check: {out}")
    return out


KERNEL_CLASSES = (
    ("observe_expert_counter", ("index_add", "indexFuncLargeIndex", "indexFuncSmallIndex")),
    ("moe_grouped_gemm", ("GemmUniversal", "cutlass_kernels", "moe_gemm", "expandInputRows", "doActivation",
                          "finalizeMoeRouting", "computeStridesTmaWarpSpecialized", "buildMinLatency")),
    ("fp8_gemm_tilelang", ("fp8_gemm_kernel",)),
    ("act_quant", ("act_quant_kernel", "fp4_quant_kernel", "per_token_cast")),
    ("bf16_fp32_gemm", ("sm90_bf16_gemm", "nvjet", "xmma_gemm", "gemm_", "Gemm")),
    ("hc_prenorm_sinkhorn_post", ("hc_prenorm", "hc_split_sinkhorn", "mhc_", "_mhc", "norm_fn")),
    ("attention_flashmla", ("sparse_attn_fwd",)),
    ("kv_gather_unpack", ("unpack_kv",)),
    ("indexer_logits", ("_fp4_paged_mqa_logits",)),
    ("topk_select", ("deep_select", "topk", "TopK", "radix", "sort")),
    ("tilelang_kv_meta", ("fused_norm_rope", "metadata", "kv_index", "candidate", "compress", "copy_engine")),
    ("ep_comm", ("moe_a2a", "a2a", "nccl", "AllReduce", "allreduce", "mnnvl", "Dispatch", "Combine")),
    ("engram", ("_lookup", "engram")),
    ("sampling_scoring", ("sampl", "scor", "argmax", "softmax", "logsumexp", "cute")),
    ("rmsnorm", ("rmsnorm", "RMSNorm", "rms_norm", "quack")),
    ("torch_elementwise_misc", ("at::native", "elementwise", "reduce_kernel", "Cat", "index", "fill", "copy")),
    ("memcpy_memset", ("Memcpy", "Memset", "memcpy", "memset")),
)


def classify(name: str) -> str:
    for label, keys in KERNEL_CLASSES:
        if any(k in name for k in keys):
            return label
    return "other"


def kernel_census(prof, steps: int) -> dict:
    """Per-class GPU time and launch counts, GPU busy time (union of kernel intervals), span and gaps."""
    import torch

    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    if not kernels:
        return {"kernels": 0}
    intervals = sorted((e.time_range.start, e.time_range.end) for e in kernels)
    busy, cursor_start, cursor_end, gaps = 0.0, None, None, []
    for start, end in intervals:
        if cursor_end is None or start > cursor_end:
            if cursor_end is not None:
                busy += cursor_end - cursor_start
                gaps.append(start - cursor_end)
            cursor_start, cursor_end = start, end
        else:
            cursor_end = max(cursor_end, end)
    busy += cursor_end - cursor_start
    span = intervals[-1][1] - intervals[0][0]
    by_class, by_name = {}, {}
    for e in kernels:
        dur = (e.time_range.end - e.time_range.start) / 1e3
        label = classify(e.name)
        rec = by_class.setdefault(label, [0, 0.0])
        rec[0] += 1
        rec[1] += dur
        rec = by_name.setdefault(e.name[:100], [0, 0.0, label])
        rec[0] += 1
        rec[1] += dur
    gaps_us = sorted(gaps)
    return {
        "steps": steps, "kernels": len(kernels), "kernels_per_step": round(len(kernels) / max(steps, 1), 1),
        "span_ms": round(span / 1e3, 3), "busy_ms": round(busy / 1e3, 3), "gaps_ms": round((span - busy) / 1e3, 3),
        "gap_count": len(gaps), "gap_us_p50": gaps_us[len(gaps_us) // 2] if gaps_us else 0,
        "gap_us_p90": gaps_us[int(len(gaps_us) * 0.9)] if gaps_us else 0,
        "by_class_ms_per_step": {k: [round(v[0] / steps, 1), round(v[1] / steps, 3)]
                                 for k, v in sorted(by_class.items(), key=lambda kv: -kv[1][1])},
        "top_kernels_ms_per_step": [[k, round(v[0] / steps, 1), round(v[1] / steps, 3), v[2]] for k, v in
                                    sorted(by_name.items(), key=lambda kv: -kv[1][1])[:40]],
    }


class VoteTimer:
    """Wrap DistributedWorker._vote to time every collective driver vote (host-side coordination per step)."""

    def __init__(self, worker):
        import time as _time

        self.records = {}
        original = worker._vote

        def timed(group, operation, values=(), *, error=None):
            start = _time.perf_counter()
            try:
                return original(group, operation, values, error=error)
            finally:
                rec = self.records.setdefault(operation, [0, 0.0])
                rec[0] += 1
                rec[1] += _time.perf_counter() - start

        worker._vote = timed

    def take(self) -> dict:
        out = {k: [v[0], round(v[1] * 1e3, 3)] for k, v in self.records.items()}
        self.records = {}
        return out


def run_timeline(cfg: RunConfig, runner, worker, engine, rank: int, drivers: int) -> dict:
    """Time accounting: for each (requests per DP rank, context) config, prefill the contexts (profiling one
    2,048-token chunk near the end of the first request), then run decode steps three ways: with overlap (step wall
    time), without overlap (DSpark phase timings), and under torch.profiler (kernel census, gaps). Every driver runs
    the same number of has_work/step calls, so the collective votes stay in lockstep."""
    import numpy as np
    import torch

    from resin import SamplingParams

    t = cfg.timeline
    votes = VoteTimer(worker) if worker is not None and hasattr(worker, "_vote") else None
    long_ids = []
    if cfg.oracle:
        rows = json.load(open(cfg.oracle))
        long_ids = max(rows, key=lambda r: len(r["prompt_ids"]))["prompt_ids"]
    rng = np.random.default_rng(rank)
    results = []
    steps_warm, steps_measure, steps_prof = t.get("warm", 5), t.get("measure", 20), t.get("profile", 3)
    for conc, ctx in t["configs"]:
        if cfg.synthetic_al is not None:
            runner.set_synthetic_acceptance(cfg.synthetic_al)
        per_rank = conc // drivers + (1 if rank < conc % drivers else 0)
        leases = []
        for i in range(per_rank):
            base = long_ids if len(long_ids) >= ctx else rng.integers(100, 120000, ctx).tolist()
            prompt = [int(x) for x in base[:ctx]]
            prompt[1] = 100 + (rank * 1000 + i) % 50000  # distinct prompts (no prefix sharing)
            leases.append(engine.submit(prompt, sampling_params=SamplingParams(
                max_output_tokens=100000, temperature=1.0, stop_token_ids=[])))
        ids = {lease.request_id for lease in leases}
        record = {"conc": conc, "per_rank": per_rank, "context": ctx, "rank": rank}
        # Prefill (lockstep: every driver steps until all drivers' requests have their first token). Profile the
        # chunk that ends near ctx - chunk on the first config.
        target_chunk = max(ctx // cfg.chunk - 2, 0)
        prefill_steps, chunk_wall, started = 0, [], set()
        if votes:
            votes.take()
        while True:
            profile = rank == 0 and prefill_steps == target_chunk and conc == t["configs"][0][0] and per_rank
            start = time.perf_counter()
            if profile:
                acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                with torch.profiler.profile(activities=acts) as prof:
                    events = engine.step(allow_overlap=False)
                    torch.cuda.synchronize()
                wall = time.perf_counter() - start
                record["prefill_chunk"] = {"step": prefill_steps, "approx_context": (target_chunk + 1) * cfg.chunk,
                                           "wall_ms": round(wall * 1e3, 2), **kernel_census(prof, 1)}
                prof.export_chrome_trace(f"{cfg.out_dir}/trace_prefill_r{rank}_c{conc}x{ctx}.json")
            else:
                events = engine.step(allow_overlap=False)
                torch.cuda.synchronize()
                chunk_wall.append(time.perf_counter() - start)
            started.update(e.request_id for e in events if e.request_id in ids)
            prefill_steps += 1
            flag = torch.tensor([int(started >= ids)], device=f"cuda:{torch.cuda.current_device()}")
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
            if int(flag.item()):
                break
        record["prefill_steps"] = prefill_steps
        record["prefill_step_wall_ms_mean"] = round(float(np.mean(chunk_wall)) * 1e3, 2) if chunk_wall else None
        record["prefill_step_wall_ms"] = [round(w * 1e3, 2) for w in chunk_wall]  # per chunk: wall vs context
        if votes:
            record["prefill_votes"] = votes.take()
        # Decode with overlap: wall per step.
        for _ in range(steps_warm):
            engine.step()
        torch.cuda.synchronize()
        before = dict(runner.speculative_stats)
        start = time.perf_counter()
        for _ in range(steps_measure):
            engine.step()
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        after = dict(runner.speculative_stats)
        blocks = after["blocks"] - before["blocks"]
        record["decode_overlap"] = {"steps": steps_measure, "wall_ms_per_step": round(wall / steps_measure * 1e3, 3),
                                    "blocks": blocks, "emitted": after["emitted"] - before["emitted"],
                                    "tokens_per_block": round((after["emitted"] - before["emitted"]) / max(blocks, 1), 3)}
        if votes:
            record["decode_overlap"]["votes"] = votes.take()
        # Decode without overlap: DSpark phase timings from the graph's own events.
        phases, walls = [], []
        for _ in range(steps_measure):
            start = time.perf_counter()
            engine.step(allow_overlap=False)
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - start)
            last = getattr(runner, "last_dspark_phase_ms", None)
            if last:
                phases.append(last)
        record["decode_sync"] = {"steps": steps_measure, "wall_ms_per_step": round(float(np.mean(walls)) * 1e3, 3),
                                 "phases_ms_mean": {k: round(float(np.mean([p[k] for p in phases])), 3)
                                                    for k in (phases[0] if phases else {})},
                                 "phase_samples": len(phases)}
        if votes:
            record["decode_sync"]["votes"] = votes.take()
        # Kernel census of a few decode steps.
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for _ in range(steps_prof):
                engine.step(allow_overlap=False)
            torch.cuda.synchronize()
        record["decode_kernels"] = kernel_census(prof, steps_prof)
        if rank == 0:
            prof.export_chrome_trace(f"{cfg.out_dir}/trace_decode_r{rank}_c{conc}x{ctx}.json")
        for lease in leases:
            engine.cancel(lease)
        while engine.has_work():
            engine.step()
        import arc_observe

        record["experts"] = arc_observe.snapshot(cfg.out_dir, rank, f"c{conc}x{ctx}")  # None when the tap is off
        results.append(record)
        log(rank, f"timeline c{conc}x{ctx}: {json.dumps({k: record[k] for k in ('decode_overlap', 'decode_sync')})}")
        with open(f"{cfg.out_dir}/timeline_rank{rank}.json", "w") as f:
            json.dump(results, f, indent=1)
    return {"configs": results}


def keep_cuda_graphs():
    """Make every torch.cuda.CUDAGraph keep its cudaGraph_t so its nodes can be counted after capture."""
    import torch

    original = torch.cuda.CUDAGraph

    class KeptGraph(original):
        def __new__(cls, keep_graph=False):
            return super().__new__(cls, keep_graph=True)

        def __init__(self, keep_graph=False):
            super().__init__(keep_graph=True)

    torch.cuda.CUDAGraph = KeptGraph


def graph_node_census(runner) -> dict:
    """Node counts by type for every captured decode/prefill graph of the runner."""
    from cuda.bindings import runtime as rt

    names = {}
    for attr in dir(rt.cudaGraphNodeType):
        if attr.startswith("cudaGraphNodeType"):
            names[int(getattr(rt.cudaGraphNodeType, attr))] = attr.removeprefix("cudaGraphNodeType")
    out = {}
    executor = getattr(runner, "_cuda_graph_executor", None)
    for mode, cache in (getattr(executor, "_caches", {}) or {}).items():
        for shape, entry in cache._entries.items():
            if entry.graph is None:
                continue
            try:
                handle = entry.graph.raw_cuda_graph()
                err, _, count = rt.cudaGraphGetNodes(handle, 0)
                err, nodes, count = rt.cudaGraphGetNodes(handle, count)
                kinds = {}
                for node in nodes[:count]:
                    _, kind = rt.cudaGraphNodeGetType(node)
                    label = names.get(int(kind), str(int(kind)))
                    kinds[label] = kinds.get(label, 0) + 1
                out[f"{mode}:{shape}"] = {"nodes": int(count), **kinds}
                try:  # programmatic (PDL) edges: edge data type 1 (programmatic) / 2 (launch completion)
                    res = rt.cudaGraphGetEdges_v2(handle, 0)
                    n_edges = int(res[-1])
                    res = rt.cudaGraphGetEdges_v2(handle, n_edges)
                    data = res[3]
                    out[f"{mode}:{shape}"]["edges"] = n_edges
                    out[f"{mode}:{shape}"]["pdl_edges"] = sum(1 for d in data[:n_edges] if int(d.type) != 0)
                except Exception as error:  # noqa: BLE001
                    out[f"{mode}:{shape}"]["edges_error"] = f"{type(error).__name__}: {error}"[:200]
            except Exception as error:  # noqa: BLE001
                out[f"{mode}:{shape}"] = {"error": f"{type(error).__name__}: {error}"[:300]}
    return out


def profile_prefill(engine, n: int = 2565) -> dict:
    """Eager prefill (one request, n tokens, 1 output token) under torch.profiler: CUDA kernel census."""
    import numpy as np
    import torch

    from resin import SamplingParams

    prompt = np.random.default_rng(1).integers(100, 120000, n).tolist()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        lease = engine.submit(prompt, sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0))
        _drain(engine)
        lease.take_result()
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    by_name = {}
    for e in kernels:
        rec = by_name.setdefault(e.name[:90], [0, 0.0])
        rec[0] += 1
        rec[1] += e.device_time_total / 1e3 if hasattr(e, "device_time_total") else 0.0
    top = sorted(by_name.items(), key=lambda kv: -kv[1][1])[:25]
    syncs = [e for e in prof.events() if "Synchronize" in e.name or e.name in ("cudaStreamSynchronize",
                                                                               "cudaDeviceSynchronize")]
    return {"tokens": n, "cuda_kernels": len(kernels), "distinct": len(by_name),
            "host_syncs": len(syncs), "top_by_ms": [[k, v[0], round(v[1], 2)] for k, v in top]}


def run_smoke(cfg: RunConfig, engine, recipe, rank: int):
    """Synthetic requests (multi-chunk prompt, greedy decode) for truncated-model integration tests."""
    import numpy as np

    from resin import SamplingParams

    rng = np.random.default_rng(0)
    out = []
    for n in (37, cfg.chunk + 517, 3 * cfg.chunk + 11)[: cfg.smoke_prompts]:
        prompt = rng.integers(100, 120000, n).tolist()
        t0 = time.time()
        lease = engine.submit(prompt, sampling_params=SamplingParams(
            max_output_tokens=24, temperature=0.0, logprobs=True, top_logprobs=2, prompt_logprobs=True,
            prompt_top_logprobs=1, stop_token_ids=[]))
        lps = []
        while engine.has_work():
            for event in engine.step():
                if event.request_id == lease.request_id and event.logprobs is not None:
                    lps.append(event.logprobs.logprob)
        ids = lease.take_result()
        prompt_lp = [s.logprob for s in (lease.prompt_logprobs or []) if s is not None]
        out.append({"n_prompt": n, "ids": list(ids), "logprobs": lps, "prompt_lp_mean": float(np.mean(prompt_lp)),
                    "prompt_lp_finite": bool(np.isfinite(prompt_lp).all()), "s": round(time.time() - t0, 2)})
        log(rank, f"smoke {n} tok -> {len(ids)} ids in {out[-1]['s']}s, prompt lp mean {out[-1]['prompt_lp_mean']}")
    return out


# ------------------------------------------------------------------------------------------------ decode bench (lane M)


def _timeline_stats(rows, phase_bounds_us=None, top=60):
    """rows: [(start_us, end_us, name)] of one graph replay. Gaps = span - union(busy)."""
    rows = sorted(rows)
    if not rows:
        return {}
    t0 = rows[0][0]
    span = max(r[1] for r in rows) - t0
    busy, gaps, cur_s, cur_e = 0.0, [], rows[0][0], rows[0][1]
    for s, e, _ in rows[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append((cur_e, s - cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    by_name = {}
    for s, e, name in rows:
        rec = by_name.setdefault(name[:110], [0, 0.0])
        rec[0] += 1
        rec[1] += e - s
    kinds = {"kernel": 0, "memcpy": 0, "memset": 0}
    for _, _, name in rows:
        low = name.lower()
        kinds["memcpy" if low.startswith("memcpy") else "memset" if low.startswith("memset") else "kernel"] += 1
    small = [g for _, g in gaps if g < 100.0]  # >100 us stalls are CUPTI start-up artifacts (absent unprofiled)
    durations = sorted(e - s for s, e, _ in rows)
    out = {"events": len(rows), **kinds, "span_us": round(span, 1), "busy_us": round(busy, 1),
           "gap_us": round(span - busy, 1), "n_gaps": len(gaps), "gap_us_lt100": round(sum(small), 1),
           "dur_p50_us": round(durations[len(durations) // 2], 2),
           "n_lt5us": sum(1 for d in durations if d < 5.0), "sum_lt5us": round(sum(d for d in durations if d < 5.0), 1),
           "sum_dur_us": round(sum(e - s for s, e, _ in rows), 1),
           "gap_p50_us": round(sorted(g for _, g in gaps)[len(gaps) // 2], 2) if gaps else 0.0,
           "top_by_time": [[k, v[0], round(v[1], 1)] for k, v in sorted(by_name.items(), key=lambda kv: -kv[1][1])[:top]],
           "top_by_count": [[k, v[0], round(v[1], 1)] for k, v in sorted(by_name.items(), key=lambda kv: -kv[1][0])[:top]]}
    if phase_bounds_us:
        phases = {}
        for name, (lo, hi) in phase_bounds_us.items():
            inside = [r for r in rows if lo <= r[0] - t0 < hi]
            gap = sum(g for (at, g) in gaps if lo <= at - t0 < hi)
            phases[name] = {"events": len(inside), "sum_dur_us": round(sum(e - s for s, e, _ in inside), 1),
                            "gap_us": round(gap, 1)}
        out["phases"] = phases
    return out


def run_decode_bench(cfg: RunConfig, runner, engine, rank: int) -> dict:
    """Decode one request per driver through the engine (wall-clock step times), then replay the batch-1 decode
    graph directly: device time per replay, DSpark phase split, kernel timeline (count, busy, launch gaps)."""
    import numpy as np
    import torch

    from resin import SamplingParams

    out = {"rank": rank}
    rng = np.random.default_rng(1234 + rank)
    prompt = rng.integers(100, 120000, cfg.bench_prompt).tolist()
    lease = engine.submit(prompt, sampling_params=SamplingParams(
        max_output_tokens=cfg.bench_tokens, temperature=0.0, stop_token_ids=[]))
    steps, t_first = [], None
    t_start = time.perf_counter()
    while engine.has_work():
        t = time.perf_counter()
        events = engine.step()
        dt = time.perf_counter() - t
        steps.append((dt, len(events)))
        if t_first is None and events:
            t_first = time.perf_counter()
    t_end = time.perf_counter()
    ids = lease.take_result()
    decode_steps = [dt for dt, _ in steps[-max(1, len(steps) // 2):]]  # steady-state tail
    out["engine"] = {
        "generated": len(ids), "steps": len(steps), "wall_s": round(t_end - t_start, 3),
        "decode_wall_s": round(t_end - (t_first or t_start), 3),
        "tok_per_s": round((len(ids) - 1) / max(1e-9, t_end - (t_first or t_start)), 1),
        "step_ms_p50_tail": round(1e3 * float(np.median(decode_steps)), 3),
        "step_ms_mean_tail": round(1e3 * float(np.mean(decode_steps)), 3),
        "speculative": getattr(runner, "speculative_stats", None),
    }
    cache = runner._cuda_graph_executor.mode("decode")
    shape = min(s for s in cache.shapes if s[0] >= 1)
    entry = cache._entries[shape]
    graph = entry.graph
    out["shape"] = list(shape)
    torch.cuda.synchronize()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(cfg.bench_replays):
        graph.replay()
    end.record()
    end.synchronize()
    out["replay_ms"] = round(start.elapsed_time(end) / cfg.bench_replays, 4)
    phase_events = getattr(runner, "_dspark_phase_events", {}).get(shape)
    phase_samples = []
    if phase_events is not None:
        for _ in range(10):
            graph.replay()
            torch.cuda.synchronize()
            a, b, c, d = phase_events
            phase_samples.append((a.elapsed_time(b), b.elapsed_time(c), c.elapsed_time(d), a.elapsed_time(d)))
        med = np.median(np.array(phase_samples), axis=0)
        out["phases_ms"] = {"draft": round(float(med[0]), 4), "verify": round(float(med[1]), 4),
                            "commit_sampling": round(float(med[2]), 4), "total": round(float(med[3]), 4)}
    profiles = []
    activities = [torch.profiler.ProfilerActivity.CUDA]
    for i in range(cfg.bench_profiles):
        with torch.profiler.profile(activities=activities) as prof:
            graph.replay()
            torch.cuda.synchronize()
        rows = [(e.time_range.start, e.time_range.end, e.name) for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA]
        bounds = None
        if phase_events is not None:
            a, b, c, d = phase_events
            d0, d1, d2 = (a.elapsed_time(b) * 1e3, a.elapsed_time(c) * 1e3, a.elapsed_time(d) * 1e3)
            bounds = {"draft": (-1e9, d0), "verify": (d0, d1), "commit_sampling": (d1, 1e12)}
        stats = _timeline_stats(rows, bounds, top=60 if i == 0 else 0)
        profiles.append(stats)
        if i == 0:
            try:
                prof.export_chrome_trace(f"{cfg.out_dir}/decode_trace_rank{rank}.json")
            except Exception as error:  # noqa: BLE001
                out["trace_error"] = repr(error)[:200]
    out["timeline"] = profiles[0] if profiles else None
    out["timeline_repeats"] = [{k: p.get(k) for k in ("events", "kernel", "span_us", "busy_us", "gap_us", "n_gaps")}
                               for p in profiles[1:]]
    try:
        from resin_models_cuda.deepseek_v41 import lane_m as M
        out["lane_m_flags"] = M.flags()
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------ rank main


def rank_main(rank: int, port: int, cfg_json: str) -> None:
    import torch
    import torch.distributed as dist

    from resin import Parallelism, SchedulerConfig
    from resin.backend.distributed import DistributedEngine, DistributedWorker
    from resin.backend.topology import ParallelGroups
    from resin.recipe import get_native_recipe

    cfg = RunConfig(**json.loads(cfg_json))
    os.makedirs(cfg.out_dir, exist_ok=True)
    status = {"rank": rank, "t0": time.time()}

    def save_status(**kw):
        status.update(kw)
        with open(f"{cfg.out_dir}/rank{rank}_status.json", "w") as f:
            json.dump(status, f, default=str)

    try:
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        if cfg.inference_overrides:
            os.environ["RESIN_V41_INFERENCE_OVERRIDES"] = json.dumps(cfg.inference_overrides)
        topology = Parallelism(world_size=cfg.world_size, attn_dp=cfg.attn_dp, attn_tp=1, ep=cfg.ep)
        groups = None
        if cfg.world_size > 1:
            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                                    world_size=cfg.world_size, device_id=torch.device("cuda", rank),
                                    timeout=timedelta(minutes=60))
            # Scoring runs (fidelity) can spend minutes on one 114k-token row while the other drivers wait in a
            # control-plane vote: give them an hour instead of Resin's 10-minute default.
            groups = ParallelGroups.create(topology, timeout=timedelta(minutes=60 if cfg.fidelity else 10))
        if cfg.count_graph_nodes:
            keep_cuda_graphs()
        t = time.time()
        runner = make_runner(cfg, f"cuda:{rank}", groups)
        free, total = torch.cuda.mem_get_info(rank)
        save_status(load_s=round(time.time() - t, 1), weight_load=getattr(runner, "weight_load", None),
                    cache_plan=str(getattr(runner, "cache_capacity_plan", None)),
                    mem_after_load_gb={"free": free / 1e9, "total": total / 1e9})
        log(rank, f"runner ready in {time.time() - t:.0f}s; cache {runner.cache_capacity_plan}")
        import arc_observe

        if arc_observe.enabled():  # non-scored runs only: lane D's step tap + our expert counter, before capture
            save_status(observe=arc_observe.attach(
                runner, rank, f"http://127.0.0.1:{cfg.http_port}/metrics" if cfg.serve_http and rank == 0 else None,
                {"engine_template": "resin @157eb81 + lane A Hopper stand-ins", "attention_dp": cfg.attn_dp,
                 "expert_parallel": cfg.ep, "draft_tokens": cfg.draft, "synthetic_al": cfg.synthetic_al,
                 "context_length": cfg.context, "prefill_chunk_size": cfg.chunk, "max_running_requests": cfg.max_batch,
                 "swa_replay_mode": cfg.swa_replay_mode, "rank": rank, "load_s": round(time.time() - t, 1)}),
                observe_steps=arc_observe.attach_step_log(runner, cfg.out_dir, rank))
        t = time.time()
        runner.capture_cuda_graphs()
        save_status(capture_s=round(time.time() - t, 1))
        if arc_observe.enabled():
            arc_observe.start(cfg.out_dir, rank)  # observer threads only after capture (global capture mode)
        log(rank, f"graphs captured in {time.time() - t:.0f}s")
        if cfg.count_graph_nodes:
            save_status(graph_nodes=graph_node_census(runner))
        if groups is None:
            from resin import Engine
            worker, engine_cls = runner, Engine
        else:
            worker = DistributedWorker(runner, groups)
            if not groups.is_driver:
                worker.serve()
                os._exit(0)
            engine_cls = DistributedEngine
        recipe = get_native_recipe("deepseek_v41", _tokenizer(cfg))
        options = dict(max_running_requests=cfg.max_batch, context_length=cfg.context, prefix_cache=True,
                       enable_overlap=True, max_top_logprobs=max(64, int((cfg.fidelity or {}).get("k", 0))),
                       scheduler_config=SchedulerConfig(
                           max_batch_tokens=min(cfg.max_batch_tokens or runner.runner_config.max_batch_tokens,
                                                runner.runner_config.max_batch_tokens),
                           prefill_chunk_size=cfg.chunk))
        if cfg.checkpoint_interval:
            options["prefix_cache_checkpoint_interval"] = cfg.checkpoint_interval
        if cfg.host_cache_gb > 0:
            from resin import MemoryCacheStorage

            t = time.time()
            from arc_host_tier_check import ChecksumStorage

            # Disarmed (pass-through) except during host_cache_control.
            tier = ChecksumStorage(MemoryCacheStorage(max_bytes=int(cfg.host_cache_gb * 2**30)))
            options["prefix_cache_storage"] = tier
            options["prefix_cache_storage_policy"] = cfg.host_cache_policy
            save_status(host_cache={"gb": cfg.host_cache_gb, "policy": cfg.host_cache_policy,
                                    "pin_s": round(time.time() - t, 1)})
        engine = engine_cls(worker, **options)
        # ADP = world size: every rank drives its own attention replica.
        driver, drivers = (rank, cfg.attn_dp) if groups is not None else (0, 1)
        if cfg.smoke_prompts:
            save_status(smoke=run_smoke(cfg, engine, recipe, rank))
        if cfg.bench_tokens:
            save_status(bench=run_decode_bench(cfg, runner, engine, rank))
        if cfg.profile_prefill:
            save_status(prefill_profile=profile_prefill(engine))
        elif cfg.oracle:
            t = time.time()
            run_parity(cfg, engine, recipe, driver, drivers, rank)
            save_status(parity_s=round(time.time() - t, 1),
                        speculative_after_parity=getattr(runner, "speculative_stats", None))
        if cfg.fidelity:
            t = time.time()
            save_status(fidelity=run_fidelity(cfg, engine, driver, drivers, rank),
                        fidelity_s=round(time.time() - t, 1), experts_fidelity=arc_observe.snapshot(
                            cfg.out_dir, rank, "fidelity"))
        if cfg.timeline:
            save_status(timeline=run_timeline(cfg, runner, worker if groups is not None else None, engine, rank,
                                              drivers), experts_timeline=arc_observe.snapshot(cfg.out_dir, rank,
                                                                                              "timeline"))
        if cfg.host_cache_gb > 0:
            save_status(host_cache_control=host_cache_control(cfg, engine, rank, tier, driver, drivers))
        if cfg.synthetic_al is not None and not cfg.timeline:
            save_status(synthetic_al_check=check_synthetic_al(cfg, runner, engine, rank))
        save_status(ready_for_http=time.time())
        if cfg.serve_http:
            from arc_v41_proxy import RawTokenRecipe
            from resin.server import HttpServer

            log(rank, f"serving HTTP (agentx mode: {cfg.agentx}, synthetic AL: {cfg.synthetic_al})")
            HttpServer(engine, recipe=RawTokenRecipe(recipe, _tokenizer(cfg), ignore_eos=cfg.agentx),
                       model=MODEL_NAME, enable_anthropic=False, enable_demo=False).serve(
                host="127.0.0.1", port=cfg.http_port)
        else:
            engine.close()
        save_status(done=True)
    except BaseException as error:  # noqa: BLE001
        save_status(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        log(rank, traceback.format_exc())
        raise
    finally:
        if cfg.world_size > 1:
            os._exit(0)


def config_json(**kwargs) -> str:
    return json.dumps(asdict(RunConfig(**kwargs)))
