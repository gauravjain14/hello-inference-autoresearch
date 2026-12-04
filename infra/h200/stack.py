"""The named settings of branch stack-1203: every built speed-up, each with its own switch, all on in one setting.

    python -m infra.h200.launch agentx --setting stack-1203 [--off k3_native,decode_turns] ...

A setting is a base (the launch candidate's flags at 29e7fa5) plus features. `resolve` turns a setting into the
environment of every rank and the keyword arguments of resin_app.agentx / full. `--off` leaves named features out.
Exactness across batch shapes is not required here (owner, 2026-12-03 00:28): the quality gate is benchmark scores.
"""
from __future__ import annotations

# The launch candidate (29e7fa5, "LC-safe"): the flags of every all-off run.
BASE = {
    "env": {"ARC_HOPPER_MOE": "vllm", "ARC_HOPPER_MOE_DETERMINISTIC": "1", "ARC_HOPPER_INDEXER": "vllm"},
    "kwargs": {"swa_replay": "off", "mixed_steps": False},
    "sched": {"prefill_budget_while_decoding": None},
}

FEATURES: dict[str, dict] = {
    # Lane C: one engine over the four GPUs; every prefill chunk's rows are split over them.
    "cp4": {"kwargs": {"attn_dp": 1, "cp": 4, "cp_partition": "rows", "cp_min_rows_per_rank": 128}},
    # 4,096-token prefill chunks: a prefill step costs about 130 ms of launches whatever it carries. Not 8,192: a saved cache
    # entry keeps the window data of a whole chunk (about 221 MB at 4,096, 428 MB at 8,192), and at 8,192 with frequent
    # saved points 88 entries filled the 37 GB pool (run 20261203-013905: 3,058 evictions, 43% of input from cache).
    "chunk4096": {"kwargs": {"chunk": 4096}},
    # Bounded sliding-window replay: layers 21-39 run on a prompt's last 140 tokens only (as vLLM does with 128).
    "replay": {"kwargs": {"swa_replay": "compact", "swa_replay_tokens": 140}},
    # Lane Q: 4 DECODE steps after each PREFILL step while both exist; a replica with prompts waiting still decodes.
    "decode_turns": {"kwargs": {"decode_turns": [4, 1]}},
    # Prompt tokens per step while anything decodes (two 2,048-token chunks), so a burst cannot stall decode for long.
    "prefill_budget": {"sched": {"prefill_budget_while_decoding": 4096}},
    # Lane Q router: a prompt that equals or extends one still in prefill waits for it and reads the cache.
    "shared_prefill_wait": {"env": {"ARC_ROUTER_WAIT_SHARED_PREFILL": "1"}},
    # A saved point every 131,072 prompt tokens, so a second copy of a very long prompt reuses most of it. Each one costs a
    # whole chunk of window data (above), so they must stay rare.
    "checkpoints": {"kwargs": {"checkpoint_interval": 131072}},
    # Lane Q router: sessions keyed by X-Correlation-ID, new ones placed by shared prefix (only matter with several
    # attention replicas; one under cp4).
    "session_key": {"env": {"ARC_ROUTER_SESSION_KEY": "correlation_id"}},
    "placement": {"env": {"ARC_ROUTER_PLACEMENT": "prefix_aware"}},
    # Lane K3: our block-32 FP8 projections (activation cast fused; BF16 copies and cuBLASLt above 64 rows).
    "k3_native": {"env": {"ARC_HOPPER_FP8_GEMM": "native"}},
    # Lane KF: one launch fewer per MoE layer in decode (routed + shared rows added inside the next HC kernel), and the
    # HC kernel writes the next projection's FP8 cast (only used by TileLang projections, so idle with k3_native).
    "kf_moe_epilogue": {"env": {"RESIN_KF_MOE_EPILOGUE": "1"}},
    "kf_hc_quant": {"env": {"RESIN_KF_HC_QUANT": "1"}},
    # stack-1203: prompt rows use the fused HC kernels (was torch: 53 of 253 ms per 2,048-token chunk under ADP4), and
    # their router logits come from one BF16 GEMM (was 5 ms per chunk of element-wise FP32).
    "prefill_hc": {"env": {"RESIN_STACK_PREFILL_HC": "1"}},
    "prefill_router_gemm": {"env": {"RESIN_STACK_PREFILL_ROUTER_GEMM": "1"}},
    # stack-1203: a prompt chunk without replay rows skips layers 21-39 (they ran on one placeholder row nothing reads);
    # needs one attention replica, so it only acts under cp4.
    "skip_placeholder": {"env": {"RESIN_STACK_SKIP_PLACEHOLDER": "1"}},
    # stack-1203-b: a prompt's last tokens are read in the same step as the chunk before them (a step of their own cost about
    # 130 ms per request); the saved point just before the prompt end is then not kept.
    "no_tail_split": {"env": {"RESIN_STACK_NO_TAIL_SPLIT": "1"}},
    # stack-1203-b: earlier messages of a conversation are not tokenized again (about 1.1 ms per 1,000 prompt tokens).
    "token_memo": {"env": {"RESIN_STACK_TOKEN_MEMO": "1"}},
    # stack-1203-b: decode rows add their expert partials with one all-reduce (needs one CP replica).
    "cp_moe_reduce": {"env": {"RESIN_STACK_CP_MOE_REDUCE": "1"}},
    # stack-1203-b: a conversation's older turns are evicted before other conversations' entries (240 entries for about 40
    # sessions filled the pool; 4.0 of 11.4 M prompt tokens were read again, run 20261203-022108).
    "turn_eviction": {"env": {"RESIN_STACK_TURN_EVICTION": "1"}},
    # stack-1203-b: a prefill step's budget goes to the prompts with the fewest tokens left (short ones waited 7 s at p90
    # behind long ones).
    "short_first": {"env": {"RESIN_STACK_SHORT_FIRST": "1"}},
    # stack-1203-c: DECODE steps keep being prepared ahead while prompts wait (decode_turns.py; run 20261203-071724).
    "turn_overlap": {"env": {"RESIN_STACK_TURN_OVERLAP": "1"}},
    # Lane KI: CED consumer layers score only their candidate blocks.
    "ki_candidates": {"env": {"ARC_INDEXER_CANDIDATE_SCORING": "1"}},
    # Lane KM: Humming's stream-K MoE kernels (6-20% faster, not batch invariant), and, in eager calls, the tuning entry
    # of the local row count.
    "moe_stream_k": {"env": {"ARC_HOPPER_MOE_DETERMINISTIC": "0"}},
    "moe_tile_rows": {"env": {"ARC_MOE_TILE_ROWS": "routed"}},
}

# Features that stop graph capture: the engine compares each captured graph's output with the same step run eagerly, and
# these run other MoE kernels in the two cases (layout bench 2026-12-03, ap-YbQNN8FCPAdqLZjuSCks19: 19 of 44 tokens).
CAPTURE_CONFLICT = ("moe_stream_k", "moe_tile_rows")
# ki_candidates: an illegal memory access (CUDA 700) in candidate_index.decode_select while the decode graphs are captured
# at a 1M context (lane_a-agentx-20261203-012641).
CRASHES = ("ki_candidates",)

# In stack-1203-c only: the settings measured before it stay as they were.
ROUND4 = ("turn_overlap",)

ROUND3 = ("no_tail_split", "token_memo", "cp_moe_reduce", "turn_eviction", "short_first")

SETTINGS: dict[str, tuple[str, ...]] = {
    "base": (),
    "base-replay": ("replay",),
    "stack-1203": tuple(f for f in FEATURES if f not in CAPTURE_CONFLICT + CRASHES + ROUND4 + ROUND3),
    "stack-1203-b": tuple(f for f in FEATURES if f not in CAPTURE_CONFLICT + CRASHES + ROUND4),
    "stack-1203-c": tuple(f for f in FEATURES if f not in CAPTURE_CONFLICT + CRASHES),
}

# Built but left out of every setting, and why (reported with each run).
LEFT_OUT = {
    "draft_by_batch (lane D)": "AgentX forces 3.51 accepted tokens per step whatever the draft width, so a narrower "
                               "verify would count tokens the model did not earn",
    "mixed steps and size policy (lc/v2-size-policy)": "needs one GPU per attention replica; cp4 has four",
    "borrowed prefill (lanes C and E)": "design and helper choice only; the engine part is not written",
    "MoE tuning table (lane KM)": "no table has been measured",
    "candidate scoring (lane KI)": "crashes decode graph capture at a 1M context (CUDA error 700)",
    "stream-K and routed-rows MoE (lane KM)": "the capture check fails: graphs and eager steps run different kernels",
}


def resolve(setting: str, off: tuple[str, ...] = (), on: tuple[str, ...] = ()) -> dict:
    """{"features", "env", "kwargs", "sched"} of `setting` without `off` and with `on`."""
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {sorted(SETTINGS)}, not {setting!r}")
    unknown = {*off, *on} - set(FEATURES)
    if unknown:
        raise ValueError(f"unknown features {sorted(unknown)}")
    features = [f for f in FEATURES if (f in SETTINGS[setting] or f in on) and f not in off]
    out = {"features": features, "env": dict(BASE["env"]), "kwargs": dict(BASE["kwargs"]), "sched": dict(BASE["sched"])}
    for name in features:
        for part in ("env", "kwargs", "sched"):
            out[part].update(FEATURES[name].get(part, {}))
    return out


# Layouts by name, for launch --layout (they replace the setting's cp4).
LAYOUTS = {
    "cp4": {"attn_dp": 1, "cp": 4, "cp_partition": "rows", "cp_min_rows_per_rank": 128},
    "dp2cp2": {"attn_dp": 2, "cp": 2, "cp_partition": "rows", "cp_min_rows_per_rank": 128},
    "adp4": {"attn_dp": 4, "cp": 1, "cp_partition": "attention", "cp_min_rows_per_rank": 256},
}


def layout_phases() -> list[dict]:
    """The GPU layouts the Hopper engine can run on 4 GPUs, for resin_app.layout_bench. Replay is on in every one;
    "lc" phases run the launch candidate's kernels, "all" phases every built kernel."""
    lc = resolve("base-replay")
    full = resolve("stack-1203")
    dp4 = {"attn_dp": 4, "cp": 1}
    cp4 = {"attn_dp": 1, "cp": 4, "cp_partition": "rows", "cp_min_rows_per_rank": 128}
    dp2cp2 = {"attn_dp": 2, "cp": 2, "cp_partition": "rows", "cp_min_rows_per_rank": 128}
    return [
        {"name": "adp4-lc", "env": lc["env"], "cfg": dp4},
        {"name": "cp4-lc", "env": lc["env"], "cfg": cp4},
        {"name": "cp4-all-chunk8192", "env": full["env"], "cfg": {**cp4, "chunk": 8192}},
        {"name": "dp2cp2-all-chunk4096", "env": full["env"], "cfg": {**dp2cp2, "chunk": 4096}},
    ]


def smoke_variants() -> list[dict]:
    """Switch combinations for resin_app.stack_smoke (1 GPU, truncated model)."""
    base = resolve("base-replay")["env"]

    def on(*names):
        return {**base, **{k: v for name in names for k, v in FEATURES[name].get("env", {}).items()}}

    return [
        {"name": "lc", "env": base},
        {"name": "all", "env": resolve("stack-1203")["env"]},
        {"name": "prefill", "env": on("prefill_hc", "prefill_router_gemm")},
        {"name": "k3", "env": on("k3_native")},
        {"name": "kf-ki", "env": on("kf_moe_epilogue", "kf_hc_quant", "ki_candidates")},
    ]
