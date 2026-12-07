"""Autonomous ForgeMegakernel Driver & Reusable Optimization Playbook Engine for Arc Neon.

Encodes the exact optimization methodology (v0 -> v0.5 -> v1 -> v2 -> v3 -> v4) and every
kernel discovery/synthesis playbook proven on DeepSeek-V4.1-Flash into an executable,
hardware-agnostic autonomous loop supporting pluggable coding-agent backends (`agy`, `codex`, `claude`).

Does NOT rewrite already-optimized kernels from scratch: instead, it catalogs every proven
playbook as a reusable template for new bottlenecks, new models, and new hardware backends,
and spawns headless coding agents ONLY for open gaps remaining between CUPTI measurements
and the v0.5 Speed-of-Light roofline.

CLI:
    python3 -m arc.autonomous_forge plan --setting neon-tp4-v5 [--hw H200]
    python3 -m arc.autonomous_forge brief --proposal forge_m2_zero_dequant_fp8_b16
    python3 -m arc.autonomous_forge run --proposal forge_m2_zero_dequant_fp8_b16 --backend codex [--dry-run]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from arc import forge_megakernel, midstate_oracle, roofline, rule_engine, verification_ladder

ROOT = Path(__file__).resolve().parents[1]
FORGE_RUNS_DIR = ROOT / "runs" / "forge-cycles"
FORGE_LOOPS_DIR = ROOT / "runs" / "forge-loops"
KERNEL_FACTORY_PATH = ROOT / "state" / "kernel_factory.json"

# Pluggable headless coding agent backends (detected automatically on host; never locked to one vendor)
AGENT_BACKENDS: dict[str, dict[str, Any]] = {
    "agy": {
        "candidates": [os.environ.get("ARC_AGY", ""), "/home/gaurav/.local/bin/agy", shutil.which("agy") or ""],
        "build_cmd": lambda bin_path, prompt, cwd: [
            bin_path, "--dangerously-skip-permissions", "--effort", "high", f"--print={prompt}"
        ],
    },
    "codex": {
        "candidates": [
            os.environ.get("ARC_CODEX", ""),
            "/home/gaurav/.nvm/versions/node/v22.14.0/bin/codex",
            shutil.which("codex") or "",
        ],
        "build_cmd": lambda bin_path, prompt, cwd: [
            bin_path, "exec", "--sandbox", "workspace-write",
            *(["-m", os.environ["ARC_CODEX_MODEL"]] if os.environ.get("ARC_CODEX_MODEL") else ["-m", "gpt-5.5"]),
            "--cd", str(cwd), prompt,
        ],
    },
    "claude": {
        "candidates": [os.environ.get("ARC_CLAUDE", ""), "/home/gaurav/.local/bin/claude", shutil.which("claude") or ""],
        "build_cmd": lambda bin_path, prompt, cwd: [
            bin_path, "-p", prompt, "--dangerously-skip-permissions", "--max-turns", "64", "--output-format", "text"
        ],
    },
}

def _live_playbooks() -> list[dict[str, Any]]:
    try:
        from arc import meta_learner
        return list(meta_learner.load_playbooks().get("playbooks") or OPTIMIZATION_PLAYBOOKS)
    except Exception:  # noqa: BLE001
        return list(OPTIMIZATION_PLAYBOOKS)


# Reusable Optimization Playbooks: exact methodology used to obtain our proven optimized kernels,
# stored as generalizable patterns so Arc can apply them to any new model / GPU without starting from scratch.
OPTIMIZATION_PLAYBOOKS: list[dict[str, Any]] = [
    {
        "id": "pb_topology_v05_tp_ep",
        "stage": "v0.5",
        "pattern": "Replace CP/DP with TP+EP on intra-node NVLink when MoE all-to-all > 20% of prefill or dense weights dominate b=1.",
        "trigger": "prefill_a2a_share > 0.20 or b1_dense_share > 0.30",
        "method": "Run roofline.plan_parallelism(); shard attention heads & dense matrices across NVLink TP ranks with 1 shared KV pool at max safe VRAM % (gmu=0.93).",
        "proven_result": "DeepSeek-V4.1-Flash 4x H200: dense 1.77x, attn 1.84x, prefill A2A 67.5 -> 0 ms, evictions 133 -> 59.",
    },
    {
        "id": "pb_ordered_streamk_epilogue",
        "stage": "v2",
        "pattern": "Unlock fast stream-K GEMM/MoE tiles while preserving 0-ULP CUDA graph capture determinism.",
        "trigger": "kernel uses batch_invariant=True fallback OR unordered stream-K fails graph replay check",
        "method": "Disable batch_invariant tile restriction and enforce deterministic slice-ordered epilogue reduction + deterministic tl.sort routing; gate via Tier-1 0-ULP graph replay oracle.",
        "proven_result": "DeepSeek FP4 MoE b=16: 7.01 -> 5.42 ms (1.29x); 0.0 max diff eager & graph replay.",
    },
    {
        "id": "pb_zero_dequant_shape_adaptive_fp8",
        "stage": "v2",
        "pattern": "Eliminate per-step BF16 weight dequantization & fake-quant fallbacks via M-adaptive & NK-gated dispatch.",
        "trigger": "_dequant_weight_kernel or _fake_quant_kernel > 0.4 ms/step in CUPTI",
        "method": "Sweep (block32, cast-once fp8_many_rows, ordered Humming, persistent DeepGEMM fp8_gemm_nt) per (M, N, K) in Tier-1 oracle; never force one backend across all M.",
        "proven_result": "Eliminates 1.74 ms (462 launches) dequant fallback at b=16 while keeping 8.2 us _block32 at b=1.",
    },
    {
        "id": "pb_single_launch_boundary_megakernel",
        "stage": "v2/v3",
        "pattern": "Fuse sequential memory-bound inter-sublayer ops (AllReduce -> HC_A -> Sinkhorn -> HC_B -> RMSNorm -> FP8 Quant) into 1 CTA/row megakernel.",
        "trigger": "consecutive elementwise/norm/HC/AR kernels exceed 1.5 ms or 150 launches/step",
        "method": "Assign 1 CTA per row (grid=(R,)) for R>=32 so partials, Sinkhorn, and RMSNorm stay in registers/L1 with zero intermediate HBM buffers; add PDL & symmetric-memory NVLink prologue.",
        "proven_result": "Targets 4.31 ms across 247 launches at b=16; eliminates pmix/psq/pcsq global buffers and 86-170 launches/step.",
    },
    {
        "id": "pb_epilogue_residual_fusion",
        "stage": "v2",
        "pattern": "Fold shared-expert / residual BF16 adds directly into producer combine kernel while preserving side-stream overlap.",
        "trigger": "standalone elementwise add kernels follow MoE/attention combine across every layer",
        "method": "Pass optional residual tensor + record_stream guard into Triton combine epilogue; verify torch.equal (0 ULP) in Tier-1 oracle.",
        "proven_result": "DeepSeek MoE combine+shared add: 1.102 -> 0.834 ms (-0.268 ms/step, 43 fewer launches, 0 ULP).",
    },
    {
        "id": "pb_tp_shard_replicated_prefill_work",
        "stage": "v2",
        "pattern": "Shard replicated TP prefill work (sparse indexers, long-ctx scoring) across TP ranks and all-gather compact int32 indices.",
        "trigger": "identical full-chunk compute runs redundantly on all TP ranks with small output footprint",
        "method": "Split query rows evenly across TP ranks (padding non-divisible lengths), execute local kernel, all_gather_into_tensor compact indices; verify torch.equal across ranks.",
        "proven_result": "DeepSeek prefill sparse indexer: 3.90x at 131k keys (14.51->3.72 ms/layer), 3.91x at 262k keys (28.78->7.35 ms/layer), -32% p90 TTFT.",
    },
    {
        "id": "pb_sharded_tp_tiered_kv_offload",
        "stage": "v3/v4",
        "pattern": "Rank-local sharded CPU/NVMe host-tier KV offload for multi-rank TP with fenced async DMA & cost-basis governor.",
        "trigger": "sustained kv_slab_use >= 0.90 & evictions > 0 & host_tier OFF (including tp_blocks_host_tier)",
        "method": "Shard host-DRAM KV buffers rank-locally per TP rank (zero cross-rank sync), fence slab reclaim against DMA completion, and require Tier 0.5 Z3 SMT proofs (SlabConservation, NoUseAfterFree, NoWriteDuringDMA, TieredValueIdentity) + 6/6 corruption canaries before GPU/prod rollout.",
        "proven_result": "Targets DeepSeek 4x H200 1,708 evictions (95.05% -> >=97.4% cache hit, -14.5% $/1M tok, $50.8k/yr per 8x node).",
    },
    {
        "id": "pb_verified_gdn_recurrent_checkpointing",
        "stage": "v3/v4",
        "pattern": "Formally verified block-aligned hybrid GatedDeltaNet (GDN) + causal conv1d + KV prefix state checkpointing.",
        "trigger": "hybrid linear-attention/GDN model with prefix cache hit < 5% & prefill GPU share >= 12%",
        "method": "Checkpoint (KV blocks, GDN hidden matrix S_t, causal conv1d ring window, PLE state) atomically on 128-token block boundaries with coupled speculative rollback; enforce Tier 0.5 Z3 SMT GDNRecurrentAlignment + SpecRollbackIdempotence + 0-ULP PyTorch checkpoint/restore & 3/3 corruption canaries.",
        "proven_result": "Targets Qwen4-35B-A3B-FP8 0.0% -> ~46.6% prefix hit (-10.8% $/1M tok, $37.7k/yr per 8x node) with zero state corruption.",
    },
    {
        "id": "pb_local_argmax_tp_drafting",
        "stage": "v3",
        "pattern": "Replace full-vocab NCCL AllGatherV during greedy speculative drafting with local per-rank argmax + scalar reduction.",
        "trigger": "ncclDevKernel_AllGatherV appears in decode CUPTI during speculative draft loop",
        "method": "Compute local (max_logit, token_id) on each TP shard, reduce W scalar pairs instead of full vocab tensor; verify 0 token mismatches.",
        "proven_result": "DeepSeek 5-token Markov draft: 1,961 -> 909 us (2.16x at b=1), 1,927 -> 972 us (1.98x at b=16), 0 mismatches.",
    },
    {
        "id": "pb_sw_pipeline_and_pdl_tuning",
        "stage": "v2/v3",
        "pattern": "Software-pipeline random-gather attention kernels (num_stages>=2, warps matched to H/TP) and enable Hopper PDL across kernel boundaries.",
        "trigger": "attention kernel runs num_stages=1 or over-provisioned warps after TP head sharding",
        "method": "Sweep (num_stages, num_warps, BK, splits) in Tier-1 oracle on H/TP heads; add gdc_wait/gdc_launch_dependents with launch_pdl=True.",
        "proven_result": "Targets 3.61 ms #1 _k1_main kernel at b=16 + eliminates 99 masking launches via valid_rows + PDL.",
    },
    {
        "id": "pb_tp_shard_replicated_decode_indexer",
        "stage": "v2/v3",
        "pattern": "Shard replicated decode sparse indexer sequences evenly across TP ranks inside CUDA graphs and all-gather compact int32 top-k indices.",
        "trigger": "decode paged_mqa_logits + topk > 1.0 ms/step on TP > 1 with replicated indexer heads",
        "method": "Slice sequences [rank*B/TP:(rank+1)*B/TP], compute local DeepGEMM schedule + topk (and local CED candidate plan bound to identity), all_gather_into_tensor [rows, topk] int32.",
        "proven_result": "0-ULP bit-exact and CUDA-graph safe on TP4 (b=4..16); slashes 2.07 ms b=16 decode indexer ~3.5x.",
    },
]


def detect_backends() -> dict[str, str | None]:
    """Return available headless agent executables on this machine."""
    out: dict[str, str | None] = {}
    for name, spec in AGENT_BACKENDS.items():
        found = None
        for c in spec["candidates"]:
            if c and Path(c).is_file():
                found = str(Path(c))
                break
        out[name] = found
    return out


def build_coding_brief(proposal: dict[str, Any], *, hw_name: str = "H200") -> str:
    """Generate an evidence-driven, non-prescriptive ForgeMegakernel brief with CUPTI anomaly evidence,
    Roofline floor, falsified Tier-1 Oracle dead-ends, active rules & Oracle verification contract."""
    sol = roofline.deepseek_version_ladder(hw_name)
    rules = [r for r in (rule_engine.load_rules().get("rules") or []) if r.get("status") == "active"]
    rules_txt = "\n".join(f"- [{r['rule_id']} v{r['version']}]: {r['description']}" for r in rules)
    dead_ends = proposal.get("falsified_dead_ends") or []
    dead_txt = (
        "\n".join(f"- DO NOT REPEAT: {d}" for d in dead_ends)
        if dead_ends
        else "- None recorded for this op family yet."
    )
    wins = proposal.get("confirmed_oracle_wins") or []
    wins_txt = (
        "\n".join(f"- PROVEN WIN: {w}" for w in wins)
        if wins
        else "- None recorded for this op family yet."
    )
    ev = proposal.get("evidence") or {}
    ev_txt = json.dumps(ev, indent=2)[:1800] if ev else "{}"
    return f"""# Arc Neon Autonomous Forge Investigation: {proposal['proposal_id']} ({proposal['milestone']})

## Problem Statement (Derived from CUPTI Physics — Diagnose Root Cause From First Principles)
{proposal['title']}
Estimated recoverable latency: **~{proposal['est_save_ms']} ms** at `{proposal['regime']}` (current: {proposal['current_ms']} ms, anomaly kind: `{proposal.get('anomaly_kind') or 'cupti_bottleneck'}`).

## Hardware Speed-of-Light Roofline ({hw_name})
- b=1 SoL floor: {sol['sol_b1']['total_sol_ms']} ms | b=16 SoL floor: {sol['sol_b16']['total_sol_ms']} ms
- Candidate source files to inspect: {', '.join(proposal.get('target_files') or [])}
- Targeted CUPTI kernels: {', '.join(proposal.get('kernels_targeted') or [])}

## Quantitative CUPTI Evidence
{proposal['mechanism']}

```json
{ev_txt}
```

## Confirmed Tier-1 CUDA-Graph Oracle Wins in Kernel Factory (Leverage Where Applicable!)
{wins_txt}

## Falsified / Dead-End Approaches from Past Tier-1 CUDA-Graph Oracles (DO NOT REPEAT!)
{dead_txt}

## Active Self-Updating Rules (Must Respect; Propose Rule Update via arc/rule_engine.py If Evidence Contradicts)
{rules_txt}

## Your Mandate (First-Principles Engineering — No Shortcuts!)
1. Read the candidate source files and any existing Kernel Factory primitives/flags already present in the repo.
2. Diagnose the exact physical root cause of the CUPTI anomaly above (do not guess; cite exact lines and math).
3. Either select/tune an existing Kernel Factory capability OR implement a new clean, flag-gated (`RESIN_M_*`) kernel/runtime/schedule fix AND add a targeted `def test_...` function (either in a new `engine/resin/models/cuda/tests/test_..._gpu.py` or in `{proposal.get('oracle_test')}`) that emits `[FORGE_ORACLE]` JSON lines comparing baseline vs candidate (using CUDA-graph timing for decode ops or synchronized wall/host-gap timing for prefill/host-gap ops). IMPORTANT: Resin runs decode and CUDA-graph capture inside `with torch.inference_mode():` (where `tensor._version` raises `RuntimeError: Inference tensors do not track version counter`), so your Oracle test MUST execute the candidate inside `with torch.inference_mode():` (as well as CUDA-graph capture+replay for decode ops) to catch any inference-mode or graph-capture error at Tier-1! Arc automatically runs ONLY your newly added test function(s) on 1x H200 via the Tier-1 Modal Oracle!
4. Run Tier 0 (<5s): `pytest -q arc/tests/test_forge_system.py` and syntax-check every modified file (`python3 -m py_compile ...`).
5. Stay focused (~20-50 tool turns), preserve every existing optimized kernel, NEVER run Modal or 3,600s benchmarks yourself (Arc's orchestrator runs the Tier-1 Modal Oracle automatically after you exit), leave your verified edits cleanly in this worktree, and finish with a short engineering summary.
"""


def _run_tier0_gate(wt_dir: Path) -> tuple[bool, str]:
    """Run <5s Tier-0 syntax + Forge system unit tests inside `wt_dir` without relying on global pytest."""
    env = {**os.environ, "ARC_HOME": str(ROOT)}
    py = shutil.which("pytest")
    if py:
        proc = subprocess.run([py, "-q", "arc/tests/test_forge_system.py"], cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=60)
        return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr)[-800:]
    code = (
        "import arc.tests.test_forge_system as t\n"
        "for n in sorted(dir(t)):\n"
        "  if n.startswith('test_'): getattr(t, n)()\n"
        "print('TIER0_OK')\n"
    )
    proc = subprocess.run(["python3", "-c", code], cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=60)
    return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr)[-800:]


def run_autonomous_cycle(
    proposal_id: str,
    *,
    backend: str = "auto",
    setting_name: str = "neon-tp4-v5",
    hw_name: str = "H200",
    dry_run: bool = False,
    run_oracle: bool = False,
    auto_promote: bool = False,
    max_attempts: int = 2,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run one tractable Forge cycle in an isolated git worktree: Brief -> Agent -> Tier-0 -> (opt) Tier-1 Oracle -> Iterative Debug."""
    fg = forge_megakernel.build_fusion_graph(setting_name=setting_name)
    prop = next((p for p in fg["proposals"] if p["proposal_id"] == proposal_id), None)
    if prop is None:
        raise ValueError(f"Unknown proposal_id {proposal_id!r}")

    avail = detect_backends()
    chosen = backend
    if chosen == "auto":
        for cand in ("claude", "codex", "agy"):
            if avail.get(cand):
                chosen = cand
                break
    bin_path = avail.get(chosen)
    if not dry_run and not bin_path:
        raise RuntimeError(f"No headless coding agent binary found for backend={chosen!r} (detected={avail})")

    stamp = time.strftime("%m%d-%H%M%S")
    cycle_id = f"{proposal_id}-{stamp}"
    run_dir = FORGE_RUNS_DIR / cycle_id
    run_dir.mkdir(parents=True, exist_ok=True)
    brief = build_coding_brief(prop, hw_name=hw_name)
    (run_dir / "brief.md").write_text(brief)

    record: dict[str, Any] = {
        "cycle_id": cycle_id,
        "proposal_id": proposal_id,
        "milestone": prop["milestone"],
        "backend": chosen,
        "binary": bin_path,
        "dry_run": dry_run,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "brief_path": str((run_dir / "brief.md").relative_to(ROOT)),
        "ladder_recommendation": verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=False),
        "attempts": [],
    }

    if dry_run:
        record["status"] = "dry_run_ready"
        (run_dir / "cycle.json").write_text(json.dumps(record, indent=2) + "\n")
        return record

    # Isolated git worktree so main checkout is never dirtied by unverified agent code
    wt_dir = ROOT / "worktrees" / f"forge-{cycle_id}"
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    branch = f"forge/{cycle_id}"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "-b", branch, str(wt_dir), "HEAD"], check=True, capture_output=True)
    base_sha = subprocess.run(["git", "-C", str(wt_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    record["worktree"] = str(wt_dir)
    record["branch"] = branch

    prompt = brief
    tier0_ok = False
    oracle_verdict: dict[str, Any] | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        cmd = AGENT_BACKENDS[chosen]["build_cmd"](bin_path, prompt, wt_dir)
        log_path = run_dir / f"agent_attempt{attempt}.log"
        timed_out = False
        agent_env = {**os.environ, "ARC_HOME": str(ROOT)}
        with open(log_path, "wb") as lf:
            try:
                proc = subprocess.run(
                    cmd, cwd=str(wt_dir), env=agent_env, stdin=subprocess.DEVNULL,
                    stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 124
        tier0_ok, t0_tail = _run_tier0_gate(wt_dir)
        # Include both newly created source/test files and committed or unstaged edits relative to base_sha
        untracked = subprocess.run(
            ["git", "-C", str(wt_dir), "ls-files", "--others", "--exclude-standard"],
            capture_output=True, text=True,
        ).stdout.splitlines()
        add_new = [
            p for p in untracked
            if p and "__pycache__" not in p and ".pytest_cache" not in p
            and Path(p).suffix in (".py", ".cu", ".cuh", ".h", ".cpp", ".json", ".md")
        ]
        if add_new:
            subprocess.run(["git", "-C", str(wt_dir), "add", "-N", "--", *add_new], capture_output=True, text=True)
        diff = subprocess.run(["git", "-C", str(wt_dir), "diff", base_sha], capture_output=True, text=True).stdout
        (run_dir / f"patch_attempt{attempt}.diff").write_text(diff)
        diff_lines = len(diff.splitlines())
        att_rec: dict[str, Any] = {
            "attempt": attempt,
            "agent_rc": rc,
            "timed_out": timed_out,
            "agent_log": str(log_path.relative_to(ROOT)),
            "diff_lines": diff_lines,
            "tier0_passed": tier0_ok,
            "tier0_tail": t0_tail,
        }
        if tier0_ok and diff_lines > 0 and run_oracle:
            oracle_path, oracle_sel = _extract_oracle_target_from_diff(diff, str(prop.get("oracle_test") or ""))
            if oracle_path:
                v = midstate_oracle.run_modal_oracle(
                    oracle_path,
                    label=f"forge-{cycle_id}-a{attempt}",
                    gpus=1,
                    selector=oracle_sel,
                    src=wt_dir,
                )
                forge_megakernel.record_oracle_verdict(v)
                oracle_verdict = v.to_dict()
                att_rec["oracle_target"] = {"test": oracle_path, "selector": oracle_sel}
                att_rec["oracle"] = {
                    "passed": v.passed,
                    "decision": v.decision,
                    "geomean_speedup": v.geomean_speedup,
                    "reasons": v.reasons,
                }
        record["attempts"].append(att_rec)
        if tier0_ok and diff_lines > 0 and (not run_oracle or (oracle_verdict and oracle_verdict.get("passed"))):
            break
        # Autonomous closed-loop feedback for next attempt
        if diff_lines == 0:
            log_tail = log_path.read_text(errors="replace")[-600:] if log_path.exists() else ""
            feedback = (
                f"No code edits were produced (diff_lines=0, agent_rc={rc}). "
                f"Agent log tail: {log_tail}\n"
                "Do not spend all turns reading: inspect the target files concisely, implement your flag-gated fix "
                "and a focused [FORGE_ORACLE] test directly in the worktree, run Tier-0, and exit."
            )
        elif not tier0_ok:
            feedback = t0_tail
        else:
            feedback = json.dumps(oracle_verdict, indent=2)[:1500]
        prompt = (
            f"{brief}\n\n## Previous Attempt #{attempt} Feedback (Fix and Verify)\n"
            f"Gate failed:\n```\n{feedback}\n```\n"
            "Fix the root cause in this worktree without breaking existing kernels."
        )

    record["tier0_passed"] = tier0_ok
    record["oracle_verdict"] = oracle_verdict
    record["status"] = (
        "oracle_passed" if (oracle_verdict and oracle_verdict.get("passed"))
        else ("tier0_passed" if tier0_ok else "tier0_failed")
    )
    record["promoted"] = False
    if auto_promote and tier0_ok and (not run_oracle or (oracle_verdict and oracle_verdict.get("passed"))):
        last_att = record["attempts"][-1] if record["attempts"] else {}
        if int(last_att.get("diff_lines") or 0) > 0:
            promo = promote_cycle(cycle_id)
            record["promotion"] = promo
            record["promoted"] = bool(promo.get("promoted"))
            if record["promoted"]:
                record["status"] = "promoted"
    record["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (run_dir / "cycle.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def get_cycle_artifacts(cycle_id: str) -> dict[str, Any]:
    """Read a Forge cycle's record, latest patch diff, and agent reasoning log tail."""
    run_dir = FORGE_RUNS_DIR / cycle_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Unknown cycle_id {cycle_id!r}")
    rec = json.loads((run_dir / "cycle.json").read_text()) if (run_dir / "cycle.json").exists() else {"cycle_id": cycle_id}
    diffs = sorted(run_dir.glob("patch_attempt*.diff"))
    logs = sorted(run_dir.glob("agent_attempt*.log"))
    diff_txt = diffs[-1].read_text(errors="replace") if diffs else ""
    log_txt = logs[-1].read_text(errors="replace") if logs else ""
    brief_txt = (run_dir / "brief.md").read_text(errors="replace") if (run_dir / "brief.md").exists() else ""
    return {
        "cycle": rec,
        "brief": brief_txt,
        "diff": diff_txt[:40_000],
        "log_tail": log_txt[-12_000:],
    }


def promote_cycle(cycle_id: str) -> dict[str, Any]:
    """Safely apply a verified isolated-worktree patch onto the active checkout, re-running Tier-0 and auto-reverting on any failure."""
    run_dir = FORGE_RUNS_DIR / cycle_id
    if not run_dir.exists():
        return {"promoted": False, "reason": f"unknown cycle_id {cycle_id!r}"}
    diffs = sorted(run_dir.glob("patch_attempt*.diff"))
    if not diffs:
        return {"promoted": False, "reason": "no patch diff found"}
    diff_path = diffs[-1]
    if not diff_path.read_text().strip():
        return {"promoted": False, "reason": "patch diff is empty"}
    chk = subprocess.run(["git", "-C", str(ROOT), "apply", "--check", str(diff_path)], capture_output=True, text=True)
    if chk.returncode != 0:
        return {"promoted": False, "reason": f"git apply --check failed: {chk.stderr.strip()[:300]}"}
    ap = subprocess.run(["git", "-C", str(ROOT), "apply", str(diff_path)], capture_output=True, text=True)
    if ap.returncode != 0:
        return {"promoted": False, "reason": f"git apply failed: {ap.stderr.strip()[:300]}"}
    ok, tail = _run_tier0_gate(ROOT)
    if not ok:
        subprocess.run(["git", "-C", str(ROOT), "apply", "-R", str(diff_path)], capture_output=True, text=True)
        return {"promoted": False, "auto_reverted": True, "reason": f"Tier-0 failed after apply; auto-reverted: {tail[-300:]}"}
    if (run_dir / "cycle.json").exists():
        rec = json.loads((run_dir / "cycle.json").read_text())
        rec["promoted"] = True
        rec["status"] = "promoted"
        rec["promoted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (run_dir / "cycle.json").write_text(json.dumps(rec, indent=2) + "\n")
    return {"promoted": True, "cycle_id": cycle_id, "patch": str(diff_path.relative_to(ROOT)), "tier0_passed": True}


def list_kernel_factory() -> list[dict[str, Any]]:
    """Catalog of verified Kernel Factory primitives (seed + user-contributed to main)."""
    seed = [
        {"id": "kf_tp_decode_indexer", "milestone": "M8", "op": "sparse_indexer", "hw": "H200", "status": "in_main",
         "summary": "TP4-sharded decode sparse indexer with 0-ULP AllGather (4.48x faster b=16, -1.47 ms/step)", "source": "built-in"},
        {"id": "kf_ordered_streamk_moe", "milestone": "M3", "op": "fp4_moe", "hw": "H200", "status": "in_main",
         "summary": "Deterministic slice-ordered stream-K Humming FP4 MoE + tl.sort alignment (1.29x b=16, 0-ULP graph)", "source": "built-in"},
        {"id": "kf_small_dense_bf16_bmm", "milestone": "M2", "op": "dense_fp8", "hw": "H200", "status": "in_main",
         "summary": "Cached small-projection BF16 weights + grouped torch.bmm for M>64 (1.86x across 4 shapes, -1.39 ms/step)", "source": "built-in"},
        {"id": "kf_hc_deepgemm_pdl", "milestone": "M4/M5", "op": "hc_transition", "hw": "H200", "status": "in_main",
         "summary": "End-of-kernel PDL launch + DeepGEMM tf32_hc_prenorm_gemm for M>=64 + BB=1024 (1.57x isolated)", "source": "built-in"},
        {"id": "kf_k1_vec32_bk64", "milestone": "M7", "op": "sparse_mla", "hw": "H200", "status": "in_main",
         "summary": "128-bit LDG.E.128 uint32 KV unpack (0-ULP everywhere) + BK=64 tile mode (1.51x b=16, -1.11 ms/step)", "source": "built-in"},
    ]
    contributed: list[dict[str, Any]] = []
    if KERNEL_FACTORY_PATH.exists():
        try:
            raw = json.loads(KERNEL_FACTORY_PATH.read_text())
            contributed = list(raw.get("contributions") or [])
        except (OSError, ValueError):
            contributed = []
    return contributed + seed


def contribute_to_kernel_factory(
    cycle_id: str,
    *,
    contributor: str = "user_deployment",
    notes: str = "",
) -> dict[str, Any]:
    """Promote a user-approved verified agent kernel patch to `main` and register it in the shared Kernel Factory + KB."""
    from arc.kb import store as kb_store

    promo = promote_cycle(cycle_id)
    if not promo.get("promoted"):
        return {"contributed": False, **promo}
    art = get_cycle_artifacts(cycle_id)
    cy = art.get("cycle") or {}
    entry = {
        "id": f"kf_contrib_{cycle_id}",
        "cycle_id": cycle_id,
        "milestone": cy.get("milestone") or "Forge",
        "op": cy.get("proposal_id") or "kernel",
        "hw": "H200",
        "status": "contributed_to_main",
        "source": contributor,
        "summary": notes or f"User-contributed verified patch from {cy.get('proposal_id')} ({len(art.get('diff', '').splitlines())} diff lines, Tier-0 passed)",
        "patch": promo.get("patch"),
        "contributed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    data: dict[str, Any] = {"contributions": []}
    if KERNEL_FACTORY_PATH.exists():
        try:
            data = json.loads(KERNEL_FACTORY_PATH.read_text())
        except (OSError, ValueError):
            data = {"contributions": []}
    contribs = [c for c in (data.get("contributions") or []) if c.get("cycle_id") != cycle_id]
    contribs.insert(0, entry)
    data["contributions"] = contribs
    KERNEL_FACTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    KERNEL_FACTORY_PATH.write_text(json.dumps(data, indent=2) + "\n")
    try:
        kb_store.add(kb_store.Finding(
            id=f"kf-contrib-{cycle_id}",
            claim=entry["summary"],
            kind="fact",
            scope={"hardware": "H200", "engine": "resin"},
            evidence=[{"kind": "code", "path": str(promo.get("patch") or ""), "quote": cycle_id}],
            date=time.strftime("%Y-%m-%d"),
            confidence="high",
            measured_by=f"kernel_factory:{contributor}",
            source="ours",
            topics=["kernels", "kernel_factory"],
            structured={"cycle_id": cycle_id, "proposal_id": cy.get("proposal_id"), "contributed_to_main": True},
        ))
    except Exception:  # noqa: BLE001
        pass
    return {"contributed": True, "entry": entry, **promo}


def _extract_oracle_target_from_diff(diff_text: str, default_test: str) -> tuple[str, str | None]:
    """Select the exact GPU oracle test file and newly added `def test_*` functions from a unified diff.

    Running only the newly added test function(s) avoids polluting a candidate's Tier-1 verdict with
    unrelated historical dead-end sweeps living in the same test file.
    """
    cur_file = ""
    test_files: list[str] = []
    added_tests: dict[str, list[str]] = {}
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            if cur_file.startswith("engine/resin/models/cuda/tests/test_") and cur_file.endswith(".py"):
                rel = cur_file[len("engine/resin/"):]
                if rel not in test_files:
                    test_files.append(rel)
        elif cur_file.startswith("engine/resin/models/cuda/tests/test_") and ln.startswith("+") and not ln.startswith("+++"):
            m = re.match(r"^\+def\s+(test_[a-zA-Z0-9_]+)\s*\(", ln)
            if m:
                rel = cur_file[len("engine/resin/"):]
                added_tests.setdefault(rel, [])
                if m.group(1) not in added_tests[rel]:
                    added_tests[rel].append(m.group(1))
    # Prefer a test file that gained new `def test_*` functions
    for tf in test_files:
        fns = added_tests.get(tf) or []
        if fns:
            return tf, " or ".join(fns)
    if test_files:
        return test_files[0], None
    return default_test, None


def extract_env_flags_from_diff(
    diff_text: str,
    *,
    existing_env: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Extract newly introduced flag-gated `RESIN_M_*` enable flags from non-test files in a unified git diff.

    Never returns keys that already exist in `existing_env` (so an explicit `"0"` flag in the base
    setting, such as `RESIN_M_HC_FUSED="0"`, is never silently clobbered to `"1"`).
    """
    existing = {str(k) for k in (existing_env or {})}
    cur_file = ""
    raw_flags: list[str] = []
    pat = re.compile(r'["\'](RESIN_M_[A-Z0-9_]+)["\']')
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            continue
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        # Ignore unit/oracle test files and JSON data files so non-flag strings never leak into production settings
        if "/tests/" in cur_file or Path(cur_file).name.startswith("test_") or cur_file.endswith(".json"):
            continue
        for m in pat.findall(ln[1:]):
            if m not in existing and m not in raw_flags:
                raw_flags.append(m)
    # Never turn path/file/mode override env vars into boolean "1" flags
    non_bool_suffixes = ("_FILE", "_PATH", "_DIR", "_JSON", "_URL", "_CMD", "_MODE", "_BACKEND", "_CFG")
    bool_candidates = [f for f in raw_flags if not f.endswith(non_bool_suffixes)]
    # Exclude numeric tuning sub-knobs (_WARPS, _STAGES, _BLOCK_, _MIN_ROWS, _MAX_ROWS, _SPLITS) unless no bool flag exists
    sub_suffixes = ("_WARPS", "_STAGES", "_MIN_ROWS", "_MAX_ROWS", "_SPLITS", "_BLOCK_N", "_BLOCK_M", "_BLOCK_D", "_BLOCK_B")
    primary = [f for f in bool_candidates if not f.endswith(sub_suffixes)]
    chosen = primary or bool_candidates[:1]
    return {f: "1" for f in chosen}


def select_winning_oracle_checks(verdict: dict[str, Any] | None, *, min_speedup: float = 1.015) -> list[dict[str, Any]]:
    """Select individual Tier-1 CUDA-graph Oracle checks that beat baseline with verified accuracy & 0-ULP graph determinism."""
    if not verdict:
        return []
    wins: list[dict[str, Any]] = []
    for c in verdict.get("checks") or []:
        if (
            bool(c.get("accuracy_ok"))
            and bool(c.get("determinism_ok"))
            and float(c.get("speedup") or 0.0) >= min_speedup
        ):
            wins.append(dict(c))
    wins.sort(key=lambda x: -float(x.get("speedup") or 0.0))
    return wins


def _next_setting_name(base_setting: str, existing: set[str]) -> str:
    m = re.match(r"^(.*-v)(\d+)$", base_setting)
    if m:
        prefix, num = m.group(1), int(m.group(2)) + 1
        while f"{prefix}{num}" in existing:
            num += 1
        return f"{prefix}{num}"
    n = 1
    while f"{base_setting}-auto{n}" in existing:
        n += 1
    return f"{base_setting}-auto{n}"


def synthesize_next_setting(
    base_setting: str,
    env_updates: dict[str, str],
    *,
    cycle_id: str,
    summary: str,
    config_path: Path | None = None,
    commit: bool = False,
) -> dict[str, Any]:
    """Automatically synthesize and persist the next named setting (`v(N+1)`) from an Oracle-verified win."""
    cfg_path = config_path or (ROOT / "infra" / "launcher" / "deepseek_v41.json")
    data = json.loads(cfg_path.read_text())
    settings = data.get("settings") or {}
    if base_setting not in settings:
        raise KeyError(f"Unknown base setting {base_setting!r} in {cfg_path}")
    next_name = _next_setting_name(base_setting, set(settings.keys()))
    nxt = copy.deepcopy(settings[base_setting])
    env = dict(nxt.get("env") or {})
    # Never silently flip an explicitly disabled ("0") flag in the base setting to "1"
    safe_updates = {
        str(k): str(v)
        for k, v in env_updates.items()
        if not (str(k) in env and str(env[str(k)]) == "0" and str(v) == "1")
    }
    env.update(safe_updates)
    nxt["env"] = env
    nxt["gate"] = "waiting"
    flags_txt = ", ".join(f"{k}={v}" for k, v in sorted(safe_updates.items())) or "kernel patch"
    nxt["label"] = f"Auto {next_name} (from {base_setting} + {flags_txt})"
    nxt["from"] = f"Arc autonomous outer loop ({cycle_id}): {summary}"
    nxt["gate_facts"] = {
        "judged": None,
        "synthesized_from": base_setting,
        "cycle_id": cycle_id,
        "env_updates": dict(env_updates),
        "not_tested": ["Tier-2 full-model step profile", "quality gate (GSM8K 1319)", "fixed-benchmark AgentX"],
    }
    settings[next_name] = nxt
    data["settings"] = settings
    cfg_path.write_text(json.dumps(data, indent=1) + "\n")
    committed = False
    if commit:
        subprocess.run(
            ["git", "-C", str(ROOT), "add", "--", "engine/resin/models/cuda", "infra/launcher/deepseek_v41.json"],
            check=False, capture_output=True,
        )
        cp = subprocess.run(
            ["git", "-C", str(ROOT), "commit", "--only",
             "-m", f"Arc autonomous loop: synthesize {next_name} ({flags_txt}) from {cycle_id}",
             "--", "engine/resin/models/cuda", "infra/launcher/deepseek_v41.json"],
            capture_output=True, text=True,
        )
        committed = cp.returncode == 0
    return {
        "base_setting": base_setting,
        "next_setting": next_name,
        "env_updates": dict(env_updates),
        "config_path": str(cfg_path),
        "committed": committed,
    }


def list_forge_loops(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent autonomous Forge outer-loop records with latest event trace."""
    if not FORGE_LOOPS_DIR.exists():
        return []
    real_loops: list[dict[str, Any]] = []
    dry_loops: list[dict[str, Any]] = []
    for d in sorted(FORGE_LOOPS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        rec_p = d / "loop.json"
        ev_p = d / "loop.jsonl"
        rec: dict[str, Any] = {"loop_id": d.name, "status": "running"}
        if rec_p.exists():
            try:
                rec = json.loads(rec_p.read_text())
            except (OSError, ValueError):
                pass
        events: list[dict[str, Any]] = []
        if ev_p.exists():
            for ln in ev_p.read_text(errors="ignore").splitlines()[-30:]:
                try:
                    events.append(json.loads(ln))
                except ValueError:
                    continue
        rec["events"] = events
        if rec.get("dry_run"):
            dry_loops.append(rec)
        else:
            real_loops.append(rec)
    return (real_loops or dry_loops)[:limit]


def _run_tier2_profile_setting(setting_name: str, timeout_s: int = 1800) -> dict[str, Any]:
    """Invoke Tier-2 full-model 4x H200 CUPTI step profile for `setting_name` and return parsed decode timings."""
    py = "/home/gaurav/anaconda3/bin/python" if Path("/home/gaurav/anaconda3/bin/python").is_file() else shutil.which("python3") or "python3"
    proc = subprocess.run(
        [py, "-m", "infra.bench.neon_ds_profile", "--setting", setting_name, "--mode", "profile"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s,
    )
    tail = (proc.stdout or "")[-4000:]
    out_summary: dict[str, Any] = {"rc": proc.returncode, "setting": setting_name, "decode": {}, "prefill": {}}
    # Locate JSON summary emitted at the end of stdout
    idx = tail.rfind("\n{")
    if idx != -1:
        try:
            doc = json.loads(tail[idx + 1 :])
            out_summary["out"] = doc.get("out")
            out_summary["error"] = doc.get("error")
            for r in ((doc.get("step") or {}).get("decode") or []):
                if r.get("batch") is not None and r.get("wall_ms") is not None:
                    out_summary["decode"][int(r["batch"])] = float(r["wall_ms"])
            for r in ((doc.get("step") or {}).get("prefill") or []):
                if r.get("wall_ms") is not None:
                    out_summary["prefill"] = {
                        "wall_ms": float(r["wall_ms"]),
                        "gpu_busy_ms": float(r.get("gpu_busy_ms") or 0.0),
                        "host_gap_ms": round(float(r["wall_ms"]) - float(r.get("gpu_busy_ms") or 0.0), 3),
                    }
                    break
        except ValueError:
            pass
    return out_summary


def run_autonomous_loop(
    *,
    setting_name: str = "neon-tp4-v8",
    model_id: str = "deepseek-ai/DeepSeek-V4.1-Flash",
    hw_name: str = "H200",
    backend: str = "auto",
    max_rounds: int = 3,
    max_attempts: int = 1,
    max_minutes: float = 90.0,
    dry_run: bool = False,
    run_oracle: bool = True,
    run_tier2: bool = False,
    run_tier3: bool = False,
    contribute_policy: str = "ask",
    config_path: Path | None = None,
    skip_proposals: set[str] | None = None,
    profile_initial: bool = False,
) -> dict[str, Any]:
    """Self-driving multi-round Arc Forge outer loop (zero external hand-holding).

    Each round autonomously:
      1. Reconciles active rules against Tier-1 CUDA-graph Oracle history (<1s KB replay).
      2. Diagnoses CUPTI physics anomalies & picks the highest-impact unattempted proposal.
      3. Spawns a headless coding agent in an isolated git worktree + runs Tier-0 (<5s).
      4. Runs Tier-1 Modal CUDA-Graph Oracle (`gpus=1, src=wt_dir`) when `run_oracle=True`.
      5. Promotes verified wins (`promote_cycle`), optionally contributes to Kernel Factory,
         synthesizes the next named setting (`v(N+1)`), and optionally runs Tier-2 profile
         (auto-reverting on regression) and Tier-3 milestone gates via Verification Ladder.
    """
    stamp = time.strftime("%m%d-%H%M%S")
    loop_id = f"loop-{setting_name}-{stamp}"
    loop_dir = FORGE_LOOPS_DIR / loop_id
    loop_dir.mkdir(parents=True, exist_ok=True)
    ev_path = loop_dir / "loop.jsonl"
    t0 = time.monotonic()

    def _emit(event: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
        with open(ev_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[forge-loop {loop_id}] {event}: {json.dumps(fields, default=str)[:240]}", flush=True)

    cur_setting = setting_name
    attempted_proposals: set[str] = set(skip_proposals or ())
    rounds: list[dict[str, Any]] = []
    stop_reason = "max_rounds_reached"
    record: dict[str, Any] = {
        "loop_id": loop_id,
        "model_id": model_id,
        "hw_name": hw_name,
        "initial_setting": setting_name,
        "active_setting": cur_setting,
        "backend": backend,
        "dry_run": dry_run,
        "run_oracle": run_oracle,
        "run_tier2": run_tier2,
        "run_tier3": run_tier3,
        "contribute_policy": contribute_policy,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rounds": rounds,
    }
    (loop_dir / "loop.json").write_text(json.dumps(record, indent=2) + "\n")
    _emit("loop_started", setting=cur_setting, model=model_id, hw=hw_name, max_rounds=max_rounds, dry_run=dry_run)

    if profile_initial and not dry_run:
        _emit("initial_tier2_start", setting=cur_setting)
        t2_init = _run_tier2_profile_setting(cur_setting)
        record["initial_tier2"] = t2_init
        (loop_dir / "loop.json").write_text(json.dumps(record, indent=2) + "\n")
        _emit(
            "initial_tier2_done",
            setting=cur_setting,
            rc=t2_init.get("rc"),
            decode=t2_init.get("decode"),
            prefill=t2_init.get("prefill"),
            error=t2_init.get("error"),
        )

    for rno in range(1, max(1, max_rounds) + 1):
        elapsed_min = (time.monotonic() - t0) / 60.0
        if elapsed_min >= max_minutes:
            stop_reason = f"budget_cap_{max_minutes:g}m"
            _emit("loop_budget_stop", round=rno, elapsed_min=round(elapsed_min, 2))
            break

        # 1. Self-reconcile declarative rules against accumulated Oracle verdicts (<1s KB replay)
        rule_updates = forge_megakernel.reconcile_rules_from_oracle()
        if rule_updates:
            _emit("rules_reconciled", round=rno, updates=len(rule_updates))

        # 2. Diagnose CUPTI anomalies & pick highest-impact unattempted proposal
        fg = forge_megakernel.build_fusion_graph(setting_name=cur_setting, model_id=model_id, hw_name=hw_name)
        cur_b16 = float(((fg.get("regimes") or {}).get("b16") or {}).get("wall_ms") or 0.0)
        candidates = [p for p in (fg.get("proposals") or []) if p["proposal_id"] not in attempted_proposals]
        if not candidates:
            stop_reason = "no_open_proposals"
            _emit("no_open_proposals", round=rno, setting=cur_setting)
            break
        prop = candidates[0]
        prop_id = prop["proposal_id"]
        attempted_proposals.add(prop_id)
        _emit("proposal_selected", round=rno, setting=cur_setting, proposal_id=prop_id,
              milestone=prop.get("milestone"), est_save_ms=prop.get("est_save_ms"), cur_b16_ms=cur_b16)

        # 3 & 4. Run isolated-worktree coding agent + Tier-0 + optional Tier-1 CUDA-Graph Modal Oracle
        cyc = run_autonomous_cycle(
            prop_id,
            backend=backend,
            setting_name=cur_setting,
            hw_name=hw_name,
            dry_run=dry_run,
            run_oracle=(not dry_run and run_oracle),
            auto_promote=False,
            max_attempts=max_attempts,
        )
        cycle_id = cyc["cycle_id"]
        last_att = (cyc.get("attempts") or [{}])[-1]
        diff_lines = int(last_att.get("diff_lines") or 0)
        wins = select_winning_oracle_checks(cyc.get("oracle_verdict"))
        rrec: dict[str, Any] = {
            "round": rno,
            "setting_before": cur_setting,
            "proposal_id": prop_id,
            "cycle_id": cycle_id,
            "status": cyc.get("status"),
            "diff_lines": diff_lines,
            "oracle_wins": wins[:4],
            "promoted": False,
            "next_setting": None,
            "tier2": None,
            "ladder_next": None,
        }
        _emit("cycle_finished", round=rno, cycle_id=cycle_id, status=cyc.get("status"),
              diff_lines=diff_lines, oracle_win_count=len(wins))

        # 5. Promote verified winner -> synthesize next setting -> optional Tier-2 & Tier-3 ladder
        should_promote = (not dry_run) and bool(cyc.get("tier0_passed")) and diff_lines > 0 and (
            (not run_oracle) or bool(wins)
        )
        if should_promote:
            if contribute_policy == "auto":
                best_sp = wins[0]["speedup"] if wins else 1.0
                promo = contribute_to_kernel_factory(
                    cycle_id,
                    contributor="arc_autonomous_loop",
                    notes=f"Autonomous loop {loop_id}: {prop_id} verified ({best_sp:.3f}x Tier-1 Oracle)",
                )
            else:
                promo = promote_cycle(cycle_id)
            rrec["promoted"] = bool(promo.get("promoted"))
            rrec["promotion"] = promo
            _emit("cycle_promoted", round=rno, cycle_id=cycle_id, promoted=rrec["promoted"], policy=contribute_policy)

            if rrec["promoted"]:
                art = get_cycle_artifacts(cycle_id)
                cfg_p = config_path or (ROOT / "infra" / "launcher" / "deepseek_v41.json")
                try:
                    base_env = (json.loads(cfg_p.read_text()).get("settings") or {}).get(cur_setting, {}).get("env") or {}
                except (OSError, ValueError):
                    base_env = {}
                patch_rel = promo.get("patch")
                patch_p = (ROOT / patch_rel) if patch_rel else None
                full_diff = (
                    patch_p.read_text(errors="replace")
                    if patch_p and patch_p.exists()
                    else (art.get("diff") or "")
                )
                env_updates = extract_env_flags_from_diff(full_diff, existing_env=base_env)
                best_desc = (
                    f"{wins[0]['name']} {wins[0]['baseline_us']}->{wins[0]['candidate_us']}us ({wins[0]['speedup']}x)"
                    if wins else prop_id
                )
                syn = synthesize_next_setting(
                    cur_setting,
                    env_updates,
                    cycle_id=cycle_id,
                    summary=best_desc,
                    config_path=config_path,
                    commit=True,
                )
                next_setting = syn["next_setting"]
                rrec["next_setting"] = next_setting
                rrec["setting_synthesis"] = syn
                _emit("setting_synthesized", round=rno, base=cur_setting, next_setting=next_setting, env_updates=env_updates)

                if run_tier2:
                    t2 = _run_tier2_profile_setting(next_setting)
                    rrec["tier2"] = t2
                    new_b16 = float((t2.get("decode") or {}).get(16) or 0.0)
                    delta_pct = ((new_b16 - cur_b16) / cur_b16 * 100.0) if (cur_b16 > 0 and new_b16 > 0) else 0.0
                    beats_ref = new_b16 > 0 and new_b16 < 20.96
                    lad = verification_ladder.recommend_tier(
                        change_kind="megakernel",
                        tier0_passed=True,
                        tier1_speedup=float(wins[0]["speedup"]) if wins else 1.05,
                        tier2_b16_delta_pct=round(delta_pct, 2),
                        beats_reference=beats_ref,
                    )
                    rrec["ladder_next"] = lad
                    _emit("tier2_done", round=rno, setting=next_setting, prev_b16_ms=cur_b16,
                          new_b16_ms=new_b16, delta_pct=round(delta_pct, 2), ladder_next=lad.get("next_tier"))
                    if new_b16 > 0 and (cur_b16 == 0 or new_b16 <= cur_b16 * 1.005):
                        cur_setting = next_setting
                    if run_tier3 and lad.get("next_tier") == 3 and delta_pct <= -1.0:
                        _emit("tier3_milestone_recommended", round=rno, setting=cur_setting, new_b16_ms=new_b16)
                        stop_reason = "tier3_milestone_ready"
                        rounds.append(rrec)
                        break
                else:
                    cur_setting = next_setting

        rounds.append(rrec)
        record["active_setting"] = cur_setting
        record["rounds"] = rounds
        (loop_dir / "loop.json").write_text(json.dumps(record, indent=2) + "\n")

    record["status"] = "completed"
    record["stop_reason"] = stop_reason
    record["active_setting"] = cur_setting
    record["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    record["elapsed_min"] = round((time.monotonic() - t0) / 60.0, 2)
    (loop_dir / "loop.json").write_text(json.dumps(record, indent=2) + "\n")
    _emit("loop_done", stop_reason=stop_reason, active_setting=cur_setting, rounds=len(rounds))
    return record


def forge_overview(
    hw_name: str = "H200",
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4.1-Flash",
    max_gpus: int = 4,
    interconnect: str = "nvlink",
) -> dict[str, Any]:
    """Full live status bundle for Arc Neon UI & API (/api/forge/overview)."""
    vs = roofline.version_stages_status(hw_name, model_id=model_id, max_gpus=max_gpus, interconnect=interconnect)
    rules = rule_engine.load_rules()
    return {
        **vs,
        "backends": detect_backends(),
        "playbooks": _live_playbooks(),
        "kernel_factory": list_kernel_factory(),
        "loops": list_forge_loops(limit=10),
        "rules": rules.get("rules") or [],
        "rule_audit_log": rules.get("audit_log") or [],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arc Neon Autonomous ForgeMegakernel Loop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--setting", default="neon-tp4-v8")
    p_plan.add_argument("--hw", default="H200")
    p_br = sub.add_parser("brief")
    p_br.add_argument("--proposal", required=True)
    p_br.add_argument("--setting", default="neon-tp4-v8")
    p_run = sub.add_parser("run")
    p_run.add_argument("--proposal", required=True)
    p_run.add_argument("--backend", default="auto")
    p_run.add_argument("--setting", default="neon-tp4-v8")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--run-oracle", action="store_true")
    p_run.add_argument("--max-attempts", type=int, default=2)
    p_loop = sub.add_parser("loop")
    p_loop.add_argument("--setting", default="neon-tp4-v8")
    p_loop.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    p_loop.add_argument("--hw", default="H200")
    p_loop.add_argument("--backend", default="auto")
    p_loop.add_argument("--max-rounds", type=int, default=3)
    p_loop.add_argument("--max-attempts", type=int, default=1)
    p_loop.add_argument("--max-minutes", type=float, default=90.0)
    p_loop.add_argument("--dry-run", action="store_true")
    p_loop.add_argument("--no-oracle", action="store_true")
    p_loop.add_argument("--tier2", action="store_true")
    p_loop.add_argument("--tier3", action="store_true")
    p_loop.add_argument("--contribute-policy", default="ask", choices=("ask", "auto", "private"))
    p_loop.add_argument("--skip-proposals", default="", help="Comma-separated proposal_ids to skip")
    p_loop.add_argument("--profile-initial", action="store_true", help="Run Tier-2 profile on --setting before Round 1")
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        print(json.dumps(forge_overview(args.hw), indent=2))
        return 0
    if args.cmd == "brief":
        fg = forge_megakernel.build_fusion_graph(setting_name=args.setting)
        prop = next(p for p in fg["proposals"] if p["proposal_id"] == args.proposal)
        print(build_coding_brief(prop))
        return 0
    if args.cmd == "run":
        out = run_autonomous_cycle(
            args.proposal,
            backend=args.backend,
            setting_name=args.setting,
            dry_run=args.dry_run,
            run_oracle=args.run_oracle,
            max_attempts=args.max_attempts,
        )
        print(json.dumps(out, indent=2))
        return 0
    if args.cmd == "loop":
        skips = {s.strip() for s in str(args.skip_proposals or "").split(",") if s.strip()}
        out = run_autonomous_loop(
            setting_name=args.setting,
            model_id=args.model,
            hw_name=args.hw,
            backend=args.backend,
            max_rounds=args.max_rounds,
            max_attempts=args.max_attempts,
            max_minutes=args.max_minutes,
            dry_run=args.dry_run,
            run_oracle=not args.no_oracle,
            run_tier2=args.tier2,
            run_tier3=args.tier3,
            contribute_policy=args.contribute_policy,
            skip_proposals=skips,
            profile_initial=args.profile_initial,
        )
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
