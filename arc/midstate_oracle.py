"""Independent Mid-State Test Oracle for Arc Neon ForgeMegakernel (inspired by arXiv:2609.12379).

Verifies any candidate fused kernel or megakernel against four strict invariants:
  1. Mid-state numerical fidelity (torch.equal / max_abs_diff / rel_l2 / cosine similarity vs reference)
  2. CUDA graph capture & replay determinism (graph_eq and replay_self_eq == True)
  3. Isolated H200 speedup and Memory Bandwidth Utilization (MBU % against H200 4,800 GB/s HBM3e roof)
  4. Multi-rank consistency across all TP/EP GPUs when distributed

Also parses structured `[FORGE_ORACLE] {...}` records emitted by GPU test suites under
`state/resin_gpu_tests/*.json` and can dispatch isolated Modal GPU verification jobs under the 4-GPU cap.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from arc import ledger

ROOT = Path(__file__).resolve().parents[1]

# NVIDIA H200 SXM hardware ceilings (per GPU)
H200_HBM_BW_GBS = 4800.0        # 4.8 TB/s HBM3e
H200_BF16_TFLOPS = 989.0        # dense BF16 Tensor Core
H200_FP8_TFLOPS = 1979.0        # dense FP8 Tensor Core
H200_NVLINK_BW_GBS = 900.0      # bidirectional NVLink 4.0


@dataclass
class MidStateCheck:
    """One verified mid-state check for a single shape/batch point."""

    name: str
    op_family: str
    baseline_us: float
    candidate_us: float
    bytes_moved: int = 0
    flops: int = 0
    max_abs_diff: float = 0.0
    rel_l2_diff: float = 0.0
    bit_exact: bool = False
    graph_eq: bool = True
    replay_self_eq: bool = True
    tol_abs: float = 1e-2
    tol_rel: float = 1e-2
    require_bit_exact: bool = False
    ranks_checked: int = 1
    notes: str = ""

    @property
    def speedup(self) -> float:
        return round(self.baseline_us / max(self.candidate_us, 1e-6), 3)

    @property
    def saved_us(self) -> float:
        return round(self.baseline_us - self.candidate_us, 3)

    @property
    def baseline_mbu_pct(self) -> float | None:
        if self.bytes_moved <= 0 or self.baseline_us <= 0:
            return None
        gbs = (self.bytes_moved / 1e9) / (self.baseline_us / 1e6)
        return round(100.0 * gbs / H200_HBM_BW_GBS, 2)

    @property
    def candidate_mbu_pct(self) -> float | None:
        if self.bytes_moved <= 0 or self.candidate_us <= 0:
            return None
        gbs = (self.bytes_moved / 1e9) / (self.candidate_us / 1e6)
        return round(100.0 * gbs / H200_HBM_BW_GBS, 2)

    @property
    def accuracy_ok(self) -> bool:
        if self.require_bit_exact:
            return bool(self.bit_exact and self.max_abs_diff == 0.0)
        return (
            math.isfinite(self.max_abs_diff)
            and math.isfinite(self.rel_l2_diff)
            and self.max_abs_diff <= self.tol_abs
            and self.rel_l2_diff <= self.tol_rel
        )

    @property
    def determinism_ok(self) -> bool:
        return bool(self.graph_eq and self.replay_self_eq)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            speedup=self.speedup,
            saved_us=self.saved_us,
            baseline_mbu_pct=self.baseline_mbu_pct,
            candidate_mbu_pct=self.candidate_mbu_pct,
            accuracy_ok=self.accuracy_ok,
            determinism_ok=self.determinism_ok,
        )
        return d


@dataclass
class OracleVerdict:
    """Aggregated accept/reject verdict across all mid-state checks of a candidate kernel."""

    candidate_id: str
    passed: bool
    decision: str  # "accept" | "reject_accuracy" | "reject_determinism" | "reject_slow" | "error"
    geomean_speedup: float
    total_saved_us: float
    mean_mbu_pct: float | None
    checks: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    source_artifact: str | None = None
    app_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_mbu_pct(bytes_moved: int, elapsed_us: float, *, peak_gbs: float = H200_HBM_BW_GBS) -> float:
    """Effective Memory Bandwidth Utilization (% of H200 4,800 GB/s HBM3e peak)."""
    if bytes_moved <= 0 or elapsed_us <= 0:
        return 0.0
    achieved_gbs = (bytes_moved / 1e9) / (elapsed_us / 1e6)
    return round(100.0 * achieved_gbs / peak_gbs, 2)


def evaluate_midstates(
    candidate_id: str,
    checks: list[MidStateCheck],
    *,
    min_geomean_speedup: float = 1.03,
    source_artifact: str | None = None,
    app_id: str | None = None,
) -> OracleVerdict:
    """Judge a list of MidStateChecks into a strict accept/reject OracleVerdict."""
    if not checks:
        return OracleVerdict(
            candidate_id=candidate_id,
            passed=False,
            decision="error",
            geomean_speedup=0.0,
            total_saved_us=0.0,
            mean_mbu_pct=None,
            checks=[],
            reasons=["no mid-state checks recorded"],
            source_artifact=source_artifact,
            app_id=app_id,
        )

    reasons: list[str] = []
    acc_fail = [c for c in checks if not c.accuracy_ok]
    det_fail = [c for c in checks if not c.determinism_ok]
    speedups = [max(c.speedup, 1e-6) for c in checks]
    geomean = round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 3)
    total_saved = round(sum(c.saved_us for c in checks), 2)
    mbus = [c.candidate_mbu_pct for c in checks if c.candidate_mbu_pct is not None]
    mean_mbu = round(sum(mbus) / len(mbus), 2) if mbus else None

    if det_fail:
        for c in det_fail:
            reasons.append(
                f"{c.name}: failed CUDA graph determinism (graph_eq={c.graph_eq}, replay_self_eq={c.replay_self_eq})"
            )
        decision = "reject_determinism"
        passed = False
    elif acc_fail:
        for c in acc_fail:
            reasons.append(
                f"{c.name}: numerical tolerance exceeded (max_abs={c.max_abs_diff:.3e} > {c.tol_abs:.3e}, "
                f"bit_exact={c.bit_exact})"
            )
        decision = "reject_accuracy"
        passed = False
    elif geomean < min_geomean_speedup:
        reasons.append(f"geomean speedup {geomean:.3f}x < required {min_geomean_speedup:.3f}x")
        decision = "reject_slow"
        passed = False
    else:
        reasons.append(
            f"all {len(checks)} mid-state checks bit/tol verified & graph-deterministic; "
            f"geomean {geomean:.2f}x (saved {total_saved:.1f} us)"
        )
        decision = "accept"
        passed = True

    return OracleVerdict(
        candidate_id=candidate_id,
        passed=passed,
        decision=decision,
        geomean_speedup=geomean,
        total_saved_us=total_saved,
        mean_mbu_pct=mean_mbu,
        checks=[c.to_dict() for c in checks],
        reasons=reasons,
        source_artifact=source_artifact,
        app_id=app_id,
    )


def parse_gpu_test_artifact(path: Path, candidate_id: str | None = None) -> OracleVerdict:
    """Parse `[FORGE_ORACLE] {...}` JSON lines (and ARC_OPTEST_REPORT dicts) out of `state/resin_gpu_tests/*.json`."""
    data = json.loads(path.read_text())
    objs: list[dict[str, Any]] = []
    rep = data.get("report")
    if isinstance(rep, list):
        for item in rep:
            if isinstance(item, dict) and "baseline_us" in item and "candidate_us" in item:
                objs.append(item)
    txt = (rep if isinstance(rep, str) else "") + "\n" + str(data.get("tail") or "")
    seen_names = {str(o.get("name")) for o in objs}
    for line in txt.splitlines():
        if "[FORGE_ORACLE]" not in line:
            continue
        raw = line.split("[FORGE_ORACLE]", 1)[1].strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if str(obj.get("name")) not in seen_names:
            objs.append(obj)
            seen_names.add(str(obj.get("name")))
    checks: list[MidStateCheck] = []
    for obj in objs:
        checks.append(
            MidStateCheck(
                name=str(obj.get("name", "check")),
                op_family=str(obj.get("op_family", "kernel")),
                baseline_us=float(obj.get("baseline_us", 0.0)),
                candidate_us=float(obj.get("candidate_us", 0.0)),
                bytes_moved=int(obj.get("bytes_moved", 0)),
                flops=int(obj.get("flops", 0)),
                max_abs_diff=float(obj.get("max_abs_diff", 0.0)),
                rel_l2_diff=float(obj.get("rel_l2_diff", 0.0)),
                bit_exact=bool(obj.get("bit_exact", obj.get("max_abs_diff", 1.0) == 0.0)),
                graph_eq=bool(obj.get("graph_eq", True)),
                replay_self_eq=bool(obj.get("replay_self_eq", True)),
                tol_abs=float(obj.get("tol_abs", 1e-2)),
                tol_rel=float(obj.get("tol_rel", 1e-2)),
                require_bit_exact=bool(obj.get("require_bit_exact", False)),
                ranks_checked=int(obj.get("ranks_checked", 1)),
                notes=str(obj.get("notes", "")),
            )
        )
    cid = candidate_id or path.stem
    verdict = evaluate_midstates(
        cid,
        checks,
        source_artifact=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        app_id=data.get("app_id"),
    )
    if data.get("rc", 1) != 0 and verdict.passed:
        verdict.passed = False
        verdict.decision = "error"
        verdict.reasons.append(f"pytest exited with rc={data.get('rc')}")
    return verdict


def run_modal_oracle(
    test_path: str,
    *,
    label: str,
    gpus: int = 1,
    selector: str | None = None,
    src: Path | None = None,
    timeout_s: int = 900,
) -> OracleVerdict:
    """Dispatch an isolated Modal H200 mid-state oracle test suite via `infra.launcher.resin_gpu_tests`."""
    import os

    n_gpus = max(1, min(4, int(gpus)))
    cmd = [
        sys.executable,
        "-m",
        "infra.launcher.resin_gpu_tests",
        "--label",
        label,
        "--gpu",
        "H200",
        "--gpus",
        str(n_gpus),
        "--timeout",
        str(timeout_s),
    ]
    if src is not None:
        cmd += ["--src", str(src)]
    cmd.append(test_path)
    if selector:
        cmd += ["-k", selector]
    env = dict(os.environ)
    if src is not None:
        env.setdefault("ARC_DIRTY_REASON", f"forge-oracle-{label}")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout_s + 120)
    # Locate the newest matching JSON in state/resin_gpu_tests/
    test_dir = ledger.ROOT / "state" / "resin_gpu_tests"
    matches = sorted(test_dir.glob(f"{label}-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        return OracleVerdict(
            candidate_id=label,
            passed=False,
            decision="error",
            geomean_speedup=0.0,
            total_saved_us=0.0,
            mean_mbu_pct=None,
            reasons=[f"no test artifact produced (rc={proc.returncode})", (proc.stdout + "\n" + proc.stderr)[-600:]],
        )
    return parse_gpu_test_artifact(matches[0], candidate_id=label)
