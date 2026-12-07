"""GPU job: the Qwen4 fused norm and MoE epilogue checks on one H200, and their negative controls.

1. Clean: bench_qwen4_norms.py and bench_qwen4_moe.py (reference parity, captured-graph replay against eager, timing)
   must exit 0.
2. Each plant in PLANTS is applied to a copy of the inputs and the bench that covers it runs with --checks-only; it
   must exit non-zero. Where pytest is installed, the GPU test file runs clean and planted as well (clean must pass,
   planted must fail); where it is not, that is recorded as "pytest": "not installed", never as a pass.
Writes results/summary.json (every run's exit code and output tail) and results/{norms,moe}.json.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = "engine/resin/models/cuda/tests"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# plant -> the kernel family whose bench and test must catch it
PLANTS = {
    "qwen4_rope_partner_index.patch": "norms",
    "qwen4_gated_norm_drops_product_round.patch": "norms",
    "qwen4_moe_swiglu_up_scale_group.patch": "moe",
    "qwen4_moe_combine_drops_slot.patch": "moe",
}
HAS_PYTEST = importlib.util.find_spec("pytest") is not None


def apply_plant(patch: Path, root: Path) -> str:
    """Apply a unified diff of one file: each hunk's old lines must occur exactly once."""
    lines = patch.read_text().splitlines()
    target = next(line[len("+++ b/"):] for line in lines if line.startswith("+++ b/"))
    path = root / target
    text = path.read_text()
    hunks, old, new = [], None, None
    for line in lines:
        if line.startswith("@@"):
            if old is not None:
                hunks.append((old, new))
            old, new = [], []
        elif old is not None and not line.startswith(("---", "+++")):
            tag, body = line[:1], line[1:]
            if tag in (" ", ""):
                old.append(body)
                new.append(body)
            elif tag == "-":
                old.append(body)
            elif tag == "+":
                new.append(body)
            else:
                raise ValueError(f"{patch.name}: unexpected diff line {line!r}")
    if old is not None:
        hunks.append((old, new))
    for old_lines, new_lines in hunks:
        before, after = "\n".join(old_lines) + "\n", "\n".join(new_lines) + "\n"
        if text.count(before) != 1:
            raise ValueError(f"{patch.name}: hunk found {text.count(before)} times in {target}")
        text = text.replace(before, after)
    path.write_text(text)
    return target


def run(argv, cwd=None):
    p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=1500)
    return {"rc": p.returncode, "tail": (p.stdout + p.stderr).strip().splitlines()[-15:]}


def bench(root: Path, family: str, out: Path, checks_only: bool):
    argv = [sys.executable, str(root / TESTS / f"bench_qwen4_{family}.py"), "--out", str(out)]
    return run(argv + (["--checks-only"] if checks_only else []))


def pytest(root: Path, family: str):
    if not HAS_PYTEST:
        return "not installed"
    return run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                str(root / TESTS / f"test_qwen4_{family}.py")], cwd=root)


# Clean-only GPU tests of other kernels that call into these modules (moe_decode's reference uses
# moe.fused_experts_fp8 without a shared expert argument).
CLEAN_ONLY = ("moe_decode",)


def main():
    summary = {"clean": {}, "plants": {}}

    def save():
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    for family in ("norms", "moe"):
        summary["clean"][family] = {"bench": bench(ROOT, family, OUT / f"{family}.json", False),
                                    "pytest": pytest(ROOT, family)}
        save()
    for family in CLEAN_ONLY:
        summary["clean"][family] = {"pytest": pytest(ROOT, family)}
        save()
    for plant, family in PLANTS.items():
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            shutil.copytree(ROOT / "engine", copy / "engine")
            try:
                target = apply_plant(ROOT / TESTS / "plants" / plant, copy)
            except Exception as error:  # noqa: BLE001 - a plant that does not apply is recorded, not skipped
                summary["plants"][plant] = {"applied": False, "error": repr(error)}
                save()
                continue
            summary["plants"][plant] = {
                "applied": target,
                "bench": bench(copy, family, OUT / f"planted_{plant}.json", True),
                "pytest": pytest(copy, family),
            }
        save()

    def caught(result):
        return result == "not installed" or result["rc"] != 0

    clean_ok = all(("bench" not in c or c["bench"]["rc"] == 0)
                   and (c["pytest"] == "not installed" or c["pytest"]["rc"] == 0)
                   for c in summary["clean"].values())
    plants_caught = all(p.get("applied") and p["bench"]["rc"] != 0 and caught(p["pytest"])
                        for p in summary["plants"].values())
    summary["pass"] = clean_ok and plants_caught
    save()
    print(json.dumps(summary, indent=1))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
