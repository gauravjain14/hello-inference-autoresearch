"""Every engine kernel launched with programmatic dependent launch waits for its predecessor (2026-12-04 audit, the lead
after the knowledge lane's SASS scan of runs/pdl-sass-1204).

A kernel launched with the attribute (Triton launch_pdl, CUDA cudaLaunchAttributeProgrammaticStreamSerialization, CuTe
use_pdl) may start once its predecessor triggers (griddepcontrol.launch_dependents) or exits; only griddepcontrol.wait
orders its reads after the predecessor's writes. Several engine kernels trigger early (DeepSeek's _rope_rows, _swiglu,
_router_select, _k1_main; Humming with use_pdl right after its own wait), so a dependent launched with the attribute and
no wait would read stale inputs. Source only: no GPU, no Triton import."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "engine" / "resin" / "models" / "cuda" / "resin_models_cuda"
WAIT = re.compile(r"\b_?gdc_wait\(\)|griddepcontrol[._]wait")


def _sources() -> dict[Path, str]:
    return {p: p.read_text() for p in sorted(ROOT.rglob("*.py")) if "/upstream/" not in str(p)}


def _pdl_launches(src: str) -> set[str]:
    """Names of the Triton kernels this module launches with PDL: K[grid](..., launch_pdl=..., PDL=..., **<pdl or
    launch options>), cast(Any, K)[grid](...), and DeepSeek's lane_m._launch(K, grid, ...)."""
    out = set()
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "_launch" and node.args and isinstance(node.args[0], ast.Name):
            out.add(node.args[0].id)
            continue
        if not isinstance(f, ast.Subscript):
            continue
        k = f.value
        if isinstance(k, ast.Call) and k.args:  # cast(Any, K)
            k = k.args[-1]
        if not isinstance(k, ast.Name):
            continue
        for kw in node.keywords:
            text = ast.unparse(kw.value)
            if kw.arg in ("launch_pdl", "PDL") or (kw.arg is None and re.search(r"pdl|launch", text, re.I)):
                if not (kw.arg == "PDL" and text == "False"):
                    out.add(k.id)
    return out


def _kernel_bodies(sources: dict[Path, str]) -> dict[tuple[Path, str], str]:
    out = {}
    for p, src in sources.items():
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in node.decorator_list):
                out[(p, node.name)] = ast.get_source_segment(src, node) or ""
    return out


def _resolve(p: Path, name: str, src: str, bodies: dict) -> str | None:
    """The kernel a module launches by this name: its own definition, else the one it imports."""
    if (p, name) in bodies:
        return bodies[(p, name)]
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module and any(a.name == name for a in node.names):
            q = ROOT.parent / (node.module.replace(".", "/") + ".py")
            return bodies.get((q, name))
    return None


def test_every_triton_kernel_launched_with_pdl_waits_for_its_predecessor():
    sources = _sources()
    bodies = _kernel_bodies(sources)
    launched = [(p, k) for p, src in sources.items() for k in _pdl_launches(src)]
    assert {"_router_select", "_swiglu", "_moe_prep", "_combine_scaled", "_k1_combine"} <= {k for _, k in launched}
    missing = []
    for p, k in launched:
        body = _resolve(p, k, sources[p], bodies)
        if body is not None and not WAIT.search(body):
            missing.append(f"{k} ({p.relative_to(ROOT)})")
    assert not missing, f"launched with PDL but never waits for its predecessor: {sorted(missing)}"


def test_every_cuda_and_cute_kernel_launched_with_pdl_waits():
    cu = (ROOT / "inkling2" / "expert_native.cu").read_text()
    for name in re.findall(r"\bLaunch\(\s*(\w+)<", cu):
        body = cu[cu.index(f" {name}(", cu.index("__global__")):]
        body = body[:body.index("\n}\n")]
        assert "griddepcontrol.wait" in body, f"{name} is launched with PDL and never waits"
    for p, src in _sources().items():
        if re.search(r"use_pdl=(True|self\.)", src):
            assert "griddepcontrol_wait()" in src, f"{p.name} launches a CuTe kernel with use_pdl and never waits"


def test_the_guard_flags_a_kernel_launched_with_pdl_that_does_not_wait():
    src = ("import triton\n@triton.jit\ndef _late(x):\n    pass\n\n@triton.jit\ndef _ok(x, PDL: tl.constexpr):\n"
           "    if PDL:\n        gdc_wait()\n\ndef go(x, pdl):\n    _late[(1,)](x, **pdl_launch())\n    _ok[(1,)](x, PDL=pdl)\n"
           "    _late[(1,)](x)\n")
    p = ROOT / "synthetic.py"
    bodies = _kernel_bodies({p: src})
    assert _pdl_launches(src) == {"_late", "_ok"}
    assert [k for k in sorted(_pdl_launches(src)) if not WAIT.search(_resolve(p, k, src, bodies))] == ["_late"]
