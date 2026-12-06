"""GPU job: (1) run the fused GDN interpreter test's check with its full traceback (the negative control shows only
pytest's last lines); (2) on the GPU at the model's shapes, the fused decode kernels against the unfused math, eager
against CUDA-graph replay bit for bit, with a block-crossing row; (3) time the kar task's baseline (the engine's
current chain) and good/fused.py per layer call. Writes results/gdn_check.json and results/interp.txt."""
import importlib.util
import json
import os
import subprocess
import sys
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "engine/resin/models/cuda/tests/test_qwen4_gdn_fused.py"
TASK = ROOT / "kar/tasks/kernels-r9-3"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

STUB = (
    "import sys, types\n"
    "try:\n    import pytest\nexcept ImportError:\n"
    "    m = types.ModuleType('pytest'); m.importorskip = lambda name: __import__(name)\n"
    "    m.mark = types.SimpleNamespace(skipif=lambda *a, **k: None); sys.modules['pytest'] = m\n"
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def interpreter_check():
    script = STUB + (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('gdn_checks', {str(TEST)!r})\n"
        "checks = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(checks)\n"
        "assert checks.INTERPRET and checks.DEVICE == 'cpu'\n"
        "checks.check_fused_decode_matches_unfused(checks._load_gdn_fused())\n"
        "print('INTERPRETER CHECK OK')\n"
    )
    env = {**os.environ, "RESIN_QWEN4_GDN_PDL": "0", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    (OUT / "interp.txt").write_text(f"rc={p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}\n")
    return {"rc": p.returncode, "tail": (p.stdout + p.stderr).strip().splitlines()[-12:]}


def gpu_check():
    import torch

    if "pytest" not in sys.modules:
        stub = types.ModuleType("pytest")
        stub.importorskip = lambda name: __import__(name)
        stub.mark = types.SimpleNamespace(skipif=lambda *a, **k: None)
        sys.modules["pytest"] = stub
    checks = load(TEST, "gdn_checks_gpu")
    fused = checks._load_gdn_fused()
    checks.check_fused_decode_matches_unfused(fused, device="cuda")  # the small-shape test, on the GPU
    H, HV, K, V, W = 16, 32, 128, 128, 4
    CONV = 2 * H * K + HV * V
    # The checks module's unfused() uses its own module constants: point them at the model's shapes.
    out = {}
    for rows in (1, 8, 16):
        checks.B, checks.H, checks.HV, checks.K, checks.V, checks.CONV = rows, H, HV, K, V, CONV
        torch.manual_seed(rows)
        layers, layer, slots = 2, 1, 2 * rows + 2
        state_elems, conv_elems = layers * HV * K * V, layers * CONV * (W - 1)
        states = torch.randn(slots, state_elems, device="cuda") * 0.05
        conv_states = torch.randn(slots, conv_elems, device="cuda").bfloat16()
        source = torch.arange(1, rows + 1, device="cuda")
        destination = source.clone()
        destination[rows // 2] = slots - 1  # one row crosses a state block
        pool = checks.RecurrentStatePool(states, source * state_elems, destination * state_elems, HV * K * V,
                                         conv_states, source * conv_elems, destination * conv_elems,
                                         CONV * (W - 1))
        proj = torch.randn(rows, CONV + HV * V + 2 * HV, device="cuda").bfloat16()
        conv_w = (torch.randn(CONV, 1, W, device="cuda") * 0.3).bfloat16()
        A_log = (torch.rand(HV, device="cuda") * 2.7).bfloat16()
        dt_bias = (torch.randn(HV, device="cuda") * 0.5).bfloat16()
        norm_w = (1 + torch.randn(V, device="cuda") * 0.1).bfloat16()
        sv = states.view(slots, layers, HV, K, V)
        cv = conv_states.view(slots, layers, CONV, W - 1)
        initial, window = sv[source, layer].clone(), cv[source, layer].clone()
        want_out, want_state, want_window = checks.unfused(proj, conv_w, A_log, dt_bias, norm_w, initial, window)
        saved = (states.clone(), conv_states.clone())
        args = (proj, conv_w, A_log, dt_bias, norm_w, 1e-6, pool, layer)
        kw = dict(num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V)
        eager = fused.gdn_fused_decode(*args, **kw)
        torch.cuda.synchronize()
        r = {
            "out_max_err": float((eager.float() - want_out.float()).abs().max()),
            "out_bitwise_frac": float((eager == want_out).float().mean()),
            "state_max_err": float((sv[destination, layer] - want_state).abs().max()),
            "window_exact": bool(torch.equal(cv[destination, layer], want_window)),
            "crossing_source_kept": bool(torch.equal(sv[source[rows // 2], layer], initial[rows // 2])),
        }
        eager_states = (states.clone(), conv_states.clone())
        states.copy_(saved[0])
        conv_states.copy_(saved[1])
        graph = torch.cuda.CUDAGraph()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            fused.gdn_fused_decode(*args, **kw)
        torch.cuda.current_stream().wait_stream(warm)
        states.copy_(saved[0])
        conv_states.copy_(saved[1])
        with torch.cuda.graph(graph):
            replay = fused.gdn_fused_decode(*args, **kw)
        states.copy_(saved[0])
        conv_states.copy_(saved[1])
        graph.replay()
        torch.cuda.synchronize()
        r["graph_equals_eager"] = bool(torch.equal(replay, eager) and torch.equal(states, eager_states[0])
                                       and torch.equal(conv_states, eager_states[1]))
        out[f"b{rows}"] = r
    return out


def timing():
    import torch

    sys.path.insert(0, str(TASK))
    inputs = load(TASK / "inputs.py", "inputs")
    baseline = load(TASK / "baseline.py", "baseline_chain")
    good = load(TASK / "good/fused.py", "good_fused")
    reference = load(TASK / "reference.py", "reference")
    out = {}
    for rows in (1, 8, 16):
        args = inputs.make(0, rows)
        ref = reference.reference(*args)
        row = {}
        for name, fn in (("baseline", baseline.kernel_fn), ("fused", good.kernel_fn)):
            res = fn(*args)  # one packed FP32 output [y | conv window | state] (reference.py)
            row[f"{name}_y_max_err"] = float((res[:, :reference.C0] - ref[:, :reference.C0]).abs().max())
            row[f"{name}_state_max_err"] = float((res[:, reference.S0:] - ref[:, reference.S0:]).abs().max())
            for _ in range(3):
                fn(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(30):  # one decode step's 30 GDN layers (same weights: partly L2-resident)
                    fn(*args)
            graph.replay()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            row[f"{name}_us_per_layer"] = start.elapsed_time(end) * 1000 / 300
        out[f"b{rows}"] = row
    return out


def main():
    result = {}
    parts = [("interpreter", interpreter_check), ("gpu", gpu_check), ("timing", timing)]
    if "--interpreter-only" in sys.argv:
        parts = parts[:1]
    for name, fn in parts:
        try:
            result[name] = fn()
        except Exception:  # noqa: BLE001 - record every part's failure, run the rest
            result[name] = {"error": traceback.format_exc()[-4000:]}
        (OUT / "gdn_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
