"""Run the prompt-path HC tests on one GPU (the job image has no pytest).

Calls, with every parameter the test files list: test_qwen4_hyper.py (prompt-sized graph replay == eager with and
without PDL, Triton vs PyTorch at decode and prompt rows, down projection with and without the padded weight, the
pending chain, pad_projection), test_qwen4_prefill_hc.py (Qwen4TextModel.forward fused vs reference, CPU and GPU; the
breakable prompt graphs of prefill_graphs.py against the eager layer regions, CPU and captured on the GPU) and
the PDL contract of hyper.py's kernels (test_qwen4_moe_decode's ``_pdl_violations``). Each case is reported pass or
fail with its error; the process exits non-zero when any case fails.

    python qwen4_hc_prefill_tests.py --out results/tests.json
"""
import argparse
import contextlib
import importlib
import importlib.util
import json
import re
import sys
import traceback
from pathlib import Path

import numpy  # noqa: F401  (numpy before torch: MKL threading layer vs libgomp)
import torch  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "engine/resin/models/cuda/tests"

try:
    import pytest  # noqa: F401
except ImportError:  # the test modules need only pytest's decorators and importorskip at import
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    @contextlib.contextmanager
    def _raises(expected, match=None):
        try:
            yield
        except expected as error:
            if match is not None and not re.search(match, str(error)):
                raise AssertionError(f"{error!r} does not match {match!r}") from error
        else:
            raise AssertionError(f"did not raise {expected.__name__}")

    shim = type(sys)("pytest")
    shim.mark = _Mark()
    shim.importorskip = importlib.import_module
    shim.raises = _raises
    sys.modules["pytest"] = shim


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    hyper_test = load(TESTS / "test_qwen4_hyper.py", "qwen4_hyper_test_module")
    prefill_test = load(TESTS / "test_qwen4_prefill_hc.py", "qwen4_prefill_hc_test_module")
    moe_test = load(TESTS / "test_qwen4_moe_decode.py", "qwen4_moe_decode_test_module")
    cases = [("pad_projection", hyper_test.test_pad_projection, {})]
    cases += [(f"pending_chain rows={r}", hyper_test.test_pending_chain_matches_reference, {"rows": r}) for r in (1, 3)]
    cases += [
        (f"graph_eq_eager rows={r} pdl={p}", hyper_test.test_prompt_hyper_decode_graph_replay_equals_eager,
         {"rows": r, "pdl": p})
        for r in (65, 300, 2048) for p in (False, True)
    ]
    cases += [
        (f"triton_vs_torch rows={r}", hyper_test.test_triton_matches_torch_at_model_shapes, {"rows": r})
        for r in (1, 5, 16, 64, 65, 300, 8192)
    ]
    cases += [
        (f"down rows={r} pdl={p}", hyper_test.test_down_projection_matches_linear_at_model_shapes, {"rows": r, "pdl": p})
        for r in (1, 3, 16, 17, 64, 65, 4096) for p in (False, True)
    ]
    cases += [(f"prefill_cpu tokens={t}", prefill_test.test_fused_prefill_matches_reference_cpu, {"tokens": t})
              for t in (5, 70)]
    cases += [(f"prefill_gpu tokens={t}", prefill_test.test_fused_prefill_matches_reference_gpu, {"tokens": t})
              for t in (40, 300)]
    cases += [
        ("prefill_buckets", prefill_test.test_prefill_buckets, {}),
        ("layer_regions_cpu", prefill_test.test_layer_regions_match_eager_cpu, {}),
        ("layer_regions_eager_fallbacks", prefill_test.test_layer_regions_eager_when_inactive_or_too_long, {}),
        ("layer_region_graphs_gpu", prefill_test.test_layer_region_graphs_replay_equals_eager_gpu, {}),
        ("layer_regions_deployed_chunk_cpu", prefill_test.test_layer_regions_match_eager_at_deployed_chunk_cpu, {}),
        ("activation_reserve_use", prefill_test.test_activation_reserve_use, {}),
        ("layer_region_graphs_every_bucket_36864_gpu",
         prefill_test.test_layer_region_graphs_every_bucket_at_deployed_chunk_gpu, {}),
    ]
    cases.append(("pdl_contract hyper", lambda: _no_violations(moe_test), {}))
    results = []
    for name, fn, kwargs in cases:
        try:
            fn(**kwargs)
            results.append({"case": name, "pass": True})
        except Exception:  # every failure is reported with its traceback, then the run continues
            results.append({"case": name, "pass": False, "error": traceback.format_exc()[-1500:]})
        print(json.dumps(results[-1]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": results, "failed": sum(not r["pass"] for r in results)}, indent=1))
    sys.exit(1 if any(not r["pass"] for r in results) else 0)


def _no_violations(moe_test):
    problems = moe_test._pdl_violations(moe_test.hyper_ops)
    assert problems == [], problems


if __name__ == "__main__":
    main()
