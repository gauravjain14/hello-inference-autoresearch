"""Run Qwen4 shifted MTP QSA & spec-runner tests on one GPU (no pytest in job image)."""
import argparse
import contextlib
import importlib
import importlib.util
import json
import re
import sys
import traceback
from pathlib import Path

import numpy  # noqa: F401
import torch

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "engine/resin/models/cuda/tests"

try:
    import pytest  # noqa: F401
except ImportError:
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
    shim.fixture = lambda fn: fn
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

    qsa_decode_test = load(TESTS / "test_qwen4_qsa_decode.py", "qwen4_qsa_decode_test")
    qsa_scores_test = load(TESTS / "test_qwen4_qsa_scores.py", "qwen4_qsa_scores_test")
    spec_state_test = load(TESTS / "test_qwen4_spec_state.py", "qwen4_spec_state_test")

    cases = []
    for shift in (0, 1):
        for seed in (0, 1):
            for row in range(len(qsa_decode_test.POSITIONS)):
                cases.append((
                    f"qsa_decode shift={shift} seed={seed} pos={qsa_decode_test.POSITIONS[row]}",
                    qsa_decode_test.test_split_decode_matches_gathered_attention,
                    {"row": row, "seed": seed, "shift": shift},
                ))
        cases.append((
            f"qsa_decode_graph_eq_eager shift={shift}",
            qsa_decode_test.test_graph_replay_matches_eager,
            {"shift": shift},
        ))
        for rows in (1, 16):
            cases.append((
                f"qsa_scores_triton shift={shift} rows={rows}",
                qsa_scores_test.test_triton_matches_torch_at_model_geometry,
                {"rows": rows, "shift": shift},
            ))
        cases.append((
            f"spec_state_verify_scores shift={shift}",
            spec_state_test.test_verify_queries_score_their_own_rows_blocks,
            {"shift": shift},
        ))
    cases.append((
        "qsa_decode_shared_units_shift1",
        qsa_decode_test.test_split_decode_broadcasts_single_unit_row_with_shift,
        {},
    ))
    for rows_case in (
        [(0, 1)],
        [(0, 5)],
        [(3, 4)],
        [(4096, 1)],
        [(0, 1), (7, 3), (0, 4), (2, 1)],
        [(0, 3), (0, 1), (0, 6)],
    ):
        cases.append((
            f"draft_prefill_plan {rows_case}",
            spec_state_test.test_draft_prefill_plan_pairs_stream_at_p_with_token_after,
            {"rows": rows_case},
        ))

    results = []
    for name, fn, kwargs in cases:
        try:
            fn(**kwargs)
            results.append({"case": name, "pass": True})
        except Exception:
            results.append({"case": name, "pass": False, "error": traceback.format_exc()[-1500:]})
        print(json.dumps(results[-1]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": results, "failed": sum(not r["pass"] for r in results)}, indent=1))
    sys.exit(1 if any(not r["pass"] for r in results) else 0)


if __name__ == "__main__":
    main()
