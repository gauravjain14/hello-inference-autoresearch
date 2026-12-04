"""What one model's engine start imports (the owner's question, 2026-12-04): for each model family, a fresh Python in the
engine image imports what resin_worker imports before create_runner, then the family's runner module (the import
create_runner makes), under -X importtime. Reports the wall time of each stage, every module loaded, the modules of
other model packages and the shared libraries among them, and the slowest imports. CPU only (no GPU, no weights).

    python kar/bench/import_footprint.py OUT.json        (locally: runs it on Modal CPU in the engine image)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

from infra.launcher import resin_app  # noqa: E402

image = resin_app.image.add_local_python_source("infra")
app = modal.App("arc-import-footprint")
FAMILIES = {"inkling2": "resin_models_cuda.inkling2.cuda", "deepseek_v41": "resin_models_cuda.deepseek_v41.cuda"}
PROBE = r'''
import json, sys, time
t0 = time.perf_counter()
import torch, triton
t1 = time.perf_counter()
sys.path.insert(0, "/opt/arcl")
from deploy.models import create_recipe, create_runner, get_model, prepare_runtime
from resin import Engine, SamplingParams, SchedulerConfig
from resin.server import HttpServer
from tokenizers import Tokenizer
import kernel_slots
t2 = time.perf_counter()
before = set(sys.modules)
import importlib
importlib.import_module(sys.argv[1])
t3 = time.perf_counter()
print("@@" + json.dumps({"torch_triton_s": t1 - t0, "worker_s": t2 - t1, "runner_s": t3 - t2,
                         "modules": sorted(sys.modules), "runner_added": sorted(set(sys.modules) - before)}))
'''


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800)
def footprint() -> dict:
    out = {}
    for fam, mod in FAMILIES.items():
        for attempt in ("cold", "warm"):  # cold: first import in this container (bytecode and caches written)
            p = subprocess.run([resin_app.VENV_PY, "-X", "importtime", "-c", PROBE, mod], capture_output=True,
                               text=True, timeout=900)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("@@")), None)
            res = json.loads(line[2:]) if line else {"error": (p.stdout + p.stderr)[-4000:]}
            rows = []
            for ln in p.stderr.splitlines():  # import time: self [us] | cumulative | imported package
                if ln.startswith("import time:") and "|" in ln and "self [us]" not in ln:
                    self_us, cum_us, name = [x.strip() for x in ln[len("import time:"):].split("|")]
                    rows.append((int(cum_us), int(self_us), name.strip()))
            res["importtime_top"] = sorted(rows, reverse=True)[:40]
            res["importtime_self_top"] = sorted(rows, key=lambda r: -r[1])[:25]
            out[f"{fam}_{attempt}"] = res
    return out


def main() -> None:
    dest = Path(sys.argv[1])
    with modal.enable_output(), app.run():
        res = footprint.remote()
    models = {"inkling2", "deepseek_v41", "gpt_oss", "glm5_3_flash", "gemma4", "qwen3_5"}
    summary = {}
    for key, r in res.items():
        if "modules" not in r:
            summary[key] = r
            continue
        fam = key.rsplit("_", 1)[0]
        mods = r["modules"]
        pkg = [m for m in mods if m.startswith("resin_models_cuda.")]
        summary[key] = {
            "seconds": {k: round(r[k], 2) for k in ("torch_triton_s", "worker_s", "runner_s")},
            "modules_total": len(mods), "resin_models_cuda_modules": len(pkg),
            "other_model_packages": sorted({m.split(".")[1] for m in pkg if m.split(".")[1] in models - {fam}}),
            "other_model_modules": [m for m in pkg if m.split(".")[1] in models - {fam}],
            "shared_resin_models_cuda": [m for m in pkg if m.split(".")[1] not in models],
            "resin_models_modules": [m for m in mods if m.startswith("resin.models.")],
            "libraries": sorted({m.split(".")[0] for m in mods} & {
                "flash_attn", "flashinfer", "deep_gemm", "flash_mla", "tilelang", "cutlass", "humming", "vllm",
                "deep_select", "sgl_kernel", "triton", "transformers", "tvm", "cuda", "quack", "nvidia"}),
            "runner_added_count": len(r["runner_added"]),
            "importtime_top": r["importtime_top"][:25], "importtime_self_top": r["importtime_self_top"][:15]}
    dest.write_text(json.dumps({"summary": summary, "raw": res}, indent=1))
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
