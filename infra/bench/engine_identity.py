"""Modal app arc-bench-engine-identity: is one engine commit bit-identical to another, through the serving path?

Each run serves the far-check's prompts with one engine per mode (engine_identity_worker.py) from the engine tree
ARC_RESIN_SRC (a clean worktree at the commit; the image is infra/launcher/resin_app's) on 1x H200 under a launch-class
lease, and keeps every engine's raw prompt logprobs and greedy tokens on the volume (bench/runs/<tag>/engine<n>-<mode>.npz).
`compare` downloads two runs' arrays and writes the record: bit_identical when every prompt position's logprob and every
greedy token is the same.

    ARC_RESIN_SRC=<worktree> python -m infra.bench.engine_identity run <tag> fsl[,fsl_unguarded] [1,6,18] [128]
    python -m infra.bench.engine_identity compare <record.json> <base tag>:<engine> <tag>:<engine> [<tag>:<engine>...]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from infra.launcher import resin_app as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "/opt/bench"
REPO, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"
PROMPTS = "/results/prompts/agentx/thinkingmachines--Inkling-2-Mini-e79cf496ad948e0c.json"  # the far-check's, t16k
ENGINE = {"context": 1048576, "max_batch": 32, "chunk": 8192, "draft_tokens": 7, "gmu": 0.9}  # the far-check's
MAIN = Path("/home/gaurav/Work/Compilers/autoresearch-claude")


app = modal.App("arc-bench-engine-identity")
image = R.image.add_local_dir(HERE, BENCH, ignore=["**/__pycache__", "**/*.pyc"])


@app.function(image=image, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600, volumes=R.VOLUMES)
def identity(tag: str, modes: list[str], lengths: list[int], gen: int) -> dict:
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = {"checkpoint": R._snapshot(REPO, REV), "engine": ENGINE, "prompt_file": PROMPTS, "target": "t16k",
           "lengths": lengths, "gen": gen, "modes": modes, "out_dir": out_dir}
    Path(f"{out_dir}/config.json").write_text(json.dumps(cfg))
    t0 = time.time()
    p = subprocess.Popen([R.VENV_PY, f"{BENCH}/engine_identity_worker.py", f"{out_dir}/config.json"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp",
                         env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}",
                              "PYTHONFAULTHANDLER": "1"})
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        if line.startswith("[identity]"):
            print(line.rstrip()[:2000], flush=True)
    p.wait()
    try:
        summary = json.load(open(f"{out_dir}/summary.json"))
    except (OSError, json.JSONDecodeError):
        summary = None
    R.results_volume.commit()
    return {"tag": tag, "rc": p.returncode, "minutes": round((time.time() - t0) / 60, 2), "summary": summary,
            "tail": "\n".join(lines[-80:])}


def run(tag: str, modes: list[str], lengths: list[int], gen: int) -> int:
    from arc.gpu_lease import gpu_lease
    src = os.environ.get("ARC_RESIN_SRC")
    if not src:
        raise SystemExit("ARC_RESIN_SRC: the engine tree (a clean worktree at the commit)")
    commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", src, "status", "--porcelain", "--", "engine"], capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"{src} has uncommitted engine changes: the run would not be {commit}'s\n{dirty}")
    with gpu_lease(1, f"lane-bench-identity-{tag}", wait_s=4 * 3600, poll_s=15, priority="launch"):
        with modal.enable_output(), app.run():
            res = identity.remote(tag, modes, lengths, gen)
    res.update(commit=commit, src=src, modes=modes, lengths=lengths, gen=gen, prompts=PROMPTS, engine=ENGINE)
    out = MAIN / "state" / f"engine_identity-{tag}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tag", "rc", "minutes", "commit", "summary")}, indent=1))
    return 0 if res["rc"] == 0 else 1


def _arrays(tag: str, engine: str, scratch: Path):
    import numpy as np
    local = scratch / tag / f"{engine}.npz"
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        volume = modal.Volume.from_name("arc-results", version=2)
        with open(local, "wb") as fh:
            for chunk in volume.read_file(f"bench/runs/{tag}/{engine}.npz"):
                fh.write(chunk)
    return dict(np.load(local))


def compare(record: str, base: str, others: list[str]) -> int:
    """Each `tag:engine` against the base, position by position: NaN (the first prompt position) equals NaN."""
    import numpy as np
    scratch = MAIN / "state" / "engine_identity_arrays"
    runs = {tag: json.load(open(MAIN / "state" / f"engine_identity-{tag}.json"))
            for tag in {x.split(":")[0] for x in [base, *others]}}
    btag, bname = base.split(":")
    a = _arrays(btag, bname, scratch)
    pairs, all_same = [], True
    for other in others:
        tag, name = other.split(":")
        b = _arrays(tag, name, scratch)
        prompts = []
        for i in range(sum(k.startswith("lp") for k in a)):
            la, lb, ga, gb = a[f"lp{i}"], b[f"lp{i}"], a[f"gen{i}"], b[f"gen{i}"]
            n = min(la.size, lb.size)
            same_lp = la.size == lb.size and bool(np.array_equal(la, lb, equal_nan=True))
            diff = np.flatnonzero(~((la[:n] == lb[:n]) | (np.isnan(la[:n]) & np.isnan(lb[:n]))))
            first_gen = next((j for j, (x, y) in enumerate(zip(ga.tolist(), gb.tolist())) if x != y), None)
            same_gen = ga.size == gb.size and first_gen is None
            d = np.abs(la[:n] - lb[:n])
            d = d[np.isfinite(d)]
            prompts.append({"prompt_tokens": int(la.size), "positions": [int(la.size), int(lb.size)],
                            "prompt_logprobs_identical": same_lp, "positions_differing": int(diff.size),
                            "first_differing_position": int(diff[0]) if diff.size else None,
                            "max_abs_diff": float(d.max()) if d.size else 0.0,
                            "greedy_tokens": [int(ga.size), int(gb.size)], "greedy_identical": same_gen,
                            "first_differing_token": first_gen})
            all_same &= same_lp and same_gen
        pairs.append({"base": base, "other": other, "base_commit": runs[btag]["commit"],
                      "commit": runs[tag]["commit"], "prompts": prompts,
                      "bit_identical": all(p["prompt_logprobs_identical"] and p["greedy_identical"] for p in prompts)})
    rec = {"base_commit": runs[btag]["commit"], "commit": runs[others[0].split(":")[0]]["commit"],
           # the first pair decides (the base against the commit); further pairs are supporting checks
           "bit_identical": pairs[0]["bit_identical"], "all_pairs_bit_identical": all_same, "pairs": pairs,
           "runs": {t: {k: r.get(k) for k in ("commit", "src", "modes", "lengths", "gen", "prompts", "engine", "minutes",
                                               "summary")} for t, r in runs.items()},
           "written_at": time.strftime("%F %T")}
    lines = []
    for p in pairs:
        lines.append(f"{p['other']} ({p['commit'][:8]}) against {p['base']} ({p['base_commit'][:8]}): "
                     + ("bit-identical" if p["bit_identical"] else "DIFFERENT") + "; "
                     + "; ".join(f"{q['prompt_tokens']} prompt tokens: {q['positions_differing']} positions differ, "
                                 f"greedy {q['greedy_tokens'][1]} tokens " + ("identical" if q["greedy_identical"] else
                                 f"part at {q['first_differing_token']}") for q in p["prompts"]))
    rec["summary"] = " | ".join(lines)
    Path(record).write_text(json.dumps(rec, indent=1))
    print(rec["summary"])
    return 0


def main(argv: list[str]) -> int:
    if argv[0] == "run":
        lengths = [int(x) for x in argv[3].split(",")] if len(argv) > 3 else [1, 6, 18]
        return run(argv[1], argv[2].split(","), lengths, int(argv[4]) if len(argv) > 4 else 128)
    if argv[0] == "compare":
        return compare(argv[1], argv[2], argv[3:])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
