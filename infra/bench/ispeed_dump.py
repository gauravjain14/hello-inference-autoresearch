"""Which tile shapes does the expert kernel library pick on this machine, and which library version is installed?"""
import argparse
import json
import os
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out = {}
    try:
        import importlib.metadata as md
        import torch
        torch.cuda.set_device(0)
        sys.path.insert(0, "/opt/arc/models_cuda")
        from resin_models_cuda import humming_moe as H
        import humming
        out["version"] = md.version("humming-kernels")
        out["device"] = [torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).multi_processor_count]
        E = 128
        for name, n, k in (("w13", 2304, 2304), ("w2", 2304, 1152)):
            w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device="cuda")
            sc = torch.randint(40, 70, (E, n, k // 16), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
            for bi in (False, True):
                g = H.HummingExpertGemm(w.clone(), sc.clone(), weight_format="nvfp4", global_scale=torch.full((E,), 0.01, device="cuda"),
                                        batch_invariant=bi, stream_k=False)
                out[f"{name}_{'invariant' if bi else 'tuned'}"] = [
                    [a, b, {k: v for k, v in c.items() if k in ("block_shape", "warp_shape", "num_stages", "num_ctas_per_sm",
                                                                "mma_type", "use_tma", "use_warp_spec")}] for a, b, c in g.tuning]
                out["config"] = str(g.config)[:600]
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:1500]
        out["traceback"] = traceback.format_exc()[-2500:]
    json.dump(out, open(cfg["out"], "w"), indent=1, default=str)
    for k, v in out.items():
        print(f"[ispeed] dump {k}: {json.dumps(v)[:1800]}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
