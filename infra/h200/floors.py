"""Roofline floors for one DSpark decode step of DeepSeek-V4.1-Flash on 4x H200 (ADP4/EP4), per DP rank.

Bytes are from the checkpoint's own tensor headers (runs/dsv41-h200/artifacts/lane_a/tensors.json) and the Hopper
stand-in layouts. HBM bandwidth and the BF16 peak come from a bring-up probe result (infra/hwprobe.py) when given,
else H200's datasheet, labelled as such. The step is bandwidth-bound at these batch sizes (FLOPs are reported for
checking).

  python -m infra.h200.floors --conc 16 --context 100000 --draft 5 [--probe runs/<id>/artifacts/hwprobe/hwprobe.json]
"""
from __future__ import annotations

import argparse
import json

DATASHEET = "datasheet peak, not measured"
H200_SHEET = {"hbm_tbs": 4.8, "bf16_tflops": 989.0}  # H200 SXM datasheet: HBM3e 4.8 TB/s, dense BF16
EXPERT_BYTES = 3 * 2304 * 5120 * (0.5 + 1 / 32)          # FP4 + UE8M0/32: 18.80 MB
LAYER_ATTN_FP8 = (1280 + 512) * 5120 + 32768 * 1280 + 5120 * 8192  # wq_a+wkv, wq_b, wo_b (FP8, ~1 B/param)
WO_A_BF16 = 8192 * 4096 * 2                                # Hopper stand-in keeps wo_a in BF16
WO_A_FP8 = 8192 * 4096 * (1 + 1 / 32)                      # checkpoint: FP8 + UE8M0/32 (the hardware floor)
SHARED = 3 * 2304 * 5120                                   # FP8
GATE = 384 * 5120 * 2
HC = 2 * 24 * 20480 * 4                                     # two FP32 HC mix matrices per layer
HEAD = 129280 * 5120 * 2                                    # BF16 vocab head
ENGRAM_WKV = 2 * 25600 * 6144
INDEX_LAYERS_C1, INDEX_LAYERS_C2 = 5, 3                     # layers 20/24/28/32/36 read C1 index keys; 2/8/14 C2


def distinct(picks: float, n: int) -> float:
    return n * (1 - (1 - 1 / n) ** picks)


def hardware(probe: str | None = None) -> dict:
    """{"hbm_tbs", "bf16_tflops"}: each {"value", "source"}, from a probe result file when given, else the datasheet."""
    hw = {k: {"value": v, "source": DATASHEET} for k, v in H200_SHEET.items()}
    if probe:
        p = json.loads(open(probe).read())
        bf16 = (p.get("gemm") or {}).get("bf16") or {}
        if (p.get("hbm") or {}).get("tbs"):
            hw["hbm_tbs"] = {"value": p["hbm"]["tbs"], "source": f"measured ({probe})"}
        if bf16.get("supported") and bf16.get("tflops"):
            hw["bf16_tflops"] = {"value": bf16["tflops"], "source": f"measured ({probe})"}
    return hw


def floors(conc: int, context: int, draft: int, accept: float, ep: int = 4, standin: bool = False,
           hw: dict | None = None) -> dict:
    """conc = total concurrent requests, spread evenly over the 4 attention-DP ranks; the busiest rank sets the step.
    standin=False is the hardware floor for the checkpoint's own bytes (FP8 wo_a); True counts today's stand-ins.
    hw: hardware() (default: the datasheet, labelled)."""
    hw = hw or hardware()
    hbm = hw["hbm_tbs"]["value"] * 1e12  # B/s
    bf16_flops = hw["bf16_tflops"]["value"] * 1e12  # dense
    rows_per_rank = -(-conc // ep)
    v_tok, d_tok = rows_per_rank * (draft + 1), rows_per_rank * draft
    dense_layer = LAYER_ATTN_FP8 + (WO_A_BF16 if standin else WO_A_FP8) + SHARED + GATE + HC
    verify_dense = 40 * dense_layer + 8 * 4096 * 1280 + ENGRAM_WKV + HEAD
    draft_dense = 3 * dense_layer + 5120 * 15360 + HEAD + 2 * 129280 * 256 * 2
    # Expert shards: every rank reads the experts its peers' tokens hit too (EP), so assume all ranks equally loaded.
    all_v, all_d = conc * (draft + 1), conc * draft
    verify_experts = 40 * distinct(all_v * 6, 384) / ep * EXPERT_BYTES
    draft_experts = 3 * distinct(all_d * 3, 128) / ep * EXPERT_BYTES
    # Indexer: stand-in reads every visible key once per query row; an ideal kernel once per request.
    key_bytes = context * 68 * (INDEX_LAYERS_C1 + INDEX_LAYERS_C2 / 2)
    indexer_standin = v_tok * key_bytes
    indexer_ideal = rows_per_rank * key_bytes
    attn_kv = (v_tok + d_tok) * 43 * 640 * 450
    total_ideal = verify_dense + draft_dense + verify_experts + draft_experts + indexer_ideal + attn_kv
    flops = 2 * (v_tok + d_tok) * (13.6e9 + 0.0)  # ~13.6B active params per token (est.)
    return {
        "hardware": hw, "conc": conc, "rows_per_rank": rows_per_rank, "context": context, "draft": draft, "accept_tokens_per_step": accept,
        "GB": {"verify_dense": round(verify_dense / 1e9, 2), "draft_dense": round(draft_dense / 1e9, 2),
               "verify_experts": round(verify_experts / 1e9, 2), "draft_experts": round(draft_experts / 1e9, 2),
               "indexer_keys_ideal": round(indexer_ideal / 1e9, 3),
               "indexer_keys_standin": round(indexer_standin / 1e9, 3), "attention_kv": round(attn_kv / 1e9, 3)},
        "floor_ms": {"dense": round((verify_dense + draft_dense) / hbm * 1e3, 3),
                     "experts": round((verify_experts + draft_experts) / hbm * 1e3, 3),
                     "indexer_ideal": round(indexer_ideal / hbm * 1e3, 3),
                     "total_bandwidth": round(total_ideal / hbm * 1e3, 3),
                     "flops": round(flops / bf16_flops * 1e3, 3)},
        "flops_basis": "~13.6B active parameters per token: an estimate, not read from the checkpoint",
        "floor_tok_s_per_user": round(accept / (total_ideal / hbm), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--context", type=int, default=100000)
    ap.add_argument("--draft", type=int, default=5)
    ap.add_argument("--accept", type=float, default=3.51)
    ap.add_argument("--probe", default=None, help="a bring-up probe result (hwprobe.json); default: the datasheet")
    a = ap.parse_args()
    print(json.dumps(floors(a.conc, a.context, a.draft, a.accept, hw=hardware(a.probe)), indent=1))


if __name__ == "__main__":
    main()
