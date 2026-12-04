"""A deployment layout: how many GPUs, and how the model is split across them.

The fields mirror how serving engines (and InferenceX's recipes) describe a deployment:
  Side         one serving role (co-located, or the prefill or decode side of a PD-disaggregated deployment):
               `engines` independent copies, each spanning `tp` GPUs. With `dp_attention`, each of those GPUs runs
               attention for its own requests (KV is partitioned, never replicated); without it, attention and dense
               layers are tensor-parallel across the engine. `ep` > 1 spreads routed experts over the engine's GPUs
               (all-to-all); `ep` = 1 shards every expert across them instead (all-reduce).
  Config       a decode (or co-located) side, an optional prefill side (PD disaggregation), optional attention-FFN
               disaggregation of the decode side, and where KV and host-resident tables live.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Side:
    tp: int  # GPUs per engine
    engines: int = 1
    ep: int = 1  # expert-parallel degree inside an engine (1 = experts sharded by tensor parallelism)
    dp_attention: bool = False
    cp: int = 1  # context parallelism: one prompt's rows split over this many GPUs (each keeps a full cache copy)

    @property
    def gpus(self) -> int:
        return self.tp * self.engines

    @property
    def request_gpus(self) -> int:
        """GPUs that share ONE prompt's attention work. With attention DP that is one GPU (or the context-parallel
        group's), however many GPUs the engine has."""
        return max(1, self.cp) if self.dp_attention else self.tp

    @property
    def cache_copies(self) -> int:
        """GPUs that each keep their own separate share of the cache inside one engine."""
        return max(1, self.tp // max(1, self.cp)) if self.dp_attention else 1

    def label(self) -> str:
        if self.dp_attention and self.cp > 1:
            core = f"DP-attn{self.tp // self.cp}xCP{self.cp}" + (f"+EP{self.ep}" if self.ep > 1 else "")
        elif self.cp > 1:
            core = f"CP{self.cp}" + (f"+EP{self.ep}" if self.ep > 1 else "")
        elif self.dp_attention:
            core = f"DP-attn{self.tp}" + (f"+EP{self.ep}" if self.ep > 1 else "")
        else:
            core = f"TP{self.tp}" + (f"+EP{self.ep}" if self.ep > 1 else "")
        return core + (f" x{self.engines}" if self.engines > 1 else "")


@dataclass(frozen=True)
class AFD:
    """Attention-FFN disaggregation of the decode side: attention (and KV) on `attn_gpus`, routed experts on
    `ffn_gpus`; micro-batches ping-pong between them so expert reads are shared by a much larger batch."""
    attn_gpus: int
    ffn_gpus: int


@dataclass(frozen=True)
class Config:
    gpu: str
    decode: Side  # the co-located engines, or the decode side under PD disaggregation
    prefill: Side | None = None  # PD disaggregation: a separate prefill side
    afd: AFD | None = None
    host_kv: bool = False  # a host-DRAM KV tier keeps idle sessions' prefixes out of HBM
    host_tables: bool = False  # host-resident tables (V4.1's Engram) live in host memory, not HBM
    chunk: int = 2048  # prompt tokens one step reads
    checkpoint: int | None = None  # tokens between a conversation's saved points (None: one, at its end)
    extra_quant: str | None = None  # quantization beyond the checkpoint's own recipe (labelled, never default)

    @property
    def gpus(self) -> int:
        if self.afd:
            return self.afd.attn_gpus + self.afd.ffn_gpus + (self.prefill.gpus if self.prefill else 0)
        return self.decode.gpus + (self.prefill.gpus if self.prefill else 0)

    @property
    def disaggregated(self) -> bool:
        return self.prefill is not None

    def label(self) -> str:
        if self.afd:
            core = f"AFD {self.afd.attn_gpus} attn + {self.afd.ffn_gpus} FFN"
        else:
            core = self.decode.label()
        if self.prefill:
            core = f"PD {self.prefill.gpus}P[{self.prefill.label()}] : {self.decode.gpus if not self.afd else self.afd.attn_gpus + self.afd.ffn_gpus}D[{core}]"
        tiers = [x for x, on in (("host KV", self.host_kv), ("host tables", self.host_tables)) if on]
        return f"{self.gpus}x {self.gpu} {core}" + (f" ({', '.join(tiers)})" if tiers else "") + \
            (f" [+{self.extra_quant}, beyond the checkpoint]" if self.extra_quant else "")

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


def from_infx_row(row: dict, gpu: str) -> Config:
    """The layout an InferenceX run used (its recipe fields), for calibration."""
    dec = Side(tp=row["decode_tp"], engines=max(1, row.get("decode_num_workers") or 1), ep=row.get("decode_ep") or 1,
               dp_attention=bool(row.get("decode_dp_attention")))
    if not row.get("disagg"):
        engines = max(1, row["num_decode_gpu"] // max(1, row["decode_tp"]))
        return Config(gpu=gpu, decode=Side(tp=row["decode_tp"], engines=engines, ep=row.get("decode_ep") or 1,
                                           dp_attention=bool(row.get("decode_dp_attention"))),
                      host_kv=row.get("offload_mode") == "on")
    pre = Side(tp=row["prefill_tp"], engines=max(1, row.get("prefill_num_workers") or 1),
               ep=row.get("prefill_ep") or 1, dp_attention=bool(row.get("prefill_dp_attention")))
    return Config(gpu=gpu, decode=dec, prefill=pre, host_kv=row.get("offload_mode") == "on")
