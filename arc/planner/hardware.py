"""The hardware catalog: what each accelerator offers a deployment.

Peak numbers are dense (no structured sparsity) vendor datasheet figures. Bandwidths are per GPU and per direction.
`domain` is the scale-up domain: GPUs that share NVLink / Infinity Fabric at full bandwidth (8 on an HGX board or an
MI300-class node, 72 in an NVL72 rack). Beyond the domain, traffic crosses the scale-out network.

Prices: Modal's list price per GPU-hour where Modal sells the part (modal.com/pricing, 2026-12-01); otherwise a market
estimate, and `price_source` says so. The planner reports cost per million tokens from these, never more precisely.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Accelerator:
    name: str
    vendor: str
    arch: str  # hopper | blackwell | cdna3 | cdna4: which kernels exist natively (V4.1's FP4 MoE, sparse attention)
    hbm_gb: float
    hbm_tbs: float  # HBM bandwidth, TB/s
    tflops: dict  # dense peak per dtype: {"bf16": ..., "fp8": ..., "fp4": ...} (TFLOP/s)
    domain: int  # GPUs in one scale-up (NVLink / Infinity Fabric) domain
    scaleup_gbs: float  # per GPU, per direction, inside the domain
    scaleout_gbs: float  # per GPU, per direction, across domains (InfiniBand / RoCE NIC)
    host_gb: float  # host DRAM available per GPU (for a KV tier or host-resident tables)
    host_link_gbs: float  # GPU <-> host, per GPU, per direction (PCIe, or NVLink-C2C on Grace systems)
    usd_per_h: float
    price_source: str
    max_gpus: int  # largest single deployment the planner and the run spec accept

    def peak(self, dtype: str) -> float:
        """Peak TFLOP/s for a GEMM dtype; falls back to the next wider format the part supports."""
        for d in {"fp4": ("fp4", "fp8", "bf16"), "fp8": ("fp8", "bf16"), "bf16": ("bf16",)}.get(dtype, ("bf16",)):
            if self.tflops.get(d):
                return self.tflops[d]
        return self.tflops["bf16"]


MODAL = "Modal list price (modal.com/pricing, 2026-12-01)"
ESTIMATE = "market estimate (not sold on Modal); treat cost figures as indicative"

CATALOG: dict[str, Accelerator] = {a.name: a for a in (
    Accelerator("H100", "nvidia", "hopper", hbm_gb=80, hbm_tbs=3.35, tflops={"bf16": 989, "fp8": 1979}, domain=8,
                scaleup_gbs=450, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=4.29, price_source=MODAL,
                max_gpus=64),
    Accelerator("H200", "nvidia", "hopper", hbm_gb=141, hbm_tbs=4.8, tflops={"bf16": 989, "fp8": 1979}, domain=8,
                scaleup_gbs=450, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=4.99, price_source=MODAL,
                max_gpus=64),
    Accelerator("B200", "nvidia", "blackwell", hbm_gb=180, hbm_tbs=8.0, tflops={"bf16": 2250, "fp8": 4500, "fp4": 9000}, domain=8,
                scaleup_gbs=900, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=7.49, price_source=MODAL,
                max_gpus=64),
    Accelerator("B300", "nvidia", "blackwell", hbm_gb=288, hbm_tbs=8.0, tflops={"bf16": 2250, "fp8": 4500, "fp4": 13500}, domain=8,
                scaleup_gbs=900, scaleout_gbs=100, host_gb=256, host_link_gbs=110, usd_per_h=8.99, price_source=MODAL,
                max_gpus=64),
    Accelerator("GB200-NVL72", "nvidia", "blackwell", hbm_gb=186, hbm_tbs=8.0, tflops={"bf16": 2500, "fp8": 5000, "fp4": 10000},
                domain=72, scaleup_gbs=900, scaleout_gbs=50, host_gb=240, host_link_gbs=225, usd_per_h=8.50,
                price_source=ESTIMATE, max_gpus=72),
    Accelerator("GB300-NVL72", "nvidia", "blackwell", hbm_gb=288, hbm_tbs=8.0, tflops={"bf16": 2500, "fp8": 5000, "fp4": 15000},
                domain=72, scaleup_gbs=900, scaleout_gbs=100, host_gb=240, host_link_gbs=225, usd_per_h=10.50,
                price_source=ESTIMATE, max_gpus=72),
    Accelerator("MI300X", "amd", "cdna3", hbm_gb=192, hbm_tbs=5.3, tflops={"bf16": 1307, "fp8": 2615}, domain=8,
                scaleup_gbs=448, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=3.50, price_source=ESTIMATE,
                max_gpus=64),
    Accelerator("MI325X", "amd", "cdna3", hbm_gb=256, hbm_tbs=6.0, tflops={"bf16": 1307, "fp8": 2615}, domain=8,
                scaleup_gbs=448, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=4.00, price_source=ESTIMATE,
                max_gpus=64),
    Accelerator("MI355X", "amd", "cdna4", hbm_gb=288, hbm_tbs=8.0, tflops={"bf16": 2500, "fp8": 5000, "fp4": 10000}, domain=8,
                scaleup_gbs=538, scaleout_gbs=50, host_gb=256, host_link_gbs=55, usd_per_h=6.00, price_source=ESTIMATE,
                max_gpus=64),
)}

# InferenceX hardware keys -> catalog names
INFX = {"h100": "H100", "h200": "H200", "b200": "B200", "b300": "B300", "gb200": "GB200-NVL72",
        "gb300": "GB300-NVL72", "mi300x": "MI300X", "mi325x": "MI325X", "mi355x": "MI355X"}


def get(name: str) -> Accelerator:
    key = name.upper().replace("_", "-")
    aliases = {"GB200": "GB200-NVL72", "GB300": "GB300-NVL72"}
    key = aliases.get(key, key)
    if key not in CATALOG:
        raise KeyError(f"unknown accelerator {name!r}; choose from {', '.join(CATALOG)}")
    return CATALOG[key]
