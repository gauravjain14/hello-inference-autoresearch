# Arc · Neon — v1.0 Release & Engineering Roadmap

**Release:** `v1.0` (`2026-12-06`) · **Live App View:** `http://127.0.0.1:8460/roadmap` · **Benchmark Standard:** Strictly **Arc · Neon vs. vLLM & H200 Hardware Speed of Light (SoL)**.

---

## Shipped in v1.0 (Live & Verified)

| Area | Deliverable | Verified Result |
| :--- | :--- | :--- |
| **Autonomous Bring-Up** | `Qwen/Qwen4-35B-A3B-FP8` from zero engine support (`1× H200`) | Merged `r13`: **`3,071 → 8,654 tok/s/GPU` (`2.82×`)**, `b=16` step **`29.63 → 9.12 ms` (`3.25×` faster)**, `96.97%` GSM8K. Round 14 (`arith-r14-2`, `4f6cd07`) confirmed at **`9,315 tok/s/GPU` (`3.03×`)**, **`164.1 tok/s/u` @ `c=1`** (`6.09 ms` p50 ITL), **`97.19%` GSM8K** — all with **zero SpecDec and 0% prefix cache**. |
| **Frontier Decode SoL** | `DeepSeek-V4.1-Flash` `TP4+EP4` (`4× H200`, `neon-tp4-v13`) | `b=16 @100k`: **`42.47 → 18.35 ms` (`−12.5%` faster than vLLM `20.96 ms`)**; beats vLLM on every decode batch `b=1..16`, `1.40×` vLLM at `c=1`, beats vLLM `p50/p90` interactivity `c=1..8` (`c=8`: `301 vs 260 p50`), `96.66%` GSM8K (`99.47%` vLLM agreement, `0` errors). |
| **Unit Economics** | Autonomous Production Cache, Cost-Basis & Overload Governor (`arc/cache_governor.py`) | Quantifies `$/1M tok` waste & annualized 8×-node cost from live telemetry; interactive control plane on `/deployments` with Z3-gated policy actuation (`AUTO_ENABLE_TIERED_CACHE`, `BUILD_SHARDED_TP_TIERED_CACHE`, `ENABLE_VERIFIED_GDN_STATE_CHECKPOINTING`, `REBALANCE_PREFIX_AFFINITY`, `ALERT_OVERLOAD_AND_SCALE_OUT`). |
| **Formal Safety · Cache & GDN** | Tier 0.5 Formal Proof Gate (`arc/formal_verify.py`, `formal/ArcCacheInvariants.lean`) | **Z3 5.5.0**: **`7/7` unbounded SMT `UNSAT` proofs** + **`2/2` 0-ULP PyTorch GDN/`conv1d`/KV differential proofs** + **`6/6` planted corruption canaries caught** (`0` GPUs, `0%` serving overhead). |
| **Formal Safety · Collectives** | Multi-Rank Collective & Megakernel Reordering Gate (`arc/collective_verify.py`, `formal/ArcCollectiveInvariants.lean`) | **`5/5` Collective/Reordering Z3 `UNSAT` proofs** (`12/12` combined UNSAT) + **Static PTX/Triton Determinism Scanner** + **0-ULP 32-Schedule Reordering Oracle** + **`8/8` planted collective/atomicAdd/scope/RAW canaries caught** (`14/14` combined canaries) in **`~35 ms` CPU** + async Tier 2.5 TensorLean (`arXiv:2612.05654`) hook. |

---

## Published Engineering TODOs (`v1.1` → `v2.0`)

### P0 — Direct Performance & Unit-Economics Multipliers

1. **`P0-1` · Qwen4 `>16`-Row Fused MoE Verify + MTP-2/MTP-3 Speculative Merge**
   - **Bottleneck:** Qwen4's non-speculative step already hits `164 tok/s/u` @ `c=1` and `8,934 tok/s/GPU` @ `c=16`. Working MTP-2 (`acceptance_length = 2.09`, `172 tok/s/u` @ `c=1`, `0.58 s` TTFT) fell off `MAX_DECODE_ROWS=16` during `c=8/16` verify (`24–48` rows).
   - **Target:** Unlock `~1.8–2.1×` decode multiplier → **`15,000+ tok/s/GPU` at `c=16` (surpassing vLLM `14,146` from zero engine support)** & `300+ tok/s/u` at `c=1`.
   - **Formal Gate:** Tier 0.5 `SpecRollbackIdempotence` + `GDNRecurrentAlignment` + 0-ULP rollback oracle + 1,319-Q GSM8K.

2. **`P0-2` · Formally Verified Block-Aligned Hybrid GDN + Causal `conv1d` + QSA Prefix Checkpointing**
   - **Bottleneck:** `0.0%` prefix cache reuse on Qwen4 (vs. vLLM `46.6%`) burns `23.1%` of `c=16` GPU time (`334 ms` prefill steps) because `30/40` layers carry recurrent GDN + `conv1d` states.
   - **Target:** Lift prefix cache hit `0% → 46%+`, cut `c=16` p90 TTFT `1.47 s → <0.45 s`, reduce `$/1M tok` by **`−10.8%`** (`$37.7k/yr` per 8× H200 node).
   - **Formal Gate:** Tier 0.5 `GDNRecurrentAlignment` + `PrefixLineageExactness` + 3/3 GDN/`conv1d` corruption canaries + 0-ULP checkpoint/resume.

3. **`P0-3` · DeepSeek Rank-Local Sharded TP4 CPU Host-Tier KV Offload + Prefill Stall Reduction + 3,600 s `v13` Sweep**
   - **Bottleneck:** `v13` decode (`18.35 ms`) beats vLLM (`20.96 ms`) by `12.5%`, yet `c=16` 3,600 s sits at `0.92×` (`24,417` vs `26,463`, measured on pre-`v13` `v8`) due to `98.2%` KV saturation (`1,708` evictions, `tp_blocks_host_tier`) and `185 ms` prefill chunk stalls (`30.8%` of GPU time).
   - **Target:** Cut evictions `1,708 → <50`, lift cache hit `95.05% → 97.4%+`, reduce `$/1M tok` by **`−14.5%`** (`$50.8k/yr` per 8× H200 node), and push 3,600 s `v13` `c=16` past vLLM's `26,463 tok/s/GPU`.
   - **Formal Gate:** Tier 0.5 `SlabConservation` + `NoUseAfterFree` + `NoWriteDuringDMA` + `TieredValueIdentity` + 1,319-Q GSM8K.

### P1 — Deterministic Correctness for Collectives, Reordering & Production Self-Healing

4. **`P1-1` · End-to-End TensorLean (`arXiv:2612.05654`) Lean 4 PTX Compiler Worker on Async Tier 2.5** *(Tier 0.5 Collective SMT 5/5 UNSAT + Static PTX Scanner + 0-ULP Oracle + Tier 2.5 Hook Shipped!)*
   - **Scope:** Wire the full PTX-to-Lean 4 decompiler worker into the shipped Tier 2.5 eligibility queue (`~40 s` median CPU verification, `0%` serving overhead, run asynchronously only on winning kernels `≥1.03×` at Tier 1).

5. **`P1-2` · Closed-Loop Production Auto-Tiering, Prefix-Affinity Load Balancing & Overload Scale-Out**
   - **Scope:** Wire `cache_governor.py` directly into the serving gateway for consistent-hash prefix-affinity routing, automated host-DRAM KV tier activation (with `≥2`-window hysteresis), and SLO-burn replica autoscaling + `429` admission shedding.

### P2 — Hardware & Architecture Scale

6. **`P2-1` · Blackwell (`B200` / `B300` / `GB200-NVL72`) `SM100` ForgeMegakernel & Zero-Support Frontier Bring-Up**
   - **Scope:** Extend automated scratch-to-SoL bring-up, FP4/FP8 Kernel Factory, and TensorLean PTX verification across Blackwell and NVLink-72 fabrics.
