# Arc · Neon — v1.0 Launch & Engineering Roadmap

**Release:** `v1.0` (`2026-12-07`) · **Live App View:** `http://127.0.0.1:8460/roadmap` · **Benchmark Standard:** Strictly **Arc · Neon vs. vLLM & H200 Hardware Speed of Light (SoL)** — 100% measured H200 telemetry, zero modeled bars.

---

## Shipped in v1.0 (Live & Verified on NVIDIA H200)

| Area | Deliverable | Strictly Measured H200 Result |
| :--- | :--- | :--- |
| **Qwen4 · Zero Support → Clean Sweep** | `Qwen/Qwen4-35B-A3B-FP8` (`1× H200`, `TP1`, `turbo-v5` + autonomous bring-up) | **21/21 sweep over vLLM** (`0` errors, `0` evictions, `99.5%` graphed prefills): **`c=16: 17,612.8 tok/s`** (**+24.5%** vs vLLM `14,146.4`, **`5.74×`** over scratch `v0`), **`114.46 p90 / 129.89 p50`** (**+21.2% / +25.0%**), **`41 ms` p50 / `61 ms` p90 TTFT** (**2.83× faster**); **`c=8: 12,864.3`** (**+24.6%**), **`160.78 p90 / 190.68 p50`**, **`31 ms` TTFT** (**3.65× faster**); **`c=1: 2,990.9`** (**+6.3%**), **`339.36 p90 / 358.15 p50`**, **`81 ms` TTFT**; **GSM8K `97.04%`** (`+0.07 pts` vs `96.97%`). |
| **DeepSeek · Official 3,600 s Win** | `DeepSeek-V4.1-Flash` (`4× H200`, `TP4+EP4`, `1M ctx`, `neon-tp4-v15`) | Official `3,600 s` `--fresh` `c=16` AgentX (`2,520` reqs, `0` errors): **`26,788.5 tok/s/GPU`** (**+1.23%** over vLLM `26,463.2`), **`199.69 p50 tok/s/u`** (**+5.8%** over `188.68`), **`205 ms` p50 TTFT** (**-25.5% / 1.34× faster** than `275 ms`), **`5.01 ms` p50 ITL** (vs `5.30 ms`), **`35.23M` peak HBM cached tokens** (`6.2×` `v14`, `1.76×` vLLM), **`b=16 @ 100K: 18.31 ms`** (**-12.6%** vs `20.96 ms`), **GSM8K `96.66%`** (`0.00 pts`). |
| **Per-Target Compiler (`targets/`)** | Copy-over-couple self-contained targets + validated `policy.py` invariants | `targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/` & `targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/` (`2/2` policies valid, `0` violations, zero cross-target coupling, plus 5-primitive Autoresearcher Generalization Blueprint). |
| **Unit Economics Governor** | Autonomous Production Cache, Cost-Basis & Overload Governor (`arc/cache_governor.py`) | Live `$/1M tok` waste quantification, Z3-gated interactive policy actuation, and 5-regime overload hysteresis simulator on `/deployments`. |
| **Formal Safety · Cache & GDN** | Tier 0.5 Formal Proof Gate (`arc/formal_verify.py`, `formal/ArcCacheInvariants.lean`) | **Z3 5.5.0**: **`7/7` unbounded SMT `UNSAT` proofs** + **`2/2` 0-ULP PyTorch GDN/`conv1d`/KV differential proofs** + **`6/6` planted corruption canaries caught** (`0` GPUs, `0%` serving overhead). |
| **Formal Safety · Collectives** | Multi-Rank Collective & Megakernel Reordering Gate (`arc/collective_verify.py`, `formal/ArcCollectiveInvariants.lean`) | **`5/5` Collective/Reordering Z3 `UNSAT` proofs** (`12/12` combined UNSAT) + **Static PTX/Triton Determinism Scanner** + **0-ULP 32-Schedule Reordering Oracle** + **`8/8` planted canaries caught** (`14/14` combined) in `~35 ms` CPU + async Tier 2.5 TensorLean (`arXiv:2612.05654`) hook. |

---

## Published Engineering TODOs (`v1.1` → `v2.0`)

### P0 — Autoresearcher Generalization & Full-Spectrum Scale

1. **`P0-1` · Distill Qwen4 `turbo-v5` Destination Blueprint into Autonomous Discovery**
   - Encode the 5 verified compiler primitives (coupled recurrent/KV state checkpointing + `gmu` sizing, full-batch SpecDec `k=2`, CUDA-graphed short/chunk prefill + mixed-batch partitioning, multi-projection GEMM fusion + compact graph width buckets, and Tier 0.5 formal gates) into autonomous search templates so any new hybrid recurrent + attention MoE converges past `>1.15×` vLLM hands-free.
2. **`P0-2` · Automated CUDA-Graph Prefill Chunk Synthesis Across Hybrid Architectures**
   - Generalize padded short-tail (`T <= 16`) + dense chunk (`T = 2048`) CUDA graph capture and partitioned mixed-batch dispatch to eliminate `95%+` of eager Python prefill launch overhead across arbitrary hybrid models.
3. **`P0-3` · DeepSeek `neon-tp4-v15` Multi-Concurrency Sweep (`c=1..16`) + Hybrid HBM Window-Publish + 100 GiB Host-DRAM Spill**
   - Combine `v15`'s `35.23M`-token HBM window-publish with `v14`'s `100 GiB` Replicated TP4 Host-DRAM KV tier to eliminate even late-hour HBM evictions and lift `p90` interactivity past `120+ tok/s/u` on multi-million-token agent fleets.

### P1 — Deterministic Correctness & Self-Healing Production Fleet

4. **`P1-1` · End-to-End TensorLean (`arXiv:2612.05654`) Lean 4 PTX Compiler Worker on Async Tier 2.5**
   - Wire the full PTX-to-Lean 4 decompiler worker into the shipped Tier 2.5 eligibility queue (`~40 s` median CPU proof, `0%` serving overhead, run asynchronously on winning kernels `>= 1.03×`).
5. **`P1-2` · Closed-Loop Production Auto-Tiering, Prefix-Affinity Load Balancing & Overload Autoscaler**
   - Wire `cache_governor.py` directly into gateway consistent-hash prefix routing, automated host-DRAM KV tier activation (`>= 2`-window hysteresis), and SLO-burn replica autoscaling + `429` admission shedding.

### P2 — Hardware & Architecture Scale

6. **`P2-1` · Blackwell (`B200` / `B300` / `GB200-NVL72`) `SM100` ForgeMegakernel & Zero-Support Frontier Bring-Up**
   - Extend automated scratch-to-SoL bring-up, FP4/FP8 Kernel Factory, and TensorLean PTX verification across Blackwell and NVLink-72 fabrics.
