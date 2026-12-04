# Deployment planner

Phase 0 of every run, and `POST /v1/plan` (`docs/api.md`). Given a model, a GPU type, a workload and an SLO, it
searches deployments from first principles and recommends four: best latency, best throughput, best cost, and the
default for the SLO. Each comes with a predicted curve across load, a plain-English reason, its trade-offs, and the
calibration evidence for that hardware. It runs on the CPU in 1–4 s.

```
/home/gaurav/anaconda3/bin/python -m arc.planner.validate H200 B300 GB300-NVL72   # picks vs InferenceX's measured best
/home/gaurav/anaconda3/bin/python -m arc.planner.calibrate                         # refit (about 30 s)
/home/gaurav/anaconda3/bin/python -m arc.planner.validate --doc                    # regenerate docs/planner_calibration.md
/home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_planner.py
```

## What it models
| Module | What it does |
|---|---|
| `model.py` | Parses the Hugging Face config: dense or MoE (experts, active, shared), layers, hidden size, attention (MHA, GQA, MLA, sliding window, V4.1's compressed sparse attention), KV bytes per token, precision per tensor group from `quantization_config`, host-resident tables, and the checkpoint's own drafter. |
| `hardware.py` | The catalog: H100, H200, B200, B300, GB200-NVL72, GB300-NVL72, MI300X, MI325X, MI355X. HBM, bandwidth, dense peak FLOPs per dtype, scale-up domain and per-GPU link bandwidth, scale-out bandwidth, host DRAM and host link, $/GPU-hour (Modal list price, or a labelled estimate). |
| `workload.py` | AgentX shapes per concurrency, derived from InferenceX's own points: ISL, OSL, think time, prefix-cache hit. Also fixed ISL/OSL. Prompts are clipped to the model's context window. |
| `config.py` | A deployment: decode side (TP, EP, DP-attention, engine replicas), optional prefill side (PD), optional attention-FFN split, host KV tier, host tables. |
| `cost.py` | Memory per GPU and KV capacity; the decode step (weight and touched-expert reads, KV reads, compute, TP all-reduce, EP all-to-all, fixed overhead); prefill time; the closed-loop operating point (batch fixed point, prefill interference, prefill queueing, prefix-cache thrash when sessions outnumber resident prefixes, host reloads, PD KV transfer); TTFT, interactivity, tok/s/GPU, $/Mtok. |
| `search.py` | Enumerates GPU counts up to the hardware's own size (72 on NVL72); engine sizes up to the scale-up domain; TP, TP+EP, DP-attention+EP and DP-attention with sharded experts; PD splits at 20–50% prefill with every prefill engine size; AFD inside one domain; a host KV tier where HBM runs out. Each layout under vLLM and SGLang (Dynamo when PD). Then picks the four recommendations, preferring fewer GPUs within 3% of the best. |
| `explain.py` | Every sentence comes from the cost model's own numbers at the picked point: which resource binds each phase, memory and sessions, experts touched, why DP-attention or TP, what PD and host tiers buy, and the trade-offs. |
| `calibrate.py` | Fits the efficiency factors to the published and measured points. |
| `api.py` | The `/v1/plan` request and response (lane U's proposed shape, adopted). |

Precision is the checkpoint's, and speculative decoding is fixed at the checkpoint's drafter (V4.1: DSpark, acceptance
3.51). Extra quantization is never assumed.

## Which layout is faster: the step model

`arc/planner/steps.py` predicts how long one prompt takes on each GPU layout, and how many conversations fit in memory.
It was checked against runs on 4x H200 with DeepSeek-V4.1-Flash. CPU only.

```
/home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_planner_layouts.py
```

What it counts that the planner did not count before:

| cost | why it matters |
|---|---|
| GPUs one prompt really uses | ADP4: 1 of 4. CP4: all 4. The old planner gave every layout all 4 |
| 96 ms per prompt per step, whatever the chunk | starting about 4,200 small GPU programs from Python |
| chunk size | a bigger chunk means fewer steps, but each saved conversation point takes more memory |
| memory for saved points | 2 x (chunk + 256) / 128 blocks of 3.24 MB, the engine's own formula |
| full cache copies | CP4 repeats the whole cache on every GPU, so it holds as many conversations as one GPU. ADP4 holds four times that |

### Predicted against measured

Role says what the model had seen.

- `fit`: used to set the model. `held_out` and `feature`: not used.
- `was_blind`: the model was frozen before the number was read. Errors then: +8%, +19%, -1%, -7%. The refit changed the
  model later, so today's errors for these rows are not blind.
- `refit`: the drop rule was set from this run. `refit-test`: the other two AgentX runs, used to check the refit. They had
  already shaped the first formula, so they are a weak test.

The limits were committed before the first fit, by someone who already knew the numbers.

| what | role | measured | predicted | error | limit |
|---|---|---|---|---|---|
| 1 prompt(s) of 100k at once: ADP4, chunk 2,048, lc kernels | fit | 12.5 s | 12.6 | +0.4% | 25% |
| 4 prompt(s) of 100k at once: ADP4, chunk 2,048, lc kernels | fit | 13.9 s | 13.9 | -0.4% | 25% |
| 1 prompt(s) of 100k at once: CP4, chunk 2,048, lc kernels | fit | 7.1 s | 7.1 | +0.0% | 25% |
| 4 prompt(s) of 100k at once: CP4, chunk 2,048, lc kernels | held_out | 27.0 s | 28.2 | +4.6% | 25% |
| 1 prompt(s) of 100k at once: CP4, chunk 8,192, stack kernels | feature | 2.2 s | 2.4 | +4.6% | 25% |
| 4 prompt(s) of 100k at once: CP4, chunk 8,192, stack kernels | feature | 8.4 s | 9.4 | +11.4% | 25% |
| 1 prompt(s) of 100k at once: CP4, chunk 4,096, stack kernels | was_blind | 2.6 s | 3.0 | +11.4% | 25% |
| 4 prompt(s) of 100k at once: CP4, chunk 4,096, stack kernels | was_blind | 9.6 s | 11.8 | +22.4% | 25% |
| decode step, 1 user(s): ADP4, lc kernels | fit | 21.8 ms | 21.8 | -0.0% | 20% |
| decode step, 4 user(s): ADP4, lc kernels | held_out | 23.9 ms | 21.8 | -8.8% | 20% |
| decode step, 1 user(s): CP4, lc kernels | held_out | 22.8 ms | 21.8 | -4.4% | 20% |
| decode step, 4 user(s): CP4, lc kernels | fit | 28.0 ms | 28.0 | +0.0% | 20% |
| decode step, 1 user(s): CP4, stack kernels | fit | 15.0 ms | 15.0 | +0.0% | 20% |
| decode step, 4 user(s): CP4, stack kernels | held_out | 20.9 ms | 19.3 | -7.6% | 20% |
| decode step, 1 user(s): CP4, stack kernels | was_blind | 15.1 ms | 15.0 | -0.4% | 20% |
| decode step, 4 user(s): CP4, stack kernels | was_blind | 20.8 ms | 19.3 | -7.2% | 20% |
| AgentX 16 users: ADP4, chunk 2,048, lc kernels | refit-test | 11,029 tok/s/GPU | 10,755 | -2.5% | 40% |
| AgentX 16 users: CP4, chunk 8,192, stack kernels | refit-test | 6,320 tok/s/GPU | 6,059 | -4.1% | 40% |
| AgentX 16 users: CP4, chunk 4,096, stack kernels | refit | 12,441 tok/s/GPU | 13,328 | +7.1% | 40% |
| size of one saved point, chunk 2,048 | formula | 113.5 MB | 116.8 | +2.9% | 10% |
| size of one saved point, chunk 4,096 | formula | 221.0 MB | 220.6 | -0.2% | 10% |
| size of one saved point, chunk 8,192 | formula | 428.0 MB | 428.2 | +0.0% | 10% |

### When a prediction is too uncertain to trust

The error band is twice the typical error on rows the fit never saw (now 20%). It grows by 25 points for a layout nobody
measured, by 20 for a kernel set nobody measured, and by 10 for each doubling of the chunk outside the measured range.
**A band above 30% is shown but never decides alone.** Today that rules out TP4 and DP2xCP2 (45%).

### What it gets wrong, or does not know

- **AgentX at 16 users was a real miss.** Predicted 21,159 for the 4,096-chunk stack, measured 12,441: 70% too high. The
  refit added four things: conversations dropped because they waited too long, the cost of a prompt's last short step,
  the real prompt size, and one overall correction of 0.83 whose cause is **not known**. Leaving out one run at a time, the
  errors are -4%, -6% and +11%. There are only three runs, and one of them set the drop rule.
- **Four prompts at once** on CP4 comes out high, by 5% to 22%. The refit made the 4,096-chunk rows worse (they were +8% and +19% when the
  model was frozen).
- **The turn after a cached prompt** (0.26 to 0.41 s) is only used for the last-step cost.
- **vLLM on 4 GPUs** (about 4.4 s per 100k prompt) is worked out from another run, not measured, so it is not in the table.
- **Round 3 was a hit on the total:** predicted 14,441, measured 14,626 (-1.3%). But the parts were off and cancelled out.
  It predicted about 4.6 million prompt tokens read again (measured 1.5 million) and a decode step of
  19.3 ms (measured 22.6 ms). Two changes in that run were not in the model.
- **Score of frozen AgentX predictions:** 1 hit, 1 miss, 1 still open (`arc/planner/fixtures/prediction_log.json`). Too few
  to call the model good at AgentX.

## Calibration
Data: 229 points. These are InferenceX's published DeepSeek-V4.1-Flash AgentX points on 9 accelerators
(`data/infx/dsv41flash_benchmarks.json`), lane A's vLLM TP4 c16 on 4x H200, and the launcher proof run's gpt-oss-20b
points (vLLM and Resin, c4, 1x H200). Robust least squares fits log mean TPOT, log p90 interactivity, log p90 TTFT, and
the KV capacity implied by the published KV-cache usage.

Fitted factors (2026-12-02):
- **HBM streaming efficiency**, native formats: Hopper 0.68, Blackwell 1.00, CDNA3 0.65, CDNA4 0.99. Blackwell and
  CDNA4 sit at the 1.0 bound: on those parts the model's other terms are slightly pessimistic.
- **FP4 dequant fallback**: 4.2x on Hopper, 4.4x on CDNA3. This is the time to read V4.1's FP4 experts on parts
  without FP4 tensor cores. It applies only where no tuned dequant kernel serves the format. gpt-oss's MXFP4 has one:
  vLLM's Marlin path runs near native speed on H200.
  - Before this split, one per-architecture efficiency absorbed the penalty (Hopper 0.22) and applied it to every
    model. A BF16 Qwen3-8B on H100 then came out at an implausible 3.6k tok/s/GPU.
- **Fallback sparse attention FLOPs** (V4.1's sparse kernels exist only for Blackwell): 0.21x the dense estimate.
- **Prefill MFU**: Hopper 0.37, Blackwell 0.33, CDNA3 0.88, CDNA4 0.23. The CDNA3 figure is implausibly high; it
  absorbs the lack of a separate prefill-overhead term.
- **Other terms**: decode GEMM efficiency 0.30; fixed step overhead 2.0 ms, scaled per engine (Dynamo+SGLang 0.53x,
  vLLM 1x, SGLang 1.13x, Dynamo+vLLM 1.28x); collective latency 25 µs; EP imbalance 1.13.

Error per hardware: the mean |error| over healthy points (median in brackets). Every point is listed in
`docs/planner_calibration.md`.

| Hardware | Points (collapsed) | tok/s/GPU | tok/s/user p90 | TTFT p90 |
|---|---|---|---|---|
| B200 | 22 (2) | 5.9% (2.5) | 17.1% (14.7) | 43.8% |
| B300 | 31 (1) | 5.0% (3.7) | 16.9% (16.0) | 68.7% |
| GB200-NVL72 | 25 (0) | 2.7% (1.0) | 12.2% (10.9) | 32.9% |
| GB300-NVL72 | 47 (0) | 6.7% (4.3) | 17.6% (18.6) | 106.7% |
| MI355X | 27 (0) | 4.9% (4.7) | 14.7% (17.2) | 111.1% |
| H200 | 29 (1) | 15.1% (9.9) | 51.7% (32.2) | 84.5% |
| H100 | 18 (5) | 79.5% (23.6) | 138.4% (38.5) | 93.1% |
| MI300X | 12 (0) | 9.2% (7.5) | 56.0% (52.1) | 76.5% |
| MI325X | 18 (0) | 15.6% (13.1) | 43.0% (32.7) | 90.8% |

Where the model is wrong:
- **SGLang on Hopper.** The fit over-predicts interactivity by 2.3–5.3x: H100 TP8+EP8 at c4–c20, and H200 TP8 at
  c4–c16. One SGLang engine factor can't describe both SGLang's Blackwell path and its Hopper V4.1 path.
- **vLLM TP8 on MI300X and MI325X at c4–c8.** Interactivity is over-predicted by 1.9–2.6x.
- **p90 TTFT.** The fit is poor everywhere: one fixed TTFT term (0.85 s) is too high at low load and too low near
  saturation. The planner's TTFT is a coarse bound.
- **Collapse.** The model doesn't predict it. Nine published points collapsed: the prefix cache thrashed, or TTFT
  reached minutes. These include H200 vLLM TP4 at c128 (10.5k tok/s/GPU against 49.6k predicted) and H100 SGLang at
  c2–c20. They are listed in the calibration rows and left out of the fit and the means.

A recommendation outside the data carries `extrapolated`, saying why. The causes: an engine never measured on that
hardware, more sessions per GPU than any measured point, a host KV tier where none was measured, an engine size never
measured, or AFD. AFD has no measured deployment anywhere.

## DeepSeek-V4.1-Flash: picks against InferenceX
These use AgentX and the default SLO (p90 TTFT ≤ 3 s, ≥ 30 tok/s/user). "Measured" is InferenceX's best published
point at that interactivity or higher, any engine and layout. "Pred for it" is the planner's prediction for that same
measured config.

| GPU | Planner default for the SLO | Predicted | InferenceX measured best (pred for it) | Extrapolated? |
|---|---|---|---|---|
| H200 | 16x PD 8P:8D, DP-attn8+EP8 decode, host KV, Dynamo+SGLang | 259k tok/s/GPU @ 38 | 65.3k @ 38.9, vLLM TP4 on 4 GPUs, c64 (45.4k, −30%) | yes: Dynamo+SGLang and a host KV tier were never measured on H200, and 64 sessions/GPU is twice the measured maximum |
| H200, in range | 8x TP8, vLLM | 62.3k @ 41 | same | no |
| B300 | 4x PD 2P:2D, DP-attn2+EP2, host KV + host tables, Dynamo+SGLang | 1.09M @ 81 | 828k @ 83.8, Dynamo+vLLM PD on 18 GPUs (835k, +1%) | yes: Dynamo+SGLang never measured on B300 |
| B300, in range | 8x TP8 + host KV, vLLM | 488k @ 36 | | no |
| GB300-NVL72 | 16x PD 8P:8D (DP-attn2+EP2 x4 : DP-attn8+EP8), Dynamo+SGLang | 1.26M @ 139 | 1.25M @ 121.5, Dynamo+SGLang PD 16P:16D on 32 GPUs (1.10M, −12%) | no |

How to read it:
- **GB300.** The pick sits inside measured territory and matches the published best within the fit's error. It uses
  half the GPUs at slightly higher interactivity.
- **B300 and H200.** The picks claim more than anyone measured, and the claims rest on extrapolation.
  - B300: the planner predicts InferenceX's own best B300 point within 1%. Its pick is better only if SGLang's
    Blackwell efficiency, fitted on GB200/GB300, carries over to B300.
  - H200: most of the 4x is cached input tokens from 1,024 sessions that a host-DRAM KV tier keeps resident. V4.1's KV
    is 1.6 kB/token, so a 150k-token prefix reloads in about 4 ms over the host link. Nobody has measured it on H200.
    The planner under-predicts H200 by about 30% at InferenceX's measured points.

These are hypotheses for a run to test, not results.
