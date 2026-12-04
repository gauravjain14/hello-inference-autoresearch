# gpt-oss-20b: where Resin's KL k3 of 0.81 against vLLM comes from

**Bottom line.** I found no single bug of the kinds suspected. The ruled-out list below shows how each was tested.
- **The 0.81 is an artifact.** It comes from scoring k3 on the actual token deep in the tail of two long documentation
  prompts. On those prompts gpt-oss is degenerate on *both* engines.
- **There is a real, smaller mismatch on short chats.** Under the user's gate (inside vLLM's own A/B band) it fails,
  because vLLM is bitwise deterministic there, so its band is zero.

Lane P, 2026-12-02.

**Inputs:**
- One oracle: 20 rows, 43,082 scored positions, top-20 logprobs.
  - 18 short chat rows, with prompts of 80-106 tokens and 256-token greedy continuations.
  - Two long rows, `long8k` and `long32k`: 7,049- and 29,486-token prompts of Resin's own docs in one user message.
- vLLM 0.33.0 scored the oracle twice on 1x H200:
  - pass A, sequentially;
  - pass B, on a fresh server with all rows submitted concurrently.
- Resin's gpt_oss runner scored the same token ids (`prompt_target_logprobs`).

**Artifacts:** `runs/lanep-fid/artifacts/{reference,resin}` and the report `runs/lanep-fid/fidelity_report.json`.
Reproduce with:
```
python -m arc.fidelity_report runs/lanep-fid/artifacts/reference runs/lanep-fid/artifacts/resin
```

## Per position class
| class | positions | vLLM A/B: k3 / top-K KL / top-1 | Resin vs vLLM: k3 / top-K KL / top-1 |
|---|---|---|---|
| control (harmony tokens) | 185 | 1e-6 / 5e-6 / 1.000 | 0.016 / 0.018 / 0.984 |
| prompt (short chats) | 1,505 | 0 / 0 / 1.000 | 0.047 / 0.047 / 0.916 |
| long_prompt (2 documents) | 36,521 | 0.015 / 0.030 / 0.993 | **0.958** / 0.028 / 0.913 |
| continuation (vLLM's own text) | 4,871 | 1.4e-5 / 2.7e-4 / 0.999 | 5.7e-4 / 1.1e-3 / 0.980 |

## Evidence
1. **The 0.81 is concentrated.**
   - 99.9% of the k3 sum comes from prompt positions, almost all in the two long documents.
   - 60% comes from positions where vLLM gives the actual token a probability below e^-10.
   - The worst positions sit inside URLs. One is `.../github.com/de`: vLLM e^-22.2, Resin e^-13.7, k3 4,991.
   - On the long documents, mass-weighted top-K KL is **0.028**, against vLLM's own A/B **0.030**. As distributions,
     the two engines differ about as much as vLLM differs from itself when batched.
2. **gpt-oss is degenerate on those documents in both engines.**
   - The top-1 prediction is "…" at 13,474 of 29,486 positions for vLLM, and 13,053 for Resin. "…" never occurs in
     the text.
   - Next-token accuracy is 6.7-11.5% for vLLM and 7.0-11.9% for Resin.
   - Resin's mean log-likelihood of the actual text is slightly *better* in nearly every 2k-token window.
   - k3 on such deep-tail, out-of-distribution tokens says little about serving fidelity.
3. **Ruled out:**
   - **Chat template and tokenization:** both engines see identical ids.
   - **Raw vs post-temperature logprobs, and alignment:** on both sides the actual-token logprob equals the engine's
     own top-K entry for that token, at all 17,994 positions where it appears (max difference 0).
   - **Prefix caching:** off in vLLM, and Resin's scoring requests bypass it (`docs/logprobs.md`).
   - **Prefill chunking and YaRN beyond 4,096 tokens:** there is no boundary pattern. The 2,048-4,095 window is
     affected, and 4,096-6,143 is not.
4. **The real residual is on short chats.**
   - Continuation: |Δlogprob| median 0.0024 nats, p99 0.13, top-1 98%.
   - Prompt text: p99 1.5 nats, top-1 91.6%; 7% of positions differ by more than 0.5 nats.
   - The difference is heavy-tailed: the top 1% of positions carry 34-41% of k3. That pattern fits discrete flips,
     most likely MoE top-4-of-32 routing on uncertain tokens, amplified by a different MXFP4×BF16 accumulation order
     (FlashInfer W4A16 vs vLLM's Hopper MoE path). It is not yet proven. The test is a routing probe that compares
     per-layer expert ids from both engines.
5. **GSM8K:** 0.91 vs 0.93 (n=100). The reference's 95% CI is ±0.05, so this is not significant; the two engines
   give the same answer on 92% of the questions.

## What follows for the gate
- **Positions are split by class.** The long documents get their own `long_prompt` class, so their batch noise no
  longer widens the short-prompt band.
- **Short chats have a zero band.**
  - vLLM's A/B band on short chats is exactly 0 (bitwise deterministic), so *any* engine other than vLLM itself falls
    outside it, by construction.
  - Today Resin's template engine is outside the band in every class except `long_prompt` top-K KL.
  - Under the user's gate as specified, no gpt-oss candidate can be confirmed.
  - The lead needs to decide how to set the slack. One option is a second correct reference: vLLM with a different
    kernel or batch configuration, or SGLang.
- **Leading fix candidate:** routing in FP32 with tie-breaking identical to the reference. This matches item 4 of
  PLAN.md's fidelity protocol, then re-measure.

## Routing probe (2026-12-02 04:45-04:50; $0.5)
Resin scored the same oracle twice more. Each time the routing was changed before CUDA-graph capture
(`ARC_ROUTER_MODE`, `infra/launcher/routing_probe.py`). Results are top-1 agreement on the 18 short rows:

| comparison | control | prompt | continuation |
|---|---|---|---|
| vLLM vs Resin (BF16 router, the default) | 98.1% | 91.6% | 98.0% |
| vLLM vs Resin (FP32 router logits) | 99.4% | 89.5% | 98.2% |
| Resin BF16 router vs Resin FP32 router | 97.5% | **88.8%** | 98.9% |
| Resin default vs BF16 logits + `torch.topk` | 100% | 100% | 100% |

- **Changing only the router's logit precision** moves 11% of Resin's own top-1 tokens on short prompts. That is more
  than the 8.4% gap to vLLM.
  - Routing flips on uncertain prompt tokens are therefore enough, in magnitude, to explain the 92% short-chat top-1.
  - They are not proven to be the only cause: vLLM's router numerics match neither of Resin's.
- **Tie-breaking is not it:** the fused kernel and `torch.topk` route identically on this oracle.
- **An FP32 router** lowers mean top-K KL to vLLM on short rows from 0.0128 to 0.0095 (−25%). Top-1 is mixed, so it is
  a measured fidelity lever, not a proven fix. Under the practical gate it would pass fidelity.
- **Status:** "FP32 router logits for the MoE gate" is in the gpt-oss run's lever list as a proposed fidelity lever (lane arith).
