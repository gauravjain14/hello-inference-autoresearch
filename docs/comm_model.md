# Communication cost per layout, calibrated, and DeepSeek's layouts ranked

Built by `arc/planner/comm_model.py` (`python -m arc.planner.comm_model`). Model per collective call: latency + bus bytes / bus bandwidth; overlap none (measured); skew = sigma x the experts' time (measured routing imbalance). All numbers: `runs/analysis/comm_model.json`.

## Calibration against profile B-1 (CP4 x EP4, frozen-1203, every rank)

Prior (before the fit): 12.0 us + bytes / 322 GB/s (prior: 12.0 us (planner assumption) + probe allreduce 4 GPUs, 1..16 MB). Fitted: 11.192 us + bytes / 204 GB/s (fitted to profile B-1 (D2, D4): in-graph NCCL AllReduce RING_LL). Sigma (skew / experts' time): 0.348.

| scenario | users, context | calls/step pred / meas | bytes per call (engine) / (accounting assumed) | transfer us/call: meas / prior / fitted | bus GB/s with engine bytes / accounting bytes | skew ms meas / pred | hidden ms meas / assumed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 1, 512 | 43 / 43.0 | 122,880 / 20,480 | 12.08 / 12.57 / 12.09 | 15.1 / 2.5 | 0.8236 / 0.7952 | 0.0003 / 0.0 |
| D2 (fit) | 1, 100,000 | 43 / 41.925 | 122,880 / 20,480 | 12.09 / 12.57 / 12.09 | 15.1 / 2.5 | 0.7936 / 0.7844 | 0.0002 / 0.0 |
| D3 | 32, 512 | 43 / 41.925 | 3,932,160 / 655,360 | 39.74 / 30.11 / 39.81 | 146.7 / 24.7 | 2.978 / 4.2332 | 0.0 / 0.0 |
| D4 (fit) | 32, 100,000 | 43 / 41.925 | 3,932,160 / 655,360 | 39.8 / 30.11 / 39.81 | 146.5 / 24.7 | 3.2582 / 3.2966 | 0.0 / 0.0 |

The B-1 accounting's 655,360 bytes and 24.7 GB/s at 32 users assumed one row per user (batch x 5,120 x 4). A decode step verifies drafts + 1 = 6 rows per user, so the message is 3,932,160 bytes and the bus moved about 148 GB/s; the Dec 3 one-user profile already showed 6 rows x 5,120 x 4 = 122,880 bytes (arc/planner/fixtures/nccl_profile_1203.json).

## Checks on steps the fit did not use

| what | predicted ms | measured ms | error | source |
| --- | --- | --- | --- | --- |
| CP4 x EP4, 1 user decoding at 100k cached (frozen engine ec2156a) | 14.568 | 14.088 | 3.4% | runs/dsv41-h200/ledger/stack.jsonl line 6 (decode1) |
| CP4 x EP4, 4 users decoding at 100k cached (frozen engine ec2156a) | 20.682 | 20.483 | 1.0% | runs/dsv41-h200/ledger/stack.jsonl line 6 (decode4) |
| CP4 x EP4, 16 users (frozen-1203 in the product's job, 4,096-token prompts) | 40.879 | 42.4 | -3.6% | infra/launcher/deepseek_v41.json frozen-1203 proof_b decode_step_ms_16_users |

same commit da198d5, 100k prompt: DP4 x EP4 vs CP4 x EP4 (older engine than the fit): measured DP4 / CP4 step ratio {'1': 0.9565, '4': 0.8542} (1 and 4 users); predicted {'1': 1.0354, '4': 0.8514}. Source: runs/dsv41-h200/ledger/stack.jsonl line 1 (layout_bench adp4-lc, cp4-lc).

## The layouts ranked by predicted decode step (100k context, equal decode batch)

| load (users) | batch | CP4 x EP4 | DP4 x EP4 (DP attention) | DP2 x CP2 x EP4 | CP4 x expert-TP4 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | #2 14.6 ms | #3 15.1 ms | #4 15.3 ms | #1 13.8 ms |
| 2 | 2 | #4 16.7 ms | #2 16.0 ms | #3 16.2 ms | #1 15.7 ms |
| 4 | 4 | #4 20.7 ms | #1 17.6 ms | #2 19.1 ms | #3 19.3 ms |
| 8 | 8 | #4 27.9 ms | #1 21.3 ms | #2 24.1 ms | #3 25.9 ms |
| 16 | 16 | #4 40.3 ms | #1 26.5 ms | #2 32.1 ms | #3 37.6 ms |
| 32 | 32 | #4 61.4 ms | #1 33.4 ms | #2 44.3 ms | #3 58.2 ms |
| 64 | 32 | #4 61.4 ms | #1 33.4 ms; 64 users: 43.8 (extrapolated) | #2 44.3 ms; 64 users: 65.3 (extrapolated) | #3 58.2 ms |
| 128 | 32 | #4 61.4 ms | #1 33.4 ms; 128 users: 63.5 (extrapolated) | #2 44.3 ms; 64 users: 65.3 (extrapolated) | #3 58.2 ms |

Engine: CP4 x EP4: runs; DP4 x EP4 (DP attention): runs; DP2 x CP2 x EP4: runs; CP4 x expert-TP4: not a named layout; the replicated all-reduce path requires expert_tp = 1 (deepseek_v41/experts.py, cp_moe_reduce condition).

## Predictions with kill conditions (the app tests them with the profile phase on each layout)

Band: the current layout's worst error on steps it was not fitted to: 3.6% (at least 10%); twice that for a layout with an unmeasured transport or expert split.

| id | predicted | kill if | test | claim |
| --- | --- | --- | --- | --- |
| layout/dsv41-h200x4/cp4-etp4/decode-1u-100k | 13.815 | measured outside 11.05..16.58 ms | the profile phase's decode scenario (1 user, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 1, 'expert_tp': 4}; the engine job does not start it today: not a named layout; the replicated all-reduce path requires expert_tp = 1 (deepseek_v41/experts.py, cp_moe_reduce condition) | CP4 x expert-TP4 decodes 1 user at 100k in 13.8 ms, 5.2% below CP4 x EP4's 14.6 ms |
| layout/dsv41-h200x4/cp4-ep4/decode-1u-100k | 14.568 | measured outside 13.11..16.02 ms | the profile phase's decode scenario (1 user, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 4} |  |
| layout/dsv41-h200x4/dp4-ep4/decode-1u-100k | 15.083 | measured outside 12.07..18.1 ms | the profile phase's decode scenario (1 user, 100k prompt) on layout {'attn_dp': 4, 'cp': 1, 'ep': 4} | DP4 x EP4 (DP attention) decodes 1 user at 100k in 15.1 ms, 3.5% above CP4 x EP4's 14.6 ms |
| layout/dsv41-h200x4/dp2-cp2-ep4/decode-1u-100k | 15.318 | measured outside 12.25..18.38 ms | the profile phase's decode scenario (1 user, 100k prompt) on layout {'attn_dp': 2, 'cp': 2, 'ep': 4} | DP2 x CP2 x EP4 decodes 1 user at 100k in 15.3 ms, 5.1% above CP4 x EP4's 14.6 ms |
| layout/dsv41-h200x4/dp4-ep4/decode-4u-100k | 17.609 | measured outside 14.09..21.13 ms | the profile phase's decode scenario (4 users, 100k prompt) on layout {'attn_dp': 4, 'cp': 1, 'ep': 4} | DP4 x EP4 (DP attention) decodes 4 users at 100k in 17.6 ms, 14.9% below CP4 x EP4's 20.7 ms |
| layout/dsv41-h200x4/dp2-cp2-ep4/decode-4u-100k | 19.124 | measured outside 15.3..22.95 ms | the profile phase's decode scenario (4 users, 100k prompt) on layout {'attn_dp': 2, 'cp': 2, 'ep': 4} | DP2 x CP2 x EP4 decodes 4 users at 100k in 19.1 ms, 7.5% below CP4 x EP4's 20.7 ms |
| layout/dsv41-h200x4/cp4-etp4/decode-4u-100k | 19.303 | measured outside 15.44..23.16 ms | the profile phase's decode scenario (4 users, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 1, 'expert_tp': 4}; the engine job does not start it today: not a named layout; the replicated all-reduce path requires expert_tp = 1 (deepseek_v41/experts.py, cp_moe_reduce condition) | CP4 x expert-TP4 decodes 4 users at 100k in 19.3 ms, 6.7% below CP4 x EP4's 20.7 ms |
| layout/dsv41-h200x4/cp4-ep4/decode-4u-100k | 20.682 | measured outside 18.61..22.75 ms | the profile phase's decode scenario (4 users, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 4} |  |
| layout/dsv41-h200x4/dp4-ep4/decode-32u-100k | 33.423 | measured outside 26.74..40.11 ms | the profile phase's decode scenario (32 users, 100k prompt) on layout {'attn_dp': 4, 'cp': 1, 'ep': 4} | DP4 x EP4 (DP attention) decodes 32 users at 100k in 33.4 ms, 45.5% below CP4 x EP4's 61.4 ms |
| layout/dsv41-h200x4/dp2-cp2-ep4/decode-32u-100k | 44.254 | measured outside 35.4..53.1 ms | the profile phase's decode scenario (32 users, 100k prompt) on layout {'attn_dp': 2, 'cp': 2, 'ep': 4} | DP2 x CP2 x EP4 decodes 32 users at 100k in 44.3 ms, 27.9% below CP4 x EP4's 61.4 ms |
| layout/dsv41-h200x4/cp4-etp4/decode-32u-100k | 58.21 | measured outside 46.57..69.85 ms | the profile phase's decode scenario (32 users, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 1, 'expert_tp': 4}; the engine job does not start it today: not a named layout; the replicated all-reduce path requires expert_tp = 1 (deepseek_v41/experts.py, cp_moe_reduce condition) | CP4 x expert-TP4 decodes 32 users at 100k in 58.2 ms, 5.2% below CP4 x EP4's 61.4 ms |
| layout/dsv41-h200x4/cp4-ep4/decode-32u-100k | 61.375 | measured outside 55.24..67.51 ms | the profile phase's decode scenario (32 users, 100k prompt) on layout {'attn_dp': 1, 'cp': 4, 'ep': 4} |  |
| comm/dsv41-h200x4/cp4-ep4/allreduce-1u | 0.5197 | measured outside 0.416..0.624 ms, or calls per step not 42-43 | the next all-rank profile of the current layout (comm accounting) |  |
| comm/dsv41-h200x4/cp4-ep4/skew-1u | 0.784 | measured skew / experts' time outside 0.25..0.45 | the next all-rank profile of the current layout (comm accounting) |  |
| comm/dsv41-h200x4/cp4-ep4/allreduce-32u | 1.7119 | measured outside 1.370..2.054 ms, or calls per step not 42-43 | the next all-rank profile of the current layout (comm accounting) |  |
| comm/dsv41-h200x4/cp4-ep4/skew-32u | 3.297 | measured skew / experts' time outside 0.25..0.45 | the next all-rank profile of the current layout (comm accounting) |  |

## The loop: the run measures the decisive prediction itself

The plan phase writes this ranking into the run's `artifacts/parallelism.json` and records `layouts_ranked`. Its profile phase then runs a layout A/B before its own jobs (`orchestrator.layout_ab`), if the ranking has a layout that meets all of these:

- the engine runs it;
- it is predicted to beat the best known step at the same users (the current layout's, or any measured one) by more than its band (`decisive`).

The A/B is two profile jobs on one engine:

1. the prediction's decode scenario on the candidate layout;
2. the same scenario on the current layout.

The run records the A/B's verdict as `layout_verdict`: the prediction held or was killed, and the candidate was faster than the current layout on the same engine or not.

Each measured step goes to the KB under its prediction's id. The next plan ranks with the measured number (`basis: measured`), and a tested prediction is not tested again.

**The setting is checked first** (`named_settings.refusal`). A setting gated on one split (frozen-1203: CP4 x EP4) refuses the candidate.

- Then both arms run under the model's default setting, on the same tree, and the ratio decides. For DP4 / CP4 the predicted ratio is 0.544, band 0.435..0.653.
- The lever is dead if the candidate is not faster.
- A ratio outside the band means the model is wrong, not that the lever is dead.
- If no setting runs the candidate, the verdict is `not measured` with the refusal, and a split-specific setting with its own gate is proposed (`layout_setting_proposed`).

**Operator jobs with these prediction ids** (POST /v1/runs/{id}/jobs, `jobs/operator_job_done`) count as tested in their run. Their measurements go to the KB through the same builder, `layout_finding`.

## Assumptions

- overlap: none (B-1 measured at most 0.0003 ms a step of the all-reduce hidden on any rank; the engine has no two-batch overlap)
- skew = sigma x experts' time; sigma 0.348 measured (B-1, 1 and 32 users); the same for every layout that shards whole experts (same routing); expert TP keeps only the residual (4% of it: the share of B-1's skew not in the expert GEMMs)
- DP layouts: contexts equal across copies (the busiest copy has ceil(users / copies)); a real mix of context lengths adds attention imbalance
- FlashInfer's all-to-all (DP layouts): latency taken as the NCCL all-reduce's fitted in-graph latency, bandwidth as the NCCL all-to-all probe's: neither is measured
- max batch 32 per attention copy (frozen-1203): above 32 users a DP layout decodes more users at once (`at_load`)
- the experts' time grows with the share of experts the step's rows touch (uniform routing); every other kernel group linearly with its copy's users; fitted at 1 and 32 users
- prefill is not in the decode ranking: the same-commit A/B measured one 100k prompt 1.8x slower per step on DP4 (253 vs 141 ms) and four at once 1.9x faster (282 vs 538 ms)
