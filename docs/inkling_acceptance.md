# Inkling's drafter acceptance: 2.31 on Resin, 3.05 on vLLM, on the same benchmark (written before any GPU run)

Measured, fixed benchmark at 16 users: Resin release 2.307 (1 + resin:spec_accepted_tokens / resin:spec_verify_rows), vLLM
3.051 (1 + vllm:spec_decode_num_accepted_tokens / num_drafts) -- the same DSpark drafter, the same checkpoint, 7 draft
tokens on both (fbrun2 ... fixed-resin-release-c16/result.json; fbrun ... fixed-vllm-c16/result.json).

## The explanation, from the records and the code

1. Both engines sample the benchmark's replies at temperature 1.0. AgentX sends no temperature (aiperf's weka loader sets
   none; our harness passes only `--extra-inputs ignore_eos:true`, the release point's argv); Resin's OpenAI default is
   1.0 (engine/resin/crates/resin-http/src/openai.rs:118); vLLM's is 1.0 and Inkling's checkpoint has no
   generation_config.json.
2. vLLM verifies DSpark's drafts by rejection sampling over probabilistically sampled drafts (`draft_sample_method:
   probabilistic` in its speculative config): a draft token x is kept with probability min(1, p(x)/q(x)), so a token is
   accepted with probability sum_x min(p(x), q(x)).
3. Resin keeps a draft only where it equals the target's sample (resin/backend/cuda/completion.py:71,
   `(drafts == targets).cumprod`), and the two samples are **coupled, not independent** (corrected 2026-12-03, committed in 49d4aff7; the
   first version of this note said independent): draft j and target j are each drawn by inverse CDF in vocabulary order
   (resin/backend/cuda/logits_sampling.py) from one Philox uniform of the request's seed at offset + j x
   SAMPLING_OFFSET_STRIDE (the drafter's `sampler(logits, step)`, dspark.py:389, and the verify block's column j,
   sampling.py sample_block). A draft is then kept with probability sum_x |I_p(x) n I_q(x)|, I a token's CDF
   interval: between sum_x p(x) q(x) (independent samples) and sum_x min(p(x), q(x)) (rejection sampling), equal to the
   latter only when the intervals line up. Mass moving between tokens shifts every later token's interval, so the
   coupling loses most where the distributions are spread over many tokens. At temperature 0 all three rules compare
   argmaxes.

## The check (one 1-GPU job: python -m infra.bench.launch accept-ours --setting release)

The release engine (its named setting's config), 32 of the fixed benchmark's own requests of about 16k tokens
(infra/launcher/agentx_prompts.py), 256 reply tokens each with stop tokens ignored, at temperature 0.0 and then 1.0;
the runner's counters give the acceptance length at each. Then the same two temperatures again with decode run eagerly
(the same sampler, seeds and offsets), reading the draft and target distributions at every verify block and scoring each
block, along the drafts actually proposed, under the three rules (inkling_accept_worker.py Estimator; tested on CPU
against simulated rules in arc/tests/test_accept_estimator.py): coupled (Resin's), rejection sampling, independent.

| Temperature | Predicted acceptance length | Wrong if |
|---|---|---|
| 0.0 | 2.9-3.6 (near or above vLLM's 3.05 at 1.0: the rules agree at 0, and greedy drafts match more) | under 2.6 |
| 1.0 | 2.1-2.5 (the fixed benchmark's 2.31) | |

| 1.0, eager, measured | within 0.1 of the graphs' 1.0 (the same sampler) | off by more |
| 1.0, coupled estimate | within 0.1 of the eager measured (this checks the method) | off by more: the estimate is not trusted |
| 1.0, rejection estimate | 2.8-3.2 (vLLM's 3.05 is this rule on the same drafter) | under 2.6: the rule is not the main cause |
| 1.0, independent estimate | below the coupled estimate | |

If temperature 0 also gives about 2.3, the verification rule is not the cause, and the drafter's inputs (its features,
its state across turns) are looked at instead.

## If it holds: rejection-sampling verification for every drafter (the lead, 2026-12-03)

Accept x_i with probability min(1, p(x_i)/q(x_i)); at the first rejection sample from normalize(max(0, p - q)); after
all accepted, the bonus from p (Leviathan et al., 2023). A general engine feature, not Inkling's: a CPU distribution test
(the accepted tokens' distribution equals the target's within statistical bounds, at several temperatures), a GPU check
that greedy outputs are unchanged, the quality gate on the exact serving config, then the 16-user load. Predicted:
acceptance 2.31 -> 2.8-3.2 at temperature 1, step time within +2%, tokens per step +20-38%.

## Measured (committed 2026-12-03 22:42:14 PST, f9356a00)

Job accept-ours-1203-222452 (1x H200, setting release's engine config, snapshot 10e0e1ad; the session record's "commit"
says 28e8051d, main's HEAD, a recording bug fixed in 68fbf6bd), 32 requests of the benchmark's own ~16k-token prompts,
256 reply tokens each, record runs/bench-1203/accept-ours-1203-222452.json.

| Pass | Acceptance length (1 + accepted / blocks) | Prediction | Verdict |
|---|---|---|---|
| 0.0, graphs | 2.920 (2,810 blocks) | 2.9-3.6; wrong if under 2.6 | inside |
| 1.0, graphs | 2.402 (3,408 blocks) | 2.1-2.5 | inside |
| 0.0, eager | 2.956; every rule's estimate 2.956 (argmax agreement) | | |
| 1.0, eager, measured | 2.300 (3,573 blocks) | within 0.1 of the graphs' 2.402 | 0.102 apart: just outside (trajectories diverge once one token differs) |
| 1.0, coupled estimate | 2.313 +- 0.026 | within 0.1 of the eager measured | inside: the method holds |
| 1.0, rejection estimate | 2.628 +- 0.027 | 2.8-3.2; wrong if under 2.6 | below the range, not wrong |
| 1.0, independent estimate | 2.025 +- 0.024 | below the coupled | inside |

Per-position acceptance at temperature 1 (mean over blocks, draft 1 to 7): rejection sampling 0.66, 0.57, 0.50, 0.46,
0.44, 0.42, 0.39; independent samples 0.47, 0.40, 0.35, 0.31, 0.29, 0.27, 0.24.

What it says:
- The verification rule is a real part of the gap: rejection sampling would take Resin's acceptance at temperature 1
  from 2.31 to about 2.63 (+0.32, +14% tokens per decode step), on the same drafter and requests.
- The rest is not established (corrected 2026-12-03, committed 22:51:04 PST in 5b32ab79, on the knowledge lane's reading): vLLM's 3.05 was measured
  on the 16-user load's text, Resin's 2.92-2.96 greedy and 2.63 (rejection estimate) on these 32 prompts, and
  acceptance moves by up to 0.6 with the text alone (the same Resin drafter: 3.54 greedy, 3.28 at temperature 1 on four
  ordinary prompts, docs/inkling_accept_prediction.md). The knowledge lane read both DSpark implementations and found
  the same inputs and math (KB inkling2/dspark-resin-matches-vllm-1b7ddf0ef). The split is settled only by vLLM on the
  identical 32 token-id prompts at temperatures 0 and 1.
- KB: resin/spec-decode/exact-match-of-coupled-samples-loses-acceptance-above-temperature-0 (general method) and
  inkling2/h200/agentx-c16/drafter-acceptance-gap-split.

## vLLM on the identical 32 prompts (prediction committed 2026-12-03 22:51:04 PST in 5b32ab79, before the run started)

The lead, on the knowledge lane's reading (both DSpark implementations read the same inputs with the same math): before
any drafter work, vLLM nightly with the fixed benchmark reference's own serve arguments (dspark, 7 tokens, probabilistic
drafts, max-num-seqs 32, context 1,048,576, prefix caching on) on the same prompt file and the same 32 token-id
prompts, 256 reply tokens with EOS ignored, temperatures 0 and 1; acceptance length = 1 + accepted / drafts from its
counters, and per position (`python -m infra.bench.launch accept-vllm`, apps.vllm_accept).

| Temperature | Predicted vLLM | Basis | Wrong if |
|---|---|---|---|
| 0 | 2.85-3.05 | Resin's greedy 2.92 (graphs) / 2.96 (eager) on these prompts; the same drafter and math | more than 0.15 from 2.92 |
| 1 | 2.55-2.75 | Resin's rejection-sampling estimate 2.63 +- 0.03 on these prompts; vLLM verifies by rejection sampling | 2.9 or more (then a drafter or state difference is real) or under 2.45 |

If both hold, the whole like-for-like gap at temperature 1 is the verification rule (0.32), and the fixed benchmark's
3.05 against 2.31 is mostly the text of the load against these 32 prompts plus that rule.

## Rejection sampling's GPU check (prediction committed 2026-12-03 22:52:39 PST in 8b6e0975, the commit the run started from)

`python -m infra.bench.launch accept-ours --verify --setting release` (lane-inkling-accept 6cd5db19): one engine per
rule (RESIN_SPEC_VERIFY unset = exact, then rejection), release's config, the same 32 prompts and 256 tokens, temperatures
0 and 1, graphs only; each reply's tokens hashed and compared rule against rule.

| Measure | Prediction | Wrong if |
|---|---|---|
| temperature 0, replies identical across the rules | 32 of 32 (greedy rows keep exact match; their graphs are the same) | any reply differs |
| temperature 0, acceptance length | equal across the rules, about 2.92 | they differ |
| temperature 1, exact | 2.3-2.5 (2.402 in the first check) | |
| temperature 1, rejection | 2.55-2.80 (the eager estimate 2.63; the graphs ran 0.1 above eager under exact) | under 2.5: the rule does not deliver its estimate |

Times in this note are commit times (git log); three section headers first carried times I estimated instead of reading
the clock (22:45, 23:15, 23:25), corrected in the commit after 8b6e0975.
