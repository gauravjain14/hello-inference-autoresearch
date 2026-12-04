# Accuracy evals besides GSM8K (lane G7, 2026-12-02)

## Problem
GSM8K (200 questions) was the only task eval. `accuracy_eval` took only `gsm8k` or `none`. There was no user eval set,
no tool-use eval and no long-context eval, and neither GSM8K scorer had a test. Worst of all, the judge overwrote the
user's `accuracy_tol` with 1.96 times the reference's standard error. At n=200 and accuracy 0.90 that is ±0.042, so a
4-point drop passed a run whose user had allowed 2.

## What a run can ask for
```json
"fidelity": {"accuracy_tol": 0.005, "eval_alpha": 0.05, "evals": [
  {"name": "support-faq", "kind": "jsonl", "jsonl": "<rows>", "tol": 0.03},
  {"name": "needle", "kind": "needle", "lengths": [2000, 8000, 32000]},
  {"name": "tools", "kind": "tool_call"}]}
```
- **Row** (one JSON line): `prompt` or `messages`, `expected`, and `grader`. The grader is one of `exact`, `regex`,
  `numeric` (with a per-row `tol`), `contains` or `tool_call`. A row can also set `tools` (passed to the chat
  template) and `max_tokens`. Graders are named functions in `infra/launcher/evals.py`, so a row cannot bring code.
  The answer is read after any reasoning (`</think>`, gpt-oss's final channel), with end-of-turn tokens removed.
- **needle**: one key-value fact hidden at four depths in filler text at each length (12 rows by default). The
  reference skips rows longer than its context and lists them.
- **tool_call**: 12 requests with three tools in the template. A row is correct when the output holds a call to the
  right tool with the right arguments, in the model's own format: gpt-oss, Qwen/Hermes, Llama, Mistral, DeepSeek or
  Kimi. A format the parser misses fails on both sides alike, so it hides regressions but does not fake them. The
  reference's own score on an eval is recorded before any candidate runs, so an eval the reference fails is visible.

Prompts are rendered once, on the reference side, with the checkpoint's chat template. Every candidate decodes the
same token ids greedily and is scored by the same function, the way GSM8K already works.

## Decision rule (the owner's, Dec 3 2026; docs/fidelity_gate.md)
- **GSM8K and each eval:** the candidate's score may be at most the tolerance below the reference's on the same
  questions: `accuracy_tol` (0.005 by default), or the eval's own `tol`. The two scores are compared as measured. Higher
  has no limit.
- A benchmark that either side did not measure fails, a different number of questions fails, and a run that requires no
  benchmark cannot pass.
- *losses* (the reference was right, the candidate wrong) and *wins* are counted and shown, with the sign test's p-value.
  They decide nothing. Before Dec 3 the sign test and the reference's confidence interval could also reject.
- **Interface:** `arc.accuracy.accuracy_check(res, base, ref, spec) -> (ok, why, details)` is the only accuracy code
  path. The judge calls it.

## Stated rates of the rule before Dec 3 (simulated on CPU, `arc/tests/test_evals.py`, 1,000 trials per cell)
Model: each row has its own chance of being right (0.98, 0.9, 0.7 or 0.3). A harmless change re-decodes a share *f*
of rows, and each re-decoded row is right with the same chance. A flipped row is therefore as likely won as lost.

| harmless pass rate | f=0.02 | f=0.05 | f=0.10 | f=0.20 |
|---|---|---|---|---|
| rule (b) alone, any n | ≥ 0.956 | | | |
| (a)+(b), tol 0.02, n=20 | 0.94 | 0.89 | 0.85 | 0.73 |
| (a)+(b), tol 0.02, n=50 | 0.99 | 0.97 | 0.91 | 0.85 |
| (a)+(b), tol 0.02, n=200 | 1.00 | 0.99 | 0.98 | 0.92 |
| (a)+(b), tol 0.02, n=1000 | 0.99 | 0.97 | 0.97 | 0.96 |

**Stated rate:** a harmless change passes rule (b) with probability at least 1 − alpha (95% by default) at any n.
The user's tolerance can only add rejections. It does so when `tol × n` is a row or two (n=20 at tol 0.02 allows
no net loss at all).

## Before any run: is each eval big enough for the user's tolerance?
`/v1/preview` and the run's plan (`res["evals"]` and its summary) show the following for GSM8K and every eval:
- the chance a harmless change fails it at its size, `evals.harmless_fail_rate`. This is computed exactly, not
  simulated, and a test checks it against the rule simulated;
- the smallest size that keeps that chance at or below `eval_alpha`, `evals.min_rows`.

A harmless engine is assumed to answer 8% of rows differently from the reference. Measured GSM8K row agreement,
Resin vs vLLM, was 0.92 to 0.975. Each eval can set its own `discord`.

When an eval is smaller than that size, the plan says: "this eval is too small for your tolerance: expect wrong fails
up to X%". The owner has two choices: add rows (raise `accuracy_n` for GSM8K), or accept (`accept_small: true`,
recorded as "accepted by the owner; the rule is unchanged"). The rule is never loosened. A failing verdict on an
eval that is too small repeats the warning.

At tolerance 0.02 a harmless change fails at most 5% of the time from about 550 rows. The old fixed GSM8K size, 200
questions at tolerance 0.02, wrong-failed up to 13%. Before the tolerance fix the band was ±0.042, which hid this.
**GSM8K's size now follows the tolerance (lead's decision).** `accuracy_n` defaults to the smallest safe size, capped at
the 1,319-question split: 550 at 0.02, 100 at 0.05. At the default 0.005 no size up to the split is safe, so all 1,319 run, and
a harmless change still wrong-fails about 26% of the time; the plan says so. At 0.01 the full split is still too small (9%), and the plan says
so. A smaller `accuracy_n` is kept only with `accuracy_accept_small`. Without it the run uses the safe size, and the
plan says it raised it. The plan shows minutes and dollars per measurement, at 0.2 s a question (measured). On 4x H200,
550 questions add 1.2 min ($0.39) to each measurement compared with 200. A resumed run keeps the question count its
reference measured, in briefs and in the plan (`Orchestrator.gsm8k_n`). For GSM8K the size uses the tolerance alone,
because the reference's CI is not known before the run. The CI can only tighten the bound. Built-in evals of 12 rows
wrong-fail up to 27% and are flagged.

Planted regressions with flip rate 0.05, losing a share of the rows the reference got right, are rejected at these
rates: 0.83 at n=200 losing 5%, 0.996 at n=200 losing 10%, and 1.00 at n=1000 losing 5%. A small eval cannot see a
small regression. The table above is the price of each n.

## Not done here
- The paired rule is not yet applied to GSM8K. The candidate job drops its per-row results (`resin_worker.py`
  keeps only `agree_with_ref`). That is a one-line change on a GPU path, left for a gate run.
- There is no comparison of evals against the accepted engine, only against the reference. That bounds cumulative
  drift but not a step inside the band.
- No GPU job has run the eval path end to end. The reference and candidate wiring copies GSM8K and is unproven until
  a run with `fidelity.evals` executes.
