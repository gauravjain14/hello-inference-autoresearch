# How the stack decides what to try

Before each round, the stack lists every change it could try, predicts what each one would gain, and picks. It also
writes down what it left out and why. This is **off by default** (`spec.decide.enabled`).

**Status, 2026-12-03:** it runs on the CPU, with a pretend (mock) engine. It has not run on a GPU.

## One round

1. **List the options.**
   - GPU layouts: how to split the model over the GPUs, how much of a prompt to read per step, and how often to save.
   - Kinds of change: one faster kernel, several kernels joined into one, one very large kernel, splitting a joined one
     again, the draft model, the scheduler, the host code, and so on.
2. **Predict each one.** Expected gain, how wrong that may be, how often this kind of change has worked, and the cost.
3. **Sort into three piles.**
   - **Try:** best value for the money, and the prediction is good enough to trust.
   - **Skip:** predicted much worse, or too small to matter. The reason has the numbers, for example "skipped: predicted
     3.0x slower than CP4, error band 20%".
   - **Watch:** promising, but the prediction is too unsure to spend a full GPU run on.
4. **Order the work.** What it wants tried goes first. Nothing is removed from the list, and every gate still applies.

The odds start from the knowledge base and move with each result. There is no fixed order of things to try.

## The loop over layouts

`arc/decide_loop.py` does this, again and again:

1. Measure the layout that runs now.
2. Predict the others, and pick the one most likely to be worth a trial.
3. Try it and measure it.
4. Write down the miss: predicted, measured, and the error.
5. Re-fit the model with the new numbers.
6. Predict everything again. A skipped layout comes back if the model changed its mind.
7. Stop when no layout is worth a trial, or the tries or money run out.

| test on the mock engine | result |
|---|---|
| The model is right | 3 trials, best layout found, 9 of 12 skipped |
| Hidden cost for splitting prompts (first guess 28% off) | Found the best layout after 5 trials |
| The starting belief is backwards | Skipped the best layout in round 1, brought it back in round 2, kept it |
| 12 engines with random costs | Within 5% of the best every time |
| 40 engines where each layout is secretly up to 2x slower | Within 5% of the best every time, about 5 trials |

The mock engine uses the same kind of formulas as the model. The last row is the only one that breaks them.

## What it can and cannot do today

Nothing in this table has run on a GPU yet.

| | state |
|---|---|
| Predict layouts for DeepSeek-V4.1 on H200 | yes |
| Predict layouts for another model or GPU | **no**: it says so and leaves them to the planner |
| Try a layout through the engine job and its normal gate | yes, in dry runs |
| Refuse a layout the job can't run, before any GPU is used | yes |
| Switch to the winner, measure it again, go back if that fails | yes, in dry runs |
| Pick one kernel, a joined kernel, a megakernel or a split | yes: the kernel loop takes its tasks in this order |
| Pick drafter, scheduling and other changes | yes: it puts the agents' work in this order |
| Compare kernel work with layout work fairly | **no**: one counts step time, the other counts tokens per second |

## Starting DeepSeek

The engine job starts DeepSeek-V4.1-Flash on 4x H200 from one settings file, `infra/launcher/deepseek_v41.json`.

- One named setting per line. `default` names the one in use.
- A setting whose gate has not passed is refused. So is anything the file should not hold, such as a typing mistake.
- Allowed splits: ADP4, CP4 and DP2xCP2, all with EP4, on exactly 4 GPUs.

`infra/launcher/deepseek_smoke.py` is the first real start. `--dry` shows what it would start. `--image-only` builds and
checks the image with no GPU.

## Where it is written down

The ledger stream `decide`. Kinds: `round` (what was chosen, skipped, watched), `loop_try`, `loop_miss` (predicted
against measured), `loop_choice`, `loop_stop`, `layout_result`, `layout_choice`, `terms` (the re-fitted numbers).
The turning-points data (`arc/inflections.py`) carries them as `decisions`. The app's chart does not draw them yet.

## GPU plan

Each step needs the lead to give GPUs. Prices: $4.99 per H200-hour. Times are estimates.

| # | proves | command | GPUs, time, cost |
|---|---|---|---|
| 1 | DeepSeek starts in the product's own job | `python -m infra.launcher.deepseek_smoke --label ds-start --layout ADP4 --chunk 2048` | 4x H200, 25 min, $8 |
| 2 | the same, plus one AgentX point with forced acceptance | add `--agentx 16 --duration 1200 --al 3.51 --timeout 4800` | 4x H200, 50 min, $17 |
| 3 | CP4 and DP2xCP2 start too | the first command with `--layout CP4`, then `--layout DP2CP2` | 4x H200, 25 min each, $8 each |
| 4 | the loop on real GPUs, with the gate | a DeepSeek run with `"decide": {"enabled": true, "layout_tries": 2}` | 4x H200, about 5 h, $100 |
| 5 | DP2xCP2 prompt times, from the hand-run tool | `python -m infra.h200.launch layout --phases dp2cp2-all-chunk4096` (stack branch) | 4x H200, 16 min, $5 |

Forced acceptance is for benchmarks only. It can't run with the gate's checks, and a release refuses it.

## Proof B: the frozen setting on 4x H200 (rule written 2026-12-03 05:45 PST, before the start)

The product's own job starts `frozen-1203` on CP4+EP4, chunk 4096. It ran on branch `lane-proof-b`, a test branch that is never merged whole
(`lane-frozen-default2` joined with `lane-prefill-warm` and `lane-load-watch`). The proof tool itself is in this tree.

What runs: a 30 s fixed load (4,096 tokens in, 128 out) at 16 users. Then 7 questions at once, one of them a prompt of about
100,000 tokens with one fact hidden in the middle.

It passes only if all of these hold:

1. The engine is ready and the job reports no error.
2. The settings, read from the running engine, are the frozen ones: scheduler, context, running limit, runner options,
   decode turns. Every flag is set in the engine's process.
3. The 16-user load finishes with 0 errors.
4. The 7 answers are saved and a reader finds real sentences at the start of each. The load server ignores stop tokens, so an
   answer may run on after its natural end; that part is not judged. The 100k answer holds the hidden number.
5. One decode step with 1 user takes 10.6 to 17.7 ms (14.1 ms, plus or minus 25%). Outside that is a miss to explain.
6. Free memory was read on all 4 GPUs.

Ballpark only, because this is not the AgentX test: round 3 at 16 users had 46.2 tokens/s per user (p90), 14,626 tokens/s per
GPU and 2.1 s to first token. None of these three decides the pass.

**Result.** The first try (2026-12-03 06:24) never finished loading in 43 minutes, and the cause is not known. The second (07:55 to 08:14,
commit 69acc94) met every rule. Its first verdict said FAIL, because the check looked for `mixed_steps` in the wrong place. The check was
fixed and the same saved result graded again: 16 of 16. Both verdict files are kept (`state/gpu_smoke/ds-proofb2-1203-072836*.json`).
One decode step with 1 user took 13.5 ms. The long prompt was 130,055 tokens, because its length had been estimated badly. The 16-user
numbers are far below round 3's: accepted drafts are real here (about 2.1 tokens per step) and forced to 3.51 in the speed lane's runs, and
this load reuses no earlier text. How much of the gap each explains was not measured.
