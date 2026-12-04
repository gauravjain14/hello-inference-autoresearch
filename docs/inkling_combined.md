# release-combined: decode turns, short prompts first and the far loop on one H200 (written before any GPU run of it)

The lead, 2026-12-03 ~15:45: the best measured Inkling engine (lane-inkling-next 7ffb099: decode turns 4, short first, far
loop; AgentX 16 users 10,359 tok/s/GPU against vLLM's 11,534 in the old fast mode, speed-inkling-ours-c16-1203-075235) can't
run on the locked path. Ported onto lane-inkling-v2 as the named setting `release-combined`, off by default, gate waiting.

## What was ported, and how it differs from 7ffb099

| Part | 7ffb099 (lane-inkling-next) | Here |
|---|---|---|
| Decode turns | Rust scheduler fields (`SchedulerConfig.decode_steps_per_prefill`) | `resin.backend.decode_turns.EngineTurns`: the multi-GPU engine's own rule (`choose_phase`) applied to the one engine through `Engine.step(phase=...)`, `set_decode_on_prefill`; k = 4, decoders run beside prompts |
| Short prompts first | Rust field, with an every-fourth-prompt-step guard for long prompts | main's engine switch `RESIN_STACK_SHORT_FIRST=1` (stack-1203-b's sort, engine.rs:522-528): a long prompt gets what the short ones leave of each step's budget; no every-fourth-step guard |
| Far loop | `RESIN_INKLING_FAR_LOOP=1` | the same file (attention_sm90.py as at 4153726) and switch |
| Not taken | lane-inkling-next's Rust scheduler changes (conflict with main's scheduler, which already has the decode gate they add) | |

Product path: infra/launcher/resin_worker.py wraps a one-GPU engine in EngineTurns when the setting names decode turns. Quality
path: infra/bench (the harness that gated the release) with `--setting release-combined` sets the switches in the worker's
environment before the engine starts and wraps it the same way; each session records what the engine read back.

## The quality gate (one run each, on this exact commit; the owner's rule: each at most 0.5 points below vLLM)

    python -m infra.bench.launch inkling-ours --setting release-combined --only gsm8k,math500
    python -m infra.bench.launch he32-ours --setting release-combined
    python -m infra.bench.launch trace-ours --setting release-combined
    python -m infra.bench.launch grade --model inkling <the three tags> (against vLLM nightly's saved answers)

Predictions:

| Benchmark | vLLM (saved) | release (0638c97) | Prediction | Wrong if |
|---|---|---|---|---|
| GSM8K (1,319) | 1,270 | 1,271 | 1,262 to 1,285 | below 1,264 (more than 0.5 points under vLLM: the gate fails) |
| MATH-500 | 478 | 479 | 470 to 485 | below 476 |
| HumanEval at 32k (164) | 153 | 157 | 150 to 160 | below 153 |
| 68 long prompts at 32k | 61 | 64 | 58 to 65 | below 61 |

Basis: turns and order change only which step runs when, never what a step computes; the far loop changes attention's
rounding (4 of 149 FP64 element checks over their limit) and moved lane-inkling-next's long-prompt score from 58 (off) to 61
(on) on one engine, inside its noise. Greedy decoding with a different step order can change replies where rows share a step
(batch-invariant tiles are the default for the experts), so single questions may flip either way.

Then: the benchmark agent runs it on the fixed benchmark (the lead's order).

## Result of the quality gate (one run each, commit c0e2c9f, 1x H200, 2026-12-03 15:55-16:31)

Every session read back decode_turns [4, true], RESIN_INKLING_FAR_LOOP=1 and RESIN_STACK_SHORT_FIRST=1. Files in
runs/bench-combined/ of the lane-inkling-v2 worktree.

| Benchmark | Ours | vLLM | Difference | Rule | Predicted | Prediction |
|---|---|---|---|---|---|---|
| GSM8K | 1,274 of 1,319 (96.59%) | 1,270 (96.28%) | +0.30 | pass | 1,262-1,285 | held |
| MATH-500 | 481 of 500 (96.2%) | 478 (95.6%) | +0.6 | pass | 470-485 | held |
| HumanEval at 32k | 157 of 164 (95.73%) | 153 (93.29%) | +2.44 | pass | 150-160 | held |
| 68 long prompts at 32k | 60 of 68 (88.24%), 8 cut off | 61 (89.71%) | -1.47 | **fail** | 58-65, wrong if below 61 | **wrong** |

The setting's gate is "failed" (9235874); the engine job refuses it. Not rerun (one run, the owner's rule). One question is
1.47 points on this set, so the rule decides on single questions; earlier engines scored 58 (far loop off), 61 (far loop
on), 62 (everything off), 64 (release) on the same 68.

## Found on the way: the gate did not cover serving

The fixed-benchmark load of c0e2c9f (the benchmark agent, app ap-YzZDVlVGxJP4rpqXaQmY5S) died at serving: the native
HttpServer refused the one-GPU turns driver. The quality sessions drive the engine without the server, so they could not see
it. Fixed in de58a5b (resin/server/local.py: a one-replica coordinator, the native round() path a DistributedEngine uses;
tests on a Modal CPU build, 98 pass); every bench quality session now ends with an HTTP check on the engine it measured, and
`--http` sends a plan's questions through the server itself (cf43efc).
