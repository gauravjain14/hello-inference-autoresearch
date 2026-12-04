# DeepSeek at 16 users: why replies wait, and the first fix (branch lane-ds-turn-overlap, from stack-1203-b 195828a)

## What the records say (4:1 run 20261203-030935, 8:1 run 20261203-053948; one run each)

Method: the arrival time of every piece of every reply was used to rebuild the engine's steps. The rebuilt count matches the
engine's own (37,051 against 37,224; 32,725 against 32,711). Stops are steps of 100 ms or more. Some shares are estimates.

Time per reply token (mean of the replies around that percentile), in ms:

| | real step | extra while a prompt is read | stopped by prompt steps | total |
|---|---|---|---|---|
| 4:1, p50 | 9.7 | 0.5 | 2.1 | 12.4 |
| 4:1, p90 | 9.7 | 2.6 | 8.5 | 20.9 |
| 8:1, p50 | 8.4 | 3.2 | 5.7 | 17.3 |
| 8:1, p90 | 11.3 | 6.2 | 7.1 | 24.5 |

Before the first token (ms): queue p50/p90 32/64 (4:1), 45/78 (8:1); first token p50/p90 541/2,130 and 1,157/5,894.
Stops: p50 157, p90 277, p99 1,768 ms, 334 s in all (4:1); 169, 371, 1,822 ms, 355 s (8:1).

Why 8:1 was slower:
1. A decode step costs 10-20 ms more while a prompt waits (8 replies: 29 ms alone, 44 ms then). 4,242 such steps in 4:1 (about
   59 s); 9,389 in 8:1 (about 106 s). 8:1 halves the share of stops but doubles these steps.
2. Prompts take longer to read, so they pile up: two or more prompts wait together 13% of the time with 4:1, 47% with 8:1.
Not the cause: cache evictions (354 against 406).

Where the 10-20 ms comes from (read from the code; fits the timing; not yet measured with a profiler): `DistributedEngine.step`
lets a step be prepared ahead only if every driver proposes DECODE, and the Rust engine only if nothing waits. With a prompt
waiting, each decode step waits for the one before it, then the host prepares the next while the GPU is idle.

What a prompt step costs (layout test, ec2156a): a cold 4,096-token piece 100 ms; 8,192 tokens in one step 164 ms; a short turn
(1,704 tokens after 98k cached) 156 ms. So a stop is mostly fixed work at the end of a prompt, not its size.

## Options

| | What it is | Estimated gain | Work | Risk to answers |
|---|---|---|---|---|
| A. Overlap beside prompts (this branch) | keep preparing decode steps ahead while a prompt waits | p90 reply time 20.9 to about 18.5 ms/token (46 to 50-54 tok/s); +3 to +5% throughput | about 150 lines, written | low: same steps, same order |
| B. More prompt tokens per stop | budget 8,192 instead of 4,096 while decoding, so two waiting prompts share one stop | about +2 to +4% throughput; helps 4:1 little (13% of time has two prompts) | a setting (`--points 16:4:1:8192`) | low |
| C. Mixed steps | a prompt piece and the decode rows in one pass, so a reply never stops | p90 about 60-70 tok/s (very rough) | days: CP4 rows and replicated decode in one pass, drafts, graphs | medium: new batch shapes; the score gate |

Tri Dao would ask why the GPU sits idle between steps: A removes that. Lianmin would ask why prompt work and reply work exclude
each other at all: that is C, the largest lever. A is first: hours, and it can only help. B can run with the same GPU slot.
C is needed to get near vLLM (97 tok/s per user), and the estimate for it is rough.

## The change

`RESIN_STACK_TURN_OVERLAP=1` (feature `turn_overlap`, in no setting; `launch --on turn_overlap`). Off, every choice is the old
one. Decode steps between prompt steps are prepared ahead; a prompt turn first commits a decode step still in flight, then runs.
Same number of decode steps between prompts; prompts are never skipped. The vote between replicas keeps its six numbers.

Tested here (no GPU, no Modal): 22 pure-Python tests of the rule, including a toy engine; the rule broken on purpose three
ways fails 2 to 6 of them; the real `DistributedEngine.step` with a stand-in engine keeps the order for k = 1, 2, 4, 8; the
frozen settings resolve exactly as at ec2156a. At the time of the prediction the Rust code had not been compiled; results below.

## Prediction (before any GPU run)

16 users, 4:1, `--on turn_overlap`, 1,200 s: p90 reply speed 50 to 54 tok/s per user (46.2 before), throughput 14,900 to 15,400
(14,626 before), first token about as before. Wrong if p90 is under 48, or if steps with 5-6 replies while a prompt waits are still over 34 ms (38 before;
quiet steps 25.7).

## Results

Tests on Modal CPU (d58e048): Rust core 219 passed; step and overlap tests 65; new real-engine tests 32 (two layouts; a stop token, a
cancel, late prompts); DeepSeek tests 138. Planted breaks: the Rust rule, 1 test fails (the new one); the Python rule, 8 of 32 fail.

Speed (run 20261203-071724, ap-PmBBhwSOFwAookSmdgOHrg, one run): 56.7 tok/s per user at p90 (46.2 before), 15,570 tok/s per GPU
(14,626), first token 1.67 s at p90 (2.13), 535 requests (506), 0 errors. The prediction (50-54; 14,900-15,400) was too low. Steps
with 5-6 replies while a prompt waits: 26.7 ms (38.0 before, limit 34). vLLM on this test: 97.3 and 17,957.

Quality (dsv41-ours-1203-075714, one run, real verification and stop tokens): GSM8K 1,271 of 1,319 (96.36%). The owner's rule needs
1,269 (vLLM 1,275). The frozen engine had 1,274. Against it 5 questions are newly right and 8 newly wrong; 552 of 1,319 replies have
the same text, so this run cannot tell a small loss from chance. Graded on this machine with the benchmark's own grading code,
which gives the known 1,275 and 1,274 for the two earlier runs. Replies are 33,529 tokens shorter in total: two runaway replies
of the frozen run (about 16,000 tokens each) account for 32,395 of it.

Setting `stack-1203-c` = stack-1203-b + turn_overlap. stack-1203-b is unchanged.
