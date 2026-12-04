# Benchmark scorecard: our engine against vLLM

Status: in progress, last updated 2026-12-03 01:30 PST. DeepSeek has no scores yet. 

## How to read a result

Both engines get the same questions, the same prompt (the same token numbers), and the same settings. Temperature is 0.
The same code grades both.

| Result | Meaning |
| --- | --- |
| **Pass** | Our score is at most 1.0 point below vLLM's (0.5 until the owner's word on 2026-12-04 01:54: "let's loosen the error to -1%. -0.5% is too tight"; results below were graded at 0.5). A higher score always passes |
| **Fail** | Our score is more than 1.0 point below vLLM's |
| **Close call** | Added to a pass or fail when it is within 0.2 points of the line. It should be run again |

- **Difference** = our score minus vLLM's, in points. One point is 1 question in 100.
- **Noise** = how far the difference could move by luck (1.96 times its standard error, worked out question by question).
  If a test runs more than once, each question's results are averaged first.
- **Settled?** = whether the noise is small enough to be sure. "No" means more questions could change the result.
- When both engines get every question right, the noise shows as 0. That is not certainty: with n questions, the true
  error rate could still be as high as 3/n.

## The pass rule changed during the work

1. **Before any score** (commit 8d6849d, 00:51): a result had to beat the noise. Otherwise it was "too few questions to
   tell", as the lead's first brief asked.
2. **After the first score** (recorded 01:03): the lead told me to follow the owner's rule as written. The score difference
   alone decides, and the noise is only shown.
3. **What the change did:** Inkling GSM8K, first pass, went from "too few questions to tell" to "pass". The difference
   was +0.15 points and the noise 0.66.

Both answers are shown: "Result" is the new rule and "Settled?" is the old one.

## Expected cost (written up front, before any run)

Budget for this work: $60. Prices come from earlier bills: a 24-minute run on 4 H200 GPUs cost $8.98.

| Run | GPUs | Expected time | Expected cost |
| --- | --- | --- | --- |
| DeepSeek, vLLM | 4 | 45 min (18 min is loading) | $17 |
| DeepSeek, our engine | 4 | 45 min (17 min is loading) | $17 |
| Inkling, vLLM | 1 | 40 min | $4 |
| Inkling, our engine | 1 | 50 min | $5 |
| Question sets and grading | none | 10 min | under $1 |
| **Total** | | | **about $44** |

## Results so far: Inkling-2-Mini, 1x H200

Both engines got the same questions in the same order. Engine code: ours main 2612192 plus test files (bench branch
3dc1617 to 4b95d65). vLLM: nightly 0.35.0rc1.dev16+g1b7ddf0ef, no drafter, prefix cache off. Ours: drafter on (DSpark,
7 tokens), prefix cache on. Both: context 131,072, memory share 0.90, temperature 0, reasoning effort 0.9. Date:
2026-12-03.

| Benchmark | Questions | vLLM right | vLLM score | Our right | Our score | Difference | Noise | Result | Settled? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 1,319 | 1,270 | 96.28% (0.52) | 1,272 | 96.43% (0.51) | +0.15 | 0.66 | **Pass** | No |
| Long prompts | 204 | 196 | 96.07% (1.36) | 192 | 94.11% (1.65) | -1.96 | 3.03 | **Fail** | No |
| HumanEval, MATH-500, MMLU-Pro | | | not finished | | not started | | | | |

The number in brackets is the standard error, in points. Scores are cut to two decimals, not rounded up.

**Long prompts by length** (right answers)

| Length | Questions | vLLM | Ours | Result |
| --- | --- | --- | --- | --- |
| 8,000 | 96 | 96 | 96 | Pass |
| 32,000 | 72 | 70 | 67 | Fail |
| 100,000 | 36 | 30 | 29 | Fail |

- The other two tasks (hidden codes, key lookup) are 100% right on both engines. Every miss is in the
  follow-a-variable task.
- **Why they differ:** the 8,192-token answer limit decided all 10 questions where the engines differ. In the 7 that
  only vLLM got right, ours was cut off. In the 3 that only ours got right, vLLM was cut off. Where both finished
  (189 questions), both were right every time.
- **One real wrong answer of ours:** 32,000 tokens, follow-a-variable, question 15. Ours finished with a wrong answer.
  vLLM was cut off on it, so it does not count in the difference between the engines.
- **Not shown to be the engine's fault.** A 7-to-3 split happens by luck about 1 time in 3.

**Higher limit (planned for about 02:45).** The 68 follow-a-variable questions run once more on both engines, with a
32,768-token limit instead of 8,192, and context 163,840 instead of 131,072 (so the longest prompt fits). Nothing else
changes. This change was decided after the first result came out, so both results will be shown.

**Speed (not a quality result).** In the GSM8K run, vLLM wrote 2,851 tokens per second and ours 1,755. The settings
differ (drafter, prefix cache, batch limits), so this is not a speed test. In a separate check at 64 requests, ours
wrote 2,687 (drafter off) and 4,285 (drafter on) tokens per second at full load.

## The benchmarks

| Benchmark | Questions | What it tests | Source |
| --- | --- | --- | --- |
| GSM8K | 1,319 (the whole test set) | Grade-school math word problems | openai/gsm8k |
| MATH-500 | 500 | Harder math | HuggingFaceH4/MATH-500 |
| MMLU-Pro subset | 1,000 (fixed random pick) | Multiple-choice knowledge in 14 subjects | TIGER-Lab/MMLU-Pro |
| HumanEval | 164 | Writing Python code; the code is run | openai/openai_humaneval |
| Long prompts | 204 | Finding facts in prompts of about 8,000, 32,000 and 100,000 tokens | made here from fixed seeds |

The long-prompt test has three tasks. (1) Find four of eight hidden access codes. (2) Follow a variable copied through
five names. (3) Look up one key in a list that fills the whole prompt.

Model settings:
- **DeepSeek:** no thinking (the server's default). GSM8K uses the five-example prompts of our earlier 0.9682 run.
- **Inkling:** reasoning effort 0.9 (the template's default). GSM8K uses the zero-example prompt of the earlier runs.
