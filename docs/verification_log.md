# Verification log (independent verifier)

One entry per stage gate of another agent. I read the saved record, recompute what can be recomputed, and say pass or
fail with what I checked. I never grade my own work. Checklist for every gate: docs/benchmark_fixed_check.md, part 1.

## 2026-12-03 12:25, v0.5 hardware probe, 4x H200 (agent a4955d9ec32ed869b)

Record: runs/deepseek-v4-1-flash-h200x4-1203-120912/artifacts/hwprobe/hwprobe.json (job result in jobs/hwprobe/result.json),
code infra/hwprobe.py on branch autoresearch-claude-v05 at 3f72c9d.

| Check | Result |
| --- | --- |
| 18 GEMM rows (bf16 and fp8, 1 to 8,192 rows): TFLOP/s = 2 x rows x in x out / time | all 18 agree within 1% |
| 30 collective numbers (all-reduce, all-to-all, all-gather; 2 and 4 GPUs; 5 sizes): bus bandwidth by the nccl-tests rule | all 30 agree. For all-gather the recorded "bytes" is each GPU's own piece, not the gathered total (nccl-tests calls the total "size"). The number is right; the label is easy to misread |
| Headlines in the phase result equal the artifact | yes: HBM 4.347 TB/s, bf16 801.2, fp8 1,450.0 TFLOP/s, all-reduce 334.8, all-to-all 283.7, all-gather 321.7 GB/s |
| HBM 4.347 TB/s and the 8,192 x 8,192 GEMMs | **not checked**: the record keeps the result but not the measured times, so they can't be recomputed |
| Plausibility against the H200 data sheet | HBM 91% of 4.8 TB/s; bf16 81% of 989 TFLOP/s; fp8 73% of 1,979 TFLOP/s. All in the normal range for these test kernels |

**Verdict: pass, with two gaps.** (1) Save the raw times of the HBM and large-GEMM tests, so they can be checked. (2)
Label all-gather's size as each GPU's piece, or give the gathered total as well.

### Same check on the other three probe records (12:29)

| Run | GPUs | GEMM rows checked | Collective numbers checked | Mismatches | HBM TB/s | bf16 TFLOP/s | fp8 TFLOP/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-v4-1-flash-h200x4-1203-120912 | 4 | 18 | 30 | none | 4.347 | 801.2 | 1,450 |
| inkling-2-mini-h200x1-1203-120912 | 1 | 18 | 0 (one GPU) | none | 4.360 | 777.7 | 1,417 |
| gpt-oss-20b-h200x4-1203-120554 | 4 | 18 | 30 | none | 4.346 | 774.5 | 1,386 |
| gpt-oss-20b-h200x1-1203-120127 | 1 | 15 | 0 (one GPU) | none | 4.351 | 783.2 | 1,435 |

**Verdict: pass for all four, with the same two gaps.** Note for whoever uses these numbers: the same test on H200s gave
bf16 774.5 to 801.2 TFLOP/s (3.4% apart) and fp8 1,386 to 1,450 TFLOP/s (4.6% apart). HBM agrees within 0.3%. A floor
built on one of these values carries that spread, so it should say which run it used.

## 2026-12-03 13:15, the frozen-1203 gate (DeepSeek, engine ec2156a), lead's commit 1d44e0b1

Record: infra/launcher/deepseek_v41.json ("frozen-1203"), the files it names, and arc/tests/test_deepseek_job.py.

| Check | Result |
| --- | --- |
| Every file the record names exists | yes, all 6 |
| GSM8K counts, from the graded files | ours 1,274 of 1,319 (2 cut off), vLLM 1,275 of 1,319 (1 cut off): match |
| Difference and noise | -0.08 and 0.45 points: match my recompute |
| The owner's rule | 1,274 is at least 1,275 - 0.5% of 1,319 = 1,268.4: pass |
| Proof B, 16 checks | the first grade failed 1 check: it looked for `mixed_steps` among the runner's options. The regrade reads it from the engine's scheduler settings, in the same saved result (value False, as I also read back on 2026-12-03 05:10). Same data, fair fix: 16 of 16 |

**Verdict: pass, with two errors in the record's wording.**
1. "96.59%" is rounded up. 1,274 of 1,319 is 96.588%, which is 96.58% when cut.
2. "humaneval: 58 of 58 graded at 05:19, still running" is out of date. That grade (graded-dsv41-1203-051924.json) was
   taken while the test was still running. The finished result is 160 of 164 (97.56%), graded-dsv41-1203-052007.json.
   It is a score only: vLLM did not run HumanEval on DeepSeek.
