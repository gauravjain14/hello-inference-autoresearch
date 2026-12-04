# Roofline: Inkling-2-Mini on 1x H200

Lower bounds next to what was measured. measured values come from the knowledge base.

Same method as `docs/roofline.md`. Layers 6 to 17 run 3 times per step, so they are read 3 times.

| step | size | memory | compute | bound (which) | measured | gap | file |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 GPU, decode | 1 | 2.70 ms | 0.08 ms | 2.70 ms (memory) | 9.05 ms | 3.35x | runs/profile-inkling2-mini-h200x1-1203/analysis/D-b1-1-kernel-cost-fit.json by_context.8192.kernel_ms |
| 1 GPU, decode | 1 | 4.61 ms | 0.08 ms | 4.61 ms (memory) | 12.3 ms | 2.66x | runs/profile-inkling2-mini-h200x1-1203/analysis/D-b1-1-kernel-cost-fit.json by_context.227000.kernel_ms |
| 1 GPU, decode | 2 | 5.49 ms | 0.16 ms | 5.49 ms (memory) | not measured | - |  |
| 1 GPU, decode | 4 | 7.27 ms | 0.31 ms | 7.27 ms (memory) | not measured | - |  |
| 1 GPU, decode | 8 | 8.49 ms | 0.63 ms | 8.49 ms (memory) | not measured | - |  |
| 1 GPU, decode | 16 | 9.47 ms | 1.26 ms | 9.47 ms (memory) | 17.6 ms | 1.86x | runs/bench-1203/speed-inkling-ours-c16-1203-075235.json result.step.regimes |
| 1 GPU, chunk 2,048, prefill | 8,192 | 30.0 ms | 64.7 ms | 64.7 ms (compute) | not measured | - |  |
| 1 GPU, chunk 2,048, prefill | 100,000 | 382.3 ms | 790.0 ms | 790.0 ms (compute) | not measured | - |  |
| 1 GPU, chunk 4,096, prefill | 8,192 | 15.1 ms | 64.7 ms | 64.7 ms (compute) | not measured | - |  |
| 1 GPU, chunk 4,096, prefill | 100,000 | 195.1 ms | 790.0 ms | 790.0 ms (compute) | not measured | - |  |
| 1 GPU, chunk 8,192, prefill | 8,192 | 7.64 ms | 64.7 ms | 64.7 ms (compute) | 408.0 ms | 6.31x | runs/bench-1203/speed-inkling-ours-c16-1203-075235.json result.step.prefill |
| 1 GPU, chunk 8,192, prefill | 100,000 | 101.6 ms | 790.0 ms | 790.0 ms (compute) | not measured | - |  |

**Can a step go below 6 ms?** Decode rows whose bound is below 6 ms: 1 GPU/decode/1@8192, 1 GPU/decode/1@227000, 1 GPU/decode/2.
