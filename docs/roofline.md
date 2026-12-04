# Roofline: DeepSeek-V4.1-Flash on 4x H200

Lower bounds for every layout, next to what was measured. Built by `arc/planner/roofline.py`; data in `runs/dsv41-h200/analysis/roofline.json`.

**Hardware.** measured values come from the knowledge base.

| quantity | value | label | source |
| --- | --- | --- | --- |
| hbm_tbs | 4.36 TB/s | measured | knowledge base finding hw/h200/hbm_tbs |
| bf16_tflops | 777.7 TFLOP/s | measured | knowledge base finding hw/h200/bf16_tflops |
| fp8_tflops | 1417.0 TFLOP/s | measured | knowledge base finding hw/h200/fp8_tflops |
| fp4_tflops | not known | measured | knowledge base finding hw/h200/fp4_tflops |
| hbm_read_tbs | 4.36 TB/s | measured | knowledge base finding hw/h200/hbm_read_tbs |
| hbm_copy_tbs | 4.095 TB/s | measured | knowledge base finding hw/h200/hbm_copy_tbs |
| allreduce_gbs | 334.8 GB/s | measured | knowledge base finding hw/h200x4/allreduce_gbs |
| alltoall_gbs | 283.7 GB/s | measured | knowledge base finding hw/h200x4/alltoall_gbs |
| allgather_gbs | 321.7 GB/s | measured | knowledge base finding hw/h200x4/allgather_gbs |
| launch_host_us | 5.67 us | measured | knowledge base finding hw/h200/launch_host_us |
| launch_total_us | 5.678 us | measured | knowledge base finding hw/h200/launch_total_us |
| h2d_gbs | 49.13 GB/s | measured | knowledge base finding hw/h200/h2d_gbs |
| d2h_gbs | 55.34 GB/s | measured | knowledge base finding hw/h200/d2h_gbs |
| allreduce_us | not known | unknown | not known |
| allreduce_graph_us | not known | unknown | not known |
| alltoall_us | not known | unknown | not known |
| alltoall_graph_us | not known | unknown | not known |

**How to read a bound.** The step can't be faster than the largest of three limits: reading the weights (memory), doing the arithmetic (compute) and moving data between GPUs (network). A bound is calculated, never measured. Work that is not counted can only make the real step slower.

## Decode step, 5 drafts

| layout | runs today | users | memory | compute | network | bound (which) | measured | gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP4 + EP4 (InferenceX, Baseten) | no | 1 | 2.06 ms | 0.04 ms | 0.03 ms | 2.06 ms (memory) | not measured | - |
| TP4 + EP4 (InferenceX, Baseten) | no | 2 | 3.46 ms | 0.07 ms | 0.06 ms | 3.46 ms (memory) | not measured | - |
| TP4 + EP4 (InferenceX, Baseten) | no | 4 | 5.88 ms | 0.14 ms | 0.11 ms | 5.88 ms (memory) | not measured | - |
| TP4 + EP4 (InferenceX, Baseten) | no | 8 | 9.56 ms | 0.29 ms | 0.22 ms | 9.56 ms (memory) | not measured | - |
| TP4 + EP4 (InferenceX, Baseten) | no | 16 | 13.8 ms | 0.57 ms | 0.44 ms | 13.8 ms (memory) | not measured | - |
| ADP4 + EP4 | yes | 1 | 3.65 ms | 0.09 ms | 0.05 ms | 3.65 ms (memory) | 21.8 ms | 5.97x |
| ADP4 + EP4 | yes | 2 | 5.04 ms | 0.11 ms | 0.05 ms | 5.04 ms (memory) | not measured | - |
| ADP4 + EP4 | yes | 4 | 7.46 ms | 0.14 ms | 0.05 ms | 7.46 ms (memory) | not measured | - |
| ADP4 + EP4 | yes | 8 | 11.1 ms | 0.29 ms | 0.09 ms | 11.1 ms (memory) | not measured | - |
| ADP4 + EP4 | yes | 16 | 15.4 ms | 0.57 ms | 0.18 ms | 15.4 ms (memory) | not measured | - |
| CP4 + EP4, chunk 2,048 | yes | 1 | 3.65 ms | 0.09 ms | 0.01 ms | 3.65 ms (memory) | 22.8 ms | 6.24x |
| CP4 + EP4, chunk 2,048 | yes | 2 | 5.04 ms | 0.17 ms | 0.03 ms | 5.04 ms (memory) | not measured | - |
| CP4 + EP4, chunk 2,048 | yes | 4 | 7.46 ms | 0.35 ms | 0.06 ms | 7.46 ms (memory) | not measured | - |
| CP4 + EP4, chunk 2,048 | yes | 8 | 11.1 ms | 0.70 ms | 0.11 ms | 11.1 ms (memory) | not measured | - |
| CP4 + EP4, chunk 2,048 | yes | 16 | 15.4 ms | 1.39 ms | 0.22 ms | 15.4 ms (memory) | not measured | - |
| CP4 + EP4, chunk 4,096 (ours) | yes | 1 | 3.65 ms | 0.09 ms | 0.01 ms | 3.65 ms (memory) | 13.5 ms | 3.7x |
| CP4 + EP4, chunk 4,096 (ours) | yes | 2 | 5.04 ms | 0.17 ms | 0.03 ms | 5.04 ms (memory) | not measured | - |
| CP4 + EP4, chunk 4,096 (ours) | yes | 4 | 7.46 ms | 0.35 ms | 0.06 ms | 7.46 ms (memory) | not measured | - |
| CP4 + EP4, chunk 4,096 (ours) | yes | 8 | 11.1 ms | 0.70 ms | 0.11 ms | 11.1 ms (memory) | not measured | - |
| CP4 + EP4, chunk 4,096 (ours) | yes | 16 | 15.4 ms | 1.39 ms | 0.22 ms | 15.4 ms (memory) | 42.4 ms | 2.76x |
| CP4 + EP4, chunk 8,192 | yes | 1 | 3.65 ms | 0.09 ms | 0.01 ms | 3.65 ms (memory) | 15.0 ms | 4.12x |
| CP4 + EP4, chunk 8,192 | yes | 2 | 5.04 ms | 0.17 ms | 0.03 ms | 5.04 ms (memory) | not measured | - |
| CP4 + EP4, chunk 8,192 | yes | 4 | 7.46 ms | 0.35 ms | 0.06 ms | 7.46 ms (memory) | not measured | - |
| CP4 + EP4, chunk 8,192 | yes | 8 | 11.1 ms | 0.70 ms | 0.11 ms | 11.1 ms (memory) | not measured | - |
| CP4 + EP4, chunk 8,192 | yes | 16 | 15.4 ms | 1.39 ms | 0.22 ms | 15.4 ms (memory) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 1 | 3.65 ms | 0.09 ms | 0.01 ms | 3.65 ms (memory) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 2 | 5.04 ms | 0.17 ms | 0.03 ms | 5.04 ms (memory) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 4 | 7.46 ms | 0.35 ms | 0.06 ms | 7.46 ms (memory) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 8 | 11.1 ms | 0.70 ms | 0.11 ms | 11.1 ms (memory) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 16 | 15.4 ms | 1.39 ms | 0.22 ms | 15.4 ms (memory) | not measured | - |
| DP2 x CP2 + EP4 | yes | 1 | 3.65 ms | 0.09 ms | 0.01 ms | 3.65 ms (memory) | not measured | - |
| DP2 x CP2 + EP4 | yes | 2 | 5.04 ms | 0.11 ms | 0.01 ms | 5.04 ms (memory) | not measured | - |
| DP2 x CP2 + EP4 | yes | 4 | 7.46 ms | 0.21 ms | 0.03 ms | 7.46 ms (memory) | not measured | - |
| DP2 x CP2 + EP4 | yes | 8 | 11.1 ms | 0.42 ms | 0.06 ms | 11.1 ms (memory) | not measured | - |
| DP2 x CP2 + EP4 | yes | 16 | 15.4 ms | 0.84 ms | 0.11 ms | 15.4 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 1 | 2.63 ms | 0.05 ms | 0.02 ms | 2.63 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 2 | 4.12 ms | 0.07 ms | 0.02 ms | 4.12 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 4 | 6.91 ms | 0.14 ms | 0.04 ms | 6.91 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 8 | 11.8 ms | 0.29 ms | 0.07 ms | 11.8 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 16 | 19.1 ms | 0.57 ms | 0.15 ms | 19.1 ms (memory) | not measured | - |

## One prompt, read alone

| layout | runs today | tokens | memory | compute | network | bound (which) | measured | gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP4 + EP4 (InferenceX, Baseten) | no | 8,192 | 25.1 ms | 23.1 ms | 18.6 ms | 25.1 ms (memory) | not measured | - |
| TP4 + EP4 (InferenceX, Baseten) | no | 100,000 | 230.7 ms | 277.7 ms | 227.4 ms | 277.7 ms (compute) | not measured | - |
| ADP4 + EP4 | yes | 8,192 | 46.4 ms | 53.0 ms | 30.6 ms | 53.0 ms (compute) | not measured | - |
| ADP4 + EP4 | yes | 100,000 | 479.2 ms | 638.3 ms | 373.8 ms | 638.3 ms (compute) | 12.53 s | 19.62x |
| CP4 + EP4, chunk 2,048 | yes | 8,192 | 46.4 ms | 23.1 ms | 14.0 ms | 46.4 ms (memory) | not measured | - |
| CP4 + EP4, chunk 2,048 | yes | 100,000 | 478.6 ms | 277.7 ms | 170.5 ms | 478.6 ms (memory) | 7.06 s | 14.76x |
| CP4 + EP4, chunk 4,096 (ours) | yes | 8,192 | 27.2 ms | 23.1 ms | 14.0 ms | 27.2 ms (memory) | not measured | - |
| CP4 + EP4, chunk 4,096 (ours) | yes | 100,000 | 248.1 ms | 277.7 ms | 170.5 ms | 277.7 ms (compute) | 2.53 s | 9.09x |
| CP4 + EP4, chunk 8,192 | yes | 8,192 | 17.6 ms | 23.1 ms | 14.0 ms | 23.1 ms (compute) | not measured | - |
| CP4 + EP4, chunk 8,192 | yes | 100,000 | 132.9 ms | 277.7 ms | 170.5 ms | 277.7 ms (compute) | 2.24 s | 8.07x |
| CP4 + EP4, chunk 16,384 | yes | 8,192 | 17.6 ms | 23.1 ms | 14.0 ms | 23.1 ms (compute) | not measured | - |
| CP4 + EP4, chunk 16,384 | yes | 100,000 | 75.3 ms | 277.7 ms | 170.5 ms | 277.7 ms (compute) | not measured | - |
| DP2 x CP2 + EP4 | yes | 8,192 | 27.2 ms | 33.1 ms | 12.4 ms | 33.1 ms (compute) | not measured | - |
| DP2 x CP2 + EP4 | yes | 100,000 | 248.2 ms | 397.9 ms | 151.6 ms | 397.9 ms (compute) | not measured | - |
| TP2 + EP2, 2 replicas | no | 8,192 | 50.2 ms | 23.4 ms | 6.21 ms | 50.2 ms (memory) | not measured | - |
| TP2 + EP2, 2 replicas | no | 100,000 | 460.9 ms | 278.1 ms | 75.8 ms | 460.9 ms (memory) | not measured | - |

## Where the bound order and the measured order disagree

- decode, size 1: the bound says ADP4 + EP4/decode/1 not slower; the measurement says ADP4 + EP4/decode/1 is faster (ADP4 + EP4/decode/1 vs CP4 + EP4, chunk 2,048/decode/1).
- decode, size 1: the bound says the same; the measurement says CP4 + EP4, chunk 4,096/decode/1 is faster (CP4 + EP4, chunk 2,048/decode/1 vs CP4 + EP4, chunk 4,096/decode/1).
- decode, size 1: the bound says the same; the measurement says CP4 + EP4, chunk 8,192/decode/1 is faster (CP4 + EP4, chunk 2,048/decode/1 vs CP4 + EP4, chunk 8,192/decode/1).
- decode, size 1: the bound says the same; the measurement says CP4 + EP4, chunk 4,096/decode/1 is faster (CP4 + EP4, chunk 4,096/decode/1 vs CP4 + EP4, chunk 8,192/decode/1).
- prefill, size 100,000: the bound says the same; the measurement says CP4 + EP4, chunk 8,192/prefill/100000 is faster (CP4 + EP4, chunk 4,096/prefill/100000 vs CP4 + EP4, chunk 8,192/prefill/100000).

## Can a 13.8 ms step go below 6 ms?

Decode rows whose bound is below 6.0 ms, so nothing here rules it out:

- TP4 + EP4/decode/1
- TP4 + EP4/decode/2
- TP4 + EP4/decode/4
- ADP4 + EP4/decode/1
- ADP4 + EP4/decode/2
- CP4 + EP4, chunk 2,048/decode/1
- CP4 + EP4, chunk 2,048/decode/2
- CP4 + EP4, chunk 4,096/decode/1
- CP4 + EP4, chunk 4,096/decode/2
- CP4 + EP4, chunk 8,192/decode/1
- CP4 + EP4, chunk 8,192/decode/2
- CP4 + EP4, chunk 16,384/decode/1
- CP4 + EP4, chunk 16,384/decode/2
- DP2 x CP2 + EP4/decode/1
- DP2 x CP2 + EP4/decode/2
- TP2 + EP2, 2 replicas/decode/1
- TP2 + EP2, 2 replicas/decode/2

## Assumptions

- experts are picked uniformly at random. Real routing may be skewed, so a step can touch fewer different experts than the expected number used here: the memory bound for a decode step is then not a strict lower bound.
- each weight is read once per step at its stored size: FP8 weights 1 byte, the experts 0.53 bytes per parameter with scale.
- the KV cache is read once per step: every user's compressed and indexed rows (1,584 B per context token) and every layer's 128-token window (arc/planner/model.py, lane A's measured layout), split over the CP group, replicated under TP; decode rows are at 8,192 tokens of context per user; a prompt's chunks each read the cache before them.
- the vocabulary head is counted once per step, not once for verify and once for drafts.
- the experts' FP4 weights are multiplied at the FP8 peak rate. H200 has no FP4 unit, so this is faster than it can go.
- a prefill uses the engine's bounded replay: layers 0-20 run on every prompt token, layers 21-39 on the last 140.
- a decode step has 6 verify rows and 5 draft rows per user.
- the hidden state travels as BF16; the sending and receiving directions of a link overlap fully.
- one prompt runs alone in a prefill row. ADP4 gives it one GPU's attention; the other layouts spread it.
- TP rows assume the engine had TP, which it does not (see runs_today).

## What is not measured

Any row marked 'not measured' has no record. The rows with a measurement name their file in the JSON (`measured_ms.source`).
