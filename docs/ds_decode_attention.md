# DeepSeek-V4.1 decode attention (sparse MLA): split, floor, vLLM, and our own kernel

The lead, 2026-12-04 (owner: DeepSeek only). From `runs/profile-dsv41-h200x4-1203` B-1 (rank 0, 40 steps; draft_tokens
5, so 6 rows per user; cp 4, attn_tp 1, 64 heads per GPU):

| window | `_k1_main` | `_k1_combine` | separate KV gather |
|---|---|---|---|
| D2, 1 user @100k | 1.622 ms/step, 41.9 calls (38.7 us/call) | 0.140 ms/step, 37 calls (3.8 us/call) | none (K1 reads the FP8/FP4 rows itself; `_load_kv_index_kernel` 0.003 ms) |
| D4, 32 users @100k | 7.345 ms/step, 41.9 calls (175 us/call) | 1.037 ms/step, 37 calls (28 us/call) | none |

Floor (op model, not measured): per GPU per layer call at 192 rows with a quarter of each row's 640 keys (128 FP8 window +
512 FP4 top-k), 4 x 192 x 64 x 160 x 512 = 4.0 GFLOP (4.6 us at 879 TFLOP/s) and Q 12.6 MB + O 12.6 MB + KV 1.7-9.9 MB
(6-8 us at 4.43 TB/s): about 8 us against 203 us.

## Bench (two images, one H200 each, launch class, guarded)

Shapes: `kar/tasks/K1d_sparse_decode/shapes.py` (16 rows: 16 users x 1; 96: 16 x 6; 192: 32 x 6; C1 and C2; 100k; every
key of a row, plus a quarter shape with top-k 128). Ours: `kar/engine_bench.py K1d_sparse_decode standins:k1_native`
(K1 main + combine, the engine's kernel). vLLM v0.33.0: `kar/vllm_attn_bench.py bench --task K1d_sparse_decode`
(`flash_mla_with_kvcache`, sparse FP8 decode with the extra cache, on V4 records; vLLM's record, not ours).

Prediction, written before the runs (from lane K's verify numbers at 32k-128k: vLLM 21/37/83/127 us, K1 33/61/182/270
us for 6/48/192/384 rows):

| shape | K1 (main + combine) | vLLM FlashMLA decode |
|---|---|---|
| 16 rows C1 | 30-40 us | 20-30 us |
| 96 rows C1 | 80-110 us | 45-60 us |
| 192 rows C1 | 170-200 us | 75-95 us |
| 192 rows C2 | 170-200 us | 75-95 us |
| 192 rows, top-k 128 | 70-100 us | not run (vLLM's shard is TP, not CP) |
