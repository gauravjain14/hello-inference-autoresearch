# Target: `qwen4-35b-a3b / h200x1 / fp8_tp1_32k`

Compiled frontier target for **Qwen4-35B-A3B-FP8** on **1× NVIDIA H200** (`TP1`, FP8, `40K` context, `turbo-v5`).
Built on top of the 100% autonomous zero-support bring-up (`v0 3,071 → r17 9,770 tok/s`) and taken to a **21-for-21 clean sweep over vLLM** across `c=1`, `c=8`, `c=16`, and `1,319-Q GSM8K`.

## Strictly Measured H200 Results (`turbo-v5` vs vLLM · `fixed 2048→256`, `120 s`, `0` errors)

| Concurrency | Metric | Arc · Neon (`turbo-v5`) | vLLM Reference | Delta |
|---|---|---:|---:|---:|
| **`c=1`** | Throughput (`tok/s/GPU`) | **`2,990.9`** | `2,813.2` | **`+6.3%`** |
| **`c=1`** | Interactivity (`p50 / p90 tok/s/u`) | **`358.15 / 339.36`** | `354.06 / 331.62` | **`+1.2% / +2.3%`** |
| **`c=1`** | TTFT (`p50 / p90`) | **`81 ms / 82 ms`** | `94 ms` p50 | **`1.16×` faster** |
| **`c=1`** | p50 ITL | **`2.79 ms`** | `2.82 ms` | **`-1.1%`** |
| **`c=8`** | Throughput (`tok/s/GPU`) | **`12,864.3`** | `10,328.1` | **`+24.6%`** |
| **`c=8`** | Interactivity (`p50 / p90 tok/s/u`) | **`190.68 / 160.78`** | `154.61 / 140.03` | **`+23.3% / +14.8%`** |
| **`c=8`** | TTFT (`p50 / p90`) | **`31 ms / 99 ms`** | `113 ms` p50 | **`3.65×` faster** |
| **`c=8`** | p50 ITL | **`5.24 ms`** | `6.47 ms` | **`-19.0%`** |
| **`c=16`** | Throughput (`tok/s/GPU`) | **`17,612.8`** (`5.74×` v0) | `14,146.4` | **`+24.5%`** |
| **`c=16`** | Interactivity (`p50 / p90 tok/s/u`) | **`129.89 / 114.46`** | `103.93 / 94.42` | **`+25.0% / +21.2%`** |
| **`c=16`** | TTFT (`p50 / p90`) | **`41 ms / 61 ms`** | `116 ms` p50 | **`2.83×` faster** |
| **`c=16`** | p50 ITL | **`7.70 ms`** | `9.62 ms` | **`-20.0%`** |
| **`c=16`** | Prefix Cache Hit / Evictions | **`88.9%` / `0` evictions** | `46.6%` | **`1.91×` hit** |
| **Accuracy** | 1,319-Q GSM8K | **`97.04%`** (`98.71%` agree, `0` empty) | `96.97%` | **`+0.07 pts`** |

## Destination Blueprint for Generalizing the Autoresearcher

Comparing the autonomous run's steady climb (`v0 → r18`: `3,071 → ~10,600 tok/s`) against the `turbo-v5` destination (`17,612.8 tok/s`, `+24.5%` over vLLM) identifies the **5 general compiler primitives** the autoresearcher should synthesize automatically on any new hybrid recurrent + attention MoE:

1. **Coupled Recurrent + KV Prefix Checkpointing (`STATE_BLOCK_TOKENS` + `gmu` sizing):**
   - Auto-detect every recurrent state tensor (`GDN`, `conv1d`, `PLE`, `MTP` target stream) and align state checkpoints to `state_block_tokens = chunk_prefill_tokens` (`2048`), sizing `gmu` (`0.94`) to eliminate evictions while keeping a `>= 6 GB` safety margin (`0` evictions, `88.9%` hit).
2. **Whole-Graph Prefill Coverage (Short Tail + Dense Chunk + Mixed-Batch Partitioning):**
   - Deep hybrid models are 100% Python launch-bound in eager prefill (`~200–250 ms` floor regardless of `T`). Auto-capturing `prefill_short` (`T <= 16`, `B in {1..max_batch}`, `8.7 ms` = `20×` faster), `prefill_chunk` (`ctx=0, T=2048`, `64.8 ms` = `3.1×` faster), and partitioned mixed-batch replay eliminates `99.5%` of eager prefill stalls.
3. **Full-Batch Speculative Decoding (`SPEC_MAX_BATCH = max_batch`, `k = 2`):**
   - Lift `RESIN_QWEN4_SPEC_MAX_BATCH` from `1 → 16` paired with `64`-row bucketed MoE decode (`TILE_ROWS=(16,32,64)`) and 1-launch 3D batched state commit (`gdn_commit`: `30.6 µs`), scaling SpecDec's `~2.09` acceptance length cleanly across `c=1..16` (`11.82 ms` for `36.3 tok/step` at `b=16`).
4. **Multi-Projection GEMM & Epilogue Fusion + Compact Graph Width Buckets:**
   - Fuse same-input projections (`Q+Gate+K+V+Indexer` 4-in-1: `48 → 12` GEMMs), fuse `GDN` verify (`BV=32` + PDL + exact `libdevice` sigmoid), and bucket graph widths (`2560`, `4096`, `max_seq_len`) so sparse/top-k attention scales with live context rather than `max_seq_len`.
5. **Formal Tier 0.5 Gate Enforcement (`0%` serving cost):**
   - Gate every recurrent checkpoint, speculative rollback, and CUDA-graph padding mask with Z3 SMT (`GDNRecurrentAlignment`, `SpecRollbackIdempotence`, `PrefixLineageExactness`) plus 0-ULP eager-vs-graph parity before promoting to `targets/`.
