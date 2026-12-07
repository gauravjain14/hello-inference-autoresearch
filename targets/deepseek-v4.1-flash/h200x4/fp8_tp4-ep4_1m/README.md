# Target: `deepseek-v4.1-flash / h200x4 / fp8_tp4-ep4_1m`

Self-contained compiled target for **DeepSeek-V4.1-Flash** on **4× NVIDIA H200** (`TP4+EP4`, FP8, `1M` max context, **`neon-tp4-v15`**).

## Strictly Measured Official `3,600 s` `--fresh` `c=16` AgentX Results (`neon-tp4-v15` vs vLLM)

| Metric | Arc · Neon (`neon-tp4-v15`) | vLLM v0.33.0 Ref | Delta |
|---|---:|---:|---:|
| **Total Throughput (`tok/s/GPU`)** | **`26,788.5`** | `26,463.2` | **`+1.23%` (`+325.3`)** |
| **p50 Interactivity (`tok/s/user`)** | **`199.69`** | `188.68` | **`+5.8%`** |
| **p50 TTFT** | **`205 ms`** | `275 ms` | **`-25.5%` (`1.34×` faster)** |
| **p50 ITL** | **`5.01 ms`** | `5.30 ms` | **`-5.5%`** |
| **p90 Interactivity (`tok/s/user`)** | **`104.59`** (`+33.1` vs `v13`) | `114.29` | `0.915×` |
| **Peak HBM Cached Tokens** | **`35.23M`** (`6.2×` `v14`) | `20.0M` | **`1.76×`** |
| **Prefix Cache Hit Rate** | **`96.72%`** | `97.38%` | `-0.66 pts` |
| **Decode Step `b=16 @ 100K`** | **`18.31 ms`** (`v13/v14`) | `20.96 ms` | **`-12.6%`** |
| **Requests / Errors / Retractions** | **`2,520` / `0` / `0`** | `2,511` / `0` | **`0` errors** |
| **1,319-Q GSM8K** | **`96.66%`** (`99.47%` agree) | `96.66%` | **`0.00 pts` (bit-exact)** |

## Target-Specific Bottlenecks Eliminated in `neon-tp4-v15`

1. **Window-Only SWA KV Publish (`RESIN_M_WINDOW_PUBLISH=1`, `6.2×` HBM KV expansion):**
   - `PagedKvResources::publish()` freezes only the 3-slab sliding-window read window (`pool.share_request_window`) instead of all 131 historical SWA slabs (`41.06 GB` leaked in `v14`), expanding live HBM `COMPRESSED` KV from `5.68M → 35.23M` tokens (`0` retractions).
2. **Aligned Prompt-End Snapshot Retention (`RESIN_M_WINDOW_PUBLISH=1` + `RESIN_STACK_NO_TAIL_SPLIT=1`):**
   - Preserves aligned prompt-end boundaries on sampling prefill steps while skipping duplicate decode republishes in `O(1)`, lifting steady-state cache hit from `94.95% → 96.72%` and cutting `p50 TTFT` from `343 ms → 205 ms`.
3. **Continuation Tail Overlap + Fast TP Control (`RESIN_M_CONTINUATION_TAIL=1`, `RESIN_M_FAST_TP_CONTROL=1`):**
   - Relaxes `remaining <= 12` sync decode drop-off, widens continuation leases `1 → 4` pages (`512` tokens), skips redundant Gloo graph votes on `attn_dp == 1`, and tunes `decode_turns=(8, true)` + `max_batch_tokens=16384` + `RESIN_METRICS_INTERVAL_SECS=5`.
4. **Decode Kernel & Prefill Speed of Light (Inherited from `v13`/`v14`):**
   - `chunk=8192`, `prefill_budget_while_decoding=8192` (`173.4 ms` 8K prefill), `b=1` `9.02 ms`, `b=16 @ 100K` `18.31 ms` (`-12.6%` vs vLLM), plus optional `100 GiB` Replicated TP4 Host-DRAM KV tier (`RESIN_TP_HOST_TIER=1`) for >35M-token agent fleets.
