# Target: `deepseek-v4.1-flash / h200x4 / fp8_tp4-ep4_1m`

Self-contained compiled target for **DeepSeek-V4.1-Flash** on **4× NVIDIA H200** (`TP4+EP4`, FP8, 1M max context, `neon-tp4-v14`).

## Target-Specific Bottlenecks Eliminated

1. **Steady-State 4K Prefill Cap (`30.1%` GPU share in `v13`):**
   - `chunk=8192` cuts `8,192`-token prefill from `258.3–284.3 ms` (`2 × 4k`) down to `199.1–201.2 ms` (`-22.9%` to `-29.2%`).
   - Raising `scheduler.prefill_budget_while_decoding` from `4096` → `8192` ensures 8K prefill chunks actually fire during steady-state `c=16` traffic while decoders are active.
2. **HBM KV Thrashing at `c=16` (`99.85%` HBM KV occupancy, `1,631` evictions, `95.05%` vs `97.38%` hit rate):**
   - Because DeepSeek-V4.1's MLA/SWA/Compressor KV arena is 100% replicated across all 4 TP ranks (`cp == 1`), Rank 0 owns a single `100 GiB` pinned Host-DRAM `MemoryCacheStorage` (`RESIN_TP_HOST_TIER=1`).
   - On restore, Rank 0 mirrors restored KV slabs to Followers 1–3 via a chunked (`<= 64 MiB` peak scratch) coalesced NVLink broadcast (`CommandTransport` op `cache_broadcast` + `torch._foreach_copy_` unpack), preserving active overlapped decode completions (`self._completion`) with zero pipeline drain.
   - `gmu=0.94` adds `+1.4 GB/GPU` of HBM KV slabs while retaining `~1.7 GB/GPU` activation/graph headroom.
3. **Decode Kernel & Routing Optimizations (Inherited from `v13`):**
   - `b=16 @ 100k` decode step: **`18.31 ms`** (`-12.6%` faster than vLLM's `20.96 ms`).
   - Full `1,319`-Q GSM8K quality: **`96.66%`** (`0.00 pts` vs vLLM, `99.47%` agreement).
