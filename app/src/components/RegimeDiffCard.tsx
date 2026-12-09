/** Side-by-side factual proof of why context length itself requires different static optimizations.
 *  Every metric below is strictly measured on 1× NVIDIA H200 (Qwen/Qwen4-35B-A3B-FP8). */
export function RegimeDiffCard({
  currentContext,
  compact,
}: {
  currentContext?: number
  compact?: boolean
}) {
  const is131k = (currentContext ?? 0) >= 65536
  const is40k = currentContext !== undefined && !is131k
  const rows: { dim: string; shortVal: string; longVal: string; highlight?: boolean }[] = [
    {
      dim: 'GPU step time split (c=16)',
      shortVal: '89% Decode · 11% Prefill',
      longVal: '86% Prefill · 14% Decode',
      highlight: true,
    },
    {
      dim: 'Peak KV cache pressure',
      shortVal: '13% peak · 0 evictions',
      longVal: '94% peak · 83 evictions (start trace)',
      highlight: true,
    },
    {
      dim: 'Dominant bottleneck',
      shortVal: 'Per-token recurrent/MoE decode & launch gaps',
      longVal: 'Warm-prefix speculation loss, prefill queuing & KV pressure',
    },
    {
      dim: 'Compiled in latest build',
      shortVal: 'Fused recurrent verify + overlapped launches, 4-in-1 attention, graphed short prefill',
      longVal: 'UVA zero-copy FP8 PLE CPU offload (90.6 GB KV), 2-token warm-prefix draft cache, boundary-retention KV, fused SM90 QSA prefill + merged GEMMs',
    },
    {
      dim: 'Prefill & decode step (H200)',
      shortVal: '7.6 ms b=1 decode · 17,243 tok/s Nightly (batched MTP-2)',
      longVal: '979.8 ms 36K prefill (−31.8%) · 7.97 ms b=16 decode · 90.63 GB HBM KV (1,352 slabs) · 96.89% GSM8K',
    },
    {
      dim: 'Verified H200 result',
      shortVal: '17,243 tok/s Nightly (1.22× vLLM @ c=16) · 13,505 Stable',
      longVal: '30,302 tok/s @ c=16 (+7.4% tput, +59% p90i, −55% p90 TTFT vs r3, 0 err, official 3,600 s; vLLM ref 34,821)',
    },
  ]

  return (
    <div className="card" style={{ padding: compact ? 18 : 24, marginTop: compact ? 18 : 32 }}>
      <div className="row between wrap" style={{ gap: 12, marginBottom: 14 }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Why context length itself changes the compiler</div>
          <h3 style={{ marginTop: 4, fontSize: compact ? 16.5 : 19 }}>
            Same model (Qwen4-35B-A3B) · Same GPU (1× H200) · Two radically different inference engines
          </h3>
        </div>
        <div className="row gap-8 wrap">
          {!is40k && (
            <a href="#/m/qwen4-35b-a3b~h200x1~fp8_tp1_32k" className="btn ghost" style={{ height: 28, fontSize: 12, padding: '0 10px' }}>
              Inspect 40K build →
            </a>
          )}
          {!is131k && (
            <a href="#/m/qwen4-35b-a3b~h200x1~fp8_tp1_131k_agentx" className="btn ghost" style={{ height: 28, fontSize: 12, padding: '0 10px' }}>
              Inspect 131K build →
            </a>
          )}
        </div>
      </div>

      {/* Instant visual contrast bar: 89/11 Decode vs 14/86 Prefill */}
      <div className="grid opt-grid" style={{ gridTemplateColumns: '1fr 1fr', gap: 12, marginBottom: 16 }}>
        <div className="card inset" style={{ padding: '10px 14px' }}>
          <div className="row between" style={{ fontSize: 12, marginBottom: 6 }}>
            <b style={{ color: is40k ? 'var(--arc-ink)' : 'var(--ink)' }}>40K Fixed (2,048 → 256)</b>
            <span className="faint">Decode-bound · 13% peak KV</span>
          </div>
          <div className="row" style={{ height: 18, borderRadius: 6, overflow: 'hidden', gap: 2 }}>
            <div style={{ width: '89%', height: '100%', background: 'var(--arc)', color: '#fff', fontSize: 10.5, fontWeight: 600, display: 'flex', alignItems: 'center', paddingLeft: 8 }}>Decode 89%</div>
            <div style={{ width: '11%', height: '100%', background: 'var(--violet)', color: '#fff', fontSize: 10, fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>11%</div>
          </div>
        </div>
        <div className="card inset" style={{ padding: '10px 14px' }}>
          <div className="row between" style={{ fontSize: 12, marginBottom: 6 }}>
            <b style={{ color: is131k ? 'var(--arc-ink)' : 'var(--ink)' }}>131K Multi-Turn Coding (AgentX)</b>
            <span className="faint">Prefill-bound · 94% peak KV</span>
          </div>
          <div className="row" style={{ height: 18, borderRadius: 6, overflow: 'hidden', gap: 2 }}>
            <div style={{ width: '14%', height: '100%', background: 'var(--arc)', color: '#fff', fontSize: 10, fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>14%</div>
            <div style={{ width: '86%', height: '100%', background: 'var(--violet)', color: '#fff', fontSize: 10.5, fontWeight: 600, display: 'flex', alignItems: 'center', paddingLeft: 8 }}>Prefill 86%</div>
          </div>
        </div>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table className="tbl" style={{ fontSize: 13 }}>
          <thead>
            <tr>
              <th style={{ width: '24%', textAlign: 'left' }}>Measured regime property</th>
              <th style={{ width: '38%', textAlign: 'left', color: is40k ? 'var(--arc-ink)' : undefined }}>
                40K Fixed (2,048 → 256){is40k ? ' · viewing' : ''}
              </th>
              <th style={{ width: '38%', textAlign: 'left', color: is131k ? 'var(--arc-ink)' : undefined }}>
                131K Multi-Turn Coding{is131k ? ' · viewing' : ''}
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.dim}>
                <td style={{ textAlign: 'left', fontWeight: 560, color: 'var(--ink-2)' }}>{r.dim}</td>
                <td style={{ textAlign: 'left', fontWeight: r.highlight ? 600 : 450, color: r.highlight ? 'var(--ink)' : 'var(--ink-2)' }}>{r.shortVal}</td>
                <td style={{ textAlign: 'left', fontWeight: r.highlight ? 600 : 450, color: r.highlight ? 'var(--ink)' : 'var(--ink-2)' }}>{r.longVal}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
