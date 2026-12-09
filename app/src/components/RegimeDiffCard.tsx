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
      shortVal: '13% peak · 0 thrashing',
      longVal: '94% peak · 83 evictions',
      highlight: true,
    },
    {
      dim: 'Dominant bottleneck',
      shortVal: 'Per-token GDN/MoE decode & launch gaps',
      longVal: 'Warm-prefix MTP loss, prefill queuing & KV pressure',
    },
    {
      dim: 'What Arc compiled',
      shortVal: 'BV=32 fused GDN verify + PDL, 4-in-1 QSA, graphed short prefill',
      longVal: 'Shifted 288 KiB MTP-2 prefix persistence, chunked prefill + interleaving, gmu=0.92',
    },
    {
      dim: 'Verified H200 result (c=16)',
      shortVal: '17,243 tok/s Nightly (1.22× vLLM) · 13,505 Stable',
      longVal: '49,332 tok/s Stable (+39.3%, 0 errors; vLLM failed warmup)',
    },
  ]

  return (
    <div className="card" style={{ padding: compact ? 18 : 24, marginTop: compact ? 16 : 32 }}>
      <div className="row between wrap" style={{ gap: 12, marginBottom: 14 }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Why one engine cannot fit every context length</div>
          <h3 style={{ marginTop: 4, fontSize: compact ? 16.5 : 19 }}>
            Same model (Qwen4-35B-A3B) · Same GPU (1× H200) · Two radically different static builds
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

      <div style={{ overflowX: 'auto' }}>
        <table className="tbl" style={{ fontSize: 13 }}>
          <thead>
            <tr>
              <th style={{ width: '24%', textAlign: 'left' }}>Measured regime property</th>
              <th style={{ width: '38%', textAlign: 'left', color: is40k ? 'var(--arc-ink)' : undefined }}>
                40K Fixed (2,048 → 256){is40k ? ' · viewing' : ''}
              </th>
              <th style={{ width: '38%', textAlign: 'left', color: is131k ? 'var(--arc-ink)' : undefined }}>
                131K AgentX (multi-turn coding){is131k ? ' · viewing' : ''}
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
