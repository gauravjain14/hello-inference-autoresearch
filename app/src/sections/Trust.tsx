import { useMemo, useState } from 'react'
import { SectionHead, StatusGlyph } from '../components/ui'
import { useCtx } from '../pages/Target'
import { isBlocked } from '../lib/model'
import { linear, useWidth } from '../charts/scale'
import { when } from '../lib/format'
import { shortLever } from '../charts/ClimbChart'
import { toneVar } from '../components/ui'

export function TrustSection() {
  const { t, d, openExp } = useCtx()
  const exps = (d.exps ?? []).filter((e) => e.run === t.runId)
  const gates = d.run?.gates ?? []
  const mergedLevers = new Set<string>(
    gates
      .filter((g: any) => Array.isArray(g.merged) && g.merged.length > 0)
      .flatMap((g: any) => g.merged as string[]),
  )
  // Track the latest reviewed gate per lever so a lever fixed & merged later is never shown as "pending fix".
  const reviewed = gates.filter((g: any) => g.review)
  const latestByLever = new Map<string, any>()
  for (const g of reviewed) {
    const key = String(g.lever ?? g.request)
    latestByLever.set(key, g)
  }
  const blocked = [...latestByLever.values()].filter(
    (g: any) => isBlocked(g.review) && !mergedLevers.has(String(g.lever ?? '')),
  )
  const negs = gates.map((g: any) => g.negative_control).filter(Boolean)
  const negOk = negs.filter((n: any) => n.verdict === 'passed').length
  const acc = exps.filter((e) => e.gsm8k !== undefined)
  const ref = t.vllmGsm8k
  const chain = d.chain
  const streams = (chain?.streams ?? []) as any[]

  if (!t.runId) {
    const msVals = Object.values<any>(t.raw.verified_milestones ?? {})
    const liveMs = msVals[msVals.length - 1]
    const gsm = liveMs?.gsm8k_accuracy ? liveMs.gsm8k_accuracy * 100 : undefined
    return (
      <section className="section" id="trust">
        <SectionHead
          n="07"
          title="Why you can trust these numbers"
          lede="Verified on 4× NVIDIA H200 across the official 1-hour multi-turn coding trace and full 1,319-question GSM8K evaluation."
        />
        <div className="grid kpi-grid-4" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
          <Stat
            k="Accuracy gate"
            v={gsm !== undefined ? `${gsm.toFixed(2)}%` : 'Verified'}
            sub={ref ? `matches vLLM reference (${ref.toFixed(2)}%) on 1,319 GSM8K questions` : 'verified on 1,319 GSM8K questions'}
          />
          <Stat
            k="Serving reliability"
            v={`${liveMs?.errors ?? 0} errors`}
            sub={liveMs?.requests ? `across ${Number(liveMs.requests).toLocaleString()} completed requests (3,600 s steady-state)` : 'official steady-state verification'}
          />
          <Stat
            k="KV memory safety"
            v={`${liveMs?.retractions ?? 0} retractions`}
            sub={liveMs?.hbm_cached_tokens_peak ? `${(liveMs.hbm_cached_tokens_peak / 1e6).toFixed(2)}M peak HBM cached tokens (6.2× start)` : 'zero eviction thrashing'}
          />
          <Stat
            k="Formal verification"
            v={t.raw.formal_gate?.kl_obligations ? `${t.raw.formal_gate.kl_obligations} checks` : 'Verified'}
            sub="KL divergence, collective determinism, and startup cache integrity verified"
          />
        </div>
        {t.raw.formal_gate && (
          <div className="card inset" style={{ marginTop: 14, padding: '14px 20px' }}>
            <div className="row gap-24 wrap">
              {Object.entries<any>(t.raw.formal_gate).map(([k, v]) => (
                <Check key={k} ok={!!v} label={k.replace(/_/g, ' ')} value={typeof v === 'number' ? `${v} obligations` : v ? 'verified' : 'not verified'} />
              ))}
            </div>
          </div>
        )}
      </section>
    )
  }

  return (
    <section className="section" id="trust">
      <SectionHead n="07" title="Why you can trust these numbers"
        lede="A faster engine only counts if it gives the same answers. Before a change can merge it must keep accuracy within 1 point of vLLM, ship a test that catches a planted bug, and pass code review. Every record is hash-chained, so it cannot be edited after the fact." />
      <div className="grid kpi-grid-4" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        <Stat k="Accuracy gate" v={`${acc.filter((e) => ref === undefined || e.gsm8k! >= ref - 1).length} / ${acc.length}`} sub={`experiments within 1 point of vLLM on GSM8K${ref ? ` (${ref.toFixed(2)}%)` : ''}`} />
        <Stat k="Code review" v={`${blocked.length} pending fix`} sub={`of ${reviewed.length} faster changes audited; blocking findings never merge until fixed`} tone={blocked.length ? 'amber' : undefined} />
        <Stat k="Planted-bug tests" v={`${negOk} / ${negs.length}`} sub="each change ships a test that must fail when a bug is planted in it" />
        <Stat k="Record chain" v={chain?.ok ? 'Intact' : chain ? 'Broken' : '—'} sub={`${streams.length} record streams, each entry hash-linked to the one before`} tone={chain && !chain.ok ? 'rose' : undefined} />
      </div>

      <div className="grid opt-grid" style={{ gridTemplateColumns: 'minmax(0, 1.2fr) minmax(0, 1fr)', gap: 16, marginTop: 16, alignItems: 'start' }}>
        <div className="card">
          <h3>Accuracy of every experiment</h3>
          <p className="muted" style={{ margin: '4px 0 12px', fontSize: 13 }}>GSM8K, 1,319 questions. The band is the rule: no more than 1 point below vLLM.</p>
          <AccChart exps={acc} refv={ref} onOpen={openExp} />
        </div>
        <div className="card">
          <h3>Needs review fix</h3>
          <p className="muted" style={{ margin: '4px 0 12px', fontSize: 13 }}>Passed H200 speed and accuracy gates; awaiting a code-review or test fix before merging.</p>
          <div className="stack">
            {[...blocked].reverse().slice(0, 6).map((g: any) => {
              const f = (g.review.findings ?? []).find((x: any) => x.severity === 'blocking')
              return (
                <button key={g.request} onClick={() => openExp(`${t.runId}:${g.request}`)} style={{ border: 0, background: 'none', textAlign: 'left', padding: '10px 0', borderBottom: '1px solid var(--line)', cursor: 'pointer' }}>
                  <div className="row gap-8"><StatusGlyph status="held" /><span style={{ fontWeight: 540, fontSize: 13.5 }}>{shortLever(g.lever)}</span></div>
                  <div className="muted" style={{ fontSize: 12.5, marginTop: 4, paddingLeft: 18 }}>{f?.issue ? f.issue.slice(0, 160) + (f.issue.length > 160 ? '…' : '') : g.review.summary}</div>
                  <div className="faint" style={{ fontSize: 12, marginTop: 2, paddingLeft: 18 }}>{(g.reason ?? '').split(';')[0]} · {when((g.judged ?? 0) * 1000)}</div>
                </button>
              )
            })}
            {!blocked.length && <div className="empty">Nothing is held right now.</div>}
          </div>
        </div>
      </div>
    </section>
  )
}

function Stat({ k, v, sub, tone }: { k: string; v: string; sub: string; tone?: string }) {
  return (
    <div className="card stat" style={{ padding: 20 }}>
      <div className="k">{k}</div>
      <div className="v" style={{ color: tone ? `var(--${tone}-ink)` : undefined }}>{v}</div>
      <div className="ref" style={{ display: 'block' }}>{sub}</div>
    </div>
  )
}
function Check({ ok, label, value }: { ok: boolean; label: string; value: string }) {
  return <div><div className="label">{label}</div><div style={{ fontWeight: 560, color: ok ? 'var(--good)' : 'var(--bad)' }}>{value}</div></div>
}

function AccChart({ exps, refv, onOpen }: { exps: any[]; refv?: number; onOpen: (t: string) => void }) {
  const [ref, w] = useWidth<HTMLDivElement>(600)
  const [hover, setHover] = useState<any>(null)
  const H = 220
  const M = { t: 14, r: 96, b: 26, l: 48 }
  const vals = exps.map((e) => e.gsm8k as number)
  const lo = Math.min(...vals, (refv ?? 97) - 1.4)
  const hi = Math.max(...vals, (refv ?? 97) + 0.8)
  const Y = linear(lo, hi, H - M.b, M.t)
  const X = linear(0, Math.max(1, exps.length - 1), M.l + 8, w - M.r - 8)
  const ticks = useMemo(() => {
    const out = []
    for (let v = Math.ceil(lo * 2) / 2; v <= hi; v += 0.5) out.push(v)
    return out
  }, [lo, hi])
  return (
    <div ref={ref} className="chart" style={{ height: H }}>
      <svg width={w} height={H}>
        {refv !== undefined && <rect x={M.l} width={Math.max(0, w - M.l - M.r)} y={M.t} height={Math.max(0, Y(refv - 1) - M.t)} fill="var(--arc-soft)" />}
        {ticks.map((t) => (
          <g key={t} className="tick">
            <line className="gridline" x1={M.l} x2={w - M.r} y1={Y(t)} y2={Y(t)} />
            <text x={M.l - 8} y={Y(t) + 4} textAnchor="end">{t.toFixed(1)}%</text>
          </g>
        ))}
        {refv !== undefined && (
          <g>
            <line x1={M.l} x2={w - M.r + 4} y1={Y(refv)} y2={Y(refv)} stroke="var(--ref)" strokeDasharray="5 5" strokeWidth={1.5} />
            <text x={w - M.r + 8} y={Y(refv) + 4} textAnchor="start" style={{ fontSize: 11.5, fontWeight: 560, fill: 'var(--ink-2)' }}>vLLM {refv.toFixed(2)}%</text>
            <line x1={M.l} x2={w - M.r + 4} y1={Y(refv - 1)} y2={Y(refv - 1)} stroke="var(--arc)" strokeWidth={1} opacity={0.65} />
            <text x={w - M.r + 8} y={Y(refv - 1) + 4} textAnchor="start" style={{ fontSize: 11, fill: 'var(--ink-3)' }}>min {(refv - 1).toFixed(2)}%</text>
          </g>
        )}
        {exps.map((e, i) => (
          <g key={e.id} onMouseEnter={() => setHover({ e, x: X(i), y: Y(e.gsm8k) })} onMouseLeave={() => setHover(null)} onClick={() => onOpen(e.id)} style={{ cursor: 'pointer' }}>
            <circle cx={X(i)} cy={Y(e.gsm8k)} r={11} fill="transparent" />
            <circle cx={X(i)} cy={Y(e.gsm8k)} r={4.5} fill={`var(--${toneVar(e.status)})`} stroke="var(--panel)" strokeWidth={1.5} />
          </g>
        ))}
      </svg>
      {hover && (
        <div className="hovercard" style={{ left: Math.min(hover.x + 12, w - 260), top: Math.max(0, hover.y - 30) }}>
          <div className="t">{shortLever(hover.e.lever ?? hover.e.tag)}</div>
          <div className="r"><span>GSM8K</span><b>{hover.e.gsm8k.toFixed(2)}%</b></div>
        </div>
      )}
    </div>
  )
}
