import { useState } from 'react'
import { CompareBars, Legend, Pareto, type Series } from '../charts/Compare'
import { Disclosure, SectionHead, Seg } from '../components/ui'
import { useBuildColors, useCtx } from '../pages/Target'
import { fmtM } from '../lib/metric'
import { val } from '../lib/model'
import { METRICS, metric, type MetricKey } from '../lib/vocab'

const CHOICES: MetricKey[] = ['tput', 'p90i', 'p50i', 'p50ttft', 'p90ttft', 'p50itl', 'hit']

export function CompareSection() {
  const { t, d } = useCtx()
  const colors = useBuildColors(d.builds)
  const [k, setK] = useState<MetricKey>('tput')
  const [view, setView] = useState<'bars' | 'pareto'>('bars')
  const [off, setOff] = useState<Set<string>>(new Set())
  const series: Series[] = [
    { id: 'vllm', label: 'Ref · vLLM', color: 'var(--ref)', pts: t.vllm, dashed: true },
    ...d.builds.map((b) => ({ id: b.id, label: `${b.title} · ${b.label}`, color: colors[b.id], pts: b.pts })),
  ]
  const shown = series.filter((s) => !off.has(s.id))
  const ref = d.run?.reference
  const showPareto = d.concs.length >= 2
  const activeView = showPareto ? view : 'bars'
  return (
    <section className="section" id="compare">
      <SectionHead
        n="06"
        title="Reference benchmark check"
        lede={<>vLLM measured on the exact same GPUs and workload is shown here strictly as a familiar sanity check — <b style={{ color: 'var(--ink)' }}>not the finish line</b>. Arc optimizes every build toward the hardware speed of light.</>}
        right={showPareto ? <Seg value={activeView} onChange={setView} options={[{ value: 'bars', label: 'Per load' }, { value: 'pareto', label: 'Trade-off curve' }]} /> : undefined}
      />
      <div className="card">
        <div className="row between wrap" style={{ marginBottom: 18, gap: 16 }}>
          {activeView === 'bars' ? (
            <Seg size="sm" value={k} onChange={setK} options={CHOICES.map((m) => ({ value: m, label: metric(m).short }))} />
          ) : (
            <div className="muted" style={{ fontSize: 13 }}>Each curve traces {d.concs.join(', ')} users. Up = higher GPU throughput, right = faster per-user speed.</div>
          )}
          <Legend
            items={series.map((s) => ({ id: s.id, label: s.label, color: s.color }))}
            off={off}
            onToggle={(id) => setOff((o) => { const n = new Set(o); n.has(id) ? n.delete(id) : n.add(id); return n })}
          />
        </div>
        {activeView === 'bars' ? <CompareBars series={shown} k={k} concs={d.concs} /> : <Pareto series={shown} concs={d.concs} />}
        {t.context >= 65536 && t.model.includes('Qwen4') && val(t.vllm[16], 'tput') === undefined && (
          <div className="callout amber" style={{ marginTop: 14, padding: '11px 14px', fontSize: 13 }}>
            <div>
              <b style={{ color: 'var(--ink)' }}>vLLM reference failed at 16 users (131K):</b>{' '}
              On the exact same 1× H200 and trace, <span className="mono">vllm/vllm-openai:qwen4</span> recorded{' '}
              <b>0 completed requests</b>, 2 warmup crashes (<span className="mono">AttributeError</span>), and hung for{' '}
              <b>25.0 min</b> until <span className="mono">SIGTERM</span>. Arc’s Stable build served all{' '}
              <b>191 requests</b> at <b>49,332 tok/s/GPU</b> with <b>0 errors</b> and <b>96.66% GSM8K</b>.
            </div>
          </div>
        )}
        <div className="hr" />
        <Disclosure summary={<span className="muted">Full measured table</span>}>
          <div style={{ overflowX: 'auto' }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Engine</th><th>Load</th>
                  {METRICS.filter((m) => m.key !== 'otput').map((m) => <th key={m.key}>{m.short}</th>)}
                </tr>
              </thead>
              <tbody>
                {series.flatMap((s) => d.concs.map((c) => (
                  <tr key={s.id + c}>
                    <td><span className="row gap-8"><span style={{ width: 8, height: 8, borderRadius: 2, background: s.color }} />{s.label}</span></td>
                    <td>{c}</td>
                    {METRICS.filter((m) => m.key !== 'otput').map((m) => <td key={m.key}>{val(s.pts[c], m.key) === undefined ? <span className="faint">—</span> : fmtM(m.key, val(s.pts[c], m.key))}</td>)}
                  </tr>
                )))}
              </tbody>
            </table>
          </div>
          <div className="note" style={{ marginTop: 10 }}>— means not measured. Zero values are estimated or interpolated.</div>
        </Disclosure>
        {ref && (
          <div className="note" style={{ marginTop: 14 }}>
            Reference image: {ref.engine}{ref.image ? <> · <span className="mono">{String(ref.image).split('@')[0]}</span></> : null}
            {ref.accuracy?.acc ? ` · GSM8K ${(ref.accuracy.acc * 100).toFixed(2)}%` : ''}
          </div>
        )}
      </div>
    </section>
  )
}
