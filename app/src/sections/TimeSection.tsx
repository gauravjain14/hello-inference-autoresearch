import { useEffect, useMemo, useState } from 'react'
import { Lines } from '../charts/Small'
import { ForwardPassTimeline } from '../components/ForwardPassTimeline'
import { Disclosure, Info, SectionHead, Seg, StatusGlyph } from '../components/ui'
import { useCtx } from '../pages/Target'
import { displayIter, ms, num, when } from '../lib/format'
import { val, type Exp } from '../lib/model'
import { subsystemProfiles } from '../lib/profiles'
import { phaseName, PHASES, regimeName, STATUS, SUBSYSTEMS, type Status } from '../lib/vocab'
import { shortLever } from '../charts/ClimbChart'

const LEVER_STATUS: Record<string, { name: string; status: Status }> = {
  merged: { name: 'Merged', status: 'kept' },
  review_blocked: { name: 'Needs review fix', status: 'held' },
  valley_staged: { name: 'Valley step', status: 'staged' },
  rejected: { name: 'Rejected', status: 'rejected' },
  neutral: { name: 'No change', status: 'neutral' },
  failed: { name: 'Build failed', status: 'failed' },
  staffed: { name: 'In progress', status: 'pending' },
  proposed: { name: 'Queued', status: 'pending' },
  parked: { name: 'Parked', status: 'neutral' },
}

export function TimeSection() {
  const { d, t, regime, setRegime, profilerVar } = useCtx()
  const latest = [...d.history].reverse().find((h) => h.rows.length)
  const regimes = useMemo(() => [...new Set((latest?.rows ?? []).map((r: any) => r.regime))] as string[], [latest])
  const [phase, setPhase] = useState('')
  useEffect(() => {
    if (!regime && regimes.length) setRegime(regimes.find((r) => /b16/.test(r)) ?? regimes[0])
  }, [regimes, regime, setRegime])
  const rows = (latest?.rows ?? []).filter((r: any) => r.regime === regime)
  const total = rows.find((r: any) => r.total)
  const parts = rows.filter((r: any) => !r.total && (r.measured_ms > 0 || r.floor_ms > 0))
  useEffect(() => {
    if (parts.length && !parts.find((p: any) => p.phase === phase)) setPhase([...parts].sort((a: any, b: any) => b.gap_ms - a.gap_ms)[0].phase)
  }, [regime, parts.length])
  const max = Math.max(...parts.map((p: any) => Math.max(p.measured_ms, p.floor_ms)), 0.001)

  const sel = parts.find((p: any) => p.phase === phase)
  const pctLeft = total && total.measured_ms > 0 ? (total.gap_ms / total.measured_ms) * 100 : 0

  return (
    <section className="section" id="time">
      <SectionHead
        n="04"
        title="Forward pass & distance to speed of light"
        lede={<>Start with the high-level <b style={{ color: 'var(--ink)' }}>Decode and Prefill operator timeline</b> from H200 CUPTI traces, then inspect each phase against its <b style={{ color: 'var(--ink)' }}>hardware speed-of-light floor</b> (measured memory bandwidth and tensor compute).</>}
        right={regimes.length > 0 && <Seg size="sm" value={regime} onChange={setRegime} options={regimes.map((r) => ({ value: r, label: regimeName(r).replace('Decode · ', '').replace('Prefill · ', 'Prefill ') }))} />}
      />

      {/* 1. HIGH-LEVEL NSIGHT-STYLE FORWARD-PASS TIMELINE (FIRST!) */}
      <ForwardPassTimeline data={d.forwardPass} loading={d.forwardPassLoading} forcedVarId={profilerVar} />

      {/* 2. DISTANCE TO HARDWARE SPEED OF LIGHT (FLOOR BARS) */}
      {latest ? (
        <div className="grid opt-grid" style={{ gridTemplateColumns: 'minmax(0, 1.25fr) minmax(0, 1fr)', gap: 16, alignItems: 'start' }}>
          <div className="card">
            <div className="row between wrap" style={{ alignItems: 'flex-end', gap: 12 }}>
              <div>
                <div className="eyebrow">Hardware floor comparison</div>
                <div className="label" style={{ marginTop: 4 }}>{regimeName(regime)}</div>
                <div className="row gap-12 wrap" style={{ alignItems: 'baseline', marginTop: 4 }}>
                  <span style={{ fontSize: 38, fontWeight: 560, letterSpacing: '-0.03em' }}>{ms(total?.measured_ms ?? parts[0]?.measured_ms)}</span>
                  <span className="muted">measured</span>
                  <span style={{ fontSize: 22, fontWeight: 540, marginLeft: 12 }}>{ms(total?.floor_ms ?? parts[0]?.floor_ms)}</span>
                  <span className="muted">speed of light</span>
                </div>
              </div>
              {total && <div style={{ textAlign: 'right' }}><div className="label">Remaining to speed of light</div><div style={{ fontSize: 22, fontWeight: 560, color: 'var(--amber-ink)' }}>{ms(total.gap_ms)} · {pctLeft.toFixed(0)}%</div></div>}
            </div>

            <div className="stack" style={{ marginTop: 22 }}>
              {parts.map((p: any) => {
                const on = p.phase === phase
                return (
                  <button key={p.phase} onClick={() => setPhase(p.phase)} style={{ border: 0, background: on ? 'var(--panel-2)' : 'transparent', borderRadius: 12, padding: '10px 12px', margin: '0 -12px', textAlign: 'left', cursor: 'pointer', boxShadow: on ? '0 0 0 1px var(--line)' : undefined }}>
                    <div className="row between" style={{ fontSize: 13 }}>
                      <span style={{ fontWeight: on ? 600 : 520 }}>{phaseName(p.phase)}</span>
                      <span className="tnum"><b style={{ fontWeight: 600 }}>{ms(p.measured_ms)}</b><span className="muted"> · floor {ms(p.floor_ms)}{p.at_floor ? ' · at floor' : ''}</span></span>
                    </div>
                    <div style={{ position: 'relative', height: 12, marginTop: 7, background: 'var(--sunk)', borderRadius: 6 }}>
                      <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${(Math.min(p.measured_ms, p.floor_ms) / max) * 100}%`, background: 'var(--arc)', borderRadius: 6 }} />
                      {p.measured_ms > p.floor_ms && (
                        <div style={{ position: 'absolute', left: `calc(${(p.floor_ms / max) * 100}% + 2px)`, top: 0, bottom: 0, width: `calc(${((p.measured_ms - p.floor_ms) / max) * 100}% - 2px)`, borderRadius: 6,
                          background: 'repeating-linear-gradient(135deg, var(--amber) 0 3px, var(--amber-soft) 3px 7px)' }} />
                      )}
                      {p.floor_ms > 0 && <div style={{ position: 'absolute', left: `${(p.floor_ms / max) * 100}%`, top: -3, bottom: -3, width: 2, background: 'var(--ink)', borderRadius: 1 }} />}
                    </div>
                  </button>
                )
              })}
            </div>
            <div className="row gap-24 wrap" style={{ marginTop: 16, fontSize: 12.5, color: 'var(--ink-2)' }}>
              <span className="row gap-8"><span style={{ width: 12, height: 10, borderRadius: 3, background: 'var(--arc)' }} />Hardware floor</span>
              <span className="row gap-8"><span style={{ width: 12, height: 10, borderRadius: 3, background: 'repeating-linear-gradient(135deg, var(--amber) 0 3px, var(--amber-soft) 3px 7px)' }} />Runway left to win</span>
              <span className="row gap-8"><span style={{ width: 2, height: 12, background: 'var(--ink)' }} />Floor mark</span>
            </div>
            <div className="note" style={{ marginTop: 12 }}>Profiled on {displayIter(latest.tag, 'long')} · {when(latest.at)}. Floors: {String(parts.find((p: any) => /TB\/s/.test(p.basis))?.basis ?? '').replace(/\(KB[^)]*\)/g, '').trim() || 'per phase'}.</div>
          </div>

          {sel && <PhaseDetail phase={sel.phase} regime={regime} row={sel} />}
        </div>
      ) : !d.forwardPass?.variants?.length ? (
        <div className="card"><div className="empty">No step profile has been recorded for this target yet.</div></div>
      ) : null}

      {/* 2B. EXACT ROOFLINE FORMULA & LIVE PLUGGED-IN INPUTS (ALL TARGETS) */}
      {d.forwardPass?.roofline_formula && d.forwardPass.roofline_formula.equations.length > 0 && (
        <RooflineFormulaCard rf={d.forwardPass.roofline_formula} gauges={d.forwardPass.sol_gauges} />
      )}

      {/* 3. DEEP DIVE: INSIDE THE MODEL (COLLAPSIBLE SO IT NEVER CLUTTERS THE HIGH-LEVEL STORY) */}
      {t.runId && <Subsystems />}
    </section>
  )
}

function RooflineFormulaCard({ rf, gauges }: { rf: NonNullable<import('../lib/model').ForwardPassData['roofline_formula']>; gauges?: import('../lib/model').Sol[] }) {
  return (
    <div className="card" style={{ marginTop: 18, padding: 22 }}>
      <div className="row between wrap" style={{ gap: 12 }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>ROOFLINE PHYSICS · AUTOMATED BY ARC</div>
          <h3 style={{ marginTop: 4 }}>How Arc computes the speed-of-light floor</h3>
          <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
            Exact equations the orchestrator and Chief Architect evaluate automatically from the GPU bring-up probe and checkpoint <span className="mono">config.json</span>.
          </p>
        </div>
        <div className="stack gap-4 hero-meta" style={{ textAlign: 'right' }}>
          <span className="chip" style={{ fontSize: 11.5 }}>
            {String(rf.source ?? '')
              .replace(/^arc\/accounting\.py\s*\((.+)\)$/i, 'Automated hardware probe · $1')
              .replace(/^arc\/roofline\.py\s*\((.+)\)$/i, 'Physics roofline · $1')}
          </span>
          <span className="muted" style={{ fontSize: 12 }}>{rf.hw_summary}</span>
        </div>
      </div>

      {rf.specdec_note && (
        <div className="callout arc" style={{ marginTop: 14, padding: '10px 14px', fontSize: 13 }}>
          <div>
            <b style={{ color: 'var(--ink)' }}>Speculative decoding note:</b> {rf.specdec_note}
          </div>
        </div>
      )}

      {rf.subsystems && gauges && gauges.length > 0 && (
        <div className="grid" style={{ gridTemplateColumns: `repeat(${Math.min(2, gauges.length)}, minmax(0, 1fr))`, gap: 14, marginTop: 14 }}>
          {gauges.map((g) => {
            const subs = rf.subsystems?.[g.regime]
            if (!subs) return null
            const entries = Object.entries(subs)
            const maxSub = Math.max(...entries.map(([, v]) => v.sol_ms), 0.01)
            return (
              <div key={g.regime} className="card inset" style={{ padding: 16 }}>
                <div className="row between wrap" style={{ marginBottom: 10, gap: 6 }}>
                  <span style={{ fontWeight: 620, fontSize: 13.5 }}>{regimeName(g.regime)}</span>
                  <span className="tnum" style={{ fontSize: 13 }}>
                    <b>{ms(g.floor)}</b> <span className="muted">floor vs {ms(g.measured)} ({Math.round(g.frac * 100)}%)</span>
                  </span>
                </div>
                <div className="stack gap-8">
                  {entries.map(([name, info]) => {
                    const subNames: Record<string, string> = {
                      dense: 'Dense GEMMs', moe: 'MoE Experts', attention: 'Sparse MLA Attention',
                      collectives: 'NVLink Collectives', hc_norms: 'Hyper-Conn & Norms', indexer: 'Sparse Indexer',
                    }
                    return (
                    <div key={name}>
                      <div className="row between" style={{ fontSize: 12.5 }}>
                        <span style={{ color: 'var(--ink-2)', fontWeight: 500 }}>{subNames[name] ?? name.replace('_', ' ')}</span>
                        <span className="tnum" style={{ color: 'var(--ink)' }}>
                          <b>{info.sol_ms.toFixed(2)} ms</b>
                          <span className="muted" style={{ fontSize: 11.5 }}> · {info.bound ?? 'memory'}</span>
                        </span>
                      </div>
                      <div className="bar-track" style={{ height: 5, marginTop: 4 }}>
                        <div className="bar-fill" style={{ width: `${Math.max(2, (info.sol_ms / maxSub) * 100)}%` }} />
                      </div>
                    </div>
                  )})}
                </div>
              </div>
            )
          })}
        </div>
      )}

      <div style={{ overflowX: 'auto', marginTop: 16 }}>
        <table className="tbl" style={{ fontSize: 12.5 }}>
          <thead>
            <tr>
              <th style={{ width: '21%' }}>Phase</th>
              <th style={{ textAlign: 'left', width: '40%' }}>Roofline formula</th>
              <th style={{ textAlign: 'left' }}>Live plugged-in values (this target)</th>
            </tr>
          </thead>
          <tbody>
            {rf.equations.map((eq) => (
              <tr key={eq.phase}>
                <td style={{ verticalAlign: 'top', fontWeight: 600, color: 'var(--ink)' }}>
                  {eq.phase}
                  {eq.note && <div className="muted" style={{ fontWeight: 420, fontSize: 11.5, marginTop: 2, lineHeight: 1.4 }}>{eq.note}</div>}
                </td>
                <td style={{ textAlign: 'left', verticalAlign: 'top' }}>
                  <code className="mono" style={{ display: 'inline-block', padding: '3px 7px', borderRadius: 6, background: 'var(--sunk)', color: 'var(--ink)', fontSize: 11.5, lineHeight: 1.45 }}>
                    {eq.formula}
                  </code>
                </td>
                <td style={{ textAlign: 'left', verticalAlign: 'top', color: 'var(--ink-2)', lineHeight: 1.5 }}>
                  {eq.plugged}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function PhaseDetail({ phase, regime, row }: { phase: string; regime: string; row: any }) {
  const { d } = useCtx()
  const hist = d.history.filter((h) => h.rows.length).map((h) => {
    const r = h.rows.find((x: any) => x.regime === regime && x.phase === phase)
    const tot = h.rows.find((x: any) => x.regime === regime && x.total)
    return { tag: h.tag, at: h.at, v: r?.measured_ms as number | undefined, tot: tot?.measured_ms as number | undefined }
  }).filter((h) => h.v !== undefined)
  const moved = hist.some((h, i) => i > 0 && hist[i - 1].v! > 0 && Math.abs(h.v! - hist[i - 1].v!) / Math.max(hist[i - 1].v!, 0.05) > 0.3 && h.tot !== undefined && hist[i - 1].tot !== undefined && Math.abs(h.tot - hist[i - 1].tot!) / hist[i - 1].tot! < 0.03)
  const levers = (d.run?.levers ?? []).filter((l: any) => l.phase === phase)
  const counts: Record<string, number> = {}
  for (const l of levers) counts[l.status] = (counts[l.status] ?? 0) + 1
  return (
    <div className="card sticky-side" style={{ position: 'sticky', top: 140 }}>
      <div className="eyebrow">Phase breakdown</div>
      <h3 style={{ fontSize: 20, marginTop: 4 }}>{phaseName(phase)}</h3>
      <p className="muted" style={{ margin: '6px 0 0', fontSize: 13 }}>{PHASES[phase]?.about}</p>
      <div className="row gap-24 wrap" style={{ marginTop: 16 }}>
        <div><div className="label">Measured</div><div style={{ fontSize: 20, fontWeight: 560 }}>{ms(row.measured_ms)}</div></div>
        <div><div className="label">Floor</div><div style={{ fontSize: 20, fontWeight: 560 }}>{ms(row.floor_ms)}</div></div>
        <div><div className="label">Gap</div><div style={{ fontSize: 20, fontWeight: 560, color: row.gap_ms > 0 ? 'var(--amber-ink)' : 'var(--good)' }}>{row.gap_ms > 0 ? ms(row.gap_ms) : 'at floor'}</div></div>
      </div>
      {row.basis && <div className="note" style={{ marginTop: 8 }}>Floor basis: {String(row.basis).replace(/\(KB[^)]*\)/g, '')}</div>}

      {hist.length > 1 && (
        <>
          <div className="hr" />
          <h4>Across merged rounds</h4>
          <div className="stack gap-4" style={{ marginTop: 10 }}>
            {hist.map((h) => (
              <div key={h.tag} className="row gap-12" style={{ fontSize: 12.5 }}>
                <span style={{ width: 110 }} className="muted">{displayIter(h.tag, 'short')}</span>
                <div className="bar-track" style={{ flex: 1 }}><div className="bar-fill" style={{ width: `${(h.v! / Math.max(...hist.map((x) => x.v!))) * 100}%` }} /></div>
                <span className="tnum" style={{ width: 64, textAlign: 'right' }}>{ms(h.v)}</span>
              </div>
            ))}
          </div>
          {moved && <div className="note" style={{ marginTop: 8 }}>Whole step stayed within 3% while this phase shifted &gt;30%: time was re-attributed across categories rather than removed.</div>}
        </>
      )}

      <div className="hr" />
      <h4>Ideas Arc targeted here <span className="faint" style={{ fontWeight: 450 }}>· {levers.length}</span></h4>
      {levers.length ? (
        <>
          <div className="row wrap gap-8" style={{ marginTop: 10 }}>
            {Object.entries(counts).map(([s, n]) => (
              <span key={s} className="chip"><StatusGlyph status={LEVER_STATUS[s]?.status ?? 'neutral'} /> {n} {(LEVER_STATUS[s]?.name ?? s).toLowerCase()}</span>
            ))}
          </div>
          <div className="stack" style={{ marginTop: 10 }}>
            {levers.slice(0, 8).map((l: any, i: number) => (
              <div key={i} className="row gap-12" style={{ padding: '8px 0', borderBottom: '1px solid var(--line)', fontSize: 13 }}>
                <StatusGlyph status={LEVER_STATUS[l.status]?.status ?? 'neutral'} />
                <span style={{ flex: 1 }}>{shortLever(l.lever)}</span>
                <span className="faint" style={{ fontSize: 12 }}>{LEVER_STATUS[l.status]?.name ?? l.status}</span>
              </div>
            ))}
          </div>
        </>
      ) : <div className="empty">No idea targeted this phase directly.</div>}
    </div>
  )
}

function Subsystems() {
  const { d, conc, openExp } = useCtx()
  const prof = useMemo(() => subsystemProfiles(d.profiles), [d.profiles])
  const [id, setId] = useState('moe')
  const sub = SUBSYSTEMS.find((s) => s.id === id)!
  const p = prof[id]
  const work = useMemo(() => (d.exps ?? []).filter((e) => e.status !== 'engine' && e.status !== 'reference' && sub.re.test(`${e.lever ?? ''} ${e.gate?.change ?? ''}`)), [d.exps, sub])
  const counts: Record<string, number> = {}
  for (const e of work) counts[e.status] = (counts[e.status] ?? 0) + 1
  const engineBefore = (e: Exp) => {
    let b: Exp | undefined
    for (const x of d.exps ?? []) if (x.status === 'engine' && x.run === e.run && x.at <= e.at) b = x
    return b
  }

  return (
    <div className="card" style={{ marginTop: 16 }}>
      <Disclosure
        summary={
          <div className="row between wrap" style={{ flex: 1, gap: 12 }}>
            <div>
              <div className="eyebrow">Deep dive</div>
              <h3 style={{ marginTop: 2 }}>Inside the model · subsystem kernel curves &amp; tile sweeps</h3>
            </div>
            <span className="pill outline">{d.profiles.length ? `${d.profiles.length} agent kernel profiles` : 'Per-subsystem experiments'}</span>
          </div>
        }
      >
        <div style={{ marginTop: 12 }}>
          <Seg size="sm" value={id} onChange={setId} options={SUBSYSTEMS.map((s) => ({ value: s.id, label: s.name.replace(/ \(.*\)/, '') }))} />
        </div>

        <div className="grid" style={{ gridTemplateColumns: d.profiles.length ? 'minmax(0, 1fr) minmax(0, 1fr)' : '1fr', gap: 28, marginTop: 20 }}>
          {d.profiles.length > 0 && (
          <div>
            <div className="row gap-8"><h4 style={{ color: 'var(--ink)' }}>{sub.name}</h4><Info text={sub.about} /></div>
            {p?.shares?.length ? (
              <div className="stack gap-8" style={{ marginTop: 12 }}>
                {p.shares.map((s, i) => (
                  <div key={i}>
                    <div className="row between" style={{ fontSize: 12.5 }}>
                      <span className="muted">{s.rows} {s.rows === 1 ? 'request' : 'requests'} · share of a decode step</span>
                      <span className="faint">{s.source}</span>
                    </div>
                    {s.plain && <ShareBar label="Plain" part={s.plain[0]} total={s.plain[1]} />}
                    {s.spec && <ShareBar label="With speculation" part={s.spec[0]} total={s.spec[1]} />}
                  </div>
                ))}
              </div>
            ) : null}
            {p?.series?.length ? (
              <div style={{ marginTop: 16 }}>
                <div className="label" style={{ marginBottom: 6 }}>Kernel time by batch rows · {p.unit}</div>
                <Lines series={p.series} xLabel="rows in the batch" yFmt={(v) => (p.unit.startsWith('ms') ? `${v.toFixed(2)} ms` : `${Math.round(v)} µs`)} logX />
                <div className="legend" style={{ marginTop: 6 }}>
                  {p.series.map((s) => <span key={s.id}><span className="sw" style={{ background: s.color, opacity: s.dashed ? 0.6 : 1 }} />{s.label}{s.dashed ? ' (dashed)' : ''}</span>)}
                </div>
                <div className="note" style={{ marginTop: 6 }}>Each line is one profiling job; compare lines from the same job first.</div>
              </div>
            ) : !p?.shares?.length ? <div className="empty">No agent micro-profile covers this subsystem yet.</div> : null}
            {p?.errors?.length ? <div className="note" style={{ marginTop: 10 }}>Not measured: {p.errors.slice(0, 2).join('; ')}</div> : null}
            {p?.variants?.length ? (
              <div style={{ marginTop: 18 }}>
                <h4>Tile shapes an agent tried</h4>
                {p.variants.slice(0, 2).map((v, i) => {
                  const best = Math.min(...v.items.map((x) => x.us))
                  const mx = Math.max(...v.items.map((x) => x.us), v.base ?? 0)
                  return (
                    <div key={i} style={{ marginTop: 10 }}>
                      <div className="muted" style={{ fontSize: 12.5 }}>{v.title} · {v.rows} rows · {v.source}</div>
                      {v.base !== undefined && <VarRow label="current kernel" us={v.base} max={mx} base />}
                      {[...v.items].sort((a, b) => a.us - b.us).slice(0, 4).map((x) => <VarRow key={x.label} label={x.label} us={x.us} max={mx} best={x.us === best} />)}
                    </div>
                  )
                })}
              </div>
            ) : null}
          </div>
          )}

          <div>
            <h4>Experiments on this subsystem <span className="faint" style={{ fontWeight: 450 }}>· {work.length}</span></h4>
            <div className="row wrap gap-8" style={{ marginTop: 10 }}>
              {Object.entries(counts).map(([s, n]) => <span key={s} className="chip"><StatusGlyph status={s as Status} /> {n} {STATUS[s as Status].short.toLowerCase()}</span>)}
            </div>
            <div className="stack" style={{ marginTop: 8 }}>
              {[...work].reverse().slice(0, 12).map((e) => {
                const b = engineBefore(e)
                const v = val(e.pts[conc], 'tput')
                const bv = b ? val(b.pts[conc], 'tput') : undefined
                const dl = v !== undefined && bv !== undefined ? ((v - bv) / bv) * 100 : undefined
                return (
                  <button key={e.id} onClick={() => openExp(e.id)} className="row gap-12" style={{ border: 0, background: 'none', textAlign: 'left', width: '100%', padding: '10px 0', borderBottom: '1px solid var(--line)', cursor: 'pointer' }}>
                    <StatusGlyph status={e.status} size={11} />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ fontSize: 13, fontWeight: 520, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{shortLever(e.lever ?? e.tag)}</div>
                      <div className="faint" style={{ fontSize: 12 }}>{STATUS[e.status].name} · {when(e.at)}</div>
                    </div>
                    {dl !== undefined && <span className={`delta ${dl > 0.5 ? 'up' : dl < -0.5 ? 'down' : 'flat'}`}>{dl > 0 ? '+' : ''}{dl.toFixed(1)}%</span>}
                  </button>
                )
              })}
              {!work.length && <div className="empty">No experiment named this subsystem.</div>}
            </div>
          </div>
        </div>
      </Disclosure>
    </div>
  )
}

function ShareBar({ label, part, total }: { label: string; part: number; total: number }) {
  const f = total ? part / total : 0
  return (
    <div className="row gap-12" style={{ marginTop: 6, fontSize: 12.5 }}>
      <span style={{ width: 110 }} className="faint">{label}</span>
      <div style={{ flex: 1, height: 12, borderRadius: 6, background: 'var(--sunk)', position: 'relative' }}>
        <div style={{ position: 'absolute', inset: 0, width: `${f * 100}%`, background: 'var(--arc)', borderRadius: 6 }} />
      </div>
      <span className="tnum" style={{ width: 140, textAlign: 'right' }}>{part.toFixed(2)} of {total.toFixed(2)} ms · {Math.round(f * 100)}%</span>
    </div>
  )
}
function VarRow({ label, us, max, best, base }: { label: string; us: number; max: number; best?: boolean; base?: boolean }) {
  return (
    <div className="row gap-12" style={{ fontSize: 12, marginTop: 4 }}>
      <span className="mono" style={{ width: 150, color: base ? 'var(--ink)' : 'var(--ink-2)' }}>{label}</span>
      <div className="bar-track" style={{ flex: 1, height: 7 }}><div className="bar-fill" style={{ width: `${(us / max) * 100}%`, background: base ? 'var(--ref)' : best ? 'var(--arc)' : 'var(--line-2)' }} /></div>
      <span className="tnum" style={{ width: 70, textAlign: 'right', fontWeight: best ? 600 : 400 }}>{num(us, 1)} µs</span>
    </div>
  )
}
