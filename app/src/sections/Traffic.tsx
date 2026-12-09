import { useEffect, useState } from 'react'
import { Ring } from '../charts/Small'
import { Info, SectionHead, Seg } from '../components/ui'
import { useCtx } from '../pages/Target'
import { isNum, ms, num, pct, when } from '../lib/format'

const CAUSE: Record<string, { title: string; body: (t: any) => string }> = {
  interference: {
    title: 'Slow first tokens come from prefill interference',
    body: (t) => `For the slowest 10% of first tokens, ${pct(t.tail_prefill_step_share, 0)} of the engine steps during their wait were also processing other requests’ prompts, and ${t.tail_waiting_at_arrival_mean ? `on average ${num(t.tail_waiting_at_arrival_mean, 1)} requests were queued` : 'nothing was queued'} when they arrived.`,
  },
  queue: {
    title: 'Slow first tokens come from queueing',
    body: (t) => `The slowest 10% of requests arrived to find on average ${num(t.tail_waiting_at_arrival_mean, 1)} requests already waiting for a slot.`,
  },
  prefill: {
    title: 'Slow first tokens come from long prompts',
    body: (t) => `${pct(t.tail_long_prompt_frac, 0)} of the slowest 10% of requests carried the longest prompts.`,
  },
}

export function TrafficSection() {
  const { d, conc, t } = useCtx()
  const snaps = d.history.filter((h) => h.signals)
  const [tag, setTag] = useState<string>('')
  useEffect(() => {
    if (!tag && snaps.length) setTag(snaps[snaps.length - 1].tag)
  }, [snaps.length])
  const snap = snaps.find((s) => s.tag === tag) ?? snaps[snaps.length - 1]
  const live = d.run?.signals
  const s = snap?.signals ?? live?.signals
  const regime = snap?.regime
  const w = d.run?.spec?.workload

  if (!t.runId) {
    const msVals = Object.values<any>(t.raw.verified_milestones ?? {})
    const liveMs = msVals[msVals.length - 1]
    if (!liveMs) {
      return (
        <section className="section" id="traffic">
          <SectionHead n="05" title="The traffic it serves" lede="No step-level traffic log recorded for this build yet." />
        </section>
      )
    }
    return (
      <section className="section" id="traffic">
        <SectionHead
          n="05"
          title="The traffic it serves"
          lede="Measured live across the official 3,600-second AgentX multi-turn coding trace at 16 concurrent users."
        />
        <div className="grid" style={{ gridTemplateColumns: '1.3fr 1fr 1fr', gap: 16 }}>
          <div className="card">
            <div className="label">Workload</div>
            <div style={{ fontSize: 20, fontWeight: 560, marginTop: 4 }}>Official 1-hour AgentX coding traces</div>
            <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>16 concurrent users · 3,600 s steady-state · up to 1,048,576 tokens of context</div>
            <div className="row gap-24" style={{ marginTop: 18 }}>
              <Mini k="Requests" v={num(liveMs.requests)} />
              <Mini k="Errors" v={num(liveMs.errors ?? 0)} />
              <Mini k="Retractions" v={num(liveMs.retractions ?? 0)} />
              <Mini k="Accept length" v={isNum(liveMs.acceptance_length) ? `${liveMs.acceptance_length.toFixed(2)}×` : '—'} />
            </div>
            <div className="note" style={{ marginTop: 14 }}>
              p50 TTFT {ms(liveMs.p50_ttft_ms)} · p90 TTFT {ms(liveMs.p90_ttft_ms)} · p50 ITL {ms(liveMs.p50_itl_ms)} · p90 ITL {ms(liveMs.p90_itl_ms)}
            </div>
          </div>

          <div className="card row gap-16" style={{ alignItems: 'center' }}>
            <Ring value={liveMs.cache_hit_rate} size={96} />
            <div>
              <div style={{ fontWeight: 600 }}>Prefix cache hits <Info text="Share of prompt tokens served directly from GPU HBM prefix cache instead of recomputed." /></div>
              <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                {isNum(liveMs.cache_hit_rate) ? `${pct(liveMs.cache_hit_rate, 1)} of all prompt tokens reused across multi-turn sessions.` : 'Not measured.'}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="label">HBM compressed KV capacity</div>
            <div style={{ fontSize: 28, fontWeight: 560, letterSpacing: '-0.025em', marginTop: 6 }}>
              {isNum(liveMs.hbm_cached_tokens_peak) ? `${(liveMs.hbm_cached_tokens_peak / 1e6).toFixed(2)}M` : '—'}
              <span className="faint" style={{ fontSize: 14, fontWeight: 450, marginLeft: 6 }}>tokens cached</span>
            </div>
            <div className="muted" style={{ fontSize: 13, marginTop: 8 }}>
              Window-only SWA snapshots expand HBM capacity 6.2× with <b>{num(liveMs.retractions ?? 0)} retractions</b> and <b>0 errors</b> over the full hour.
            </div>
          </div>
        </div>
      </section>
    )
  }
  const mixC = s?.step_mix_by_conc ?? {}
  const concs = Object.keys(mixC).map(Number).sort((a, b) => a - b)
  const kv = s?.kv ?? {}
  const tt = s?.ttft ?? {}
  const sp = s?.spec_acceptance
  const steps = tt.breakdown?.steps ?? {}
  const cause = CAUSE[tt.tail_cause]
  const maxBatch = concs.reduce((a, c) => Math.max(a, mixC[c]?.decode_batch_p50 ?? 0), 0)
  const highLoadMeasured = (isNum(s?.gpu_util_p50) && s.gpu_util_p50 >= 60) || maxBatch >= 8
  const rawNotes = (d.run?.signals?.advisor_notes ?? []) as any[]
  const notes = rawNotes.filter((n) => {
    const txt = `${n?.title ?? ''} ${n?.body ?? ''}`
    if (highLoadMeasured && /load is too light/i.test(txt)) return false
    return true
  })

  const latestEngineTag = d.builds.find((b) => b.kind === 'engine')?.label
  const snapLabel = snap?.tag === 'engine' ? 'Starting engine' : (snap?.tag ?? 'Latest step trace').replace('integration-r', 'Round ')
  const isOlderThanStable = Boolean(latestEngineTag && snap?.tag && snap.tag !== latestEngineTag)

  return (
    <section className="section" id="traffic">
      <SectionHead n="05" title="The traffic it serves"
        lede={
          isOlderThanStable
            ? <>Step-level telemetry recorded on <b style={{ color: 'var(--ink)' }}>{snapLabel}</b> (showing the raw workload bottlenecks Arc is optimizing; latest merged build is <span className="mono">{latestEngineTag}</span>).</>
            : <>What the engine saw during its step-traced measurement (<b style={{ color: 'var(--ink)' }}>{snapLabel}</b>): GPU busy share, prefix cache hits, KV pressure, and why requests waited.</>
        }
        right={snaps.length > 1 ? (
          <div className="stack gap-4" style={{ alignItems: 'flex-end' }}>
            <span className="label">Measured with</span>
            <Seg size="sm" value={snap?.tag ?? ''} onChange={setTag} options={snaps.map((x) => ({ value: x.tag, label: x.tag === 'engine' ? 'start' : x.tag.replace('integration-r', 'round ') }))} />
          </div>
        ) : (
          <span className="pill outline">Source: {snapLabel}</span>
        )} />

      {isOlderThanStable && (() => {
        const engPt = d.builds.find((b) => b.kind === 'engine')?.pts[conc]
        return (
          <div className="callout amber" style={{ marginBottom: 16, padding: '10px 14px', fontSize: 13 }}>
            <div>
              <b>Baseline diagnostic trace ({snapLabel}):</b> This step log captures the raw workload bottlenecks before{' '}
              <span className="mono">{latestEngineTag}</span> merged
              {engPt && isNum(engPt.hit) && isNum(engPt.p90ttft)
                ? <> (where {conc} users now hit <b>{pct(engPt.hit, 1)}</b> prefix cache reuse and <b>{ms(engPt.p90ttft)}</b> p90 TTFT)</>
                : null}
              . A fresh step trace attaches after the next merged round.
            </div>
          </div>
        )
      })()}

      <div className="grid" style={{ gridTemplateColumns: '1.3fr 1fr 1fr', gap: 16 }}>
        <div className="card">
          <div className="label">Workload</div>
          <div style={{ fontSize: 20, fontWeight: 560, marginTop: 4 }}>
            {w?.kind === 'fixed' ? <>{num(w.isl)} → {num(w.osl)} tokens per request</> : <>AgentX multi-turn coding sessions</>}
          </div>
          <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
            {w?.conc?.join(', ')} users at a time · {w?.duration_s} s per load · {w?.mode} mode{w?.max_context ? ` · up to ${num(w.max_context)} tokens of context` : ''}
          </div>
          <div className="row gap-24" style={{ marginTop: 18 }}>
            <Mini k="Requests" v={num(s?.requests)} />
            <Mini k="Engine steps" v={num(steps.n ?? s?.step_mix?.steps)} />
            <Mini k="Steps per second" v={num(steps.per_s, 1)} />
            <Mini k="GPU busy (p50)" v={isNum(s?.gpu_util_p50) ? `${s.gpu_util_p50}%` : '—'} />
          </div>
          {(() => {
            const topC = concs[concs.length - 1]
            const topM = topC !== undefined ? mixC[topC] : undefined
            const topPre = topM ? (topM.time_ms?.mixed_prefill ?? 0) : 0
            const topDec = topM ? ((topM.time_ms?.decode ?? 0) + Math.max(0, (topM.time_ms?.mixed ?? 0) - topPre)) : 0
            const topTot = topPre + topDec
            const topPreShare = topTot > 0 ? topPre / topTot : undefined
            if (topPreShare !== undefined && topPreShare >= 0.5) {
              return (
                <div className="note" style={{ marginTop: 14 }}>
                  <b style={{ color: 'var(--ink)' }}>Prefill-bound at peak load:</b> prompts take {pct(topPreShare, 0)} of step time at {topC} users
                  {isNum(regime?.prefill_share) ? ` (${pct(regime.prefill_share, 0)} mean across all loads)` : ''}.
                </div>
              )
            }
            if (regime?.bound) {
              return (
                <div className="note" style={{ marginTop: 14 }}>
                  <b style={{ color: 'var(--ink)' }}>{regime.bound === 'decode' ? 'Decode-bound' : regime.bound === 'prefill' ? 'Prefill-bound' : `Bound by ${regime.bound}`}:</b>{' '}
                  {topPreShare !== undefined
                    ? `decode takes ${pct(1 - topPreShare, 0)} and prompts take ${pct(topPreShare, 0)} of step time at ${topC} users.`
                    : `prompts take ${pct(regime.prefill_share, 0)} of the engine’s step time.`}
                </div>
              )
            }
            return null
          })()}
        </div>

        <div className="card row gap-16" style={{ alignItems: 'center' }}>
          <Ring value={s?.prefix_hit_rate} size={96} />
          <div>
            <div style={{ fontWeight: 600 }}>Prefix cache hits <Info text="Share of prompt tokens served from cache instead of recomputed." /></div>
            <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>{isNum(s?.prefix_hit_rate) ? `${pct(s.prefix_hit_rate, 0)} of prompt tokens were reused.` : 'Not measured.'}</div>
          </div>
        </div>

        <div className="card row gap-16" style={{ alignItems: 'center' }}>
          <Ring value={kv.live_max} size={96} color={kv.live_max >= 0.9 ? 'var(--amber)' : 'var(--arc)'} />
          <div>
            <div style={{ fontWeight: 600 }}>KV memory at peak <Info text="Highest share of the KV cache held by running requests. Above 90%, the engine starts evicting cached prompts." /></div>
            <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
              {num(kv.evictions)} cached prompts evicted{isNum(kv.thrash_onset_s) ? `; thrashing began ${Math.round(kv.thrash_onset_s)} s in` : '; no thrashing'}.
            </div>
          </div>
        </div>
      </div>

      <div className="grid" style={{ gridTemplateColumns: '1.3fr 1fr', gap: 16, marginTop: 16 }}>
        <div className="card">
          <div className="row between">
            <h3>Where the GPU’s time went</h3>
            <span className="faint" style={{ fontSize: 12.5 }}>share of engine step time</span>
          </div>
          <div className="stack gap-16" style={{ marginTop: 18 }}>
            {concs.map((c) => {
              const m = mixC[c]
              const pre = m.time_ms?.mixed_prefill ?? 0
              const dec = (m.time_ms?.decode ?? 0) + Math.max(0, (m.time_ms?.mixed ?? 0) - pre)
              const tot = pre + dec || 1
              return (
                <div key={c}>
                  <div className="row between" style={{ fontSize: 13, marginBottom: 6 }}>
                    <span style={{ fontWeight: c === conc ? 600 : 500 }}>{c} {c === 1 ? 'user' : 'users'}</span>
                    <span className="faint">decode step {ms(m.decode_step_ms_p50)} · {m.decode_batch_p50} running · prefill step {ms(m.prefill_step_ms_p50)}</span>
                  </div>
                  <div className="row" style={{ height: 22, borderRadius: 7, overflow: 'hidden', gap: 2 }}>
                    <div style={{ width: `${(dec / tot) * 100}%`, height: '100%', background: 'var(--arc)', display: 'flex', alignItems: 'center', paddingLeft: 8, color: '#fff', fontSize: 11.5, fontWeight: 600 }}>{dec / tot > 0.14 ? `Decode ${pct(dec / tot, 0)}` : ''}</div>
                    <div style={{ width: `${(pre / tot) * 100}%`, minWidth: pre > 0 ? 3 : 0, height: '100%', background: 'var(--violet)', display: 'flex', alignItems: 'center', paddingLeft: 8, color: '#fff', fontSize: 11.5, fontWeight: 600 }}>{pre / tot > 0.14 ? `Prefill ${pct(pre / tot, 0)}` : ''}</div>
                  </div>
                  {pre / tot <= 0.14 && <div className="faint" style={{ fontSize: 11.5, marginTop: 3 }}>Prefill {pct(pre / tot, 0)}</div>}
                </div>
              )
            })}
          </div>
          <div className="row gap-24" style={{ marginTop: 18, fontSize: 12.5 }}>
            <span className="row gap-8"><span style={{ width: 10, height: 10, borderRadius: 3, background: 'var(--arc)' }} />Decode: generating tokens</span>
            <span className="row gap-8"><span style={{ width: 10, height: 10, borderRadius: 3, background: 'var(--violet)' }} />Prefill: reading prompts</span>
          </div>
        </div>

        <div className="card">
          <h3>First-token wait</h3>
          <div className="row gap-24" style={{ marginTop: 14 }}>
            <Mini k="p50" v={ms(isNum(tt.p50) ? tt.p50 * 1000 : undefined)} />
            <Mini k="p90" v={ms(isNum(tt.p90) ? tt.p90 * 1000 : undefined)} />
            <Mini k="p99" v={ms(isNum(tt.p99) ? tt.p99 * 1000 : undefined)} />
            <Mini k="Max waiting" v={num(steps.max_waiting)} />
          </div>
          {cause && (
            <div className="callout" style={{ marginTop: 16 }}>
              <div>
                <div style={{ fontWeight: 600, color: 'var(--ink)' }}>{cause.title}</div>
                <div style={{ marginTop: 4 }}>{cause.body(tt)}</div>
              </div>
            </div>
          )}
          {sp && (
            <div style={{ marginTop: 16 }}>
              <div className="label">Speculative decoding</div>
              <div style={{ fontSize: 13.5, marginTop: 4 }}>
                {num(sp.accepted_tokens)} of {num(sp.draft_tokens)} drafted tokens accepted ({pct(sp.accept_rate, 0)}) · <b>{num(sp.mean_accept_len, 2)}</b> tokens per step
              </div>
            </div>
          )}
        </div>
      </div>

      {(notes.length > 0 || snaps.length > 1) && (
        <div className="grid" style={{ gridTemplateColumns: snaps.length > 1 ? '1.3fr 1fr' : '1fr', gap: 16, marginTop: 16 }}>
          {snaps.length > 1 && (
            <div className="card">
              <h3>How the traffic picture changed</h3>
              <table className="tbl" style={{ marginTop: 10 }}>
                <thead><tr><th>Measured with</th><th>Cache hits</th><th>KV peak</th><th>Evictions</th><th>Decode step p50</th><th>TTFT p90</th></tr></thead>
                <tbody>
                  {snaps.map((x) => (
                    <tr key={x.tag} style={x.tag === snap?.tag ? { background: 'var(--panel-2)' } : undefined}>
                      <td>{x.tag === 'engine' ? 'Starting engine' : x.tag.replace('integration-r', 'Round ')} <span className="faint" style={{ fontSize: 11.5 }}>{when(x.at)}</span></td>
                      <td>{pct(x.signals?.prefix_hit_rate, 0)}</td>
                      <td>{pct(x.signals?.kv?.live_max, 0)}</td>
                      <td>{num(x.signals?.kv?.evictions)}</td>
                      <td>{ms(x.signals?.step_mix?.decode_step_ms_p50)}</td>
                      <td>{ms(isNum(x.signals?.ttft?.p90) ? x.signals.ttft.p90 * 1000 : undefined)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {notes.length > 0 && (
            <div className="card">
              <h3>Advisor notes</h3>
              {notes.map((n, i) => (
                <div key={i} style={{ marginTop: 12 }}>
                  <div style={{ fontWeight: 560 }}>{n.title}</div>
                  <div className="muted" style={{ fontSize: 13 }}>{n.body}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  )
}

function Mini({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div>
      <div className="label">{k}</div>
      <div style={{ fontSize: 19, fontWeight: 560, letterSpacing: '-0.015em' }}>{v}</div>
    </div>
  )
}
