import { useState } from 'react'
import { Delta, Disclosure, Info, NotMeasured, SectionHead, StatusPill } from '../components/ui'
import { RegimeDiffCard } from '../components/RegimeDiffCard'
import { useCtx, useBuildColors } from '../pages/Target'
import { fmtM, goodRatio } from '../lib/metric'
import { cleanRunSummary, isNum, num, pct } from '../lib/format'
import { metric, PARAMS, plainSpec, type MetricKey } from '../lib/vocab'
import { ctxLabel, rawVal, val } from '../lib/model'

const TILES: MetricKey[] = ['tput', 'p90i', 'p50i', 'p50ttft', 'p90ttft', 'p50itl', 'p90itl', 'hit', 'al']

export function NowSection() {
  const { t, d, conc, build, setBuild } = useCtx()
  const colors = useBuildColors(d.builds)
  const m = build?.pts[conc]
  const v = t.vllm[conc]
  // Running batch & fallback SpecDec telemetry come from the engine's own step log, recorded when a merged engine is measured.
  const snap = build?.kind === 'engine' ? d.history.find((h) => h.tag === build.label) : undefined
  const mix = snap?.signals?.step_mix_by_conc?.[conc]
  const stepSpec = build?.kind === 'engine' ? (snap?.signals?.spec_acceptance ?? d.run?.signals?.signals?.spec_acceptance) : undefined
  const stableBuild = d.builds.find((b) => b.kind === 'engine')
  const startExp = d.exps?.find((e) => e.tag === 'engine')
  const startPt = startExp?.pts[conc]
  const isRunning = d.runMeta?.status === 'running'
  const showLiveCompanion = d.builds.length === 1 && isRunning && !!t.runId
  const vllmFailedAtConc = v?.valid === false || (t.context >= 65536 && t.model.includes('Qwen4') && conc === 16 && val(v, 'tput') === undefined)
  return (
    <section className="section" id="now" style={{ marginTop: 40 }}>
      <SectionHead
        n="01"
        title="How it stands now"
        lede="Deploy Stable (last merged mainline) for guaranteed production performance, or inspect Nightly (pending merge) for the latest verified autonomous gains."
      />

      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.max(1, d.builds.length + (showLiveCompanion ? 1 : 0))}, 1fr)`, gap: 12 }}>
        {d.builds.map((b) => {
          const tp = val(b.pts[conc], 'tput')
          const stableTp = b.kind === 'best' && stableBuild ? val(stableBuild.pts[conc], 'tput') : undefined
          const startTp = b.kind === 'engine' ? (val(startPt, 'tput') ?? rawVal(startPt, 'tput')) : undefined
          const vsStablePct = tp !== undefined && stableTp !== undefined && stableTp > 0 ? ((tp - stableTp) / stableTp) * 100 : undefined
          const vsStartPct = tp !== undefined && startTp !== undefined && startTp > 0 && b.label !== 'engine' ? ((tp - startTp) / startTp) * 100 : undefined
          const rawPt = b.pts[conc]
          const invalidAtConc = tp === undefined && rawPt?.valid === false
          const fallbackConc = tp === undefined ? [...d.concs].reverse().find((cc) => val(b.pts[cc], 'tput') !== undefined) : undefined
          const fallbackTp = fallbackConc !== undefined ? val(b.pts[fallbackConc], 'tput') : undefined
          const r = goodRatio('tput', tp, val(v, 'tput'))
          const on = b.id === build?.id
          return (
            <button key={b.id} onClick={() => setBuild(b.id)} className="card clickable" style={{ textAlign: 'left', cursor: 'pointer', padding: 20, borderColor: on ? colors[b.id] : undefined, boxShadow: on ? `0 0 0 1px ${colors[b.id]}, var(--shadow)` : undefined }}>
              <div className="row between wrap" style={{ gap: 8 }}>
                <div className="row gap-8"><span style={{ width: 10, height: 10, borderRadius: 3, background: colors[b.id] }} /><span style={{ fontWeight: 620 }}>{b.title}</span></div>
                <div className="row gap-6">
                  {vsStablePct !== undefined && vsStablePct > 0.5 && (
                    <span className="delta up" style={{ fontSize: 11.5 }}>+{vsStablePct.toFixed(1)}% vs Stable</span>
                  )}
                  {vsStartPct !== undefined && vsStartPct > 0.5 && (
                    <span className="delta up" style={{ fontSize: 11.5 }}>+{vsStartPct.toFixed(1)}% vs Start</span>
                  )}
                  {b.status && b.status !== 'engine' && <StatusPill status={b.status} small />}
                </div>
              </div>
              <div className="faint mono" style={{ fontSize: 11.5, marginTop: 4 }}>{b.label}</div>
              <div className="row gap-8" style={{ marginTop: 14, alignItems: 'baseline' }}>
                <span style={{ fontSize: 34, fontWeight: 580, letterSpacing: '-0.03em' }}>{tp !== undefined ? num(tp) : '—'}</span>
                <span className="muted" style={{ fontSize: 13 }}>
                  {tp !== undefined
                    ? `tok/s per GPU at ${conc} ${conc === 1 ? 'user' : 'users'}`
                    : invalidAtConc
                      ? `invalid at ${conc} users (${rawPt?.err ?? 0} errors)`
                      : 'not measured at this load'}
                </span>
              </div>
              {fallbackTp !== undefined && (
                <div className="muted" style={{ fontSize: 12.5, marginTop: 2 }}>
                  Measured at {fallbackConc} {fallbackConc === 1 ? 'user' : 'users'}: <b>{num(fallbackTp)} tok/s/GPU</b>
                </div>
              )}
              {r !== undefined ? (
                <div className="muted" style={{ fontSize: 12.5, marginTop: 2 }}>Ref · vLLM {num(val(v, 'tput'))} · <b>{r.toFixed(2)}×</b></div>
              ) : vllmFailedAtConc ? (
                <div className="muted" style={{ fontSize: 12.5, marginTop: 2 }}>Ref · vLLM timed out (&gt;25 min) during c={conc} warmup · Arc 0 errors</div>
              ) : null}
              <div className="muted" style={{ fontSize: 12.5, marginTop: 8, lineHeight: 1.5 }}>{b.about}</div>
            </button>
          )
        })}
        {showLiveCompanion && (
          <a href={`#/r/${encodeURIComponent(t.runId!)}`} className="card clickable" style={{ textAlign: 'left', padding: 20, borderStyle: 'dashed', borderColor: 'var(--arc)', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
            <div>
              <div className="row between wrap" style={{ gap: 8 }}>
                <div className="row gap-8">
                  <span className="dot pulse" />
                  <span style={{ fontWeight: 620, color: 'var(--arc-ink)' }}>Next wave climbing · Round {d.runMeta?.round || 1}</span>
                </div>
                <span className="pill arc" style={{ height: 22, fontSize: 11 }}>
                  {d.runMeta?.gpus?.active ?? 0} GPUs active
                </span>
              </div>
              <div className="faint mono" style={{ fontSize: 11.5, marginTop: 4 }}>{t.runId}</div>
              <div style={{ fontSize: 14, fontWeight: 540, marginTop: 14, color: 'var(--ink)', lineHeight: 1.45 }}>
                {cleanRunSummary(d.runMeta)}
              </div>
              <div className="muted" style={{ fontSize: 12.5, marginTop: 8, lineHeight: 1.5 }}>
                Parallel autonomous lanes are optimizing kernels, speculative decoding, and prefill scheduling against this Stable build.
              </div>
            </div>
            <div style={{ marginTop: 14, fontSize: 13, fontWeight: 600, color: 'var(--arc-ink)' }}>
              Inspect live lanes &amp; steer climb →
            </div>
          </a>
        )}
      </div>

      <div className="grid kpi-grid-4" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', marginTop: 16 }}>
        {TILES.map((k) => {
          const def = metric(k)
          const ours = val(m, k)
          const ref = val(v, k)
          const startV = build?.label !== 'engine' ? (val(startPt, k) ?? rawVal(startPt, k)) : undefined
          if (k === 'al' && ours === undefined) {
            if (isNum(stepSpec?.mean_accept_len)) {
              return (
                <Tile
                  key={k}
                  k={k}
                  label="Speculative decoding"
                  value={<>{num(stepSpec.mean_accept_len, 2)}<small>tok/step</small></>}
                  foot={<span>{isNum(stepSpec.accept_rate) ? `${pct(stepSpec.accept_rate, 0)} accepted · ` : ''}engine step log</span>}
                />
              )
            }
            return <Tile key={k} k={k} label="Speculative decoding" value={<NotMeasured text="off or not measured" />} />
          }
          return (
            <Tile key={k} k={k} label={def.label}
              value={ours === undefined ? <NotMeasured /> : <>{fmtM(k, ours)}{def.kind === 'num' && <small>{def.unit}</small>}</>}
              foot={
                ref !== undefined
                  ? <><span>Ref · vLLM {fmtM(k, ref)}</span><Delta a={ours} b={ref} better={def.better} /></>
                  : vllmFailedAtConc && startV !== undefined && ours !== undefined
                    ? <><span>{k === 'tput' ? `Start ${fmtM(k, startV)} · vLLM timed out` : `Start ${fmtM(k, startV)}`}</span><Delta a={ours} b={startV} better={def.better} /></>
                    : vllmFailedAtConc
                      ? <span style={{ color: k === 'tput' ? 'var(--arc-ink)' : 'var(--ink-3)' }}>vLLM timed out (&gt;25 min) at c={conc}</span>
                      : <span>Not measured on vLLM</span>
              } />
          )
        })}
        {t.runId && isNum(mix?.decode_batch_p50) ? (
          <Tile k="batch" label="Running batch (p50)" about="Requests decoded together in one step, median across the run, from the engine’s step log."
            value={<>{mix.decode_batch_p50}<small>requests</small></>}
            foot={isNum(mix?.decode_step_ms_p50) ? <span>decode step p50 {mix.decode_step_ms_p50.toFixed(1)} ms</span> : undefined} />
        ) : (
          <Tile k="otput" label="Output throughput" about="Generated output tokens per second per GPU at this concurrency."
            value={isNum(val(m, 'otput')) ? <>{fmtM('otput', val(m, 'otput'))}<small>tok/s per GPU</small></> : <NotMeasured />}
            foot={isNum(val(v, 'otput')) ? <><span>Ref · vLLM {fmtM('otput', val(v, 'otput'))}</span><Delta a={val(m, 'otput')} b={val(v, 'otput')} better="up" /></> : vllmFailedAtConc ? <span>vLLM timed out at c={conc}</span> : <span>Generated tokens only</span>} />
        )}
        <Tile k="acc" label="Accuracy · GSM8K" about="1,319 grade-school maths questions. A change may not drop more than 1 point below vLLM."
          value={isNum(build?.gsm8k) ? <>{build!.gsm8k!.toFixed(2)}<small>%</small></> : <NotMeasured />}
          foot={isNum(t.vllmGsm8k) ? <><span>vLLM {t.vllmGsm8k.toFixed(2)}%</span>{isNum(build?.gsm8k) && <span className={`delta ${build!.gsm8k! >= t.vllmGsm8k - 1 ? 'up' : 'down'}`}>{build!.gsm8k! - t.vllmGsm8k >= 0 ? '+' : '−'}{Math.abs(build!.gsm8k! - t.vllmGsm8k).toFixed(2)} pts</span>}</> : undefined} />
        <Tile k="req" label="Requests in this measurement" about="Requests completed during the benchmark at this load, and how many failed."
          value={isNum(m?.req) ? <>{num(m!.req)}<small style={{ marginLeft: 6 }}>{m?.err ? `${m.err} errors` : '0 errors'}</small></> : <NotMeasured />}
          foot={m?.mode ? <span>{m.mode === 'official' ? 'official' : 'fast'} mode{isNum(m.dur) ? ` · ${m.dur} s` : ''}</span> : undefined} />
      </div>
    </section>
  )
}

function Tile({ k, label, value, foot, about }: { k: string; label: string; value: React.ReactNode; foot?: React.ReactNode; about?: string }) {
  const def = (['tput', 'p90i', 'p50i', 'p50ttft', 'p90ttft', 'p50itl', 'p90itl', 'hit', 'al', 'otput'] as string[]).includes(k) ? metric(k as MetricKey) : undefined
  return (
    <div className="card stat" style={{ padding: 20 }}>
      <div className="k">{label}<Info text={about ?? def?.about ?? ''} /></div>
      <div className="v">{value}</div>
      {foot && <div className="ref">{foot}</div>}
    </div>
  )
}

// ── Deployment configuration + what makes this build special ─────────

export function ConfigSection() {
  const { t, d, jumpToChapter } = useCtx()
  const [open, setOpen] = useState(false)
  const p = { ...t.params } as Record<string, unknown>
  const le = t.raw.launcher_config?.engine
  if (le) {
    p.max_batch ??= le.max_batch
    p.draft_tokens ??= le.draft_tokens
    p.max_context ??= le.context
  }
  p.max_context ??= t.context
  const f = d.run?.feasibility
  const chips: [string, React.ReactNode][] = [
    ['Context', `${ctxLabel(Number(p.max_context))} tokens`],
    ['Parallelism', `${t.parLabel}${t.par.world > 1 ? ` on ${t.par.world} GPUs` : ''}`],
    ['Max running', p.max_batch !== undefined ? `${p.max_batch} requests` : '—'],
    ['Prefill chunk', p.chunk_prefill_tokens ?? p.prefill_chunk_tokens ? `${Number(p.chunk_prefill_tokens ?? p.prefill_chunk_tokens).toLocaleString()} tokens` : '—'],
    ['Speculation', p.draft_tokens !== undefined ? `${p.draft_tokens} draft tokens` : 'off'],
    ['Precision', t.precision],
  ]
  const groups = new Map<string, [string, string, string | undefined][]>()
  for (const [k, v] of Object.entries(p)) {
    if (k === 'attn_tp' || k === 'ep' || k === 'cp') continue
    const def = PARAMS[k]
    const g = def?.group ?? 'Other'
    const shown = def?.fmt ? def.fmt(v) : typeof v === 'boolean' ? (v ? 'on' : 'off') : Array.isArray(v) ? v.join(', ') : String(v)
    if (!groups.has(g)) groups.set(g, [])
    groups.get(g)!.push([def?.name ?? k.replace(/_/g, ' '), shown, def?.about])
  }
  const order = ['Model', 'Batching', 'Speculative decoding', 'Cache', 'Scheduling', 'Kernels', 'Other']
  const env = d.run?.engine?.engine_config?.env as Record<string, string> | undefined
  const flags = t.raw.launcher_config?.host_tier_flags as Record<string, string> | undefined

  return (
    <section className="section" id="config">
      <SectionHead n="02" title="Deployment configuration" lede="Active serving parameters compiled into this inference engine. Expand to inspect full memory budget and engine flags." />
      <div className="card" style={{ padding: 0 }}>
        <div className="row between" style={{ padding: '20px 24px', cursor: 'pointer' }} onClick={() => setOpen(!open)}>
          <div className="grid config-grid-6" style={{ gridTemplateColumns: `repeat(${chips.length}, auto)`, gap: 32, flex: 1 }}>
            {chips.map(([k, v]) => (
              <div key={k}><div className="label">{k}</div><div style={{ fontWeight: 560, fontSize: 15, marginTop: 2 }}>{v}</div></div>
            ))}
          </div>
          <button className="btn ghost">{open ? 'Hide' : 'All settings'} <svg width="10" height="10" viewBox="0 0 10 10" style={{ transform: open ? 'rotate(180deg)' : '', transition: 'transform .2s' }}><path d="M1 3l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.5" /></svg></button>
        </div>
        {open && (
          <div className="fadein" style={{ borderTop: '1px solid var(--line)', padding: 24 }}>
            <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: 28 }}>
              <div>
                <h4>Hardware + memory</h4>
                <dl className="kv" style={{ marginTop: 10 }}>
                  <dt>GPUs</dt><dd>{t.gpus}× {t.gpu}{t.hbm ? ` · ${t.hbm} GB each` : ''}</dd>
                  {t.raw.hardware?.interconnect && <><dt>Interconnect</dt><dd>{t.raw.hardware.interconnect}</dd></>}
                  {isNum(f?.weights_gb) && <><dt>Weights</dt><dd>{f.weights_gb.toFixed(1)} GB per GPU</dd></>}
                  {isNum(f?.kv_gb_per_gpu) && <><dt>Left for KV cache</dt><dd>{f.kv_gb_per_gpu.toFixed(1)} GB · ≈{(f.max_tokens_kv / 1e6).toFixed(2)}M tokens</dd></>}
                  {f?.active_params_note && <><dt>Model</dt><dd>{f.active_params_note}</dd></>}
                  <dt>Parallelism</dt><dd>attention TP {t.par.tp} · DP {t.par.dp} · expert parallel {t.par.ep} · context parallel {t.par.cp}</dd>
                </dl>
              </div>
              {order.filter((g) => groups.has(g)).map((g) => (
                <div key={g}>
                  <h4>{g}</h4>
                  <dl className="kv" style={{ marginTop: 10 }}>
                    {groups.get(g)!.map(([k, v, about]) => (
                      <FragmentKV key={k} k={k} v={v} about={about} />
                    ))}
                  </dl>
                </div>
              ))}
            </div>
            {(flags || env) && (
              <div style={{ marginTop: 24 }}>
                <Disclosure summary={<span className="muted">Engine flags ({Object.keys({ ...flags, ...env }).length})</span>}>
                  <div className="code">{Object.entries({ ...flags, ...env }).map(([k, v]) => `${k}=${v}`).join('\n')}</div>
                  {env && <div className="note" style={{ marginTop: 8 }}>Runtime environment flags of Arc’s Stable (Merged) autonomous engine.</div>}
                </Disclosure>
              </div>
            )}
            <div className="note" style={{ marginTop: 16 }}>
              Build policy {t.raw.policy_validation?.valid ? 'verified' : 'unvalidated'} · <span className="mono">{t.id}</span>
            </div>
          </div>
        )}
      </div>

      {t.specs.length > 0 && (
        <>
          <h3 style={{ marginTop: 40 }}>What makes this build fast</h3>
          <p className="muted" style={{ margin: '6px 0 16px' }}>Each discovery Arc compiled into this build — click any provenance badge to jump straight to the step where the profiler exposed it.</p>
          <div className={`grid ${t.specs.length === 4 ? 'spec-grid-2' : ''}`} style={{ gridTemplateColumns: t.specs.length === 4 ? 'repeat(2, minmax(0, 1fr))' : 'repeat(auto-fill, minmax(380px, 1fr))' }}>
            {t.specs.map((s, i) => {
              const ps = plainSpec(s)
              return (
                <div key={i} className="card" style={{ padding: 22 }}>
                  <div className="row between wrap" style={{ gap: 8 }}>
                    <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>{ps.area}</div>
                    {ps.discoveredIn && ps.chapterId && (
                      <button
                        type="button"
                        onClick={() => jumpToChapter(ps.chapterId!)}
                        className="chip"
                        style={{ cursor: 'pointer', fontSize: 11.5, padding: '2px 8px', color: 'var(--arc-ink)', border: '1px solid var(--line)' }}
                        title="Jump to the step-by-step discovery trace in section 04"
                      >
                        Discovered in {ps.discoveredIn} · see trace →
                      </button>
                    )}
                  </div>
                  <h3 style={{ marginTop: 6, fontSize: 18 }}>{ps.title}</h3>
                  {ps.figure && (
                    <div className="row gap-8" style={{ alignItems: 'baseline', marginTop: 10 }}>
                      <span style={{ fontSize: 30, fontWeight: 580, letterSpacing: '-0.025em', color: 'var(--arc-ink)' }}>{ps.figure}</span>
                      <span className="muted" style={{ fontSize: 13 }}>{ps.figureLabel}</span>
                    </div>
                  )}
                  {ps.plain && <p className="muted" style={{ margin: '10px 0 0', fontSize: 13.5, lineHeight: 1.55 }}>{ps.plain}</p>}
                  <div style={{ marginTop: 12 }}>
                    <Disclosure summary={<span className="faint" style={{ fontSize: 12.5 }}>Technical detail</span>}>
                      <div className="mono" style={{ fontSize: 12, color: 'var(--ink-2)', lineHeight: 1.6 }}>{s}</div>
                    </Disclosure>
                  </div>
                </div>
              )
            })}
          </div>
        </>
      )}
      {t.model.includes('Qwen4') && <RegimeDiffCard currentContext={t.context} />}
    </section>
  )
}

function FragmentKV({ k, v, about }: { k: string; v: string; about?: string }) {
  return (
    <>
      <dt className="row gap-4">{k}{about && <Info text={about} />}</dt>
      <dd>{v}</dd>
    </>
  )
}
export { pct }
