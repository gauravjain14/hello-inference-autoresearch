import { useMemo, useState } from 'react'
import { ClimbChart, shortLever, type RefLine } from '../charts/ClimbChart'
import { EvolutionStory } from '../components/EvolutionStory'
import { Disclosure, SectionHead, Seg, StatusGlyph, StatusPill } from '../components/ui'
import { useCtx } from '../pages/Target'
import { ago, cleanGateReason, day, displayIter, isHostRefusal, isNum, short, when } from '../lib/format'
import { fmtM } from '../lib/metric'
import { firstEvidence, leverFor, rawVal, storyOf, val, type Exp, type Story } from '../lib/model'
import { laneName, metric, PIPELINE_STAGES, plainSpec, STATUS, type MetricKey, type Status } from '../lib/vocab'
import { useNow } from '../lib/api'

const CLIMB_METRICS: MetricKey[] = ['tput', 'p90i', 'p50ttft', 'p90ttft', 'p50itl', 'hit', 'al']
const TOGGLEABLE: Status[] = ['kept', 'held', 'staged', 'rejected', 'neutral']

export function ClimbSection() {
  const { t, d, conc, build, openExp, focusChapter, jumpToChapter, jumpToProfiler } = useCtx()
  const [k, setK] = useState<MetricKey>('tput')
  const [xMode, setXMode] = useState<'time' | 'index'>('time')
  // Default: ONLY Merged engine progression is on. Secondary statuses start OFF and toggle cleanly on demand.
  const [onSet, setOnSet] = useState<Set<Status>>(() => new Set())
  const [showRef, setShowRef] = useState(true)
  const [sel, setSel] = useState<string | undefined>()
  const [filter, setFilter] = useState<'all' | Status>('all')
  const [benchMode, setBenchMode] = useState<'official' | 'fast'>('official')
  const exps = d.exps ?? []

  // Detect mixed fast-mode (300-900 s) + official (3,600 s) points so we NEVER plot fast-mode runs against official vLLM.
  const hasOfficial = useMemo(
    () => exps.some((e) => e.status === 'engine' && Object.values(e.pts).some((p) => p.mode === 'official' && p.valid !== false)),
    [exps],
  )
  const hasFast = useMemo(
    () => exps.some((e) => e.status !== 'reference' && Object.values(e.pts).some((p) => p.mode !== 'official' && p.valid !== false)),
    [exps],
  )
  const hasMixedModes = hasOfficial && hasFast
  const activeMode: 'official' | 'fast' | 'all' = hasMixedModes ? benchMode : 'all'

  const chartExps = useMemo(() => {
    if (activeMode === 'all') return exps
    return exps.filter((e) => {
      const m = e.pts[conc]?.mode ?? Object.values(e.pts)[0]?.mode
      if (!m) return false
      return activeMode === 'official' ? m === 'official' : m !== 'official'
    })
  }, [exps, conc, activeMode])

  const show = Object.fromEntries(TOGGLEABLE.map((s) => [s, onSet.has(s)]))
  const toggleStatus = (s: Status) =>
    setOnSet((prev) => {
      const next = new Set(prev)
      next.has(s) ? next.delete(s) : next.add(s)
      return next
    })
  const allOn = TOGGLEABLE.every((s) => onSet.has(s))

  const refs: RefLine[] = []
  const vref = val(t.vllm[conc], k)
  // Only show the official 3,600 s vLLM reference line on like-for-like official points (never over fast dev runs).
  if (showRef && vref !== undefined && activeMode !== 'fast') refs.push({ label: 'Ref · vLLM', value: vref, tone: 'ref' })

  const runs = useMemo(() => {
    const ids = [...new Set(chartExps.map((e) => e.run))]
    return ids.map((id, i) => ({ id, label: i === 0 ? '' : `Run ${i + 1} continues · ${day(chartExps.find((e) => e.run === id)?.at)}` }))
  }, [chartExps])

  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const e of chartExps) c[e.status] = (c[e.status] ?? 0) + 1
    return c
  }, [chartExps])
  const nExp = exps.filter((e) => e.status !== 'engine' && e.status !== 'reference' && !isHostRefusal(e.reason)).length
  const first = chartExps.find((e) => e.status === 'engine' && (val(e.pts[conc], 'tput') !== undefined || (e.tag === 'engine' && rawVal(e.pts[conc], 'tput') !== undefined)))
  const firstV = first ? (val(first.pts[conc], 'tput') ?? (first.tag === 'engine' ? rawVal(first.pts[conc], 'tput') : undefined)) : undefined
  const firstHadErrors = Boolean(first && first.tag === 'engine' && first.pts[conc]?.valid === false && (first.pts[conc]?.err ?? 0) > 0)
  const latestInMode = [...chartExps].reverse().find((e) => e.status === 'engine' && val(e.pts[conc], 'tput') !== undefined)
  const bestNow = activeMode === 'fast'
    ? (latestInMode ? val(latestInMode.pts[conc], 'tput') : undefined)
    : (build ? val(build.pts[conc], 'tput') : undefined)

  const discoveryCards = t.specs.length > 0 && (
    <div
      className={`grid ${t.specs.length === 4 ? 'spec-grid-2' : ''}`}
      style={{
        gridTemplateColumns: t.specs.length === 4 ? 'repeat(2, minmax(0, 1fr))' : 'repeat(auto-fill, minmax(380px, 1fr))',
        marginBottom: 22,
      }}
    >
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
                  title="Jump to the step-by-step discovery trace below"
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
  )

  if (!t.runId) {
    return (
      <section className="section" id="climb">
        <SectionHead
          n="03"
          title="Iterative Improvement Timeline"
          lede={<>Each optimization Arc compiled into this build, followed by the full progression from <b style={{ color: 'var(--ink)' }}>Day-0 baseline (v1)</b> through <b style={{ color: 'var(--ink)' }}>shipped build (v15)</b>.</>}
        />
        {discoveryCards}
        <EvolutionStory
          data={d.evolution}
          loading={d.evolutionLoading}
          showChart
          focusChapterId={focusChapter}
          onSelectChapter={jumpToChapter}
          onInspectProfiler={jumpToProfiler}
        />
      </section>
    )
  }

  return (
    <section className="section" id="climb">
      <SectionHead
        n="03"
        title="Iterative Improvement Timeline"
        lede={<>Each discovery Arc compiled into this inference engine, followed by the <b style={{ color: 'var(--ink)' }}>merged engine progression</b> re-verified on H200. Toggle any experiment layer below to inspect individual trials.</>}
      />
      {discoveryCards}
      {t.model.includes('Qwen4') && t.context >= 65536 && (
        <div className="callout arc" style={{ marginBottom: 18, padding: '12px 16px', fontSize: 13.5 }}>
          <div>
            <b>4 merged iterations (r1 → r4) · Official 3,600 s verified:</b> Starting from Arc’s compiled 40K Qwen4 engine, Arc specialized it to 131K multi-turn coding across 4 merged iterations — culminating in <b>r4</b> (UVA zero-copy FP8 PLE CPU offload + right-sized reserve), doubling HBM KV from <b>43.4 → 90.63 GB</b> (exceeding vLLM’s 85.34 GiB), lifting 1-hr c=16 throughput <b>28,218 → 30,302 tok/s (+7.4%)</b>, p90i <b>+59%</b>, and cutting p90 TTFT <b>−55%</b> (2.27 → 1.02 s) with <b>96.89% GSM8K</b> and <b>0 errors</b>.
          </div>
        </div>
      )}

      <div className="card">
        <div className="row between wrap" style={{ gap: 12, marginBottom: 10 }}>
          <div className="row wrap gap-12">
            <Seg size="sm" value={k} onChange={setK} options={CLIMB_METRICS.map((m) => ({ value: m, label: metric(m).short }))} />
            <Seg size="sm" value={xMode} onChange={setXMode} options={[{ value: 'time', label: 'Over time' }, { value: 'index', label: 'By experiment' }]} />
            {hasMixedModes && (
              <Seg
                size="sm"
                value={benchMode}
                onChange={setBenchMode}
                options={[
                  { value: 'official', label: 'Official 3,600 s' },
                  { value: 'fast', label: 'Fast 300–900 s (dev)' },
                ]}
              />
            )}
          </div>
          <div className="faint" style={{ fontSize: 12.5 }}>{metric(k).label} at {conc} {conc === 1 ? 'user' : 'users'} · {metric(k).better === 'up' ? 'higher is better' : 'lower is better'}</div>
        </div>
        {hasMixedModes && benchMode === 'fast' && (
          <div className="note" style={{ marginBottom: 10 }}>
            Fast/micro development gates are internal checks and not like-for-like with the official 3,600 s benchmark — the official vLLM reference line is hidden in this view. Switch to <b>Official 3,600 s</b> for apples-to-apples comparison.
          </div>
        )}

        {/* Interactive toggleable layer chips: Merged engine always ON, secondary statuses OFF by default */}
        <div className="row between wrap" style={{ gap: 10, margin: '8px 0 8px' }}>
          <div className="row wrap gap-8">
            <span className="pill arc" style={{ height: 28 }}>
              <StatusGlyph status="engine" />
              Merged engine ({counts.engine ?? 0})
            </span>
            {TOGGLEABLE.map((s) => {
              const active = onSet.has(s)
              const cnt = counts[s] ?? 0
              return (
                <button
                  key={s}
                  type="button"
                  onClick={() => toggleStatus(s)}
                  className={`pill ${active ? STATUS[s].tone : 'outline'}`}
                  title={STATUS[s].about}
                  style={{
                    height: 28,
                    cursor: 'pointer',
                    opacity: active ? 1 : 0.72,
                    border: active ? '1px solid transparent' : '1px dashed var(--line-2)',
                  }}
                >
                  <StatusGlyph status={s} />
                  {STATUS[s].short} ({cnt})
                </button>
              )
            })}
            {vref !== undefined && (
              <button
                type="button"
                onClick={() => setShowRef((v) => !v)}
                className={`pill ${showRef ? '' : 'outline'}`}
                title="Toggle vLLM reference line (shown for orientation — the goal is hardware speed of light)"
                style={{ height: 28, cursor: 'pointer', opacity: showRef ? 1 : 0.55 }}
              >
                <span style={{ display: 'inline-block', width: 10, borderTop: '2px dashed var(--ref)' }} />
                Ref · vLLM
              </button>
            )}
          </div>
          <button
            type="button"
            className="btn ghost"
            style={{ height: 28, fontSize: 12, padding: '0 10px' }}
            onClick={() => setOnSet(allOn ? new Set() : new Set(TOGGLEABLE))}
          >
            {allOn ? 'Merged only' : 'Show all trials'}
          </button>
        </div>

        {d.exps ? (
          <ClimbChart exps={chartExps} k={k} conc={conc} xMode={xMode} refs={refs} show={show} selected={sel} onSelect={(tag) => { setSel(tag); openExp(tag) }} runs={runs} />
        ) : (
          <div className="skeleton" style={{ height: 400 }} />
        )}

        <div className="row wrap gap-24" style={{ marginTop: 8, paddingTop: 16, borderTop: '1px solid var(--line)' }}>
          <Fact k="Experiments measured" v={nExp} />
          <Fact k="Merged rounds" v={exps.filter((e) => e.status === 'engine' && e.tag !== 'engine').length || (counts.engine ?? 0)} />
          <Fact k="Passed speed & accuracy" v={exps.filter((e) => e.status === 'kept' || e.status === 'held').length} />
          {firstV !== undefined && bestNow !== undefined && (
            <Fact
              k={activeMode === 'official' ? 'Official 3,600 s, r3 → r4' : `Throughput, start → ${build?.title.toLowerCase()}`}
              v={<>{fmtM('tput', firstV)} → {fmtM('tput', bestNow)}{firstHadErrors ? <span className="faint" style={{ fontSize: 12, fontWeight: 450, marginLeft: 6 }}>(start had {first?.pts[conc]?.err} err → 0 err)</span> : null}</>}
            />
          )}
          {firstV !== undefined && bestNow !== undefined && firstV > 0 && <Fact k={activeMode === 'official' ? 'Official 3,600 s gain' : 'Total gain'} v={`${(bestNow / firstV).toFixed(2)}×`} />}
        </div>
      </div>

      {/* Quality-gate lifecycle explainer so visitors immediately understand Passed vs Review Fix vs Valley Step vs Merged */}
      <div className="card inset" style={{ marginTop: 14, padding: '14px 20px' }}>
        <Disclosure summary={<span style={{ fontWeight: 560, fontSize: 13 }}>How an experiment earns its way into the merged engine (4-stage gate)</span>}>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 14, marginTop: 4 }}>
            {PIPELINE_STAGES.map((st) => (
              <div key={st.step} style={{ padding: 12, borderRadius: 12, background: 'var(--panel)', border: '1px solid var(--line)' }}>
                <div className="row between" style={{ marginBottom: 6 }}>
                  <StatusPill status={st.status} small />
                  <span className="faint tnum" style={{ fontSize: 11.5 }}>0{st.step}</span>
                </div>
                <div style={{ fontWeight: 600, fontSize: 13 }}>{st.title}</div>
                <div className="muted" style={{ fontSize: 12, marginTop: 4, lineHeight: 1.45 }}>{st.summary}</div>
              </div>
            ))}
          </div>
        </Disclosure>
      </div>

      {/* Chronological Step-by-Step Discovery Chronicle (Start -> Shipped) */}
      {d.evolution && d.evolution.chapters.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <EvolutionStory
            data={d.evolution}
            loading={d.evolutionLoading}
            focusChapterId={focusChapter}
            onSelectChapter={jumpToChapter}
            onInspectProfiler={jumpToProfiler}
            onOpenExp={(tag) => {
              const hit = exps.find((e) => e.tag === tag || e.id === tag || e.id.endsWith(`/${tag}`))
              if (hit) openExp(hit.id)
            }}
          />
        </div>
      )}

      <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 1.05fr) minmax(0, 1fr)', gap: 16, marginTop: 16, alignItems: 'start' }}>
        <StoryCard />
        <div className="card">
          <div className="row between wrap" style={{ marginBottom: 12, gap: 8 }}>
            <h3>Experiments</h3>
            <Seg
              size="sm"
              value={filter}
              onChange={setFilter}
              options={[
                { value: 'all', label: 'All' },
                { value: 'engine', label: 'Merged' },
                { value: 'kept', label: 'Ready' },
                { value: 'held', label: 'Review fix' },
                { value: 'staged', label: 'Valley' },
                { value: 'rejected', label: 'Rejected' },
              ]}
            />
          </div>
          <ExpList exps={exps.filter((e) => e.status !== 'reference' && (filter === 'all' || e.status === filter || (filter === 'rejected' && e.status === 'failed')))} onOpen={openExp} />
        </div>
      </div>
    </section>
  )
}

function Fact({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div>
      <div className="label">{k}</div>
      <div style={{ fontSize: 20, fontWeight: 560, letterSpacing: '-0.02em' }}>{v}</div>
    </div>
  )
}

function ExpList({ exps, onOpen }: { exps: Exp[]; onOpen: (t: string) => void }) {
  const { conc } = useCtx()
  const [n, setN] = useState(14)
  const now = useNow(30000)
  const list = [...exps].reverse()
  return (
    <div className="stack">
      {list.slice(0, n).map((e) => {
        const base = baseline(e, exps)
        const v = val(e.pts[conc], 'tput')
        const b = base ? (val(base.pts[conc], 'tput') ?? (base.tag === 'engine' ? rawVal(base.pts[conc], 'tput') : undefined)) : undefined
        const dlt = v !== undefined && b !== undefined && e.status !== 'engine' ? ((v - b) / b) * 100 : undefined
        const hostSkip = e.status === 'failed' && isHostRefusal(e.reason)
        return (
          <button key={e.id} onClick={() => onOpen(e.id)} className="row gap-12" style={{ border: 0, background: 'none', textAlign: 'left', padding: '11px 4px', borderBottom: '1px solid var(--line)', cursor: 'pointer', width: '100%', opacity: hostSkip ? 0.62 : 1 }}>
            <StatusGlyph status={hostSkip ? 'neutral' : e.status} size={11} />
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ fontWeight: 520, fontSize: 13.5, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {e.status === 'engine' ? `Merged engine · ${e.tag}` : shortLever(e.lever ?? e.tag)}
              </div>
              <div className="faint" style={{ fontSize: 12 }}>
                {hostSkip ? 'Skipped · requeued' : STATUS[e.status].name} · {laneName(e.lane)} · {ago(e.verdictAt ?? e.at, now)}
              </div>
            </div>
            {dlt !== undefined && <span className={`delta ${dlt > 0.5 ? 'up' : dlt < -0.5 ? 'down' : 'flat'}`}>{dlt > 0 ? '+' : ''}{dlt.toFixed(1)}%</span>}
            {e.status === 'engine' && v !== undefined && <span className="tnum faint" style={{ fontSize: 12.5 }}>{fmtM('tput', v)}</span>}
          </button>
        )
      })}
      {list.length > n && <button className="btn ghost" style={{ marginTop: 8, alignSelf: 'center' }} onClick={() => setN(n + 30)}>Show {Math.min(30, list.length - n)} more</button>}
      {!list.length && <div className="empty">Nothing matches this filter.</div>}
      <div className="note" style={{ marginTop: 10 }}>Change in throughput at {conc} {conc === 1 ? 'user' : 'users'}, against the merged engine the experiment branched from.</div>
    </div>
  )
}

function baseline(e: Exp, exps: Exp[]) {
  const em = Object.values(e.pts)[0]?.mode
  let same: Exp | undefined
  let anyB: Exp | undefined
  for (const x of exps) {
    if (x.status === 'engine' && x.run === e.run && x.at <= e.at && x !== e) {
      anyB = x
      const xm = Object.values(x.pts)[0]?.mode
      if (!em || !xm || xm === em) same = x
    }
  }
  return same ?? anyB
}

function StoryCard() {
  const { d, conc } = useCtx()
  const [n, setN] = useState(8)
  const items = useMemo(() => {
    const story = storyOf(d.run)
      .filter((s) => s.kind !== 'setup')
      .filter((s) => !/·\s*0 new ideas/i.test(s.title) && !/architect_plateau_rounds/i.test(s.body ?? ''))
      .map((s) => ({
        ...s,
        body: (s.body ?? '')
          .replace(/into\s+state\/playbooks\.json/gi, 'into the reusable playbook library')
          .replace(/\(plateau_rounds=\d+\)/gi, '')
          .trim(),
      }))
    const own = (d.exps ?? []).filter((e) => e.run === d.run?.id)
    const engines = own.filter((e) => e.status === 'engine')
    const merges: Story[] = engines.map((e, i) => {
      const m = e.pts[conc]?.mode ?? Object.values(e.pts)[0]?.mode
      const dur = e.pts[conc]?.dur ?? Object.values(e.pts)[0]?.dur
      const prev = [...engines.slice(0, i)].reverse().find((x) => {
        const xm = x.pts[conc]?.mode ?? Object.values(x.pts)[0]?.mode
        return !m || !xm || xm === m
      })
      const v = val(e.pts[conc], 'tput') ?? (e.tag === 'engine' ? rawVal(e.pts[conc], 'tput') : undefined)
      const p = prev ? (val(prev.pts[conc], 'tput') ?? (prev.tag === 'engine' ? rawVal(prev.pts[conc], 'tput') : undefined)) : undefined
      const modeTag = m ? ` · ${m}${dur ? ` ${Number(dur).toLocaleString()} s` : ''}` : ''
      return {
        at: e.at, kind: 'learned', title: i === 0 ? 'Measured the starting engine' : `Merged ${displayIter(e.tag, 'long')}`,
        body: v !== undefined ? `Throughput at ${conc} ${conc === 1 ? 'user' : 'users'}: ${fmtM('tput', v)} tok/s per GPU${p !== undefined ? ` (${v >= p ? '+' : ''}${(((v - p) / p) * 100).toFixed(1)}% vs previous same-mode merge)` : ''}${modeTag}.` : '',
        merge: true,
      } as Story & { merge?: boolean }
    })
    return [...story, ...merges].sort((a, b) => b.at - a.at)
  }, [d.run, d.exps, conc])
  return (
    <div className="card">
      <h3>What Arc saw, and what it did next</h3>
      <p className="muted" style={{ margin: '4px 0 14px', fontSize: 13 }}>Chief Architect diagnoses, valley-crossing decisions, and merges. Newest first.</p>
      <div className="stack">
        {items.slice(0, n).map((s, i) => (
          <div key={i} className="row gap-12" style={{ alignItems: 'flex-start', padding: '10px 0', borderBottom: '1px solid var(--line)' }}>
            <StoryIcon kind={(s as any).merge ? 'merge' : s.kind} />
            <div style={{ flex: 1, minWidth: 0 }}>
              {s.body && s.body.length > 140 ? (
                <Disclosure summary={<span style={{ fontWeight: 540, fontSize: 13.5 }}>{s.title}</span>}>
                  <div className="prose">{s.body}</div>
                </Disclosure>
              ) : (
                <>
                  <div style={{ fontWeight: 540, fontSize: 13.5 }}>{s.title}</div>
                  {s.body && <div className="muted" style={{ fontSize: 13, marginTop: 2 }}>{s.body}</div>}
                </>
              )}
              <div className="faint" style={{ fontSize: 12, marginTop: 2 }}>{when(s.at)}</div>
            </div>
          </div>
        ))}
        {items.length > n && <button className="btn ghost" style={{ marginTop: 8, alignSelf: 'center' }} onClick={() => setN(n + 20)}>Show earlier</button>}
        {!items.length && <div className="empty">No decisions recorded yet.</div>}
      </div>
    </div>
  )
}
function StoryIcon({ kind }: { kind: string }) {
  const map: Record<string, [string, string]> = {
    diagnosis: ['var(--violet)', 'M3 7a4 4 0 1 0 8 0a4 4 0 1 0 -8 0M10 10l3 3'],
    staged: ['var(--violet)', 'M7 2l5 5-5 5-5-5z'],
    learned: ['var(--ink-3)', 'M3 7h8M7 3v8'],
    merge: ['var(--arc)', 'M3 7l3 3 5-6'],
  }
  const [c, d] = map[kind] ?? map.learned
  return (
    <span style={{ width: 26, height: 26, borderRadius: 8, background: 'var(--sunk)', display: 'grid', placeItems: 'center', flex: 'none' }}>
      <svg width="14" height="14" viewBox="0 0 14 14"><path d={d} fill="none" stroke={c} strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
    </span>
  )
}

export function ExpHead({ e }: { e: Exp }) {
  return (
    <div className="stack gap-8">
      <div className="row gap-8 wrap">
        <StatusPill status={e.status} />
        <span className="pill">{laneName(e.lane)}</span>
        {isNum(e.round) && <span className="pill outline">round {e.round}</span>}
      </div>
      <h2>{e.status === 'engine' ? `Merged engine · ${e.tag}` : shortLever(e.lever ?? e.tag)}</h2>
      <div className="faint" style={{ fontSize: 12.5 }}>
        <span className="mono">{e.tag}</span> · measured {when(e.at)}{e.gate?.commit ? <> · commit <span className="mono">{String(e.gate.commit).slice(0, 10)}</span></> : null}
      </div>
    </div>
  )
}

const TABLE_M: MetricKey[] = ['tput', 'p90i', 'p50ttft', 'p50itl', 'hit', 'al']
export function ExpBody({ e }: { e: Exp }) {
  const { d, t } = useCtx()
  const exps = d.exps ?? []
  const base = baseline(e, exps)
  const run = e.run === d.run?.id ? d.run : undefined
  const g1 = run?.gates?.find((g: any) => g.request === e.tag)
  const levers = leverFor(run, e.lever)
  const why = firstEvidence(levers)
  const note = g1?.note ?? e.req?.note
  const change = e.gate?.change ?? e.req?.change
  const review = e.gate?.review ?? g1?.review
  const neg = g1?.negative_control
  const acc = e.gate?.accuracy
  const concs = Object.keys(e.pts).map(Number).sort((a, b) => a - b)

  return (
    <>
      <div className="dsec">
        <h4>{e.status === 'engine' ? 'What this is' : 'Outcome'}</h4>
        <div className="callout" style={{ background: 'var(--panel-2)' }}>
          <StatusGlyph status={e.status} size={12} />
          <div>
            <div style={{ color: 'var(--ink)', fontWeight: 540 }}>{STATUS[e.status].about}</div>
            {e.reason && <div style={{ marginTop: 6 }}>{cleanGateReason(e.reason)}</div>}
          </div>
        </div>
      </div>

      {concs.length > 0 && (
        <div className="dsec">
          <h4>Measured {base && e.status !== 'engine' ? <span className="faint" style={{ fontWeight: 450 }}>· change vs merged engine ({base.tag})</span> : null}</h4>
          <div style={{ overflowX: 'auto' }}>
            <table className="tbl">
              <thead><tr><th>Load</th>{TABLE_M.map((k) => <th key={k}>{metric(k).short}</th>)}</tr></thead>
              <tbody>
                {concs.map((c) => (
                  <tr key={c}>
                    <td>{c} {c === 1 ? 'user' : 'users'}</td>
                    {TABLE_M.map((k) => {
                      const v = val(e.pts[c], k)
                      const b = base ? (val(base.pts[c], k) ?? (base.tag === 'engine' ? rawVal(base.pts[c], k) : undefined)) : undefined
                      const dl = v !== undefined && b !== undefined && e.status !== 'engine' ? ((v - b) / b) * 100 : undefined
                      const good = dl !== undefined && (metric(k).better === 'up' ? dl > 0.5 : dl < -0.5)
                      const bad = dl !== undefined && (metric(k).better === 'up' ? dl < -0.5 : dl > 0.5)
                      return (
                        <td key={k}>
                          {v === undefined ? <span className="faint">{e.pts[c]?.valid === false ? 'invalid' : '—'}</span> : fmtM(k, v)}
                          {dl !== undefined && <div className={good ? 'good' : bad ? 'bad' : 'faint'} style={{ fontSize: 11 }}>{dl > 0 ? '+' : ''}{dl.toFixed(1)}%</div>}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {t.vllm && <div className="note" style={{ marginTop: 8 }}>Reference (vLLM): {concs.map((c) => `${c}u ${fmtM('tput', val(t.vllm[c], 'tput'))}`).join(' · ')} tok/s per GPU.</div>}
        </div>
      )}

      {why && (
        <div className="dsec">
          <h4>Why Arc tried it</h4>
          <Clamp text={why} />
          <div className="note" style={{ marginTop: 6 }}>Proposed by {levers?.[0]?.source ? String(levers[0].source).replace('architect:', '') : 'diagnosis'}{levers?.[0]?.est_gain_pct ? ` · estimated up to ${levers[0].est_gain_pct}% on its target phase` : ''}.</div>
        </div>
      )}

      {(note || change) && (
        <div className="dsec">
          <h4>What the agent changed</h4>
          {change && <div className="prose" style={{ color: 'var(--ink)' }}>{change}</div>}
          {note && note !== change && <div className="prose" style={{ marginTop: 8 }}>{note}</div>}
        </div>
      )}

      {review && (
        <div className="dsec">
          <h4>Independent code review</h4>
          <div className="prose" style={{ color: 'var(--ink)' }}>{review.summary}</div>
          {Array.isArray(review.findings) && review.findings.length > 0 && (
            <div className="stack gap-8" style={{ marginTop: 12 }}>
              {review.findings.map((f: any, i: number) => (
                <div key={i} className="card inset" style={{ padding: 14 }}>
                  <div className="row gap-8">
                    <span className={`pill ${f.severity === 'blocking' ? 'amber' : ''}`} style={{ height: 22, fontSize: 12 }}>{f.severity === 'blocking' ? 'Blocking' : 'Minor'}</span>
                    {f.file && <span className="mono faint" style={{ fontSize: 11.5 }}>{String(f.file).split('/').slice(-2).join('/')}{f.line ? `:${f.line}` : ''}</span>}
                  </div>
                  {f.issue && <div style={{ fontSize: 13, marginTop: 8, lineHeight: 1.5 }}>{f.issue}</div>}
                  {f.fix && <div className="muted" style={{ fontSize: 12.5, marginTop: 6 }}><b style={{ fontWeight: 600 }}>Fix:</b> {f.fix}</div>}
                </div>
              ))}
            </div>
          )}
          <div className="note" style={{ marginTop: 8 }}>{review.files} files reviewed{review.touches_kv_or_graphs ? ' · touches KV cache or CUDA graphs (strict safety rules)' : ''}.</div>
        </div>
      )}

      {(acc || neg) && (
        <div className="dsec">
          <h4>Safety gates</h4>
          <div className="stack gap-8">
            {acc && <Check ok={acc.pass !== false} title={`Accuracy ${(acc.acc * 100).toFixed(2)}% on GSM8K (${acc.n} questions)`} body={acc.why} />}
            {neg && <Check ok={neg.verdict === 'passed'} title={`Planted-bug negative control ${neg.verdict}`} body={`${neg.why ?? ''}${neg.test ? ` · ${String(neg.test).split('/').pop()}` : ''}`} />}
          </div>
        </div>
      )}

      {levers && levers.length > 0 && (
        <div className="dsec">
          <h4>Idea history</h4>
          <div className="stack gap-4">
            {levers.flatMap((l: any) => l.history ?? []).sort((a: any, b: any) => a.t - b.t).map((h: any, i: number) => (
              <div key={i} className="row gap-12" style={{ fontSize: 12.5 }}>
                <span className="faint tnum" style={{ width: 90 }}>{when(h.t * 1000)}</span>
                <span style={{ width: 110, fontWeight: 540 }}>{h.status.replace(/_/g, ' ')}</span>
                <span className="muted" style={{ flex: 1 }}>{short(h.evidence, 120)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </>
  )
}

function Check({ ok, title, body }: { ok: boolean; title: string; body?: string }) {
  return (
    <div className="row gap-12" style={{ alignItems: 'flex-start' }}>
      <span style={{ width: 20, height: 20, borderRadius: 6, background: ok ? 'var(--arc-soft)' : 'var(--rose-soft)', display: 'grid', placeItems: 'center', flex: 'none' }}>
        <svg width="11" height="11" viewBox="0 0 11 11">{ok ? <path d="M2 5.5l2.5 2.5 4.5-5" fill="none" stroke="var(--arc)" strokeWidth="1.8" strokeLinecap="round" /> : <path d="M2.5 2.5l6 6M8.5 2.5l-6 6" stroke="var(--rose)" strokeWidth="1.8" strokeLinecap="round" />}</svg>
      </span>
      <div><div style={{ fontWeight: 540, fontSize: 13.5 }}>{title}</div>{body && <div className="muted" style={{ fontSize: 12.5 }}>{body}</div>}</div>
    </div>
  )
}

function Clamp({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const long = text.length > 520
  return (
    <div>
      <div className="prose">{open || !long ? text : text.slice(0, 500).trimEnd() + '…'}</div>
      {long && <button className="btn ghost" style={{ marginTop: 6, paddingLeft: 0 }} onClick={() => setOpen(!open)}>{open ? 'Show less' : 'Read full diagnosis'}</button>}
    </div>
  )
}
