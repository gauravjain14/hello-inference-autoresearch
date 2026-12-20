import { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { Drawer, RunPill, Seg, Skeleton } from '../components/ui'
import { apiPost, reload, URLS, useNow } from '../lib/api'
import { PUBLIC } from '../lib/public'
import { ago, cleanRunSummary, displayIter, num, when } from '../lib/format'
import { ctxLabel, latestSnap, modeLabel, solOf, workloadLabel, type Build, type Target } from '../lib/model'
import { SolCard } from '../components/Sol'
import { AgentTreeBlock } from '../components/AgentTree'
import { findAaSpeed } from '../components/SingleUserSpeedCard'
import { useTarget, useTargets, type TargetData } from '../lib/useTarget'
import { NowSection, ConfigSection } from '../sections/Overview'
import { CompareSection } from '../sections/CompareSection'
import { ClimbSection, ExpBody, ExpHead } from '../sections/Climb'
import { TrafficSection } from '../sections/Traffic'
import { TimeSection } from '../sections/TimeSection'
import { TrustSection } from '../sections/Trust'

export interface Ctx {
  t: Target
  d: TargetData
  conc: number
  setConc: (c: number) => void
  build?: Build
  setBuild: (id: string) => void
  openExp: (tag: string) => void
  regime: string
  setRegime: (r: string) => void
  focusChapter?: string
  jumpToChapter: (chapterId: string) => void
  profilerVar?: string
  jumpToProfiler: (variantId: string) => void
}
const C = createContext<Ctx | null>(null)
export const useCtx = () => useContext(C)!

const SECTIONS = [
  { id: 'now', label: 'Now' },
  { id: 'agents', label: 'Agent Tree' },
  { id: 'config', label: 'Config' },
  { id: 'climb', label: 'Timeline' },
  { id: 'time', label: 'Profiler & SoL' },
  { id: 'traffic', label: 'Traffic' },
  { id: 'compare', label: 'Ref check' },
  { id: 'trust', label: 'Trust' },
]

export function TargetPage({ tkey }: { tkey: string }) {
  const { targets, loading } = useTargets()
  const t = targets.find((x) => x.key === tkey)
  const d = useTarget(t)
  const [conc, setConc] = useState<number>(0)
  const [buildId, setBuild] = useState<string>('')
  const [sel, setSel] = useState<string | undefined>()
  const [regime, setRegime] = useState('')
  const [focusChapter, setFocusChapter] = useState<string | undefined>()
  const [profilerVar, setProfilerVar] = useState<string | undefined>()
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [actionMsg, setActionMsg] = useState<{ tone: 'arc' | 'rose'; text: string } | null>(null)
  const now = useNow(10000)
  const sections = useMemo(() => {
    if (!t || !findAaSpeed(t.key)) return SECTIONS
    const out = [...SECTIONS]
    const idx = out.findIndex((s) => s.id === 'compare')
    out.splice(idx >= 0 ? idx + 1 : out.length, 0, { id: 'aa-speed', label: 'Single-user c=1' })
    return out
  }, [t?.key])
  const active = useActiveSection(sections)

  useEffect(() => {
    const q = location.hash.split('?')[1]
    const targetSec = q ? new URLSearchParams(q).get('s') : null
    if (targetSec && t) {
      setTimeout(() => {
        document.getElementById(targetSec)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }, 80)
    }
  }, [t?.key])

  useEffect(() => {
    if (!conc && d.concs.length) setConc(d.concs[d.concs.length - 1])
  }, [d.concs, conc])
  const build = d.builds.find((b) => b.id === buildId) ?? d.builds[0]

  if (!t) return <main className="page">{loading ? <Skeleton h={400} /> : <div className="empty">No such build.</div>}</main>
  const c = conc || d.concs[d.concs.length - 1] || 16
  const jumpToChapter = (chapterId: string) => {
    setFocusChapter(chapterId)
    setTimeout(() => {
      const el = document.getElementById(`evo-${chapterId}`) ?? document.getElementById('climb')
      el?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }, 40)
  }
  const jumpToProfiler = (variantId: string) => {
    setProfilerVar(variantId)
    document.getElementById('time')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const ctx: Ctx = { t, d, conc: c, setConc, build, setBuild, openExp: setSel, regime, setRegime, focusChapter, jumpToChapter, profilerVar, jumpToProfiler }
  const sols = solOf(latestSnap(d.history))
  const heroSols = sols.length ? sols : (d.forwardPass?.sol_gauges ?? [])
  const mergeCount = (d.exps ?? []).filter((e) => e.status === 'engine' && e.tag !== 'engine').length
  const selExp = d.exps?.find((e) => e.id === sel)
  const isRunning = d.runMeta?.status === 'running'
  const isHeld = Boolean(d.runMeta?.held || d.runMeta?.gpus?.held)

  const runAction = async (kind: 'resume' | 'hold' | 'release') => {
    if (!t.runId) return
    setBusyAction(kind)
    setActionMsg(null)
    try {
      if (kind === 'hold') {
        await apiPost(URLS.holdRun(t.runId), { why: 'Operator requested graceful hold from build page', by: 'operator' })
        await Promise.all([reload(URLS.runs), reload(URLS.run(t.runId))])
        setActionMsg({ tone: 'arc', text: 'Hold set — active H200 jobs will finish cleanly; no new GPU jobs will start until released.' })
      } else if (kind === 'release') {
        await apiPost(URLS.releaseRun(t.runId), { why: 'Operator released hold from build page', by: 'operator' })
        await Promise.all([reload(URLS.runs), reload(URLS.run(t.runId))])
        setActionMsg({ tone: 'arc', text: 'Hold released — orchestrator can lease H200 GPUs again.' })
      } else {
        await apiPost(URLS.resumeRun(t.runId), {})
        await Promise.all([reload(URLS.runs), reload(URLS.run(t.runId))])
        setActionMsg({ tone: 'arc', text: 'Climb resumed — autonomous agents are climbing toward speed of light.' })
      }
    } catch (err) {
      setActionMsg({ tone: 'rose', text: `Action failed: ${(err as Error).message}` })
    } finally {
      setBusyAction(null)
    }
  }

  return (
    <C.Provider value={ctx}>
      <main className="page fadein">
        <div className="crumbs"><a href="#/">Models</a><span>/</span><span style={{ color: 'var(--ink-2)' }}>{t.name}</span></div>
        <div className="row between wrap hero-split" style={{ alignItems: 'flex-start', gap: 28 }}>
          <div style={{ flex: 1, minWidth: 320 }}>
            <div className="row gap-8 wrap" style={{ marginBottom: 14 }}>
              {t.releaseStatus === 'ready' ? (
                <span className="pill arc">Release ready</span>
              ) : (
                <span className="pill amber">Ongoing</span>
              )}
              <RunPill run={d.runMeta} merges={mergeCount} />
              <span className="pill outline">{t.gpus}× {t.gpu}</span>
              <span className="pill outline">{t.precision}</span>
              <span className="pill outline">{t.parLabel}</span>
              <span className="pill outline">{ctxLabel(t.context)} context</span>
            </div>
            <h1>{t.name}</h1>
            <p className="lede" style={{ marginTop: 12 }}>
              {sols.length
                ? <>Climbing toward the <b style={{ color: 'var(--ink)' }}>hardware speed of light</b>: the physical floor set by {t.gpu} memory bandwidth and tensor compute. vLLM is tracked solely as a reference check.</>
                : <>Dedicated inference engine tuned for <b style={{ color: 'var(--ink)' }}>{t.gpus}× {t.gpu}</b> and <b style={{ color: 'var(--ink)' }}>{ctxLabel(t.context)}</b> context, optimized directly toward the hardware speed of light.</>}
            </p>
            <div className="row wrap gap-8" style={{ marginTop: 16 }}>
              <a href={`#/deploy?target=${encodeURIComponent(t.key)}`} className={`btn ${isRunning ? '' : 'primary'}`}>
                Deploy this engine
              </a>
              {t.runId && (
                <a href={`#/r/${encodeURIComponent(t.runId)}`} className={`btn ${isRunning ? 'primary' : ''}`}>
                  {PUBLIC ? 'Run details →' : isRunning ? 'Steer live climb →' : 'Mission control & steering →'}
                </a>
              )}
              {t.runId && !PUBLIC && (
                <button
                  className="btn"
                  disabled={!!busyAction}
                  onClick={() => runAction(isRunning ? (isHeld ? 'release' : 'hold') : 'resume')}
                  title={isRunning ? 'Finishes active H200 jobs cleanly without launching new ones' : 'Resume autonomous climb'}
                >
                  {busyAction ? 'Working…' : isRunning ? (isHeld ? 'Release GPU hold' : 'Hold after current job') : 'Resume climb'}
                </button>
              )}
            </div>
            {(t.gitBranch || (t.gitNightlyBranch && d.builds.some((b) => b.kind === 'best'))) && (
              <div className="row wrap gap-8" style={{ marginTop: 10 }}>
                {t.gitBranch && (
                  <span className="chip mono" style={{ fontSize: 11.5 }} title="Stable (Merged) production build branch">
                    <b>stable:</b> {t.gitBranch}
                  </span>
                )}
                {t.gitNightlyBranch && d.builds.some((b) => b.kind === 'best') && (
                  <span className="chip mono" style={{ fontSize: 11.5 }} title="Nightly (Pending merge) preview build branch">
                    <b>nightly:</b> {t.gitNightlyBranch}
                  </span>
                )}
              </div>
            )}
            {actionMsg && <div className={`callout ${actionMsg.tone}`} style={{ marginTop: 12, padding: '10px 14px' }}>{actionMsg.text}</div>}
          </div>
          <div className="stack gap-8 hero-meta" style={{ textAlign: 'right', minWidth: 230, paddingTop: 6 }}>
            <div className="label">Workload</div>
            <div style={{ fontWeight: 540 }}>{workloadLabel(d.run?.spec, t)}</div>
            <div className="faint" style={{ fontSize: 12.5 }}>{modeLabel(d.run?.spec, t)}</div>
            {d.runMeta && (() => {
              const startedTs = (d.runMeta.created && d.runMeta.created > 1_000_000_000)
                ? d.runMeta.created
                : ((d.runMeta.phases as any[] | undefined)?.find((p) => p?.started > 1_000_000_000)?.started ?? 0)
              return (
                <div className="faint" style={{ fontSize: 12.5 }}>
                  Run spend ${num(d.runMeta.spend?.total_usd, 0)} · {num(d.runMeta.gpus?.gpu_hours, 1)} GPU-h{startedTs > 0 ? ` · started ${ago(startedTs * 1000, now)}` : ''}
                </div>
              )
            })()}
          </div>
        </div>

        {heroSols.length > 0 && (
          <div className="grid fadein" style={{ gridTemplateColumns: `repeat(${Math.min(3, heroSols.length)}, minmax(0, 1fr))`, gap: 14, marginTop: 28 }}>
            {heroSols.slice(0, 3).map((s) => (
              <SolCard key={s.regime} s={s} history={d.history} selected={regime === s.regime}
                onClick={() => { setRegime(s.regime); document.getElementById('time')?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }} />
            ))}
          </div>
        )}
        {heroSols.length > 0 && (() => {
          const snap = latestSnap(d.history)
          return (
            <div className="note" style={{ marginTop: 10 }}>
              {snap
                ? <>Speed-of-light gauges on Arc’s merged engine ({displayIter(snap.tag, 'long')}, {when(snap.at)}). Click any gauge for the Nsight forward-pass timeline and phase floors.</>
                : <>Speed-of-light gauges against {t.gpus}× {t.gpu} hardware roofline floors ({heroSols[0].basis ?? 'measured HBM bandwidth and NVLink latency'}). Click any gauge for the Nsight forward-pass timeline.</>}
            </div>
          )
        })()}

        <SubNav active={active} ctx={ctx} sections={sections} />

        <NowSection />
        {t.runId && <AgentTreeBlock runId={t.runId} />}
        <ConfigSection />
        <ClimbSection />
        <TimeSection />
        <TrafficSection />
        <CompareSection />
        <TrustSection />
        <Drawer open={!!selExp} onClose={() => setSel(undefined)} head={selExp && <ExpHead e={selExp} />}>
          {selExp && <ExpBody e={selExp} />}
        </Drawer>
      </main>
    </C.Provider>
  )
}

function SubNav({ active, ctx, sections }: { active: string; ctx: Ctx; sections: { id: string; label: string }[] }) {
  const [stuck, setStuck] = useState(false)
  useEffect(() => {
    const f = () => setStuck(window.scrollY > 220)
    window.addEventListener('scroll', f, { passive: true })
    return () => window.removeEventListener('scroll', f)
  }, [])
  const { d, conc, setConc, build, setBuild } = ctx
  return (
    <div className={`subnav ${stuck ? 'stuck' : ''}`}>
      <div className="links">
        {sections.map((s) => (
          <a key={s.id} href={`#/m/${encodeURIComponent(ctx.t.key)}?s=${s.id}`} className={active === s.id ? 'on' : ''}
            onClick={(e) => {
              e.preventDefault()
              document.getElementById(s.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
            }}>{s.label}</a>
        ))}
      </div>
      <div className="row gap-12 wrap subnav-controls">
        {d.builds.length > 1 && (
          <select className="select" value={build?.id} onChange={(e) => setBuild(e.target.value)} title="Which build the numbers describe">
            {d.builds.map((b) => <option key={b.id} value={b.id}>{b.title} · {b.label}</option>)}
          </select>
        )}
        {d.concs.length > 0 && (
          <Seg value={conc} onChange={setConc} options={d.concs.map((c) => ({ value: c, label: `${c} ${c === 1 ? 'user' : 'users'}` }))} />
        )}
      </div>
    </div>
  )
}

function useActiveSection(sections: { id: string; label: string }[]) {
  const [active, setActive] = useState('now')
  useEffect(() => {
    const f = () => {
      let cur = 'now'
      for (const s of sections) {
        const el = document.getElementById(s.id)
        if (el && el.getBoundingClientRect().top < 200) cur = s.id
      }
      setActive(cur)
    }
    window.addEventListener('scroll', f, { passive: true })
    f()
    return () => window.removeEventListener('scroll', f)
  }, [sections])
  return active
}

export function useBuildColors(builds: Build[]) {
  return useMemo(() => {
    const map: Record<string, string> = {}
    const ms = ['var(--arc)', 'var(--violet)', 'var(--amber)']
    let mi = 0
    for (const b of builds) {
      if (b.kind === 'engine') map[b.id] = 'var(--arc)'
      else if (b.kind === 'best') map[b.id] = b.status === 'held' ? 'var(--amber)' : 'var(--violet)'
      else map[b.id] = ms[mi++ % ms.length]
    }
    return map
  }, [builds])
}
