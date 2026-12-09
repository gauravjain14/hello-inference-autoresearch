import { useEffect, useMemo, useState } from 'react'
import { Info, Skeleton } from '../components/ui'
import { apiPost, reload, URLS, useApi } from '../lib/api'
import { when, num } from '../lib/format'
import { buildExps, buildsFor, ctxLabel, val, type Target } from '../lib/model'
import { plainSpec } from '../lib/vocab'
import { useTargets } from '../lib/useTarget'
import { log, useWidth } from '../charts/scale'

export function Deploy() {
  const { targets, loading } = useTargets()
  const policyQ = useApi<any>(URLS.trafficPolicy, 60000)

  const [winMin, setWinMin] = useState(30)
  const [hyst, setHyst] = useState(3)
  const [shift, setShift] = useState(1.5)
  const [canary, setCanary] = useState(10)
  const [autoSwitch, setAutoSwitch] = useState(false)
  const [autoCompile, setAutoCompile] = useState(false)
  const [requireHuman, setRequireHuman] = useState(true)
  const [savingPolicy, setSavingPolicy] = useState(false)
  const [policyNote, setPolicyNote] = useState<string | null>(null)

  useEffect(() => {
    const p = policyQ.data
    if (!p) return
    setWinMin(p.window_minutes ?? 30)
    setHyst(p.hysteresis_windows ?? 3)
    setShift(p.shape_shift_ratio ?? 1.5)
    setCanary(p.canary_max_share_pct ?? 10)
    setAutoSwitch(!!p.auto_switch_existing_build)
    setAutoCompile(!!p.auto_compile_new_regime)
    setRequireHuman(p.require_human_approval !== false)
  }, [policyQ.data])

  const savePolicy = async () => {
    setSavingPolicy(true)
    setPolicyNote(null)
    try {
      await apiPost(URLS.trafficPolicy, {
        window_minutes: winMin,
        hysteresis_windows: hyst,
        shape_shift_ratio: shift,
        canary_max_share_pct: canary,
        auto_switch_existing_build: autoSwitch,
        auto_compile_new_regime: autoCompile,
        require_human_approval: requireHuman,
      })
      await reload(URLS.trafficPolicy)
      setPolicyNote('Saved traffic-window policy to state/traffic_policy.json.')
    } catch (err) {
      setPolicyNote(`Save failed: ${(err as Error).message}`)
    } finally {
      setSavingPolicy(false)
    }
  }

  useEffect(() => {
    const q = location.hash.split('?')[1] ?? ''
    const params = new URLSearchParams(q)
    if (params.get('target')) {
      setTimeout(() => document.getElementById('static-builds')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 150)
    }
  }, [targets.length])

  const families = useMemo(() => {
    const m = new Map<string, Target[]>()
    for (const t of targets) {
      const k = `${t.model}|${t.gpus}|${t.gpu}`
      if (!m.has(k)) m.set(k, [])
      m.get(k)!.push(t)
    }
    return [...m.values()]
  }, [targets])

  return (
    <main className="page fadein">
      <div className="row between wrap" style={{ gap: 20, alignItems: 'flex-end' }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Deploy &amp; Traffic Governor</div>
          <h1 style={{ marginTop: 8, maxWidth: 940 }}>Independent static builds per traffic regime.</h1>
          <p className="lede" style={{ maxWidth: 780 }}>
            No single binary compromises between short prompts and 131K–1M multi-turn sessions. Arc compiles independent static builds per
            (model, GPU topology, traffic regime), watches live traffic over window <b style={{ color: 'var(--ink)' }}>X</b>,
            and promotes or compiles the matching build automatically when traffic shifts.
          </p>
        </div>
        <a href="#/optimize" className="btn primary" style={{ height: 40, padding: '0 18px' }}>
          Optimize a new model →
        </a>
      </div>

      {/* 1. Static Compiled Builds Map */}
      <h2 id="static-builds" style={{ marginTop: 40, scrollMarginTop: 90 }}>Compiled static builds by traffic regime</h2>
      <p className="muted" style={{ marginTop: 6, maxWidth: 740 }}>
        Deploy <b>Stable</b> (merged mainline) for production SLA guarantees, or test <b>Nightly</b> (verified, pending merge) for the latest autonomous gains.
      </p>
      <div className="stack gap-16" style={{ marginTop: 18 }}>
        {loading && <Skeleton h={180} />}
        {families.map((ts) => <Family key={ts[0].id} ts={ts} />)}
      </div>

      {/* 2. Interactive Traffic-Drift Window X Policy */}
      <div className="card" style={{ marginTop: 48 }}>
        <div className="row between wrap" style={{ gap: 16 }}>
          <div>
            <div className="eyebrow">Traffic-regime governor</div>
            <h2 style={{ fontSize: 21, marginTop: 4 }}>Observation window X &amp; static-build switching policy</h2>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
              When live traffic drifts by {shift}× for {hyst} consecutive {winMin}-minute windows, Arc switches to the matching compiled static build or compiles a new regime target.
            </p>
          </div>
          <button className="btn primary" disabled={savingPolicy} onClick={savePolicy}>
            {savingPolicy ? 'Saving…' : 'Save policy'}
          </button>
        </div>

        <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 14, marginTop: 20 }}>
          <NumField label="Window X (minutes)" value={winMin} min={5} max={1440} step={5} onChange={setWinMin} help="Duration of each live traffic observation window." />
          <NumField label="Consecutive windows" value={hyst} min={1} max={12} step={1} onChange={setHyst} help="Consecutive shifted windows required before declaring drift." />
          <NumField label="Shape-shift ratio (×)" value={shift} min={1.1} max={5} step={0.1} onChange={setShift} help="Median/p90 prompt or output length change factor." />
          <NumField label="Canary max traffic (%)" value={canary} min={1} max={50} step={1} onChange={setCanary} help="Maximum share of live traffic sent to a canary before full cutover." />
        </div>

        <div className="row wrap gap-24" style={{ marginTop: 18, paddingTop: 16, borderTop: '1px solid var(--line)' }}>
          <CheckToggle checked={autoSwitch} onChange={setAutoSwitch} label="Auto-load matching compiled static build on drift" />
          <CheckToggle checked={autoCompile} onChange={setAutoCompile} label="Auto-launch new static climb if no build matches" />
          <CheckToggle checked={requireHuman} onChange={setRequireHuman} label="Require human sign-off before production cutover" />
        </div>
        {policyNote && <div className="callout arc" style={{ marginTop: 14, padding: '10px 14px' }}>{policyNote}</div>}
      </div>

      {/* 3. Packaged Releases & Gateway Endpoints */}
      <h2 style={{ marginTop: 48 }}>Packaged releases &amp; endpoints</h2>
      <p className="muted" style={{ marginTop: 6, maxWidth: 720 }}>Verified engine releases recorded in run ledgers and active serving endpoints.</p>
      <div className="stack gap-12" style={{ marginTop: 18 }}>
        {targets.filter((t) => t.runId).map((t) => <Releases key={t.id} t={t} />)}
        <Endpoints />
      </div>
    </main>
  )
}

function NumField({ label, value, min, max, step, onChange, help }: { label: string; value: number; min: number; max: number; step: number; onChange: (n: number) => void; help: string }) {
  return (
    <div className="card inset" style={{ padding: 14 }}>
      <div className="label row gap-4">{label}<Info text={help} /></div>
      <input
        className="field tnum"
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ marginTop: 8, fontWeight: 600, fontSize: 16 }}
      />
    </div>
  )
}

function CheckToggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <label className="row gap-8" style={{ cursor: 'pointer', fontSize: 13.5, color: 'var(--ink)' }}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} style={{ accentColor: 'var(--arc)', width: 15, height: 15 }} />
      <span>{label}</span>
    </label>
  )
}

function Family({ ts }: { ts: Target[] }) {
  const [ref, w] = useWidth<HTMLDivElement>(900)
  const [copied, setCopied] = useState<string | null>(null)
  const L = 160
  const R = 24
  const X = log(1024, 1048576, L, w - R)
  const ticks = [1024, 4096, 16384, 65536, 131072, 262144, 1048576]

  const copyText = (key: string, cmd: string) => {
    navigator.clipboard?.writeText(cmd).catch(() => {})
    setCopied(key)
    setTimeout(() => setCopied(null), 2000)
  }

  return (
    <div className="card">
      <div className="row between wrap" style={{ gap: 12 }}>
        <div>
          <div className="faint" style={{ fontSize: 13 }}>{ts[0].org}</div>
          <h3 style={{ fontSize: 20 }}>{ts[0].name} <span className="faint" style={{ fontWeight: 450 }}>· {ts[0].gpus}× {ts[0].gpu}</span></h3>
        </div>
        <span className="pill">{ts.length} {ts.length === 1 ? 'static build' : 'independent static builds'}</span>
      </div>

      <div ref={ref} style={{ position: 'relative', marginTop: 20 }}>
        <svg width={w} height={ts.length * 58 + 34} style={{ display: 'block' }}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={X(t)} x2={X(t)} y1={0} y2={ts.length * 58} stroke="var(--grid)" />
              <text x={X(t)} y={ts.length * 58 + 22} textAnchor="middle" style={{ fontSize: 11.5, fill: 'var(--ink-3)' }}>{ctxLabel(t)}</text>
            </g>
          ))}
          {ts.map((t, i) => <BuildBand key={t.id} t={t} y={i * 58 + 10} X={X} L={L} />)}
        </svg>
        <div className="faint" style={{ fontSize: 11.5, textAlign: 'right' }}>context length, tokens (log scale)</div>
      </div>

      <div className="stack gap-10" style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
        {ts.map((t) => {
          const stableCmd = `git checkout ${t.gitBranch ?? 'main'} && python -m resin.serve --model ${t.model} --target targets/${t.id}`
          const nightlyCmd = `git checkout ${t.gitNightlyBranch} && python -m resin.serve --model ${t.model} --target targets/${t.id}`
          return (
            <div key={t.id} className="row between wrap" style={{ gap: 12, fontSize: 13 }}>
              <div className="row gap-8 wrap">
                <span className={`pill ${t.releaseStatus === 'ready' ? 'arc' : 'amber'}`} style={{ height: 22, fontSize: 11.5 }}>
                  {t.releaseStatus === 'ready' ? 'Stable ready' : 'Preview'}
                </span>
                <a href={`#/m/${encodeURIComponent(t.key)}`} style={{ fontWeight: 600 }}>{ctxLabel(t.context)} · {t.workloadKind === 'agentx' ? 'AgentX' : 'Fixed prompts'}</a>
                {t.gitBranch && <span className="mono muted" style={{ fontSize: 12 }}>stable: {t.gitBranch}</span>}
                {t.gitNightlyBranch && <span className="mono muted" style={{ fontSize: 12 }}>· nightly: {t.gitNightlyBranch}</span>}
              </div>
              <div className="row gap-8">
                <button className="btn ghost" style={{ height: 28, fontSize: 12 }} onClick={() => copyText(t.id, stableCmd)}>
                  {copied === t.id ? 'Copied Stable serve cmd' : 'Copy Stable serve'}
                </button>
                {t.gitNightlyBranch && (
                  <button
                    className="btn ghost"
                    style={{ height: 28, fontSize: 12, color: 'var(--arc-ink)' }}
                    onClick={() => copyText(`${t.id}-nightly`, nightlyCmd)}
                  >
                    {copied === `${t.id}-nightly` ? 'Copied Nightly serve cmd' : 'Copy Nightly serve'}
                  </button>
                )}
              </div>
            </div>
          )
        })}
      </div>

      {ts.some((t) => t.specs.some((s) => /Independent static build/i.test(s))) && (
        <div className="callout arc" style={{ marginTop: 14 }}>
          <div><b>Switch rule:</b> {plainSpec(ts.flatMap((t) => t.specs).find((s) => /Independent static build/i.test(s))!).plain}</div>
        </div>
      )}
    </div>
  )
}

function BuildBand({ t, y, X, L }: { t: Target; y: number; X: (v: number) => number; L: number }) {
  const pts = useApi<any>(t.runId ? URLS.stream(t.runId, 'points') : null, 60000)
  const gates = useApi<any>(t.runId ? URLS.stream(t.runId, 'gate') : null, 60000)
  const exps = useMemo(() => (t.runId && pts.data ? buildExps(t.runId, pts.data, gates.data) : undefined), [t.runId, pts.data, gates.data])
  const b = buildsFor(t, exps)[0]
  const concs = Object.keys(t.vllm).map(Number).sort((a, b) => a - b)
  const all = [...new Set([...concs, ...Object.keys(b?.pts ?? {}).map(Number)])].sort((a, b) => a - b)
  const c = [...all].reverse().find((cc) => val(b?.pts[cc], 'tput') !== undefined)
  const x1 = X(Math.min(1048576, Math.max(1024, t.context)))
  const label = t.workloadKind === 'agentx' ? 'AgentX sessions' : 'Short prompts'
  return (
    <g>
      <text x={0} y={y + 15} style={{ fontSize: 13, fontWeight: 600, fill: 'var(--ink)' }}>{label}</text>
      <text x={0} y={y + 32} style={{ fontSize: 11.5, fill: 'var(--ink-3)' }}>{ctxLabel(t.context)} build · {t.parLabel}</text>
      <rect x={L} y={y} width={Math.max(4, x1 - L)} height={36} rx={10} fill={t.workloadKind === 'agentx' ? 'var(--violet-soft)' : 'var(--arc-soft)'} />
      <rect x={x1 - 3} y={y} width={3} height={36} rx={1.5} fill={t.workloadKind === 'agentx' ? 'var(--violet)' : 'var(--arc)'} />
      <text x={L + 14} y={y + 23} style={{ fontSize: 13, fontWeight: 600, fill: 'var(--ink)' }}>
        {c !== undefined ? `${num(val(b?.pts[c], 'tput'))} tok/s per GPU at ${c} users` : b ? 'measured' : 'not measured'}
        <tspan style={{ fontWeight: 450, fill: 'var(--ink-2)' }}>{c !== undefined ? `  ·  ${b?.title.toLowerCase()}` : ''}</tspan>
      </text>
    </g>
  )
}

function Releases({ t }: { t: Target }) {
  const rel = useApi<any>(t.runId ? URLS.stream(t.runId, 'releases', 50) : null, 60000)
  const all = (rel.data?.records ?? []).map((r: any) => r.rec)
  const recs = all.filter((x: any) => x?.kind === 'release_built')
  const deployed = (v: string) => all.some((x: any) => x?.version === v && ['deploy_ready', 'current', 'canary_started'].includes(x?.kind))
  if (!recs.length) return null
  return (
    <>
      {recs.filter((x: any) => x.version).map((x: any) => (
        <div key={x.version} className="card row gap-24" style={{ alignItems: 'center', padding: 22 }}>
          <span style={{ width: 44, height: 44, borderRadius: 12, background: 'var(--sunk)', display: 'grid', placeItems: 'center', flex: 'none' }}>
            <svg width="20" height="20" viewBox="0 0 20 20"><path d="M3 6l7-4 7 4v8l-7 4-7-4zM3 6l7 4 7-4M10 10v8" fill="none" stroke="var(--ink-2)" strokeWidth="1.5" strokeLinejoin="round" /></svg>
          </span>
          <div style={{ flex: 1 }}>
            <div className="row gap-8"><b className="mono">{x.version}</b><span className={`pill ${x.deployable ? 'arc' : 'rose'}`}>{x.deployable ? 'Ready to ship' : 'Not deployable'}</span><span className="pill">{deployed(x.version) ? 'Deployed' : 'Packaged'}</span></div>
            <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>{t.name} · {ctxLabel(t.context)} build · from {String(x.source ?? '').replace('integration gate ', '').replace('integration-r', 'merged round ')} · built {when(Date.parse(x.t))}</div>
          </div>
          <div style={{ textAlign: 'right' }}>
            <div className="label">Engine commit</div>
            <div className="mono" style={{ fontSize: 12.5 }}>{String(x.engine_commit).slice(0, 10)}</div>
          </div>
          <div style={{ textAlign: 'right' }}>
            <div className="label">Settings</div>
            <div style={{ fontSize: 12.5 }}>{num(x.measured_config?.max_batch)} running · {x.engine_settings?.draft_tokens ?? 0} draft tokens</div>
          </div>
        </div>
      ))}
    </>
  )
}

function Endpoints() {
  const models = useApi<any>('/api/app/models', 60000)
  const slugs: string[] = (models.data?.models ?? []).map((m: any) => m.slug).filter(Boolean).slice(0, 4)
  if (!slugs.length) return null
  return (
    <>
      {slugs.map((slug) => <ModelEndpoints key={slug} slug={slug} />)}
    </>
  )
}

function ModelEndpoints({ slug }: { slug: string }) {
  const dep = useApi<any>(`/api/app/models/${slug}/deployments`, 60000)
  const rows: any[] = dep.data?.endpoints ?? []
  if (!rows.length) return null
  return (
    <div className="card">
      <div className="row between">
        <h3>Serving endpoints · <span className="mono">{slug}</span></h3>
        <span className="pill">{rows.length} active</span>
      </div>
      <div className="stack gap-10" style={{ marginTop: 12 }}>
        {rows.map((ep: any, i: number) => (
          <div key={ep.id ?? i} className="row between wrap" style={{ padding: '8px 0', borderBottom: '1px solid var(--line)', fontSize: 13 }}>
            <div className="row gap-8">
              <span className="dot pulse" />
              <span className="mono" style={{ fontWeight: 600 }}>{ep.url ?? ep.name ?? ep.id}</span>
            </div>
            <span className="muted">{ep.status ?? 'ready'}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
