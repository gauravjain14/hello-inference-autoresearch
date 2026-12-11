import { useEffect, useMemo, useState } from 'react'
import { Info, Seg, Skeleton } from '../components/ui'
import { RegimeDiffCard } from '../components/RegimeDiffCard'
import { apiPost, reload, URLS, useApi } from '../lib/api'
import { PUBLIC } from '../lib/public'
import { when, num } from '../lib/format'
import { buildExps, buildsFor, ctxLabel, val, type Target } from '../lib/model'
import { plainSpec } from '../lib/vocab'
import { useTargets } from '../lib/useTarget'

export function Deploy() {
  const { targets, loading, error } = useTargets()
  const policyQ = useApi<any>(URLS.trafficPolicy, 60000)

  const [winMin, setWinMin] = useState(30)
  const [hyst, setHyst] = useState(3)
  const [shift, setShift] = useState(1.5)
  const [canary, setCanary] = useState(10)
  const [autoSwitch, setAutoSwitch] = useState(false)
  const [autoCompile, setAutoCompile] = useState(false)
  const [requireHuman, setRequireHuman] = useState(true)
  const [savingPolicy, setSavingPolicy] = useState(false)
  const [policyNote, setPolicyNote] = useState<{ tone: 'arc' | 'rose'; text: string } | null>(null)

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
      setPolicyNote({ tone: 'arc', text: 'Traffic-drift policy saved. It will attach automatically when a live serving gateway is deployed.' })
    } catch (err) {
      setPolicyNote({ tone: 'rose', text: `Save failed: ${(err as Error).message}` })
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
          <h1 style={{ marginTop: 8, maxWidth: 920 }}>Ship verified inference engines per traffic regime.</h1>
          <p className="lede" style={{ maxWidth: 780 }}>
            Deploy <b style={{ color: 'var(--ink)' }}>Stable</b> (last merged mainline) for guaranteed production SLA performance, or preview{' '}
            <b style={{ color: 'var(--ink)' }}>Nightly</b> (verified on H200, pending merge) for the newest autonomous speedups.
            No single binary compromises between short prompts and 131K–1M coding sessions.
          </p>
        </div>
        <a href={PUBLIC ? '#/request' : '#/optimize'} className="btn primary" style={{ height: 40, padding: '0 18px' }}>
          {PUBLIC ? 'Request a model →' : 'Optimize a new model →'}
        </a>
      </div>

      {/* 1. Production Deployment Matrix (replaces the old horizontal context bars) */}
      <div id="static-builds" style={{ marginTop: 40, scrollMarginTop: 90 }}>
        <div className="row between wrap" style={{ marginBottom: 16, gap: 12 }}>
          <div>
            <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Compiled Inference Engines</div>
            <h2 style={{ marginTop: 4, fontSize: 22 }}>Ready-to-serve builds by model &amp; traffic regime</h2>
          </div>
          <span className="faint" style={{ fontSize: 13 }}>Every metric below is read live from verified H200 ledgers</span>
        </div>
        <div className="stack gap-24">
          {loading && <Skeleton h={220} />}
          {error && !targets.length && (
            <div className="callout rose">Could not load compiled targets ({error}) — retrying automatically.</div>
          )}
          {families.map((ts) => <FamilyDeployCard key={ts[0].id} ts={ts} />)}
        </div>
      </div>

      {/* 2. Interactive Traffic-Drift Switching Policy (operator-only: hidden on the public site) */}
      {!PUBLIC && (
      <div className="card" style={{ marginTop: 48 }}>
        <div className="row between wrap" style={{ gap: 16 }}>
          <div>
            <div className="row gap-8 wrap" style={{ marginBottom: 4 }}>
              <span className="eyebrow">Traffic-regime governor</span>
              <span className="pill outline" style={{ height: 20, fontSize: 11, padding: '0 8px' }}>
                Policy config · binds on gateway deploy
              </span>
              <span className={`pill ${requireHuman ? 'arc' : 'amber'}`} style={{ height: 20, fontSize: 11, padding: '0 8px' }}>
                {requireHuman ? 'Human sign-off required' : autoSwitch ? 'Auto-cutover on drift' : 'Manual cutover'}
              </span>
            </div>
            <h2 style={{ fontSize: 21, marginTop: 4 }}>Traffic drift thresholds &amp; cutover guardrails</h2>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
              Triggers only after <b style={{ color: 'var(--ink)' }}>{winMin * hyst} min</b> ({hyst} × {winMin}-min windows) of ≥{shift}× prompt/output length shift, capped at {canary}% canary traffic.{' '}
              {requireHuman
                ? 'Cutover proposals wait for operator approval before switching production traffic.'
                : autoSwitch
                  ? 'Matching compiled engines can cut over automatically once a live gateway endpoint is attached.'
                  : 'Drift alerts notify operators without switching builds automatically.'}
            </p>
          </div>
          <button className="btn primary" disabled={savingPolicy} onClick={savePolicy}>
            {savingPolicy ? 'Saving…' : 'Save policy'}
          </button>
        </div>

        <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 14, marginTop: 20 }}>
          <NumField label="Drift check interval (min)" value={winMin} min={5} max={1440} step={5} onChange={setWinMin} help="Duration of each live traffic observation window." />
          <NumField label="Consecutive windows" value={hyst} min={1} max={12} step={1} onChange={setHyst} help="Consecutive shifted windows required before declaring drift." />
          <NumField label="Shape-shift ratio (×)" value={shift} min={1.1} max={5} step={0.1} onChange={setShift} help="Median/p90 prompt or output length change factor." />
          <NumField label="Canary max traffic (%)" value={canary} min={1} max={50} step={1} onChange={setCanary} help="Maximum share of live traffic sent to a canary before full cutover." />
        </div>

        <div className="row wrap gap-24" style={{ marginTop: 18, paddingTop: 16, borderTop: '1px solid var(--line)' }}>
          <CheckToggle checked={autoSwitch} onChange={setAutoSwitch} label="Stage matching compiled engine on drift" />
          <CheckToggle checked={autoCompile} onChange={setAutoCompile} label="Queue new optimization climb if no build matches" />
          <CheckToggle checked={requireHuman} onChange={setRequireHuman} label="Require human sign-off before production cutover" />
        </div>
        {policyNote && <div className={`callout ${policyNote.tone}`} style={{ marginTop: 14, padding: '10px 14px' }}>{policyNote.text}</div>}
      </div>

      )}

      {/* 3. Verified Build Branches, Packaged Releases & Gateway Endpoints */}
      <h2 style={{ marginTop: 48 }}>Release artifacts &amp; serving endpoints</h2>
      <p className="muted" style={{ marginTop: 6, maxWidth: 740 }}>
        Verified git build branches, ledger release snapshots, and live gateway endpoints.
      </p>
      <div className="stack gap-12" style={{ marginTop: 18 }}>
        {targets.length > 0 && (
          <div className="card" style={{ padding: 20 }}>
            <div className="row between wrap" style={{ marginBottom: 12, gap: 8 }}>
              <h3 style={{ fontSize: 16 }}>Verified inference engine branches</h3>
              <span className="faint" style={{ fontSize: 12 }}>Pinned per model, topology &amp; context regime</span>
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table className="tbl" style={{ fontSize: 12.5 }}>
                <thead>
                  <tr>
                    <th style={{ textAlign: 'left' }}>Build</th>
                    <th style={{ textAlign: 'left' }}>Hardware</th>
                    <th style={{ textAlign: 'left' }}>Regime</th>
                    <th style={{ textAlign: 'left' }}>Stable branch</th>
                    <th style={{ textAlign: 'left' }}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {targets.map((t) => (
                    <tr key={t.id}>
                      <td style={{ textAlign: 'left', fontWeight: 600 }}>{t.name}</td>
                      <td style={{ textAlign: 'left' }}>{t.gpus}× {t.gpu} · {t.parLabel}</td>
                      <td style={{ textAlign: 'left' }}>{ctxLabel(t.context)} · {t.workloadKind === 'agentx' ? 'Multi-turn coding' : 'Fixed prompts'}</td>
                      <td style={{ textAlign: 'left' }} className="mono">{t.gitBranch ?? 'main'}</td>
                      <td style={{ textAlign: 'left' }}>
                        <span className={`pill ${t.releaseStatus === 'ready' ? 'arc' : 'amber'}`} style={{ height: 20, fontSize: 11, padding: '0 8px' }}>
                          {t.releaseStatus === 'ready' ? 'Release ready' : 'Ongoing'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
        {targets.filter((t) => t.runId).map((t) => <Releases key={t.id} t={t} />)}
        <Endpoints />
      </div>
    </main>
  )
}

function FamilyDeployCard({ ts }: { ts: Target[] }) {
  const switchSpec = ts.flatMap((t) => t.specs).find((s) => /Independent (static build|inference engine)/i.test(s))
  return (
    <div className="card" style={{ padding: 26 }}>
      <div className="row between wrap" style={{ gap: 12, paddingBottom: 16, borderBottom: '1px solid var(--line)' }}>
        <div>
          <div className="faint" style={{ fontSize: 12.5 }}>{ts[0].org}</div>
          <div className="row gap-10 wrap" style={{ marginTop: 2 }}>
            <h3 style={{ fontSize: 22, letterSpacing: '-0.02em' }}>{ts[0].name}</h3>
            <span className="chip"><b>{ts[0].gpus}× {ts[0].gpu}</b></span>
            <span className="chip">{ts[0].precision}</span>
            <span className="chip">{ts[0].parLabel}</span>
          </div>
        </div>
        <span className="pill outline">
          {ts.length} {ts.length === 1 ? 'compiled engine' : 'independent regime builds'}
        </span>
      </div>

      <div className="grid opt-grid" style={{ gridTemplateColumns: ts.length > 1 ? 'repeat(2, minmax(0, 1fr))' : '1fr', gap: 16, marginTop: 18 }}>
        {ts.map((t) => <TargetDeployTile key={t.id} t={t} />)}
      </div>

      {ts.length > 1 && ts[0].model.includes('Qwen4') ? (
        <RegimeDiffCard compact />
      ) : switchSpec ? (
        <div className="callout arc" style={{ marginTop: 16, padding: '11px 14px', fontSize: 13 }}>
          <div><b>Automatic regime switching:</b> {plainSpec(switchSpec).plain}</div>
        </div>
      ) : null}
    </div>
  )
}

function TargetDeployTile({ t }: { t: Target }) {
  const pts = useApi<any>(t.runId ? URLS.stream(t.runId, 'points') : null, 60000)
  const gates = useApi<any>(t.runId ? URLS.stream(t.runId, 'gate') : null, 60000)
  const exps = useMemo(() => (t.runId && pts.data ? buildExps(t.runId, pts.data, gates.data) : undefined), [t.runId, pts.data, gates.data])
  const builds = useMemo(() => buildsFor(t, exps), [t, exps])
  const stable = builds.find((b) => b.kind === 'engine') ?? builds[0]
  const nightly = builds.find((b) => b.kind === 'best')

  const [channel, setChannel] = useState<'stable' | 'nightly'>('stable')
  const [deployMode, setDeployMode] = useState<'cli' | 'modal' | 'git' | 'openai'>(t.runId ? 'cli' : 'git')
  const [copied, setCopied] = useState(false)

  const activeChan = channel === 'nightly' && nightly ? 'nightly' : 'stable'
  const activeBuild = activeChan === 'nightly' && nightly ? nightly : stable
  const branch = activeChan === 'nightly' && t.gitNightlyBranch ? t.gitNightlyBranch : (t.gitBranch ?? 'main')

  // Pick the highest concurrency measured for Stable and Nightly independently (never hide c=16!)
  const pickTop = (b?: typeof stable) => {
    if (!b) return undefined
    const cs = Object.keys(b.pts).map(Number).filter((c) => val(b.pts[c], 'tput') !== undefined).sort((a, b2) => b2 - a)
    return cs[0]
  }
  const sTop = pickTop(stable)
  const nTop = pickTop(nightly)
  const sTp = sTop !== undefined ? val(stable?.pts[sTop], 'tput') : undefined
  const sP90 = sTop !== undefined ? val(stable?.pts[sTop], 'p90i') : undefined
  const sRef = sTop !== undefined ? val(t.vllm[sTop], 'tput') : undefined
  const nTp = nTop !== undefined ? val(nightly?.pts[nTop], 'tput') : undefined
  const nP90 = nTop !== undefined ? val(nightly?.pts[nTop], 'p90i') : undefined
  const nRef = nTop !== undefined ? val(t.vllm[nTop], 'tput') : undefined

  const serveCmd = useMemo(() => {
    const rid = t.runId
    const gpuSpec = `${t.gpu}:${t.gpus}`
    if (deployMode === 'modal') {
      return rid
        ? `# Build & deploy the gated release behind Modal auth (${gpuSpec}):\npython -m arc.release list ${rid}\nARC_RELEASE_FILE=runs/${rid}/releases/<release-id>/release.json \\\n  ARC_RESIN_SRC=. ARC_JOB_GPU=${gpuSpec} \\\n  modal deploy -m infra.launcher.serve_app`
        : `# Checkout verified engine branch and deploy on ${gpuSpec}:\ngit checkout ${branch}\nARC_RELEASE_FILE=<release.json> ARC_RESIN_SRC=. ARC_JOB_GPU=${gpuSpec} \\\n  modal deploy -m infra.launcher.serve_app`
    }
    if (deployMode === 'git') {
      return `git checkout ${branch}\n# Verified target policy (${t.gpus}× ${t.gpu} · ${ctxLabel(t.context)}):\ncat targets/${t.id}/target.json`
    }
    if (deployMode === 'openai') {
      return `curl "$ARC_ENDPOINT_URL/v1/chat/completions" \\\n  -H "Authorization: Bearer $ARC_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${t.model}","messages":[{"role":"user","content":"Refactor this CUDA kernel."}],"max_tokens":512}'`
    }
    return rid
      ? `# Inspect or deploy the verified release artifact for this run:\npython -m arc.release list ${rid}\npython -m arc.release deploy ${rid}`
      : `# Checkout verified engine branch (${branch}):\ngit checkout ${branch}\npython -m infra.launcher.launch smoke`
  }, [deployMode, branch, t.model, t.id, t.runId, t.gpu, t.gpus, t.context])

  const copyCmd = () => {
    navigator.clipboard?.writeText(serveCmd).catch(() => {})
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="card inset" style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Header */}
      <div className="row between wrap" style={{ gap: 8 }}>
        <div className="row gap-8 wrap">
          <span className={`pill ${t.releaseStatus === 'ready' ? 'arc' : 'amber'}`} style={{ height: 22, fontSize: 11.5 }}>
            {t.releaseStatus === 'ready' ? 'Release ready' : 'Ongoing'}
          </span>
          <span style={{ fontWeight: 620, fontSize: 15 }}>
            {ctxLabel(t.context)} · {t.workloadKind === 'agentx' ? 'AgentX Multi-Turn' : 'Fixed Short Prompts'}
          </span>
        </div>
        <a href={`#/m/${encodeURIComponent(t.key)}`} className="faint" style={{ fontSize: 12.5, fontWeight: 560, color: 'var(--arc-ink)' }}>
          Profiler &amp; trace →
        </a>
      </div>

      {/* Stable vs Nightly Verified Metrics Side-by-Side */}
      <div className="grid" style={{ gridTemplateColumns: nightly ? '1fr 1fr' : '1fr', gap: 10 }}>
        <button
          type="button"
          onClick={() => setChannel('stable')}
          className="card clickable"
          style={{
            padding: '13px 14px', textAlign: 'left',
            borderColor: activeChan === 'stable' ? 'var(--arc)' : 'var(--line)',
            boxShadow: activeChan === 'stable' ? '0 0 0 1px var(--arc)' : 'none',
          }}
        >
          <div className="row between" style={{ gap: 6 }}>
            <span className="eyebrow" style={{ color: 'var(--ink)' }}>{t.releaseStatus === 'ready' ? 'Stable · Merged' : 'Ongoing · Merged'}</span>
            {sTp !== undefined && sRef !== undefined && sRef > 0 && (
              <span className={`delta ${sTp >= sRef ? 'up' : 'flat'}`} style={{ fontSize: 11 }}>
                {(sTp / sRef).toFixed(2)}× vLLM
              </span>
            )}
          </div>
          <div className="tnum" style={{ fontSize: 22, fontWeight: 620, marginTop: 6 }}>
            {sTp !== undefined ? num(sTp) : '—'}
            <span className="faint" style={{ fontSize: 11.5, fontWeight: 450, marginLeft: 4 }}>tok/s/GPU</span>
          </div>
          <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
            {sTop !== undefined ? `c=${sTop}` : '—'}
            {sP90 !== undefined ? ` · ${num(sP90, 0)} tok/s p90` : ''}
            {stable?.gsm8k ? ` · ${stable.gsm8k.toFixed(1)}% GSM8K` : ''}
          </div>
        </button>

        {nightly && (
          <button
            type="button"
            onClick={() => setChannel('nightly')}
            className="card clickable"
            style={{
              padding: '13px 14px', textAlign: 'left',
              borderColor: activeChan === 'nightly' ? 'var(--violet)' : 'var(--line)',
              boxShadow: activeChan === 'nightly' ? '0 0 0 1px var(--violet)' : 'none',
            }}
          >
            <div className="row between" style={{ gap: 6 }}>
              <span className="eyebrow" style={{ color: 'var(--violet)' }}>Nightly · Preview</span>
              {nTp !== undefined && nRef !== undefined && nRef > 0 ? (
                <span className="delta up" style={{ fontSize: 11 }}>{(nTp / nRef).toFixed(2)}× vLLM</span>
              ) : nTp !== undefined && sTp !== undefined && sTp > 0 && nTop === sTop ? (
                <span className="delta up" style={{ fontSize: 11 }}>+{(((nTp - sTp) / sTp) * 100).toFixed(0)}%</span>
              ) : (
                <span className="pill violet" style={{ height: 18, fontSize: 10.5, padding: '0 6px' }}>Verified</span>
              )}
            </div>
            <div className="tnum" style={{ fontSize: 22, fontWeight: 620, marginTop: 6 }}>
              {nTp !== undefined ? num(nTp) : '—'}
              <span className="faint" style={{ fontSize: 11.5, fontWeight: 450, marginLeft: 4 }}>tok/s/GPU</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              {nTop !== undefined ? `c=${nTop}` : '—'}
              {nP90 !== undefined ? ` · ${num(nP90, 0)} tok/s p90` : ''}
              {nightly?.gsm8k ? ` · ${nightly.gsm8k.toFixed(1)}% GSM8K` : ''}
            </div>
          </button>
        )}
      </div>

      {/* Clean 1-Click Deploy Snippet */}
      <div>
        <div className="row between wrap" style={{ gap: 8, marginBottom: 8 }}>
          <Seg
            size="sm"
            value={deployMode}
            onChange={setDeployMode}
            options={[
              { value: 'cli', label: 'Release CLI' },
              { value: 'modal', label: 'Modal' },
              { value: 'git', label: 'Git branch' },
              { value: 'openai', label: 'OpenAI API' },
            ]}
          />
          <button type="button" className="btn" onClick={copyCmd} style={{ height: 28, fontSize: 12, padding: '0 11px' }}>
            {copied ? '✓ Copied' : `Copy ${activeChan === 'nightly' ? 'Nightly' : 'Stable'}`}
          </button>
        </div>
        <div className="code" style={{ fontSize: 11.5, padding: '10px 12px', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{serveCmd}</div>
        <div className="faint mono" style={{ fontSize: 11, marginTop: 6, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={branch}>
          branch: {branch}{activeBuild?.label ? ` · ${activeBuild.label}` : ''}
        </div>
      </div>
    </div>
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

function Releases({ t }: { t: Target }) {
  const rel = useApi<any>(t.runId ? URLS.stream(t.runId, 'releases', 50) : null, 60000)
  const all = (rel.data?.records ?? []).map((r: any) => r.rec)
  const recs = all.filter((x: any) => x?.kind === 'release_built')
  const deployed = (v: string) => all.some((x: any) => x?.version === v && ['deploy_ready', 'current', 'canary_started'].includes(x?.kind))
  if (!recs.length) return null
  return (
    <>
      {recs.filter((x: any) => x.version).map((x: any) => (
        <div key={x.version} className="card row wrap gap-16" style={{ alignItems: 'center', padding: 22 }}>
          <span style={{ width: 44, height: 44, borderRadius: 12, background: 'var(--sunk)', display: 'grid', placeItems: 'center', flex: 'none' }}>
            <svg width="20" height="20" viewBox="0 0 20 20"><path d="M3 6l7-4 7 4v8l-7 4-7-4zM3 6l7 4 7-4M10 10v8" fill="none" stroke="var(--ink-2)" strokeWidth="1.5" strokeLinejoin="round" /></svg>
          </span>
          <div style={{ flex: 1, minWidth: 200 }}>
            <div className="row gap-8 wrap">
              <b className="mono">{x.version}</b>
              <span className={`pill ${x.deployable ? 'arc' : 'rose'}`}>{x.deployable ? 'Ready to ship' : 'Not deployable'}</span>
              <span className="pill">{deployed(x.version) ? 'Deployed' : 'Archived snapshot'}</span>
            </div>
            <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>{t.name} · {ctxLabel(t.context)} build · from {String(x.source ?? '').replace('integration gate ', '').replace('integration-r', 'merged round ')} · built {when(Date.parse(x.t))}</div>
          </div>
          <div className="hero-meta" style={{ textAlign: 'right' }}>
            <div className="label">Engine commit</div>
            <div className="mono" style={{ fontSize: 12.5 }}>{String(x.engine_commit).slice(0, 10)}</div>
          </div>
          <div className="hero-meta" style={{ textAlign: 'right' }}>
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
  const versions: any[] = dep.data?.versions ?? []
  const rows = versions.filter((v: any) => v?.url || v?.state === 'serving' || v?.state === 'current')
  if (!rows.length) return null
  return (
    <div className="card">
      <div className="row between">
        <h3>Serving endpoints · <span className="mono">{slug}</span></h3>
        <span className="pill arc">{rows.length} live</span>
      </div>
      <div className="stack gap-10" style={{ marginTop: 12 }}>
        {rows.map((ep: any, i: number) => (
          <div key={ep.version ?? i} className="row between wrap" style={{ padding: '8px 0', borderBottom: '1px solid var(--line)', fontSize: 13 }}>
            <div className="row gap-8">
              <span className="dot pulse" />
              <span className="mono" style={{ fontWeight: 600 }}>{ep.url ?? ep.version}</span>
            </div>
            <span className="muted">{ep.state ?? 'serving'}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
