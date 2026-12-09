import { useMemo, useState } from 'react'
import { Info, Seg } from '../components/ui'
import { apiPost, reload, URLS, useApi } from '../lib/api'
import { num } from '../lib/format'
import { ctxLabel } from '../lib/model'

interface Preset {
  id: string
  label: string
  sub: string
  model: string
  gpu: string
  count: number
  workloadKind: 'agentx' | 'fixed'
  maxCtx: number
  isl: number
  osl: number
  conc: number[]
  budget: number
}

const PRESETS: Preset[] = [
  {
    id: 'qwen4-131k',
    label: 'Qwen4-35B-A3B · 131K',
    sub: '1× H200 · AgentX coding',
    model: 'Qwen/Qwen4-35B-A3B-FP8',
    gpu: 'H200',
    count: 1,
    workloadKind: 'agentx',
    maxCtx: 131072,
    isl: 2048,
    osl: 256,
    conc: [1, 8, 16],
    budget: 150,
  },
  {
    id: 'qwen4-fixed',
    label: 'Qwen4-35B-A3B · Short',
    sub: '1× H200 · 2K→256 fixed',
    model: 'Qwen/Qwen4-35B-A3B-FP8',
    gpu: 'H200',
    count: 1,
    workloadKind: 'fixed',
    maxCtx: 32768,
    isl: 2048,
    osl: 256,
    conc: [1, 8, 16, 32],
    budget: 100,
  },
  {
    id: 'deepseek-1m',
    label: 'DeepSeek-V4.1-Flash · 1M',
    sub: '4× H200 · AgentX 1M',
    model: 'deepseek-ai/DeepSeek-V4.1-Flash',
    gpu: 'H200',
    count: 4,
    workloadKind: 'agentx',
    maxCtx: 1048576,
    isl: 4096,
    osl: 512,
    conc: [1, 8, 16],
    budget: 250,
  },
  {
    id: 'kimi-k31',
    label: 'Kimi-K3.1-Pro · MoE',
    sub: '16× H200 · 1.56 TB weights',
    model: 'moonshotai/Kimi-K3.1-Pro',
    gpu: 'H200',
    count: 16,
    workloadKind: 'agentx',
    maxCtx: 131072,
    isl: 2048,
    osl: 256,
    conc: [1, 8, 16],
    budget: 400,
  },
]

const ALL_CONCS = [1, 4, 8, 16, 32, 64]
const CTX_CHIPS = [32768, 131072, 262144, 1048576]

export function Optimize() {
  const hwQ = useApi<any>(URLS.hardware, 15000)
  const gpuList: any[] = hwQ.data?.gpus ?? [
    { type: 'H200', mem_gb: 141, hbm_tbs: 4.8, usd_per_h: 4.99, cc: '9.0' },
    { type: 'B200', mem_gb: 180, hbm_tbs: 8.0, usd_per_h: 7.49, cc: '10.0' },
    { type: 'H100', mem_gb: 80, hbm_tbs: 3.35, usd_per_h: 4.29, cc: '9.0' },
    { type: 'A100-80GB', mem_gb: 80, hbm_tbs: 2.0, usd_per_h: 2.5, cc: '8.0' },
  ]

  const [model, setModel] = useState('Qwen/Qwen4-35B-A3B-FP8')
  const [revision, setRevision] = useState('')
  const [gpu, setGpu] = useState('H200')
  const [count, setCount] = useState(1)
  const [workloadKind, setWorkloadKind] = useState<'agentx' | 'fixed'>('agentx')
  const [agentxMode, setAgentxMode] = useState<'fast' | 'official'>('fast')
  const [isl, setIsl] = useState(2048)
  const [osl, setOsl] = useState(256)
  const [maxCtx, setMaxCtx] = useState(131072)
  const [concs, setConcs] = useState<number[]>([1, 8, 16])
  const [budget, setBudget] = useState(150)
  const [timelineH, setTimelineH] = useState(12)
  const [goalKind, setGoalKind] = useState<'pareto' | 'throughput' | 'ttft'>('pareto')
  const [maxConcurrent, setMaxConcurrent] = useState(3)
  const [accTol, setAccTol] = useState(1.0)
  const [allowLossy, setAllowLossy] = useState(false)
  const [hfSecret, setHfSecret] = useState('')
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [preview, setPreview] = useState<any>(null)
  const [checkedKey, setCheckedKey] = useState<string>('')
  const [busy, setBusy] = useState<'check' | 'launch' | null>(null)
  const [errMsg, setErrMsg] = useState<string | null>(null)
  const [launchOk, setLaunchOk] = useState<{ id: string } | null>(null)

  const specPayload = useMemo(() => {
    const sortedConc = [...new Set(concs.filter((c) => c >= 1))].sort((a, b) => a - b)
    return {
      model: model.trim(),
      revision: revision.trim() || null,
      hardware: { gpu, count: Math.max(1, Math.round(count || 1)) },
      budget_usd: Math.max(5, Number(budget || 5)),
      timeline_h: Math.max(0.5, Number(timelineH || 4)),
      workload: workloadKind === 'fixed'
        ? { kind: 'fixed', isl: Math.max(1, Math.round(isl || 1)), osl: Math.max(1, Math.round(osl || 1)), conc: sortedConc.length ? sortedConc : [1, 8, 16], duration_s: 300 }
        : { kind: 'agentx', mode: agentxMode, conc: sortedConc.length ? sortedConc : [1, 8, 16], duration_s: agentxMode === 'official' ? 3600 : 300, max_context: Math.max(1024, Math.round(maxCtx || 131072)) },
      goal: goalKind === 'throughput'
        ? { kind: 'throughput', factor: 2.0, stop_at_target: false }
        : goalKind === 'ttft'
          ? { kind: 'ttft', factor: 2.0, stop_at_target: false }
          : { kind: 'pareto', factor: 2.0, stop_at_target: false },
      fidelity: { metric: 'kl_k3', threshold: 1e-5, accuracy_eval: 'gsm8k', accuracy_tol: Math.max(0.001, accTol / 100), lossy: allowLossy },
      lanes: { agents: 'auto', max_concurrent: Math.max(1, Math.min(4, maxConcurrent)), quant: allowLossy },
      weights: { hf_token_secret: hfSecret.trim() || null, path: null },
    }
  }, [model, revision, gpu, count, budget, timelineH, workloadKind, agentxMode, isl, osl, maxCtx, concs, goalKind, accTol, allowLossy, maxConcurrent, hfSecret])

  const specKey = JSON.stringify(specPayload)
  const isFresh = !!preview && checkedKey === specKey
  const feas = preview?.feasibility
  const fits = Boolean(feas?.fits ?? feas?.ok)
  const selGpu = gpuList.find((g) => g.type === gpu) ?? gpuList[0]
  const notLaunchable = selGpu?.launchable === false || (feas?.checks ?? []).some((c: any) => c.id === 'backend' && c.status !== 'pass')
  const overCap = Boolean(preview?.refusal) || notLaunchable || (hwQ.data?.cap && count > hwQ.data.cap)
  const canLaunch = isFresh && fits && !overCap

  const estUsdPerH = (selGpu?.usd_per_h ?? 4.99) * Math.max(1, count)
  const estHours = estUsdPerH > 0 ? budget / estUsdPerH : 0

  const applyPreset = (p: Preset) => {
    setModel(p.model)
    setGpu(p.gpu)
    setCount(p.count)
    setWorkloadKind(p.workloadKind)
    setMaxCtx(p.maxCtx)
    setIsl(p.isl)
    setOsl(p.osl)
    setConcs(p.conc)
    setBudget(p.budget)
    setErrMsg(null)
    setLaunchOk(null)
  }

  const toggleConc = (c: number) => {
    setConcs((prev) => {
      if (prev.includes(c)) return prev.length > 1 ? prev.filter((x) => x !== c) : prev
      return [...prev, c].sort((a, b) => a - b)
    })
  }

  const clientValidate = (): string | null => {
    const m = model.trim()
    if (!m) return 'Enter a HuggingFace model ID (e.g. Qwen/Qwen4-35B-A3B-FP8).'
    if (!m.includes('/') || /\s/.test(m)) return `Invalid model ID "${m}": expected HuggingFace format "org/model-name" with no spaces.`
    if (!Number.isFinite(count) || count < 1 || count > 64) return 'GPU count must be between 1 and 64.'
    if (!Number.isFinite(budget) || budget < 5) return 'GPU budget must be at least $5.'
    if (workloadKind === 'fixed' && (isl < 1 || osl < 1)) return 'ISL and OSL must be positive token counts.'
    if (workloadKind === 'agentx' && maxCtx < 1024) return 'Max context must be at least 1,024 tokens.'
    return null
  }

  const runPreflight = async (overrideSpec?: any, overrideKey?: string) => {
    const payload = overrideSpec ?? specPayload
    const key = overrideKey ?? specKey
    const bad = overrideSpec ? null : clientValidate()
    if (bad) {
      setErrMsg(bad)
      return null
    }
    setBusy('check')
    setErrMsg(null)
    setLaunchOk(null)
    try {
      const res = await apiPost(URLS.preview, payload)
      setPreview(res)
      setCheckedKey(key)
      return res
    } catch (err: any) {
      // Fall back to /feasibility if /v1/preview rejects with structured detail
      try {
        const fres = await apiPost(URLS.feasibility, payload)
        const wrapped = { feasibility: fres, would_refuse: !fres.fits, refusal: null }
        setPreview(wrapped)
        setCheckedKey(key)
        return wrapped
      } catch (err2: any) {
        setErrMsg(`Preflight failed: ${err2?.message || err?.message}`)
        return null
      }
    } finally {
      setBusy(null)
    }
  }

  const applyRecommendedLayout = async (lay: any) => {
    setGpu(lay.gpu)
    setCount(lay.count)
    const next = { ...specPayload, hardware: { gpu: lay.gpu, count: lay.count } }
    await runPreflight(next, JSON.stringify(next))
  }

  const launch = async () => {
    const bad = clientValidate()
    if (bad) {
      setErrMsg(bad)
      return
    }
    setErrMsg(null)
    setLaunchOk(null)

    // Mandatory preflight gatekeeper: never launch an unverified or impossible config!
    let pre = isFresh ? preview : null
    if (!pre) {
      pre = await runPreflight()
      if (!pre) return
    }
    const preFeas = pre?.feasibility
    const preFits = Boolean(preFeas?.fits ?? preFeas?.ok)
    if (!preFits || pre?.would_refuse || pre?.refusal) {
      const cleanVerdict = String(preFeas?.verdict || 'Config does not fit selected hardware.')
        .replace(/\s*The deployment planner \(POST \/v1\/plan\) shows the layouts that fit\.?/i, ' Pick one of the recommended topologies below or adjust GPU count.')
      setErrMsg(pre?.refusal ? String(pre.refusal) : cleanVerdict)
      return
    }

    setBusy('launch')
    try {
      const res = await apiPost(URLS.launchRun, specPayload)
      const rid = res.id ?? res.run_id
      await reload(URLS.runs)
      setLaunchOk({ id: rid })
      if (rid) {
        window.location.hash = `#/r/${encodeURIComponent(rid)}?just_launched=1`
      }
    } catch (err: any) {
      if (err?.detail?.feasibility) {
        setPreview({ feasibility: err.detail.feasibility, would_refuse: true, refusal: null })
        setCheckedKey(specKey)
      }
      setErrMsg(`Launch blocked: ${err?.message || 'Server refused configuration'}`)
    } finally {
      setBusy(null)
    }
  }

  const checks: any[] = feas?.checks ?? []
  const layouts: any[] = feas?.recommended_layouts ?? []
  const milestones: any[] = preview?.milestones ?? []

  return (
    <main className="page fadein">
      <div className="row between wrap" style={{ gap: 20, alignItems: 'flex-end' }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Optimize a Model</div>
          <h1 style={{ marginTop: 8, maxWidth: 880 }}>Verify hardware fit, then launch an autonomous climb.</h1>
          <p className="lede" style={{ maxWidth: 760 }}>
            Every configuration is verified live against HuggingFace weights, per-GPU HBM capacity, KV cache headroom, and cluster GPU availability
            before a single GPU dollar is spent. Once verified, Arc spawns autonomous kernel &amp; runtime agents and tracks the climb live under <a href="#/" style={{ color: 'var(--arc-ink)', fontWeight: 600 }}>Models</a>.
          </p>
        </div>
        {hwQ.data && (
          <div className="card inset" style={{ padding: '12px 16px', minWidth: 210 }}>
            <div className="label">Active GPU Pool</div>
            <div className="row gap-8" style={{ marginTop: 4 }}>
              <span className={`dot ${(hwQ.data.in_use ?? 0) > 0 ? 'pulse' : 'idle'}`} />
              <span className="tnum" style={{ fontSize: 18, fontWeight: 620 }}>
                {hwQ.data.in_use ?? 0} / {hwQ.data.cap ?? '—'} GPUs leased
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Quick-start presets */}
      <div style={{ marginTop: 28 }}>
        <div className="label" style={{ marginBottom: 8 }}>Quick-start presets (or enter any HuggingFace repo below)</div>
        <div className="row wrap gap-8">
          {PRESETS.map((p) => {
            const on = model.trim() === p.model && gpu === p.gpu && count === p.count && workloadKind === p.workloadKind
            return (
              <button key={p.id} type="button" className={`preset-chip ${on ? 'on' : ''}`} onClick={() => applyPreset(p)}>
                <div style={{ fontWeight: 600, color: 'var(--ink)' }}>{p.label}</div>
                <div className="faint" style={{ fontSize: 11.5 }}>{p.sub}</div>
              </button>
            )
          })}
        </div>
      </div>

      {/* Main 2-column Studio */}
      <div className="grid opt-grid" style={{ gridTemplateColumns: 'minmax(0, 1.25fr) minmax(360px, 0.95fr)', gap: 22, marginTop: 22, alignItems: 'start' }}>
        {/* Left: Configuration Form */}
        <div className="stack gap-16">
          {/* 1. Model & Hardware */}
          <div className="card">
            <div className="eyebrow">01 · Model &amp; Silicon</div>
            <div className="grid" style={{ gridTemplateColumns: '1fr', gap: 14, marginTop: 14 }}>
              <div>
                <div className="label row gap-6" style={{ marginBottom: 6 }}>
                  HuggingFace Model ID
                  <Info text="Any public or gated HuggingFace Transformers/Safetensors checkpoint in org/model-name format. Arc reads config.json and safetensors metadata live during preflight." />
                </div>
                <input
                  className="field mono"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="e.g. Qwen/Qwen4-35B-A3B-FP8 or moonshotai/Kimi-K3.1-Pro"
                />
              </div>

              <div className="grid" style={{ gridTemplateColumns: '1.4fr 0.8fr 0.9fr', gap: 12 }}>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>GPU Architecture</div>
                  <select className="select" value={gpu} onChange={(e) => setGpu(e.target.value)} style={{ width: '100%', height: 40 }}>
                    {gpuList.map((g) => (
                      <option key={g.type} value={g.type}>
                        {g.type} · {g.mem_gb} GB HBM · ${g.usd_per_h}/h{g.launchable === false ? ' (plan only)' : ''}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>GPU Count</div>
                  <input
                    className="field tnum"
                    type="number"
                    min={1}
                    max={64}
                    value={count}
                    onChange={(e) => setCount(Math.max(1, Number(e.target.value) || 1))}
                    style={{ fontWeight: 600 }}
                  />
                </div>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>GPU Budget ($)</div>
                  <input
                    className="field tnum"
                    type="number"
                    min={5}
                    max={10000}
                    step={25}
                    value={budget}
                    onChange={(e) => setBudget(Math.max(5, Number(e.target.value) || 5))}
                    style={{ fontWeight: 600 }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* 2. Workload & Traffic Shape */}
          <div className="card">
            <div className="row between wrap" style={{ gap: 12 }}>
              <div>
                <div className="eyebrow">02 · Traffic Regime &amp; Load Curve</div>
                <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                  Arc compiles an independent inference engine specifically for this traffic shape.
                </div>
              </div>
              <Seg
                size="sm"
                value={workloadKind}
                onChange={setWorkloadKind}
                options={[
                  { value: 'agentx', label: 'AgentX multi-turn' },
                  { value: 'fixed', label: 'Fixed prompts' },
                ]}
              />
            </div>

            {workloadKind === 'agentx' ? (
              <div className="grid" style={{ gridTemplateColumns: '1.3fr 1fr', gap: 14, marginTop: 16 }}>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>Max context length (tokens)</div>
                  <input
                    className="field tnum"
                    type="number"
                    min={1024}
                    max={2097152}
                    step={4096}
                    value={maxCtx}
                    onChange={(e) => setMaxCtx(Math.max(1024, Number(e.target.value) || 1024))}
                  />
                  <div className="row gap-6 wrap" style={{ marginTop: 8 }}>
                    {CTX_CHIPS.map((v) => (
                      <button
                        key={v}
                        type="button"
                        className="chip"
                        style={{
                          cursor: 'pointer',
                          border: maxCtx === v ? '1px solid var(--arc)' : '1px solid transparent',
                          color: maxCtx === v ? 'var(--arc-ink)' : undefined,
                          background: maxCtx === v ? 'var(--arc-soft)' : undefined,
                        }}
                        onClick={() => setMaxCtx(v)}
                      >
                        {ctxLabel(v)}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>Benchmark duration mode</div>
                  <Seg
                    size="sm"
                    value={agentxMode}
                    onChange={setAgentxMode}
                    options={[
                      { value: 'fast', label: 'Fast (5 min / load)' },
                      { value: 'official', label: 'Official (1 hr / load)' },
                    ]}
                  />
                  <div className="faint" style={{ fontSize: 12, marginTop: 8 }}>
                    {agentxMode === 'fast'
                      ? 'Fast mode runs ~28 min per gate — ideal for rapid autonomous climbing.'
                      : 'Official mode runs full 3,600 s steady-state sweeps per concurrency.'}
                  </div>
                </div>
              </div>
            ) : (
              <div className="grid" style={{ gridTemplateColumns: '1fr 1fr', gap: 14, marginTop: 16 }}>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>Input sequence length (ISL tokens)</div>
                  <input className="field tnum" type="number" min={16} max={1048576} value={isl} onChange={(e) => setIsl(Math.max(1, Number(e.target.value) || 1))} />
                </div>
                <div>
                  <div className="label" style={{ marginBottom: 6 }}>Output sequence length (OSL tokens)</div>
                  <input className="field tnum" type="number" min={16} max={131072} value={osl} onChange={(e) => setOsl(Math.max(1, Number(e.target.value) || 1))} />
                </div>
              </div>
            )}

            <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
              <div className="label" style={{ marginBottom: 8 }}>Optimization objective</div>
              <Seg
                size="sm"
                value={goalKind}
                onChange={setGoalKind}
                options={[
                  { value: 'pareto', label: 'Balanced (interactivity + throughput)' },
                  { value: 'throughput', label: 'Peak GPU throughput' },
                  { value: 'ttft', label: 'Lowest p90 TTFT' },
                ]}
              />
            </div>

            <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
              <div className="label" style={{ marginBottom: 8 }}>Measured concurrency points (users in flight)</div>
              <div className="row wrap gap-8">
                {ALL_CONCS.map((c) => {
                  const on = concs.includes(c)
                  return (
                    <button
                      key={c}
                      type="button"
                      onClick={() => toggleConc(c)}
                      className="btn"
                      style={{
                        height: 30,
                        padding: '0 12px',
                        fontSize: 12.5,
                        background: on ? 'var(--arc-soft)' : 'var(--panel)',
                        borderColor: on ? 'var(--arc)' : 'var(--line)',
                        color: on ? 'var(--arc-ink)' : 'var(--ink-2)',
                      }}
                    >
                      c={c}
                    </button>
                  )
                })}
              </div>
            </div>
          </div>

          {/* 3. Guardrails & Advanced */}
          <div className="card">
            <div className="row between" style={{ cursor: 'pointer' }} onClick={() => setShowAdvanced(!showAdvanced)}>
              <div>
                <div className="eyebrow">03 · Guardrails, Quality Gate &amp; Advanced</div>
                <div className="muted" style={{ fontSize: 13, marginTop: 3 }}>
                  GSM8K ±{accTol.toFixed(1)}% · {allowLossy ? 'Lossy quant allowed' : 'Strictly lossless'} · {maxConcurrent} parallel compiler agents · {timelineH}h max timeline
                </div>
              </div>
              <button type="button" className="btn ghost">{showAdvanced ? 'Hide' : 'Configure'}</button>
            </div>

            {showAdvanced && (
              <div className="stack gap-14 fadein" style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
                <div className="grid" style={{ gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
                  <div>
                    <div className="label" style={{ marginBottom: 6 }}>Timeline cap (hours)</div>
                    <input className="field tnum" type="number" min={1} max={168} value={timelineH} onChange={(e) => setTimelineH(Math.max(1, Number(e.target.value) || 1))} />
                  </div>
                  <div>
                    <div className="label" style={{ marginBottom: 6 }}>Parallel agent lanes</div>
                    <input className="field tnum" type="number" min={1} max={4} value={maxConcurrent} onChange={(e) => setMaxConcurrent(Math.max(1, Math.min(4, Number(e.target.value) || 1)))} />
                  </div>
                  <div>
                    <div className="label" style={{ marginBottom: 6 }}>GSM8K max drop (pts)</div>
                    <input className="field tnum" type="number" min={0.2} max={5} step={0.1} value={accTol} onChange={(e) => setAccTol(Math.max(0.2, Number(e.target.value) || 1))} />
                  </div>
                </div>
                <div className="grid" style={{ gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  <div>
                    <div className="label" style={{ marginBottom: 6 }}>HF Revision / Commit (optional)</div>
                    <input className="field mono" value={revision} onChange={(e) => setRevision(e.target.value)} placeholder="main" />
                  </div>
                  <div>
                    <div className="label" style={{ marginBottom: 6 }}>HuggingFace token secret (optional)</div>
                    <input className="field mono" value={hfSecret} onChange={(e) => setHfSecret(e.target.value)} placeholder="hf-token-secret" />
                  </div>
                </div>
                <label className="row gap-8" style={{ cursor: 'pointer', fontSize: 13.5 }}>
                  <input type="checkbox" checked={allowLossy} onChange={(e) => setAllowLossy(e.target.checked)} style={{ accentColor: 'var(--arc)', width: 15, height: 15 }} />
                  <span>Allow lossy weight/KV quantization levers (still strictly gated on GSM8K accuracy)</span>
                </label>
              </div>
            )}
          </div>
        </div>

        {/* Right: Sticky Live Preflight & Launch Inspector */}
        <div className="card" style={{ position: 'sticky', top: 82 }}>
          <div className="row between wrap" style={{ gap: 8 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Live Preflight Verification</div>
              <h2 style={{ fontSize: 20, marginTop: 4 }}>Hardware &amp; Checkpoint Gate</h2>
            </div>
            {preview && (
              <span className={`pill ${!isFresh ? 'amber' : canLaunch ? 'arc' : 'rose'}`}>
                {!isFresh ? 'Config modified' : canLaunch ? 'Verified · Ready' : 'Blocked · Fix required'}
              </span>
            )}
          </div>

          {/* Instant cost strip */}
          <div className="grid" style={{ gridTemplateColumns: '1fr 1fr', gap: 10, marginTop: 14 }}>
            <div className="card inset" style={{ padding: '10px 12px' }}>
              <div className="label">Est. cluster burn</div>
              <div className="tnum" style={{ fontSize: 19, fontWeight: 620, marginTop: 2 }}>${estUsdPerH.toFixed(2)}<span className="faint" style={{ fontSize: 12, fontWeight: 450 }}>/hr</span></div>
            </div>
            <div className="card inset" style={{ padding: '10px 12px' }}>
              <div className="label">Budget runway</div>
              <div className="tnum" style={{ fontSize: 19, fontWeight: 620, marginTop: 2 }}>
                {estHours >= 1 ? `${estHours.toFixed(1)} h` : `${Math.round(estHours * 60)} min`}
              </div>
            </div>
          </div>

          {/* Primary Actions — explicit 2-step gate: Preflight first, then Launch */}
          <div className="grid" style={{ gridTemplateColumns: isFresh && canLaunch ? '0.85fr 1.4fr' : '1fr', gap: 10, marginTop: 16 }}>
            <button
              type="button"
              className={`btn ${!isFresh ? 'primary' : ''}`}
              disabled={!!busy}
              onClick={() => runPreflight()}
              style={{ justifyContent: 'center', height: 40 }}
            >
              {busy === 'check' ? 'Checking HF & VRAM…' : isFresh && !canLaunch ? 'Adjust config & re-check' : preview ? 'Re-run preflight check' : 'Run preflight check →'}
            </button>
            {isFresh && canLaunch && (
              <button
                type="button"
                className="btn primary"
                disabled={!!busy}
                onClick={launch}
                style={{ justifyContent: 'center', height: 40 }}
              >
                {busy === 'launch' ? 'Starting climb…' : 'Start autonomous climb →'}
              </button>
            )}
          </div>

          {errMsg && (
            <div className="callout rose" style={{ marginTop: 14, fontSize: 13 }}>
              <div><b style={{ color: 'var(--rose-ink)' }}>Preflight blocked launch:</b> {errMsg}</div>
            </div>
          )}

          {launchOk && (
            <div className="callout arc" style={{ marginTop: 14, fontSize: 13 }}>
              <div>
                <b>Climb started:</b> <span className="mono">{launchOk.id}</span> ·{' '}
                <a href={`#/r/${encodeURIComponent(launchOk.id)}`} style={{ textDecoration: 'underline', fontWeight: 600 }}>Open Mission Control →</a>
              </div>
            </div>
          )}

          {/* VRAM Memory Allocation Visualizer */}
          {feas && feas.gpu_mem_gb && (
            <div style={{ marginTop: 18 }}>
              <div className="row between" style={{ fontSize: 12.5, marginBottom: 6 }}>
                <span style={{ fontWeight: 600 }}>Per-GPU HBM allocation ({count}× {gpu})</span>
                <span className="tnum muted">
                  {num((feas.per_gpu_weights_gb ?? 0) + (feas.overhead_gb ?? 0), 1)} / {feas.gpu_mem_gb} GB
                </span>
              </div>
              <VramBar
                weights={Number(feas.per_gpu_weights_gb ?? 0)}
                overhead={Number(feas.overhead_gb ?? 0)}
                kv={Number(feas.kv_gb_per_gpu ?? 0)}
                cap={Number(feas.gpu_mem_gb ?? 141)}
              />
              <div className="row wrap gap-12 faint" style={{ fontSize: 11.5, marginTop: 6 }}>
                <span><span style={{ color: fits ? 'var(--arc)' : 'var(--rose)' }}>■</span> Weights {num(feas.per_gpu_weights_gb, 1)} GB</span>
                <span><span style={{ color: 'var(--amber)' }}>■</span> Overhead {num(feas.overhead_gb, 1)} GB</span>
                <span><span style={{ color: 'var(--violet)' }}>■</span> KV pool {num(feas.kv_gb_per_gpu, 1)} GB</span>
              </div>
            </div>
          )}

          {/* Structured Preflight Checklist */}
          {checks.length > 0 ? (
            <div style={{ marginTop: 16 }}>
              {checks.map((c) => (
                <div key={c.id} className="check-row">
                  <span className={`check-dot ${c.status}`}>
                    {c.status === 'pass' ? '✓' : c.status === 'warn' ? '!' : '✕'}
                  </span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 600, color: 'var(--ink)' }}>{c.label}</div>
                    <div className="muted" style={{ fontSize: 12.5, marginTop: 2 }}>{c.detail}</div>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="callout" style={{ marginTop: 16, fontSize: 13 }}>
              <div>
                <b>How you stay in control:</b>
                <div className="stack gap-4" style={{ marginTop: 6 }}>
                  <span><b>1. Preflight gate</b> verifies HuggingFace weights, per-GPU HBM, and KV fit before any GPU dollar is spent.</span>
                  <span><b>2. Autonomous lanes</b> profile, fuse kernels, and benchmark against hardware speed of light.</span>
                  <span><b>3. Live steering &amp; pause</b> let you redirect active lanes or halt cleanly anytime in Mission Control.</span>
                  <span><b>4. 4-stage merge gate</b> blocks any change that regresses GSM8K accuracy, fidelity, or code review.</span>
                </div>
              </div>
            </div>
          )}

          {/* Smart 1-Click Recommended Topologies */}
          {layouts.length > 0 && (!fits || overCap) && (
            <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
              <div className="label" style={{ marginBottom: 8 }}>Recommended topologies that fit {feas?.weights_gb} GB weights</div>
              <div className="stack gap-8">
                {layouts.slice(0, 3).map((lay) => (
                  <button
                    key={`${lay.gpu}-${lay.count}`}
                    type="button"
                    onClick={() => applyRecommendedLayout(lay)}
                    className="preset-chip row between"
                    style={{ width: '100%' }}
                  >
                    <div>
                      <div style={{ fontWeight: 620, color: 'var(--ink)' }}>
                        {lay.count}× {lay.gpu} <span className="faint" style={{ fontWeight: 450 }}>({lay.per_gpu_weights_gb} GB/GPU · {lay.kv_gb_per_gpu} GB KV)</span>
                      </div>
                      <div className="faint" style={{ fontSize: 11.5 }}>
                        ${lay.usd_per_h}/hr · {lay.within_pool_cap ? 'Within active cluster cap' : `Exceeds current ${hwQ.data?.cap ?? 8}-GPU cap`}
                      </div>
                    </div>
                    <span className="pill arc" style={{ height: 22, fontSize: 11.5 }}>Apply</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Synthesized Forge M1..M10 Roadmap preview when available */}
          {milestones.length > 0 && fits && (
            <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--line)' }}>
              <div className="label" style={{ marginBottom: 6 }}>Planned autonomous optimization milestones ({milestones.length})</div>
              <div className="stack gap-6">
                {milestones.slice(0, 4).map((m: any, i: number) => (
                  <div key={m.id ?? i} className="row between" style={{ fontSize: 12.5 }}>
                    <span className="muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      <b className="mono" style={{ color: 'var(--arc-ink)', marginRight: 6 }}>{m.id ?? `M${i + 1}`}</b>
                      {m.title ?? m.name}
                    </span>
                    {m.est_gain_pct && <span className="good tnum" style={{ fontWeight: 600 }}>+{m.est_gain_pct}%</span>}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </main>
  )
}

function VramBar({ weights, overhead, kv, cap }: { weights: number; overhead: number; kv: number; cap: number }) {
  const usable = cap * 0.9
  const overflow = weights + overhead > usable
  const total = Math.max(cap, weights + overhead)
  const wPct = Math.min(100, (weights / total) * 100)
  const oPct = Math.min(100 - wPct, (overhead / total) * 100)
  const kPct = overflow ? 0 : Math.min(100 - wPct - oPct, (kv / total) * 100)
  return (
    <div style={{ position: 'relative' }}>
      <div className="vram-bar">
        <div style={{ width: `${wPct}%`, background: overflow ? 'var(--rose)' : 'var(--arc)' }} />
        <div style={{ width: `${oPct}%`, background: 'var(--amber)' }} />
        {kPct > 0 && <div style={{ width: `${kPct}%`, background: 'var(--violet)' }} />}
      </div>
      {overflow && (
        <div style={{ fontSize: 11.5, color: 'var(--rose-ink)', fontWeight: 600, marginTop: 4 }}>
          Overflow: needs {((weights + overhead) / usable).toFixed(1)}× more GPU memory per rank
        </div>
      )}
    </div>
  )
}
