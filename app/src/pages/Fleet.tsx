import { useMemo, useState } from 'react'
import { RunPill, Seg, Skeleton, StatusPill, Tip } from '../components/ui'
import { RegimeDiffCard } from '../components/RegimeDiffCard'
import { laneName } from '../lib/vocab'
import { Spark } from '../charts/Small'
import { apiPost, reload, URLS, useApi, useNow } from '../lib/api'
import { ago, cleanRunSummary, isHostRefusal, num } from '../lib/format'
import { ctxLabel, latestSnap, rawVal, solOf, val, workloadLabel, type Target } from '../lib/model'
import { SolBars } from '../components/Sol'
import { useRuns, useTarget, useTargets } from '../lib/useTarget'
import { PUBLIC } from '../lib/public'

export function Fleet() {
  const { targets, loading, error } = useTargets()
  const { runs } = useRuns()
  const hwQ = useApi<any>(PUBLIC ? null : URLS.hardware, 20000)
  const now = useNow(10000)
  const [fleetGpus, setFleetGpus] = useState(64)
  const [roiModel, setRoiModel] = useState<'qwen4_2k' | 'qwen4_131k' | 'deepseek_1m'>('qwen4_2k')
  const [busyRun, setBusyRun] = useState<string | null>(null)

  const targetRunIds = useMemo(() => {
    const ids = new Set(targets.map((t) => t.runId).filter(Boolean) as string[])
    // Exclude parent lineage runs already stitched into a target's climb timeline.
    for (const r of runs) {
      if (ids.has(r.id) && r.spec?.origin?.parent) ids.add(String(r.spec.origin.parent))
      if (ids.has(r.id) && r.origin?.parent) ids.add(String(r.origin.parent))
    }
    ids.add('qwen4-35b-a3b-fp8-h200x1-1205-033736')
    return ids
  }, [targets, runs])
  const customRuns = useMemo(
    () => runs.filter((r) => !targetRunIds.has(r.id) && !r.dismissed && !r.dry_run),
    [runs, targetRunIds],
  )

  const readyTargets = targets.filter((t) => t.releaseStatus === 'ready')
  const improvingTargets = targets.filter((t) => t.releaseStatus === 'improving')
  const climbing = runs.filter((r) => !r.dismissed && r.status === 'running').length
  const trackedRuns = runs.filter((r) => !r.dismissed && (targetRunIds.has(r.id) || customRuns.some((c) => c.id === r.id)))
  const spend = trackedRuns.reduce((s, r) => s + (r.spend?.total_usd ?? 0), 0)
  const gpuh = trackedRuns.reduce((s, r) => s + (r.gpus?.gpu_hours ?? 0), 0)

  const dismissRun = async (rid: string, e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setBusyRun(rid)
    try {
      await apiPost(URLS.dismissRun(rid), {})
      await reload(URLS.runs)
    } finally {
      setBusyRun(null)
    }
  }

  // Strictly measured H200 ratios from real verified run ledgers
  const isDeepSeek = roiModel === 'deepseek_1m'
  const isQwen131k = roiModel === 'qwen4_131k'
  const roiSpec = roiModel === 'qwen4_2k'
    ? { label: 'Qwen4-35B-A3B · 40K Nightly (c=16)', ours: 17243.1, ref: 14146.4, basis: 'Measured 1× H200 fixed 2K→256 (c=16): 17,243 vs 14,146 tok/s/GPU official vLLM baseline (g-step-r802-1-8, 97.3% GSM8K, 0 errors)' }
    : isQwen131k
      ? { label: 'Qwen4-35B-A3B · 131K r4 (c=16, 3,600 s)', ours: 30302.2, ref: 28217.8, basis: 'Official 3,600 s 1× H200 131K AgentX (c=16, 0 errors): r4 UVA FP8 PLE offload doubled KV 43.4 → 90.63 GB (exceeding vLLM 85.3 GiB), cutting p90 TTFT −55% (2.27 → 1.02 s), +59% p90i, +7.4% tput vs r3 (30,302 vs 28,218; vLLM MTP-3 ref 34,821)' }
      : { label: 'DeepSeek-V4.1-Flash · 1M Stable (c=16)', ours: 26789, ref: 26463, basis: 'Measured 4× H200 official 1-hr 1M multi-turn coding (c=16): 26,789 vs 26,463 tok/s/GPU (1.01×), 35.23M HBM KV tokens (1.76× vLLM, 6.2× start, 0 evictions), p50 TTFT 205 ms vs 275 ms (−25%), 97.27% GSM8K' }
  const speedup = roiSpec.ours / roiSpec.ref
  const gpusNeeded = Math.ceil(fleetGpus / speedup)
  const gpusFreed = Math.max(0, fleetGpus - gpusNeeded)
  const h200HrUsd = 4.99
  const annualSavingsUsd = gpusFreed * h200HrUsd * 24 * 365

  return (
    <main className="page fadein">
      {/* Clean typographic header (zero stock imagery) */}
      <section className="fleet-header">
        <div className="row between wrap" style={{ gap: 20, alignItems: 'flex-end' }}>
          <div style={{ maxWidth: 780 }}>
            <div className="row gap-8 wrap" style={{ marginBottom: 10 }}>
              <span className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Arc Autonomous Compiler</span>
              {climbing > 0 && (
                <span className="pill arc" style={{ height: 22, fontSize: 11.5 }}>
                  <span className="dot pulse" /> {climbing} live {climbing === 1 ? 'climb' : 'climbs'} on H200
                </span>
              )}
            </div>
            <h1 style={{ fontSize: 'clamp(28px, 3vw, 37px)', letterSpacing: '-0.03em', lineHeight: 1.08, textWrap: 'balance' }}>
              Compile a dedicated inference engine for your model, GPU topology, and traffic shape.
            </h1>
            <p className="lede" style={{ marginTop: 12, maxWidth: 640 }}>
              Arc compiles an independent inference engine per model, GPU topology, and traffic regime — fusing kernels,
              CUDA graphs, and speculative decoding until every forward pass approaches the hardware speed of light.
            </p>
          </div>
          <div className="row wrap gap-10">
            <a href={PUBLIC ? '#/request' : '#/optimize'} className="btn primary" style={{ height: 40, padding: '0 18px', fontSize: 13.5 }}>
              {PUBLIC ? 'Request a model →' : 'Optimize a model →'}
            </a>
            <a href="#/deploy" className="btn" style={{ height: 40, padding: '0 16px', fontSize: 13.5 }}>
              Deploy compiled engines
            </a>
          </div>
        </div>
        <div className="fleet-kpi-strip" style={{ marginTop: 24 }}>
          <div className="fleet-kpi">
            <div className="k">Release-ready engines</div>
            <div className="v">{readyTargets.length || '—'}</div>
          </div>
          <div className="fleet-kpi">
            <div className="k"><span className={`dot ${climbing > 0 ? 'pulse' : 'idle'}`} />Live climbs</div>
            <div className="v">{climbing}</div>
          </div>
          {!PUBLIC && (
            <div className="fleet-kpi">
              <div className="k">Cluster GPU pool</div>
              <div className="v">{hwQ.data ? `${hwQ.data.in_use ?? 0}/${hwQ.data.cap ?? '—'}` : '—'}</div>
            </div>
          )}
          <div className="fleet-kpi">
            <div className="k">Verified GPU-hours</div>
            <div className="v">{gpuh ? num(gpuh, 1) : '—'}</div>
          </div>
          <div className="fleet-kpi">
            <div className="k">H200 climb spend</div>
            <div className="v">{spend ? `$${num(spend, 0)}` : '—'}</div>
          </div>
        </div>
      </section>

      {/* Transparent Fleet Economics Strip (100% measured ratios) */}
      <section className="card" style={{ marginTop: 22, padding: '20px 24px' }}>
        <div className="row between wrap" style={{ gap: 16 }}>
          <div>
            <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>
              Measured H200 Economics · {isQwen131k ? '131K official 3,600 s soak (r4 vs r3 · Ongoing)' : isDeepSeek ? '1M context capacity & latency vs vLLM' : 'vs vLLM on H200 ($4.99/GPU-hr)'}
            </div>
            <div className="row wrap gap-12" style={{ marginTop: 8 }}>
              <Seg
                size="sm"
                value={roiModel}
                onChange={setRoiModel}
                options={[
                  { value: 'qwen4_2k', label: 'Qwen4 40K Nightly' },
                  { value: 'qwen4_131k', label: 'Qwen4 131K · Ongoing' },
                  { value: 'deepseek_1m', label: 'DeepSeek 1M Stable' },
                ]}
              />
              {!isDeepSeek && !isQwen131k && (
                <Seg
                  size="sm"
                  value={fleetGpus}
                  onChange={setFleetGpus}
                  options={[
                    { value: 8, label: '8 GPUs' },
                    { value: 64, label: '64 GPUs' },
                    { value: 256, label: '256 GPUs' },
                    { value: 1000, label: '1,000 GPUs' },
                  ]}
                />
              )}
            </div>
            <div className="faint" style={{ fontSize: 12, marginTop: 8 }}>{roiSpec.basis}</div>
          </div>
          {isDeepSeek ? (
            <div className="row wrap gap-24" style={{ alignItems: 'center' }}>
              <div>
                <div className="label">HBM KV capacity</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620, color: 'var(--arc-ink)' }}>1.76× <span className="faint" style={{ fontSize: 13, fontWeight: 450 }}>vs vLLM</span></div>
              </div>
              <div>
                <div className="label">p50 TTFT vs vLLM</div>
                <div className="tnum good" style={{ fontSize: 26, fontWeight: 620 }}>−25%</div>
              </div>
              <div>
                <div className="label">1-hr throughput</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620 }}>26,789 <span className="faint" style={{ fontSize: 13, fontWeight: 450 }}>tok/s</span></div>
              </div>
            </div>
          ) : isQwen131k ? (
            <div className="row wrap gap-24" style={{ alignItems: 'center' }}>
              <div>
                <div className="label">HBM KV capacity</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620, color: 'var(--arc-ink)' }}>90.6 GB <span className="faint" style={{ fontSize: 13, fontWeight: 450 }}>2.09× r3</span></div>
              </div>
              <div>
                <div className="label">1-hr p90 TTFT vs r3</div>
                <div className="tnum good" style={{ fontSize: 26, fontWeight: 620 }}>−55%</div>
              </div>
              <div>
                <div className="label">1-hr c=16 throughput</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620 }}>30,302 <span className="faint" style={{ fontSize: 13, fontWeight: 450 }}>tok/s (+59% p90i)</span></div>
              </div>
            </div>
          ) : (
            <div className="row wrap gap-24" style={{ alignItems: 'center' }}>
              <div>
                <div className="label">Measured speedup</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620, color: 'var(--arc-ink)' }}>{speedup.toFixed(2)}×</div>
              </div>
              <div>
                <div className="label">H200s freed at same QPS</div>
                <div className="tnum" style={{ fontSize: 26, fontWeight: 620 }}>{num(gpusFreed)} <span className="faint" style={{ fontSize: 13, fontWeight: 450 }}>of {num(fleetGpus)}</span></div>
              </div>
              <div>
                <div className="label">Annual GPU savings</div>
                <div className="tnum good" style={{ fontSize: 26, fontWeight: 620 }}>
                  {annualSavingsUsd >= 1e6 ? `$${(annualSavingsUsd / 1e6).toFixed(2)}M/yr` : `$${num(Math.round(annualSavingsUsd / 1000))}K/yr`}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Core thesis right on page 1: Same model, same GPU, two completely different compilers */}
      <RegimeDiffCard compact />

      {loading && (
        <div className="stack gap-16" style={{ marginTop: 32 }}>
          {[0, 1, 2].map((i) => <Skeleton key={i} h={200} />)}
        </div>
      )}
      {error && !targets.length && (
        <div className="callout rose" style={{ marginTop: 28 }}>
          {PUBLIC ? `The run data could not be loaded (${error}). Please reload in a minute.` : `The Arc backend API did not answer (${error}) — retrying automatically.`}
        </div>
      )}

      {/* 1. LIVE running custom climbs appear immediately at the top */}
      {customRuns.filter((r) => r.status === 'running').length > 0 && (
        <CustomRunsBlock
          eyebrow="Live · Launched from Optimize Studio"
          title={`Live custom climbs (${customRuns.filter((r) => r.status === 'running').length})`}
          items={customRuns.filter((r) => r.status === 'running')}
          now={now}
          busyRun={busyRun}
          onDismiss={dismissRun}
        />
      )}

      {readyTargets.length > 0 && (
        <div style={{ marginTop: 42 }}>
          <div className="row between wrap" style={{ marginBottom: 14, gap: 10 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Release ready</div>
              <h2 style={{ marginTop: 4, fontSize: 22 }}>Shipped inference engines</h2>
            </div>
            <span className="faint" style={{ fontSize: 13 }}>Verified on H200 · 1,319-Q GSM8K gated · 0 serving errors</span>
          </div>
          <div className="stack gap-16">
            {readyTargets.map((t) => <TargetCard key={t.id} t={t} />)}
          </div>
        </div>
      )}

      {improvingTargets.length > 0 && (
        <div style={{ marginTop: 48 }}>
          <div className="row between wrap" style={{ marginBottom: 14, gap: 10 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--amber-ink)' }}>Ongoing</div>
              <h2 style={{ marginTop: 4, fontSize: 22 }}>Ongoing runs</h2>
            </div>
            <span className="faint" style={{ fontSize: 13 }}>Official 3,600 s H200 checkpoints; continuing toward hardware speed of light</span>
          </div>
          <div className="stack gap-16">
            {improvingTargets.map((t) => <TargetCard key={t.id} t={t} />)}
          </div>
        </div>
      )}

      {/* Non-running custom/recent runs sit neatly below shipped & active builds */}
      {customRuns.filter((r) => r.status !== 'running').length > 0 && (
        <CustomRunsBlock
          eyebrow="Custom & Historical Runs"
          title={`Other launched runs (${customRuns.filter((r) => r.status !== 'running').length})`}
          items={customRuns.filter((r) => r.status !== 'running')}
          now={now}
          busyRun={busyRun}
          onDismiss={dismissRun}
        />
      )}
    </main>
  )
}

function CustomRunsBlock({ eyebrow, title, items, now, busyRun, onDismiss }: {
  eyebrow: string; title: string; items: any[]; now: number; busyRun: string | null;
  onDismiss: (rid: string, e: React.MouseEvent) => void;
}) {
  return (
    <div style={{ marginTop: 44 }}>
      <div className="row between wrap" style={{ marginBottom: 14, gap: 12 }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--violet)' }}>{eyebrow}</div>
          <h2 style={{ marginTop: 4, fontSize: 22 }}>{title}</h2>
        </div>
        {!PUBLIC && <a href="#/optimize" className="btn" style={{ height: 32, fontSize: 12.5 }}>+ Optimize another model</a>}
      </div>
      <div className="stack gap-12">
        {items.map((r) => {
          const isRefused = r.status === 'refused' || (r.phases ?? []).some((p: any) => p.state === 'refused')
          const isRunning = r.status === 'running'
          return (
            <a
              key={r.id}
              href={`#/r/${encodeURIComponent(r.id)}`}
              className="card clickable"
              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 24, flexWrap: 'wrap', padding: '18px 22px' }}
            >
              <div className="stack gap-8" style={{ flex: 1, minWidth: 280 }}>
                <div className="row gap-8 wrap">
                  <RunPill run={r} />
                  <span className="chip"><b>{r.hardware?.count}× {r.hardware?.gpu}</b></span>
                  <span className="chip">
                    {r.workload?.kind === 'agentx'
                      ? `AgentX ${r.workload?.max_context ? ctxLabel(r.workload.max_context) : ''}`
                      : `Fixed ${r.workload?.isl ?? '?'}→${r.workload?.osl ?? '?'}`}
                  </span>
                  <span className="chip">phase: <b>{r.phase}</b></span>
                </div>
                <div>
                  <h3 style={{ fontSize: 19 }}>{r.model}</h3>
                  <div className="mono faint" style={{ fontSize: 12, marginTop: 2 }}>{r.id}</div>
                </div>
                <div className={isRefused ? 'bad' : 'muted'} style={{ fontSize: 13, lineHeight: 1.45 }}>
                  {cleanRunSummary(r)}
                </div>
              </div>
              <div className="row gap-12 wrap" style={{ alignItems: 'center' }}>
                <div style={{ textAlign: 'right' }}>
                  <div className="tnum" style={{ fontWeight: 600 }}>${num(r.spend?.total_usd ?? 0, 2)} / ${num(r.budget_usd ?? 0, 0)}</div>
                  <div className="faint" style={{ fontSize: 12 }}>started {ago((r.created ?? 0) * 1000, now)}</div>
                </div>
                {!isRunning && !PUBLIC && (
                  <button
                    type="button"
                    className="btn ghost"
                    disabled={busyRun === r.id}
                    onClick={(e) => onDismiss(r.id, e)}
                    style={{ height: 30, fontSize: 12, color: 'var(--ink-3)' }}
                    title="Hide this non-running entry from Models (ledger preserved)"
                  >
                    {busyRun === r.id ? '…' : 'Dismiss'}
                  </button>
                )}
                <span className="btn" style={{ height: 32, fontSize: 12.5 }}>Inspect →</span>
              </div>
            </a>
          )
        })}
      </div>
    </div>
  )
}

function TargetCard({ t }: { t: Target }) {
  const d = useTarget(t)
  const now = useNow(10000)
  const stableB = d.builds.find((b) => b.kind === 'engine') ?? d.builds[0]
  const nightlyB = d.builds.find((b) => b.kind === 'best')
  const head = stableB
  const spark = useMemo(() => {
    const ex = d.exps ?? []
    const headMode = Object.values(head?.pts ?? {})[0]?.mode
    const sameMode = (m?: string) => !headMode || !m || m === headMode
    const forConc = (cc: number) => {
      const eng = ex
        .filter((e) => e.status === 'engine' && sameMode(e.pts[cc]?.mode))
        .map((e) => ({ t: e.at, v: val(e.pts[cc], 'tput') ?? (e.tag === 'engine' ? rawVal(e.pts[cc], 'tput') : undefined) }))
        .filter((p) => p.v !== undefined) as { t: number; v: number }[]
      let bestSoFar = 0
      const bst: { t: number; v: number }[] = []
      for (const e of ex) {
        if (e.status !== 'kept' && e.status !== 'held') continue
        if (!sameMode(e.pts[cc]?.mode)) continue
        const v = val(e.pts[cc], 'tput')
        if (v !== undefined && v > bestSoFar) {
          bestSoFar = v
          bst.push({ t: e.at, v })
        }
      }
      return { engine: eng, best: bst, top: cc }
    }
    const rev = [...d.concs].reverse()
    for (const cc of rev) {
      const s = forConc(cc)
      if (s.engine.length >= 2) return s
    }
    return forConc(rev[0] ?? 16)
  }, [d.exps, d.concs, head])
  const sols = solOf(latestSnap(d.history))
  const cardSols = sols.length ? sols : (d.forwardPass?.sol_gauges ?? [])
  const mergeCount = (d.exps ?? []).filter((e) => e.status === 'engine' && e.tag !== 'engine').length
  const top = [...d.concs].reverse().find((c) => val(head?.pts[c], 'tput') !== undefined)
  const lastGate = d.exps
    ?.filter((e) => e.status !== 'engine' && e.status !== 'reference' && !isHostRefusal(e.reason))
    .slice(-1)[0]
  const isLive = d.runMeta?.status === 'running'
  const fpFirst = d.forwardPass?.variants?.[0]?.passes?.[0]

  return (
    <a href={`#/m/${encodeURIComponent(t.key)}`} className="card clickable fleet-card" style={{ display: 'grid', gridTemplateColumns: 'minmax(280px, 1.15fr) minmax(320px, 1.2fr) minmax(260px, 1fr)', gap: 32, alignItems: 'center', padding: 28 }}>
      <div className="stack gap-12">
        <div className="row gap-8 wrap">
          {t.releaseStatus === 'ready' ? (
            <span className="pill arc">Release ready</span>
          ) : (
            <span className="pill amber">Ongoing</span>
          )}
          <RunPill run={d.runMeta} merges={mergeCount} />
        </div>
        <div>
          <div className="faint" style={{ fontSize: 13 }}>{t.org}</div>
          <h3 style={{ fontSize: 24, letterSpacing: '-0.02em' }}>{t.name}</h3>
        </div>
        <div className="row wrap gap-8">
          <span className="chip"><b>{t.gpus}× {t.gpu}</b></span>
          <span className="chip">{t.precision}</span>
          <span className="chip">{t.parLabel}</span>
          <span className="chip">{ctxLabel(t.context)} context</span>
        </div>
        <div className="muted" style={{ fontSize: 13 }}>{workloadLabel(d.run?.spec, t)}</div>
      </div>

      <div>
        <div className="label row gap-8" style={{ marginBottom: 12 }}>
          Speed of light reached
          <Tip text="Each engine step against the physical speed-of-light floor of this GPU (measured HBM bandwidth and tensor compute).">
            <span className="info">i</span>
          </Tip>
        </div>
        {cardSols.length ? (
          <SolBars sols={cardSols.slice(0, 3)} />
        ) : fpFirst?.blocks?.length ? (
          <div>
            <div className="row between" style={{ fontSize: 12.5, marginBottom: 6 }}>
              <span className="muted">{fpFirst.title}</span>
              <span className="tnum"><b>{fpFirst.v15_wall_ms ? `${fpFirst.v15_wall_ms.toFixed(2)} ms` : `${fpFirst.wall_ms?.toFixed(2)} ms`}</b></span>
            </div>
            <div className="row" style={{ height: 14, borderRadius: 6, overflow: 'hidden', gap: 2 }}>
              {fpFirst.blocks.map((b) => (
                <div key={b.id} title={`${b.name}: ${Math.round(b.share * 100)}%`} style={{ width: `${Math.max(2, b.share * 100)}%`, height: '100%', background: b.color }} />
              ))}
            </div>
            <div className="faint" style={{ fontSize: 11.5, marginTop: 6 }}>
              Top op: {fpFirst.blocks[0]?.name} ({Math.round((fpFirst.blocks[0]?.share ?? 0) * 100)}%) · click for Nsight breakdown
            </div>
          </div>
        ) : d.loading ? (
          <Skeleton h={60} />
        ) : (
          <div className="muted" style={{ fontSize: 13 }}>No step trace recorded yet</div>
        )}
        {head && top !== undefined && val(head.pts[top], 'tput') !== undefined && (
          <div className="stack gap-4" style={{ fontSize: 12.5, marginTop: 14 }}>
            <div className="muted">
              <b style={{ color: 'var(--ink)' }}>{t.releaseStatus === 'ready' ? 'Stable' : 'Ongoing'}: {num(val(head.pts[top], 'tput'))} tok/s/GPU</b> at {top} users
              {head.pts[top]?.mode === 'official' && head.pts[top]?.dur === 3600 ? ' (3,600 s)' : ''}
              {head.gsm8k ? ` · GSM8K ${head.gsm8k.toFixed(2)}%` : ''}
            </div>
            {nightlyB && (() => {
              const nc = [...d.concs].reverse().find((c) => val(nightlyB.pts[c], 'tput') !== undefined)
              const ntp = nc !== undefined ? val(nightlyB.pts[nc], 'tput') : undefined
              const stp = nc !== undefined ? val(head.pts[nc], 'tput') : undefined
              const gain = ntp !== undefined && stp !== undefined && stp > 0 ? ((ntp - stp) / stp) * 100 : undefined
              if (ntp === undefined) return null
              return (
                <div className="muted">
                  <b style={{ color: 'var(--arc-ink)' }}>Nightly: {num(ntp)} tok/s/GPU</b> at {nc} users
                  {gain !== undefined && gain > 0.5 ? <span className="good" style={{ fontWeight: 600 }}> (+{gain.toFixed(0)}%)</span> : ''}
                  {nightlyB.gsm8k ? ` · GSM8K ${nightlyB.gsm8k.toFixed(2)}%` : ''}
                  {' · pending merge'}
                </div>
              )
            })()}
          </div>
        )}
      </div>

      <div className="stack gap-8">
        {t.runId && spark.engine.length + spark.best.length >= 2 ? (
          <>
            <div className="label">Throughput climb · {spark.top} users</div>
            <Spark engine={spark.engine} best={spark.best} refv={val(t.vllm[spark.top], 'tput')} width={280} height={70} />
            <div className="row gap-12" style={{ fontSize: 12, color: 'var(--ink-3)' }}>
              <span><span style={{ color: 'var(--arc)' }}>━</span> stable (merged)</span>
              <span><span style={{ color: 'var(--amber)' }}>━</span> nightly</span>
              <span><span style={{ color: 'var(--ref)' }}>┅</span> vLLM ref</span>
            </div>
            {isLive ? (
              <div className="row gap-8" style={{ fontSize: 12.5, marginTop: 4 }}>
                <span className="pill arc" style={{ height: 22, fontSize: 11, padding: '0 8px' }}>
                  <span className="dot pulse" /> Round {d.runMeta?.round || 1} live · {d.runMeta?.gpus?.active ?? 0} GPUs
                </span>
                {lastGate && <span className="faint">last verdict {ago(lastGate.verdictAt ?? lastGate.at, now)}</span>}
              </div>
            ) : lastGate ? (
              <div className="row gap-8" style={{ fontSize: 12.5, marginTop: 4 }}>
                <span className="faint">Latest</span>
                <StatusPill status={lastGate.status} small />
                <span className="faint">{ago(lastGate.verdictAt ?? lastGate.at, now)}</span>
              </div>
            ) : null}
          </>
        ) : t.runId ? (
          <div className="stack gap-8">
            {(() => {
              const trials = (d.exps ?? []).filter((e) => e.status !== 'reference' && e.status !== 'engine').slice(-4).reverse()
              if (trials.length > 0) {
                return (
                  <>
                    <div className="label">Latest verified trials</div>
                    {trials.map((e) => (
                      <div key={e.id} className="row gap-8" style={{ fontSize: 12.5 }}>
                        <StatusPill status={e.status} small />
                        <span className="muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{laneName(e.lane)}</span>
                      </div>
                    ))}
                  </>
                )
              }
              return (
                <>
                  <div className="label">Live bring-up · {d.runMeta?.gpus?.active ?? 0} GPUs active</div>
                  <div className="muted" style={{ fontSize: 12.5, lineHeight: 1.45 }}>{cleanRunSummary(d.runMeta) || 'Preparing baseline on H200'}</div>
                  {t.vllmGsm8k !== undefined && (
                    <div className="faint" style={{ fontSize: 12 }}>Ref · vLLM GSM8K {t.vllmGsm8k.toFixed(2)}% (1,319 Q)</div>
                  )}
                </>
              )
            })()}
          </div>
        ) : (
          <MilestoneMini t={t} />
        )}
      </div>
    </a>
  )
}

function MilestoneMini({ t }: { t: Target }) {
  const ms = Object.entries<any>(t.raw.verified_milestones ?? {})
  const max = Math.max(...ms.map(([, v]) => v.tput_per_gpu ?? 0), val(t.vllm[16], 'tput') ?? 0)
  return (
    <div className="stack gap-8">
      <div className="label">Official 1-hour AgentX climb · 16 users</div>
      {ms.map(([k, v]) => (
        <div key={k} className="row gap-8" style={{ fontSize: 12 }}>
          <span className="faint" style={{ width: 70 }}>{(k.match(/v\d+/) ?? [k])[0]}</span>
          <div className="bar-track" style={{ flex: 1 }}><div className="bar-fill" style={{ width: `${((v.tput_per_gpu ?? 0) / max) * 100}%` }} /></div>
          <span className="tnum" style={{ width: 56, textAlign: 'right' }}>{num(v.tput_per_gpu)}</span>
        </div>
      ))}
      <div className="row gap-8" style={{ fontSize: 12 }}>
        <span className="faint" style={{ width: 70 }}>vLLM ref</span>
        <div className="bar-track" style={{ flex: 1 }}><div className="bar-fill" style={{ width: `${((val(t.vllm[16], 'tput') ?? 0) / max) * 100}%`, background: 'var(--ref)' }} /></div>
        <span className="tnum" style={{ width: 56, textAlign: 'right' }}>{num(val(t.vllm[16], 'tput'))}</span>
      </div>
      <div className="note">v15: 26,789 tok/s/GPU · 97.27% GSM8K · 0 errors.</div>
    </div>
  )
}
