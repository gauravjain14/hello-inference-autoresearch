import { useMemo } from 'react'
import { RunPill, Skeleton, StatusPill, Tip } from '../components/ui'
import { laneName } from '../lib/vocab'
import { Spark } from '../charts/Small'
import { useNow } from '../lib/api'
import { ago, num } from '../lib/format'
import { ctxLabel, latestSnap, solOf, val, workloadLabel, type Target } from '../lib/model'
import { SolBars } from '../components/Sol'
import { useRuns, useTarget, useTargets } from '../lib/useTarget'

export function Fleet() {
  const { targets, loading, error } = useTargets()
  const { runs } = useRuns()
  const readyTargets = targets.filter((t) => t.releaseStatus === 'ready')
  const improvingTargets = targets.filter((t) => t.releaseStatus === 'improving')
  const climbing = targets.filter((t) => runs.find((r) => r.id === t.runId)?.status === 'running').length
  const spend = runs.filter((r) => targets.some((t) => t.runId === r.id)).reduce((s, r) => s + (r.spend?.total_usd ?? 0), 0)
  const gpuh = runs.filter((r) => targets.some((t) => t.runId === r.id)).reduce((s, r) => s + (r.gpus?.gpu_hours ?? 0), 0)

  return (
    <main className="page fadein">
      <div className="row between wrap" style={{ alignItems: 'flex-end', gap: 20 }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Arc · Autonomous Inference Compiler</div>
          <h1 style={{ marginTop: 10, maxWidth: 960 }}>Bring any model, any hardware. Climb to the speed of light.</h1>
          <p className="lede" style={{ maxWidth: 780 }}>
            Arc compiles an independent static engine per model, GPU setup, and traffic shape — fusing kernels, graphs, and prefix caching
            until every forward pass approaches the physical bandwidth and compute floor of the silicon. Reference engines like vLLM appear
            strictly as sanity checks, never the destination.
          </p>
        </div>
        <a href="#/deploy?new=1" className="btn" style={{ height: 40, padding: '0 18px', background: 'var(--ink)', color: 'var(--bg)', borderColor: 'transparent' }}>
          Optimize a new model →
        </a>
      </div>

      <div className="row gap-16" style={{ marginTop: 28, flexWrap: 'wrap' }}>
        <Big k="Release-ready builds" v={readyTargets.length || '—'} />
        <Big k="Actively improving" v={improvingTargets.length} />
        <Big k="Live climbs running" v={climbing} dot={climbing > 0} />
        <Big k="GPU hours measured" v={gpuh ? num(gpuh, 1) : '—'} />
        <Big k="H200 spend (these runs)" v={spend ? `$${num(spend, 0)}` : '—'} />
      </div>

      {loading && (
        <div className="stack gap-16" style={{ marginTop: 36 }}>
          {[0, 1, 2].map((i) => <Skeleton key={i} h={200} />)}
        </div>
      )}
      {error && !targets.length && (
        <div className="callout" style={{ marginTop: 32 }}>
          The Arc API did not answer ({error}). Ensure `arc.app_api` is running on port 8461 — this page retries automatically.
        </div>
      )}

      {readyTargets.length > 0 && (
        <div style={{ marginTop: 40 }}>
          <div className="row between" style={{ marginBottom: 14 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Release ready · v1.0</div>
              <h2 style={{ marginTop: 4, fontSize: 22 }}>Shipped static builds</h2>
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
          <div className="row between" style={{ marginBottom: 14 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--amber-ink)' }}>Preview · Still climbing</div>
              <h2 style={{ marginTop: 4, fontSize: 22 }}>In active optimization</h2>
            </div>
            <span className="faint" style={{ fontSize: 13 }}>Measured H200 checkpoints; continuing toward hardware speed of light</span>
          </div>
          <div className="stack gap-16">
            {improvingTargets.map((t) => <TargetCard key={t.id} t={t} />)}
          </div>
        </div>
      )}
    </main>
  )
}

function Big({ k, v, dot }: { k: string; v: React.ReactNode; dot?: boolean }) {
  return (
    <div className="card" style={{ padding: '16px 20px', minWidth: 165 }}>
      <div className="label row gap-8">{dot && <span className="dot pulse" />}{k}</div>
      <div style={{ fontSize: 28, fontWeight: 560, letterSpacing: '-0.025em', marginTop: 4 }}>{v}</div>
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
    const top = d.concs[d.concs.length - 1]
    const ex = d.exps ?? []
    const engine = ex.filter((e) => e.status === 'engine').map((e) => ({ t: e.at, v: val(e.pts[top], 'tput') })).filter((p) => p.v !== undefined) as { t: number; v: number }[]
    let bestSoFar = 0
    const best: { t: number; v: number }[] = []
    for (const e of ex) {
      if (e.status !== 'kept' && e.status !== 'held') continue
      const v = val(e.pts[top], 'tput')
      if (v !== undefined && v > bestSoFar) {
        bestSoFar = v
        best.push({ t: e.at, v })
      }
    }
    return { engine, best, top }
  }, [d.exps, d.concs])
  const sols = solOf(latestSnap(d.history))
  const cardSols = sols.length ? sols : (d.forwardPass?.sol_gauges ?? [])
  const mergeCount = (d.exps ?? []).filter((e) => e.status === 'engine').length
  const top = [...d.concs].reverse().find((c) => val(head?.pts[c], 'tput') !== undefined)
  const lastGate = d.exps?.filter((e) => e.status !== 'engine' && e.status !== 'reference').slice(-1)[0]
  const fpFirst = d.forwardPass?.variants?.[0]?.passes?.[0]

  return (
    <a href={`#/m/${encodeURIComponent(t.key)}`} className="card clickable" style={{ display: 'grid', gridTemplateColumns: 'minmax(280px, 1.15fr) minmax(320px, 1.2fr) minmax(260px, 1fr)', gap: 32, alignItems: 'center', padding: 28 }}>
      <div className="stack gap-12">
        <div className="row gap-8 wrap">
          {t.releaseStatus === 'ready' ? (
            <span className="pill arc">Release ready</span>
          ) : (
            <span className="pill amber">Improving · Preview</span>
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
          <div className="muted" style={{ fontSize: 13 }}>Step profile loading…</div>
        )}
        {head && top !== undefined && val(head.pts[top], 'tput') !== undefined && (
          <div className="stack gap-4" style={{ fontSize: 12.5, marginTop: 14 }}>
            <div className="muted">
              <b style={{ color: 'var(--ink)' }}>Stable: {num(val(head.pts[top], 'tput'))} tok/s/GPU</b> at {top} users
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
            {lastGate && (
              <div className="row gap-8" style={{ fontSize: 12.5, marginTop: 4 }}>
                <span className="faint">Latest</span>
                <StatusPill status={lastGate.status} small />
                <span className="faint">{ago(lastGate.verdictAt ?? lastGate.at, now)}</span>
              </div>
            )}
          </>
        ) : t.runId ? (
          <div className="stack gap-8">
            <div className="label">Latest verified trials</div>
            {(d.exps ?? []).filter((e) => e.status !== 'reference' && e.status !== 'engine').slice(-4).reverse().map((e) => (
              <div key={e.id} className="row gap-8" style={{ fontSize: 12.5 }}>
                <StatusPill status={e.status} small />
                <span className="muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{laneName(e.lane)}</span>
              </div>
            ))}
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
