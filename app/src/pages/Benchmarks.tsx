import { useMemo, useState } from 'react'
import { Seg } from '../components/ui'
import rawData from '../data/kernelBenchmarks.json'

interface ShapeBench {
  name: string
  weight: number
  ref_ms_neon: number
  ref_ms_astra: number
  floor_ms: number
  neon_ms: number
  neon_min_ms: number | null
  astra_ms: number
  astra_min_ms: number | null
  neon_speedup: number
  astra_speedup: number
  neon_sol_pct: number
  astra_sol_pct: number
  astra_reported_sol_pct: number
  neon_hbm_tbs: number | null
  astra_hbm_tbs: number | null
  neon_tc_tflops: number | null
  astra_tc_tflops: number | null
  latency_ratio: number
}

interface TaskBench {
  id: string
  family: 'qwen4' | 'deepseek'
  family_label: string
  slug: string
  label: string
  phase: 'prefill' | 'decode'
  desc: string
  gpu: string
  checks_total: number
  neon_ok: boolean
  astra_ok: boolean
  neon_geomean_speedup: number
  astra_geomean_speedup: number
  latency_ratio: number
  neon_weighted_sol_pct: number
  astra_weighted_sol_pct: number
  neon_peak_sol_pct: number
  astra_peak_sol_pct: number
  neon_peak_hbm_tbs: number
  astra_peak_hbm_tbs: number
  neon_peak_tc_tflops: number
  astra_peak_tc_tflops: number
  neon_shape_wins: number
  astra_shape_wins: number
  floor_unified_note: boolean
  shapes: ShapeBench[]
}

interface BenchDataset {
  gpu: string
  ours_label: string
  theirs_label: string
  notes: string[]
  tasks: TaskBench[]
}

const DATA = rawData as BenchDataset

type FilterKey = 'all' | 'qwen4' | 'deepseek' | 'prefill' | 'decode'
type OverviewMetric = 'sol' | 'speedup' | 'hbm' | 'tc'
type ShapeMetric = 'latency' | 'sol' | 'speedup'

function fmtLatency(ms: number): string {
  if (ms < 1) return `${(ms * 1000).toFixed(1)} µs`
  if (ms < 10) return `${ms.toFixed(3)} ms`
  if (ms < 100) return `${ms.toFixed(2)} ms`
  return `${ms.toFixed(1)} ms`
}

function fmtSpeedup(x: number): string {
  if (x >= 100) return `${x.toFixed(1)}×`
  if (x >= 10) return `${x.toFixed(2)}×`
  return `${x.toFixed(2)}×`
}

function fmtRatio(ratio: number): { text: string; winner: 'arc' | 'astra' | 'tie' } {
  if (Math.abs(ratio - 1) < 0.005) return { text: '1.00× (tie)', winner: 'tie' }
  if (ratio > 1) return { text: `Arc ${ratio.toFixed(2)}×`, winner: 'arc' }
  return { text: `Astra ${(1 / ratio).toFixed(2)}×`, winner: 'astra' }
}

function fmtPctDelta(ratio: number): string {
  const pct = (ratio - 1) * 100
  if (Math.abs(pct) < 0.5) return '0%'
  return pct > 0 ? `+${pct.toFixed(0)}%` : `${pct.toFixed(0)}%`
}

function geomean(xs: number[]): number {
  if (!xs.length) return 1
  return Math.exp(xs.reduce((s, v) => s + Math.log(Math.max(v, 1e-9)), 0) / xs.length)
}

function LegendRow() {
  return (
    <div className="row wrap gap-12" style={{ fontSize: 12.5 }}>
      <span className="row gap-6">
        <span style={{ width: 10, height: 10, borderRadius: 3, background: 'var(--arc)', display: 'inline-block' }} />
        <b style={{ fontWeight: 560 }}>{DATA.ours_label}</b>
      </span>
      <span className="row gap-6">
        <span style={{ width: 10, height: 10, borderRadius: 3, background: 'var(--violet)', display: 'inline-block' }} />
        <b style={{ fontWeight: 560 }}>{DATA.theirs_label}</b>
      </span>
    </div>
  )
}

function DivergingLatencyChart({
  tasks,
  selectedId,
  onSelect,
}: {
  tasks: TaskBench[]
  selectedId: string
  onSelect: (id: string) => void
}) {
  const maxLog = Math.max(
    Math.log(1.8),
    ...tasks.map((t) => Math.abs(Math.log(t.latency_ratio))),
  )
  return (
    <div className="stack gap-10">
      <div className="row between faint" style={{ fontSize: 11.5 }}>
        <span>← {DATA.theirs_label} faster</span>
        <span className="mono">1.00× parity</span>
        <span>{DATA.ours_label} faster →</span>
      </div>
      <div className="stack gap-8">
        {tasks.map((t) => {
          const lr = Math.log(t.latency_ratio)
          const halfPct = Math.min(48, (Math.abs(lr) / maxLog) * 48)
          const arcWins = t.latency_ratio >= 1
          const active = t.id === selectedId
          const { text, winner } = fmtRatio(t.latency_ratio)
          return (
            <button
              key={t.id}
              type="button"
              className={`bench-bar-row ${active ? 'on' : ''}`}
              onClick={() => onSelect(t.id)}
              title={`Click to inspect ${t.id} per-shape breakdown`}
            >
              <div className="bench-bar-lbl">
                <span className="bench-fam-tag">{t.family === 'qwen4' ? 'Q4' : 'DS'}</span>
                <span className="bench-name">{t.phase === 'prefill' ? 'Prefill' : 'Decode'} · {t.label}</span>
              </div>
              <div className="bench-div-track">
                <span className="bench-div-mid" />
                <span
                  className="bench-div-fill"
                  style={{
                    left: arcWins ? '50%' : `${50 - halfPct}%`,
                    width: `${Math.max(halfPct, 1.2)}%`,
                    background: arcWins ? 'var(--arc)' : 'var(--violet)',
                    borderRadius: arcWins ? '0 4px 4px 0' : '4px 0 0 4px',
                  }}
                />
              </div>
              <div
                className="tnum mono bench-bar-val"
                style={{
                  color: winner === 'arc' ? 'var(--arc-ink)' : winner === 'astra' ? 'var(--violet)' : 'var(--ink-2)',
                  fontWeight: 600,
                }}
              >
                {text}
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}

function PairedMetricChart({
  tasks,
  metric,
  selectedId,
  onSelect,
}: {
  tasks: TaskBench[]
  metric: OverviewMetric
  selectedId: string
  onSelect: (id: string) => void
}) {
  const getVals = (t: TaskBench): [number, number] => {
    if (metric === 'sol') return [t.neon_weighted_sol_pct, t.astra_weighted_sol_pct]
    if (metric === 'speedup') return [t.neon_geomean_speedup, t.astra_geomean_speedup]
    if (metric === 'hbm') return [t.neon_peak_hbm_tbs, t.astra_peak_hbm_tbs]
    return [t.neon_peak_tc_tflops, t.astra_peak_tc_tflops]
  }
  const allVals = tasks.flatMap((t) => getVals(t))
  const maxVal = metric === 'sol'
    ? Math.max(60, ...allVals)
    : metric === 'hbm'
      ? 4.8
      : Math.max(1, ...allVals)
  const logMax = Math.log10(Math.max(10, ...allVals)) + 0.15

  const toPct = (v: number): number => {
    if (v <= 0) return 0
    if (metric === 'speedup') return Math.min(100, Math.max(4, (Math.log10(Math.max(1, v)) / logMax) * 100))
    return Math.min(100, Math.max(2, (v / maxVal) * 100))
  }

  const fmtVal = (v: number): string => {
    if (metric === 'sol') return `${v.toFixed(1)}%`
    if (metric === 'speedup') return fmtSpeedup(v)
    if (metric === 'hbm') return `${v.toFixed(2)}`
    return `${v.toFixed(0)}`
  }

  const unitHint = metric === 'sol'
    ? 'Weighted H200 Speed-of-Light % (unified floor)'
    : metric === 'speedup'
      ? 'Weighted geomean speedup vs PyTorch reference (log10 scale)'
      : metric === 'hbm'
        ? 'Peak achieved HBM bandwidth (TB/s · H200 peak 4.8 TB/s)'
        : 'Peak achieved Tensor Core throughput (TFLOPS)'

  return (
    <div className="stack gap-10">
      <div className="faint" style={{ fontSize: 11.5 }}>{unitHint}</div>
      <div className="stack gap-8">
        {tasks.map((t) => {
          const [nv, av] = getVals(t)
          const active = t.id === selectedId
          return (
            <button
              key={t.id}
              type="button"
              className={`bench-pair-row ${active ? 'on' : ''}`}
              onClick={() => onSelect(t.id)}
            >
              <div className="bench-bar-lbl">
                <span className="bench-fam-tag">{t.family === 'qwen4' ? 'Q4' : 'DS'}</span>
                <span className="bench-name">{t.phase === 'prefill' ? 'Prefill' : 'Decode'} · {t.label}</span>
              </div>
              <div className="bench-pair-bars">
                <div className="bench-mini-bar">
                  <div className="bench-mini-track">
                    <span className="bench-mini-fill" style={{ width: `${toPct(nv)}%`, background: 'var(--arc)' }} />
                  </div>
                  <span className="tnum mono bench-mini-val" style={{ color: 'var(--arc-ink)' }}>{fmtVal(nv)}</span>
                </div>
                <div className="bench-mini-bar">
                  <div className="bench-mini-track">
                    <span className="bench-mini-fill" style={{ width: `${toPct(av)}%`, background: 'var(--violet)' }} />
                  </div>
                  <span className="tnum mono bench-mini-val" style={{ color: 'var(--violet)' }}>{fmtVal(av)}</span>
                </div>
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}

function TaskShapeBreakdown({
  task,
  shapeMetric,
  onShapeMetric,
}: {
  task: TaskBench
  shapeMetric: ShapeMetric
  onShapeMetric: (m: ShapeMetric) => void
}) {
  const maxVal = useMemo(() => {
    if (shapeMetric === 'sol') {
      return Math.max(50, ...task.shapes.flatMap((s) => [s.neon_sol_pct, s.astra_sol_pct]))
    }
    if (shapeMetric === 'speedup') {
      return Math.max(1, ...task.shapes.flatMap((s) => [s.neon_speedup, s.astra_speedup]))
    }
    return Math.max(1e-6, ...task.shapes.flatMap((s) => [s.neon_ms, s.astra_ms]))
  }, [task, shapeMetric])

  const ratioMeta = fmtRatio(task.latency_ratio)

  return (
    <div className="card">
      <div className="row between wrap gap-12" style={{ marginBottom: 16 }}>
        <div>
          <div className="row wrap gap-8">
            <span className="pill">{task.family_label}</span>
            <span className="pill outline">{task.phase}</span>
            <span
              className={`pill ${ratioMeta.winner === 'arc' ? 'arc' : ratioMeta.winner === 'astra' ? 'violet' : ''}`}
            >
              {ratioMeta.text} faster (weighted latency)
            </span>
            <span className="pill outline mono">{task.checks_total}/{task.checks_total} checks PASS</span>
          </div>
          <h3 style={{ marginTop: 10, fontSize: 19 }}>{task.id}</h3>
          <div className="muted" style={{ fontSize: 13, marginTop: 2 }}>{task.desc}</div>
        </div>
        <Seg
          size="sm"
          value={shapeMetric}
          onChange={onShapeMetric}
          options={[
            { value: 'latency', label: 'Latency (lower = better)' },
            { value: 'sol', label: 'H200 SoL %' },
            { value: 'speedup', label: 'Speedup vs Ref' },
          ]}
        />
      </div>

      {/* Per-shape visual bars */}
      <div className="stack gap-10" style={{ marginBottom: 20 }}>
        {task.shapes.map((s) => {
          const nVal = shapeMetric === 'latency' ? s.neon_ms : shapeMetric === 'sol' ? s.neon_sol_pct : s.neon_speedup
          const aVal = shapeMetric === 'latency' ? s.astra_ms : shapeMetric === 'sol' ? s.astra_sol_pct : s.astra_speedup
          const floorPct = shapeMetric === 'latency' ? Math.min(100, (s.floor_ms / maxVal) * 100) : null
          const nPct = Math.min(100, Math.max(2, (nVal / maxVal) * 100))
          const aPct = Math.min(100, Math.max(2, (aVal / maxVal) * 100))
          const fmt = (v: number) =>
            shapeMetric === 'latency' ? fmtLatency(v) : shapeMetric === 'sol' ? `${v.toFixed(1)}%` : fmtSpeedup(v)
          const r = fmtRatio(s.latency_ratio)
          return (
            <div key={s.name} className="bench-shape-row">
              <div className="bench-shape-meta">
                <span className="mono" style={{ fontWeight: 560, fontSize: 12.5 }}>{s.name}</span>
                <span className="faint mono" style={{ fontSize: 11 }}>w={s.weight}</span>
              </div>
              <div className="bench-pair-bars">
                <div className="bench-mini-bar">
                  <div className="bench-mini-track" style={{ position: 'relative' }}>
                    <span className="bench-mini-fill" style={{ width: `${nPct}%`, background: 'var(--arc)' }} />
                    {floorPct !== null && floorPct > 0.5 && (
                      <span
                        className="bench-floor-mark"
                        style={{ left: `${floorPct}%` }}
                        title={`H200 SoL floor: ${fmtLatency(s.floor_ms)}`}
                      />
                    )}
                  </div>
                  <span className="tnum mono bench-mini-val" style={{ color: 'var(--arc-ink)' }}>{fmt(nVal)}</span>
                </div>
                <div className="bench-mini-bar">
                  <div className="bench-mini-track" style={{ position: 'relative' }}>
                    <span className="bench-mini-fill" style={{ width: `${aPct}%`, background: 'var(--violet)' }} />
                    {floorPct !== null && floorPct > 0.5 && (
                      <span
                        className="bench-floor-mark"
                        style={{ left: `${floorPct}%` }}
                        title={`H200 SoL floor: ${fmtLatency(s.floor_ms)}`}
                      />
                    )}
                  </div>
                  <span className="tnum mono bench-mini-val" style={{ color: 'var(--violet)' }}>{fmt(aVal)}</span>
                </div>
              </div>
              <div
                className="tnum mono bench-shape-delta"
                style={{
                  color: r.winner === 'arc' ? 'var(--arc-ink)' : r.winner === 'astra' ? 'var(--violet)' : 'var(--ink-2)',
                }}
              >
                {r.text}
              </div>
            </div>
          )
        })}
        {shapeMetric === 'latency' && (
          <div className="faint" style={{ fontSize: 11.5 }}>
            Vertical tick inside each latency track marks the H200 Speed-of-Light floor (<span className="mono">floor_ms</span>).
          </div>
        )}
      </div>

      {/* Exact numbers table */}
      <div style={{ overflowX: 'auto' }}>
        <table className="tbl">
          <thead>
            <tr>
              <th>Shape</th>
              <th>Wt</th>
              <th>PyTorch Ref</th>
              <th>H200 Floor</th>
              <th>Arc Latency</th>
              <th>Astra Latency</th>
              <th>Delta (Astra/Arc)</th>
              <th>Arc Speedup</th>
              <th>Astra Speedup</th>
              <th>Arc SoL</th>
              <th>Astra SoL</th>
              <th>HBM (TB/s)</th>
              <th>TC (TFLOPS)</th>
            </tr>
          </thead>
          <tbody>
            {task.shapes.map((s) => {
              const r = fmtRatio(s.latency_ratio)
              const hbmStr = s.neon_hbm_tbs != null || s.astra_hbm_tbs != null
                ? `${s.neon_hbm_tbs?.toFixed(2) ?? '—'} / ${s.astra_hbm_tbs?.toFixed(2) ?? '—'}`
                : '—'
              const tcStr = s.neon_tc_tflops != null || s.astra_tc_tflops != null
                ? `${s.neon_tc_tflops?.toFixed(0) ?? '—'} / ${s.astra_tc_tflops?.toFixed(0) ?? '—'}`
                : '—'
              return (
                <tr key={s.name}>
                  <td className="mono">{s.name}</td>
                  <td className="tnum faint">{s.weight}</td>
                  <td className="tnum faint">{fmtLatency(s.ref_ms_neon)}</td>
                  <td className="tnum faint">{fmtLatency(s.floor_ms)}</td>
                  <td className="tnum" style={{ fontWeight: s.neon_ms <= s.astra_ms ? 640 : 450, color: s.neon_ms <= s.astra_ms ? 'var(--arc-ink)' : undefined }}>
                    {fmtLatency(s.neon_ms)}
                  </td>
                  <td className="tnum" style={{ fontWeight: s.astra_ms < s.neon_ms ? 640 : 450, color: s.astra_ms < s.neon_ms ? 'var(--violet)' : undefined }}>
                    {fmtLatency(s.astra_ms)}
                  </td>
                  <td
                    className="tnum mono"
                    style={{
                      fontWeight: 600,
                      color: r.winner === 'arc' ? 'var(--arc-ink)' : r.winner === 'astra' ? 'var(--violet)' : 'var(--ink-2)',
                    }}
                  >
                    {s.latency_ratio.toFixed(2)}× ({fmtPctDelta(s.latency_ratio)})
                  </td>
                  <td className="tnum">{fmtSpeedup(s.neon_speedup)}</td>
                  <td className="tnum">{fmtSpeedup(s.astra_speedup)}</td>
                  <td className="tnum" style={{ color: s.neon_sol_pct >= s.astra_sol_pct ? 'var(--arc-ink)' : undefined, fontWeight: s.neon_sol_pct >= s.astra_sol_pct ? 600 : 450 }}>
                    {s.neon_sol_pct.toFixed(1)}%
                  </td>
                  <td className="tnum" style={{ color: s.astra_sol_pct > s.neon_sol_pct ? 'var(--violet)' : undefined, fontWeight: s.astra_sol_pct > s.neon_sol_pct ? 600 : 450 }}>
                    {s.astra_sol_pct.toFixed(1)}%
                  </td>
                  <td className="tnum mono faint">{hbmStr}</td>
                  <td className="tnum mono faint">{tcStr}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      {task.floor_unified_note && (
        <div className="faint" style={{ fontSize: 11.5, marginTop: 10 }}>
          Unified H200 SoL floor applied to both solutions (Astra&apos;s standalone QSA evaluator omitted FP32 ops and reported{' '}
          {task.shapes.map((s) => `${s.astra_reported_sol_pct.toFixed(1)}%`).join(' / ')}).
        </div>
      )}
    </div>
  )
}

export function Benchmarks() {
  const [filter, setFilter] = useState<FilterKey>('all')
  const [overviewMetric, setOverviewMetric] = useState<OverviewMetric>('sol')
  const [shapeMetric, setShapeMetric] = useState<ShapeMetric>('latency')
  const [selectedId, setSelectedId] = useState<string>(DATA.tasks[0].id)
  const [showAllShapes, setShowAllShapes] = useState<boolean>(false)

  const filtered = useMemo(() => {
    return DATA.tasks.filter((t) => {
      if (filter === 'all') return true
      if (filter === 'qwen4' || filter === 'deepseek') return t.family === filter
      return t.phase === filter
    })
  }, [filter])

  const activeTask = useMemo(() => {
    return filtered.find((t) => t.id === selectedId) ?? filtered[0]
  }, [filtered, selectedId])

  const summary = useMemo(() => {
    const arcTaskWins = filtered.filter((t) => t.latency_ratio > 1).length
    const astraTaskWins = filtered.filter((t) => t.latency_ratio < 1).length
    const arcShapeWins = filtered.reduce((s, t) => s + t.neon_shape_wins, 0)
    const totalShapes = filtered.reduce((s, t) => s + t.shapes.length, 0)
    const gmRatio = geomean(filtered.map((t) => t.latency_ratio))
    const arcMeanSol = filtered.reduce((s, t) => s + t.neon_weighted_sol_pct, 0) / Math.max(1, filtered.length)
    const astraMeanSol = filtered.reduce((s, t) => s + t.astra_weighted_sol_pct, 0) / Math.max(1, filtered.length)
    const totalChecks = filtered.reduce((s, t) => s + t.checks_total, 0)
    const bothPass = filtered.every((t) => t.neon_ok && t.astra_ok)
    return {
      arcTaskWins,
      astraTaskWins,
      arcShapeWins,
      totalShapes,
      gmRatio,
      arcMeanSol,
      astraMeanSol,
      totalChecks,
      bothPass,
    }
  }, [filtered])

  const gmMeta = fmtRatio(summary.gmRatio)

  const selectAndScroll = (id: string) => {
    setSelectedId(id)
    setShowAllShapes(false)
    const el = document.getElementById('bench-detail')
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  return (
    <main className="page fadein">
      <div className="row between wrap gap-16" style={{ alignItems: 'flex-end' }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>
            H200 Kernel Benchmarks · {DATA.gpu}
          </div>
          <h1 style={{ marginTop: 6, fontSize: 'clamp(26px, 2.8vw, 34px)' }}>
            {DATA.ours_label} vs {DATA.theirs_label}
          </h1>
          <div className="muted" style={{ marginTop: 6, fontSize: 14 }}>
            8 single-GPU prefill &amp; decode kernels across Qwen4-35B-A3B and DeepSeek-V4.1 · 42 benchmark shapes · full-mode H200 verification.
          </div>
        </div>
        <div className="stack gap-8" style={{ alignItems: 'flex-end' }}>
          <LegendRow />
          <Seg
            size="sm"
            value={filter}
            onChange={(f) => {
              setFilter(f)
              const next = DATA.tasks.filter((t) =>
                f === 'all' ? true : f === 'qwen4' || f === 'deepseek' ? t.family === f : t.phase === f,
              )
              if (next.length && !next.some((t) => t.id === selectedId)) setSelectedId(next[0].id)
            }}
            options={[
              { value: 'all', label: 'All (8)' },
              { value: 'qwen4', label: 'Qwen4 (4)' },
              { value: 'deepseek', label: 'DeepSeek (4)' },
              { value: 'prefill', label: 'Prefill (4)' },
              { value: 'decode', label: 'Decode (4)' },
            ]}
          />
        </div>
      </div>

      {/* 4-KPI Summary Strip */}
      <div className="bench-kpi-strip" style={{ marginTop: 22 }}>
        <div className="card" style={{ padding: '16px 18px' }}>
          <div className="eyebrow">Latency wins</div>
          <div className="tnum" style={{ fontSize: 26, fontWeight: 640, marginTop: 4, color: 'var(--arc-ink)' }}>
            {summary.arcTaskWins} / {filtered.length}
            <span className="faint" style={{ fontSize: 13, fontWeight: 450, marginLeft: 8 }}>tasks</span>
          </div>
          <div className="faint tnum" style={{ fontSize: 12, marginTop: 2 }}>
            Shapes: Arc {summary.arcShapeWins}/{summary.totalShapes} · Astra {summary.totalShapes - summary.arcShapeWins}/{summary.totalShapes}
          </div>
        </div>

        <div className="card" style={{ padding: '16px 18px' }}>
          <div className="eyebrow">Geomean latency</div>
          <div
            className="tnum"
            style={{
              fontSize: 26,
              fontWeight: 640,
              marginTop: 4,
              color: gmMeta.winner === 'arc' ? 'var(--arc-ink)' : gmMeta.winner === 'astra' ? 'var(--violet)' : 'var(--ink)',
            }}
          >
            {gmMeta.text}
          </div>
          <div className="faint tnum" style={{ fontSize: 12, marginTop: 2 }}>
            Astra ms ÷ Arc ms = {summary.gmRatio.toFixed(3)}× across {filtered.length} tasks
          </div>
        </div>

        <div className="card" style={{ padding: '16px 18px' }}>
          <div className="eyebrow">Mean H200 SoL</div>
          <div className="tnum" style={{ fontSize: 26, fontWeight: 640, marginTop: 4 }}>
            <span style={{ color: 'var(--arc-ink)' }}>{summary.arcMeanSol.toFixed(1)}%</span>
            <span className="faint" style={{ fontSize: 14, fontWeight: 450, margin: '0 6px' }}>vs</span>
            <span style={{ color: 'var(--violet)' }}>{summary.astraMeanSol.toFixed(1)}%</span>
          </div>
          <div className="faint tnum" style={{ fontSize: 12, marginTop: 2 }}>
            Delta: {summary.arcMeanSol - summary.astraMeanSol >= 0 ? '+' : ''}{(summary.arcMeanSol - summary.astraMeanSol).toFixed(1)} pp (unified floor)
          </div>
        </div>

        <div className="card" style={{ padding: '16px 18px' }}>
          <div className="eyebrow">Correctness</div>
          <div className="tnum good" style={{ fontSize: 26, fontWeight: 640, marginTop: 4 }}>
            {summary.bothPass ? `${filtered.length} / ${filtered.length} PASS` : 'Check'}
          </div>
          <div className="faint tnum" style={{ fontSize: 12, marginTop: 2 }}>
            {summary.totalChecks} / {summary.totalChecks} edge + workload checks on both
          </div>
        </div>
      </div>

      {/* Overview Charts (2-col on desktop, 1-col on mobile) */}
      <div className="grid" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', marginTop: 20 }}>
        <div className="card">
          <div className="row between wrap gap-8" style={{ marginBottom: 14 }}>
            <div>
              <h3>Head-to-head latency ratio</h3>
              <div className="faint" style={{ fontSize: 12, marginTop: 2 }}>
                Shape-weighted geomean of direct GPU latency (Astra ms ÷ Arc ms)
              </div>
            </div>
          </div>
          <DivergingLatencyChart tasks={filtered} selectedId={activeTask.id} onSelect={selectAndScroll} />
        </div>

        <div className="card">
          <div className="row between wrap gap-8" style={{ marginBottom: 14 }}>
            <h3>Side-by-side metric</h3>
            <Seg
              size="sm"
              value={overviewMetric}
              onChange={setOverviewMetric}
              options={[
                { value: 'sol', label: 'SoL %' },
                { value: 'speedup', label: 'Speedup' },
                { value: 'hbm', label: 'HBM TB/s' },
                { value: 'tc', label: 'TC TFLOPS' },
              ]}
            />
          </div>
          <PairedMetricChart tasks={filtered} metric={overviewMetric} selectedId={activeTask.id} onSelect={selectAndScroll} />
        </div>
      </div>

      {/* All-8 Task Scorecard */}
      <section style={{ marginTop: 24 }}>
        <div className="card">
          <div className="row between wrap gap-12" style={{ marginBottom: 14 }}>
            <div>
              <h3>Task scorecard</h3>
              <div className="faint" style={{ fontSize: 12, marginTop: 2 }}>
                Click any row to inspect per-shape latency, SoL, HBM, and Tensor Core breakdowns below.
              </div>
            </div>
            <LegendRow />
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Kernel</th>
                  <th>Model</th>
                  <th>Phase</th>
                  <th>Head-to-Head Latency</th>
                  <th>Arc Speedup</th>
                  <th>Astra Speedup</th>
                  <th>Arc SoL</th>
                  <th>Astra SoL</th>
                  <th>Peak HBM (TB/s)</th>
                  <th>Peak TC (TFLOPS)</th>
                  <th>Shapes Won</th>
                  <th>Checks</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((t) => {
                  const r = fmtRatio(t.latency_ratio)
                  const selected = t.id === activeTask.id && !showAllShapes
                  return (
                    <tr
                      key={t.id}
                      onClick={() => selectAndScroll(t.id)}
                      style={{
                        cursor: 'pointer',
                        background: selected ? 'var(--arc-soft)' : undefined,
                      }}
                    >
                      <td style={{ fontWeight: 580 }}>{t.label}</td>
                      <td className="faint">{t.family === 'qwen4' ? 'Qwen4' : 'DeepSeek'}</td>
                      <td><span className="pill outline" style={{ height: 22, fontSize: 11.5 }}>{t.phase}</span></td>
                      <td
                        className="tnum mono"
                        style={{
                          fontWeight: 640,
                          color: r.winner === 'arc' ? 'var(--arc-ink)' : r.winner === 'astra' ? 'var(--violet)' : 'var(--ink-2)',
                        }}
                      >
                        {r.text} ({fmtPctDelta(t.latency_ratio)})
                      </td>
                      <td className="tnum" style={{ fontWeight: t.neon_geomean_speedup >= t.astra_geomean_speedup ? 640 : 450, color: t.neon_geomean_speedup >= t.astra_geomean_speedup ? 'var(--arc-ink)' : undefined }}>
                        {fmtSpeedup(t.neon_geomean_speedup)}
                      </td>
                      <td className="tnum" style={{ fontWeight: t.astra_geomean_speedup > t.neon_geomean_speedup ? 640 : 450, color: t.astra_geomean_speedup > t.neon_geomean_speedup ? 'var(--violet)' : undefined }}>
                        {fmtSpeedup(t.astra_geomean_speedup)}
                      </td>
                      <td className="tnum" style={{ fontWeight: t.neon_weighted_sol_pct >= t.astra_weighted_sol_pct ? 600 : 450, color: t.neon_weighted_sol_pct >= t.astra_weighted_sol_pct ? 'var(--arc-ink)' : undefined }}>
                        {t.neon_weighted_sol_pct.toFixed(1)}%
                      </td>
                      <td className="tnum" style={{ fontWeight: t.astra_weighted_sol_pct > t.neon_weighted_sol_pct ? 600 : 450, color: t.astra_weighted_sol_pct > t.neon_weighted_sol_pct ? 'var(--violet)' : undefined }}>
                        {t.astra_weighted_sol_pct.toFixed(1)}%
                      </td>
                      <td className="tnum mono faint">{t.neon_peak_hbm_tbs.toFixed(2)} / {t.astra_peak_hbm_tbs.toFixed(2)}</td>
                      <td className="tnum mono faint">{t.neon_peak_tc_tflops.toFixed(0)} / {t.astra_peak_tc_tflops.toFixed(0)}</td>
                      <td className="tnum mono">{t.neon_shape_wins}–{t.astra_shape_wins}</td>
                      <td className="tnum good">{t.checks_total}/{t.checks_total}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Per-Shape Breakdown */}
      <section id="bench-detail" style={{ marginTop: 28 }}>
        <div className="row between wrap gap-12" style={{ marginBottom: 14 }}>
          <div>
            <h2>Per-shape breakdown</h2>
          </div>
          <div className="row wrap gap-10">
            <Seg
              size="sm"
              value={showAllShapes ? 'all' : 'one'}
              onChange={(v) => setShowAllShapes(v === 'all')}
              options={[
                { value: 'one', label: 'Single kernel' },
                { value: 'all', label: `All ${filtered.length} kernels` },
              ]}
            />
          </div>
        </div>

        {!showAllShapes && (
          <div className="row wrap gap-6" style={{ marginBottom: 14 }}>
            {filtered.map((t) => {
              const on = t.id === activeTask.id
              const arcWins = t.latency_ratio >= 1
              return (
                <button
                  key={t.id}
                  type="button"
                  className={`pill ${on ? (arcWins ? 'arc' : 'violet') : 'outline'}`}
                  style={{ cursor: 'pointer', height: 30, padding: '0 12px' }}
                  onClick={() => setSelectedId(t.id)}
                >
                  <span>{t.family === 'qwen4' ? 'Q4' : 'DS'} · {t.phase === 'prefill' ? 'Prefill' : 'Decode'} {t.label}</span>
                  <span className="mono tnum" style={{ opacity: 0.85 }}>{t.latency_ratio.toFixed(2)}×</span>
                </button>
              )
            })}
          </div>
        )}

        <div className="stack gap-16">
          {(showAllShapes ? filtered : [activeTask]).map((t) => (
            <TaskShapeBreakdown
              key={t.id}
              task={t}
              shapeMetric={shapeMetric}
              onShapeMetric={setShapeMetric}
            />
          ))}
        </div>
      </section>

      {/* Short methodology notes */}
      <div className="card inset" style={{ marginTop: 24, padding: '14px 18px' }}>
        <div className="eyebrow" style={{ marginBottom: 6 }}>Evaluation notes</div>
        <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-2)', fontSize: 12.5, lineHeight: 1.6 }}>
          {DATA.notes.map((n, i) => <li key={i}>{n}</li>)}
        </ul>
      </div>
    </main>
  )
}
