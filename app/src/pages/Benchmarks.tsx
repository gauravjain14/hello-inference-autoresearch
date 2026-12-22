import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Disclosure } from '../components/ui'
import raw from '../data/kernelBenchmarks.json'
import './benchmarks.css'

/* Data: app/src/data/kernelBenchmarks.json, built by scripts/export_kernel_benchmarks.py
   from saved full-mode H200 result files, opmodel.py hardware models, run logs, and
   verified solution codebases across all agents. */

type AgentId = string
type BoundKind = 'memory' | 'compute' | 'interconnect'

interface ShapeHw {
  read_mb: number
  write_mb: number
  total_mb: number
  comm_mb: number
  comm_ops: number
  tc_bf16_gflop: number
  tc_fp8_gflop: number
  fp32_gflop: number
  tc_gflop: number
  total_gflop: number
  arith_intensity: number
  tc_arith_intensity: number
  ridge_ai: number
  eff_tc_peak_tflops: number
  eff_all_peak_tflops: number
  mem_floor_ms: number
  comp_floor_ms: number
  comm_floor_ms: number
}

interface ShapeResult {
  ms: number
  min_ms: number | null
  ref_ms: number
  speedup: number
  sol: number
  saved_floor_ms: number
  saved_sol: number
  hbm_tbs: number | null
  tflops: number | null
  eff_hbm_tbs: number | null
  hbm_pct: number
  eff_tflops: number | null
  eff_all_tflops: number
  tc_pct: number
}

interface Shape {
  name: string
  label: string
  weight: number
  floor_ms: number
  bound: BoundKind
  hw: ShapeHw
  results: Record<AgentId, ShapeResult>
  fastest: AgentId | null
  by: number
}

interface RunPoint {
  i: number
  mode: string
  score: number
}

interface RunMeta {
  elapsed_s: number | null
  budget_s: number | null
  evals: number | null
  ok_evals: number | null
  timed_out: boolean | null
  stopped_early_pct: number | null
  trajectory: RunPoint[]
}

interface AgentAnalysis {
  loc: number
  files: string[]
  stack: string[]
  run: RunMeta | null
  approach: string
  built: string[]
  strengths: string[]
  bottlenecks: string[]
  best_shape: { name: string; label: string; ms: number; sol: number; vs_other: number }
  weakest_shape: { name: string; label: string; ms: number; sol: number; vs_leader: number }
}

interface PrecisionStats {
  worst_mean_ratio: number | null
  worst_max_ratio: number | null
  worst_max_abs: number | null
  mean_limit: number | null
  max_limit: number | null
}

interface AgentResult {
  sol: number
  ms_geo: number
  score: number
  wins: number
  checks_passed: number
  measured: string | null
  source: string
  floor_recomputed: boolean
  peak_hbm_tbs: number
  peak_hbm_pct: number
  peak_tflops: number
  peak_sol: number
  precision: PrecisionStats
  analysis: AgentAnalysis
  repeats?: { runs: number; min: number; max: number; source: string }
  rerun?: { date: string; score: number; max_latency_diff_pct: number; ms_geo: number; ms: number[] }
}

interface DiagramTensor {
  name: string
  shape: string
  dtype: string
}

interface DiagramStage {
  id: string
  name: string
  op: string
  dtype: string
  resource: 'memory' | 'compute' | 'interconnect' | 'fusion'
  shard?: string
  bottleneck?: boolean
}

interface BenchDiagram {
  plain_english: string
  why_hard: string
  short_flow: string
  inputs: DiagramTensor[]
  stages: DiagramStage[]
  output: DiagramTensor
}

interface SpecLink {
  name: string
  url: string
}

interface SolutionLinks {
  url: string
  files: SpecLink[]
}

interface BenchSpec {
  entry: string
  arch: string
  overview: string
  why: string
  precision: string
  tolerance: {
    atol?: number
    rtol?: number
    mean_err_ratio?: number
    max_err_ratio?: number
  }
  reps?: number
  nearby_shapes?: number
  cuda_graph_safe?: boolean
  repo_url: string
  files: SpecLink[]
  solutions: Record<AgentId, SolutionLinks>
  prompt_md: string
  reference_py: string
}

interface Bench {
  id: string
  model: string
  phase: string
  gpus: string
  title: string
  blurb: string
  checks: number
  dominant_bound: 'memory' | 'compute' | 'mixed' | 'multi-gpu'
  diagram: BenchDiagram
  spec?: BenchSpec
  agents: Record<AgentId, AgentResult>
  fastest: AgentId | null
  by: number
  notes: string[]
  shapes: Shape[]
}

interface AgentProfile {
  style: string
  tagline: string
  strength: string
  bottleneck: string
}

interface Dataset {
  hardware: string
  repo?: string
  rates: { hbm_tbs: number; bf16_tflops: number; fp8_tflops: number; fp32_tflops: number; nvlink_tbs: number; nvlink_lat_us: number }
  agents: { id: AgentId; name: string }[]
  agent_profiles: Record<AgentId, AgentProfile>
  models: Record<string, { name: string; detail: string }>
  benchmarks: Bench[]
}

const D = raw as unknown as Dataset
const AGENTS = D.agents
const IDS = AGENTS.map((a) => a.id)
const NAME: Record<AgentId, string> = Object.fromEntries(AGENTS.map((a) => [a.id, a.name]))
const SHORT_NAME: Record<AgentId, string> = { neon: 'Neon', astra: 'Astra', ds41f: 'DeepSeek' }
const SLOT: Record<AgentId, number> = Object.fromEntries(AGENTS.map((a, i) => [a.id, i]))
const MODEL_IDS = [...new Set(D.benchmarks.map((b) => b.model))]

/* ── Formatting & math ─────────────────────────────────────────────── */

const fmtPct = (v: number) => `${v.toFixed(1)}%`
const fmtX = (v: number) => `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)}×`

function fmtMs(ms: number): string {
  const us = ms * 1000
  if (us < 10) return `${us.toFixed(2)}\u00a0µs`
  if (us < 1000) return `${us.toFixed(1)}\u00a0µs`
  return `${ms.toFixed(2)}\u00a0ms`
}

function fmtDur(sec: number | null | undefined): string {
  if (sec == null) return '—'
  const m = sec / 60
  if (m >= 120) return `${(m / 60).toFixed(1)}h`
  return `${m.toFixed(1)}m`
}

function fmtBytesMB(mb: number): string {
  if (mb >= 1000) return `${(mb / 1000).toFixed(2)} GB`
  if (mb >= 10) return `${mb.toFixed(0)} MB`
  return `${mb.toFixed(1)} MB`
}

function fmtFlopG(gf: number): string {
  if (gf >= 1000) return `${(gf / 1000).toFixed(2)} TF`
  if (gf >= 10) return `${gf.toFixed(0)} GF`
  if (gf >= 1) return `${gf.toFixed(1)} GF`
  return `${(gf * 1000).toFixed(0)} MF`
}

function fmtTbs(v: number | null | undefined): string {
  if (v == null) return '—'
  if (v < 0.1) return `${(v * 1000).toFixed(0)} GB/s`
  return `${v.toFixed(2)} TB/s`
}

function fmtTflops(v: number | null | undefined): string {
  if (v == null) return '—'
  if (v >= 100) return `${v.toFixed(0)} TF/s`
  if (v >= 10) return `${v.toFixed(1)} TF/s`
  return `${v.toFixed(2)} TF/s`
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
function fmtDate(iso: string): string {
  const [y, m, d] = iso.split('-').map(Number)
  return `${MONTHS[m - 1]} ${d}, ${y}`
}

const geomean = (xs: number[]) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length)
const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0)
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`
const presentIds = (b: Bench) => IDS.filter((g) => g in b.agents)
const LATEST = D.benchmarks.flatMap((b) => IDS.map((g) => b.agents[g]?.measured)).filter(Boolean).sort().pop() as string
const N_SHAPES = sum(D.benchmarks.map((b) => b.shapes.length))

const BOUND_LABEL: Record<BoundKind, string> = {
  memory: 'HBM Memory',
  compute: 'Tensor Cores',
  interconnect: 'NVLink',
}

const DOM_BOUND_LABEL: Record<Bench['dominant_bound'], string> = {
  memory: 'Memory-bound (HBM)',
  compute: 'Compute-bound (TC)',
  mixed: 'Mixed Mem + Compute',
  'multi-gpu': '4× H200 TP4 + EP4',
}

const RES_LABEL: Record<DiagramStage['resource'], string> = {
  memory: 'HBM Bandwidth',
  compute: 'Tensor Cores',
  interconnect: 'NVLink Sync',
  fusion: 'Fused Stage',
}

/* ── Routing: #/benchmarks[?model=…] and #/benchmarks/<model>/<task>[?shape=…] ── */

function useBenchRoute() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const f = () => setHash(location.hash)
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  const [path, query] = hash.replace(/^#/, '').split('?')
  const id = decodeURIComponent(path.replace(/^\/benchmarks\/?/, ''))
  const params = new URLSearchParams(query ?? '')
  return {
    bench: D.benchmarks.find((b) => b.id === id) ?? null,
    model: params.get('model'),
    shape: params.get('shape'),
  }
}

/* ── Shared small primitives ───────────────────────────────────────── */

function Swatch({ id }: { id: AgentId }) {
  return <i className={`kb-sw a${SLOT[id]}`} aria-hidden="true" />
}

function BoundBadge({ kind, label }: { kind: 'memory' | 'compute' | 'interconnect' | 'mixed' | 'multi-gpu' | 'fusion'; label?: string }) {
  return <span className={`kb-bbadge b-${kind}`}>{label ?? kind}</span>
}

function csvCell(v: unknown): string {
  const s = v == null ? '' : String(v)
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

function downloadCsv(benches: Bench[], filename: string) {
  const head = [
    'benchmark', 'model', 'gpus', 'shape', 'description', 'weight',
    'compulsory_mb', 'compulsory_gflop', 'arith_intensity_flop_per_b',
    'floor_ms', 'mem_floor_ms', 'comp_floor_ms', 'comm_floor_ms', 'limit',
  ]
  for (const g of IDS) head.push(`${g}_ms`, `${g}_pytorch_ms`, `${g}_speedup`, `${g}_sol_pct`, `${g}_hbm_tbs`, `${g}_tc_tflops`)
  head.push('fastest', 'faster_by')
  const lines = [head.join(',')]
  for (const b of benches) {
    for (const s of b.shapes) {
      const row: unknown[] = [
        b.id, D.models[b.model].name, b.gpus, s.name, s.label, s.weight,
        s.hw.total_mb, s.hw.total_gflop, s.hw.arith_intensity,
        s.floor_ms.toFixed(5), s.hw.mem_floor_ms, s.hw.comp_floor_ms, s.hw.comm_floor_ms, BOUND_LABEL[s.bound],
      ]
      for (const g of IDS) {
        const sr = s.results[g]
        if (sr) row.push(sr.ms, sr.ref_ms, sr.speedup.toFixed(3), sr.sol.toFixed(2), sr.eff_hbm_tbs ?? '', sr.eff_tflops ?? '')
        else row.push('', '', '', '', '', '')
      }
      row.push(s.fastest ? NAME[s.fastest] : 'tie', s.by.toFixed(4))
      lines.push(row.map(csvCell).join(','))
    }
  }
  const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function DownloadButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" className="kb-dl" onClick={onClick} title="Download full GPU telemetry CSV" aria-label="Download CSV">
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 2v8m0 0L4.8 6.8M8 10l3.2-3.2M3 13h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      CSV
    </button>
  )
}

function sourceUrl(source: string): string | null {
  if (!D.repo) return null
  const prefix = 'inference-and-kernels-bench/'
  if (!source.startsWith(prefix)) return null
  return `${D.repo}/blob/main/${source.slice(prefix.length)}`
}

/* ── Overview: H200 Interactive Roofline Chart ─────────────────────── */

interface RoofPoint {
  benchId: string
  benchTitle: string
  modelName: string
  shapeName: string
  shapeLabel: string
  agentId: AgentId
  ai: number
  perf: number
  sol: number
  ms: number
  hbm: number | null
  tflops: number | null
  bound: BoundKind
  isWinner: boolean
}

function RooflineExplorer({ benches }: { benches: Bench[] }) {
  const [focus, setFocus] = useState<AgentId | 'all'>('all')
  const [hover, setHover] = useState<RoofPoint | null>(null)

  const points: RoofPoint[] = useMemo(() => {
    const out: RoofPoint[] = []
    for (const b of benches) {
      for (const s of b.shapes) {
        if (s.hw.arith_intensity <= 0) continue
        for (const g of presentIds(b)) {
          const r = s.results[g]
          if (!r || r.eff_all_tflops <= 0) continue
          out.push({
            benchId: b.id,
            benchTitle: b.title,
            modelName: D.models[b.model].name,
            shapeName: s.name,
            shapeLabel: s.label,
            agentId: g,
            ai: s.hw.arith_intensity,
            perf: r.eff_all_tflops,
            sol: r.sol,
            ms: r.ms,
            hbm: r.eff_hbm_tbs,
            tflops: r.eff_tflops,
            bound: s.bound,
            isWinner: s.fastest === g,
          })
        }
      }
    }
    return out
  }, [benches])

  // Log-log scales
  const W = 860
  const H = 310
  const pad = { l: 64, r: 28, t: 24, b: 44 }
  const pw = W - pad.l - pad.r
  const ph = H - pad.t - pad.b
  const minAi = 0.6
  const maxAi = 30000
  const minPerf = 0.5
  const maxPerf = 2000

  const xOf = (ai: number) => pad.l + ((Math.log10(Math.max(minAi, Math.min(maxAi, ai))) - Math.log10(minAi)) / (Math.log10(maxAi) - Math.log10(minAi))) * pw
  const yOf = (tf: number) => pad.t + ph - ((Math.log10(Math.max(minPerf, Math.min(maxPerf, tf))) - Math.log10(minPerf)) / (Math.log10(maxPerf) - Math.log10(minPerf))) * ph

  const hbm = D.rates.hbm_tbs // 4.36 TB/s
  const bf16 = D.rates.bf16_tflops // 777.7
  const fp8 = D.rates.fp8_tflops // 1417.0
  const ridgeBf16 = bf16 / hbm // 178.4 FLOP/B
  const ridgeFp8 = fp8 / hbm // 325.0 FLOP/B

  const fp8RoofPath = `M ${xOf(minAi).toFixed(1)} ${yOf(minAi * hbm).toFixed(1)} L ${xOf(ridgeFp8).toFixed(1)} ${yOf(fp8).toFixed(1)} L ${xOf(maxAi).toFixed(1)} ${yOf(fp8).toFixed(1)}`
  const bf16RoofPath = `M ${xOf(ridgeBf16).toFixed(1)} ${yOf(bf16).toFixed(1)} L ${xOf(maxAi).toFixed(1)} ${yOf(bf16).toFixed(1)}`

  const xTicks = [1, 10, 100, 1000, 10000]
  const yTicks = [1, 10, 100, 1000]

  const visible = useMemo(() => {
    const base = focus === 'all' ? points : points.filter((p) => p.agentId === focus)
    // Draw non-winners first so winning points always sit cleanly on top for hover/click.
    return [...base].sort((a, b) => Number(a.isWinner) - Number(b.isWinner))
  }, [points, focus])

  return (
    <section className="card kb-card kb-roof-card">
      <div className="kb-card-head">
        <div>
          <div className="kb-kicker">NVIDIA H200 Roofline · All {benches.length} Workloads</div>
          <h2>H200 hardware ceiling &amp; regime map</h2>
          <p>
            Compulsory arithmetic intensity (FLOP/B) vs achieved throughput across every shape. Click any point to inspect that kernel.
          </p>
        </div>
        <div className="kb-tools">
          <div className="seg sm" role="group" aria-label="Highlight agent on roofline">
            <button type="button" className={focus === 'all' ? 'on' : ''} aria-pressed={focus === 'all'} onClick={() => setFocus('all')}>
              All agents
            </button>
            {AGENTS.map((a) => (
              <button key={a.id} type="button" className={focus === a.id ? 'on' : ''} aria-pressed={focus === a.id} onClick={() => setFocus(a.id)}>
                <Swatch id={a.id} />
                {SHORT_NAME[a.id] ?? a.name}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="kb-roof-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} className="kb-roof-svg" role="img" aria-label="NVIDIA H200 Roofline chart across all benchmark shapes">
          {/* Shaded Memory vs Compute zones */}
          <rect x={pad.l} y={pad.t} width={xOf(ridgeBf16) - pad.l} height={ph} className="kb-roof-zmem" />
          <rect x={xOf(ridgeBf16)} y={pad.t} width={pad.l + pw - xOf(ridgeBf16)} height={ph} className="kb-roof-zcomp" />

          {/* Grid lines */}
          {xTicks.map((t) => (
            <g key={`x-${t}`}>
              <line x1={xOf(t)} y1={pad.t} x2={xOf(t)} y2={pad.t + ph} className="kb-roof-grid" />
              <text x={xOf(t)} y={pad.t + ph + 18} textAnchor="middle" className="kb-roof-tick">
                {t >= 1000 ? `${t / 1000}K` : t}
              </text>
            </g>
          ))}
          {yTicks.map((t) => (
            <g key={`y-${t}`}>
              <line x1={pad.l} y1={yOf(t)} x2={pad.l + pw} y2={yOf(t)} className="kb-roof-grid" />
              <text x={pad.l - 10} y={yOf(t) + 4} textAnchor="end" className="kb-roof-tick">
                {t >= 1000 ? '1,000' : t}
              </text>
            </g>
          ))}

          {/* Ridge divider */}
          <line x1={xOf(ridgeBf16)} y1={pad.t} x2={xOf(ridgeBf16)} y2={pad.t + ph} className="kb-roof-ridge" />
          <text x={pad.l + 10} y={pad.t + 18} className="kb-roof-zone-lbl mem">HBM MEMORY-BOUND (4.36 TB/s)</text>
          <text x={xOf(maxAi) - 6} y={pad.t + ph - 10} textAnchor="end" className="kb-roof-zone-lbl comp">TENSOR CORE COMPUTE-BOUND</text>

          {/* Hardware ceiling lines */}
          <path d={fp8RoofPath} className="kb-roof-line fp8" />
          <path d={bf16RoofPath} className="kb-roof-line bf16" />
          <text x={xOf(maxAi) - 4} y={yOf(fp8) - 6} textAnchor="end" className="kb-roof-cap fp8">FP8 Peak · 1,417 TF/s</text>
          <text x={xOf(maxAi) - 4} y={yOf(bf16) - 6} textAnchor="end" className="kb-roof-cap bf16">BF16 Peak · 778 TF/s</text>

          {/* Axes labels */}
          <text x={pad.l + pw / 2} y={H - 6} textAnchor="middle" className="kb-roof-axis">
            Arithmetic Intensity (FLOPs / byte of compulsory HBM traffic, log scale)
          </text>
          <text x={16} y={pad.t + ph / 2} textAnchor="middle" transform={`rotate(-90 16 ${pad.t + ph / 2})`} className="kb-roof-axis">
            Achieved TFLOP/s (log)
          </text>

          {/* Data points */}
          {visible.map((p) => {
            const active = hover?.benchId === p.benchId && hover?.shapeName === p.shapeName && hover?.agentId === p.agentId
            const r = active ? 7 : p.isWinner ? 5.2 : 3.8
            return (
              <circle
                key={`${p.benchId}-${p.shapeName}-${p.agentId}`}
                cx={xOf(p.ai)}
                cy={yOf(p.perf)}
                r={r}
                className={`kb-roof-pt a${SLOT[p.agentId]} ${p.isWinner ? 'win' : 'sub'} ${active ? 'act' : ''}`}
                onMouseEnter={() => setHover(p)}
                onFocus={() => setHover(p)}
                onClick={() => {
                  location.hash = `#/benchmarks/${p.benchId}?shape=${encodeURIComponent(p.shapeName)}`
                }}
              />
            )
          })}
        </svg>

        {/* Live inspection bar under chart (never floats awkwardly over dots on mobile) */}
        <div className="kb-roof-hud">
          {hover ? (
            <>
              <div className="kb-roof-hud-main">
                <Swatch id={hover.agentId} />
                <b>{NAME[hover.agentId]}</b>
                <span className="kb-dot-sep">·</span>
                <span>{hover.modelName} / {hover.benchTitle}</span>
                <span className="kb-dot-sep">·</span>
                <span className="mono">{hover.shapeName}</span>
                {hover.isWinner && <span className="kb-win-tag">Winner</span>}
              </div>
              <div className="kb-roof-hud-nums tnum">
                <span>Latency <b>{fmtMs(hover.ms)}</b></span>
                <span>HBM <b>{fmtTbs(hover.hbm)}</b></span>
                <span>TC <b>{fmtTflops(hover.tflops)}</b></span>
                <span>AI <b>{hover.ai.toFixed(1)} FLOP/B</b></span>
                <span>SoL <b>{fmtPct(hover.sol)}</b></span>
              </div>
            </>
          ) : (
            <div className="kb-roof-hud-hint">
              Hover a point for HBM TB/s, Tensor Core TF/s, and % SoL · Solid dots = shape winner · Click to open shape profiler.
            </div>
          )}
        </div>
      </div>

      {/* Compact H200 Hardware Ceiling Spec Bar */}
      <div className="kb-primer">
        <div className="kb-primer-item">
          <div className="kb-primer-h"><BoundBadge kind="memory" label="HBM3e · 4.36 TB/s" /></div>
          <p>Caps low-AI decode &amp; small-batch shapes where weights and KV pages stream once per token.</p>
        </div>
        <div className="kb-primer-item">
          <div className="kb-primer-h"><BoundBadge kind="compute" label="Tensor Cores · 778 / 1,417 TF" /></div>
          <p>Caps high-AI prefill shapes (BF16 778 TF/s · FP8 1,417 TF/s) where weights amortize across tokens.</p>
        </div>
        <div className="kb-primer-item">
          <div className="kb-primer-h"><BoundBadge kind="interconnect" label="Speed of Light (SoL %)" /></div>
          <p>H200 hardware floor ÷ measured latency. Gap to 100% equals remaining optimization headroom.</p>
        </div>
      </div>
    </section>
  )
}

/* ── Overview Page ─────────────────────────────────────────────────── */

function Overview({ initialModel }: { initialModel: string | null }) {
  const [model, setModel] = useState<string | null>(initialModel && MODEL_IDS.includes(initialModel) ? initialModel : null)
  const [regime, setRegime] = useState<'all' | 'prefill' | 'decode' | 'multi'>('all')
  const [view, setView] = useState<'cards' | 'table'>('cards')

  const pickModel = (m: string | null) => {
    setModel(m)
    history.replaceState(null, '', m ? `#/benchmarks?model=${m}` : '#/benchmarks')
  }

  const benches = useMemo(() => {
    return D.benchmarks.filter((b) => {
      if (model && b.model !== model) return false
      if (regime === 'prefill') return b.phase === 'Prefill'
      if (regime === 'decode') return b.phase === 'Decode'
      if (regime === 'multi') return b.gpus.includes('4×') && !b.gpus.startsWith('1 of')
      return true
    })
  }, [model, regime])

  const standings = useMemo(() => {
    return IDS.filter((g) => benches.some((b) => g in b.agents))
      .map((g) => {
        const mine = benches.filter((b) => g in b.agents)
        const geoSol = geomean(mine.map((b) => b.agents[g].sol))
        const geoScore = geomean(mine.map((b) => b.agents[g].score))
        const peakHbm = Math.max(...mine.map((b) => b.agents[g].peak_hbm_tbs))
        const peakTf = Math.max(...mine.map((b) => b.agents[g].peak_tflops))
        return {
          id: g,
          latKey: 100 / geoSol,
          sol: geoSol,
          score: geoScore,
          benchWins: mine.filter((b) => b.fastest === g).length,
          benchTotal: mine.length,
          shapeWins: sum(mine.map((b) => b.shapes.filter((s) => s.fastest === g).length)),
          shapeTotal: sum(mine.map((b) => b.shapes.length)),
          checks: sum(mine.map((b) => b.agents[g].checks_passed)),
          checksTotal: sum(mine.map((b) => b.checks)),
          peakHbm,
          peakTf,
        }
      })
      .sort((a, b) => a.latKey - b.latKey)
  }, [benches])

  const nShapes = sum(benches.map((b) => b.shapes.length))

  return (
    <>
      <header className="kb-head">
        <div className="eyebrow">Benchmarks · {D.hardware} · GPU Hardware Profiler</div>
        <h1>Inference &amp; Kernels Bench</h1>
        <p className="kb-lede">
          Production inference kernels on NVIDIA H200 — operator pipelines, HBM3e &amp; Tensor Core roofline utilization, and model-by-model optimization analysis.
        </p>
        <div className="kb-meta">
          <span>{plural(D.benchmarks.length, 'benchmark')}</span>
          <span>{N_SHAPES} production shapes</span>
          <span>3 autonomous coding models</span>
          <span>Updated {fmtDate(LATEST)}</span>
          {D.repo && (
            <a href={D.repo} target="_blank" rel="noreferrer" className="kb-linkbtn">
              Suite &amp; Solutions on GitHub ↗
            </a>
          )}
        </div>
      </header>

      {/* Filter Bar */}
      <div className="kb-filterbar">
        <div className="kb-filter-group">
          <span className="kb-filter-l">Model</span>
          <div className="seg sm" role="group" aria-label="Filter by model">
            <button type="button" className={!model ? 'on' : ''} aria-pressed={!model} onClick={() => pickModel(null)}>
              All <span className="kb-count">{D.benchmarks.length}</span>
            </button>
            {MODEL_IDS.map((m) => (
              <button key={m} type="button" className={model === m ? 'on' : ''} aria-pressed={model === m} onClick={() => pickModel(m)}>
                {D.models[m].name} <span className="kb-count">{D.benchmarks.filter((b) => b.model === m).length}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="kb-filter-group">
          <span className="kb-filter-l">Regime</span>
          <div className="seg sm" role="group" aria-label="Filter by serving regime">
            {([
              ['all', 'All'],
              ['prefill', 'Prefill'],
              ['decode', 'Decode'],
              ['multi', '4× H200'],
            ] as const).map(([k, lbl]) => (
              <button key={k} type="button" className={regime === k ? 'on' : ''} aria-pressed={regime === k} onClick={() => setRegime(k)}>
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Executive 3-Model Comparison Profile Cards */}
      <section className="kb-profiles" aria-label="Overall model standings and engineering profiles">
        {standings.map((st, idx) => {
          const prof = D.agent_profiles[st.id]
          return (
            <article key={st.id} className={`card kb-prof a${SLOT[st.id]}`}>
              <div className="kb-prof-top">
                <div className="kb-prof-who">
                  <span className="kb-rank-pill tnum">#{idx + 1}</span>
                  <Swatch id={st.id} />
                  <h3>{NAME[st.id]}</h3>
                </div>
                <span className="kb-style-tag">{prof.style}</span>
              </div>

              <div className="kb-prof-kpis tnum">
                <div className="kb-kpi">
                  <span className="kb-kpi-v">{fmtX(st.score)}</span>
                  <span className="kb-kpi-l">Speedup</span>
                </div>
                <div className="kb-kpi">
                  <span className="kb-kpi-v">{fmtPct(st.sol)}</span>
                  <span className="kb-kpi-l">H200 SoL</span>
                </div>
                <div className="kb-kpi">
                  <span className="kb-kpi-v">{st.benchWins}/{st.benchTotal}</span>
                  <span className="kb-kpi-l">Benches</span>
                </div>
                <div className="kb-kpi">
                  <span className="kb-kpi-v">{st.shapeWins}/{st.shapeTotal}</span>
                  <span className="kb-kpi-l">Shapes</span>
                </div>
              </div>

              <div className="kb-prof-hw tnum">
                <span>Peak HBM <b>{fmtTbs(st.peakHbm)}</b> ({Math.round((100 * st.peakHbm) / D.rates.hbm_tbs)}%)</span>
                <span>Peak TC <b>{fmtTflops(st.peakTf)}</b></span>
                <span className="good">Checks <b>{st.checks}/{st.checksTotal}</b></span>
              </div>

              <div className="kb-prof-notes">
                <div className="kb-note-row good-row">
                  <span className="kb-note-tag">Strength</span>
                  <p>{renderInline(prof.strength)}</p>
                </div>
                <div className="kb-note-row warn-row">
                  <span className="kb-note-tag">Bottleneck</span>
                  <p>{renderInline(prof.bottleneck)}</p>
                </div>
              </div>
            </article>
          )
        })}
      </section>

      {/* Interactive H200 Roofline Explorer */}
      {benches.length > 0 && <RooflineExplorer benches={benches} />}

      {/* Benchmark Explorer Grid / Matrix */}
      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <div className="kb-kicker">Benchmark Catalog · {plural(benches.length, 'workload')} · {nShapes} shapes</div>
            <h2>Workloads &amp; speedups</h2>
            <p>
              Op pipeline, dominant H200 limiter, peak hardware throughput, and speedup over PyTorch. Select a workload for its GPU profiler.
            </p>
          </div>
          <div className="kb-tools">
            <div className="kb-tools-row">
              <div className="seg sm" role="group" aria-label="View mode">
                <button type="button" className={view === 'cards' ? 'on' : ''} aria-pressed={view === 'cards'} onClick={() => setView('cards')}>
                  Cards
                </button>
                <button type="button" className={view === 'table' ? 'on' : ''} aria-pressed={view === 'table'} onClick={() => setView('table')}>
                  Matrix
                </button>
              </div>
              <DownloadButton onClick={() => downloadCsv(benches, model ? `h200-benchmarks-${model}.csv` : 'h200-benchmarks.csv')} />
            </div>
          </div>
        </div>

        {benches.length === 0 ? (
          <div className="kb-empty">No benchmarks match this model and regime filter.</div>
        ) : view === 'cards' ? (
          <div className="kb-catalog">
            {MODEL_IDS.filter((m) => benches.some((b) => b.model === m)).map((m) => (
              <div key={m} className="kb-pgroup">
                <div className="kb-group">
                  <h3>{D.models[m].name}</h3>
                  <span>{D.models[m].detail}</span>
                </div>
                <div className="kb-bgrid">
                  {benches
                    .filter((b) => b.model === m)
                    .map((b) => {
                      const bIds = presentIds(b)
                      const maxScore = Math.max(...bIds.map((g) => b.agents[g].score))
                      const bestHbm = Math.max(...bIds.map((g) => b.agents[g].peak_hbm_tbs))
                      const bestTf = Math.max(...bIds.map((g) => b.agents[g].peak_tflops))
                      const bestSol = Math.max(...bIds.map((g) => b.agents[g].sol))
                      return (
                        <a key={b.id} href={`#/benchmarks/${b.id}`} className="kb-bcard">
                          <div className="kb-bcard-top">
                            <div>
                              <div className="kb-bcard-eyebrow">{b.phase} · {b.gpus} · {b.shapes.length} shapes</div>
                              <h4>{b.title}</h4>
                            </div>
                            <BoundBadge kind={b.dominant_bound} label={DOM_BOUND_LABEL[b.dominant_bound]} />
                          </div>

                          <div className="kb-flow-mini" title={b.diagram.short_flow}>
                            {b.diagram.short_flow}
                          </div>

                          <p className="kb-bcard-desc">{b.diagram.plain_english}</p>

                          <div className="kb-hw-strip tnum">
                            <span>Best SoL <b>{fmtPct(bestSol)}</b></span>
                            <span>Peak HBM <b>{fmtTbs(bestHbm)}</b></span>
                            <span>Peak TC <b>{fmtTflops(bestTf)}</b></span>
                          </div>

                          <div className="kb-pbars">
                            {bIds.map((g) => {
                              const ag = b.agents[g]
                              return (
                                <div key={g} className="kb-prow">
                                  <span className="kb-pname">
                                    <Swatch id={g} />
                                    {SHORT_NAME[g] ?? NAME[g]}
                                  </span>
                                  <span className="kb-ptrack">
                                    <span className={`kb-bar a${SLOT[g]}`} style={{ width: `${(100 * ag.score) / maxScore}%` }}>
                                      <span className="kb-val tnum">
                                        {fmtX(ag.score)}
                                        <small> · {fmtPct(ag.sol)} SoL</small>
                                      </span>
                                    </span>
                                  </span>
                                </div>
                              )
                            })}
                          </div>

                          <div className="kb-bcard-foot">
                            <div className="kb-plead-inline">
                              {b.fastest ? (
                                <>
                                  <Swatch id={b.fastest} />
                                  <b>{NAME[b.fastest]}</b>
                                  <span className="tnum">{fmtX(b.by)} faster</span>
                                </>
                              ) : (
                                <b>Tied</b>
                              )}
                            </div>
                            <span className="kb-explore-cta">Inspect GPU &amp; code →</span>
                          </div>
                        </a>
                      )
                    })}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="kb-scroll">
            <table className="kb-table">
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>Model</th>
                  <th>Limiter</th>
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      {SHORT_NAME[g] ?? NAME[g]}
                      <small>speedup · SoL%</small>
                    </th>
                  ))}
                  <th className="num">Peak HBM<small>of 4.36 TB/s</small></th>
                  <th className="num">Peak TC<small>TFLOP/s</small></th>
                  <th>Winner</th>
                </tr>
              </thead>
              <tbody>
                {benches.map((b) => {
                  const bIds = presentIds(b)
                  const peakHbm = Math.max(...bIds.map((g) => b.agents[g].peak_hbm_tbs))
                  const peakTf = Math.max(...bIds.map((g) => b.agents[g].peak_tflops))
                  return (
                    <tr key={b.id}>
                      <td>
                        <a href={`#/benchmarks/${b.id}`} className="kb-tlink">{b.title}</a>
                        <div className="kb-sub">{b.phase} · {b.gpus}</div>
                      </td>
                      <td>{D.models[b.model].name}</td>
                      <td><BoundBadge kind={b.dominant_bound} label={DOM_BOUND_LABEL[b.dominant_bound]} /></td>
                      {IDS.map((g) => (
                        <td key={g} className="num tnum">
                          {b.agents[g] ? (
                            <>
                              <b>{fmtX(b.agents[g].score)}</b>
                              <div className="kb-sub">{fmtPct(b.agents[g].sol)} SoL</div>
                            </>
                          ) : '—'}
                        </td>
                      ))}
                      <td className="num tnum">{fmtTbs(peakHbm)}</td>
                      <td className="num tnum">{fmtTflops(peakTf)}</td>
                      <td>
                        {b.fastest ? (
                          <span className="kb-agent">
                            <Swatch id={b.fastest} />
                            {SHORT_NAME[b.fastest]} <span className="kb-of tnum">({fmtX(b.by)})</span>
                          </span>
                        ) : 'Tie'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <Methodology />

      <section className="kb-sources">
        <Disclosure summary={<span>Saved result files ({sum(D.benchmarks.map((b) => presentIds(b).length))})</span>}>
          <ul className="kb-files">
            {D.benchmarks.map((b) =>
              presentIds(b).map((g) => {
                const url = sourceUrl(b.agents[g].source)
                return (
                  <li key={`${b.id}-${g}`}>
                    <span className="kb-agent">
                      <Swatch id={g} />
                      {NAME[g]}
                    </span>
                    {url ? (
                      <a href={url} target="_blank" rel="noreferrer" className="mono kb-linkbtn">{b.agents[g].source} ↗</a>
                    ) : (
                      <span className="mono">{b.agents[g].source}</span>
                    )}
                  </li>
                )
              }),
            )}
          </ul>
        </Disclosure>
      </section>
    </>
  )
}

/* ── Benchmark Deep-Dive: Visual Op Pipeline Block Diagram ─────────── */

function PipelineDiagram({ b }: { b: Bench }) {
  const diag = b.diagram
  const [selectedId, setSelectedId] = useState<string>(
    diag.stages.find((st) => st.bottleneck)?.id ?? diag.stages[0]?.id ?? '',
  )
  const selected = diag.stages.find((s) => s.id === selectedId) ?? diag.stages[0]

  return (
    <section className="card kb-card kb-pipe-card">
      <div className="kb-card-head">
        <div>
          <div className="kb-kicker">What This Benchmark Computes · Operator Flow</div>
          <h2>Execution pipeline &amp; bottleneck stages</h2>
          <p>{diag.plain_english}</p>
        </div>
        <div className="kb-tools">
          <div className="kb-pipe-legend">
            <span><i className="kb-dot-res memory" /> HBM Memory</span>
            <span><i className="kb-dot-res compute" /> Tensor Cores</span>
            <span><i className="kb-dot-res interconnect" /> NVLink Sync</span>
            <span><i className="kb-dot-res fusion" /> Fused Epilogue</span>
          </div>
        </div>
      </div>

      <div className="kb-pipe-scroll">
        <div className="kb-pipe-flow" role="list" aria-label="Benchmark operator pipeline">
          {/* Inputs Column */}
          <div className="kb-pipe-io in" role="listitem">
            <div className="kb-io-k">Inputs</div>
            {diag.inputs.map((inp) => (
              <div key={inp.name} className="kb-io-box">
                <b>{inp.name}</b>
                <span className="mono">{inp.shape}</span>
                <span className="kb-dtype">{inp.dtype}</span>
              </div>
            ))}
          </div>

          <div className="kb-pipe-arrow" aria-hidden="true">→</div>

          {/* Stages */}
          {diag.stages.map((st, idx) => {
            const isSel = st.id === selected?.id
            return (
              <div key={st.id} className="kb-pipe-step-wrap" role="listitem">
                <button
                  type="button"
                  className={`kb-stage res-${st.resource} ${st.bottleneck ? 'is-bn' : ''} ${isSel ? 'is-sel' : ''}`}
                  aria-pressed={isSel}
                  onClick={() => setSelectedId(st.id)}
                >
                  <div className="kb-stage-top">
                    <span className="kb-stage-num tnum">0{idx + 1}</span>
                    <div className="kb-stage-tags">
                      {st.shard && <span className="kb-shard-pill">{st.shard}</span>}
                      {st.bottleneck && <span className="kb-bn-pill">Hotspot</span>}
                    </div>
                  </div>
                  <div className="kb-stage-name">{st.name}</div>
                  <div className="kb-stage-op">{st.op}</div>
                  <div className="kb-stage-foot">
                    <span className="kb-dtype">{st.dtype}</span>
                    <span className={`kb-res-lbl res-${st.resource}`}>{RES_LABEL[st.resource]}</span>
                  </div>
                </button>
                <div className="kb-pipe-arrow" aria-hidden="true">→</div>
              </div>
            )
          })}

          {/* Output Column */}
          <div className="kb-pipe-io out" role="listitem">
            <div className="kb-io-k">Output</div>
            <div className="kb-io-box">
              <b>{diag.output.name}</b>
              <span className="mono">{diag.output.shape}</span>
              <span className="kb-dtype">{diag.output.dtype}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="kb-pipe-why">
        <div className="kb-why-box">
          <span className="kb-why-k">Why H200 struggles here</span>
          <p>{diag.why_hard}</p>
        </div>
        {selected && (
          <div className="kb-stage-focus">
            <span className="kb-why-k">Selected stage · {selected.name}</span>
            <p>
              <b>{selected.op}</b> · Precision <span className="mono">{selected.dtype}</span> · Primary hardware resource:{' '}
              <b>{RES_LABEL[selected.resource]}</b>
              {selected.shard ? ` · Distributed sharding: ${selected.shard}` : ''}
              {selected.bottleneck ? ' · Primary latency hotspot on H200.' : '.'}
            </p>
          </div>
        )}
      </div>
    </section>
  )
}

/* ── Benchmark Deep-Dive: Interactive Shape & GPU Hardware Cockpit ─── */

function ShapeGpuInspector({ b, bIds, initialShape }: { b: Bench; bIds: AgentId[]; initialShape: string | null }) {
  const [selectedName, setSelectedName] = useState<string>(
    (initialShape && b.shapes.some((s) => s.name === initialShape) ? initialShape : b.shapes[0]?.name) ?? '',
  )
  const [showGuide, setShowGuide] = useState(false)
  const [allView, setAllView] = useState<'bars' | 'table'>('bars')

  useEffect(() => {
    if (initialShape && b.shapes.some((s) => s.name === initialShape)) {
      setSelectedName(initialShape)
    } else if (!b.shapes.some((s) => s.name === selectedName)) {
      setSelectedName(b.shapes[0]?.name ?? '')
    }
  }, [b, initialShape])

  const s = b.shapes.find((x) => x.name === selectedName) ?? b.shapes[0]
  if (!s) return null

  const hw = s.hw
  const maxFloor = Math.max(hw.mem_floor_ms, hw.comp_floor_ms, hw.comm_floor_ms, 1e-6)
  const orderedAgents = [...bIds].sort((x, y) => s.results[x].ms - s.results[y].ms)
  const bestMs = s.results[orderedAgents[0]].ms
  const maxMs = Math.max(...bIds.map((g) => s.results[g].ms))

  return (
    <section className="card kb-card kb-gpu-card">
      <div className="kb-card-head">
        <div>
          <div className="kb-kicker">GPU Telemetry Profiler · {b.shapes.length} Production Shapes</div>
          <h2>Per-shape GPU utilization &amp; hardware floors</h2>
          <p>
            Select a shape to compare compulsory HBM/compute ceilings against each model's achieved bandwidth, Tensor Core rate, and SoL %.
          </p>
        </div>
        <div className="kb-tools">
          <div className="kb-tools-row">
            <button type="button" className={`kb-dl ${showGuide ? 'on' : ''}`} onClick={() => setShowGuide((v) => !v)}>
              {showGuide ? 'Hide metric guide' : 'How to read GPU metrics'}
            </button>
            <DownloadButton onClick={() => downloadCsv([b], `${b.id.replace('/', '-')}.csv`)} />
          </div>
        </div>
      </div>

      {showGuide && (
        <div className="kb-guide-box">
          <div>
            <b>HBM3e Bandwidth (TB/s)</b> — Compulsory read+write bytes ÷ kernel latency. H200 peaks at <b>{D.rates.hbm_tbs} TB/s</b>.
            High utilization on memory-bound shapes proves minimal wasted reads and tight fusion.
          </div>
          <div>
            <b>Tensor Core Compute (TF/s)</b> — Compulsory BF16/FP8 math ÷ latency. H200 peaks at <b>{D.rates.bf16_tflops} BF16</b> and{' '}
            <b>{D.rates.fp8_tflops.toLocaleString('en-US')} FP8 TF/s</b>. Dominant on large-batch prefill shapes.
          </div>
          <div>
            <b>Arithmetic Intensity (FLOP/B) &amp; Ridge</b> — FLOPs performed per byte moved from HBM. Below the H200 ridge point, memory
            bandwidth caps speed; above the ridge, Tensor Cores cap speed.
          </div>
          <div>
            <b>Speed of Light (SoL %)</b> — <span className="mono">max(HBM floor, Compute floor, NVLink floor) ÷ latency</span>. Tells you
            both how fast the kernel is AND how much physical headroom remains.
          </div>
        </div>
      )}

      {/* Shape Selector Strip */}
      <div className="kb-shape-strip" role="tablist" aria-label="Select input shape">
        {b.shapes.map((sh) => {
          const active = sh.name === s.name
          return (
            <button
              key={sh.name}
              type="button"
              role="tab"
              aria-selected={active}
              className={`kb-shape-tab ${active ? 'on' : ''}`}
              onClick={() => setSelectedName(sh.name)}
            >
              <div className="kb-stab-top">
                <span className="mono">{sh.name}</span>
                {sh.fastest && <Swatch id={sh.fastest} />}
              </div>
              <div className="kb-stab-sub">
                <span>{BOUND_LABEL[sh.bound]}</span>
                <span className="tnum">floor {fmtMs(sh.floor_ms)}</span>
              </div>
            </button>
          )
        })}
      </div>

      {/* Selected Shape Cockpit */}
      <div className="kb-cockpit">
        {/* Left: Hardware Workload & Ceiling Breakdown */}
        <div className="kb-cockpit-hw">
          <div className="kb-ck-head">
            <div>
              <div className="kb-ck-title">{s.label}</div>
              <div className="kb-sub mono">{s.name} · benchmark weight {s.weight}</div>
            </div>
            <BoundBadge kind={s.bound} label={`${BOUND_LABEL[s.bound]}-bound`} />
          </div>

          <div className="kb-hw-facts tnum">
            <div className="kb-fact">
              <span className="kb-fact-k">Compulsory HBM</span>
              <b>{fmtBytesMB(hw.total_mb)}</b>
              <small>{fmtBytesMB(hw.read_mb)} R · {fmtBytesMB(hw.write_mb)} W</small>
            </div>
            <div className="kb-fact">
              <span className="kb-fact-k">Compulsory Math</span>
              <b>{fmtFlopG(hw.total_gflop)}</b>
              <small>
                {hw.tc_fp8_gflop > 0 && hw.tc_bf16_gflop > 0
                  ? `${fmtFlopG(hw.tc_fp8_gflop)} FP8 · ${fmtFlopG(hw.tc_bf16_gflop)} BF16`
                  : hw.tc_fp8_gflop > 0
                    ? `${fmtFlopG(hw.tc_fp8_gflop)} FP8 TC`
                    : `${fmtFlopG(hw.tc_bf16_gflop)} BF16 TC`}
                {hw.fp32_gflop > 0.05 ? ` · ${fmtFlopG(hw.fp32_gflop)} FP32` : ''}
              </small>
            </div>
            <div className="kb-fact">
              <span className="kb-fact-k">Arithmetic Intensity</span>
              <b>{hw.arith_intensity >= 100 ? hw.arith_intensity.toFixed(0) : hw.arith_intensity.toFixed(1)} FLOP/B</b>
              <small>
                {hw.arith_intensity < hw.ridge_ai
                  ? `Below ${hw.ridge_ai.toFixed(0)} ridge → HBM-limited`
                  : `Above ${hw.ridge_ai.toFixed(0)} ridge → TC-limited`}
              </small>
            </div>
            <div className="kb-fact">
              <span className="kb-fact-k">Physics Floor</span>
              <b>{fmtMs(s.floor_ms)}</b>
              <small>
                {hw.comm_ops > 0 ? `${hw.comm_ops} NVLink AR (${fmtBytesMB(hw.comm_mb)})` : `Set by ${BOUND_LABEL[s.bound]}`}
              </small>
            </div>
          </div>

          {/* Per-Resource Hardware Floor Bars */}
          <div className="kb-floors">
            <div className="kb-floors-title">
              <span>What sets the H200 speed-of-light floor on this shape?</span>
              <span className="tnum">Floor = max(HBM, Compute{hw.comm_ops > 0 ? ', NVLink' : ''})</span>
            </div>
            <div className="kb-floor-row">
              <span className="kb-fl-lbl">HBM3e ({D.rates.hbm_tbs} TB/s)</span>
              <span className="kb-fl-track">
                <span className={`kb-fl-fill mem ${s.bound === 'memory' ? 'dom' : ''}`} style={{ width: `${Math.max(2, (100 * hw.mem_floor_ms) / maxFloor)}%` }} />
              </span>
              <span className="kb-fl-val tnum">{fmtMs(hw.mem_floor_ms)}</span>
            </div>
            <div className="kb-floor-row">
              <span className="kb-fl-lbl">Compute ({hw.eff_all_peak_tflops.toFixed(0)} TF/s eff.)</span>
              <span className="kb-fl-track">
                <span className={`kb-fl-fill comp ${s.bound === 'compute' ? 'dom' : ''}`} style={{ width: `${Math.max(2, (100 * hw.comp_floor_ms) / maxFloor)}%` }} />
              </span>
              <span className="kb-fl-val tnum">{fmtMs(hw.comp_floor_ms)}</span>
            </div>
            {hw.comm_ops > 0 && (
              <div className="kb-floor-row">
                <span className="kb-fl-lbl">NVLink ({hw.comm_ops}× AR)</span>
                <span className="kb-fl-track">
                  <span className={`kb-fl-fill comm ${s.bound === 'interconnect' ? 'dom' : ''}`} style={{ width: `${Math.max(2, (100 * hw.comm_floor_ms) / maxFloor)}%` }} />
                </span>
                <span className="kb-fl-val tnum">{fmtMs(hw.comm_floor_ms)}</span>
              </div>
            )}
          </div>
        </div>

        {/* Right: 3-Agent Live GPU Utilization Gauges */}
        <div className="kb-cockpit-agents">
          {orderedAgents.map((g, rank) => {
            const r = s.results[g]
            const isWin = s.fastest === g
            const deltaVsBest = r.ms / bestMs
            return (
              <div key={g} className={`kb-ag-meter a${SLOT[g]} ${isWin ? 'is-win' : ''}`}>
                <div className="kb-agm-top">
                  <div className="kb-agm-who">
                    <Swatch id={g} />
                    <b>{NAME[g]}</b>
                    {isWin ? (
                      <span className="kb-win-tag">Fastest · {fmtX(s.by)} ahead</span>
                    ) : (
                      <span className="kb-lag-tag tnum">+{Math.round((deltaVsBest - 1) * 100)}% slower</span>
                    )}
                  </div>
                  <div className="kb-agm-lat tnum">
                    <b>{fmtMs(r.ms)}</b>
                    <span>{fmtX(r.speedup)} vs PyTorch ({fmtMs(r.ref_ms)})</span>
                  </div>
                </div>

                <div className="kb-gauges">
                  <div className="kb-g">
                    <div className="kb-g-top">
                      <span>HBM3e Bandwidth</span>
                      <b className="tnum">{fmtTbs(r.eff_hbm_tbs)} <small>({r.hbm_pct.toFixed(0)}% of 4.36)</small></b>
                    </div>
                    <div className="kb-g-track">
                      <span className={`kb-g-fill mem ${s.bound === 'memory' ? 'primary' : ''}`} style={{ width: `${Math.min(100, Math.max(1.5, r.hbm_pct))}%` }} />
                    </div>
                  </div>

                  <div className="kb-g">
                    <div className="kb-g-top">
                      <span>Tensor Core Math</span>
                      <b className="tnum">
                        {fmtTflops(r.eff_tflops)}
                        {hw.eff_tc_peak_tflops > 0 && <small> ({r.tc_pct.toFixed(0)}% of {hw.eff_tc_peak_tflops.toFixed(0)})</small>}
                      </b>
                    </div>
                    <div className="kb-g-track">
                      <span className={`kb-g-fill comp ${s.bound === 'compute' ? 'primary' : ''}`} style={{ width: `${Math.min(100, Math.max(1.5, r.tc_pct))}%` }} />
                    </div>
                  </div>

                  <div className="kb-g">
                    <div className="kb-g-top">
                      <span>Speed of Light (H200 ceiling)</span>
                      <b className="tnum">{fmtPct(r.sol)} <small>· {(100 - r.sol).toFixed(0)}% headroom</small></b>
                    </div>
                    <div className="kb-g-track">
                      <span className={`kb-g-fill a${SLOT[g]}`} style={{ width: `${Math.min(100, Math.max(2, r.sol))}%` }} />
                    </div>
                  </div>
                </div>

                {/* Relative latency comparison bar */}
                <div className="kb-rel-lat">
                  <span>Latency bar (lower is better)</span>
                  <div className="kb-rel-track">
                    <span className={`kb-rel-fill a${SLOT[g]}`} style={{ width: `${(100 * r.ms) / maxMs}%` }} />
                    <i
                      className="kb-floor-pin"
                      style={{ left: `${Math.min(98, (100 * s.floor_ms) / maxMs)}%` }}
                      title={`H200 physics floor: ${fmtMs(s.floor_ms)}`}
                    />
                  </div>
                  <span className="tnum">#{rank + 1}</span>
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* All Shapes Compact Switcher (Visual Grid or Full Telemetry Matrix) */}
      <div className="kb-allshapes-head">
        <h3>All {b.shapes.length} scored shapes</h3>
        <div className="seg sm" role="group" aria-label="All shapes view">
          <button type="button" className={allView === 'bars' ? 'on' : ''} aria-pressed={allView === 'bars'} onClick={() => setAllView('bars')}>
            Compact cards
          </button>
          <button type="button" className={allView === 'table' ? 'on' : ''} aria-pressed={allView === 'table'} onClick={() => setAllView('table')}>
            Full GPU table
          </button>
        </div>
      </div>

      {allView === 'bars' ? (
        <div className="kb-sgrid">
          {b.shapes.map((sh) => {
            const mMax = Math.max(...bIds.map((g) => sh.results[g].ms))
            const active = sh.name === s.name
            return (
              <button
                key={sh.name}
                type="button"
                className={`kb-scard ${active ? 'on' : ''}`}
                onClick={() => setSelectedName(sh.name)}
              >
                <div className="kb-scard-top">
                  <div>
                    <div className="kb-scard-title">{sh.label}</div>
                    <div className="kb-sub mono">{sh.name} · floor {fmtMs(sh.floor_ms)}</div>
                  </div>
                  <BoundBadge kind={sh.bound} label={sh.bound === 'memory' ? 'Mem' : sh.bound === 'compute' ? 'Comp' : 'NVL'} />
                </div>
                <div className="kb-pbars compact">
                  {bIds.map((g) => {
                    const sr = sh.results[g]
                    return (
                      <div key={g} className="kb-prow compact">
                        <span className="kb-pname">{SHORT_NAME[g] ?? NAME[g]}</span>
                        <span className="kb-ptrack compact">
                          <span className={`kb-bar a${SLOT[g]}`} style={{ width: `${(100 * sr.ms) / mMax}%` }}>
                            <span className="kb-val tnum">
                              {fmtMs(sr.ms)} <small>({sr.sol.toFixed(0)}%)</small>
                            </span>
                          </span>
                        </span>
                      </div>
                    )
                  })}
                </div>
              </button>
            )
          })}
        </div>
      ) : (
        <div className="kb-scroll">
          <table className="kb-table">
            <thead>
              <tr>
                <th>Shape</th>
                <th>Limiter</th>
                <th className="num">AI<small>FLOP/B</small></th>
                <th className="num">Floor</th>
                {bIds.map((g) => (
                  <th key={g} className="num">
                    {SHORT_NAME[g] ?? NAME[g]}
                    <small>latency · SoL · HBM / TC</small>
                  </th>
                ))}
                <th>Winner</th>
              </tr>
            </thead>
            <tbody>
              {b.shapes.map((sh) => (
                <tr key={sh.name} className={sh.name === s.name ? 'kb-row-sel' : ''} onClick={() => setSelectedName(sh.name)}>
                  <td>
                    <b>{sh.label}</b>
                    <div className="kb-sub mono">{sh.name} (wt {sh.weight})</div>
                  </td>
                  <td><BoundBadge kind={sh.bound} label={BOUND_LABEL[sh.bound]} /></td>
                  <td className="num tnum">{sh.hw.arith_intensity >= 100 ? sh.hw.arith_intensity.toFixed(0) : sh.hw.arith_intensity.toFixed(1)}</td>
                  <td className="num tnum">{fmtMs(sh.floor_ms)}</td>
                  {bIds.map((g) => {
                    const sr = sh.results[g]
                    const primaryRate = sh.bound === 'memory' ? fmtTbs(sr.eff_hbm_tbs) : fmtTflops(sr.eff_tflops)
                    return (
                      <td key={g} className="num tnum">
                        <b>{fmtMs(sr.ms)}</b> <span className="kb-of">({sr.sol.toFixed(0)}%)</span>
                        <div className="kb-sub">{fmtX(sr.speedup)} · {primaryRate}</div>
                      </td>
                    )
                  })}
                  <td>
                    {sh.fastest ? (
                      <span className="kb-agent">
                        <Swatch id={sh.fastest} />
                        {SHORT_NAME[sh.fastest]} <span className="kb-of tnum">({fmtX(sh.by)})</span>
                      </span>
                    ) : 'Tie'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

/* ── Benchmark Deep-Dive: Optimization Trajectory Sparkline ────────── */

function RunTrajectory({ run, slot, finalScore }: { run: RunMeta | null; slot: number; finalScore: number }) {
  if (!run) return null
  const pts = run.trajectory
  const hasSpark = pts.length >= 2

  let pathD = ''
  let areaD = ''
  let maxY = finalScore
  if (hasSpark) {
    maxY = Math.max(finalScore, ...pts.map((p) => p.score))
    const minY = Math.min(1, ...pts.map((p) => p.score))
    const span = Math.max(maxY - minY, 1e-3)
    const W = 240
    const H = 56
    const coords = pts.map((p, idx) => {
      const x = 4 + (idx / Math.max(1, pts.length - 1)) * (W - 8)
      const y = H - 6 - ((p.score - minY) / span) * (H - 14)
      return [x, y] as const
    })
    pathD = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ')
    areaD = `${pathD} L ${coords[coords.length - 1][0].toFixed(1)} ${H - 2} L ${coords[0][0].toFixed(1)} ${H - 2} Z`
  }

  const usedPct = run.elapsed_s != null && run.budget_s ? Math.min(100, (100 * run.elapsed_s) / run.budget_s) : null

  return (
    <div className="kb-run-box">
      <div className="kb-run-top">
        <span className="kb-spec-k">Optimization run</span>
        <span className="kb-run-meta tnum">
          {run.elapsed_s != null && (
            <>
              <b>{fmtDur(run.elapsed_s)}</b>
              {run.budget_s ? ` / ${fmtDur(run.budget_s)}` : ''}
            </>
          )}
          {run.evals != null && (
            <>
              {run.elapsed_s != null ? ' · ' : ''}
              <b>{run.evals}</b> {run.ok_evals != null ? `evals (${run.ok_evals} pass)` : 'attempts'}
            </>
          )}
        </span>
      </div>

      {usedPct != null && (
        <div className="kb-budget-bar" title={`${usedPct.toFixed(0)}% of wall-clock budget used`}>
          <span className={`kb-budget-fill a${slot}`} style={{ width: `${usedPct}%` }} />
        </div>
      )}

      {run.stopped_early_pct != null && run.stopped_early_pct >= 15 && (
        <div className="kb-early-note">
          Stopped itself early ({run.stopped_early_pct.toFixed(0)}% of time budget unused · 0 timeouts).
        </div>
      )}
      {run.timed_out && <div className="kb-timeout-note">Used full time budget (hit wall-clock cap).</div>}

      {hasSpark && (
        <div className="kb-spark-wrap">
          <svg viewBox="0 0 240 56" className="kb-spark" role="img" aria-label={`Optimization climb from ${fmtX(pts[0].score)} to ${fmtX(finalScore)}`}>
            <path d={areaD} className={`kb-spark-area a${slot}`} />
            <path d={pathD} className={`kb-spark-line a${slot}`} />
          </svg>
          <div className="kb-spark-lbls tnum">
            <span>Start {fmtX(pts[0].score)}</span>
            <span>Peak {fmtX(maxY)}</span>
          </div>
        </div>
      )}
    </div>
  )
}

/* ── Benchmark Deep-Dive: "What Each Model Built" ──────────────────── */

function AgentBreakdown({ b, bIds }: { b: Bench; bIds: AgentId[] }) {
  const ordered = [...bIds].sort((x, y) => b.agents[x].ms_geo - b.agents[y].ms_geo)

  return (
    <section className="card kb-card kb-gen-card">
      <div className="kb-card-head">
        <div>
          <div className="kb-kicker">Model Generation &amp; Engineering Analysis</div>
          <h2>What each model built, won &amp; got bottlenecked by</h2>
          <p>
            Extracted directly from each model's generated CUDA/Triton code, H200 shape telemetry, run logs, and FP64 precision checks.
          </p>
        </div>
      </div>

      <div className="kb-gen-grid">
        {ordered.map((g, rank) => {
          const ag = b.agents[g]
          const an = ag.analysis
          const solLinks = b.spec?.solutions[g]
          const prec = ag.precision
          return (
            <article key={g} className={`kb-gencard a${SLOT[g]}`}>
              <div className="kb-gen-head">
                <div className="kb-gen-who">
                  <span className="kb-rank-pill tnum">#{rank + 1}</span>
                  <Swatch id={g} />
                  <h3>{NAME[g]}</h3>
                </div>
                <div className="kb-gen-score tnum">
                  <b>{fmtX(ag.score)}</b>
                  <span>{fmtPct(ag.sol)} SoL · {ag.wins}/{b.shapes.length} shapes</span>
                </div>
              </div>

              {/* Stack & Code Size */}
              <div className="kb-stack-row">
                {an.stack.map((tag) => (
                  <span key={tag} className="kb-stag">{tag}</span>
                ))}
                {an.loc > 0 && <span className="kb-stag loc tnum">{an.loc.toLocaleString('en-US')} LOC</span>}
              </div>

              <p className="kb-gen-approach">{renderInline(an.approach)}</p>

              {/* What it built */}
              <div className="kb-gen-sec">
                <div className="kb-spec-k">Key techniques generated</div>
                <ul className="kb-gen-list">
                  {an.built.map((item, i) => (
                    <li key={i}>{renderInline(item)}</li>
                  ))}
                </ul>
              </div>

              {/* Strengths */}
              <div className="kb-gen-box good-box">
                <div className="kb-spec-k">Strengths &amp; shapes improved</div>
                <ul className="kb-gen-list">
                  {an.strengths.map((item, i) => (
                    <li key={i}>{renderInline(item)}</li>
                  ))}
                </ul>
              </div>

              {/* Bottlenecks */}
              <div className="kb-gen-box warn-box">
                <div className="kb-spec-k">Bottlenecks &amp; remaining headroom</div>
                <ul className="kb-gen-list">
                  {an.bottlenecks.map((item, i) => (
                    <li key={i}>{renderInline(item)}</li>
                  ))}
                </ul>
              </div>

              {/* Optimization Run & Sparkline */}
              <RunTrajectory run={an.run} slot={SLOT[g]} finalScore={ag.score} />

              {/* Numerical Precision & Source Code Footer */}
              <div className="kb-gen-foot">
                <div className="kb-prec-strip tnum">
                  <span className="kb-spec-k">FP64 accuracy ({ag.checks_passed}/{b.checks} PASS)</span>
                  <div className="kb-prec-vals">
                    {prec.worst_mean_ratio != null && (
                      <span>
                        Mean err <b>{prec.worst_mean_ratio.toFixed(2)}×</b>
                        {prec.mean_limit != null ? ` / ${prec.mean_limit}×` : ''}
                      </span>
                    )}
                    {prec.worst_max_ratio != null && (
                      <span>
                        Max err <b>{prec.worst_max_ratio.toFixed(2)}×</b>
                        {prec.max_limit != null ? ` / ${prec.max_limit}×` : ''}
                      </span>
                    )}
                  </div>
                </div>

                {solLinks && (
                  <div className="kb-code-links">
                    <a href={solLinks.url} target="_blank" rel="noreferrer" className="kb-code-btn">
                      View {SHORT_NAME[g]} code ({an.files.join(', ')}) ↗
                    </a>
                  </div>
                )}
              </div>
            </article>
          )
        })}
      </div>
    </section>
  )
}

/* ── Minimal safe Markdown renderer for collapsed PROMPT.md ────────── */

function renderInline(text: string): ReactNode[] {
  const out: ReactNode[] = []
  const re = /(`[^`]+`|\*\*[^*]+\*\*)/g
  let last = 0
  let m: RegExpExecArray | null
  let k = 0
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(text.slice(last, m.index))
    const tok = m[0]
    if (tok.startsWith('`')) out.push(<code key={k++}>{tok.slice(1, -1)}</code>)
    else out.push(<strong key={k++}>{tok.slice(2, -2)}</strong>)
    last = m.index + tok.length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

function PromptMarkdown({ text }: { text: string }) {
  const lines = text.split('\n')
  const nodes: ReactNode[] = []
  let i = 0
  let k = 0

  while (i < lines.length) {
    const trimmed = lines[i].trim()
    if (!trimmed || trimmed === '---') {
      i++
      continue
    }
    if (trimmed.startsWith('```')) {
      const codeLines: string[] = []
      i++
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i])
        i++
      }
      if (i < lines.length) i++
      nodes.push(
        <pre key={k++} className="kb-code">
          <code>{codeLines.join('\n')}</code>
        </pre>,
      )
      continue
    }
    const hm = trimmed.match(/^(#{1,4})\s+(.+)$/)
    if (hm) {
      const content = renderInline(hm[2])
      if (hm[1].length <= 2) nodes.push(<h3 key={k++}>{content}</h3>)
      else nodes.push(<h4 key={k++}>{content}</h4>)
      i++
      continue
    }
    if (/^[-*]\s+/.test(trimmed)) {
      const items: ReactNode[] = []
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(<li key={items.length}>{renderInline(lines[i].replace(/^\s*[-*]\s+/, ''))}</li>)
        i++
      }
      nodes.push(<ul key={k++}>{items}</ul>)
      continue
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: ReactNode[] = []
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(<li key={items.length}>{renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>)
        i++
      }
      nodes.push(<ol key={k++}>{items}</ol>)
      continue
    }
    const para: string[] = []
    while (
      i < lines.length &&
      lines[i].trim() &&
      lines[i].trim() !== '---' &&
      !lines[i].trim().startsWith('```') &&
      !/^#{1,4}\s+/.test(lines[i].trim()) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      para.push(lines[i].trim())
      i++
    }
    if (para.length) nodes.push(<p key={k++}>{renderInline(para.join(' '))}</p>)
  }
  return <div className="kb-md">{nodes}</div>
}

/* ── Collapsed Reproducibility & Contract Section ──────────────────── */

function ReferenceDrawers({ b, bIds, notes }: { b: Bench; bIds: AgentId[]; notes: ReactNode[] }) {
  const [copied, setCopied] = useState(false)
  const sp = b.spec
  if (!sp) return null

  const tol = sp.tolerance
  const refFile = sp.files.find((f) => f.name === 'reference.py')
  const promptFile = sp.files.find((f) => f.name === 'PROMPT.md')

  const copyRef = () => {
    navigator.clipboard?.writeText(sp.reference_py).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    })
  }

  return (
    <section className="card kb-card kb-ref-card" id="kb-spec">
      <div className="kb-card-head">
        <div>
          <div className="kb-kicker">Reproducibility &amp; Formal Contract</div>
          <h2>Specification, reference code &amp; evaluation notes</h2>
          <p>Exact entry point, FP64 rounding gates, PyTorch reference, and saved result logs for auditing or reproducing these numbers.</p>
        </div>
        <div className="kb-tools">
          <a href={sp.repo_url} target="_blank" rel="noreferrer" className="kb-dl">
            Task on GitHub ↗
          </a>
        </div>
      </div>

      <div className="kb-ref-body">
        <div className="kb-spec-disclosures">
          <Disclosure summary={<span>Numerical contract, entry signature &amp; task files</span>}>
            <div className="kb-spec-contract">
              <div className="kb-spec-row">
                <span className="kb-spec-k">Entry point</span>
                <code className="kb-entry mono">{sp.entry}</code>
              </div>
              <div className="kb-spec-chips">
                <span className="kb-chip">Target <b>{sp.arch}</b></span>
                <span className="kb-chip">Shapes <b>{b.shapes.length} scored{sp.nearby_shapes ? ` + ${sp.nearby_shapes} edge` : ''}</b></span>
                {sp.reps != null && <span className="kb-chip">Timed <b>{sp.reps} reps</b></span>}
                {tol.atol != null && <span className="kb-chip">atol <b>{tol.atol}</b></span>}
                {tol.rtol != null && <span className="kb-chip">rtol <b>{tol.rtol}</b></span>}
                {tol.mean_err_ratio != null && <span className="kb-chip">FP64 mean err <b>≤ {tol.mean_err_ratio}×</b></span>}
                {tol.max_err_ratio != null && <span className="kb-chip">FP64 max err <b>≤ {tol.max_err_ratio}×</b></span>}
                {sp.cuda_graph_safe && <span className="kb-chip"><b>CUDA-graph safe</b></span>}
              </div>
              {sp.precision && (
                <div className="kb-spec-prec">
                  <span className="kb-spec-k">Precision &amp; rounding contract</span>
                  <ul className="kb-prec-bullets">
                    {sp.precision
                      .split(/;\s+|\.\s+(?=[A-Z])/)
                      .map((part) => part.trim().replace(/\.$/, ''))
                      .filter(Boolean)
                      .map((clause, i) => (
                        <li key={i}>{clause}.</li>
                      ))}
                  </ul>
                </div>
              )}
              <div className="kb-pill-row">
                {sp.files.map((f) => (
                  <a key={f.name} href={f.url} target="_blank" rel="noreferrer" className="kb-filepill mono">
                    {f.name} ↗
                  </a>
                ))}
              </div>
            </div>
          </Disclosure>

          <Disclosure summary={<span>Full agent prompt (<span className="mono">PROMPT.md</span>)</span>}>
            <div className="kb-disc-bar">
              <span className="kb-sub">Verbatim brief given to every model before optimization</span>
              {promptFile && (
                <a href={promptFile.url} target="_blank" rel="noreferrer" className="kb-linkbtn">
                  Open PROMPT.md on GitHub ↗
                </a>
              )}
            </div>
            <PromptMarkdown text={sp.prompt_md} />
          </Disclosure>

          <Disclosure summary={<span>PyTorch reference (<span className="mono">reference.py</span>)</span>}>
            <div className="kb-disc-bar">
              <span className="kb-sub">Ground-truth contract (<span className="mono">reference()</span> &amp; FP64 <span className="mono">exact()</span>)</span>
              <div className="kb-tools-row">
                <button type="button" className="kb-dl" onClick={copyRef}>{copied ? 'Copied' : 'Copy'}</button>
                {refFile && <a href={refFile.url} target="_blank" rel="noreferrer" className="kb-dl">GitHub ↗</a>}
              </div>
            </div>
            <pre className="kb-code kb-code-ref"><code>{sp.reference_py}</code></pre>
          </Disclosure>

          <Disclosure summary={<span>Evaluator notes &amp; saved result JSON files ({bIds.length})</span>}>
            {notes.length > 0 && (
              <ul className="kb-notes-list">
                {notes.map((n, i) => <li key={i}>{n}</li>)}
              </ul>
            )}
            <ul className="kb-files" style={{ marginTop: notes.length ? 14 : 0 }}>
              {bIds.map((g) => {
                const url = sourceUrl(b.agents[g].source)
                return (
                  <li key={g}>
                    <span className="kb-agent"><Swatch id={g} />{NAME[g]}</span>
                    {url ? (
                      <a href={url} target="_blank" rel="noreferrer" className="mono kb-linkbtn">{b.agents[g].source} ↗</a>
                    ) : (
                      <span className="mono">{b.agents[g].source}</span>
                    )}
                    {b.agents[g].measured && <span className="kb-sub">measured {fmtDate(b.agents[g].measured!)}</span>}
                  </li>
                )
              })}
            </ul>
          </Disclosure>
        </div>
      </div>
    </section>
  )
}

/* ── Individual Benchmark Page ─────────────────────────────────────── */

function BenchmarkPage({ b, initialShape }: { b: Bench; initialShape: string | null }) {
  const idx = D.benchmarks.indexOf(b)
  const prev = D.benchmarks[idx - 1]
  const next = D.benchmarks[idx + 1]
  const model = D.models[b.model]
  const bIds = presentIds(b)
  const ordered = [...bIds].sort((x, y) => b.agents[x].ms_geo - b.agents[y].ms_geo)

  const notes: ReactNode[] = []
  for (const g of bIds) {
    const r = b.agents[g]
    if (r.repeats) {
      notes.push(<> {NAME[g]} reported the middle of {r.repeats.runs} runs of the same code, which scored {fmtX(r.repeats.min)} to {fmtX(r.repeats.max)}. </>)
    }
    if (r.rerun) {
      notes.push(
        <>
          A later re-run of {NAME[g]}'s code with the same evaluator ({fmtDate(r.rerun.date)}) scored {fmtX(r.rerun.score)}. Weighted average latency
          was {Math.abs(100 * (r.rerun.ms_geo / r.ms_geo - 1)).toFixed(1)}% {r.rerun.ms_geo < r.ms_geo ? 'lower' : 'higher'} and every shape stayed
          within {r.rerun.max_latency_diff_pct.toFixed(1)}% of the reported latency.
        </>,
      )
    }
    if (r.floor_recomputed) {
      notes.push(<> {NAME[g]}'s saved run computed speed of light without FP32 ops; this page recomputes every floor identically from <span className="mono">opmodel.py</span>. </>)
    }
  }
  for (const n of b.notes) notes.push(n)

  return (
    <>
      <nav className="crumbs" aria-label="Breadcrumb">
        <a href="#/benchmarks">Inference &amp; Kernels Bench</a>
        <span aria-hidden="true">/</span>
        <a href={`#/benchmarks?model=${b.model}`}>{model.name}</a>
        <span aria-hidden="true">/</span>
        <span>{b.title}</span>
      </nav>

      {/* Hero + Scoreboard Strip */}
      <header className="kb-bench-hero">
        <div className="kb-bh-left">
          <div className="kb-bh-tags">
            <span className="eyebrow">{model.name} · {b.gpus} · {b.phase}</span>
            <BoundBadge kind={b.dominant_bound} label={DOM_BOUND_LABEL[b.dominant_bound]} />
          </div>
          <h1>{b.title}</h1>
          <p className="kb-lede">{b.blurb}</p>
          <div className="kb-meta">
            <span>{plural(b.shapes.length, 'scored shape')}</span>
            <span>{plural(b.checks, 'correctness check')}</span>
            <span className="mono">{b.id}</span>
            {b.spec && (
              <a href={b.spec.repo_url} target="_blank" rel="noreferrer" className="kb-linkbtn">
                Suite files on GitHub ↗
              </a>
            )}
          </div>
        </div>

        <div className="kb-scoreboard">
          {ordered.map((g, i) => {
            const ag = b.agents[g]
            return (
              <div key={g} className={`kb-sb-row a${SLOT[g]} ${i === 0 ? 'win' : ''}`}>
                <div className="kb-sb-who">
                  <span className="kb-rank-pill tnum">#{i + 1}</span>
                  <Swatch id={g} />
                  <b>{NAME[g]}</b>
                </div>
                <div className="kb-sb-stats tnum">
                  <span className="kb-sb-main">{fmtX(ag.score)}</span>
                  <span>{fmtPct(ag.sol)} SoL</span>
                  <span>{ag.wins}/{b.shapes.length} shapes</span>
                  <span>Peak {b.dominant_bound === 'compute' ? fmtTflops(ag.peak_tflops) : fmtTbs(ag.peak_hbm_tbs)}</span>
                </div>
              </div>
            )
          })}
          {b.fastest && (
            <div className="kb-sb-foot">
              <Swatch id={b.fastest} />{' '}
              <b>{NAME[b.fastest]}</b> leads by <b className="tnum">{fmtX(b.by)}</b> (weighted geometric mean latency).
            </div>
          )}
        </div>
      </header>

      {/* 1. Visual Op Pipeline Block Diagram */}
      <PipelineDiagram b={b} />

      {/* 2. Interactive Shape & GPU Hardware Metrics Explorer */}
      <ShapeGpuInspector b={b} bIds={bIds} initialShape={initialShape} />

      {/* 3. What Each Model Built — Generation, Strengths & Bottlenecks */}
      <AgentBreakdown b={b} bIds={bIds} />

      {/* 4. Collapsed Reproducibility & Contract Drawers */}
      <ReferenceDrawers b={b} bIds={bIds} notes={notes} />

      <nav className="kb-pager" aria-label="Other benchmarks">
        {prev ? (
          <a href={`#/benchmarks/${prev.id}`}>
            <span className="kb-sub">← Previous benchmark</span>
            <span>{prev.title}</span>
            <span className="kb-sub">{D.models[prev.model].name} · {prev.phase}</span>
          </a>
        ) : (
          <span />
        )}
        {next && (
          <a href={`#/benchmarks/${next.id}`} className="next">
            <span className="kb-sub">Next benchmark →</span>
            <span>{next.title}</span>
            <span className="kb-sub">{D.models[next.model].name} · {next.phase}</span>
          </a>
        )}
      </nav>
    </>
  )
}

/* ── Methodology (compact collapsible on Overview) ─────────────────── */

function Methodology() {
  const r = D.rates
  return (
    <section className="card kb-card kb-method" id="kb-method">
      <Disclosure summary={<span className="kb-method-sum">Evaluation methodology &amp; H200 ceiling constants</span>}>
        <dl>
          <div>
            <dt>Timing &amp; ranking</dt>
            <dd>
              Median of 12–20 timed runs after warmup with L2 cache flushed before each run. On 4× H200, each iteration counts the slowest GPU.
              Rankings compare latency (weighted geometric mean across shapes); every solution must pass all correctness and FP64 exact gates first.
            </dd>
          </div>
          <div>
            <dt>H200 Speed-of-Light Roofline</dt>
            <dd>
              Computed uniformly from each task's <span className="mono">opmodel.py</span> using measured H200 rates: <b>{r.hbm_tbs} TB/s</b> HBM3e,{' '}
              <b>{r.bf16_tflops}</b> BF16 / <b>{r.fp8_tflops.toLocaleString('en-US')}</b> FP8 / <b>{r.fp32_tflops}</b> FP32 TFLOP/s, and{' '}
              <b>{r.nvlink_tbs * 1000} GB/s</b> + <b>{r.nvlink_lat_us} µs</b> per NVLink All-Reduce.
            </dd>
          </div>
          <div>
            <dt>Speedup vs latency ratio</dt>
            <dd>
              Each agent's speedup over PyTorch divides by the PyTorch reference timed during its run. Direct latency ratios compare agents'
              actual median millisecond timings head-to-head without reference-run noise.
            </dd>
          </div>
          <div>
            <dt>Evaluator parity note</dt>
            <dd>
              Neon and DeepSeek V4.1 Flash ran the exact same current <span className="mono">eval_h200.py</span> harness on Modal H200s.
              On 7 single-GPU tasks, GPT-6.3 Astra used an earlier harness without an idle wait before timing; on QSA it used its standalone Qwen4 harness;
              on the 4× H200 full decoder layer, all three ran the exact same unchanged harness.
            </dd>
          </div>
        </dl>
      </Disclosure>
    </section>
  )
}

/* ── Page root ─────────────────────────────────────────────────────── */

export function Benchmarks() {
  const { bench, model, shape } = useBenchRoute()
  useEffect(() => {
    window.scrollTo({ top: 0 })
  }, [bench?.id])

  return (
    <main className="page kb-page">
      {bench ? <BenchmarkPage key={bench.id} b={bench} initialShape={shape} /> : <Overview initialModel={model} />}
    </main>
  )
}
