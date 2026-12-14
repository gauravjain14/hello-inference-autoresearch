import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Disclosure } from '../components/ui'
import raw from '../data/kernelBenchmarks.json'
import './benchmarks.css'

/* Data: app/src/data/kernelBenchmarks.json, written by scripts/export_kernel_benchmarks.py
   from saved full-mode H200 result files (one per agent per benchmark). The page is
   written against any number of agents and benchmarks; colors follow the agent order. */

type AgentId = string

interface ShapeResult {
  ms: number
  min_ms: number | null
  ref_ms: number
  sol: number
  saved_floor_ms: number
  saved_sol: number
  hbm_tbs: number | null
  tflops: number | null
}

interface Shape {
  name: string
  label: string
  weight: number
  floor_ms: number
  bound: 'memory' | 'compute' | 'interconnect'
  results: Record<AgentId, ShapeResult>
  fastest: AgentId | null
  by: number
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
  repeats?: { runs: number; min: number; max: number; source: string }
  rerun?: { date: string; score: number; max_latency_diff_pct: number; ms_geo: number; ms: number[] }
}

interface Bench {
  id: string
  model: string
  phase: string
  gpus: string
  title: string
  blurb: string
  checks: number
  agents: Record<AgentId, AgentResult>
  fastest: AgentId | null
  by: number
  notes: string[]
  shapes: Shape[]
}

interface Dataset {
  hardware: string
  rates: { hbm_tbs: number; bf16_tflops: number; fp8_tflops: number; fp32_tflops: number; nvlink_tbs: number; nvlink_lat_us: number }
  agents: { id: AgentId; name: string }[]
  models: Record<string, { name: string; detail: string }>
  benchmarks: Bench[]
}

const D = raw as unknown as Dataset
const AGENTS = D.agents
const IDS = AGENTS.map((a) => a.id)
const NAME: Record<AgentId, string> = Object.fromEntries(AGENTS.map((a) => [a.id, a.name]))
const SLOT: Record<AgentId, number> = Object.fromEntries(AGENTS.map((a, i) => [a.id, i]))
const MODEL_IDS = [...new Set(D.benchmarks.map((b) => b.model))]

/* ── Formatting & math ─────────────────────────────────────────────── */

const fmtPct = (v: number) => `${v.toFixed(1)}%`
const fmtX = (v: number) => `${v >= 10 ? v.toFixed(1) : v.toFixed(2)}×`

function fmtMs(ms: number): string {
  const us = ms * 1000
  if (us < 10) return `${us.toFixed(2)}\u00a0µs`
  if (us < 1000) return `${us.toFixed(1)}\u00a0µs`
  return `${ms.toFixed(2)}\u00a0ms`
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
function fmtDate(iso: string): string {
  const [y, m, d] = iso.split('-').map(Number)
  return `${MONTHS[m - 1]} ${d}, ${y}`
}

const geomean = (xs: number[]) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length)
const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0)
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`

/** Agents ordered fastest first by a latency-like key (lower is better). */
function byLatency(lat: Record<AgentId, number>): AgentId[] {
  return [...IDS].sort((a, b) => lat[a] - lat[b])
}

const LATEST = D.benchmarks.flatMap((b) => IDS.map((g) => b.agents[g].measured)).filter(Boolean).sort().pop() as string
const N_SHAPES = sum(D.benchmarks.map((b) => b.shapes.length))

const BOUND: Record<Shape['bound'], string> = { memory: 'HBM bandwidth', compute: 'Tensor Core math', interconnect: 'NVLink' }

/* ── Routing: #/benchmarks[?model=…] and #/benchmarks/<model>/<task> ── */

function useBenchRoute() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const f = () => setHash(location.hash)
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  const [path, query] = hash.replace(/^#/, '').split('?')
  const id = decodeURIComponent(path.replace(/^\/benchmarks\/?/, ''))
  return { bench: D.benchmarks.find((b) => b.id === id) ?? null, model: new URLSearchParams(query ?? '').get('model') }
}

/* ── Small pieces ──────────────────────────────────────────────────── */

function Swatch({ id }: { id: AgentId }) {
  return <i className={`kb-sw a${SLOT[id]}`} aria-hidden="true" />
}

function Legend() {
  return (
    <div className="kb-legend">
      {AGENTS.map((a) => (
        <span key={a.id}>
          <Swatch id={a.id} />
          {a.name}
        </span>
      ))}
    </div>
  )
}

function ViewToggle({ view, setView }: { view: 'chart' | 'table'; setView: (v: 'chart' | 'table') => void }) {
  return (
    <div className="seg sm" role="group" aria-label="View">
      <button className={view === 'chart' ? 'on' : ''} aria-pressed={view === 'chart'} onClick={() => setView('chart')}>Chart</button>
      <button className={view === 'table' ? 'on' : ''} aria-pressed={view === 'table'} onClick={() => setView('table')}>Table</button>
    </div>
  )
}

function csvCell(v: unknown): string {
  const s = v == null ? '' : String(v)
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

function downloadCsv(benches: Bench[], filename: string) {
  const head = ['benchmark', 'model', 'gpus', 'shape', 'description', 'weight', 'speed_of_light_ms', 'limit']
  for (const g of IDS) head.push(`${g}_ms`, `${g}_pct_of_speed_of_light`, `${g}_pytorch_ms`)
  head.push('fastest', 'faster_by')
  const lines = [head.join(',')]
  for (const b of benches) {
    for (const s of b.shapes) {
      const row: unknown[] = [b.id, D.models[b.model].name, b.gpus, s.name, s.label, s.weight, s.floor_ms.toFixed(5), BOUND[s.bound]]
      for (const g of IDS) row.push(s.results[g].ms, s.results[g].sol.toFixed(2), s.results[g].ref_ms)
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
    <button className="kb-dl" onClick={onClick} title="Download every input shape as CSV" aria-label="Download CSV">
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 2v8m0 0L4.8 6.8M8 10l3.2-3.2M3 13h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      CSV
    </button>
  )
}

/* ── Leaderboard ───────────────────────────────────────────────────── */

interface Standing {
  id: AgentId
  sol: number
  score: number
  benchWins?: number
  shapeWins: number
  checks: number
}

function Leaderboard({ rows, nBench, nShapes, nChecks, solNote }: { rows: Standing[]; nBench?: number; nShapes: number; nChecks: number; solNote: string }) {
  return (
    <div className="kb-scroll">
      <table className="kb-lb">
        <thead>
          <tr>
            <th className="kb-rank">#</th>
            <th>Agent</th>
            <th className="kb-lb-sol">
              Speed of light
              <small>{solNote} · higher is better</small>
            </th>
            {nBench !== undefined && (
              <th className="num">
                Benchmarks won
                <small>lower latency</small>
              </th>
            )}
            <th className="num">
              Input shapes won
              <small>lower latency</small>
            </th>
            <th className="num">
              Benchmark score
              <small>speedup over PyTorch</small>
            </th>
            <th className="num">
              Correctness
              <small>checks passed</small>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.id}>
              <td className="kb-rank tnum">{i + 1}</td>
              <td className="kb-lb-agent">
                <span className="kb-agent">
                  <Swatch id={r.id} />
                  {NAME[r.id]}
                </span>
              </td>
              <td className="kb-lb-sol" data-label="Speed of light">
                <span className="kb-meter-v tnum">{fmtPct(r.sol)}</span>
                <span className={`kb-meter a${SLOT[r.id]}`} aria-hidden="true">
                  <span style={{ width: `${Math.min(100, r.sol)}%` }} />
                </span>
              </td>
              {nBench !== undefined && (
                <td className="num tnum" data-label="Benchmarks won">
                  {r.benchWins} <span className="kb-of">of {nBench}</span>
                </td>
              )}
              <td className="num tnum" data-label="Input shapes won">
                {r.shapeWins} <span className="kb-of">of {nShapes}</span>
              </td>
              <td className="num tnum" data-label="Benchmark score">{fmtX(r.score)}</td>
              <td className="num tnum" data-label="Correctness">
                {r.checks} <span className="kb-of">of {nChecks}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ── Speed-of-light bar chart (shared by the overview and each benchmark) ── */

type ChartItem =
  | { kind: 'group'; key: string; title: string; detail: string }
  | {
      kind: 'row'
      key: string
      href?: string
      label: ReactNode
      sub: ReactNode
      values: Record<AgentId, number>
      lead: AgentId | null
      by: number
      leadNote?: string
      tip: (g: AgentId) => ReactNode
    }

const TICKS = [0, 25, 50, 75, 100]

function Gridlines() {
  return (
    <>
      {TICKS.slice(0, -1).map((t) => (
        <span key={t} className="kb-grid" style={{ left: `${t}%` }} />
      ))}
      <span className="kb-ref" style={{ left: '100%' }} />
    </>
  )
}

function SolChart({ items, labelHead }: { items: ChartItem[]; labelHead: string }) {
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null)

  return (
    <div className="kb-chart" onPointerLeave={() => setTip(null)}>
      <div className="kb-row kb-axis" aria-hidden="true">
        <div className="kb-lbl kb-colhead">{labelHead}</div>
        <div className="kb-plot">
          <span className="kb-reflabel">Speed of light</span>
          {TICKS.map((t) => (
            <span key={t} className={`kb-tick${t === 0 ? ' first' : ''}`} style={{ left: `${t}%` }}>
              {t}%
            </span>
          ))}
        </div>
        <div className="kb-right kb-colhead">Faster · by</div>
      </div>

      {items.map((it) => {
        if (it.kind === 'group') {
          return (
            <div key={it.key} className="kb-group">
              <h3>{it.title}</h3>
              <span>{it.detail}</span>
            </div>
          )
        }
        const body = (
          <>
            <div className="kb-lbl">
              <div className="kb-name">{it.label}</div>
              <div className="kb-sub">{it.sub}</div>
            </div>
            <div className="kb-plot">
              <Gridlines />
              <div className="kb-bars">
                {IDS.map((g) => {
                  const v = it.values[g]
                  const inside = v > 86
                  return (
                    <div
                      key={g}
                      className={`kb-bar a${SLOT[g]}${inside ? ' inside' : ''}`}
                      style={{ width: `${Math.min(100, v)}%` }}
                      onPointerMove={(e) => setTip({ x: e.clientX, y: e.clientY, body: it.tip(g) })}
                    >
                      <span className="kb-val tnum">{fmtPct(v)}</span>
                    </div>
                  )
                })}
              </div>
            </div>
            <div className="kb-right">
              {it.lead ? (
                <div className="kb-lead">
                  <Swatch id={it.lead} />
                  <span className="kb-lead-n">{NAME[it.lead]}</span>
                  <span className="kb-lead-x tnum">{fmtX(it.by)}</span>
                </div>
              ) : (
                <div className="kb-lead">Tie</div>
              )}
              {it.leadNote && <div className="kb-lead-note tnum">{it.leadNote}</div>}
            </div>
            {it.href && (
              <svg className="kb-chev" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="M6 3.5L10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </>
        )
        const aria = `${typeof it.label === 'string' ? it.label : ''}: ${IDS.map((g) => `${NAME[g]} ${fmtPct(it.values[g])} of speed of light`).join(', ')}`
        return it.href ? (
          <a key={it.key} className="kb-row kb-link" href={it.href} aria-label={`${aria}. Open details`}>
            {body}
          </a>
        ) : (
          <div key={it.key} className="kb-row" role="group" aria-label={aria}>
            {body}
          </div>
        )
      })}

      {tip && (
        <div className="kb-tip" style={{ left: Math.min(tip.x + 14, window.innerWidth - 250), top: Math.min(tip.y + 14, window.innerHeight - 150) }} role="presentation">
          {tip.body}
        </div>
      )}
    </div>
  )
}

function TipBody({ g, value, lines }: { g: AgentId; value: string; lines: [string, string][] }) {
  return (
    <>
      <div className="kb-tip-v tnum">{value}</div>
      <div className="kb-tip-who">
        <i className={`kb-key a${SLOT[g]}`} />
        {NAME[g]} · of speed of light
      </div>
      {lines.map(([k, v]) => (
        <div key={k} className="kb-tip-l">
          <span>{k}</span>
          <b className="tnum">{v}</b>
        </div>
      ))}
    </>
  )
}

/* ── Overview ──────────────────────────────────────────────────────── */

function standingsFor(benches: Bench[]): Standing[] {
  return IDS.map((g) => ({
    id: g,
    sol: geomean(benches.map((b) => b.agents[g].sol)),
    score: geomean(benches.map((b) => b.agents[g].score)),
    benchWins: benches.filter((b) => b.fastest === g).length,
    shapeWins: sum(benches.map((b) => b.shapes.filter((s) => s.fastest === g).length)),
    checks: sum(benches.map((b) => b.agents[g].checks_passed)),
  })).sort((a, b) => b.sol - a.sol)
}

function Overview({ initialModel }: { initialModel: string | null }) {
  const [model, setModel] = useState<string | null>(initialModel && MODEL_IDS.includes(initialModel) ? initialModel : null)
  const [view, setView] = useState<'chart' | 'table'>('chart')

  const pick = (m: string | null) => {
    setModel(m)
    history.replaceState(null, '', m ? `#/benchmarks?model=${m}` : '#/benchmarks')
  }

  const benches = useMemo(() => D.benchmarks.filter((b) => !model || b.model === model), [model])
  const standings = useMemo(() => standingsFor(benches), [benches])
  const nShapes = sum(benches.map((b) => b.shapes.length))
  const nChecks = sum(benches.map((b) => b.checks))
  const [first, second] = standings
  const lead = first.sol / second.sol

  const items: ChartItem[] = []
  for (const m of MODEL_IDS) {
    const group = benches.filter((b) => b.model === m)
    if (!group.length) continue
    items.push({ kind: 'group', key: m, title: D.models[m].name, detail: D.models[m].detail })
    for (const b of group) {
      items.push({
        kind: 'row',
        key: b.id,
        href: `#/benchmarks/${b.id}`,
        label: b.title,
        sub: `${b.phase} · ${b.gpus} · ${plural(b.shapes.length, 'shape')}`,
        values: Object.fromEntries(IDS.map((g) => [g, b.agents[g].sol])),
        lead: b.fastest,
        by: b.by,
        tip: (g) => (
          <TipBody
            g={g}
            value={fmtPct(b.agents[g].sol)}
            lines={[
              ['Input shapes won', `${b.agents[g].wins} of ${b.shapes.length}`],
              ['Benchmark score', fmtX(b.agents[g].score)],
            ]}
          />
        ),
      })
    }
  }

  return (
    <>
      <header className="kb-head">
        <div className="eyebrow">Benchmarks · {D.hardware}</div>
        <h1>Kernel benchmarks</h1>
        <p className="kb-lede">
          {AGENTS.map((a) => a.name).join(' and ')} each wrote optimized code for the same {D.benchmarks.length} inference workloads
          from {MODEL_IDS.map((m) => D.models[m].name).join(' and ')}, from single kernels up to a full decoder layer on four GPUs.
          Every solution passes the suite's correctness checks. This page compares how fast each one runs and how close it gets
          to the H200's speed of light.
        </p>
        <div className="kb-meta">
          <span>{plural(D.benchmarks.length, 'benchmark')}</span>
          <span>{N_SHAPES} input shapes</span>
          <span>Updated {fmtDate(LATEST)}</span>
          <button className="kb-linkbtn" onClick={() => document.getElementById('kb-method')?.scrollIntoView({ behavior: 'smooth' })}>
            Methodology
          </button>
        </div>
      </header>

      <div className="kb-filters">
        <span className="kb-filter-l">Model</span>
        <div className="seg" role="group" aria-label="Model">
          <button className={!model ? 'on' : ''} aria-pressed={!model} onClick={() => pick(null)}>
            All <span className="kb-count">{D.benchmarks.length}</span>
          </button>
          {MODEL_IDS.map((m) => (
            <button key={m} className={model === m ? 'on' : ''} aria-pressed={model === m} onClick={() => pick(m)}>
              {D.models[m].name} <span className="kb-count">{D.benchmarks.filter((b) => b.model === m).length}</span>
            </button>
          ))}
        </div>
      </div>

      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <h2>Leaderboard</h2>
            <p>
              {plural(benches.length, 'benchmark')}, {nShapes} input shapes. Ranked by the share of speed of light each agent reaches on average.
            </p>
          </div>
        </div>
        <Leaderboard rows={standings} nBench={benches.length} nShapes={nShapes} nChecks={nChecks} solNote="geometric mean" />
        <p className="kb-caption">
          {lead > 1.0005 ? (
            <>
              On average {NAME[first.id]}'s code runs <b className="tnum">{fmtX(lead)}</b> faster than {NAME[second.id]}'s across{' '}
              {benches.length === 1 ? 'this benchmark' : `these ${benches.length} benchmarks`} (geometric mean of the per-benchmark latency ratios).
            </>
          ) : (
            <>On average the agents' code runs at the same speed across these benchmarks.</>
          )}
        </p>
      </section>

      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <h2>Speed of light by benchmark</h2>
            <p>
              Share of the H200's speed of light each solution reaches: the weighted geometric mean over the benchmark's input shapes.
              Higher is better. Select a benchmark for its input shapes.
            </p>
          </div>
          <div className="kb-tools">
            <Legend />
            <div className="kb-tools-row">
              <ViewToggle view={view} setView={setView} />
              <DownloadButton onClick={() => downloadCsv(benches, model ? `kernel-benchmarks-${model}.csv` : 'kernel-benchmarks.csv')} />
            </div>
          </div>
        </div>
        {view === 'chart' ? (
          <SolChart items={items} labelHead="Benchmark" />
        ) : (
          <div className="kb-scroll">
            <table className="kb-table">
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>Model</th>
                  <th>GPUs</th>
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>% of speed of light</small>
                    </th>
                  ))}
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>benchmark score</small>
                    </th>
                  ))}
                  <th>Faster</th>
                  <th className="num">By</th>
                </tr>
              </thead>
              <tbody>
                {benches.map((b) => (
                  <tr key={b.id}>
                    <td>
                      <a href={`#/benchmarks/${b.id}`} className="kb-tlink">
                        {b.title}
                      </a>
                      <div className="kb-sub">{b.phase}</div>
                    </td>
                    <td>{D.models[b.model].name}</td>
                    <td>{b.gpus}</td>
                    {IDS.map((g) => (
                      <td key={g} className="num tnum">{fmtPct(b.agents[g].sol)}</td>
                    ))}
                    {IDS.map((g) => (
                      <td key={g} className="num tnum">{fmtX(b.agents[g].score)}</td>
                    ))}
                    <td>{b.fastest ? <span className="kb-agent"><Swatch id={b.fastest} />{NAME[b.fastest]}</span> : 'Tie'}</td>
                    <td className="num tnum">{fmtX(b.by)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <Methodology />

      <section className="kb-sources">
        <Disclosure summary={<span>Result files ({D.benchmarks.length * IDS.length})</span>}>
          <ul className="kb-files">
            {D.benchmarks.map((b) =>
              IDS.map((g) => (
                <li key={`${b.id}-${g}`}>
                  <span className="kb-agent">
                    <Swatch id={g} />
                    {NAME[g]}
                  </span>
                  <span className="mono">{b.agents[g].source}</span>
                </li>
              )),
            )}
          </ul>
        </Disclosure>
      </section>
    </>
  )
}

/* ── One benchmark ─────────────────────────────────────────────────── */

function BenchmarkPage({ b }: { b: Bench }) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  const idx = D.benchmarks.indexOf(b)
  const prev = D.benchmarks[idx - 1]
  const next = D.benchmarks[idx + 1]
  const model = D.models[b.model]

  const standings: Standing[] = IDS.map((g) => ({
    id: g,
    sol: b.agents[g].sol,
    score: b.agents[g].score,
    shapeWins: b.agents[g].wins,
    checks: b.agents[g].checks_passed,
  })).sort((x, y) => y.sol - x.sol)

  const order = byLatency(Object.fromEntries(IDS.map((g) => [g, b.agents[g].ms_geo])))
  const scoreOrder = [...IDS].sort((x, y) => b.agents[y].score - b.agents[x].score)
  const scoresDisagree = b.fastest !== null && scoreOrder[0] !== b.fastest

  const items: ChartItem[] = b.shapes.map((s) => {
    const fastFirst = byLatency(Object.fromEntries(IDS.map((g) => [g, s.results[g].ms])))
    return {
      kind: 'row',
      key: s.name,
      label: s.label,
      sub: (
        <>
          <span className="mono">{s.name}</span> · weight {s.weight} · speed of light {fmtMs(s.floor_ms)}
        </>
      ),
      values: Object.fromEntries(IDS.map((g) => [g, s.results[g].sol])),
      lead: s.fastest,
      by: s.by,
      leadNote: fastFirst.map((g) => fmtMs(s.results[g].ms)).join(' vs '),
      tip: (g) => (
        <TipBody
          g={g}
          value={fmtPct(s.results[g].sol)}
          lines={[
            ['Latency', fmtMs(s.results[g].ms)],
            ['Speed of light', `${fmtMs(s.floor_ms)} · ${BOUND[s.bound]}`],
            ['PyTorch reference', fmtMs(s.results[g].ref_ms)],
          ]}
        />
      ),
    }
  })

  const notes: ReactNode[] = []
  for (const g of IDS) {
    const r = b.agents[g]
    if (r.repeats) {
      notes.push(
        <>
          {NAME[g]} reported the middle of {r.repeats.runs} runs of the same code, which scored {fmtX(r.repeats.min)} to {fmtX(r.repeats.max)}.
        </>,
      )
    }
    if (r.rerun) {
      notes.push(
        <>
          A later re-run of {NAME[g]}'s code with the same evaluator ({fmtDate(r.rerun.date)}) scored {fmtX(r.rerun.score)}. Its weighted average latency
          was {Math.abs(100 * (r.rerun.ms_geo / r.ms_geo - 1)).toFixed(1)}% {r.rerun.ms_geo < r.ms_geo ? 'lower' : 'higher'} and every input shape stayed
          within {r.rerun.max_latency_diff_pct.toFixed(1)}% of the reported latency.
          {r.rerun.ms_geo < r.ms_geo === r.rerun.score < r.score &&
            ` The score moved the other way because that run timed the PyTorch reference ${r.rerun.score < r.score ? 'faster' : 'slower'}.`}
        </>,
      )
    }
    if (r.floor_recomputed) {
      notes.push(
        <>
          {NAME[g]}'s saved run computed speed of light without the FP32 work, so its saved percentages are lower on the compute-bound shapes.
          This page recomputes speed of light the same way for every agent.
        </>,
      )
    }
  }
  for (const n of b.notes) notes.push(n)

  return (
    <>
      <nav className="crumbs" aria-label="Breadcrumb">
        <a href="#/benchmarks">Kernel benchmarks</a>
        <span aria-hidden="true">/</span>
        <a href={`#/benchmarks?model=${b.model}`}>{model.name}</a>
        <span aria-hidden="true">/</span>
        <span>{b.title}</span>
      </nav>

      <header className="kb-head kb-head-bench">
        <div className="eyebrow">
          {model.name} · {b.gpus} · {b.phase}
        </div>
        <h1>{b.title}</h1>
        <p className="kb-lede">{b.blurb}</p>
        <div className="kb-meta">
          <span>{plural(b.shapes.length, 'input shape')}</span>
          <span>{plural(b.checks, 'correctness check')}</span>
          <span className="mono">{b.id}</span>
        </div>
      </header>

      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <h2>Leaderboard</h2>
            <p>Ranked by the share of speed of light reached, a weighted geometric mean over the input shapes.</p>
          </div>
        </div>
        <Leaderboard rows={standings} nShapes={b.shapes.length} nChecks={b.checks} solNote="weighted geometric mean" />
        <p className="kb-caption">
          {b.fastest ? (
            <>
              {NAME[order[0]]}'s code runs <b className="tnum">{fmtX(b.by)}</b> faster than {NAME[order[1]]}'s on this benchmark (weighted geometric mean
              of latency over {plural(b.shapes.length, 'input shape')}).
              {scoresDisagree && (
                <>
                  {' '}The benchmark scores rank the other way because each run divides by the PyTorch reference time it measured itself, and those
                  timings differ between runs.
                </>
              )}
            </>
          ) : (
            <>Both agents' code runs at the same speed on this benchmark.</>
          )}
        </p>
      </section>

      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <h2>Speed of light by input shape</h2>
            <p>
              Share of the H200's speed of light each solution reaches on every input shape. Higher is better. Under each shape: its weight in the
              average and its speed-of-light time. On the right: both latencies, fastest first.
            </p>
          </div>
          <div className="kb-tools">
            <Legend />
            <div className="kb-tools-row">
              <ViewToggle view={view} setView={setView} />
              <DownloadButton onClick={() => downloadCsv([b], `${b.id.replace('/', '-')}.csv`)} />
            </div>
          </div>
        </div>
        {view === 'chart' ? (
          <SolChart items={items} labelHead="Input shape" />
        ) : (
          <div className="kb-scroll">
            <table className="kb-table">
              <thead>
                <tr>
                  <th>Input shape</th>
                  <th className="num">Weight</th>
                  <th className="num">
                    Speed of light
                    <small>set by</small>
                  </th>
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>latency</small>
                    </th>
                  ))}
                  <th>Faster</th>
                  <th className="num">By</th>
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>% of speed of light</small>
                    </th>
                  ))}
                  {IDS.map((g) => (
                    <th key={g} className="num">
                      PyTorch
                      <small>{NAME[g]}'s run</small>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {b.shapes.map((s) => (
                  <tr key={s.name}>
                    <td>
                      {s.label}
                      <div className="kb-sub mono">{s.name}</div>
                    </td>
                    <td className="num tnum">{s.weight}</td>
                    <td className="num tnum">
                      {fmtMs(s.floor_ms)}
                      <div className="kb-sub">{BOUND[s.bound]}</div>
                    </td>
                    {IDS.map((g) => (
                      <td key={g} className="num tnum">{fmtMs(s.results[g].ms)}</td>
                    ))}
                    <td>{s.fastest ? <span className="kb-agent"><Swatch id={s.fastest} />{NAME[s.fastest]}</span> : 'Tie'}</td>
                    <td className="num tnum">{fmtX(s.by)}</td>
                    {IDS.map((g) => (
                      <td key={g} className="num tnum">{fmtPct(s.results[g].sol)}</td>
                    ))}
                    {IDS.map((g) => (
                      <td key={g} className="num tnum">{fmtMs(s.results[g].ref_ms)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {notes.length > 0 && (
        <section className="card kb-card kb-notes">
          <h2>About these results</h2>
          <ul>
            {notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </section>
      )}

      <section className="kb-sources">
        <Disclosure summary={<span>Result files ({IDS.length})</span>}>
          <ul className="kb-files">
            {IDS.map((g) => (
              <li key={g}>
                <span className="kb-agent">
                  <Swatch id={g} />
                  {NAME[g]}
                </span>
                <span className="mono">{b.agents[g].source}</span>
                {b.agents[g].measured && <span className="kb-sub">measured {fmtDate(b.agents[g].measured!)} (UTC)</span>}
              </li>
            ))}
          </ul>
        </Disclosure>
      </section>

      <nav className="kb-pager" aria-label="Other benchmarks">
        {prev ? (
          <a href={`#/benchmarks/${prev.id}`}>
            <span className="kb-sub">Previous</span>
            <span>{prev.title}</span>
            <span className="kb-sub">{D.models[prev.model].name} · {prev.phase}</span>
          </a>
        ) : (
          <span />
        )}
        {next && (
          <a href={`#/benchmarks/${next.id}`} className="next">
            <span className="kb-sub">Next</span>
            <span>{next.title}</span>
            <span className="kb-sub">{D.models[next.model].name} · {next.phase}</span>
          </a>
        )}
      </nav>
    </>
  )
}

/* ── Methodology ───────────────────────────────────────────────────── */

function Methodology() {
  const r = D.rates
  const older = D.benchmarks.filter((b) => b.notes.some((n) => n.includes('earlier copy of the evaluator'))).length
  const standalone = D.benchmarks.filter((b) => b.notes.some((n) => n.includes('standalone evaluator'))).length
  return (
    <section className="card kb-card kb-method" id="kb-method">
      <h2>Methodology</h2>
      <dl>
        <div>
          <dt>Benchmarks</dt>
          <dd>
            Each benchmark is a task in the H200 suite: an unoptimized PyTorch reference, input shapes taken from real serving with weights, and
            correctness checks that add edge cases to the scored shapes. Agents may write any CUDA, Triton or PyTorch code. A solution must pass every
            check before it is timed.
          </dd>
        </div>
        <div>
          <dt>Latency</dt>
          <dd>
            The median of 12 to 20 timed runs after warmup, with the L2 cache flushed before each run. On four GPUs, each run counts the slowest GPU.
            Lower is better. A benchmark or shape is won by the agent with the lower latency.
          </dd>
        </div>
        <div>
          <dt>Speed of light</dt>
          <dd>
            The fastest the H200 could do the work. For each input shape the suite's model counts the bytes that must cross HBM, the Tensor Core and
            FP32 math, and for the four-GPU layer the NVLink all-reduces. Each is timed at the H200 rates the suite measured ({r.hbm_tbs} TB/s HBM;{' '}
            {r.bf16_tflops} BF16, {r.fp8_tflops.toLocaleString('en-US')} FP8 and {r.fp32_tflops} FP32 TFLOPS, with the math times added together;{' '}
            {r.nvlink_tbs * 1000} GB/s NVLink plus {r.nvlink_lat_us} µs per all-reduce), and the limit is the longest of these times. Share of speed of light is that limit divided by the measured latency, so 100% would mean nothing is
            left to gain.
          </dd>
        </div>
        <div>
          <dt>Benchmark score</dt>
          <dd>
            The suite's own score: the weighted geometric mean of PyTorch reference latency divided by solution latency. Each run times the reference
            itself, so two agents' scores divide by slightly different reference timings. Wins and rankings on this page use latency and speed of light,
            which do not depend on the reference.
          </dd>
        </div>
        <div>
          <dt>Averages</dt>
          <dd>
            Within a benchmark: a weighted geometric mean over its input shapes, with the suite's weights. Across benchmarks: a plain geometric mean
            that counts each benchmark once. "Faster by" is the ratio of the two latencies, or of their weighted geometric means for a whole benchmark.
          </dd>
        </div>
        <div>
          <dt>Runs</dt>
          <dd>
            Results come from each agent's saved full-mode runs on NVIDIA H200 through Modal. For {older} of the {D.benchmarks.length} benchmarks,
            GPT-6.3 Astra's runs used an earlier copy of the evaluator that does not wait for the GPU to go idle before each timed run, which can make
            short kernels look faster{standalone > 0 ? `; for ${standalone} it used its own standalone evaluator` : ''}. Each benchmark page says which
            evaluator its runs used and lists the result files, with run dates where the files record them.
          </dd>
        </div>
      </dl>
    </section>
  )
}

/* ── Page ──────────────────────────────────────────────────────────── */

export function Benchmarks() {
  const { bench, model } = useBenchRoute()
  useEffect(() => {
    window.scrollTo({ top: 0 })
  }, [bench?.id])

  return <main className="page kb-page">{bench ? <BenchmarkPage key={bench.id} b={bench} /> : <Overview initialModel={model} />}</main>
}
