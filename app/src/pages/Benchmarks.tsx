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
  spec?: BenchSpec
  agents: Record<AgentId, AgentResult>
  fastest: AgentId | null
  by: number
  notes: string[]
  shapes: Shape[]
}

interface Dataset {
  hardware: string
  repo?: string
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
const fmtList = (xs: string[]) => (xs.length <= 2 ? xs.join(' and ') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`)

const LATEST = D.benchmarks.flatMap((b) => IDS.map((g) => b.agents[g]?.measured)).filter(Boolean).sort().pop() as string
const N_SHAPES = sum(D.benchmarks.map((b) => b.shapes.length))
const presentIds = (b: Bench) => IDS.filter((g) => g in b.agents)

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
  for (const g of IDS) head.push(`${g}_ms`, `${g}_pytorch_ms`, `${g}_speedup_over_pytorch`, `${g}_pct_of_speed_of_light`)
  head.push('fastest', 'faster_by')
  const lines = [head.join(',')]
  for (const b of benches) {
    for (const s of b.shapes) {
      const row: unknown[] = [b.id, D.models[b.model].name, b.gpus, s.name, s.label, s.weight, s.floor_ms.toFixed(5), BOUND[s.bound]]
      for (const g of IDS) {
        const sr = s.results[g]
        if (sr) row.push(sr.ms, sr.ref_ms, (sr.ref_ms / sr.ms).toFixed(3), sr.sol.toFixed(2))
        else row.push('', '', '', '')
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
  /** Scale-invariant inverse efficiency key used for ranking (1 / geomean SoL, identical to geomean ms when all agents run the same benchmarks). */
  lat: number
  score: number
  benchWins?: number
  benchTotal?: number
  shapeWins: number
  shapeTotal: number
  checks: number
  checksTotal: number
}

function Leaderboard({ rows, nBench, scoreNote }: { rows: Standing[]; nBench?: number; nShapes: number; nChecks: number; scoreNote: string }) {
  const top = Math.max(...rows.map((r) => r.score))
  return (
    <div className="kb-scroll">
      <table className="kb-lb">
        <thead>
          <tr>
            <th className="kb-rank">#</th>
            <th>Agent</th>
            <th className="kb-lb-main">
              Speedup over PyTorch
              <small>{scoreNote} · higher is better</small>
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
                {nBench !== undefined && r.benchTotal !== undefined && r.benchTotal < nBench && (
                  <div className="kb-sub">{r.benchTotal} of {nBench} benchmarks</div>
                )}
              </td>
              <td className="kb-lb-main" data-label="Speedup over PyTorch">
                <span className="kb-meter-v tnum">{fmtX(r.score)}</span>
                <span className={`kb-meter a${SLOT[r.id]}`} aria-hidden="true">
                  <span style={{ width: `${(100 * r.score) / top}%` }} />
                </span>
              </td>
              {nBench !== undefined && (
                <td className="num tnum" data-label="Benchmarks won">
                  {r.benchWins} <span className="kb-of">of {r.benchTotal ?? nBench}</span>
                </td>
              )}
              <td className="num tnum" data-label="Input shapes won">
                {r.shapeWins} <span className="kb-of">of {r.shapeTotal}</span>
              </td>
              <td className="num tnum" data-label="Correctness">
                {r.checks} <span className="kb-of">of {r.checksTotal}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ── Panel chart: one small bar chart per benchmark or input shape ─────
   Each panel has its own scale from zero, so within a panel the bar lengths
   compare directly (their ratio is the speedup); panels are not compared. */

interface Panel {
  key: string
  href?: string
  title: ReactNode
  sub: ReactNode
  values: Record<AgentId, number>
  lead: AgentId | null
  by: number
  tip: (g: AgentId) => ReactNode
}

interface PanelGroup {
  key: string
  title?: string
  detail?: string
  panels: Panel[]
}

function Chevron() {
  return (
    <svg className="kb-chev" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <path d="M6 3.5L10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function PanelChart({ groups, fmt, metric }: { groups: PanelGroup[]; fmt: (v: number) => string; metric: string }) {
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null)

  return (
    <div className="kb-chart" onPointerLeave={() => setTip(null)}>
      {groups.map((gr) => (
        <div key={gr.key} className="kb-pgroup">
          {gr.title && (
            <div className="kb-group">
              <h3>{gr.title}</h3>
              <span>{gr.detail}</span>
            </div>
          )}
          <div className="kb-panels">
            {gr.panels.map((p) => {
              const pIds = IDS.filter((g) => g in p.values)
              const max = Math.max(...pIds.map((g) => p.values[g]))
              const body = (
                <>
                  <div className="kb-ptitle">
                    <span>{p.title}</span>
                    {p.href && <Chevron />}
                  </div>
                  <div className="kb-sub">{p.sub}</div>
                  <div className="kb-pbars">
                    {pIds.map((g) => (
                      <div key={g} className="kb-prow">
                        <span className="kb-pname">{NAME[g]}</span>
                        <span className="kb-ptrack">
                          <span
                            className={`kb-bar a${SLOT[g]}`}
                            style={{ width: `${(100 * p.values[g]) / max}%` }}
                            onPointerMove={(e) => setTip({ x: e.clientX, y: e.clientY, body: p.tip(g) })}
                          >
                            <span className="kb-val tnum">{fmt(p.values[g])}</span>
                          </span>
                        </span>
                      </div>
                    ))}
                  </div>
                  <div className="kb-plead">
                    {p.lead ? (
                      <>
                        <Swatch id={p.lead} />
                        <span className="kb-lead-n">{NAME[p.lead]}</span>
                        <span className="kb-lead-x tnum">{fmtX(p.by)} faster</span>
                      </>
                    ) : (
                      <span className="kb-lead-n">Same speed</span>
                    )}
                  </div>
                </>
              )
              const name = typeof p.title === 'string' ? p.title : p.key
              const aria = `${name}, ${metric}: ${pIds.map((g) => `${NAME[g]} ${fmt(p.values[g])}`).join(', ')}. ${
                p.lead ? `${NAME[p.lead]} ${fmtX(p.by)} faster` : 'Same speed'
              }`
              return p.href ? (
                <a key={p.key} className="kb-panel kb-link" href={p.href} aria-label={`${aria}. Open details`}>
                  {body}
                </a>
              ) : (
                <div key={p.key} className="kb-panel" role="group" aria-label={aria}>
                  {body}
                </div>
              )
            })}
          </div>
        </div>
      ))}

      {tip && (
        <div className="kb-tip" style={{ left: Math.min(tip.x + 14, window.innerWidth - 260), top: Math.min(tip.y + 14, window.innerHeight - 160) }} role="presentation">
          {tip.body}
        </div>
      )}
    </div>
  )
}

function TipBody({ g, value, what, lines }: { g: AgentId; value: string; what: string; lines: [string, string][] }) {
  return (
    <>
      <div className="kb-tip-v tnum">{value}</div>
      <div className="kb-tip-who">
        <i className={`kb-key a${SLOT[g]}`} />
        {NAME[g]} · {what}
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

function CardHead({ title, children, tools }: { title: string; children?: ReactNode; tools?: ReactNode }) {
  return (
    <div className="kb-card-head">
      <div>
        <h2>{title}</h2>
        {children && <p>{children}</p>}
      </div>
      {tools && <div className="kb-tools">{tools}</div>}
    </div>
  )
}

function ChartTools({ view, setView, onCsv }: { view: 'chart' | 'table'; setView: (v: 'chart' | 'table') => void; onCsv: () => void }) {
  return (
    <>
      <Legend />
      <div className="kb-tools-row">
        <ViewToggle view={view} setView={setView} />
        <DownloadButton onClick={onCsv} />
      </div>
    </>
  )
}

function FastCell({ id }: { id: AgentId | null }) {
  return id ? (
    <span className="kb-agent">
      <Swatch id={id} />
      {NAME[id]}
    </span>
  ) : (
    <>Same</>
  )
}

function sourceUrl(source: string): string | null {
  if (!D.repo) return null
  const prefix = 'inference-and-kernels-bench/'
  if (!source.startsWith(prefix)) return null
  return `${D.repo}/blob/main/${source.slice(prefix.length)}`
}

/* ── Minimal safe Markdown renderer for task PROMPT.md ─────────────── */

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
    const raw = lines[i]
    const trimmed = raw.trim()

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
      const level = hm[1].length
      const content = renderInline(hm[2])
      if (level <= 2) nodes.push(<h3 key={k++}>{content}</h3>)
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

function ProblemSpec({ b, bIds }: { b: Bench; bIds: AgentId[] }) {
  const [copied, setCopied] = useState(false)
  const sp = b.spec
  if (!sp) return null

  const tol = sp.tolerance
  const refFile = sp.files.find((f) => f.name === 'reference.py')
  const promptFile = sp.files.find((f) => f.name === 'PROMPT.md')
  const solAgents = bIds.filter((g) => g in sp.solutions)

  const copyRef = () => {
    navigator.clipboard?.writeText(sp.reference_py).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    })
  }

  return (
    <section className="card kb-card kb-spec" id="kb-spec">
      <div className="kb-card-head">
        <div>
          <h2>Problem &amp; specification</h2>
          <p>
            Exact task contract, numerical precision rules, and PyTorch reference given to every agent before optimization.
          </p>
        </div>
        <div className="kb-tools">
          <a href={sp.repo_url} target="_blank" rel="noreferrer" className="kb-dl">
            Task on GitHub ↗
          </a>
        </div>
      </div>

      <div className="kb-spec-body">
        <div className="kb-spec-cols">
          {sp.overview && (
            <div>
              <div className="kb-spec-k">What it computes</div>
              <p className="kb-spec-p">{sp.overview}</p>
            </div>
          )}
          {sp.why && (
            <div>
              <div className="kb-spec-k">{b.id.startsWith('deepseektp4/') ? 'Distributed layout' : 'Why this kernel matters'}</div>
              <p className="kb-spec-p">{sp.why}</p>
            </div>
          )}
        </div>

        <div className="kb-spec-contract">
          <div className="kb-spec-row">
            <span className="kb-spec-k">Entry point</span>
            <code className="kb-entry mono">{sp.entry}</code>
          </div>

          <div className="kb-spec-chips">
            <span className="kb-chip">Target <b>{sp.arch}</b></span>
            <span className="kb-chip">
              Shapes <b>{b.shapes.length} scored{sp.nearby_shapes ? ` + ${sp.nearby_shapes} edge` : ''}</b>
            </span>
            {sp.reps != null && <span className="kb-chip">Timed <b>{sp.reps} reps</b></span>}
            {tol.atol != null && <span className="kb-chip">atol <b>{tol.atol}</b></span>}
            {tol.rtol != null && <span className="kb-chip">rtol <b>{tol.rtol}</b></span>}
            {tol.mean_err_ratio != null && <span className="kb-chip">FP64 mean err <b>≤ {tol.mean_err_ratio}×</b></span>}
            {tol.max_err_ratio != null && <span className="kb-chip">FP64 max err <b>≤ {tol.max_err_ratio}×</b></span>}
            {sp.cuda_graph_safe && <span className="kb-chip"><b>CUDA-graph safe</b> (no host syncs)</span>}
          </div>

          {sp.precision && (
            <div className="kb-spec-prec">
              <span className="kb-spec-k">Precision &amp; rounding rule</span>
              <p className="kb-spec-p">{sp.precision}</p>
            </div>
          )}
        </div>

        <div className="kb-spec-links">
          <div className="kb-spec-linkrow">
            <span className="kb-spec-k">Task files</span>
            <div className="kb-pill-row">
              {sp.files.map((f) => (
                <a key={f.name} href={f.url} target="_blank" rel="noreferrer" className="kb-filepill mono">
                  {f.name} ↗
                </a>
              ))}
            </div>
          </div>

          {solAgents.length > 0 && (
            <div className="kb-spec-linkrow">
              <span className="kb-spec-k">Published solutions</span>
              <div className="kb-pill-row">
                {solAgents.map((g) => {
                  const sol = sp.solutions[g]
                  return (
                    <a key={g} href={sol.url} target="_blank" rel="noreferrer" className="kb-solpill">
                      <Swatch id={g} />
                      <span>{NAME[g]}</span>
                      <span className="kb-solfiles mono">{sol.files.map((f) => f.name).join(', ')}</span>
                      <span aria-hidden="true">↗</span>
                    </a>
                  )
                })}
              </div>
            </div>
          )}
        </div>

        <div className="kb-spec-disclosures">
          <Disclosure summary={<span>Full task specification (<span className="mono">PROMPT.md</span>)</span>}>
            <div className="kb-disc-bar">
              <span className="kb-sub">Verbatim brief given to every agent</span>
              {promptFile && (
                <a href={promptFile.url} target="_blank" rel="noreferrer" className="kb-linkbtn">
                  Open PROMPT.md on GitHub ↗
                </a>
              )}
            </div>
            <PromptMarkdown text={sp.prompt_md} />
          </Disclosure>

          <Disclosure summary={<span>PyTorch reference implementation (<span className="mono">reference.py</span>)</span>}>
            <div className="kb-disc-bar">
              <span className="kb-sub">Ground-truth contract (<span className="mono">reference()</span> &amp; FP64 <span className="mono">exact()</span>)</span>
              <div className="kb-tools-row">
                <button type="button" className="kb-dl" onClick={copyRef}>
                  {copied ? 'Copied' : 'Copy'}
                </button>
                {refFile && (
                  <a href={refFile.url} target="_blank" rel="noreferrer" className="kb-dl">
                    GitHub ↗
                  </a>
                )}
              </div>
            </div>
            <pre className="kb-code kb-code-ref">
              <code>{sp.reference_py}</code>
            </pre>
          </Disclosure>
        </div>
      </div>
    </section>
  )
}

/* ── Overview ──────────────────────────────────────────────────────── */

function standingsFor(benches: Bench[]): Standing[] {
  return IDS.filter((g) => benches.some((b) => g in b.agents)).map((g) => {
    const mine = benches.filter((b) => g in b.agents)
    return {
      id: g,
      lat: 100 / geomean(mine.map((b) => b.agents[g].sol)),
      score: geomean(mine.map((b) => b.agents[g].score)),
      benchWins: mine.filter((b) => b.fastest === g).length,
      benchTotal: mine.length,
      shapeWins: sum(mine.map((b) => b.shapes.filter((s) => s.fastest === g).length)),
      shapeTotal: sum(mine.map((b) => b.shapes.length)),
      checks: sum(mine.map((b) => b.agents[g].checks_passed)),
      checksTotal: sum(mine.map((b) => b.checks)),
    }
  }).sort((a, b) => a.lat - b.lat)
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
  const shared = benches.filter((b) => first.id in b.agents && second.id in b.agents)
  const lead = shared.length ? geomean(shared.map((b) => b.agents[second.id].ms_geo / b.agents[first.id].ms_geo)) : second.lat / first.lat
  const scoreLeader = [...standings].sort((a, b) => b.score - a.score)[0].id
  const these = benches.length === 1 ? 'this benchmark' : `these ${benches.length} benchmarks`

  const groups: PanelGroup[] = MODEL_IDS.filter((m) => benches.some((b) => b.model === m)).map((m) => ({
    key: m,
    title: D.models[m].name,
    detail: D.models[m].detail,
    panels: benches
      .filter((b) => b.model === m)
      .map((b) => ({
        key: b.id,
        href: `#/benchmarks/${b.id}`,
        title: b.title,
        sub: `${b.phase} · ${b.gpus} · ${plural(b.shapes.length, 'input shape')}`,
        values: Object.fromEntries(presentIds(b).map((g) => [g, b.agents[g].score])),
        lead: b.fastest,
        by: b.by,
        tip: (g: AgentId) => (
          <TipBody
            g={g}
            value={fmtX(b.agents[g].score)}
            what="speedup over PyTorch"
            lines={[
              ['Input shapes won', `${b.agents[g].wins} of ${b.shapes.length}`],
              ['Checks passed', `${b.agents[g].checks_passed} of ${b.checks}`],
            ]}
          />
        ),
      })),
  }))

  return (
    <>
      <header className="kb-head">
        <div className="eyebrow">Benchmarks · {D.hardware}</div>
        <h1>Inference &amp; Kernels Bench</h1>
        <p className="kb-lede">
          {fmtList(AGENTS.map((a) => a.name))} each wrote optimized code for the same {D.benchmarks.length} inference workloads
          from {fmtList(MODEL_IDS.map((m) => D.models[m].name))}, from single kernels up to a full decoder layer on four GPUs.
          Every solution passes the suite's correctness checks. This page compares how fast each one runs: its latency on every input
          shape and its speedup over the suite's PyTorch reference.
        </p>
        <div className="kb-meta">
          <span>{plural(D.benchmarks.length, 'benchmark')}</span>
          <span>{N_SHAPES} input shapes</span>
          <span>Updated {fmtDate(LATEST)}</span>
          <button className="kb-linkbtn" onClick={() => document.getElementById('kb-method')?.scrollIntoView({ behavior: 'smooth' })}>
            Methodology
          </button>
          {D.repo && (
            <a href={D.repo} target="_blank" rel="noreferrer" className="kb-linkbtn">
              Suite on GitHub ↗
            </a>
          )}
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
        <CardHead title="Leaderboard">
          {plural(benches.length, 'benchmark')}, {nShapes} input shapes. Ranked by latency: the geometric mean over the benchmarks.
        </CardHead>
        <Leaderboard rows={standings} nBench={benches.length} nShapes={nShapes} nChecks={nChecks} scoreNote="geometric mean" />
        <p className="kb-caption">
          {lead > 1.0005 ? (
            <>
              On average {NAME[first.id]}'s code runs <b className="tnum">{fmtX(lead)}</b> faster than {NAME[second.id]}'s across {these}{' '}
              (geometric mean of the per-benchmark latency ratios).
              {scoreLeader !== first.id && ' The average speedup over PyTorch ranks the other way because each run times the reference itself.'}
            </>
          ) : (
            <>On average the agents' code runs at the same speed across {these}.</>
          )}
        </p>
      </section>

      <section className="card kb-card">
        <CardHead
          title="Speedup over PyTorch by benchmark"
          tools={<ChartTools view={view} setView={setView} onCsv={() => downloadCsv(benches, model ? `inference-kernels-bench-${model}.csv` : 'inference-kernels-bench.csv')} />}
        >
          How many times faster than the suite's PyTorch reference each solution runs: the benchmark score, a weighted geometric mean over its
          input shapes. Higher is better. Each panel has its own scale from zero. Under the bars: whose code runs faster, by the ratio of latencies.
          Select a benchmark for its input shapes.
        </CardHead>
        {view === 'chart' ? (
          <PanelChart groups={groups} fmt={fmtX} metric="speedup over PyTorch" />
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
                      <small>speedup over PyTorch</small>
                    </th>
                  ))}
                  <th>Faster</th>
                  <th className="num">
                    By
                    <small>latency ratio</small>
                  </th>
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
                      <td key={g} className="num tnum">{b.agents[g] ? fmtX(b.agents[g].score) : '—'}</td>
                    ))}
                    <td>
                      <FastCell id={b.fastest} />
                    </td>
                    <td className="num tnum">{fmtX(b.by)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card kb-card">
        <CardHead title="Speed of light">
          For reference: how close each solution gets to the fastest the H200 could do the work (see Methodology). The speed-of-light time
          divided by the measured latency, a weighted geometric mean over each benchmark's input shapes. 100% would leave nothing to gain.
        </CardHead>
        <div className="kb-scroll">
          <table className="kb-table">
            <thead>
              <tr>
                <th>Benchmark</th>
                <th>Model</th>
                {IDS.map((g) => (
                  <th key={g} className="num">
                    {NAME[g]}
                    <small>share of speed of light</small>
                  </th>
                ))}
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
                  {IDS.map((g) => (
                    <td key={g} className="num tnum">{b.agents[g] ? fmtPct(b.agents[g].sol) : '—'}</td>
                  ))}
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td>Geometric mean</td>
                <td />
                {IDS.map((g) => {
                  const mine = benches.filter((b) => g in b.agents)
                  return <td key={g} className="num tnum">{mine.length ? fmtPct(geomean(mine.map((b) => b.agents[g].sol))) : '—'}</td>
                })}
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      <Methodology />

      <section className="kb-sources">
        <Disclosure summary={<span>Result files ({sum(D.benchmarks.map((b) => presentIds(b).length))})</span>}>
          <ul className="kb-files">
            {D.benchmarks.map((b) =>
              presentIds(b).map((g) => (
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

  const bIds = presentIds(b)
  const standings: Standing[] = bIds.map((g) => ({
    id: g,
    lat: b.agents[g].ms_geo,
    score: b.agents[g].score,
    shapeWins: b.agents[g].wins,
    shapeTotal: b.shapes.length,
    checks: b.agents[g].checks_passed,
    checksTotal: b.checks,
  })).sort((x, y) => x.lat - y.lat)

  const order = standings.map((r) => r.id)
  const scoreOrder = [...bIds].sort((x, y) => b.agents[y].score - b.agents[x].score)
  const scoresDisagree = b.fastest !== null && scoreOrder[0] !== b.fastest
  const speedup = (s: Shape, g: AgentId) => s.results[g].ref_ms / s.results[g].ms

  const groups: PanelGroup[] = [
    {
      key: 'shapes',
      panels: b.shapes.map((s) => ({
        key: s.name,
        title: s.label,
        sub: (
          <>
            <span className="mono">{s.name}</span> · weight {s.weight}
          </>
        ),
        values: Object.fromEntries(bIds.map((g) => [g, s.results[g].ms])),
        lead: s.fastest,
        by: s.by,
        tip: (g: AgentId) => (
          <TipBody
            g={g}
            value={fmtMs(s.results[g].ms)}
            what="median latency"
            lines={[
              ...(s.results[g].min_ms != null ? [['Fastest run', fmtMs(s.results[g].min_ms!)] as [string, string]] : []),
              ['PyTorch reference', fmtMs(s.results[g].ref_ms)],
              ['Speedup over PyTorch', fmtX(speedup(s, g))],
            ]}
          />
        ),
      })),
    },
  ]

  const notes: ReactNode[] = []
  for (const g of bIds) {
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
          The speed-of-light table on this page recomputes it the same way for every agent.
        </>,
      )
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
          {b.spec && (
            <>
              <button className="kb-linkbtn" onClick={() => document.getElementById('kb-spec')?.scrollIntoView({ behavior: 'smooth' })}>
                Problem &amp; spec
              </button>
              <a href={b.spec.repo_url} target="_blank" rel="noreferrer" className="kb-linkbtn">
                View on GitHub ↗
              </a>
            </>
          )}
        </div>
      </header>

      <ProblemSpec b={b} bIds={bIds} />

      <section className="card kb-card">
        <CardHead title="Leaderboard">Ranked by latency, a weighted geometric mean over the input shapes.</CardHead>
        <Leaderboard rows={standings} nShapes={b.shapes.length} nChecks={b.checks} scoreNote="benchmark score" />
        <p className="kb-caption">
          {b.fastest ? (
            <>
              {NAME[order[0]]}'s code runs <b className="tnum">{fmtX(b.by)}</b> faster than {NAME[order[1]]}'s on this benchmark (weighted geometric mean
              of latency over {plural(b.shapes.length, 'input shape')}).
              {scoresDisagree && (
                <>
                  {' '}The speedups over PyTorch rank the other way because each run divides by the PyTorch reference time it measured itself, and
                  those timings differ between runs.
                </>
              )}
            </>
          ) : (
            <>The top agents' code runs at the same speed on this benchmark.</>
          )}
        </p>
      </section>

      <section className="card kb-card">
        <CardHead
          title="Latency by input shape"
          tools={<ChartTools view={view} setView={setView} onCsv={() => downloadCsv([b], `${b.id.replace('/', '-')}.csv`)} />}
        >
          Median latency of each solution on every input shape. Lower is better. Each panel has its own scale from zero, so bar lengths compare
          directly (the speedup named under them compares the fastest to the runner-up). Hover a bar for the PyTorch reference.
        </CardHead>
        {view === 'chart' ? (
          <PanelChart groups={groups} fmt={fmtMs} metric="median latency" />
        ) : (
          <div className="kb-scroll">
            <table className="kb-table">
              <thead>
                <tr>
                  <th>Input shape</th>
                  <th className="num">Weight</th>
                  {bIds.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>latency</small>
                    </th>
                  ))}
                  <th>Faster</th>
                  <th className="num">By</th>
                  {bIds.map((g) => (
                    <th key={g} className="num">
                      {NAME[g]}
                      <small>speedup over PyTorch</small>
                    </th>
                  ))}
                  {bIds.map((g) => (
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
                    {bIds.map((g) => (
                      <td key={g} className="num tnum">{fmtMs(s.results[g].ms)}</td>
                    ))}
                    <td>
                      <FastCell id={s.fastest} />
                    </td>
                    <td className="num tnum">{fmtX(s.by)}</td>
                    {bIds.map((g) => (
                      <td key={g} className="num tnum">{fmtX(speedup(s, g))}</td>
                    ))}
                    {bIds.map((g) => (
                      <td key={g} className="num tnum">{fmtMs(s.results[g].ref_ms)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card kb-card">
        <CardHead title="Speed of light">
          For reference: the fastest the H200 could run each input shape, what sets that limit, and how close each solution gets (speed-of-light
          time divided by measured latency; see Methodology). 100% would leave nothing to gain.
        </CardHead>
        <div className="kb-scroll">
          <table className="kb-table">
            <thead>
              <tr>
                <th>Input shape</th>
                <th className="num">Speed of light</th>
                <th>Set by</th>
                {bIds.map((g) => (
                  <th key={g} className="num">
                    {NAME[g]}
                    <small>share of speed of light</small>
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
                  <td className="num tnum">{fmtMs(s.floor_ms)}</td>
                  <td>{BOUND[s.bound]}</td>
                  {bIds.map((g) => (
                    <td key={g} className="num tnum">{fmtPct(s.results[g].sol)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td>Weighted geometric mean</td>
                <td />
                <td />
                {bIds.map((g) => (
                  <td key={g} className="num tnum">{fmtPct(b.agents[g].sol)}</td>
                ))}
              </tr>
            </tfoot>
          </table>
        </div>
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
        <Disclosure summary={<span>Result files ({bIds.length})</span>}>
          <ul className="kb-files">
            {bIds.map((g) => {
              const url = sourceUrl(b.agents[g].source)
              return (
                <li key={g}>
                  <span className="kb-agent">
                    <Swatch id={g} />
                    {NAME[g]}
                  </span>
                  {url ? (
                    <a href={url} target="_blank" rel="noreferrer" className="mono kb-linkbtn">
                      {b.agents[g].source} ↗
                    </a>
                  ) : (
                    <span className="mono">{b.agents[g].source}</span>
                  )}
                  {b.agents[g].measured && <span className="kb-sub">measured {fmtDate(b.agents[g].measured!)} (UTC)</span>}
                </li>
              )
            })}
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
            Lower is better. Rankings use latency, and a benchmark or shape is won by the agent with the lower latency. "Faster by" is the ratio of
            the runner-up's latency to the fastest agent's latency, or of their weighted geometric means for a whole benchmark.
          </dd>
        </div>
        <div>
          <dt>Speedup over PyTorch</dt>
          <dd>
            The suite's benchmark score: the weighted geometric mean, over the input shapes, of the PyTorch reference latency divided by the solution's
            latency. Each run times the reference itself, so two agents' speedups divide by slightly different reference timings, and the ratio of
            their speedups can differ a little from the ratio of their latencies.
          </dd>
        </div>
        <div>
          <dt>Averages</dt>
          <dd>
            Within a benchmark: a weighted geometric mean over its input shapes, with the suite's weights. Across benchmarks: a plain geometric mean
            that counts each benchmark once.
          </dd>
        </div>
        <div>
          <dt>Speed of light</dt>
          <dd>
            Shown for reference in the speed-of-light tables. It is the fastest the H200 could do the work: for each input shape the suite's model
            counts the bytes that must cross HBM, the Tensor Core and FP32 math, and for the four-GPU layer the NVLink all-reduces. Each is timed at
            the H200 rates the suite measured ({r.hbm_tbs} TB/s HBM; {r.bf16_tflops} BF16, {r.fp8_tflops.toLocaleString('en-US')} FP8 and{' '}
            {r.fp32_tflops} FP32 TFLOPS, with the math times added together; {r.nvlink_tbs * 1000} GB/s NVLink plus {r.nvlink_lat_us} µs per
            all-reduce), and the limit is the longest of these times. Share of speed of light is that limit divided by the measured latency.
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
