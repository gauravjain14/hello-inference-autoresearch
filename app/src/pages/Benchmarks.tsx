import { Fragment, useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import raw from '../data/kernelBenchmarks.json'
import { Dataflow, type Graph } from './Dataflow'
import './benchmarks.css'

/* Data: app/src/data/kernelBenchmarks.json, built by scripts/export_kernel_benchmarks.py.
   Nothing on this page is typed in by hand: numbers come from saved result files, and every
   "resolved / remains" comes from kernel_bench/evidence, whose code citations the exporter checks. */

type AgentId = 'neon' | 'astra' | 'ds41f'
type Status = 'fixed' | 'partly' | 'open' | 'unclear'
type PerAgent<T> = Record<AgentId, T>

interface Cite { file: string; line: number; url?: string; code?: string[]; first?: number }
/** speedup is against the shape's shared base_ms; own_base_ms is what this agent's own run timed. */
interface Result { ms: number; speedup: number; own_base_ms: number; launches: number | null; graph_ms?: number }
interface Shape {
  name: string; label: string; weight: number; base_ms: number
  lead: AgentId[]; by: number; results: PerAgent<Result>
}
interface Finding { status: Status; how: string; detail: string; code: Cite[] }
interface Bottleneck {
  id: string; op: string; name: string; why: string
  reference: Cite & { note: string }; agents: PerAgent<Finding>
}
interface AgentSummary {
  ms: number; speedup: number; own_speedup: number; checks: number; mean_err: number | null; loc: number
  graph_replay: boolean; launch_note: string
  run: { minutes: number | null; limit: number | null; evals: number | null }
  notes: string[]; code_url: string | null; result_url: string | null
}
interface Bench {
  id: string; model: string; phase: string; gpus: string; title: string; does: string; reference: string
  /** eq is MathML made by the exporter from kernel_bench/ops.py, which is checked against reference.py. */
  ops: { id: string; name: string; results: { eq: string; shape: string; fmt: string }[] }[]
  where: string[]; graph: Graph
  bottlenecks: Bottleneck[]; agents: PerAgent<AgentSummary>
  base_ms: number; lead: AgentId[]; by: number; shapes: Shape[]; docs: { name: string; url: string }[]
}
interface Dataset {
  repo: string; tie_pct: number; noise_pct: number; base_spread_pct: number
  agents: { id: AgentId; name: string; short: string }[]
  models: Record<string, string>; benchmarks: Bench[]
}

const D = raw as unknown as Dataset
const IDS = D.agents.map((a) => a.id)
const NAME = Object.fromEntries(D.agents.map((a) => [a.id, a.name])) as PerAgent<string>
const SHORT = Object.fromEntries(D.agents.map((a) => [a.id, a.short])) as PerAgent<string>
const STATUS: Record<Status, string> = { fixed: 'Resolved', partly: 'Partly', open: 'Remains', unclear: 'Unclear' }
const TALLY: Record<Status, string> = { fixed: 'resolved', partly: 'partly', open: 'remaining', unclear: 'unclear' }

/* ── Formatting ────────────────────────────────────────────────────── */

const time = (ms: number) => {
  const us = ms * 1000
  if (us < 9.95) return `${us.toFixed(1)} µs`
  if (us < 999.5) return `${us.toFixed(us < 99.95 ? 1 : 0)} µs`
  if (ms < 999.5) return `${ms.toFixed(ms < 9.995 ? 2 : 1)} ms`
  return `${(ms / 1000).toFixed(2)} s`
}
const times = (x: number) => `${x < 99.95 ? x.toFixed(1) : Math.round(x).toLocaleString('en-US')}×`
const lead = (by: number) => `${by.toFixed(2)}×`
const href = (b: Bench) => `#/benchmarks/${b.id}`
const list = (xs: string[]) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`)
const count = (b: Bench[], g: AgentId, s: Status) =>
  b.reduce((n, k) => n + k.bottlenecks.filter((r) => r.agents[g].status === s).length, 0)

function useRoute() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const f = () => setHash(location.hash)
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  const [path, query] = hash.replace(/^#/, '').split('?')
  const id = decodeURIComponent(path.replace(/^\/benchmarks\/?/, ''))
  const params = new URLSearchParams(query ?? '')
  return { bench: D.benchmarks.find((b) => b.id === id) ?? null, model: params.get('model') }
}

/* ── Small pieces ──────────────────────────────────────────────────── */

const Dot = ({ g }: { g: AgentId }) => <i className={`kb-dot ${g}`} aria-hidden="true" />

const Agent = ({ g, full }: { g: AgentId; full?: boolean }) => (
  <span className="kb-agent"><Dot g={g} />{full ? NAME[g] : SHORT[g]}</span>
)

/** Shape as well as colour: tick, half disc, empty ring, question mark. */
function Mark({ s, size = 14 }: { s: Status; size?: number }) {
  return (
    <svg className={`kb-mark ${s}`} width={size} height={size} viewBox="0 0 14 14" aria-hidden="true">
      {s === 'fixed' && <><circle cx="7" cy="7" r="7" className="f" /><path d="M4 7.3l2.1 2.1L10.2 5" className="k" /></>}
      {s === 'partly' && <><circle cx="7" cy="7" r="6.1" className="r" /><path d="M7 0.9a6.1 6.1 0 0 1 0 12.2z" className="f" /></>}
      {s === 'open' && <circle cx="7" cy="7" r="6.1" className="r" />}
      {s === 'unclear' && <><circle cx="7" cy="7" r="6.1" className="r d" /><circle cx="7" cy="7" r="1.4" className="f" /></>}
    </svg>
  )
}

/** Hover or focus to read a mark's exact values. Everything in it is also printed on the page. */
function Hover({ tip, children, className }: { tip: ReactNode; children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [at, setAt] = useState<{ x: number; y: number } | null>(null)
  return (
    <div
      ref={ref} className={className}
      onPointerMove={(e) => e.pointerType === 'mouse' && setAt({ x: e.clientX, y: e.clientY })}
      onPointerLeave={() => setAt(null)}
    >
      {children}
      {at && createPortal(
        <div className="kb-tip" style={{ left: Math.max(8, Math.min(at.x + 14, innerWidth - 268)), top: Math.min(at.y + 16, innerHeight - 170) }}>
          {tip}
        </div>, document.body)}
    </div>
  )
}

const Rows = ({ of }: { of: [string, ReactNode][] }) => (
  <dl>{of.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}</dl>
)

function Verdict({ ids, by }: { ids: AgentId[]; by: number }) {
  if (ids.length > 1) {
    return <div className="kb-verdict"><b>Tie</b><span>{ids.length === IDS.length ? 'All three' : list(ids.map((g) => SHORT[g]))}</span></div>
  }
  return <div className="kb-verdict"><b>{SHORT[ids[0]]}</b><span>{lead(by)} ahead</span></div>
}

/** Stacked count of resolved / partly / remaining bottlenecks. */
function Tally({ of, g }: { of: Bench[]; g: AgentId }) {
  const n = { fixed: count(of, g, 'fixed'), partly: count(of, g, 'partly'), open: count(of, g, 'open'), unclear: count(of, g, 'unclear') }
  const all: Status[] = ['fixed', 'partly', 'open', 'unclear']
  return (
    <div className="kb-tally">
      <div className="bar" aria-hidden="true">{all.map((s) => n[s] > 0 && <i key={s} className={s} style={{ flexGrow: n[s] }} />)}</div>
      <div className="key">{all.map((s) => n[s] > 0 && <span key={s}><Mark s={s} size={11} />{n[s]} {TALLY[s]}</span>)}</div>
    </div>
  )
}

/* ── Speedup over the baseline ─────────────────────────────────────── */

/** The baseline is the vertical line every bar starts from, labelled with its measured time. */
const Baseline = ({ b, ms, tip }: { b: Bench; ms: number; tip: ReactNode }) => (
  <Hover tip={tip} className="kb-base">{b.reference} baseline <b>{time(ms)}</b></Hover>
)

/** One agent's bar: the time it reached and its speedup. It starts at 1× (the line); `top` is the row's best speedup. */
function Bar({ g, ms, x, top, best, tip }: { g: AgentId; ms: number; x: number; top: number; best: boolean; tip: ReactNode }) {
  const w = `${(100 * (x - 1)) / (top - 1)}%`
  return (
    <Hover tip={tip} className={`kb-bar ${g}${best ? ' best' : ''}`}>
      <i style={{ width: w }} />
      <span style={{ left: w }}><em>{time(ms)}</em><b>{times(x)}</b></span>
    </Hover>
  )
}

/* ── Overview ──────────────────────────────────────────────────────── */

function KernelRow({ b }: { b: Bench }) {
  const top = Math.max(...IDS.map((g) => b.agents[g].speedup))
  return (
    <a className="kb-row" href={href(b)}>
      <div className="what">
        <h3>{b.title} <span className={`kb-phase ${b.phase.toLowerCase()}`}>{b.phase}</span></h3>
        <p className="meta">{b.gpus}</p>
        <p className="ops">{b.ops.map((o) => <span key={o.id}>{o.name}</span>)}</p>
      </div>
      <div className="lanes">
        <Baseline b={b} ms={b.base_ms} tip={<><b>{b.reference} baseline</b><p>The original code each agent had to beat. Average over this kernel’s {b.shapes.length} input sizes.</p></>} />
        {IDS.map((g) => (
          <div className="lane" key={g}>
            <Agent g={g} />
            <Bar g={g} ms={b.agents[g].ms} x={b.agents[g].speedup} top={top} best={b.lead.includes(g)} tip={
              <><Agent g={g} full /><Rows of={[
                ['Average latency', time(b.agents[g].ms)],
                [`${b.reference} baseline`, time(b.base_ms)],
                ['Speedup', times(b.agents[g].speedup)],
                ['Bottlenecks resolved', `${count([b], g, 'fixed')} of ${b.bottlenecks.length}`],
              ]} /></>
            } />
            <div className="marks" role="img" aria-label={b.bottlenecks.map((r) => `${r.name}: ${STATUS[r.agents[g].status]}`).join('; ')}>
              {b.bottlenecks.map((r) => (
                <Hover key={r.id} tip={<><b>{r.name}</b><p><Mark s={r.agents[g].status} size={12} /> {STATUS[r.agents[g].status]}: {r.agents[g].how}</p></>}>
                  <Mark s={r.agents[g].status} />
                </Hover>
              ))}
            </div>
          </div>
        ))}
      </div>
      <Verdict ids={b.lead} by={b.by} />
    </a>
  )
}

function Overview({ model }: { model: string | null }) {
  const benches = D.benchmarks
  const ties = benches.filter((b) => b.lead.length > 1)
  const total = benches.reduce((n, b) => n + b.bottlenecks.length, 0)
  useEffect(() => { if (model) document.getElementById(`kb-${model}`)?.scrollIntoView() }, [model])
  return (
    <>
      <header className="kb-head">
        <h1>Kernel benchmarks</h1>
        <p className="lede">Three coding agents rewrote the same nine GPU kernels for the NVIDIA H200. See how much faster than the baseline each one got, and which bottlenecks it left behind.</p>
      </header>

      <section className="kb-score" aria-label="Summary by agent">
        {D.agents.map(({ id: g }) => {
          const won = benches.filter((b) => b.lead.length === 1 && b.lead[0] === g)
          const tied = ties.filter((b) => b.lead.includes(g))
          return (
            <div className="card" key={g}>
              <Agent g={g} full />
              <p className="big"><b>{won.length}</b> fastest kernel{won.length === 1 ? '' : 's'}{tied.length > 0 && `, ${tied.length} tied`}</p>
              <p className="cap">{total} bottlenecks</p>
              <Tally of={benches} g={g} />
            </div>
          )
        })}
      </section>

      <section className="card kb-ladder">
        <div className="kb-row kb-cols">
          <div className="what"><h2>All kernels</h2><p>Bars start at the baseline and are scaled within each kernel.</p></div>
          <div className="lanes">
            <div className="lane">
              <span />
              <b>Average latency, and speedup over the baseline</b>
              <div className="marks"><b>Bottlenecks</b></div>
            </div>
          </div>
          <div className="kb-verdict"><b>Fastest</b></div>
        </div>
        {Object.entries(D.models).map(([m, name]) => (
          <div key={m} id={`kb-${m}`} className="kb-group">
            <h4>{name}</h4>
            {benches.filter((b) => b.model === m).map((b) => <KernelRow key={b.id} b={b} />)}
          </div>
        ))}
        <Key />
      </section>

      <Reading />
    </>
  )
}

const Key = () => (
  <div className="kb-key">
    {(['fixed', 'partly', 'open', 'unclear'] as Status[]).map((s) => (
      <span key={s}><Mark s={s} />{{ fixed: 'Resolved', partly: 'Partly resolved', open: 'Remains', unclear: 'Can’t tell from the code' }[s]}</span>
    ))}
  </div>
)

function Reading() {
  const triton = D.benchmarks.filter((b) => b.reference !== 'PyTorch')
  return (
    <section className="kb-reading">
      <h2>Reading the numbers</h2>
      <dl>
        <div><dt>Baseline</dt><dd>The original code each agent had to beat, in PyTorch except for {list(triton.map((b) => `${b.phase.toLowerCase()} ${b.title}`))}, which uses {triton[0].reference}. Each agent’s run timed it again, up to {D.base_spread_pct}% apart, so all three are compared with the middle time. Some baselines are far slower than others, so compare agents within a kernel, not kernels with each other.</dd></div>
        <div><dt>Ties</dt><dd>The same code timed twice differs by up to {D.noise_pct}%, so leads under {D.tie_pct}% count as ties. Each score is one run.</dd></div>
        <div><dt>Bottlenecks</dt><dd>Read from each agent’s code, with a link to the line. They show what the code does, not how much time it saved.</dd></div>
        <div><dt>Latency</dt><dd>Averages are weighted geometric means over a kernel’s input sizes. Open a kernel for each size. GPT-6.3 Astra’s eight single-GPU kernels were timed with a different evaluator. Each kernel’s page says how much that changes, where it was measured.</dd></div>
      </dl>
      <p className="kb-links">
        <button className="btn" onClick={() => downloadCsv(D.benchmarks, 'h200-kernel-benchmarks.csv')}>Download all results (CSV)</button>
        <a className="btn" href={D.repo} target="_blank" rel="noreferrer">Code on GitHub</a>
      </p>
    </section>
  )
}

/* ── Kernel page ───────────────────────────────────────────────────── */

const Source = ({ c }: { c: Cite }) =>
  c.url
    ? <a className="kb-src" href={c.url} target="_blank" rel="noreferrer">{c.file}:{c.line}</a>
    : <span className="kb-src" title="This solution is not in the public repository yet">{c.file}:{c.line} (not public)</span>

const Excerpt = ({ c }: { c: Cite }) => (
  <pre tabIndex={0}>{c.code!.map((t, i) => <span key={i} className={c.first! + i === c.line ? 'hit' : ''}>{t || ' '}</span>)}</pre>
)

function Proof({ r, close }: { r: Bottleneck; close: () => void }) {
  return (
    <div className="kb-proof" role="region" aria-label={`Evidence: ${r.name}`}>
      <header>
        <div><p>{r.why}</p><p className="srcs">In the baseline: <Source c={r.reference} /></p></div>
        <button className="iconbtn" onClick={close} aria-label="Close">
          <svg width="12" height="12" viewBox="0 0 12 12"><path d="M1 1l10 10M11 1L1 11" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
        </button>
      </header>
      <div className="cols">
        {IDS.map((g) => {
          const f = r.agents[g]
          return (
            <div key={g}>
              <p className="who"><Agent g={g} full /><span className="s"><Mark s={f.status} />{STATUS[f.status]}</span></p>
              <p>{f.detail}</p>
              {f.code[0].code && <Excerpt c={f.code[0]} />}
              <p className="srcs">{f.code.map((c) => <Source key={`${c.file}${c.line}`} c={c} />)}</p>
            </div>
          )
        })}
      </div>
    </div>
  )
}

const Eq = ({ of }: { of: string }) => <span className="kb-eq" dangerouslySetInnerHTML={{ __html: of }} />

/** The operation as a paper states it: dataflow with tensor shapes, then one numbered equation per step. */
function Operation({ b }: { b: Bench }) {
  return (
    <section className="card kb-operation">
      <div className="kb-sec"><h2>Operation</h2></div>
      <div className="scroll" tabIndex={0} role="region" aria-label="Dataflow figure"><Dataflow graph={b.graph} ops={b.ops} /></div>
      <ol className="kb-eqs">
        {b.ops.map((o, i) => (
          <li key={o.id}>
            <span className="n">{i + 1}</span><b>{o.name}</b>
            <div>{o.results.map((r) => (
              <div className="line" key={r.eq}><Eq of={r.eq} /><span className="shape">{r.shape && <>{r.shape} <i>{r.fmt}</i></>}</span></div>
            ))}</div>
          </li>
        ))}
      </ol>
      <p className="kb-where">{b.where.map((w) => <span key={w} dangerouslySetInnerHTML={{ __html: w }} />)}</p>
    </section>
  )
}

function Bottlenecks({ b }: { b: Bench }) {
  const [open, setOpen] = useState<string | null>(null)
  const step = (r: Bottleneck) => b.ops.findIndex((o) => o.id === r.op)
  const clear = b.ops.filter((o) => !b.bottlenecks.some((r) => r.op === o.id))
  return (
    <section className="card kb-table">
      <div className="kb-sec">
        <div>
          <h2>Bottlenecks</h2>
          <p>Listed after the runs by reading the baseline. The agents did not see this list. Select a row for the code.</p>
        </div>
      </div>
      <table>
        <thead><tr><th scope="col">Step</th><th scope="col">In the {b.reference} baseline</th>{IDS.map((g) => <th key={g} scope="col"><Agent g={g} /></th>)}</tr></thead>
        <tbody>
          {b.bottlenecks.map((r, i) => {
            const on = open === r.id, first = i === 0 || b.bottlenecks[i - 1].op !== r.op
            const toggle = () => setOpen(on ? null : r.id)
            return (
              <Fragment key={r.id}>
                <tr className={`${first ? 'first' : ''}${on ? ' on' : ''}`} onClick={toggle}>
                  <td className="step">{first && <><span className="n">{step(r) + 1}</span>{b.ops[step(r)].name}</>}</td>
                  <td className="base">
                    <button aria-expanded={on} onClick={(e) => { e.stopPropagation(); toggle() }}>{r.name}</button>
                    <p>{r.reference.note}</p>
                  </td>
                  {IDS.map((g) => (
                    <td key={g} data-agent={SHORT[g]}>
                      <span className="f"><Mark s={r.agents[g].status} /><span><span className="sr">{STATUS[r.agents[g].status]}: </span>{r.agents[g].how}</span></span>
                    </td>
                  ))}
                </tr>
                {on && <tr className="proof"><td colSpan={5}><Proof r={r} close={() => setOpen(null)} /></td></tr>}
              </Fragment>
            )
          })}
        </tbody>
      </table>
      <Key />
      {clear.length > 0 && <p className="kb-none">No bottleneck listed for {list(clear.map((o) => `step ${b.ops.indexOf(o) + 1} (${o.name})`))}.</p>}
    </section>
  )
}

function Sizes({ b }: { b: Bench }) {
  return (
    <section className="card kb-ladder kb-sizes">
      <div className="kb-sec">
        <div><h2>Speed by input size</h2><p>Bars start at the {b.reference} baseline and are scaled within each input size.</p></div>
        <button className="btn" onClick={() => downloadCsv([b], `${b.id.replace('/', '-')}.csv`)}>CSV</button>
      </div>
      <div className="kb-row kb-cols">
        <div className="what" />
        <div className="lanes"><div className="lane"><span /><b>Latency, and speedup over the baseline</b></div></div>
        <div className="kb-verdict"><b>Fastest</b></div>
      </div>
      {b.shapes.map((x) => {
        const top = Math.max(...IDS.map((g) => x.results[g].speedup))
        return (
        <div key={x.name} className="kb-row">
          <div className="what">
            <h3>{x.label}</h3>
          </div>
          <div className="lanes">
            <Baseline b={b} ms={x.base_ms} tip={
              <><b>{b.reference} baseline</b><Rows of={[
                ['Used here', time(x.base_ms)],
                ...IDS.map((g): [string, ReactNode] => [`Timed in ${SHORT[g]}’s run`, time(x.results[g].own_base_ms)]),
              ]} /></>
            } />
            {IDS.map((g) => {
              const r = x.results[g]
              return (
                <div className="lane" key={g}>
                  <Agent g={g} />
                  <Bar g={g} ms={r.ms} x={r.speedup} top={top} best={x.lead.includes(g)} tip={
                    <><Agent g={g} full /><Rows of={[
                      ['Latency', time(r.ms)],
                      [`${b.reference} baseline`, time(x.base_ms)],
                      ['Speedup', times(r.speedup)],
                      ...(r.graph_ms ? [['Replayed as a CUDA graph', time(r.graph_ms)] as [string, ReactNode]] : []),
                    ]} /></>
                  } />
                </div>
              )
            })}
          </div>
          <Verdict ids={x.lead} by={x.by} />
        </div>
        )
      })}
    </section>
  )
}

function Built({ b }: { b: Bench }) {
  const launches = (g: AgentId) => {
    const n = b.shapes.map((s) => s.results[g].launches).filter((v): v is number => v !== null)
    if (!n.length) return 'Depends on data'
    const lo = Math.min(...n), hi = Math.max(...n)
    return `${lo === hi ? lo : `${lo} to ${hi}`}${b.agents[g].graph_replay ? ', replayed as a graph' : ''}`
  }
  const saved = b.shapes.map((s) => s.results.astra).filter((r) => r.graph_ms).map((r) => 100 * (1 - r.graph_ms! / r.ms))
  const none = <span className="faint">Not recorded</span>
  const rows: [string, (g: AgentId) => ReactNode][] = [
    ['Speedup over the baseline its own run timed', (g) => times(b.agents[g].own_speedup)],
    ['Accuracy checks passed', (g) => `${b.agents[g].checks} of ${b.agents[g].checks}`],
    ['GPU launches per call', (g) => <span title={b.agents[g].launch_note}>{launches(g)}</span>],
    ...(saved.length ? [['Time saved by replaying it as a CUDA graph', (g: AgentId) =>
      g === 'astra' ? `Up to ${Math.round(Math.max(...saved))}%` : <span className="faint">{b.agents[g].graph_replay ? 'Already replayed' : 'Not measured'}</span>] as [string, (g: AgentId) => ReactNode]] : []),
    ['Lines of code', (g) => b.agents[g].loc.toLocaleString('en-US')],
    ['Time used', (g) => { const r = b.agents[g].run; return r.minutes === null ? none : r.minutes >= r.limit! ? `All ${r.limit} min` : `${Math.round(r.minutes)} of ${r.limit} min` }],
    ['Evaluations run', (g) => b.agents[g].run.evals ?? none],
    ['Source', (g) => {
      const k = b.agents[g]
      return k.code_url
        ? <span className="kb-srcs"><a href={k.code_url} target="_blank" rel="noreferrer">Code</a>{k.result_url && <a href={k.result_url} target="_blank" rel="noreferrer">Results</a>}</span>
        : <span className="faint">Not public yet</span>
    }],
  ]
  const noted = IDS.flatMap((g) => b.agents[g].notes.map((n) => [g, n] as const))
  return (
    <section className="card kb-built">
      <div className="kb-sec"><h2>How each was built</h2></div>
      <div className="scroll">
        <table>
          <thead><tr><th />{IDS.map((g) => <th key={g} scope="col"><Agent g={g} full /></th>)}</tr></thead>
          <tbody>{rows.map(([k, v]) => <tr key={k}><th scope="row">{k}</th>{IDS.map((g) => <td key={g}>{v(g)}</td>)}</tr>)}</tbody>
        </table>
      </div>
      {noted.length > 0 && (
        <ul className="kb-notes">
          {noted.map(([g, n]) => <li key={n}><Agent g={g} /><span>{n}</span></li>)}
        </ul>
      )}
      <p className="kb-docs">The task: {b.docs.map((d) => <a key={d.name} href={d.url} target="_blank" rel="noreferrer">{d.name}</a>)}</p>
    </section>
  )
}

function KernelPage({ b }: { b: Bench }) {
  const at = D.benchmarks.indexOf(b)
  const near = (step: number) => D.benchmarks[(at + step + D.benchmarks.length) % D.benchmarks.length]
  return (
    <>
      <nav className="kb-crumbs">
        <a href="#/benchmarks">← All kernels</a>
        <span className="step">
          <a href={href(near(-1))} title={`${near(-1).title}, ${near(-1).phase.toLowerCase()}`}>Previous</a>
          <span>{at + 1} of {D.benchmarks.length}</span>
          <a href={href(near(1))} title={`${near(1).title}, ${near(1).phase.toLowerCase()}`}>Next</a>
        </span>
      </nav>
      <header className="kb-head">
        <h1>{b.title} <span className={`kb-phase ${b.phase.toLowerCase()}`}>{b.phase}</span></h1>
        <p className="lede">{b.does}</p>
        <p className="meta">{D.models[b.model]}, {b.gpus}</p>
      </header>

      <section className="kb-score" aria-label="Result by agent">
        {IDS.map((g) => {
          const k = b.agents[g], best = Math.min(...IDS.map((o) => b.agents[o].ms))
          const win = b.lead.includes(g)
          return (
            <div className={`card${win ? ' win' : ''}`} key={g}>
              <Agent g={g} full />
              <p className="big">
                <b>{times(k.speedup)}</b> over {b.reference}
                <span className={`pill${win ? ' arc' : ''}`}>{win ? (b.lead.length > 1 ? 'Tied fastest' : 'Fastest') : `${Math.round(100 * (k.ms / best - 1))}% slower`}</span>
              </p>
              <Tally of={[b]} g={g} />
            </div>
          )
        })}
      </section>

      <Sizes b={b} />
      <Operation b={b} />
      <Bottlenecks b={b} />
      <Built b={b} />
    </>
  )
}

/* ── CSV ───────────────────────────────────────────────────────────── */

function downloadCsv(benches: Bench[], filename: string) {
  const head = ['kernel', 'model', 'phase', 'gpus', 'input', 'description', 'weight', 'baseline', 'baseline_ms']
  for (const g of IDS) head.push(...['ms', 'speedup', 'own_baseline_ms', 'launches'].map((k) => `${g}_${k}`))
  head.push('fastest', 'ahead_by')
  const cell = (v: unknown) => { const t = v == null ? '' : String(v); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t }
  const lines = [head.join(',')]
  for (const b of benches) {
    for (const s of b.shapes) {
      const row: unknown[] = [b.id, D.models[b.model], b.phase, b.gpus, s.name, s.label, s.weight, b.reference, s.base_ms]
      for (const g of IDS) {
        const r = s.results[g]
        row.push(r.ms, r.speedup.toFixed(3), r.own_base_ms, r.launches)
      }
      row.push(s.lead.map((g) => NAME[g]).join(' / '), s.by.toFixed(4))
      lines.push(row.map(cell).join(','))
    }
  }
  const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function Benchmarks() {
  const { bench, model } = useRoute()
  useEffect(() => { window.scrollTo({ top: 0 }) }, [bench?.id])
  return (
    <main className="page kb-page">
      {bench ? <KernelPage key={bench.id} b={bench} /> : <Overview model={model} />}
    </main>
  )
}
