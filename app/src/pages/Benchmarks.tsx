import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { Disclosure } from '../components/ui'
import raw from '../data/kernelBenchmarks.json'
import './benchmarks.css'

/* Data: app/src/data/kernelBenchmarks.json, written by scripts/export_kernel_benchmarks.py
   from the 16 saved full-mode H200 results (8 kernels × Neon, GPT-6.3 Astra). */

type Who = 'neon' | 'astra'

interface Side {
  ms: number
  min_ms: number | null
  ref_ms: number
  sol: number
}

interface Shape {
  name: string
  label: string
  weight: number
  floor_ms: number
  neon: Side
  astra: Side & { saved_sol: number; saved_floor_ms: number }
  ratio: number
}

interface Kernel {
  id: string
  model: string
  phase: 'prefill' | 'decode'
  title: string
  blurb: string
  checks: number
  ratio: number
  sol: Record<Who, number>
  ref_speedup: Record<Who, number>
  wins: Record<Who, number>
  astra_floor_recomputed: boolean
  sources: { neon: string; astra: string; neon_measured_at: string | null }
  shapes: Shape[]
}

interface Dataset {
  hardware: string
  h200_model: { hbm_tbs: number; bf16_tflops: number; fp8_tflops: number; fp32_tflops: number }
  contenders: Record<Who, string>
  models: Record<string, { name: string; detail: string }>
  kernels: Kernel[]
}

const D = raw as Dataset
const NAME = D.contenders
const OTHER: Record<Who, Who> = { neon: 'astra', astra: 'neon' }

/* ── Formatting ──────────────────────────────────────────────────────── */

function fmtMs(ms: number): string {
  const us = ms * 1000
  if (us < 10) return `${us.toFixed(2)} µs`
  if (ms < 1) return `${us.toFixed(1)} µs`
  if (ms < 10) return `${ms.toFixed(2)} ms`
  return `${ms.toFixed(1)} ms`
}

function fmtPct(p: number): string {
  return p >= 10 ? `${Math.round(p)}%` : `${p.toFixed(1)}%`
}

/** ratio = Astra ms ÷ Neon ms, so > 1 means Neon is faster. */
function lead(ratio: number): { who: Who; by: number } {
  return ratio >= 1 ? { who: 'neon', by: ratio } : { who: 'astra', by: 1 / ratio }
}

function geomean(xs: number[]): number {
  return Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length)
}

/* ── Chart pieces ────────────────────────────────────────────────────── */

const TICKS = [0, 25, 50, 75, 100]

function Grid() {
  return (
    <>
      {TICKS.map((t) => (
        <span key={t} className={`kb-gl ${t === 100 ? 'limit' : ''}`} style={{ left: `${t}%` }} />
      ))}
    </>
  )
}

/** Two dots on a 0–100% speed-of-light axis, joined by a line. */
function Dumbbell({ neon, astra }: { neon: number; astra: number }) {
  const said = `${NAME.neon} ${fmtPct(neon)}, ${NAME.astra} ${fmtPct(astra)} of speed of light`
  const lo = Math.min(neon, astra)
  const hi = Math.max(neon, astra)
  const loWho: Who = neon <= astra ? 'neon' : 'astra'
  const hiWho = OTHER[loWho]
  const loVal = loWho === 'neon' ? neon : astra
  const hiVal = loWho === 'neon' ? astra : neon
  const loFitsLeft = lo >= 7
  return (
    <div className="kb-track" role="img" aria-label={said}>
      <div className="kb-plot" aria-hidden="true">
        <Grid />
        <span className="kb-seg" style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
        <span className={`kb-dot ${loWho}`} style={{ left: `${lo}%` }} />
        <span className={`kb-dot ${hiWho}`} style={{ left: `${hi}%` }} />
        {loFitsLeft && (
          <span className={`kb-val ${loWho} left`} style={{ right: `${100 - lo}%` }}>
            {fmtPct(loVal)}
          </span>
        )}
        <span className="kb-val right" style={{ left: `${hi}%` }}>
          <span className={hiWho}>{fmtPct(hiVal)}</span>
          {!loFitsLeft && <span className={loWho}>{fmtPct(loVal)}</span>}
        </span>
      </div>
    </div>
  )
}

function AxisRow({ compact, left, right }: { compact?: boolean; left?: string; right?: string }) {
  return (
    <div className={`kb-row kb-axis ${compact ? 'compact' : ''}`} aria-hidden="true">
      <div className="kb-lbl">{left}</div>
      <div className="kb-track">
        <div className="kb-plot">
          {TICKS.map((t) => (
            <span key={t} className={`kb-tick ${t === 100 ? 'limit' : ''}`} style={{ left: `${t}%` }}>
              {t === 100 ? (
                <>
                  <span className="full">Speed of light</span>
                  <span className="short">100%</span>
                </>
              ) : (
                `${t}%`
              )}
            </span>
          ))}
        </div>
      </div>
      <div className="kb-verdict">{right}</div>
    </div>
  )
}

function Legend() {
  return (
    <div className="kb-legend">
      <span><i className="neon" />{NAME.neon}</span>
      <span><i className="astra" />{NAME.astra}</span>
    </div>
  )
}

/* ── Kernel detail (opens under its row) ────────────────────────────── */

function ShapeTable({ k }: { k: Kernel }) {
  return (
    <div className="kb-table-wrap">
      <table className="tbl kb-table">
        <thead>
          <tr>
            <th>Input shape</th>
            <th>Weight</th>
            <th>Speed of light</th>
            <th className="neon">{NAME.neon}</th>
            <th className="astra">{NAME.astra}</th>
            <th>Faster</th>
            <th>{NAME.neon} % of SoL</th>
            <th>{NAME.astra} % of SoL</th>
            <th>PyTorch reference</th>
          </tr>
        </thead>
        <tbody>
          {k.shapes.map((s) => {
            const l = lead(s.ratio)
            return (
              <tr key={s.name}>
                <td>
                  <div>{s.label}</div>
                  <div className="mono faint kb-id">{s.name}</div>
                </td>
                <td>{s.weight}</td>
                <td>{fmtMs(s.floor_ms)}</td>
                <td className={l.who === 'neon' ? 'kb-win neon' : ''}>{fmtMs(s.neon.ms)}</td>
                <td className={l.who === 'astra' ? 'kb-win astra' : ''}>{fmtMs(s.astra.ms)}</td>
                <td className={`kb-win ${l.who}`}>{NAME[l.who]} {l.by.toFixed(2)}×</td>
                <td>{s.neon.sol.toFixed(1)}%</td>
                <td>{s.astra.sol.toFixed(1)}%</td>
                <td className="faint">{fmtMs(s.neon.ref_ms)} · {fmtMs(s.astra.ref_ms)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="kb-foot">
        Latency is the median over the timed runs. Speed of light (SoL) is the suite&apos;s model of the fastest the H200 could do
        this work. The PyTorch reference column shows its time in {NAME.neon}&apos;s run, then in {NAME.astra}&apos;s: each run timed
        it again on its own machine. The weight is how much the shape counts in the kernel&apos;s average.
      </p>
    </div>
  )
}

function KernelDetail({ k }: { k: Kernel }) {
  const wins =
    k.wins.astra === 0
      ? `${NAME.neon} is faster on all ${k.shapes.length} input shapes`
      : k.wins.neon === 0
        ? `${NAME.astra} is faster on all ${k.shapes.length} input shapes`
        : `${NAME.neon} is faster on ${k.wins.neon} of ${k.shapes.length} input shapes, ${NAME.astra} on ${k.wins.astra}`
  return (
    <div className="kb-detail">
      <div className="kb-detail-head">
        <p className="kb-blurb">{k.blurb}</p>
        <ul className="kb-facts">
          <li>{wins}.</li>
          <li>Both pass all {k.checks} correctness checks.</li>
        </ul>
      </div>
      <AxisRow compact left="Input shape" right="Faster" />
      {k.shapes.map((s) => {
        const l = lead(s.ratio)
        return (
          <div className="kb-row kb-shape" key={s.name}>
            <div className="kb-lbl">
              <div className="kb-title sm">{s.label}</div>
              <div className="kb-sub mono">{s.name}</div>
            </div>
            <Dumbbell neon={s.neon.sol} astra={s.astra.sol} />
            <div className="kb-verdict">
              <div className={`kb-by ${l.who}`}>
                {NAME[l.who]} {l.by.toFixed(2)}×
              </div>
              <div className="kb-sub">
                <span className="neon">{fmtMs(s.neon.ms)}</span> vs <span className="astra">{fmtMs(s.astra.ms)}</span>
              </div>
            </div>
          </div>
        )
      })}
      <div className="kb-detail-foot">
        <Disclosure summary="All measurements">
          <ShapeTable k={k} />
        </Disclosure>
        {k.astra_floor_recomputed && (
          <p className="kb-note">
            {NAME.astra}&apos;s saved result for this kernel used an older speed-of-light model that left out FP32 work, so
            its file reports {k.shapes.map((s) => `${s.astra.saved_sol.toFixed(1)}%`).join(', ')}. Recomputed with the current model, as
            shown, both solutions share one speed of light. Latencies are unchanged.
          </p>
        )}
      </div>
    </div>
  )
}

/* ── Kernel row ──────────────────────────────────────────────────────── */

function KernelRow({ k, open, onToggle }: { k: Kernel; open: boolean; onToggle: () => void }) {
  const l = lead(k.ratio)
  const panelId = `kb-panel-${k.id.replace('/', '-')}`
  return (
    <div className={`kb-kernel ${open ? 'open' : ''}`} id={`kb-${k.id.replace('/', '-')}`}>
      <button type="button" className="kb-row kb-main" aria-expanded={open} aria-controls={panelId} onClick={onToggle}>
        <div className="kb-lbl">
          <div className="kb-title">{k.title}</div>
          <div className="kb-sub">
            {k.phase === 'prefill' ? 'Prefill' : 'Decode'} · {k.shapes.length} input shapes
          </div>
        </div>
        <Dumbbell neon={k.sol.neon} astra={k.sol.astra} />
        <div className="kb-verdict">
          <div className={`kb-by ${l.who}`}>
            {NAME[l.who]} {l.by.toFixed(2)}×
          </div>
          <div className="kb-sub">
            {k.wins[l.who]} of {k.shapes.length} shapes
          </div>
          <svg className="kb-chev" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M3.5 5.25L7 8.75l3.5-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
      </button>
      <div className="kb-panel" id={panelId} inert={!open}>
        <div className="kb-panel-inner">
          <KernelDetail k={k} />
        </div>
      </div>
    </div>
  )
}

/* ── Page ────────────────────────────────────────────────────────────── */

function kernelFromHash(): string | null {
  const m = location.hash.match(/^#\/benchmarks\/(.+)$/)
  if (!m) return null
  const id = decodeURIComponent(m[1])
  return D.kernels.some((k) => k.id === id) ? id : null
}

export function Benchmarks() {
  const [open, setOpen] = useState<Set<string>>(() => {
    const id = kernelFromHash()
    return new Set(id ? [id] : [])
  })
  const firstScroll = useRef(true)

  useEffect(() => {
    // Deep link (#/benchmarks/<model>/<kernel>): bring the opened kernel into view once.
    if (!firstScroll.current) return
    firstScroll.current = false
    const id = kernelFromHash()
    if (id) {
      requestAnimationFrame(() =>
        document.getElementById(`kb-${id.replace('/', '-')}`)?.scrollIntoView({ block: 'start' }),
      )
    }
  }, [])

  const toggle = (id: string) => {
    const next = new Set(open)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    const last = next.has(id) ? id : [...next].pop()
    history.replaceState(null, '', last ? `#/benchmarks/${last}` : '#/benchmarks')
    setOpen(next)
  }

  const s = useMemo(() => {
    const ks = D.kernels
    const neonK = ks.filter((k) => k.ratio > 1).length
    const astraK = ks.filter((k) => k.ratio < 1).length
    const shapes = ks.reduce((n, k) => n + k.shapes.length, 0)
    const neonS = ks.reduce((n, k) => n + k.wins.neon, 0)
    const astraS = ks.reduce((n, k) => n + k.wins.astra, 0)
    const checks = ks.reduce((n, k) => n + k.checks, 0)
    const overall = geomean(ks.map((k) => k.ratio))
    const leader: Who = neonK >= astraK ? 'neon' : 'astra'
    return { ks, neonK, astraK, shapes, neonS, astraS, checks, overall, leader }
  }, [])

  const overall = lead(s.overall)
  const leaderK = s.leader === 'neon' ? s.neonK : s.astraK
  const leaderS = overall.who === 'neon' ? s.neonS : s.astraS
  const groups = Object.keys(D.models).map((m) => ({ key: m, ...D.models[m], kernels: s.ks.filter((k) => k.model === m) }))
  const hw = D.h200_model
  const neonDates = [
    ...new Set(
      s.ks
        .map((k) => k.sources.neon_measured_at)
        .filter((t): t is string => !!t)
        .map((t) => new Date(t).toLocaleDateString('en-US', { timeZone: 'UTC', month: 'long', day: 'numeric', year: 'numeric' })),
    ),
  ]

  return (
    <main className="page fadein kb-page">
      {/* Hero: the answer first */}
      <header className="kb-hero">
        <div className="eyebrow">Kernel benchmarks · {D.hardware}</div>
        <h1>
          {s.neonK === s.astraK
            ? `${NAME.neon} and ${NAME.astra} each win ${s.neonK} of ${s.ks.length} kernels.`
            : `${NAME[s.leader]} is faster on ${leaderK} of ${s.ks.length} kernels.`}
        </h1>
        <p className="kb-lede">
          {NAME.neon} and {NAME.astra} each optimized the same {s.ks.length} inference kernels from Qwen4 and DeepSeek V4.1.
          Every solution passes every correctness check, so what remains is speed.
        </p>
        <div className="kb-stats">
          <div>
            <div className="kb-stat-v tnum">{overall.by.toFixed(2)}×</div>
            <div className="kb-stat-l">{NAME[overall.who]} is faster overall</div>
            <div className="kb-stat-s">geometric mean of the {s.ks.length} kernels</div>
          </div>
          <div>
            <div className="kb-stat-v tnum">
              {leaderS} <span>of {s.shapes}</span>
            </div>
            <div className="kb-stat-l">input shapes where {NAME[overall.who]} is faster</div>
            <div className="kb-stat-s">
              {NAME[OTHER[overall.who]]} is faster on {overall.who === 'neon' ? s.astraS : s.neonS}
            </div>
          </div>
          <div>
            <div className="kb-stat-v tnum">
              {s.checks} <span>of {s.checks}</span>
            </div>
            <div className="kb-stat-l">correctness checks passed by each</div>
            <div className="kb-stat-s">outputs match the reference within tolerance</div>
          </div>
        </div>
      </header>

      {/* The chart */}
      <section className="card kb-card">
        <div className="kb-card-head">
          <div>
            <h2>How close each kernel gets to the hardware limit</h2>
            <p>
              Each dot is one solution&apos;s speed as a share of the H200&apos;s <b>speed of light</b>: the suite&apos;s model of
              the fastest this work can run, set by the GPU&apos;s memory bandwidth and math throughput. Further right is faster.{' '}
              <b>Select a kernel</b> to see every input shape.
            </p>
          </div>
          <Legend />
        </div>

        <AxisRow left="Kernel" right="Faster, by" />
        {groups.map((g) => (
          <Fragment key={g.key}>
            <div className="kb-group">
              <span className="kb-group-name">{g.name}</span>
              <span className="kb-group-detail">{g.detail}</span>
            </div>
            {g.kernels.map((k) => (
              <KernelRow key={k.id} k={k} open={open.has(k.id)} onToggle={() => toggle(k.id)} />
            ))}
          </Fragment>
        ))}
      </section>

      {/* Method */}
      <section className="kb-method">
        <h2>How it was measured</h2>
        <div className="kb-method-grid">
          <div>
            <h3>Same problems</h3>
            <p>
              Each kernel is a real bottleneck from serving these models. Both solutions run the same {s.shapes} input shapes,
              inputs, unoptimized PyTorch reference and tolerances. Before it is timed, every output must match the reference within
              the task&apos;s tolerance, and its error against an FP64 calculation must stay within set limits of the
              reference&apos;s own error.
            </p>
          </div>
          <div>
            <h3>Timing</h3>
            <p>
              Latency is the median of 12 to 20 timed runs on one H200, measured with CUDA events after flushing the L2 cache.
              {neonDates.length > 0 && <> {NAME.neon}&apos;s results were measured on {neonDates.join(' and ')} (UTC).</>}{' '}
              {NAME.astra}&apos;s come from its own saved runs with an earlier copy of the same evaluator, which does not wait for the GPU
              to go idle before each timed run.
            </p>
          </div>
          <div>
            <h3>Speed of light</h3>
            <p>
              The larger of two times, at the evaluator&apos;s H200 rates: moving the bytes the kernel must read and write at {hw.hbm_tbs} TB/s, or doing its math at{' '}
              {hw.bf16_tflops.toLocaleString()} BF16, {hw.fp8_tflops.toLocaleString()} FP8 and {hw.fp32_tflops} FP32 TFLOPS. It is
              recomputed for every shape so both solutions share one floor.
            </p>
          </div>
          <div>
            <h3>Averages</h3>
            <p>
              A kernel&apos;s figures are weighted geometric means over its input shapes, with the suite&apos;s weights. The overall{' '}
              {overall.by.toFixed(2)}× is the plain geometric mean over the {s.ks.length} kernels. The suite&apos;s two 4-GPU problems
              have no solutions yet and are not shown.
            </p>
          </div>
        </div>
        <Disclosure summary={`Source files (${s.ks.length * 2})`}>
          <ul className="kb-sources">
            {s.ks.map((k) => (
              <li key={k.id}>
                <div className="kb-src-k">{k.id}</div>
                <div className="mono">
                  <span className="neon">{NAME.neon}</span> {k.sources.neon}
                </div>
                <div className="mono">
                  <span className="astra">{NAME.astra}</span> {k.sources.astra}
                </div>
              </li>
            ))}
          </ul>
        </Disclosure>
      </section>
    </main>
  )
}
