import { useMemo, useState } from 'react'
import type { Exp } from '../lib/model'
import { rawVal, val } from '../lib/model'
import { metric, STATUS, laneName, type MetricKey, type Status } from '../lib/vocab'
import { fmtAxis, fmtM } from '../lib/metric'
import { clock, day, when } from '../lib/format'
import { linear, niceDomain, niceTicks, stepPath, useWidth } from './scale'
import { toneVar } from '../components/ui'

export interface RefLine { label: string; value: number; tone: 'ref' | 'violet' }
interface Props {
  exps: Exp[]
  k: MetricKey
  conc: number
  xMode: 'time' | 'index'
  refs: RefLine[]
  show: Record<string, boolean>
  selected?: string
  onSelect: (tag: string) => void
  runs: { id: string; label: string }[]
  height?: number
}

const H = 400

export function ClimbChart({ exps, k, conc, xMode, refs, show, selected, onSelect, runs, height = H }: Props) {
  const [ref, w] = useWidth<HTMLDivElement>(1000)
  const [hover, setHover] = useState<string | null>(null)
  const def = metric(k)
  const narrow = w < 540
  const M = narrow ? { t: 24, r: 94, b: 36, l: 44 } : { t: 24, r: 150, b: 40, l: 64 }

  const metricOf = (e: Exp) => (e.tag === 'engine' ? (val(e.pts[conc], k) ?? rawVal(e.pts[conc], k)) : val(e.pts[conc], k))

  const pts = useMemo(() => {
    const plotted = exps.filter((e) => e.status !== 'reference' && metricOf(e) !== undefined)
    return plotted.map((e, i) => ({ e, i, v: metricOf(e)! }))
  }, [exps, conc, k])

  const visible = pts.filter((p) => p.e.status === 'engine' || show[p.e.status] !== false)
  const vals = [...(visible.length ? visible : pts).map((p) => p.v), ...refs.map((r) => r.value)]
  const zero = def.better === 'up' && def.kind !== 'x'
  const [y0, y1] = vals.length ? niceDomain(Math.min(...vals), Math.max(...vals), 0.08, zero) : [0, 1]
  const iw = Math.max(120, w - M.l - M.r)
  const ih = height - M.t - M.b
  const t0 = pts.length ? pts[0].e.at : 0
  const t1 = pts.length ? pts[pts.length - 1].e.at : 1
  const xs = xMode === 'time' ? linear(t0, t1 + (t1 - t0) * 0.01, M.l, M.l + iw) : linear(0, Math.max(1, pts.length - 1), M.l, M.l + iw)
  const X = (p: { e: Exp; i: number }) => (xMode === 'time' ? xs(p.e.at) : xs(p.i))
  const Y = linear(y0, y1, M.t + ih, M.t)

  const engine = pts.filter((p) => p.e.status === 'engine')
  const enginePath = stepPath(engine.map((p) => ({ x: X(p), y: Y(p.v) })), M.l + iw)
  const lastEngine = engine[engine.length - 1]

  // best point among the experiments shown, for one direct label
  const better = def.better === 'up' ? (a: number, b: number) => a > b : (a: number, b: number) => a < b
  const best = visible.filter((p) => p.e.status !== 'engine').reduce<(typeof pts)[number] | undefined>((b, p) => (!b || better(p.v, b.v) ? p : b), undefined)

  const yTicks = niceTicks(y0, y1, 5)
  const xTicks = useMemo(() => {
    if (xMode === 'index') {
      const step = pts.length > 80 ? 20 : pts.length > 30 ? 10 : 5
      return Array.from({ length: Math.floor((pts.length - 1) / step) + 1 }, (_, i) => i * step).map((i) => ({ x: xs(i), label: `#${i + 1}` }))
    }
    const span = t1 - t0
    const H6 = 3600e3 * (span > 3 * 86400e3 ? 12 : span > 36 * 3600e3 ? 6 : span > 8 * 3600e3 ? 3 : 1)
    const raw: { x: number; label: string }[] = []
    const start = Math.ceil(t0 / H6) * H6
    for (let t = start; t <= t1; t += H6) {
      const d = new Date(t)
      raw.push({ x: xs(t), label: d.getHours() === 0 ? day(t) : clock(t) })
    }
    const minGap = narrow ? 64 : 46
    const out: { x: number; label: string }[] = []
    for (const tk of raw) {
      if (!out.length || tk.x - out[out.length - 1].x >= minGap) out.push(tk)
    }
    return out
  }, [xMode, pts, t0, t1, xs, narrow])

  // run boundaries
  const bounds = runs.slice(1).map((r) => {
    const first = pts.find((p) => p.e.run === r.id)
    return first ? { x: X(first), label: r.label } : null
  }).filter(Boolean) as { x: number; label: string }[]

  const nearest = (mx: number, my: number) => {
    let bestD = 30 * 30
    let hit: string | null = null
    for (const p of visible) {
      const dx = X(p) - mx
      const dy = Y(p.v) - my
      const d = dx * dx + dy * dy
      if (d < bestD) {
        bestD = d
        hit = p.e.id
      }
    }
    return hit
  }
  const hp = hover ? pts.find((p) => p.e.id === hover) : undefined
  const engineAt = (t: number) => {
    let cur: (typeof engine)[number] | undefined
    for (const p of engine) if (p.e.at <= t) cur = p
    return cur
  }

  const labels = [
    ...refs.map((r) => ({ y: Y(r.value), title: r.label, value: fmtM(k, r.value), color: 'var(--ink-2)', weight: 520 })),
    ...(lastEngine ? [{ y: Y(lastEngine.v), title: 'Merged engine', value: fmtM(k, lastEngine.v), color: 'var(--arc-ink)', weight: 600 }] : []),
  ].sort((a, b) => a.y - b.y)
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 32) labels[i].y = labels[i - 1].y + 32
  const overflow = labels.length ? labels[labels.length - 1].y - (M.t + ih) : 0
  if (overflow > 0) labels.forEach((l) => (l.y -= overflow))

  return (
    <div ref={ref} className="chart" style={{ height }}>
      <svg width={w} height={height}
        onMouseMove={(ev) => {
          const r = (ev.currentTarget as SVGSVGElement).getBoundingClientRect()
          setHover(nearest(ev.clientX - r.left, ev.clientY - r.top))
        }}
        onMouseLeave={() => setHover(null)}
        onClick={() => hover && onSelect(hover)}
        style={{ cursor: hover ? 'pointer' : 'default' }}
      >
        {yTicks.map((t) => (
          <g key={t} className="tick">
            <line className="gridline" x1={M.l} x2={M.l + iw} y1={Y(t)} y2={Y(t)} />
            <text x={M.l - 10} y={Y(t) + 4} textAnchor="end">{fmtAxis(k, t)}</text>
          </g>
        ))}
        <line className="axisline" x1={M.l} x2={M.l + iw} y1={M.t + ih} y2={M.t + ih} />
        {xTicks.map((t, i) => (
          <text key={i} x={t.x} y={M.t + ih + 22} textAnchor="middle">{t.label}</text>
        ))}
        {bounds.map((b, i) => (
          <g key={i}>
            <line x1={b.x - 6} x2={b.x - 6} y1={M.t} y2={M.t + ih} stroke="var(--line-2)" strokeDasharray="2 4" />
            <text x={b.x - 1} y={M.t + 10} style={{ fontSize: 11, fill: 'var(--ink-3)' }}>{b.label}</text>
          </g>
        ))}
        {/* reference lines (labels drawn once below, spaced so they never collide) */}
        {refs.map((r) => (
          <line key={r.label} x1={M.l} x2={M.l + iw} y1={Y(r.value)} y2={Y(r.value)} stroke={`var(--${r.tone})`} strokeWidth={1.5} strokeDasharray={r.tone === 'ref' ? '5 5' : '2 4'} />
        ))}
        {/* merged engine */}
        <path d={enginePath} fill="none" stroke="var(--arc)" strokeWidth={2.25} strokeLinejoin="round" />
        {engine.map((p) => (
          <rect key={p.e.id} x={X(p) - 4} y={Y(p.v) - 4} width={8} height={8} rx={2} fill="var(--arc)" stroke="var(--panel)" strokeWidth={2} />
        ))}
        {/* experiments */}
        {visible.filter((p) => p.e.status !== 'engine').map((p) => {
          const x = X(p)
          const y = Y(p.v)
          const c = `var(--${toneVar(p.e.status)})`
          const sel = p.e.id === selected || p.e.id === hover
          const s = sel ? 6.5 : 4.8
          return (
            <g key={p.e.id}>
              {sel && <circle cx={x} cy={y} r={13} fill={c} opacity={0.14} />}
              <Mark status={p.e.status} x={x} y={y} s={s} c={c} />
            </g>
          )
        })}
        {labels.map((l) => (
          <g key={l.title} pointerEvents="none">
            <text x={M.l + iw + (narrow ? 6 : 12)} y={l.y + 1} style={{ fill: l.color, fontSize: narrow ? 10.5 : 12, fontWeight: l.weight }}>{l.title}</text>
            <text x={M.l + iw + (narrow ? 6 : 12)} y={l.y + (narrow ? 14 : 16)} style={{ fill: 'var(--ink-3)', fontSize: narrow ? 10 : 11.5 }}>{l.value}</text>
          </g>
        ))}
        {best && (
          <g pointerEvents="none">
            <line x1={X(best)} x2={X(best)} y1={Y(best.v) - 9} y2={Y(best.v) - 26} stroke="var(--line-2)" />
            <text x={X(best)} y={Y(best.v) - 31} textAnchor={X(best) > M.l + iw - 80 ? 'end' : 'middle'} style={{ fill: 'var(--ink)', fontSize: 12, fontWeight: 600 }}>
              Best {fmtM(k, best.v)}
            </text>
          </g>
        )}
      </svg>
      {hp && (
        <div className="hovercard" style={{ left: Math.max(8, Math.min(X(hp) + 16, w - 260)), top: Math.max(0, Y(hp.v) - 40) }}>
          <div className="t">{hp.e.lever ? shortLever(hp.e.lever) : hp.e.status === 'engine' ? 'Merged engine' : hp.e.tag}</div>
          <div className="r"><span>{STATUS[hp.e.status as Status].name}</span><span>{laneName(hp.e.lane)}</span></div>
          <div className="r"><span>{def.label} · {conc} {conc === 1 ? 'user' : 'users'}</span><b>{fmtM(k, hp.v)}</b></div>
          {hp.e.tag === 'engine' && hp.e.pts[conc]?.valid === false && (
            <div className="r"><span>Baseline reliability</span><b className="bad">{hp.e.pts[conc]?.err ?? 0} errors at start</b></div>
          )}
          {hp.e.status !== 'engine' && (() => {
            const base = engineAt(hp.e.at)
            if (!base) return null
            const d = ((hp.v - base.v) / base.v) * 100
            return <div className="r"><span>vs merged engine then</span><b className={(def.better === 'up' ? d > 0 : d < 0) ? 'good' : 'bad'}>{d > 0 ? '+' : ''}{d.toFixed(1)}%</b></div>
          })()}
          <div className="r"><span>{when(hp.e.at)}</span><span className="faint">click for why</span></div>
        </div>
      )}
    </div>
  )
}

export function Mark({ status, x, y, s, c }: { status: Status; x: number; y: number; s: number; c: string }) {
  if (status === 'held') return <circle cx={x} cy={y} r={s} fill="var(--panel)" stroke={c} strokeWidth={2.2} />
  if (status === 'staged') return <path d={`M${x} ${y - s - 1}L${x + s + 1} ${y}L${x} ${y + s + 1}L${x - s - 1} ${y}Z`} fill="var(--panel)" stroke={c} strokeWidth={1.8} />
  if (status === 'rejected' || status === 'failed')
    return <path d={`M${x - s + 1} ${y - s + 1}L${x + s - 1} ${y + s - 1}M${x + s - 1} ${y - s + 1}L${x - s + 1} ${y + s - 1}`} stroke={c} strokeWidth={2} strokeLinecap="round" />
  if (status === 'neutral' || status === 'pending') return <circle cx={x} cy={y} r={s - 1.4} fill="var(--ref)" stroke="var(--panel)" strokeWidth={1.5} />
  return <circle cx={x} cy={y} r={s} fill={c} stroke="var(--panel)" strokeWidth={2} />
}

export function shortLever(l: string) {
  const s = l.replace(/\s*\((?:off|kar)[^)]*\)\s*$/i, '').replace(/\s*\(kar\)/i, '')
  return s.length > 90 ? s.slice(0, 88).trimEnd() + '…' : s
}
