import { useState } from 'react'
import { linear, linePath, log, niceDomain, niceTicks, stepPath, useWidth } from './scale'

/** A tiny climb: merged-engine steps plus the best-so-far, with the reference as a dashed line. */
export function Spark({ engine, best, refv, width = 260, height = 64 }: {
  engine: { t: number; v: number }[]
  best?: { t: number; v: number }[]
  refv?: number
  width?: number
  height?: number
}) {
  const all = [...engine, ...(best ?? [])]
  if (!all.length) return <svg width={width} height={height} />
  const t0 = Math.min(...all.map((p) => p.t))
  const t1 = Math.max(...all.map((p) => p.t))
  const vs = [...all.map((p) => p.v), ...(refv ? [refv] : [])]
  const [y0, y1] = [0, Math.max(...vs) * 1.08]
  const X = linear(t0, t1 || t0 + 1, 2, width - 4)
  const Y = linear(y0, y1, height - 3, 4)
  const last = engine[engine.length - 1]
  return (
    <svg width={width} height={height} style={{ display: 'block', overflow: 'visible' }}>
      {refv !== undefined && <line x1={0} x2={width} y1={Y(refv)} y2={Y(refv)} stroke="var(--ref)" strokeDasharray="4 4" strokeWidth={1.2} />}
      {best && best.length > 0 && <path d={linePath(best.map((p) => ({ x: X(p.t), y: Y(p.v) })))} fill="none" stroke="var(--amber)" strokeWidth={1.4} opacity={0.75} />}
      <path d={stepPath(engine.map((p) => ({ x: X(p.t), y: Y(p.v) })), width - 4)} fill="none" stroke="var(--arc)" strokeWidth={2} />
      {last && <circle cx={width - 4} cy={Y(last.v)} r={3.5} fill="var(--arc)" />}
    </svg>
  )
}

export interface LineSeries { id: string; label: string; color: string; dashed?: boolean; points: { x: number; y: number }[] }

/** Small multi-line chart (x = batch rows, y = time). */
export function Lines({ series, height = 220, xLabel, yFmt, logX }: { series: LineSeries[]; height?: number; xLabel: string; yFmt: (v: number) => string; logX?: boolean }) {
  const [ref, w] = useWidth<HTMLDivElement>(500)
  const [hover, setHover] = useState<{ s: LineSeries; p: { x: number; y: number } } | null>(null)
  const M = { t: 14, r: 14, b: 40, l: 58 }
  const iw = Math.max(120, w - M.l - M.r)
  const ih = height - M.t - M.b
  const pts = series.flatMap((s) => s.points)
  if (!pts.length) return <div ref={ref} className="empty">No profile for this subsystem.</div>
  const xsAll = [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b)
  const xMin = Math.min(...xsAll)
  const xMax = Math.max(...xsAll)
  const X = logX && xMin > 0 ? log(xMin, xMax, M.l + 6, M.l + iw - 6) : linear(xMin, xMax, M.l + 6, M.l + iw - 6)
  const [y0, y1] = niceDomain(0, Math.max(...pts.map((p) => p.y)), 0.1, true)
  const Y = linear(y0, y1, M.t + ih, M.t)
  return (
    <div ref={ref} className="chart" style={{ height }}>
      <svg width={w} height={height}>
        {niceTicks(y0, y1, 4).map((t) => (
          <g key={t} className="tick">
            <line className="gridline" x1={M.l} x2={M.l + iw} y1={Y(t)} y2={Y(t)} />
            <text x={M.l - 8} y={Y(t) + 4} textAnchor="end">{yFmt(t)}</text>
          </g>
        ))}
        <line className="axisline" x1={M.l} x2={M.l + iw} y1={M.t + ih} y2={M.t + ih} />
        {xsAll.map((x) => (
          <text key={x} x={X(x)} y={M.t + ih + 18} textAnchor="middle" className="tnum">{x}</text>
        ))}
        <text x={M.l + iw} y={M.t + ih + 35} textAnchor="end" style={{ fontSize: 11 }}>{xLabel}</text>
        {series.map((s) => (
          <g key={s.id} opacity={hover && hover.s.id !== s.id ? 0.35 : 1}>
            <path d={linePath(s.points.map((p) => ({ x: X(p.x), y: Y(p.y) })))} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? '4 4' : undefined} />
            {s.points.map((p) => (
              <g key={p.x} onMouseEnter={() => setHover({ s, p })} onMouseLeave={() => setHover(null)}>
                <circle cx={X(p.x)} cy={Y(p.y)} r={12} fill="transparent" />
                <circle cx={X(p.x)} cy={Y(p.y)} r={4} fill={s.color} stroke="var(--panel)" strokeWidth={1.5} />
              </g>
            ))}
          </g>
        ))}
      </svg>
      {hover && (
        <div className="hovercard" style={{ left: Math.min(X(hover.p.x) + 12, w - 230), top: Math.max(0, Y(hover.p.y) - 10) }}>
          <div className="t">{hover.s.label}</div>
          <div className="r"><span>{hover.p.x} rows</span><b>{yFmt(hover.p.y)}</b></div>
        </div>
      )}
    </div>
  )
}

/** A ring gauge for a share (cache hits, KV use). */
export function Ring({ value, size = 76, color = 'var(--arc)', label }: { value?: number; size?: number; color?: string; label?: string }) {
  const r = size / 2 - 6
  const c = 2 * Math.PI * r
  const v = value === undefined ? 0 : Math.max(0, Math.min(1, value))
  return (
    <svg width={size} height={size} style={{ display: 'block' }}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--sunk)" strokeWidth={7} />
      {value !== undefined && (
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={7} strokeLinecap="round"
          strokeDasharray={`${c * v} ${c}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} style={{ transition: 'stroke-dasharray .5s ease' }} />
      )}
      <text x="50%" y="50%" dy="0.35em" textAnchor="middle" style={{ fontSize: 15, fontWeight: 600, fill: 'var(--ink)' }}>
        {label ?? (value === undefined ? '—' : `${Math.round(v * 100)}%`)}
      </text>
    </svg>
  )
}
