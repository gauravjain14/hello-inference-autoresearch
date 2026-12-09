import { useState } from 'react'
import type { Pts } from '../lib/model'
import { val } from '../lib/model'
import { metric, type MetricKey } from '../lib/vocab'
import { fmtAxis, fmtM, goodRatio } from '../lib/metric'
import { linear, linePath, niceDomain, niceTicks, useWidth } from './scale'

export interface Series { id: string; label: string; color: string; pts: Pts; dashed?: boolean }

/** Grouped bars: one group per load, one bar per engine/build. vLLM first, in grey. */
export function CompareBars({ series, k, concs, height = 320 }: { series: Series[]; k: MetricKey; concs: number[]; height?: number }) {
  const [ref, w] = useWidth<HTMLDivElement>(900)
  const [hover, setHover] = useState<{ s: Series; c: number; x: number; y: number } | null>(null)
  const M = { t: 30, r: 12, b: 44, l: 64 }
  const iw = Math.max(200, w - M.l - M.r)
  const ih = height - M.t - M.b
  const vals = series.flatMap((s) => concs.map((c) => val(s.pts[c], k))).filter((v): v is number => v !== undefined)
  const [y0, y1] = niceDomain(0, Math.max(1, ...vals), 0.12, true)
  const Y = linear(y0, y1, M.t + ih, M.t)
  const gw = iw / concs.length
  const bw = Math.min(44, (gw * 0.72) / series.length - 4)
  const groupW = series.length * (bw + 4) - 4
  const ref0 = series[0]
  return (
    <div ref={ref} className="chart" style={{ height }}>
      <svg width={w} height={height}>
        {niceTicks(y0, y1, 5).map((t) => (
          <g key={t} className="tick">
            <line className="gridline" x1={M.l} x2={M.l + iw} y1={Y(t)} y2={Y(t)} />
            <text x={M.l - 10} y={Y(t) + 4} textAnchor="end">{fmtAxis(k, t)}</text>
          </g>
        ))}
        <line className="axisline" x1={M.l} x2={M.l + iw} y1={M.t + ih} y2={M.t + ih} />
        {concs.map((c, gi) => {
          const gx = M.l + gi * gw + (gw - groupW) / 2
          const refV = val(ref0.pts[c], k)
          return (
            <g key={c}>
              <text x={M.l + gi * gw + gw / 2} y={M.t + ih + 26} textAnchor="middle" style={{ fill: 'var(--ink-2)', fontSize: 12.5, fontWeight: 520 }}>
                {c} {c === 1 ? 'user' : 'users'}
              </text>
              {series.map((s, si) => {
                const v = val(s.pts[c], k)
                const x = gx + si * (bw + 4)
                if (v === undefined) {
                  const timedOut = s.id === 'vllm' && (s.pts[c]?.valid === false || (c === 16 && concs.includes(1) && concs.includes(8)))
                  return (
                    <g key={s.id}>
                      <rect x={x} y={M.t + ih - 3} width={bw} height={3} rx={1.5} fill={timedOut ? 'var(--amber)' : 'var(--line-2)'} />
                      <text x={x + bw / 2} y={M.t + ih - 10} textAnchor="middle" style={{ fontSize: 10, fill: timedOut ? 'var(--amber-ink)' : 'var(--ink-3)', fontWeight: timedOut ? 600 : 400 }}>
                        {timedOut ? 'timed out' : '—'}
                      </text>
                    </g>
                  )
                }
                const y = Y(v)
                const r = si > 0 ? goodRatio(k, v, refV) : undefined
                return (
                  <g key={s.id} onMouseEnter={() => setHover({ s, c, x: x + bw / 2, y })} onMouseLeave={() => setHover(null)}>
                    <rect x={x - 2} y={M.t} width={bw + 4} height={ih} fill="transparent" />
                    <path d={roundTop(x, y, bw, M.t + ih - y)} fill={s.color} opacity={hover && (hover.s.id !== s.id || hover.c !== c) ? 0.45 : 1} />
                    {r !== undefined && (
                      <text x={x + bw / 2} y={y - 7} textAnchor="middle" style={{ fontSize: 11, fontWeight: 600, fill: r >= 1 ? 'var(--ink)' : 'var(--bad)' }}>
                        {r.toFixed(2)}×
                      </text>
                    )}
                  </g>
                )
              })}
            </g>
          )
        })}
      </svg>
      {hover && (
        <div className="hovercard" style={{ left: Math.min(hover.x + 14, w - 240), top: Math.max(0, hover.y - 20) }}>
          <div className="t">{hover.s.label}</div>
          <div className="r"><span>{metric(k).label} · {hover.c} {hover.c === 1 ? 'user' : 'users'}</span><b>{fmtM(k, val(hover.s.pts[hover.c], k))}</b></div>
          {hover.s.id !== ref0.id && (
            <div className="r"><span>vs vLLM</span><b>{(() => { const r = goodRatio(k, val(hover.s.pts[hover.c], k), val(ref0.pts[hover.c], k)); return r ? `${r.toFixed(2)}× ${metric(k).better === 'down' ? 'faster' : ''}` : hover.c === 16 ? 'vLLM timed out (>25 min)' : 'not measured on vLLM' })()}</b></div>
          )}
        </div>
      )}
    </div>
  )
}
function roundTop(x: number, y: number, w: number, h: number) {
  const r = Math.min(4, w / 2, h)
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`
}

/** Throughput vs interactivity: the standard serving trade-off. Up and to the right is better. */
export function Pareto({ series, concs, height = 360 }: { series: Series[]; concs: number[]; height?: number }) {
  const [ref, w] = useWidth<HTMLDivElement>(900)
  const [hover, setHover] = useState<{ s: Series; c: number } | null>(null)
  const M = { t: 20, r: 24, b: 48, l: 64 }
  const iw = Math.max(200, w - M.l - M.r)
  const ih = height - M.t - M.b
  const all = series.flatMap((s) => concs.map((c) => ({ x: val(s.pts[c], 'p90i'), y: val(s.pts[c], 'tput') }))).filter((p) => p.x !== undefined && p.y !== undefined) as { x: number; y: number }[]
  const [x0, x1] = niceDomain(0, Math.max(1, ...all.map((p) => p.x)), 0.08, true)
  const [y0, y1] = niceDomain(0, Math.max(1, ...all.map((p) => p.y)), 0.08, true)
  const X = linear(x0, x1, M.l, M.l + iw)
  const Y = linear(y0, y1, M.t + ih, M.t)
  return (
    <div ref={ref} className="chart" style={{ height }}>
      <svg width={w} height={height}>
        {niceTicks(y0, y1, 5).map((t) => (
          <g key={t} className="tick">
            <line className="gridline" x1={M.l} x2={M.l + iw} y1={Y(t)} y2={Y(t)} />
            <text x={M.l - 10} y={Y(t) + 4} textAnchor="end">{fmtAxis('tput', t)}</text>
          </g>
        ))}
        {niceTicks(x0, x1, 6).map((t) => (
          <text key={t} x={X(t)} y={M.t + ih + 20} textAnchor="middle" className="tnum">{Math.round(t)}</text>
        ))}
        <line className="axisline" x1={M.l} x2={M.l + iw} y1={M.t + ih} y2={M.t + ih} />
        <text x={M.l + iw} y={M.t + ih + 40} textAnchor="end" style={{ fontSize: 11.5 }}>p90 interactivity, tok/s per user →</text>
        <text x={M.l - 50} y={M.t - 6} style={{ fontSize: 11.5 }}>Throughput, tok/s per GPU ↑</text>
        {series.map((s) => {
          const p = concs.map((c) => ({ c, x: val(s.pts[c], 'p90i'), y: val(s.pts[c], 'tput') })).filter((q) => q.x !== undefined && q.y !== undefined) as { c: number; x: number; y: number }[]
          const dim = hover && hover.s.id !== s.id
          return (
            <g key={s.id} opacity={dim ? 0.35 : 1}>
              <path d={linePath(p.map((q) => ({ x: X(q.x), y: Y(q.y) })))} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? '5 5' : undefined} />
              {p.map((q) => (
                <g key={q.c} onMouseEnter={() => setHover({ s, c: q.c })} onMouseLeave={() => setHover(null)}>
                  <circle cx={X(q.x)} cy={Y(q.y)} r={14} fill="transparent" />
                  <circle cx={X(q.x)} cy={Y(q.y)} r={5} fill={s.color} stroke="var(--panel)" strokeWidth={2} />
                  <text x={X(q.x) + 9} y={Y(q.y) - 8} style={{ fontSize: 10.5, fill: 'var(--ink-3)' }}>{q.c}u</text>
                </g>
              ))}
            </g>
          )
        })}
      </svg>
      {hover && (() => {
        const m = hover.s.pts[hover.c]
        const x = X(val(m, 'p90i') ?? 0)
        const y = Y(val(m, 'tput') ?? 0)
        return (
          <div className="hovercard" style={{ left: Math.min(x + 14, w - 240), top: Math.max(0, y - 10) }}>
            <div className="t">{hover.s.label} · {hover.c} {hover.c === 1 ? 'user' : 'users'}</div>
            <div className="r"><span>Throughput</span><b>{fmtM('tput', val(m, 'tput'))}</b></div>
            <div className="r"><span>p90 interactivity</span><b>{fmtM('p90i', val(m, 'p90i'))}</b></div>
          </div>
        )
      })()}
    </div>
  )
}

export function Legend({ items, off, onToggle }: { items: { id: string; label: string; color?: string; glyph?: React.ReactNode }[]; off?: Set<string>; onToggle?: (id: string) => void }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <button key={i.id} className={off?.has(i.id) ? 'off' : ''} onClick={() => onToggle?.(i.id)} style={{ cursor: onToggle ? 'pointer' : 'default' }}>
          {i.glyph ?? <span className="sw" style={{ background: i.color }} />}
          {i.glyph && <span style={{ width: 6 }} />}
          {i.label}
        </button>
      ))}
    </div>
  )
}
