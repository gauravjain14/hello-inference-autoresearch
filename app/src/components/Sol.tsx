import { ms, when } from '../lib/format'
import { solTrend, type AcctSnap, type Sol } from '../lib/model'
import { regimeName } from '../lib/vocab'
import { Tip } from './ui'

/** The brand gauge: an arc from zero to the speed of light, filled to how close the step is. */
export function SolGauge({ frac, size = 132, stroke = 11 }: { frac?: number; size?: number; stroke?: number }) {
  const r = size / 2 - stroke / 2 - 1
  const cx = size / 2
  const cy = size / 2
  const a0 = Math.PI * 0.8
  const a1 = Math.PI * 2.2
  const pt = (a: number) => [cx + r * Math.cos(a), cy + r * Math.sin(a)]
  const arc = (f: number) => {
    const a = a0 + (a1 - a0) * Math.max(0.0001, Math.min(1, f))
    const [x0, y0] = pt(a0)
    const [x1, y1] = pt(a)
    return `M${x0},${y0}A${r},${r} 0 ${a - a0 > Math.PI ? 1 : 0} 1 ${x1},${y1}`
  }
  const [ex, ey] = pt(a0 + (a1 - a0) * Math.min(1, frac ?? 0))
  return (
    <svg width={size} height={size * 0.86} viewBox={`0 0 ${size} ${size * 0.86}`} style={{ display: 'block', overflow: 'visible' }}>
      <path d={arc(1)} fill="none" stroke="var(--sunk)" strokeWidth={stroke} strokeLinecap="round" />
      {frac !== undefined && <path d={arc(frac)} fill="none" stroke="var(--arc)" strokeWidth={stroke} strokeLinecap="round" style={{ transition: 'all .6s ease' }} />}
      {frac !== undefined && <circle cx={ex} cy={ey} r={stroke / 2 + 2.5} fill="var(--panel)" stroke="var(--arc)" strokeWidth={2.5} />}
      <text x={cx} y={cy + 4} textAnchor="middle" style={{ fontSize: size * 0.22, fontWeight: 580, fill: 'var(--ink)', letterSpacing: '-0.03em', fontFamily: 'var(--font)' }}>
        {frac === undefined ? '—' : `${Math.round(frac * 100)}%`}
      </text>
      <text x={cx} y={cy + 4 + size * 0.13} textAnchor="middle" style={{ fontSize: 11, fill: 'var(--ink-3)', fontFamily: 'var(--font)' }}>of speed of light</text>
    </svg>
  )
}

export function SolCard({ s, history, onClick, selected }: { s: Sol; history: AcctSnap[]; onClick?: () => void; selected?: boolean }) {
  const trend = solTrend(history, s.regime)
  const first = trend[0]
  return (
    <button onClick={onClick} className="card clickable" style={{ textAlign: 'left', cursor: onClick ? 'pointer' : 'default', padding: '22px 22px 18px', display: 'flex', gap: 18, alignItems: 'center', boxShadow: selected ? '0 0 0 1px var(--arc), var(--shadow)' : undefined, borderColor: selected ? 'var(--arc)' : undefined }}>
      <SolGauge frac={s.frac} size={124} />
      <div style={{ minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: 14.5 }}>{regimeName(s.regime).replace(/ · \w+ context$/, '')}</div>
        {/ · \w+ context$/.test(regimeName(s.regime)) && <div className="faint" style={{ fontSize: 12 }}>{regimeName(s.regime).match(/(\w+) context$/)![1].toUpperCase()} tokens of context</div>}
        <div className="muted" style={{ fontSize: 13, marginTop: 6 }}>
          <b style={{ color: 'var(--ink)', fontWeight: 580 }}>{ms(s.measured)}</b> per step now
        </div>
        <div className="muted" style={{ fontSize: 13 }}>
          <b style={{ color: 'var(--ink)', fontWeight: 580 }}>{ms(s.floor)}</b> at the speed of light
        </div>
        <div className="faint" style={{ fontSize: 12, marginTop: 8 }}>
          {s.phases === 1 ? (s.atFloor ? 'At its floor' : 'Not yet at its floor') : `${s.atFloor} of ${s.phases} parts at their floor`}
        </div>
        {first && trend.length > 1 && (
          <Tip text={trend.map((t) => `${t.tag === 'engine' ? 'start' : t.tag.replace('integration-r', 'round ')} (${when(t.at)}): ${Math.round(t.frac * 100)}% · ${ms(t.measured)}`).join('\n')}>
            <div className="faint" style={{ fontSize: 12 }}>
              {Math.round(first.frac * 100)}% at the start → {Math.round(s.frac * 100)}% now
            </div>
          </Tip>
        )}
      </div>
    </button>
  )
}

/** Compact bars for a fleet card. */
export function SolBars({ sols }: { sols: Sol[] }) {
  return (
    <div className="stack gap-12">
      {sols.map((s) => (
        <div key={s.regime}>
          <div className="row between" style={{ fontSize: 12.5 }}>
            <span className="muted">{regimeName(s.regime).replace(' · 4k context', '')}</span>
            <span><b style={{ fontWeight: 600, fontSize: 15 }}>{Math.round(s.frac * 100)}%</b></span>
          </div>
          <div style={{ position: 'relative', height: 8, borderRadius: 99, background: 'var(--sunk)', marginTop: 5 }}>
            <div style={{ position: 'absolute', inset: 0, width: `${s.frac * 100}%`, background: 'var(--arc)', borderRadius: 99 }} />
          </div>
        </div>
      ))}
    </div>
  )
}
