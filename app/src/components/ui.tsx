import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { STATUS, type Status } from '../lib/vocab'

export function Tip({ text, children }: { text: ReactNode; children: ReactNode }) {
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null)
  const ref = useRef<HTMLSpanElement>(null)
  return (
    <span
      ref={ref}
      style={{ display: 'inline-flex' }}
      onMouseEnter={() => {
        const r = ref.current?.getBoundingClientRect()
        if (r) setPos({ x: r.left + r.width / 2, y: r.bottom + 8 })
      }}
      onMouseLeave={() => setPos(null)}
    >
      {children}
      {pos &&
        createPortal(
          <div className="tip" style={{ left: Math.min(Math.max(12, pos.x - 150), window.innerWidth - 312), top: pos.y }}>
            {text}
          </div>,
          document.body,
        )}
    </span>
  )
}

export function Info({ text }: { text: ReactNode }) {
  return (
    <Tip text={text}>
      <span className="info">i</span>
    </Tip>
  )
}

export function Seg<T extends string | number>({ value, options, onChange, size }: {
  value: T
  options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[]
  onChange: (v: T) => void
  size?: 'sm'
}) {
  return (
    <div className={`seg ${size ?? ''}`} role="tablist">
      {options.map((o) => (
        <button key={String(o.value)} className={o.value === value ? 'on' : ''} disabled={o.disabled} title={o.title} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function StatusPill({ status, small }: { status: Status; small?: boolean }) {
  const s = STATUS[status]
  return (
    <Tip text={s.about}>
      <span className={`pill ${s.tone}`} style={small ? { height: 22, fontSize: 12 } : undefined}>
        <StatusGlyph status={status} />
        {s.name}
      </span>
    </Tip>
  )
}

/** Shape + colour for each outcome, so identity never rests on colour alone. */
export function StatusGlyph({ status, size = 10 }: { status: Status; size?: number }) {
  const h = size / 2
  const c = `var(--${toneVar(status)})`
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ flex: 'none' }}>
      {status === 'engine' && <rect x={0.5} y={0.5} width={size - 1} height={size - 1} rx={2} fill={c} />}
      {status === 'kept' && <circle cx={h} cy={h} r={h - 0.5} fill={c} />}
      {status === 'held' && <circle cx={h} cy={h} r={h - 1.5} fill="none" stroke={c} strokeWidth={2} />}
      {status === 'staged' && <path d={`M${h} 1L${size - 1} ${h}L${h} ${size - 1}L1 ${h}Z`} fill="none" stroke={c} strokeWidth={1.6} />}
      {(status === 'rejected' || status === 'failed') && <path d={`M1.5 1.5L${size - 1.5} ${size - 1.5}M${size - 1.5} 1.5L1.5 ${size - 1.5}`} stroke={c} strokeWidth={1.8} strokeLinecap="round" />}
      {(status === 'neutral' || status === 'pending' || status === 'reference') && <circle cx={h} cy={h} r={h - 2} fill={c} />}
    </svg>
  )
}
export function toneVar(s: Status) {
  return s === 'engine' || s === 'kept' ? 'arc' : s === 'held' ? 'amber' : s === 'staged' ? 'violet' : s === 'rejected' || s === 'failed' ? 'rose' : 'ref'
}

export function Drawer({ open, onClose, head, children }: { open: boolean; onClose: () => void; head: ReactNode; children: ReactNode }) {
  useEffect(() => {
    if (!open) return
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', k)
      document.body.style.overflow = ''
    }
  }, [open, onClose])
  if (!open) return null
  return createPortal(
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog">
        <div className="dhead">
          <div className="row between" style={{ alignItems: 'flex-start' }}>
            <div style={{ flex: 1, minWidth: 0 }}>{head}</div>
            <button className="iconbtn" onClick={onClose} aria-label="Close">
              <svg width="12" height="12" viewBox="0 0 12 12"><path d="M1 1l10 10M11 1L1 11" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
            </button>
          </div>
        </div>
        <div className="dbody">{children}</div>
      </aside>
    </>,
    document.body,
  )
}

export function Chev() {
  return (
    <svg className="chev" width="12" height="12" viewBox="0 0 12 12"><path d="M4 2l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
  )
}

export function Disclosure({ summary, children, open, className }: { summary: ReactNode; children: ReactNode; open?: boolean; className?: string }) {
  return (
    <details className={`disc ${className ?? ''}`} open={open}>
      <summary>
        <Chev />
        {summary}
      </summary>
      <div style={{ paddingTop: 12 }}>{children}</div>
    </details>
  )
}

export function NotMeasured({ text = 'not measured' }: { text?: string }) {
  return <span className="na">{text}</span>
}

export function Delta({ a, b, better }: { a?: number; b?: number; better: 'up' | 'down' }) {
  if (a === undefined || b === undefined || !b) return null
  const r = a / b
  const pct = (r - 1) * 100
  const good = better === 'up' ? pct > 0.5 : pct < -0.5
  const bad = better === 'up' ? pct < -0.5 : pct > 0.5
  const cls = good ? 'up' : bad ? 'down' : 'flat'
  const label = better === 'up' ? `${r.toFixed(2)}×` : pct < 0 ? `${(1 / r).toFixed(2)}× faster` : `${r.toFixed(2)}× slower`
  return <span className={`delta ${cls}`}>{label}</span>
}

export function SectionHead({ n, title, lede, right, id }: { n: string; title: string; lede?: ReactNode; right?: ReactNode; id?: string }) {
  return (
    <div className="section-head" id={id}>
      <div>
        <div className="eyebrow" style={{ marginBottom: 8 }}>
          <span style={{ color: 'var(--arc)' }}>{n}</span>
        </div>
        <h2>{title}</h2>
        {lede && <p>{lede}</p>}
      </div>
      {right}
    </div>
  )
}

export function Skeleton({ h = 120 }: { h?: number }) {
  return <div className="skeleton" style={{ height: h }} />
}

export function ArcMark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32">
      <path d="M5 25a11 11 0 0 1 22 0" fill="none" stroke="var(--arc)" strokeWidth="4" strokeLinecap="round" />
      <circle cx="23.8" cy="13.2" r="3.2" fill="var(--ink)" />
    </svg>
  )
}

export function RunPill({ run, merges }: { run?: any; merges?: number }) {
  if (!run) return <span className="pill">Verified build</span>
  const detail = merges !== undefined && merges > 0
    ? `${merges} merged ${merges === 1 ? 'round' : 'rounds'}`
    : run.round > 0
      ? `round ${run.round}`
      : run.phase
        ? `phase ${run.phase}`
        : 'starting'
  if (run.status === 'running') return <span className="pill arc"><span className="dot pulse" />Climbing · {detail}</span>
  if (run.status === 'stopped') return <Tip text={run.headline ?? 'Paused cleanly; ready to resume any time.'}><span className="pill"><span className="dot idle" />Paused · {detail}</span></Tip>
  if (run.status === 'refused' || run.status === 'failed') return <Tip text={run.headline ?? run.status}><span className="pill rose">{run.status === 'refused' ? 'Refused' : 'Failed'} · {run.phase ?? 'preflight'}</span></Tip>
  if (run.status === 'done') return <span className="pill">Finished · {detail}</span>
  return <span className="pill">{run.status}</span>
}
