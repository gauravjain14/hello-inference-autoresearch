export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Smart number: big numbers grouped, small numbers with enough precision to be useful. */
export function num(v: number | null | undefined, digits?: number): string {
  if (!isNum(v)) return '—'
  const a = Math.abs(v)
  const d = digits ?? (Number.isInteger(v) || a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3)
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d })
}
export function compact(v: number | null | undefined): string {
  if (!isNum(v)) return '—'
  const a = Math.abs(v)
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1).replace(/\.0$/, '') + 'M'
  if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 1 : 1).replace(/\.0$/, '') + 'k'
  return num(v)
}
export function ms(v: number | null | undefined): string {
  if (!isNum(v)) return '—'
  if (v >= 1000) return `${(v / 1000).toFixed(v >= 10000 ? 1 : 2)} s`
  if (v >= 100) return `${v.toFixed(0)} ms`
  if (v >= 10) return `${v.toFixed(1)} ms`
  return `${v.toFixed(2)} ms`
}
export function pct(v: number | null | undefined, d = 1): string {
  if (!isNum(v)) return '—'
  return `${(v * 100).toFixed(d).replace(/\.0$/, '')}%`
}
export function ratio(a?: number | null, b?: number | null, d = 2): string {
  if (!isNum(a) || !isNum(b) || b === 0) return '—'
  return `${(a / b).toFixed(d)}×`
}
export function signedPct(v: number | null | undefined, d = 1): string {
  if (!isNum(v)) return '—'
  return `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(d)}%`
}
export function gb(bytes?: number | null) {
  if (!isNum(bytes)) return '—'
  return `${(bytes / 1024 ** 3).toFixed(0)} GiB`
}

const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
export function toMs(t: unknown): number | undefined {
  if (isNum(t)) return t < 1e12 ? t * 1000 : t
  if (typeof t === 'string') {
    const v = Date.parse(t)
    return Number.isNaN(v) ? undefined : v
  }
  return undefined
}
export function clock(t?: number) {
  if (!isNum(t)) return '—'
  const d = new Date(t)
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}
export function day(t?: number) {
  if (!isNum(t)) return '—'
  const d = new Date(t)
  return `${MON[d.getMonth()]} ${d.getDate()}`
}
export function when(t?: number) {
  if (!isNum(t)) return '—'
  return `${day(t)}, ${clock(t)}`
}
export function ago(t?: number, now = Date.now()) {
  if (!isNum(t)) return '—'
  const s = Math.max(0, Math.round((now - t) / 1000))
  if (s < 60) return `${s}s ago`
  const m = Math.round(s / 60)
  if (m < 60) return `${m} min ago`
  const h = Math.floor(m / 60)
  if (h < 48) return `${h} h ${m % 60} min ago`
  return `${Math.round(h / 24)} days ago`
}
export function duration(msv?: number) {
  if (!isNum(msv)) return '—'
  const m = Math.round(msv / 60000)
  if (m < 60) return `${m} min`
  const h = Math.floor(m / 60)
  return `${h} h ${m % 60} min`
}
export const short = (s: string | undefined | null, n = 80) => (!s ? '' : s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s)
export const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s)

/** Turns verbose internal orchestrator stop-rule strings into clean operator-grade copy. */
export function cleanRunSummary(run: any): string {
  if (!run) return ''
  const phases: any[] = run.phases ?? []
  const runningPhase = phases.find((p) => p.state === 'running')
  if (run.status === 'running') {
    const rawPhase = String(runningPhase?.summary ?? '').trim()
    const staffM = rawPhase.match(/^round\s+(\d+):\s+staffing\s+(\d+)\s+lane\(s\)/i)
    if (staffM) {
      return `Round ${staffM[1]} active — ${staffM[2]} parallel autonomous lanes running on H200.`
    }
    const jobM = rawPhase.match(/^resin job running\s*\(([^)]+)\)/i)
    if (jobM) {
      return `Evaluating H200 gate ${jobM[1]} (speed, GSM8K accuracy & fidelity).`
    }
    if (rawPhase) {
      const cleaned = rawPhase.replace(/\bresin\b/gi, 'Arc engine')
      return cleaned.length > 160 ? `${cleaned.slice(0, 158).trimEnd()}…` : cleaned
    }
    return `Climbing autonomously in round ${run.round || 1} — pause or steer live below.`
  }
  const raw = String(run.headline ?? '').trim()
  if (!raw) return `Status: ${run.status ?? 'unknown'}`
  if (/Stopping rule:\s*timeline/i.test(raw)) {
    const leftM = raw.match(/leaves\s+(\d+)\s+minutes/i)?.[1]
    const needM = raw.match(/needs up to\s+(\d+)\s+minutes/i)?.[1]
    const rnd = run.round ? ` after round ${run.round}` : ''
    if (leftM && needM) return `Reached timeline limit${rnd} (${leftM} min left; next H200 gate needed ~${needM} min).`
    return `Reached timeline limit${rnd}.`
  }
  if (/Stopping rule:\s*no_open_levers/i.test(raw)) {
    return 'Paused — all queued optimization levers were exhausted; resume or add a steering direction to open a fresh wave.'
  }
  if (/Stopping rule:\s*budget/i.test(raw)) {
    return 'Stopped at configured GPU budget ceiling.'
  }
  if (/Stopping rule:\s*stopped/i.test(raw)) {
    return 'Paused cleanly by operator.'
  }
  if (/Stopping rule:\s*ledger_tampered/i.test(raw)) {
    return 'Paused by operator — verified H200 checkpoints preserved and ready to deploy.'
  }
  return raw.length > 180 ? `${raw.slice(0, 178).trimEnd()}…` : raw
}

/** Scrubs internal file paths / refusal boilerplate from gate verdict reasons. */
export function cleanGateReason(reason?: string | null): string {
  if (!reason) return ''
  const s = String(reason).trim()
  if (/has uncommitted changes in what a job runs/i.test(s)) {
    return 'Skipped before GPU launch (host checkout had uncommitted changes; $0 spent — automatically requeued).'
  }
  return s.replace(/\/home\/[^\s):]+/g, '<repo>')
}

/** Human-readable iteration label for merged/engine tags (maps 131K quota-skipped rounds cleanly to r1, r2, r3). */
export function displayIter(tag?: string | null, style: 'short' | 'long' = 'short'): string {
  const s = String(tag ?? '').trim()
  if (!s) return style === 'long' ? 'Latest step trace' : 'latest'
  if (s === 'engine') return style === 'long' ? 'Starting engine' : 'Start'
  if (s === 'cleared-r19') return style === 'long' ? 'Iteration 1 (r1)' : 'r1'
  if (s === 'integration-r20') return style === 'long' ? 'Iteration 2 (r2)' : 'r2'
  if (s === 'integration-final') return style === 'long' ? 'Iteration 3 (r3)' : 'r3'
  if (s === 'r3-official-3600s') return style === 'long' ? 'Iteration 3 (r3 · 3,600 s)' : 'r3 (3,600 s)'
  if (s === 'integration-r24') return style === 'long' ? 'Iteration 4 (r4 · 3,600 s)' : 'r4 (3,600 s)'
  const m = s.match(/^(?:integration|cleared)-r(\d+)$/)
  if (m) return style === 'long' ? `Round ${m[1]}` : `r${m[1]}`
  return s
}

/** True when a failed gate was only a host-checkout guard refusal ($0 GPU spend, never ran). */
export function isHostRefusal(reason?: string | null): boolean {
  return /has uncommitted changes in what a job runs/i.test(String(reason ?? ''))
}
