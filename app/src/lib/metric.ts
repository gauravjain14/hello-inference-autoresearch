import { compact, isNum, ms, num, pct } from './format'
import { metric, type MetricKey } from './vocab'

export function fmtM(k: MetricKey, v?: number | null): string {
  if (!isNum(v)) return '—'
  const d = metric(k)
  if (d.kind === 'ms') return ms(v)
  if (d.kind === 'pct') return pct(v)
  if (d.kind === 'x') return v.toFixed(2)
  return num(v)
}
export function fmtAxis(k: MetricKey, v: number): string {
  const d = metric(k)
  if (d.kind === 'ms') return v >= 1000 ? `${+(v / 1000).toFixed(1)} s` : `${+v.toFixed(v < 10 ? 1 : 0)} ms`
  if (d.kind === 'pct') return `${Math.round(v * 100)}%`
  if (d.kind === 'x') return v.toFixed(1)
  return v >= 1000 ? compact(v) : num(v)
}
/** Ratio expressed so that bigger is always better: for latency, vLLM ÷ ours. */
export function goodRatio(k: MetricKey, ours?: number, ref?: number) {
  if (!isNum(ours) || !isNum(ref) || ours === 0 || ref === 0) return undefined
  return metric(k).better === 'up' ? ours / ref : ref / ours
}
