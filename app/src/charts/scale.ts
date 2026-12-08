import { useEffect, useRef, useState } from 'react'

export function linear(d0: number, d1: number, r0: number, r1: number) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0)
  const f = (v: number) => r0 + (v - d0) * k
  f.invert = (p: number) => (k === 0 ? d0 : d0 + (p - r0) / k)
  return f
}
export function log(d0: number, d1: number, r0: number, r1: number) {
  const l0 = Math.log10(d0)
  const l1 = Math.log10(d1)
  return (v: number) => r0 + ((Math.log10(v) - l0) / (l1 - l0 || 1)) * (r1 - r0)
}

export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!(max > min)) return [min]
  const span = max - min
  const step0 = span / count
  const mag = Math.pow(10, Math.floor(Math.log10(step0)))
  const err = step0 / mag
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag
  const start = Math.ceil(min / step) * step
  const out: number[] = []
  for (let v = start; v <= max + step * 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}
export function niceDomain(min: number, max: number, pad = 0.08, zero = false): [number, number] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1]
  if (min === max) return [min * 0.9, max * 1.1 || 1]
  const span = max - min
  let lo = min - span * pad
  let hi = max + span * pad
  if (zero || lo < 0 && min >= 0) lo = Math.max(0, zero ? 0 : lo)
  const t = niceTicks(lo, hi, 5)
  const step = t.length > 1 ? t[1] - t[0] : span
  lo = Math.floor(lo / step) * step
  hi = Math.ceil(hi / step) * step
  if (zero) lo = 0
  return [lo, hi]
}

export function useWidth<T extends HTMLElement>(initial = 800) {
  const ref = useRef<T>(null)
  const [w, setW] = useState(initial)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver((e) => {
      const cw = e[0].contentRect.width
      if (cw > 0) setW(Math.round(cw))
    })
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

export function stepPath(pts: { x: number; y: number }[], xEnd?: number) {
  if (!pts.length) return ''
  let d = `M${pts[0].x},${pts[0].y}`
  for (let i = 1; i < pts.length; i++) d += `H${pts[i].x}V${pts[i].y}`
  if (xEnd !== undefined && xEnd > pts[pts.length - 1].x) d += `H${xEnd}`
  return d
}
export function linePath(pts: { x: number; y: number }[]) {
  return pts.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join('')
}
