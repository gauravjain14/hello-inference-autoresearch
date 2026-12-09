import { useEffect, useState, useSyncExternalStore } from 'react'
import { PUBLIC, loadManifest, snapshotUrl } from './public'

// Shared reactive cache of API responses. Every view subscribes to the URLs it needs;
// old data stays on screen while fresh polls arrive (zero skeleton flash on refresh).

type Entry = { data?: unknown; error?: string; at?: number; inflight?: Promise<void>; every: number; subs: number; timer?: number }
const store = new Map<string, Entry>()
const listeners = new Set<() => void>()
let version = 0
const emit = () => {
  version++
  listeners.forEach((l) => l())
}

export async function reload(url: string) {
  let e = store.get(url)
  if (!e) {
    e = { every: 0, subs: 0 }
    store.set(url, e)
  }
  if (e.inflight) return e.inflight
  e.inflight = (async () => {
    try {
      let src = url
      if (PUBLIC) {
        // Public build: read the static snapshot; anything not exported is simply unavailable.
        const m = await loadManifest()
        if (m && !m.urls.includes(url)) throw new Error('not in public snapshot')
        src = snapshotUrl(url)
      }
      const r = await fetch(src, { headers: { accept: 'application/json' } })
      if (!r.ok) throw new Error(`${r.status}`)
      e!.data = await r.json()
      e!.error = undefined
      e!.at = Date.now()
    } catch (err) {
      e!.error = String((err as Error).message || err)
    } finally {
      e!.inflight = undefined
      emit()
    }
  })()
  return e.inflight
}

export async function apiPost<T = any>(url: string, body: unknown = {}): Promise<T> {
  if (PUBLIC) throw new Error('This public view is read-only.')
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json', accept: 'application/json' },
    body: JSON.stringify(body),
  })
  const text = await r.text()
  let parsed: any = undefined
  try {
    parsed = text ? JSON.parse(text) : {}
  } catch {
    parsed = { detail: text }
  }
  if (!r.ok) {
    const det = parsed?.detail
    const msg = typeof det === 'string'
      ? det
      : (det && typeof det === 'object' && typeof det.message === 'string')
        ? det.message
        : JSON.stringify(det ?? parsed ?? r.status)
    const err: any = new Error(msg || `HTTP ${r.status}`)
    err.status = r.status
    err.detail = det
    err.data = parsed
    throw err
  }
  return parsed as T
}

function subscribe(url: string, every: number) {
  // The public snapshot changes at most every few minutes: poll gently.
  if (PUBLIC && every > 0) every = Math.max(every, 300000)
  let e = store.get(url)
  if (!e) {
    e = { every, subs: 0 }
    store.set(url, e)
  }
  e.subs++
  e.every = e.every ? Math.min(e.every, every) : every
  if (!e.at || (e.every > 0 && Date.now() - e.at > e.every)) reload(url)
  if (!e.timer && e.every > 0) {
    e.timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') reload(url)
    }, e.every)
  }
  return () => {
    e!.subs--
    if (e!.subs <= 0 && e!.timer) {
      clearInterval(e!.timer)
      e!.timer = undefined
    }
  }
}

export function useApi<T = any>(url: string | null | undefined, every = 30000) {
  useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => version,
  )
  useEffect(() => {
    if (!url) return
    return subscribe(url, every)
  }, [url, every])
  const e = url ? store.get(url) : undefined
  return { data: e?.data as T | undefined, error: e?.error, at: e?.at, loading: !!url && !e?.data && !e?.error }
}

export function useLastUpdate() {
  useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => version,
  )
  let t = 0
  let err = 0
  store.forEach((e) => {
    if (e.at && e.at > t) t = e.at
    if (e.error) err++
  })
  return { at: t || undefined, errors: err }
}

export function useNow(every = 5000) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), every)
    return () => clearInterval(id)
  }, [every])
  return now
}

export const URLS = {
  targets: '/api/app/targets',
  forwardPass: (targetId: string) => `/api/app/targets/${encodeURIComponent(targetId.replace(/\//g, '~'))}/forward-pass`,
  evolution: (targetId: string) => `/api/app/targets/${encodeURIComponent(targetId.replace(/\//g, '~'))}/evolution`,
  trafficPolicy: '/api/app/traffic-policy',
  runs: '/launcher/v1/runs',
  run: (rid: string) => `/launcher/v1/runs/${rid}`,
  hardware: '/launcher/hardware',
  feasibility: '/launcher/feasibility',
  preview: '/launcher/v1/preview',
  launchRun: '/launcher/runs',
  stopRun: (rid: string) => `/launcher/runs/${rid}/stop`,
  holdRun: (rid: string) => `/launcher/runs/${rid}/hold`,
  resumeRun: (rid: string) => `/launcher/runs/${rid}/resume`,
  timelineRun: (rid: string) => `/launcher/runs/${rid}/timeline`,
  dismissRun: (rid: string) => `/launcher/runs/${rid}/dismiss`,
  runSteering: (rid: string) => `/launcher/runs/${rid}/steering`,
  nudgeRun: (rid: string) => `/launcher/runs/${rid}/nudge`,
  releaseRun: (rid: string) => `/launcher/runs/${rid}/release`,
  stream: (rid: string, s: string, limit = 2000) => `/api/app/runs/${rid}/ledger?stream=${s}&limit=${limit}`,
  chain: (rid: string) => `/api/app/runs/${rid}/ledger?limit=1`,
  profiles: (rid: string) => `/api/app/runs/${rid}/kernel-profiles`,
}
