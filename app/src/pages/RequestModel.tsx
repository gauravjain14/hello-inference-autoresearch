import { useEffect, useRef, useState } from 'react'
import { Seg } from '../components/ui'
import { ago } from '../lib/format'
import { REPO_URL, REQUEST_API, REQUEST_HARDWARE, TURNSTILE_SITEKEY } from '../lib/public'

// Public site only. A visitor votes for a model + hardware config; the owner launches the
// most-requested one by hand every few hours. Votes go to site/request-worker, which stores
// them and nothing else: no request here can start a run or touch a GPU.

type Gpu = (typeof REQUEST_HARDWARE)[number]['gpu']
type Traffic = 'short' | 'agentic' | 'other'
type TopItem = { model: string; gpu: Gpu; count: number; traffic: Traffic; votes: number; last_at: string }
type Top = { updated_at: string; total_votes: number; items: TopItem[] }

const TRAFFIC: { value: Traffic; label: string; long: string }[] = [
  { value: 'short', label: 'Short prompts', long: 'Short prompts · 2K in → 256 out' },
  { value: 'agentic', label: 'Coding agents · long context', long: 'Multi-turn coding agents · up to 131K context' },
  { value: 'other', label: 'Something else', long: 'Other traffic (see note)' },
]
const MODEL_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9._-]{1,96}$/

declare global {
  interface Window {
    turnstile?: {
      render: (el: HTMLElement, opts: Record<string, unknown>) => string
      reset: (id?: string) => void
      remove: (id?: string) => void
    }
  }
}

let turnstileScript: Promise<void> | null = null
function loadTurnstile(): Promise<void> {
  if (window.turnstile) return Promise.resolve()
  if (!turnstileScript) {
    turnstileScript = new Promise((resolve, reject) => {
      const s = document.createElement('script')
      s.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'
      s.async = true
      s.onload = () => resolve()
      s.onerror = () => reject(new Error('bot check failed to load'))
      document.head.appendChild(s)
    })
  }
  return turnstileScript
}

function useTop(refreshKey: number) {
  const [top, setTop] = useState<Top | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    if (!REQUEST_API) return
    let live = true
    const load = () =>
      fetch(`${REQUEST_API}/v1/requests/top?limit=10`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
        .then((d) => live && (setTop(d), setErr(null)))
        .catch((e) => live && setErr(String(e.message || e)))
    load()
    const id = window.setInterval(load, 60000)
    return () => {
      live = false
      clearInterval(id)
    }
  }, [refreshKey])
  return { top, err }
}

export function RequestModel() {
  const [model, setModel] = useState('')
  const [gpu, setGpu] = useState<Gpu>('H200')
  const [count, setCount] = useState(1)
  const [traffic, setTraffic] = useState<Traffic>('short')
  const [note, setNote] = useState('')
  const [token, setToken] = useState('')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ tone: 'arc' | 'rose' | 'amber'; text: string } | null>(null)
  const [refresh, setRefresh] = useState(0)
  const widgetEl = useRef<HTMLDivElement>(null)
  const widgetId = useRef<string | undefined>(undefined)
  const { top, err: topErr } = useTop(refresh)
  const open = !!REQUEST_API && !!TURNSTILE_SITEKEY
  const hw = REQUEST_HARDWARE.find((h) => h.gpu === gpu)!

  useEffect(() => {
    if (!hw.counts.includes(count as never)) setCount(hw.counts[hw.counts.length - 1])
  }, [gpu])

  useEffect(() => {
    if (!open || !widgetEl.current) return
    let cancelled = false
    loadTurnstile()
      .then(() => {
        if (cancelled || !widgetEl.current || !window.turnstile) return
        widgetId.current = window.turnstile.render(widgetEl.current, {
          sitekey: TURNSTILE_SITEKEY,
          theme: document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
          callback: (t: string) => setToken(t),
          'expired-callback': () => setToken(''),
          'error-callback': () => setToken(''),
        })
      })
      .catch(() => setMsg({ tone: 'rose', text: 'The bot check could not load. Disable content blockers for this page and reload.' }))
    return () => {
      cancelled = true
      if (widgetId.current && window.turnstile) window.turnstile.remove(widgetId.current)
      widgetId.current = undefined
    }
  }, [open])

  const modelOk = MODEL_RE.test(model.trim())
  const canSubmit = open && modelOk && !!token && !busy

  async function submit() {
    if (!canSubmit) return
    setBusy(true)
    setMsg(null)
    try {
      const r = await fetch(`${REQUEST_API}/v1/requests`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: model.trim(), gpu, count, traffic, note: note.trim() || undefined, token }),
      })
      const d = await r.json().catch(() => ({}))
      if (!r.ok || !d.ok) {
        setMsg({ tone: r.status === 422 ? 'amber' : 'rose', text: d.error || `Something went wrong (HTTP ${r.status}). Please try again.` })
      } else if (d.duplicate) {
        setMsg({ tone: 'arc', text: `You already asked for this one. ${d.votes} ${d.votes === 1 ? 'vote' : 'votes'} so far.` })
      } else {
        const fit = d.fit?.weights_gb ? ` Weights are about ${Math.round(d.fit.weights_gb)} GB; ${count}× ${gpu} holds ${Math.round(d.fit.hbm_gb)} GB.` : ''
        setMsg({ tone: 'arc', text: `Thanks, your request is in. ${d.votes} ${d.votes === 1 ? 'vote' : 'votes'} for this setup so far.${fit}` })
        setRefresh((n) => n + 1)
      }
    } catch {
      setMsg({ tone: 'rose', text: 'Could not reach the request service. Please try again in a minute.' })
    } finally {
      setBusy(false)
      setToken('')
      if (widgetId.current && window.turnstile) window.turnstile.reset(widgetId.current)
    }
  }

  return (
    <main className="page fadein">
      <div style={{ maxWidth: 880 }}>
        <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Request a model</div>
        <h1 style={{ marginTop: 8 }}>Which model should Arc climb next?</h1>
        <p className="lede">
          Pick a model from Hugging Face, the hardware, and the kind of traffic it serves. Every few hours we start a climb for the
          most-requested setup, and you can watch it live under <a href="#/" style={{ color: 'var(--arc-ink)', fontWeight: 600 }}>Models</a>.
        </p>
      </div>

      <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 1.25fr) minmax(0, 1fr)', gap: 22, marginTop: 28, alignItems: 'start' }}>
        <section className="card" style={{ padding: 24 }}>
          {!open && (
            <div className="callout amber" style={{ marginBottom: 18 }}>
              Requests are not open yet. Check back soon.
            </div>
          )}

          <div className="label" style={{ marginBottom: 6 }}>Hugging Face model</div>
          <input
            className="field mono"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && submit()}
            placeholder="org/model, e.g. Qwen/Qwen3-32B"
            maxLength={200}
            spellCheck={false}
            autoComplete="off"
            disabled={!open}
          />
          {model.trim() && !modelOk && (
            <div className="faint" style={{ fontSize: 12.5, marginTop: 6 }}>Use the repo id as it appears on huggingface.co: org/model.</div>
          )}

          <div className="label" style={{ margin: '20px 0 6px' }}>GPU</div>
          <Seg
            value={gpu}
            onChange={(v) => setGpu(v as Gpu)}
            options={REQUEST_HARDWARE.map((h) => ({ value: h.gpu, label: `${h.gpu} · ${h.memGb} GB` }))}
          />

          <div className="label" style={{ margin: '16px 0 6px' }}>How many</div>
          <Seg value={count} onChange={(v) => setCount(Number(v))} options={hw.counts.map((c) => ({ value: c, label: `${c}×` }))} />
          <div className="faint" style={{ fontSize: 12.5, marginTop: 6 }}>
            Up to 8× H100, 8× H200 or 4× B300. The model's weights have to fit in {count}× {gpu} ({count * hw.memGb} GB) with room left for the KV cache.
          </div>

          <div className="label" style={{ margin: '20px 0 6px' }}>Traffic</div>
          <Seg value={traffic} onChange={(v) => setTraffic(v as Traffic)} options={TRAFFIC.map((t) => ({ value: t.value, label: t.label }))} />
          <div className="faint" style={{ fontSize: 12.5, marginTop: 6 }}>{TRAFFIC.find((t) => t.value === traffic)!.long}</div>

          <div className="label" style={{ margin: '20px 0 6px' }}>Note (optional)</div>
          <textarea
            className="field"
            value={note}
            onChange={(e) => setNote(e.target.value.slice(0, 280))}
            placeholder="Your prompt and output lengths, a latency target, anything we should know. Please no personal details."
            rows={3}
            style={{ resize: 'vertical', height: 'auto', paddingTop: 10, lineHeight: 1.45 }}
            disabled={!open}
          />
          <div className="faint tnum" style={{ fontSize: 12, marginTop: 4, textAlign: 'right' }}>{note.length}/280</div>

          <div ref={widgetEl} style={{ marginTop: 14, minHeight: open ? 65 : 0 }} />

          <div className="row wrap gap-12" style={{ marginTop: 14 }}>
            <button type="button" className="btn primary" disabled={!canSubmit} onClick={submit} style={{ height: 40, padding: '0 20px' }}>
              {busy ? 'Sending…' : 'Submit request'}
            </button>
            {open && !token && modelOk && <span className="faint" style={{ fontSize: 12.5 }}>Finish the bot check above to submit.</span>}
          </div>
          {msg && <div className={`callout ${msg.tone}`} style={{ marginTop: 14, padding: '10px 14px' }}>{msg.text}</div>}
        </section>

        <section className="card" style={{ padding: 24 }}>
          <div className="row between" style={{ alignItems: 'baseline' }}>
            <h3 style={{ margin: 0 }}>Most requested</h3>
            {top && <span className="faint" style={{ fontSize: 12 }}>{top.total_votes} {top.total_votes === 1 ? 'vote' : 'votes'} · updated {ago(Date.parse(top.updated_at), Date.now())}</span>}
          </div>
          <div className="stack" style={{ marginTop: 12 }}>
            {!REQUEST_API && <div className="faint" style={{ fontSize: 13 }}>The leaderboard appears when requests open.</div>}
            {REQUEST_API && !top && !topErr && <div className="faint" style={{ fontSize: 13 }}>Loading…</div>}
            {topErr && !top && <div className="faint" style={{ fontSize: 13 }}>The leaderboard is unavailable right now.</div>}
            {top && top.items.length === 0 && <div className="faint" style={{ fontSize: 13 }}>No requests yet. Be the first.</div>}
            {top?.items.map((it, i) => (
              <div key={`${it.model}|${it.gpu}|${it.count}|${it.traffic}`} className="row gap-12" style={{ padding: '10px 0', borderBottom: '1px solid var(--line)' }}>
                <span className="faint tnum" style={{ width: 18, fontSize: 13 }}>{i + 1}</span>
                <div className="stack" style={{ flex: 1, minWidth: 0 }}>
                  <span className="mono" style={{ fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={it.model}>{it.model}</span>
                  <span className="faint" style={{ fontSize: 12 }}>
                    {it.count}× {it.gpu} · {TRAFFIC.find((t) => t.value === it.traffic)?.label ?? it.traffic}
                  </span>
                </div>
                <span className="tnum" style={{ fontWeight: 620 }}>{it.votes}</span>
              </div>
            ))}
          </div>
          <p className="faint" style={{ fontSize: 12.5, marginTop: 14, lineHeight: 1.5 }}>
            Requests are votes, nothing starts automatically. We review the top of this list every few hours and launch one climb at a time
            on our own GPUs.
            {REPO_URL && <> Want to run Arc on your own GPUs? <a href={REPO_URL} style={{ color: 'var(--arc-ink)', fontWeight: 600 }}>Get the code</a>.</>}
          </p>
        </section>
      </div>
    </main>
  )
}
