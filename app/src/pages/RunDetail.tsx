import { useState } from 'react'
import { RunPill, Skeleton, StatusPill } from '../components/ui'
import { apiPost, reload, URLS, useApi, useNow } from '../lib/api'
import { ago, cleanRunSummary, num, when } from '../lib/format'
import { useTargets } from '../lib/useTarget'

export function RunDetailPage({ rid }: { rid: string }) {
  const { targets } = useTargets()
  const runQ = useApi<any>(URLS.run(rid), 5000)
  const gatesQ = useApi<any>(URLS.stream(rid, 'gate', 100), 10000)
  const agentsQ = useApi<any>(URLS.stream(rid, 'agents', 100), 10000)
  const decisionsQ = useApi<any>(URLS.stream(rid, 'decisions', 50), 15000)
  const steeringQ = useApi<any>(URLS.runSteering(rid), 10000)
  const now = useNow(5000)
  const [busy, setBusy] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [nudgeText, setNudgeText] = useState('')
  const [nudgeLane, setNudgeLane] = useState('all')
  const [nudgeBusy, setNudgeBusy] = useState(false)
  const [nudgeMsg, setNudgeMsg] = useState<string | null>(null)

  const justLaunched = location.hash.includes('just_launched=1')
  const matchedTarget = targets.find((t) => t.runId === rid)
  const run = runQ.data

  const doAction = async (kind: 'stop' | 'resume' | 'dismiss') => {
    setBusy(kind)
    setMsg(null)
    try {
      const url = kind === 'stop' ? URLS.stopRun(rid) : kind === 'resume' ? URLS.resumeRun(rid) : URLS.dismissRun(rid)
      await apiPost(url, {})
      await Promise.all([reload(URLS.runs), reload(URLS.run(rid))])
      if (kind === 'dismiss') {
        window.location.hash = '#/'
        return
      }
      setMsg(kind === 'resume' ? 'Climb resumed — orchestrator is active.' : 'Stop requested — orchestrator halting cleanly.')
    } catch (err: any) {
      setMsg(`Action failed: ${err?.message}`)
    } finally {
      setBusy(null)
    }
  }

  const sendNudge = async (overrideText?: string) => {
    const text = (overrideText ?? nudgeText).trim()
    if (!text) return
    setNudgeBusy(true)
    setNudgeMsg(null)
    try {
      const res = await apiPost<any>(URLS.nudgeRun(rid), {
        text,
        lane: nudgeLane === 'all' ? null : nudgeLane,
        why: 'Live operator steering from Arc Mission Control',
      })
      setNudgeText('')
      await Promise.all([reload(URLS.runSteering(rid)), reload(URLS.run(rid))])
      setNudgeMsg(res?.note ?? 'Steering nudge queued and cryptographically signed in ledger.')
    } catch (err: any) {
      setNudgeMsg(`Steering failed: ${err?.message ?? 'unknown error'}`)
    } finally {
      setNudgeBusy(false)
    }
  }

  if (runQ.loading && !run) {
    return <main className="page"><Skeleton h={320} /></main>
  }
  if (!run) {
    return (
      <main className="page">
        <div className="crumbs"><a href="#/">Models</a><span>/</span><span>{rid}</span></div>
        <div className="callout rose">Run <span className="mono">{rid}</span> was not found on the launcher API (:8465).</div>
      </main>
    )
  }

  const phases: any[] = run.phases ?? []
  const spec = run.spec ?? {}
  const feas = run.feasibility
  const isRunning = run.status === 'running'
  const isRefused = run.status === 'refused' || phases.some((p) => p.state === 'refused')
  const spentUsd = Number(run.spend?.total_usd ?? 0)
  const budgetUsd = Number(run.budget_usd ?? spec.budget_usd ?? 0)
  const spendPct = budgetUsd > 0 ? Math.min(100, (spentUsd / budgetUsd) * 100) : 0
  const gateRecs = (gatesQ.data?.records ?? []).map((r: any) => r.rec).filter((r: any) => r?.kind === 'gate_verdict').reverse()
  const allAgentRecs = (agentsQ.data?.records ?? []).map((r: any) => r.rec)
  const agentRecs = [...allAgentRecs].reverse()
  const finishedAgents = new Set<string>(
    allAgentRecs.filter((a: any) => a?.kind === 'agent_done').map((a: any) => String(a.agent ?? '')),
  )
  const nonReviewStarts = allAgentRecs.filter((a: any) => a?.kind === 'agent_start' && a?.lane !== 'review')
  const latestWave = nonReviewStarts[nonReviewStarts.length - 1]
  const latestWaveBase = latestWave?.base_commit
  const latestWaveTime = latestWave?.t ? Date.parse(latestWave.t) : 0
  const activeLanes = isRunning
    ? nonReviewStarts
        .filter((a: any) => {
          if (finishedAgents.has(String(a.agent ?? ''))) return false
          if (latestWaveBase && a.base_commit && a.base_commit !== latestWaveBase) return false
          const at = a.t ? Date.parse(a.t) : 0
          if (latestWaveTime && at && latestWaveTime - at > 3600_000) return false
          return true
        })
        .slice(-6)
    : []
  const decisionRecs = (decisionsQ.data?.records ?? []).map((r: any) => r.rec).reverse()
  const appliedNudges: any[] = steeringQ.data?.nudges ?? []
  const pendingSteer: any[] = steeringQ.data?.pending ?? []
  const loopRunning = phases.some((p) => p.name === 'loop' && p.state === 'running')
  const displayPhases = phases.map((p) => {
    if (loopRunning && (p.name === 'release' || p.name === 'report') && p.state === 'done') {
      return { ...p, state: 'pending', summary: p.name === 'release' ? 'Runs when loop finishes or new build is promoted' : 'Generated automatically when climb concludes' }
    }
    return p
  })
  const liveHeadline = cleanRunSummary(run)

  return (
    <main className="page fadein">
      <div className="crumbs">
        <a href="#/">Models</a>
        <span>/</span>
        <span className="mono" style={{ color: 'var(--ink-2)' }}>{rid}</span>
      </div>

      {justLaunched && (
        <div className="callout arc" style={{ marginBottom: 20 }}>
          <div>
            <b>Autonomous climb launched and verified.</b> Arc is executing preflight, reference bar, starting engine, and optimization rounds live below. This run is also pinned on your <a href="#/" style={{ textDecoration: 'underline', fontWeight: 600 }}>Models</a> dashboard.
          </div>
        </div>
      )}

      <div className="row between wrap" style={{ gap: 20, alignItems: 'flex-start' }}>
        <div style={{ flex: 1, minWidth: 320 }}>
          <div className="row gap-8 wrap" style={{ marginBottom: 12 }}>
            <RunPill run={run} />
            <span className="pill outline">{run.hardware?.count ?? spec.hardware?.count}× {run.hardware?.gpu ?? spec.hardware?.gpu}</span>
            <span className="pill outline">
              {spec.workload?.kind === 'agentx'
                ? `AgentX · ${spec.workload?.max_context ? `${Math.round(spec.workload.max_context / 1024)}K` : '131K'} ctx`
                : `Fixed · ${spec.workload?.isl ?? '?'}→${spec.workload?.osl ?? '?'}`}
            </span>
            {run.round > 0 && <span className="pill arc">Round {run.round}</span>}
          </div>
          <h1>{run.model}</h1>
          <div className="mono faint" style={{ fontSize: 12.5, marginTop: 6 }}>{rid}</div>
          {liveHeadline && (
            <p className="lede" style={{ marginTop: 12, fontSize: 15.5 }}>{liveHeadline}</p>
          )}
          <div className="row wrap gap-8" style={{ marginTop: 16 }}>
            {matchedTarget && (
              <a href={`#/m/${encodeURIComponent(matchedTarget.key)}`} className="btn primary">
                Open full profiler &amp; discovery trace →
              </a>
            )}
            {!isRefused && (
              <button type="button" className="btn" disabled={!!busy} onClick={() => doAction(isRunning ? 'stop' : 'resume')}>
                {busy === 'stop' || busy === 'resume' ? 'Working…' : isRunning ? 'Pause climb' : 'Resume climb'}
              </button>
            )}
            {!isRunning && !matchedTarget && (
              <button type="button" className="btn ghost" disabled={!!busy} onClick={() => doAction('dismiss')} style={{ color: 'var(--rose-ink)' }}>
                {busy === 'dismiss' ? 'Dismissing…' : 'Dismiss from Models'}
              </button>
            )}
            <a href="#/optimize" className="btn ghost">New climb</a>
          </div>
          {msg && <div className="callout arc" style={{ marginTop: 12, padding: '10px 14px' }}>{msg}</div>}
        </div>

        <div className="card inset" style={{ minWidth: 260, padding: 18 }}>
          <div className="label">GPU Spend vs Budget</div>
          <div className="row between" style={{ marginTop: 6, alignItems: 'baseline' }}>
            <span className="tnum" style={{ fontSize: 24, fontWeight: 620 }}>${num(spentUsd, 2)}</span>
            <span className="faint tnum" style={{ fontSize: 13 }}>of ${num(budgetUsd, 0)}</span>
          </div>
          <div className="bar-track" style={{ marginTop: 8 }}>
            <div className="bar-fill" style={{ width: `${spendPct}%`, background: spendPct > 85 ? 'var(--amber)' : 'var(--arc)' }} />
          </div>
          <div className="faint" style={{ fontSize: 12, marginTop: 10 }}>
            {num(run.gpus?.gpu_hours ?? 0, 2)} GPU-h · {run.gpus?.active ?? 0} GPUs active · created {ago((run.created ?? 0) * 1000, now)}
          </div>
        </div>
      </div>

      {/* Refusal Diagnosis Banner */}
      {isRefused && (
        <div className="callout rose" style={{ marginTop: 22 }}>
          <div>
            <b style={{ color: 'var(--rose-ink)' }}>Run refused during preflight / feasibility:</b>{' '}
            {phases.find((p) => p.state === 'refused')?.summary ?? run.headline}
            <div style={{ marginTop: 8 }}>
              <a href="#/optimize" className="btn" style={{ height: 30, fontSize: 12.5 }}>Re-configure on Optimize Studio →</a>
            </div>
          </div>
        </div>
      )}

      {/* 6-Stage Pipeline Stepper */}
      <div className="card" style={{ marginTop: 24 }}>
        <div className="row between wrap" style={{ marginBottom: 14 }}>
          <div>
            <div className="eyebrow">Pipeline progress</div>
            <h2 style={{ fontSize: 20, marginTop: 4 }}>Autonomous compiler stages</h2>
          </div>
          <span className="faint" style={{ fontSize: 12.5 }}>Auto-refreshing every 5 s</span>
        </div>
        <div className="stepper">
          {displayPhases.map((p, idx) => (
            <div key={p.name} className={`step-node ${p.state}`}>
              <div className="row between">
                <span className="mono faint" style={{ fontSize: 11 }}>{String(idx + 1).padStart(2, '0')}</span>
                <span className={`pill ${p.state === 'done' ? 'arc' : p.state === 'running' ? 'amber' : p.state === 'refused' || p.state === 'failed' ? 'rose' : ''}`} style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>
                  {p.state}
                </span>
              </div>
              <div style={{ fontWeight: 620, fontSize: 14, marginTop: 6, textTransform: 'capitalize' }}>{p.name}</div>
              {p.summary && (
                <div className="muted" style={{ fontSize: 12, marginTop: 4, lineHeight: 1.4, display: '-webkit-box', WebkitLineClamp: 3, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                  {p.summary}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Hardware Fit Snapshot */}
      {feas && (
        <div className="card" style={{ marginTop: 18 }}>
          <div className="eyebrow">Hardware fit &amp; memory telemetry</div>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 14, marginTop: 12 }}>
            <div><div className="label">Architecture</div><div style={{ fontWeight: 600, marginTop: 2 }}>{feas.model_type ?? '—'}</div></div>
            <div><div className="label">Weights / GPU</div><div className="tnum" style={{ fontWeight: 600, marginTop: 2 }}>{feas.per_gpu_weights_gb ?? feas.weights_gb ?? '—'} GB</div></div>
            <div><div className="label">KV Headroom / GPU</div><div className="tnum" style={{ fontWeight: 600, marginTop: 2 }}>{feas.kv_gb_per_gpu ?? '—'} GB</div></div>
            <div><div className="label">KV Capacity</div><div className="tnum" style={{ fontWeight: 600, marginTop: 2 }}>{feas.max_tokens_kv ? `${(feas.max_tokens_kv / 1e6).toFixed(2)}M tok` : '—'}</div></div>
            <div><div className="label">Max Context</div><div className="tnum" style={{ fontWeight: 600, marginTop: 2 }}>{feas.max_context ? num(feas.max_context) : '—'}</div></div>
          </div>
          {feas.verdict && <div className="note" style={{ marginTop: 10 }}>{feas.verdict}</div>}
        </div>
      )}

      {/* Live Active Lanes Strip (shows exact agents & levers executing right now) */}
      {activeLanes.length > 0 && (
        <div className="card" style={{ marginTop: 18 }}>
          <div className="row between wrap" style={{ gap: 10, marginBottom: 12 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Executing right now</div>
              <h3 style={{ marginTop: 4 }}>{activeLanes.length} parallel autonomous {activeLanes.length === 1 ? 'lane' : 'lanes'} active</h3>
            </div>
            <span className="pill arc"><span className="dot pulse" /> Round {run.round || 1}</span>
          </div>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
            {activeLanes.map((a: any) => (
              <div key={a.agent} className="card inset" style={{ padding: '12px 14px' }}>
                <div className="row between wrap" style={{ gap: 6 }}>
                  <span className="row gap-6">
                    <span className="dot pulse" />
                    <b className="mono" style={{ fontSize: 12.5 }}>{a.agent}</b>
                  </span>
                  <span className="chip" style={{ fontSize: 11, padding: '2px 7px' }}>{a.lane}</span>
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--ink-2)', marginTop: 6, lineHeight: 1.45 }}>
                  {a.lever || 'Optimizing target phase'}
                </div>
                <div className="faint mono" style={{ fontSize: 11, marginTop: 6 }}>
                  base {String(a.base_commit ?? '').slice(0, 8)} · started {a.t ? when(Date.parse(a.t)) : ''}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Live Operator Steering Nudge */}
      {!isRefused && (
        <div className="card" style={{ marginTop: 18 }}>
          <div className="row between wrap" style={{ gap: 10 }}>
            <div>
              <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Live steering</div>
              <h3 style={{ marginTop: 4 }}>Guide autonomous agents without restarting</h3>
              <p className="muted" style={{ margin: '3px 0 0', fontSize: 13 }}>
                Signed direction delivered to active lanes at their next checkpoint — never relaxes accuracy, fidelity, or review gates.
              </p>
            </div>
            <span className={`pill ${isRunning ? 'arc' : 'outline'}`}>
              {isRunning ? 'Live delivery' : 'Queued for resume'}
            </span>
          </div>

          <div className="row wrap gap-6" style={{ marginTop: 14 }}>
            {[
              'Prioritize c=16 peak throughput per GPU',
              'Focus on p90 TTFT and prefill chunk latency',
              'Improve speculative decoding acceptance length at c=8..16',
              'Avoid risky KV slab layout rewrites; focus on kernel fusion',
            ].map((preset) => (
              <button
                key={preset}
                type="button"
                className="chip clickable"
                style={{ cursor: 'pointer', fontSize: 12, padding: '5px 11px', border: '1px solid var(--line-2)', background: 'var(--sunk)', color: 'var(--ink-2)' }}
                onClick={() => setNudgeText(preset)}
              >
                + {preset}
              </button>
            ))}
          </div>

          <div className="row wrap gap-10" style={{ marginTop: 12 }}>
            <select
              className="field"
              value={nudgeLane}
              onChange={(e) => setNudgeLane(e.target.value)}
              style={{ width: 170, flex: 'none' }}
              aria-label="Steering target lane"
            >
              <option value="all">All active lanes</option>
              <option value="kernels">kernels lane</option>
              <option value="specdec">specdec lane</option>
              <option value="sched">sched lane</option>
              <option value="runtime">runtime lane</option>
              <option value="step">step lane</option>
            </select>
            <input
              className="field"
              type="text"
              value={nudgeText}
              onChange={(e) => setNudgeText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && nudgeText.trim() && !nudgeBusy) sendNudge()
              }}
              placeholder="e.g., Focus next round on reducing c=16 decode step latency below 8 ms…"
              style={{ flex: 1, minWidth: 260 }}
            />
            <button
              type="button"
              className="btn primary"
              disabled={nudgeBusy || !nudgeText.trim()}
              onClick={() => sendNudge()}
            >
              {nudgeBusy ? 'Signing…' : 'Send steering nudge'}
            </button>
          </div>

          {nudgeMsg && <div className="callout arc" style={{ marginTop: 12, padding: '10px 14px', fontSize: 13 }}>{nudgeMsg}</div>}

          {(pendingSteer.length > 0 || appliedNudges.length > 0) && (
            <div className="stack gap-6" style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid var(--line)' }}>
              {pendingSteer.slice(-3).reverse().map((p: any, i: number) => (
                <div key={`p-${i}`} className="row between wrap" style={{ fontSize: 12.5, gap: 8 }}>
                  <div className="row gap-8">
                    <span className="pill amber" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>Queued</span>
                    <span>{p.text ?? p.summary}</span>
                  </div>
                  <span className="faint mono" style={{ fontSize: 11 }}>{p.by ?? 'owner'}</span>
                </div>
              ))}
              {appliedNudges.slice(-5).reverse().map((n: any) => (
                <div key={n.id} className="row between wrap" style={{ fontSize: 12.5, gap: 8 }}>
                  <div className="row gap-8">
                    <span className="pill arc" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>{n.id}</span>
                    <span>{n.text}</span>
                  </div>
                  <span className="faint mono" style={{ fontSize: 11 }}>{n.target ? Object.entries(n.target).map(([k, v]) => `${k}:${v}`).join(' ') : 'whole run'}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Live Gate Verdicts & Agent Activity */}
      <div className="grid opt-grid" style={{ gridTemplateColumns: '1.15fr 1fr', gap: 18, marginTop: 18, alignItems: 'start' }}>
        <div className="card">
          <h3>Gate verdicts ({gateRecs.length})</h3>
          <p className="muted" style={{ fontSize: 13, margin: '4px 0 12px' }}>Verified H200 measurements &amp; merges for this climb.</p>
          {gateRecs.length === 0 ? (
            <div className="empty">No gate verdicts yet — waiting for baseline and first candidate trials.</div>
          ) : (
            <div className="stack gap-10">
              {gateRecs.slice(0, 12).map((g: any) => (
                <div key={g.request} style={{ paddingBottom: 10, borderBottom: '1px solid var(--line)' }}>
                  <div className="row between wrap" style={{ gap: 8 }}>
                    <div className="row gap-8">
                      <StatusPill status={g.verdict === 'confirmed' ? 'kept' : g.verdict === 'rejected' ? 'rejected' : g.verdict === 'neutral' ? 'neutral' : 'failed'} small />
                      <span className="mono" style={{ fontSize: 12, fontWeight: 600 }}>{g.request}</span>
                    </div>
                    <span className="faint" style={{ fontSize: 11.5 }}>{g.t ? when(Date.parse(g.t)) : ''}</span>
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 540, marginTop: 4 }}>{g.lever}</div>
                  <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>{g.reason}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>Live agent &amp; decision log</h3>
          <p className="muted" style={{ fontSize: 13, margin: '4px 0 12px' }}>Latest autonomous lane actions and orchestrator decisions.</p>
          {agentRecs.length === 0 && decisionRecs.length === 0 ? (
            <div className="empty">No agent sessions spawned yet.</div>
          ) : (
            <div className="stack gap-8">
              {decisionRecs.slice(0, 5).map((d: any, i: number) => (
                <div key={`dec-${i}`} className="card inset" style={{ padding: '10px 12px', fontSize: 12.5 }}>
                  <div className="faint" style={{ fontSize: 11 }}>{d.t ? when(Date.parse(d.t)) : ''} · decision</div>
                  <div style={{ marginTop: 3 }}>{d.summary}</div>
                </div>
              ))}
              {agentRecs.slice(0, 8).map((a: any, i: number) => (
                <div key={`ag-${i}`} className="row between" style={{ fontSize: 12.5, padding: '6px 0', borderBottom: '1px solid var(--line)' }}>
                  <div>
                    <span className="mono" style={{ fontWeight: 600 }}>{a.agent}</span>
                    <span className="muted"> · {a.kind?.replace('agent_', '')}</span>
                    {a.subtype && <span className="faint"> ({a.subtype})</span>}
                  </div>
                  <span className="faint">{a.t ? when(Date.parse(a.t)) : ''}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </main>
  )
}
