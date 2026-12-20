import { useState } from 'react'
import { Drawer, RunPill, Skeleton, StatusPill } from '../components/ui'
import { AgentTreeBlock } from '../components/AgentTree'
import { apiPost, reload, URLS, useApi, useNow } from '../lib/api'
import { PUBLIC } from '../lib/public'
import { ago, cleanGateReason, cleanRunSummary, isHostRefusal, num, when } from '../lib/format'
import { ctxLabel } from '../lib/model'
import { laneName } from '../lib/vocab'
import { useTargets } from '../lib/useTarget'

export function RunDetailPage({ rid }: { rid: string }) {
  const { targets } = useTargets()
  const runQ = useApi<any>(URLS.run(rid), 5000)
  const gatesQ = useApi<any>(URLS.stream(rid, 'gate', 250), 10000)
  const agentsQ = useApi<any>(URLS.stream(rid, 'agents', 250), 10000)
  const decisionsQ = useApi<any>(URLS.stream(rid, 'decisions', 60), 15000)
  const steeringQ = useApi<any>(URLS.runSteering(rid), 10000)
  const now = useNow(5000)
  const [busy, setBusy] = useState<string | null>(null)
  const [confirmStop, setConfirmStop] = useState(false)
  const [msg, setMsg] = useState<{ tone: 'arc' | 'rose'; text: string } | null>(null)
  const [nudgeText, setNudgeText] = useState('')
  const [nudgeLane, setNudgeLane] = useState('all')
  const [nudgeRedirect, setNudgeRedirect] = useState(false)
  const [nudgeBusy, setNudgeBusy] = useState(false)
  const [nudgeMsg, setNudgeMsg] = useState<{ tone: 'arc' | 'rose'; text: string } | null>(null)
  const [selectedGate, setSelectedGate] = useState<any | null>(null)

  const justLaunched = location.hash.includes('just_launched=1')
  const matchedTarget = targets.find((t) => t.runId === rid)
  const run = runQ.data

  const doAction = async (kind: 'hold' | 'release' | 'stop' | 'resume' | 'extend' | 'dismiss') => {
    setBusy(kind)
    setMsg(null)
    setConfirmStop(false)
    try {
      if (kind === 'hold') {
        await apiPost(URLS.holdRun(rid), { why: 'Operator requested graceful hold from Mission Control', by: 'operator' })
        await Promise.all([reload(URLS.runs), reload(URLS.run(rid))])
        setMsg({ tone: 'arc', text: 'Hold set — active H200 jobs will finish cleanly, and no new GPU jobs will start until you release.' })
      } else if (kind === 'release') {
        await apiPost(URLS.releaseRun(rid), { why: 'Operator released hold from Mission Control', by: 'operator' })
        await Promise.all([reload(URLS.runs), reload(URLS.run(rid))])
        setMsg({ tone: 'arc', text: 'Hold released — orchestrator can lease H200 GPUs again.' })
      } else if (kind === 'extend') {
        await apiPost(URLS.timelineRun(rid), { hours: 6, why: 'Operator extended timeline +6h from Mission Control', by: 'operator' })
        await apiPost(URLS.resumeRun(rid), {})
        await Promise.all([reload(URLS.runs), reload(URLS.run(rid))])
        setMsg({ tone: 'arc', text: 'Timeline extended +6 hours and climb resumed.' })
      } else {
        const url = kind === 'stop' ? URLS.stopRun(rid) : kind === 'resume' ? URLS.resumeRun(rid) : URLS.dismissRun(rid)
        await apiPost(url, {})
        await Promise.all([reload(URLS.runs), reload(URLS.run(rid))])
        if (kind === 'dismiss') {
          window.location.hash = '#/'
          return
        }
        setMsg({ tone: 'arc', text: kind === 'resume' ? 'Climb resumed — orchestrator is active.' : 'Stop requested — orchestrator terminating active run.' })
      }
    } catch (err: any) {
      setMsg({ tone: 'rose', text: `Action failed: ${err?.message ?? 'unknown error'}` })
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
        redirect: nudgeRedirect,
        why: 'Live operator steering from Arc Mission Control',
      })
      setNudgeText('')
      setNudgeRedirect(false)
      await Promise.all([reload(URLS.runSteering(rid)), reload(URLS.run(rid))])
      setNudgeMsg({ tone: 'arc', text: res?.note ?? 'Steering nudge recorded and signed in the run ledger.' })
    } catch (err: any) {
      setNudgeMsg({ tone: 'rose', text: `Steering failed: ${err?.message ?? 'unknown error'}` })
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
        <div className="callout rose">Run <span className="mono">{rid}</span> {PUBLIC ? 'is not part of the public record.' : 'was not found on the local orchestrator.'}</div>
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
  // Ledger API returns records NEWEST FIRST — do NOT reverse!
  const allGateRecs = (gatesQ.data?.records ?? []).map((r: any) => r.rec).filter(Boolean)
  const gateRecs = allGateRecs.filter((r: any) => r?.kind === 'gate_verdict')
  const judgedReqs = new Set<string>(gateRecs.map((g: any) => String(g.request ?? '')))
  const gateReqMap = new Map<string, any>()
  for (const r of allGateRecs) {
    if (r?.kind === 'gate_requested' && r?.request && !gateReqMap.has(r.request)) gateReqMap.set(r.request, r)
  }
  const activeGates = isRunning
    ? allGateRecs
        .filter((r: any) => r?.kind === 'gate_started' && r?.request && !judgedReqs.has(String(r.request)))
        .map((r: any) => ({ ...gateReqMap.get(r.request), ...r }))
    : []
  const activeGateByAgent = new Map<string, any>()
  for (const g of activeGates) {
    if (g.agent) activeGateByAgent.set(String(g.agent), g)
  }

  const agentRecs = (agentsQ.data?.records ?? []).map((r: any) => r.rec).filter(Boolean)
  const finishedAgents = new Set<string>(
    agentRecs.filter((a: any) => a?.kind === 'agent_done').map((a: any) => String(a.agent ?? '')),
  )
  const nonReviewStarts = agentRecs.filter((a: any) => a?.kind === 'agent_start' && a?.lane !== 'review')
  const latestWave = nonReviewStarts[0]
  const latestWaveRound = latestWave?.round
  const latestWaveTime = latestWave?.t ? Date.parse(latestWave.t) : 0
  const activeLanes = isRunning
    ? nonReviewStarts
        .filter((a: any) => {
          if (finishedAgents.has(String(a.agent ?? ''))) return false
          if (latestWaveRound !== undefined && a.round !== undefined && a.round !== latestWaveRound) return false
          const at = a.t ? Date.parse(a.t) : 0
          if (latestWaveTime && at && Math.abs(latestWaveTime - at) > 3600_000) return false
          return true
        })
        .slice(0, 6)
    : []
  const decisionRecs = (decisionsQ.data?.records ?? [])
    .map((r: any) => r.rec)
    .filter((d: any) => {
      const s = String(d?.summary ?? '')
      if (!s) return false
      if (/added 0 strategic lever/i.test(s)) return false
      if (/^Capabilities for .*: the registry turns on none/i.test(s)) return false
      if (/architect_plateau_rounds/i.test(s)) return false
      return true
    })
    .map((d: any) => ({
      ...d,
      summary: String(d.summary)
        .replace(/^Chief Architect \([^)]+\) diagnosed triggers \[[^\]]+\];\s*research=\d+,\s*/i, 'Architect diagnosis: ')
        .replace(/into\s+state\/playbooks\.json/gi, 'into reusable playbook library')
        .replace(/\(plateau_rounds=\d+\)/gi, ''),
    }))
  const appliedNudges: any[] = steeringQ.data?.nudges ?? []
  const pendingSteer: any[] = steeringQ.data?.pending ?? []
  const refusedSteer: any[] = steeringQ.data?.refused ?? []
  const isHeld = Boolean(run.held || run.gpus?.held)
  const hitTimeline = !isRunning && /timeline/i.test(String(run.headline ?? ''))
  const loopRunning = phases.some((p) => p.name === 'loop' && p.state === 'running')
  const displayPhases = phases.map((p) => {
    if (loopRunning && (p.name === 'release' || p.name === 'report')) {
      return { ...p, state: 'pending', summary: p.name === 'release' ? 'Runs when loop finishes or new build is promoted' : 'Generated automatically when climb concludes' }
    }
    if (typeof p.summary === 'string' && p.summary) {
      const cleaned = p.summary
        .replace(/^resin job running\s*\(([^)]+)\)/i, 'Evaluating H200 gate ($1)')
        .replace(/\bresin\b/gi, 'Arc engine')
      return { ...p, summary: cleaned }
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

      <div className="row between wrap hero-split" style={{ gap: 20, alignItems: 'flex-start' }}>
        <div style={{ flex: 1, minWidth: 320 }}>
          <div className="row gap-8 wrap" style={{ marginBottom: 12 }}>
            {matchedTarget?.releaseStatus === 'improving' && <span className="pill amber">Ongoing</span>}
            <RunPill run={run} />
            <span className="pill outline">{run.hardware?.count ?? spec.hardware?.count}× {run.hardware?.gpu ?? spec.hardware?.gpu}</span>
            <span className="pill outline">
              {spec.workload?.kind === 'agentx'
                ? `AgentX · ${ctxLabel(spec.workload?.max_context ?? feas?.max_context ?? matchedTarget?.context ?? 131072)} ctx`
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
            {!PUBLIC && !isRefused && isRunning && (
              <>
                <button
                  type="button"
                  className="btn"
                  disabled={!!busy}
                  onClick={() => doAction(isHeld ? 'release' : 'hold')}
                  title="Finishes active H200 jobs cleanly without launching new ones"
                >
                  {busy === 'hold' || busy === 'release' ? 'Working…' : isHeld ? 'Release GPU hold' : 'Hold after current job'}
                </button>
                {!confirmStop ? (
                  <button
                    type="button"
                    className="btn ghost"
                    disabled={!!busy}
                    onClick={() => setConfirmStop(true)}
                    style={{ color: 'var(--rose-ink)' }}
                  >
                    Stop run
                  </button>
                ) : (
                  <span className="row gap-6">
                    <button
                      type="button"
                      className="btn"
                      disabled={!!busy}
                      onClick={() => doAction('stop')}
                      style={{ borderColor: 'var(--rose)', color: 'var(--rose-ink)', background: 'var(--rose-soft)' }}
                    >
                      {busy === 'stop' ? 'Stopping…' : 'Confirm stop (kills active GPU jobs)'}
                    </button>
                    <button type="button" className="btn ghost" onClick={() => setConfirmStop(false)}>Cancel</button>
                  </span>
                )}
              </>
            )}
            {!PUBLIC && !isRefused && !isRunning && (
              <>
                {hitTimeline && (
                  <button type="button" className="btn primary" disabled={!!busy} onClick={() => doAction('extend')}>
                    {busy === 'extend' ? 'Extending…' : 'Extend +6h & resume'}
                  </button>
                )}
                <button type="button" className="btn" disabled={!!busy} onClick={() => doAction('resume')}>
                  {busy === 'resume' ? 'Resuming…' : 'Resume climb'}
                </button>
              </>
            )}
            {!PUBLIC && !isRunning && !matchedTarget && (
              <button type="button" className="btn ghost" disabled={!!busy} onClick={() => doAction('dismiss')} style={{ color: 'var(--rose-ink)' }}>
                {busy === 'dismiss' ? 'Dismissing…' : 'Dismiss from Models'}
              </button>
            )}
            {!PUBLIC && <a href="#/optimize" className="btn ghost">New climb</a>}
          </div>
          {msg && <div className={`callout ${msg.tone}`} style={{ marginTop: 12, padding: '10px 14px' }}>{msg.text}</div>}
        </div>

        <div className="card inset hero-meta" style={{ minWidth: 260, padding: 18 }}>
          <div className="label">GPU Spend vs Budget</div>
          <div className="row between" style={{ marginTop: 6, alignItems: 'baseline' }}>
            <span className="tnum" style={{ fontSize: 24, fontWeight: 620 }}>${num(spentUsd, 2)}</span>
            <span className="faint tnum" style={{ fontSize: 13 }}>of ${num(budgetUsd, 0)}</span>
          </div>
          <div className="bar-track" style={{ marginTop: 8 }}>
            <div className="bar-fill" style={{ width: `${spendPct}%`, background: spendPct > 85 ? 'var(--amber)' : 'var(--arc)' }} />
          </div>
          <div className="faint" style={{ fontSize: 12, marginTop: 10 }}>
            {(() => {
              const startedTs = (run.created && run.created > 1_000_000_000)
                ? run.created
                : (phases.find((p) => p?.started > 1_000_000_000)?.started ?? 0)
              return `${num(run.gpus?.gpu_hours ?? 0, 2)} GPU-h · ${run.gpus?.active ?? 0} GPUs active${startedTs > 0 ? ` · started ${ago(startedTs * 1000, now)}` : ''}`
            })()}
          </div>
        </div>
      </div>

      {/* Refusal Diagnosis Banner */}
      {isRefused && (
        <div className="callout rose" style={{ marginTop: 22 }}>
          <div>
            <b style={{ color: 'var(--rose-ink)' }}>Run refused during preflight / feasibility:</b>{' '}
            {phases.find((p) => p.state === 'refused')?.summary ?? run.headline}
            {!PUBLIC && (
              <div style={{ marginTop: 8 }}>
                <a href="#/optimize" className="btn" style={{ height: 30, fontSize: 12.5 }}>Re-configure on Optimize Studio →</a>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Live Orchestrator -> Subagents Communication Tree */}
      <div style={{ marginTop: 24 }}>
        <AgentTreeBlock runId={rid} embedded />
      </div>

      {/* 6-Stage Pipeline Stepper */}
      <div className="card" style={{ marginTop: 24 }}>
        <div className="row between wrap" style={{ marginBottom: 14 }}>
          <div>
            <div className="eyebrow">Pipeline progress</div>
            <h2 style={{ fontSize: 20, marginTop: 4 }}>Autonomous compiler stages</h2>
          </div>
          <span className="faint" style={{ fontSize: 12.5 }}>{PUBLIC ? 'Refreshes every few minutes' : 'Auto-refreshing every 5 s'}</span>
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
            {activeLanes.map((a: any) => {
              const liveGate = activeGateByAgent.get(String(a.agent ?? ''))
              return (
                <div key={a.agent} className="card inset" style={{ padding: '12px 14px', borderColor: liveGate ? 'var(--arc)' : undefined }}>
                  <div className="row between wrap" style={{ gap: 6 }}>
                    <span className="row gap-6">
                      <span className="dot pulse" />
                      <b style={{ fontSize: 13 }}>{laneName(a.lane)}</b>
                    </span>
                    <div className="row gap-6">
                      {liveGate && (
                        <span className="pill arc" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>
                          H200 gate live
                        </span>
                      )}
                      <span className="chip mono" style={{ fontSize: 10.5, padding: '2px 7px' }}>{a.agent}</span>
                    </div>
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--ink-2)', marginTop: 6, lineHeight: 1.45 }}>
                    {a.lever || 'Optimizing target phase'}
                  </div>
                  <div className="faint mono" style={{ fontSize: 11, marginTop: 6 }}>
                    {liveGate
                      ? `${liveGate.request} · started ${liveGate.t ? ago(Date.parse(liveGate.t), now) : ''}`
                      : `base ${String(a.base_commit ?? '').slice(0, 8)} · started ${a.t ? ago(Date.parse(a.t), now) : ''}`}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Live Operator Steering Nudge (operator-only: hidden on the public site) */}
      {!isRefused && !PUBLIC && (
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
              <option value="kernels">{laneName('kernels')}</option>
              <option value="specdec">{laneName('specdec')}</option>
              <option value="sched">{laneName('sched')}</option>
              <option value="runtime">{laneName('runtime')}</option>
              <option value="step">{laneName('step')}</option>
              <option value="arith">{laneName('arith')}</option>
              <option value="quant">{laneName('quant')}</option>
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

          <label className="row gap-8" style={{ cursor: 'pointer', fontSize: 12.5, color: 'var(--ink-2)', marginTop: 10 }}>
            <input
              type="checkbox"
              checked={nudgeRedirect}
              onChange={(e) => setNudgeRedirect(e.target.checked)}
              style={{ accentColor: 'var(--arc)', width: 14, height: 14 }}
            />
            <span>Force re-plan on next round boundary (re-rank open levers around this direction)</span>
          </label>

          {nudgeMsg && <div className={`callout ${nudgeMsg.tone}`} style={{ marginTop: 12, padding: '10px 14px', fontSize: 13 }}>{nudgeMsg.text}</div>}

          {refusedSteer.length > 0 && (
            <div className="callout rose" style={{ marginTop: 12, padding: '10px 14px', fontSize: 12.5 }}>
              <div>
                <b style={{ color: 'var(--rose-ink)' }}>Steering guardrail notice:</b>{' '}
                {refusedSteer[refusedSteer.length - 1]?.reason ?? refusedSteer[refusedSteer.length - 1]?.summary}
              </div>
            </div>
          )}

          {(pendingSteer.length > 0 || appliedNudges.length > 0) && (
            <div className="stack gap-6" style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid var(--line)' }}>
              {pendingSteer.slice(-3).reverse().map((p: any, i: number) => (
                <div key={`p-${i}`} className="row between wrap" style={{ fontSize: 12.5, gap: 8 }}>
                  <div className="row gap-8">
                    <span className="pill amber" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>Queued</span>
                    <span>{p.text ?? p.summary}</span>
                  </div>
                  <span className="faint" style={{ fontSize: 11.5 }}>{p.by ?? 'operator'}</span>
                </div>
              ))}
              {appliedNudges.slice(-5).reverse().map((n: any) => {
                const seen = Array.isArray(n.seen_by) ? n.seen_by.length : 0
                const targetLabel = n.target?.lane ? laneName(n.target.lane) : 'All lanes'
                return (
                  <div key={n.id} className="row between wrap" style={{ fontSize: 12.5, gap: 8 }}>
                    <div className="row gap-8">
                      <span className="pill arc" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>
                        {seen > 0 ? `Seen by ${seen} ${seen === 1 ? 'agent' : 'agents'}` : 'Delivered'}
                      </span>
                      <span>{n.text}</span>
                    </div>
                    <span className="faint" style={{ fontSize: 11.5 }}>{targetLabel}</span>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* Live Gate Verdicts & Agent Activity */}
      <div className="grid opt-grid" style={{ gridTemplateColumns: '1.15fr 1fr', gap: 18, marginTop: 18, alignItems: 'start' }}>
        <div className="card">
          <div className="row between wrap" style={{ gap: 8 }}>
            <h3>Gate verdicts ({gateRecs.length}{activeGates.length ? ` · ${activeGates.length} live` : ''})</h3>
            <span className="faint" style={{ fontSize: 12 }}>Newest first</span>
          </div>
          <p className="muted" style={{ fontSize: 13, margin: '4px 0 12px' }}>In-flight H200 evaluations and verified speed, accuracy &amp; fidelity verdicts.</p>
          {activeGates.length === 0 && gateRecs.length === 0 ? (
            <div className="empty">No gate verdicts yet — waiting for baseline and first candidate trials.</div>
          ) : (
            <div className="stack gap-10">
              {activeGates.map((g: any) => (
                <div key={g.request} className="card inset" style={{ padding: '10px 12px', borderColor: 'var(--arc)' }}>
                  <div className="row between wrap" style={{ gap: 8 }}>
                    <div className="row gap-8">
                      <span className="pill arc" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>
                        <span className="dot pulse" /> Evaluating on H200
                      </span>
                      <span className="mono" style={{ fontSize: 12, fontWeight: 600 }}>{g.request}</span>
                    </div>
                    <span className="faint" style={{ fontSize: 11.5 }}>started {g.t ? ago(Date.parse(g.t), now) : ''}</span>
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 540, marginTop: 4 }}>{g.lever ?? g.change ?? g.agent}</div>
                  {g.change && g.change !== g.lever && <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>{g.change}</div>}
                </div>
              ))}
              {gateRecs.slice(0, 12).map((g: any) => {
                const hostSkip = g.verdict === 'failed' && isHostRefusal(g.reason)
                return (
                  <button
                    key={g.request}
                    type="button"
                    onClick={() => setSelectedGate(g)}
                    style={{ border: 0, background: 'none', textAlign: 'left', padding: '0 0 10px', borderBottom: '1px solid var(--line)', opacity: hostSkip ? 0.65 : 1, cursor: 'pointer', width: '100%' }}
                  >
                    <div className="row between wrap" style={{ gap: 8 }}>
                      <div className="row gap-8">
                        {hostSkip ? (
                          <span className="pill outline" style={{ height: 20, fontSize: 10.5, padding: '0 7px' }}>Skipped · requeued</span>
                        ) : (
                          <StatusPill status={g.verdict === 'confirmed' ? 'kept' : g.verdict === 'rejected' ? 'rejected' : g.verdict === 'neutral' ? 'neutral' : 'failed'} small />
                        )}
                        <span className="mono" style={{ fontSize: 12, fontWeight: 600 }}>{g.request}</span>
                      </div>
                      <span className="faint" style={{ fontSize: 11.5 }}>{g.t ? when(Date.parse(g.t)) : ''}</span>
                    </div>
                    <div style={{ fontSize: 13, fontWeight: 540, marginTop: 4, color: 'var(--ink)' }}>{g.lever}</div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>{cleanGateReason(g.reason)}</div>
                  </button>
                )
              })}
            </div>
          )}
        </div>

        <div className="card" style={{ minWidth: 0 }}>
          <h3>Live agent &amp; decision log</h3>
          <p className="muted" style={{ fontSize: 13, margin: '4px 0 12px' }}>Latest autonomous lane actions and orchestrator decisions.</p>
          {agentRecs.length === 0 && decisionRecs.length === 0 ? (
            <div className="empty">No agent sessions spawned yet.</div>
          ) : (
            <div className="stack gap-8">
              {decisionRecs.slice(0, 5).map((d: any, i: number) => (
                <div key={`dec-${i}`} className="card inset" style={{ padding: '10px 12px', fontSize: 12.5, overflowWrap: 'anywhere', wordBreak: 'break-word' }}>
                  <div className="faint" style={{ fontSize: 11 }}>{d.t ? when(Date.parse(d.t)) : ''} · decision</div>
                  <div style={{ marginTop: 3 }}>{d.summary}</div>
                </div>
              ))}
              {agentRecs.slice(0, 8).map((a: any, i: number) => {
                const verb = a.kind === 'agent_start' ? 'Started' : a.kind === 'agent_done' ? 'Finished' : a.kind === 'agent_report' ? 'Reported' : String(a.kind ?? '').replace('agent_', '')
                return (
                  <div key={`ag-${i}`} className="row between" style={{ fontSize: 12.5, padding: '6px 0', borderBottom: '1px solid var(--line)' }}>
                    <div>
                      <span style={{ fontWeight: 600 }}>{laneName(a.lane)}</span>
                      <span className="mono faint" style={{ fontSize: 11.5, marginLeft: 6 }}>{a.agent}</span>
                      <span className="muted"> · {verb}</span>
                      {a.subtype && a.subtype !== 'success' && <span className="faint"> ({a.subtype})</span>}
                    </div>
                    <span className="faint">{a.t ? when(Date.parse(a.t)) : ''}</span>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>

      <Drawer
        open={!!selectedGate}
        onClose={() => setSelectedGate(null)}
        head={selectedGate && (
          <div className="stack gap-6">
            <div className="row gap-8 wrap">
              <StatusPill status={selectedGate.verdict === 'confirmed' ? 'kept' : selectedGate.verdict === 'rejected' ? 'rejected' : selectedGate.verdict === 'neutral' ? 'neutral' : 'failed'} />
              {selectedGate.lane && <span className="pill">{laneName(selectedGate.lane)}</span>}
            </div>
            <h2 style={{ fontSize: 20 }}>{selectedGate.lever ?? selectedGate.request}</h2>
            <div className="faint mono" style={{ fontSize: 12 }}>
              {selectedGate.request}{selectedGate.commit ? ` · commit ${String(selectedGate.commit).slice(0, 10)}` : ''}
            </div>
          </div>
        )}
      >
        {selectedGate && (
          <div className="stack gap-16">
            <div className="callout" style={{ background: 'var(--panel-2)' }}>
              <div>
                <div style={{ fontWeight: 600, color: 'var(--ink)' }}>Gate verdict: {selectedGate.verdict}</div>
                <div style={{ marginTop: 4 }}>{cleanGateReason(selectedGate.reason)}</div>
              </div>
            </div>
            {selectedGate.change && (
              <div>
                <h4>What changed</h4>
                <div className="prose" style={{ marginTop: 6 }}>{selectedGate.change}</div>
              </div>
            )}
            {selectedGate.accuracy && (
              <div>
                <h4>GSM8K Accuracy Gate</h4>
                <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                  <b>{(selectedGate.accuracy.acc * 100).toFixed(2)}%</b> on {num(selectedGate.accuracy.n)} questions — {selectedGate.accuracy.why}
                </div>
              </div>
            )}
            {Array.isArray(selectedGate.points) && selectedGate.points.length > 0 && (
              <div>
                <h4>Measured H200 points</h4>
                <table className="tbl" style={{ marginTop: 8, fontSize: 12.5 }}>
                  <thead><tr><th>Load</th><th>Throughput</th><th>p90 speed</th><th>p90 TTFT</th><th>Errors</th></tr></thead>
                  <tbody>
                    {selectedGate.points.map((pt: any) => (
                      <tr key={pt.conc}>
                        <td>{pt.conc} {pt.conc === 1 ? 'user' : 'users'}</td>
                        <td className="tnum">{num(pt.tput_per_gpu)} tok/s</td>
                        <td className="tnum">{num(pt.p90_intvty, 1)} tok/s</td>
                        <td className="tnum">{pt.p90_ttft ? `${pt.p90_ttft.toFixed(2)} s` : '—'}</td>
                        <td className="tnum">{pt.errors ?? 0}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </Drawer>
    </main>
  )
}
