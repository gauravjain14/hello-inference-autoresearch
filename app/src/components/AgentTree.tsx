import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { SectionHead, Seg } from './ui'
import { REQUEST_API } from '../lib/public'
import { ago, isNum, num } from '../lib/format'
import { useNow } from '../lib/api'
import { laneName } from '../lib/vocab'

export interface LiveJobInfo {
  conc: number | null
  elapsed_s: number
  phase: string
  returned: number | null
  total: number | null
  requests_done: number
  cache_hit_rate: number | null
  accept_length: number | null
  mean_itl_ms: number | null
  kv_slab_use: number | null
  updated_at: string | null
}

export interface ReviewFinding {
  id?: string
  severity?: string
  file?: string
  issue?: string
}

export interface GateReview {
  reviewer: string
  status: 'running' | 'approved' | 'changes_requested' | 'done'
  blocking: number
  minor: number
  summary: string
  steps?: number
  findings: ReviewFinding[]
}

export interface GatePoint {
  valid?: boolean
  error?: string
  tput?: number | null
  p50i?: number | null
  p90i?: number | null
  p90_ttft?: number | null
  hit?: number | null
  al?: number | null
  err?: number
}

export interface LiveGate {
  request: string
  commit: string
  change: string
  started_at?: string
  verdict_at?: string
  status: string
  delta_p90i_pct?: number | null
  reason?: string
  gsm8k?: number | null
  step_b1_ms?: number | null
  points: Record<string, GatePoint>
  live: LiveJobInfo | null
  review: GateReview | null
}

export interface LiveLane {
  agent: string
  lane: string
  backend: string
  status: string
  lever: string
  short_lever: string
  phase: string
  base_commit: string
  started_at?: string
  done_at?: string | null
  report?: string | null
  live_activity?: {
    steps: number
    last_action: string
    last_file?: string | null
    recent?: string[]
    updated_at?: string
  } | null
  microbenchmarks: {
    total: number
    ok: number
    failed: number
    usd: number
    last_name?: string | null
    running?: string | null
  }
  gates: LiveGate[]
}

export interface LiveRound {
  round: number
  started_at?: string
  ended_at?: string | null
  status: string
  orchestrator: {
    summary: string
    architect_note?: { t?: string; summary: string; triggers?: string[] } | null
    top_gaps: Array<{ regime: string; phase: string; measured_ms: number; floor_ms: number; lane?: string }>
    staffed_count: number
  }
  lanes: LiveLane[]
  integration?: {
    tag: string
    status: string
    started_at?: string
    commit: string
    merged_levers: string[]
    reason?: string
    live: LiveJobInfo | null
    points: Record<string, GatePoint>
  } | null
}

export interface LiveTreeDoc {
  version: number
  run_id: string
  generated_at: string
  model: string
  hardware: string
  workload: string
  status: string
  phase: string
  phase_summary?: string
  current_round: number
  active_gpus: number
  backend: string
  rounds: LiveRound[]
}

type NodeSelection =
  | { kind: 'orchestrator' }
  | { kind: 'lane'; agent: string }
  | { kind: 'integration' }

interface EdgeSpec {
  id: string
  d: string
  lx?: number
  ly?: number
  color: string
  active: boolean
  label?: string
}

const POLL_MS = 60_000

const STATUS_META: Record<string, { label: string; color: string; pill: string; active?: boolean }> = {
  merged: { label: 'Merged', color: 'var(--arc)', pill: 'arc' },
  confirmed: { label: 'Confirmed', color: 'var(--arc)', pill: 'arc' },
  ready: { label: 'Ready to merge', color: 'var(--arc)', pill: 'arc' },
  approved: { label: 'Approved', color: 'var(--arc)', pill: 'arc' },
  integrating: { label: 'Verifying merge', color: 'var(--violet)', pill: 'violet', active: true },
  running: { label: 'Running', color: 'var(--violet)', pill: 'violet', active: true },
  coding: { label: 'Coding', color: 'var(--violet)', pill: 'violet', active: true },
  gating: { label: 'H200 Gate', color: 'var(--violet)', pill: 'violet', active: true },
  reviewing: { label: 'Code Review', color: 'var(--violet)', pill: 'violet', active: true },
  review_fix: { label: 'Review fix', color: 'var(--amber)', pill: 'amber' },
  changes_requested: { label: 'Fix requested', color: 'var(--amber)', pill: 'amber' },
  valley_staged: { label: 'Valley step', color: 'var(--violet)', pill: 'violet' },
  neutral: { label: 'Neutral', color: 'var(--ref)', pill: 'outline' },
  rejected: { label: 'Rejected', color: 'var(--rose)', pill: 'rose' },
  failed: { label: 'Failed', color: 'var(--rose)', pill: 'rose' },
  completed: { label: 'Completed', color: 'var(--ref)', pill: 'outline' },
  done: { label: 'Done', color: 'var(--ref)', pill: 'outline' },
}

function statusMeta(s?: string) {
  return STATUS_META[s ?? ''] ?? { label: s || 'Idle', color: 'var(--ref)', pill: 'outline' }
}

function formatDuration(sec: number): string {
  if (!sec || sec <= 0) return 'starting'
  const m = Math.floor(sec / 60)
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m`
}

function useLiveTree(runId?: string) {
  const [data, setData] = useState<LiveTreeDoc | null>(null)
  const [source, setSource] = useState<'worker' | 'snapshot' | null>(null)
  const [loading, setLoading] = useState(Boolean(runId))
  const [refreshing, setRefreshing] = useState(false)
  const [lastFetched, setLastFetched] = useState<number | undefined>()

  const load = useCallback(async (manual = false) => {
    if (!runId) return
    if (manual) setRefreshing(true)
    const fallbackUrl = `${import.meta.env.BASE_URL}data/live/${encodeURIComponent(runId)}.json?t=${Math.floor(Date.now() / 60000)}`
    const workerUrl = REQUEST_API ? `${REQUEST_API}/v1/live/${encodeURIComponent(runId)}` : null

    let doc: LiveTreeDoc | null = null
    let src: 'worker' | 'snapshot' | null = null

    if (workerUrl) {
      try {
        const r = await fetch(workerUrl, { cache: 'no-cache', headers: { accept: 'application/json' } })
        if (r.ok) {
          const j = await r.json()
          if (j && Array.isArray(j.rounds)) {
            doc = j
            src = 'worker'
          }
        }
      } catch {
        // fall through to static snapshot
      }
    }
    if (!doc) {
      try {
        const r = await fetch(fallbackUrl, { cache: 'no-cache', headers: { accept: 'application/json' } })
        if (r.ok) {
          const j = await r.json()
          if (j && Array.isArray(j.rounds)) {
            doc = j
            src = 'snapshot'
          }
        }
      } catch {
        // keep previous data
      }
    }
    if (doc) {
      setData(doc)
      setSource(src)
      setLastFetched(Date.now())
    }
    setLoading(false)
    setRefreshing(false)
  }, [runId])

  useEffect(() => {
    setLoading(Boolean(runId))
    load(false)
    if (!runId) return
    const id = window.setInterval(() => {
      if (document.visibilityState === 'visible') load(false)
    }, POLL_MS)
    return () => window.clearInterval(id)
  }, [runId, load])

  return { data, source, loading, refreshing, lastFetched, reload: () => load(true) }
}

export function AgentTreeBlock({ runId, embedded = false }: { runId?: string; embedded?: boolean }) {
  const { data, source, loading, refreshing, reload } = useLiveTree(runId)
  const [roundNo, setRoundNo] = useState<number | null>(null)
  const [selected, setSelected] = useState<NodeSelection>({ kind: 'orchestrator' })
  const now = useNow(10_000)

  const canvasRef = useRef<HTMLDivElement | null>(null)
  const orchRef = useRef<HTMLButtonElement | null>(null)
  const integRef = useRef<HTMLButtonElement | null>(null)
  const laneRefs = useRef<Record<string, HTMLButtonElement | null>>({})
  const [edges, setEdges] = useState<EdgeSpec[]>([])
  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })

  const activeRound: LiveRound | undefined = useMemo(() => {
    if (!data?.rounds?.length) return undefined
    if (roundNo !== null) {
      const hit = data.rounds.find((r) => r.round === roundNo)
      if (hit) return hit
    }
    return data.rounds[0]
  }, [data, roundNo])

  // Keep selection valid when switching rounds
  useEffect(() => {
    if (!activeRound) return
    if (selected.kind === 'lane' && !activeRound.lanes.some((l) => l.agent === selected.agent)) {
      const interesting = activeRound.lanes.find((l) => l.status === 'merged' || l.status === 'ready' || l.status === 'review_fix' || l.status === 'gating')
      setSelected(interesting ? { kind: 'lane', agent: interesting.agent } : { kind: 'orchestrator' })
    }
    if (selected.kind === 'integration' && !activeRound.integration) {
      setSelected({ kind: 'orchestrator' })
    }
  }, [activeRound, selected])

  // Compute exact SVG connectors between real rendered node boxes (horizontal tree on tablet/desktop, clean left-trunk branches on mobile)
  const recomputeEdges = useCallback(() => {
    const box = canvasRef.current
    const orch = orchRef.current
    if (!box || !orch || !activeRound) {
      setEdges([])
      return
    }
    const br = box.getBoundingClientRect()
    const or = orch.getBoundingClientRect()
    const ox = or.left - br.left + or.width / 2
    const oy = or.bottom - br.top

    const laneRects = activeRound.lanes
      .map((ln) => ({ ln, el: laneRefs.current[ln.agent] }))
      .filter((x): x is { ln: LiveLane; el: HTMLButtonElement } => Boolean(x.el))
      .map(({ ln, el }) => ({ ln, r: el.getBoundingClientRect() }))

    // Detect stacked mobile layout (lanes at different vertical positions) vs side-by-side desktop/iPad layout
    const isStacked =
      laneRects.length >= 2 &&
      Math.abs(laneRects[0].r.top - laneRects[1].r.top) > 24

    const showLabels = !isStacked && br.width >= 900
    const next: EdgeSpec[] = []
    const mergedSet = new Set(activeRound.integration?.merged_levers ?? [])

    if (isStacked) {
      // Mobile: clean vertical trunk on the left gutter branching right into each parallel subagent card (never crosses through cards)
      const trunkX = 12
      const startX = Math.max(trunkX, or.left - br.left + 16)
      for (const { ln, r } of laneRects) {
        const meta = statusMeta(ln.status)
        const targetX = r.left - br.left - 3
        const targetY = r.top - br.top + Math.min(34, r.height * 0.35)
        const d = `M ${startX} ${oy} L ${startX} ${oy + 10} Q ${startX} ${oy + 16}, ${trunkX + 6} ${oy + 16} L ${trunkX + 6} ${oy + 16} Q ${trunkX} ${oy + 16}, ${trunkX} ${oy + 22} L ${trunkX} ${targetY - 8} Q ${trunkX} ${targetY}, ${trunkX + 8} ${targetY} L ${targetX} ${targetY}`
        next.push({
          id: `orch->${ln.agent}`,
          d,
          color: meta.color,
          active: Boolean(meta.active),
        })
      }
      if (activeRound.integration && integRef.current) {
        const ir = integRef.current.getBoundingClientRect()
        const iMeta = statusMeta(activeRound.integration.status)
        const lastLane = laneRects[laneRects.length - 1]
        const fromY = lastLane ? lastLane.r.bottom - br.top : oy
        const ix = ir.left - br.left + ir.width / 2
        const iy = ir.top - br.top - 4
        next.push({
          id: 'lanes->integ',
          d: `M ${ix} ${fromY} L ${ix} ${iy}`,
          color: iMeta.color,
          active: activeRound.integration.status === 'running',
        })
      }
    } else {
      // Desktop & iPad (>= 720px): classic top-down tree with curved Bezier connectors
      for (const { ln, r } of laneRects) {
        const lx = r.left - br.left + r.width / 2
        const ly = r.top - br.top
        const meta = statusMeta(ln.status)
        const midY = oy + (ly - oy) * 0.52
        next.push({
          id: `orch->${ln.agent}`,
          d: `M ${ox} ${oy} C ${ox} ${midY}, ${lx} ${midY}, ${lx} ${ly - 4}`,
          lx: (ox + lx) / 2,
          ly: (oy + ly) / 2,
          color: meta.color,
          active: Boolean(meta.active),
          label: showLabels ? `${laneName(ln.lane)} · ${ln.phase}` : undefined,
        })

        if (activeRound.integration && integRef.current && (ln.status === 'merged' || mergedSet.has(ln.lever))) {
          const ir = integRef.current.getBoundingClientRect()
          const ix = ir.left - br.left + ir.width / 2
          const iy = ir.top - br.top
          const y1 = r.bottom - br.top
          const mY = y1 + (iy - y1) * 0.52
          const iMeta = statusMeta(activeRound.integration.status)
          next.push({
            id: `${ln.agent}->integ`,
            d: `M ${lx} ${y1} C ${lx} ${mY}, ${ix} ${mY}, ${ix} ${iy - 4}`,
            lx: (lx + ix) / 2,
            ly: (y1 + iy) / 2,
            color: iMeta.color,
            active: activeRound.integration.status === 'running',
            label: showLabels ? (activeRound.integration.status === 'running' ? 'merged → verifying' : 'merged') : undefined,
          })
        }
      }

      if (activeRound.integration && integRef.current && next.every((e) => !e.id.endsWith('->integ'))) {
        const ir = integRef.current.getBoundingClientRect()
        const ix = ir.left - br.left + ir.width / 2
        const iy = ir.top - br.top
        const mY = oy + (iy - oy) * 0.52
        const iMeta = statusMeta(activeRound.integration.status)
        next.push({
          id: 'orch->integ',
          d: `M ${ox} ${oy} C ${ox} ${mY}, ${ix} ${mY}, ${ix} ${iy - 4}`,
          lx: (ox + ix) / 2,
          ly: (oy + iy) / 2,
          color: iMeta.color,
          active: activeRound.integration.status === 'running',
          label: showLabels ? 'integration gate' : undefined,
        })
      }
    }

    setCanvasSize({ w: br.width, h: br.height })
    setEdges(next)
  }, [activeRound])

  useLayoutEffect(() => {
    recomputeEdges()
    const el = canvasRef.current
    if (!el) return
    const ro = new ResizeObserver(() => recomputeEdges())
    ro.observe(el)
    window.addEventListener('resize', recomputeEdges)
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', recomputeEdges)
    }
  }, [recomputeEdges])

  if (!runId) return null
  if (loading && !data) {
    return (
      <section className={embedded ? '' : 'section'} id="agents">
        {!embedded && (
          <SectionHead
            n="02"
            title="Live Agent Orchestration Tree"
            lede="Real-time view of the orchestrator, active subagents, H200 verification gates, and code reviews."
          />
        )}
        <div className="skeleton" style={{ height: 320 }} />
      </section>
    )
  }
  if (!data || !activeRound) return null

  const genMs = Date.parse(data.generated_at)
  const isLiveRun = data.status === 'running'
  const orchMeta = statusMeta(activeRound.status)
  const selLane = selected.kind === 'lane' ? activeRound.lanes.find((l) => l.agent === selected.agent) : undefined

  const content = (
    <div className="card" style={{ padding: 20 }}>
      {/* Top control bar: Live status + Round selector + Refresh */}
      <div className="row between wrap" style={{ gap: 12, marginBottom: 14 }}>
        <div className="row wrap gap-8" style={{ alignItems: 'center' }}>
          <span className={`pill ${isLiveRun ? 'arc' : 'outline'}`}>
            <span className={`dot ${isLiveRun ? 'pulse' : 'idle'}`} />
            {isLiveRun ? `Live · Round ${data.current_round}` : `Round ${data.current_round}`}
          </span>
          <span className="pill outline">{data.backend}</span>
          <span className="pill outline">{data.workload}</span>
          {data.active_gpus > 0 && (
            <span className="pill violet">{data.active_gpus}× H200 active</span>
          )}
        </div>
        <div className="row wrap gap-8" style={{ alignItems: 'center' }}>
          {data.rounds.length > 1 && (
            <Seg
              size="sm"
              value={String(activeRound.round)}
              onChange={(v) => setRoundNo(Number(v))}
              options={data.rounds.slice(0, 5).map((r) => ({
                value: String(r.round),
                label: r.round === data.current_round ? `R${r.round} · latest` : `R${r.round}`,
              }))}
            />
          )}
          <button
            type="button"
            className="btn ghost"
            style={{ height: 28, fontSize: 12, padding: '0 10px' }}
            onClick={reload}
            disabled={refreshing}
            title="Refresh live tree now (auto-refreshes every 60 s)"
          >
            {refreshing ? 'Syncing…' : `Updated ${Number.isFinite(genMs) ? ago(genMs, now) : 'now'} · ↻`}
          </button>
        </div>
      </div>

      {/* Architectural Dot-Grid Tree Canvas */}
      <div className="tree-canvas" ref={canvasRef}>
        {/* SVG Bezier Connector Layer */}
        {canvasSize.w > 0 && (
          <svg
            className="tree-svg"
            width={canvasSize.w}
            height={canvasSize.h}
            viewBox={`0 0 ${canvasSize.w} ${canvasSize.h}`}
            aria-hidden="true"
          >
            <defs>
              {['arc', 'violet', 'amber', 'rose', 'ref'].map((tone) => (
                <marker
                  key={tone}
                  id={`arrow-${tone}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={`var(--${tone})`} />
                </marker>
              ))}
            </defs>
            {edges.map((e) => {
              const tone = e.color.replace(/^var\(--|\)$/g, '')
              return (
                <g key={e.id}>
                  <path
                    d={e.d}
                    fill="none"
                    stroke={e.color}
                    strokeWidth={e.active ? 2.2 : 1.7}
                    strokeOpacity={e.active ? 0.9 : 0.6}
                    strokeDasharray={e.active ? '6 5' : undefined}
                    className={e.active ? 'tree-edge-flow' : undefined}
                    markerEnd={`url(#arrow-${tone})`}
                  />
                  {e.label && e.lx !== undefined && e.ly !== undefined && (
                    <g transform={`translate(${e.lx}, ${e.ly})`}>
                      <rect
                        x={-Math.max(44, e.label.length * 3.5 + 10)}
                        y={-10}
                        width={Math.max(88, e.label.length * 7 + 20)}
                        height={20}
                        rx={10}
                        fill="var(--panel)"
                        stroke="var(--line)"
                        strokeWidth={1}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontSize="10.5"
                        fontWeight="550"
                        fill="var(--ink-2)"
                        style={{ fontFamily: 'var(--mono)' }}
                      >
                        {e.label}
                      </text>
                    </g>
                  )}
                </g>
              )
            })}
          </svg>
        )}

        {/* LEVEL 1: Root Orchestrator Node */}
        <div className="tree-row tree-row-root">
          <button
            ref={orchRef}
            type="button"
            onClick={() => setSelected({ kind: 'orchestrator' })}
            className={`tree-node tree-node-root ${selected.kind === 'orchestrator' ? 'selected' : ''}`}
            style={{ borderColor: selected.kind === 'orchestrator' ? 'var(--arc)' : orchMeta.color }}
          >
            <div className="row between gap-8" style={{ alignItems: 'center' }}>
              <div className="row gap-8" style={{ alignItems: 'center' }}>
                <span className="tree-icon">◈</span>
                <span style={{ fontWeight: 620, fontSize: 14.5 }}>Orchestrator · Round {activeRound.round}</span>
              </div>
              <span className={`pill ${orchMeta.pill}`} style={{ height: 22, fontSize: 11.5 }}>
                {orchMeta.active && <span className="dot pulse" style={{ width: 6, height: 6 }} />}
                {orchMeta.label}
              </span>
            </div>
            <div className="muted" style={{ fontSize: 12.5, marginTop: 6, lineHeight: 1.45 }}>
              {activeRound.orchestrator.summary}
            </div>
            {activeRound.orchestrator.top_gaps.length > 0 && (
              <div className="row wrap gap-6" style={{ marginTop: 8 }}>
                {activeRound.orchestrator.top_gaps.slice(0, 2).map((g, i) => (
                  <span key={i} className="tree-chip mono">
                    {g.phase}: {g.measured_ms}ms vs {g.floor_ms}ms floor
                  </span>
                ))}
              </div>
            )}
          </button>
        </div>

        {/* LEVEL 2: Parallel Subagent Nodes */}
        {activeRound.lanes.length > 0 && (
          <div
            className="tree-row tree-row-lanes"
            style={{ gridTemplateColumns: `repeat(${Math.min(3, activeRound.lanes.length)}, minmax(0, 1fr))` }}
          >
            {activeRound.lanes.map((ln) => {
              const meta = statusMeta(ln.status)
              const isSel = selected.kind === 'lane' && selected.agent === ln.agent
              const lastGate = ln.gates[ln.gates.length - 1]
              const bestGate = ln.gates.find((g) => g.status === 'confirmed' || g.status === 'review_fix') ?? lastGate
              const rev = bestGate?.review

              return (
                <button
                  key={ln.agent}
                  ref={(el) => { laneRefs.current[ln.agent] = el }}
                  type="button"
                  onClick={() => setSelected({ kind: 'lane', agent: ln.agent })}
                  className={`tree-node tree-node-lane ${isSel ? 'selected' : ''}`}
                  style={{ '--node-accent': meta.color } as React.CSSProperties}
                >
                  <div className="row between gap-8" style={{ alignItems: 'center' }}>
                    <span className="mono" style={{ fontWeight: 620, fontSize: 12.5, color: 'var(--ink)' }}>
                      {ln.agent}
                    </span>
                    <span className={`pill ${meta.pill}`} style={{ height: 22, fontSize: 11 }}>
                      {meta.active && <span className="dot pulse" style={{ width: 5, height: 5 }} />}
                      {meta.label}
                    </span>
                  </div>

                  <div className="tree-lever" title={ln.lever}>
                    {ln.short_lever}
                  </div>

                  {/* Live H200 gate bar or coding step */}
                  {lastGate?.live ? (
                    <div className="tree-live-strip">
                      <div className="row between" style={{ fontSize: 11.5 }}>
                        <span className="mono">
                          {lastGate.live.conc ? `H200 c=${lastGate.live.conc}` : 'H200 starting'} · {lastGate.live.phase}
                        </span>
                        <span className="mono tnum">{formatDuration(lastGate.live.elapsed_s)}</span>
                      </div>
                      {lastGate.live.conc && (
                        <div className="tree-bar">
                          <div
                            className="tree-bar-fill"
                            style={{ width: `${Math.min(100, Math.round((lastGate.live.elapsed_s / 3600) * 100))}%` }}
                          />
                        </div>
                      )}
                    </div>
                  ) : ln.status === 'coding' && ln.live_activity ? (
                    <div className="tree-live-strip">
                      <div className="mono" style={{ fontSize: 11, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        step {ln.live_activity.steps} · {ln.live_activity.last_action}
                      </div>
                    </div>
                  ) : null}

                  {/* Returned telemetry chips */}
                  <div className="row wrap gap-6" style={{ marginTop: 10 }}>
                    {bestGate && isNum(bestGate.delta_p90i_pct) && (
                      <span
                        className="tree-chip mono"
                        style={{
                          color: (bestGate.delta_p90i_pct ?? 0) >= 3 ? 'var(--arc-ink)' : (bestGate.delta_p90i_pct ?? 0) <= -3 ? 'var(--rose-ink)' : 'var(--ink-2)',
                          background: (bestGate.delta_p90i_pct ?? 0) >= 3 ? 'var(--arc-soft)' : 'var(--sunk)',
                        }}
                      >
                        p90i {bestGate.delta_p90i_pct! > 0 ? '+' : ''}{bestGate.delta_p90i_pct}%
                      </span>
                    )}
                    {bestGate && isNum(bestGate.step_b1_ms) && (
                      <span className="tree-chip mono">b1 {bestGate.step_b1_ms}ms</span>
                    )}
                    {bestGate && isNum(bestGate.gsm8k) && (
                      <span className="tree-chip mono">GSM8K {bestGate.gsm8k}%</span>
                    )}
                    {ln.microbenchmarks.total > 0 && (
                      <span className="tree-chip mono">{ln.microbenchmarks.ok}/{ln.microbenchmarks.total} H200 checks</span>
                    )}
                  </div>

                  {/* Mini Code Review footer */}
                  {rev && (
                    <div className="tree-review-line">
                      <span style={{ color: rev.status === 'approved' ? 'var(--arc-ink)' : rev.status === 'changes_requested' ? 'var(--amber-ink)' : 'var(--violet)' }}>
                        {rev.status === 'approved' ? '✓ Review passed' : rev.status === 'changes_requested' ? `⚠ Review: ${rev.blocking} blocking` : '◌ Reviewing diff…'}
                      </span>
                      <span className="faint mono">{ln.gates.length} gate{ln.gates.length === 1 ? '' : 's'}</span>
                    </div>
                  )}
                </button>
              )
            })}
          </div>
        )}

        {/* LEVEL 3: Integration & Verification Node */}
        {activeRound.integration && (() => {
          const ig = activeRound.integration
          const meta = statusMeta(ig.status)
          const isSel = selected.kind === 'integration'
          return (
            <div className="tree-row tree-row-integ">
              <button
                ref={integRef}
                type="button"
                onClick={() => setSelected({ kind: 'integration' })}
                className={`tree-node tree-node-integ ${isSel ? 'selected' : ''}`}
                style={{ '--node-accent': meta.color } as React.CSSProperties}
              >
                <div className="row between gap-8" style={{ alignItems: 'center' }}>
                  <div className="row gap-8" style={{ alignItems: 'center' }}>
                    <span className="tree-icon">⑂</span>
                    <span style={{ fontWeight: 620, fontSize: 13.5 }}>
                      Integration Merge · {ig.tag} {ig.commit ? `(${ig.commit})` : ''}
                    </span>
                  </div>
                  <span className={`pill ${meta.pill}`} style={{ height: 22, fontSize: 11.5 }}>
                    {ig.status === 'running' && <span className="dot pulse" style={{ width: 6, height: 6 }} />}
                    {ig.status === 'running' ? 'Verifying 3,600 s' : meta.label}
                  </span>
                </div>
                <div className="muted" style={{ fontSize: 12.5, marginTop: 6 }}>
                  {ig.merged_levers.length > 0
                    ? `Merging ${ig.merged_levers.length} cleared lever(s): ${ig.merged_levers[0].slice(0, 110)}`
                    : ig.reason || 'Full official 3,600 s verification across c=1, 8, 16'}
                </div>
                {ig.live && (
                  <div className="tree-live-strip" style={{ marginTop: 8 }}>
                    <div className="row between" style={{ fontSize: 11.5 }}>
                      <span className="mono">
                        {ig.live.conc ? `Official c=${ig.live.conc} (${ig.live.requests_done} reqs)` : ig.live.phase}
                        {ig.live.cache_hit_rate != null ? ` · hit ${(ig.live.cache_hit_rate * 100).toFixed(1)}%` : ''}
                        {ig.live.mean_itl_ms != null ? ` · mean ITL ${ig.live.mean_itl_ms}ms` : ''}
                      </span>
                      <span className="mono tnum">{formatDuration(ig.live.elapsed_s)}</span>
                    </div>
                    {ig.live.conc && (
                      <div className="tree-bar">
                        <div className="tree-bar-fill" style={{ width: `${Math.min(100, Math.round((ig.live.elapsed_s / 3600) * 100))}%` }} />
                      </div>
                    )}
                  </div>
                )}
              </button>
            </div>
          )
        })()}
      </div>

      {/* Compact Legend */}
      <div className="row between wrap" style={{ gap: 10, marginTop: 12, fontSize: 12 }}>
        <div className="row wrap gap-12 faint">
          <span className="row gap-6"><span className="dot" style={{ background: 'var(--arc)' }} />Accepted / Merged</span>
          <span className="row gap-6"><span className="dot" style={{ background: 'var(--violet)' }} />Active (coding / H200 / review)</span>
          <span className="row gap-6"><span className="dot" style={{ background: 'var(--amber)' }} />Review fix needed</span>
          <span className="row gap-6"><span className="dot" style={{ background: 'var(--ref)' }} />Neutral (±3%)</span>
          <span className="row gap-6"><span className="dot" style={{ background: 'var(--rose)' }} />Rejected</span>
        </div>
        <span className="faint">
          Click any node to inspect communication · {source === 'worker' ? '60s live Cloudflare feed' : 'Static snapshot'}
        </span>
      </div>

      {/* Click-to-Inspect Communication Drawer Panel */}
      <div className="tree-inspector">
        {selected.kind === 'orchestrator' && (
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 18 }}>
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>Orchestrator Dispatch · Round {activeRound.round}</div>
              <div style={{ fontSize: 13.5, lineHeight: 1.55 }}>{activeRound.orchestrator.summary}</div>
              {activeRound.orchestrator.architect_note && (
                <div className="note" style={{ marginTop: 10 }}>
                  <b>Architect / Meta-Learner:</b> {activeRound.orchestrator.architect_note.summary}
                </div>
              )}
            </div>
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>Open Speed-of-Light Gaps Targeted</div>
              {activeRound.orchestrator.top_gaps.length > 0 ? (
                <div className="stack gap-6">
                  {activeRound.orchestrator.top_gaps.map((g, i) => (
                    <div key={i} className="row between" style={{ fontSize: 12.5, padding: '6px 10px', borderRadius: 8, background: 'var(--panel)' }}>
                      <span><b>{g.phase}</b> <span className="faint">({g.regime})</span></span>
                      <span className="mono tnum">{g.measured_ms} ms → {g.floor_ms} ms floor</span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="faint" style={{ fontSize: 13 }}>No open phase gaps recorded for this round.</div>
              )}
            </div>
          </div>
        )}

        {selected.kind === 'lane' && selLane && (
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 20 }}>
            {/* Left: Sent to subagent & what it's doing */}
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>
                Orchestrator → {selLane.agent} ({laneName(selLane.lane)})
              </div>
              <div style={{ fontWeight: 560, fontSize: 13.5, lineHeight: 1.45 }}>{selLane.lever}</div>
              <div className="row wrap gap-8 faint mono" style={{ fontSize: 11.5, marginTop: 8 }}>
                <span>base: {selLane.base_commit || 'HEAD'}</span>
                <span>phase: {selLane.phase}</span>
                <span>backend: {selLane.backend}</span>
                {selLane.microbenchmarks.total > 0 && (
                  <span>H200 micro-checks: {selLane.microbenchmarks.ok}/{selLane.microbenchmarks.total} (${num(selLane.microbenchmarks.usd, 2)})</span>
                )}
              </div>
              {selLane.live_activity && (
                <div style={{ marginTop: 12 }}>
                  <div className="faint" style={{ fontSize: 11.5, marginBottom: 4 }}>
                    Recent subagent actions ({selLane.live_activity.steps} tool steps):
                  </div>
                  <div className="stack gap-4">
                    {(selLane.live_activity.recent?.length ? selLane.live_activity.recent : [selLane.live_activity.last_action]).map((act, idx) => (
                      <div key={idx} className="mono" style={{ fontSize: 11.5, color: 'var(--ink-2)', padding: '3px 8px', background: 'var(--panel)', borderRadius: 6 }}>
                        › {act}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Right: Returned gates, metrics & code review */}
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>
                {selLane.agent} → Orchestrator ({selLane.gates.length} Official Gate{selLane.gates.length === 1 ? '' : 's'})
              </div>
              {selLane.gates.length === 0 ? (
                <div className="faint" style={{ fontSize: 13 }}>No official 3,600 s gate submitted yet — still developing & testing on H200.</div>
              ) : (
                <div className="stack gap-10">
                  {[...selLane.gates].reverse().map((g) => {
                    const gm = statusMeta(g.status)
                    return (
                      <div key={g.request} style={{ padding: 12, borderRadius: 10, background: 'var(--panel)', border: '1px solid var(--line)' }}>
                        <div className="row between wrap gap-8">
                          <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{g.request} · {g.commit}</span>
                          <span className={`pill ${gm.pill}`} style={{ height: 20, fontSize: 11 }}>{gm.label}</span>
                        </div>
                        <div style={{ fontSize: 12.5, marginTop: 4, color: 'var(--ink-2)' }}>{g.change}</div>
                        {g.reason && (
                          <div className="faint" style={{ fontSize: 12, marginTop: 4 }}>{g.reason}</div>
                        )}
                        {Object.keys(g.points).length > 0 && (
                          <div className="row wrap gap-6" style={{ marginTop: 8 }}>
                            {['1', '8', '16'].filter((c) => g.points[c]).map((c) => {
                              const pt = g.points[c]
                              return (
                                <span key={c} className="tree-chip mono">
                                  c={c}: {pt.valid === false ? 'harness err' : `${pt.tput ? Math.round(pt.tput).toLocaleString() : '—'} tok/s · ${pt.p90i ?? '—'} p90i`}
                                </span>
                              )
                            })}
                          </div>
                        )}
                        {g.review && (
                          <div style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid var(--line)', fontSize: 12 }}>
                            <div style={{ fontWeight: 560 }}>
                              Reviewer ({g.review.reviewer}):{' '}
                              <span style={{ color: g.review.status === 'approved' ? 'var(--arc-ink)' : g.review.status === 'changes_requested' ? 'var(--amber-ink)' : 'var(--violet)' }}>
                                {statusMeta(g.review.status).label}
                              </span>
                              {g.review.status !== 'running' && (
                                <span className="faint"> · {g.review.blocking} blocking, {g.review.minor} minor</span>
                              )}
                            </div>
                            <div className="muted" style={{ marginTop: 3 }}>{g.review.summary}</div>
                            {g.review.findings.filter((f) => f.severity === 'blocking').map((f, idx) => (
                              <div key={idx} className="mono" style={{ marginTop: 4, fontSize: 11.5, color: 'var(--amber-ink)' }}>
                                [{f.id}] {f.file}: {f.issue}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {selected.kind === 'integration' && activeRound.integration && (
          <div>
            <div className="eyebrow" style={{ marginBottom: 6 }}>
              Integration Verification · {activeRound.integration.tag} ({activeRound.integration.commit || 'pending'})
            </div>
            <div style={{ fontSize: 13.5 }}>
              {activeRound.integration.merged_levers.map((lv, i) => (
                <div key={i} style={{ marginBottom: 4 }}>✓ {lv}</div>
              ))}
            </div>
            {activeRound.integration.reason && (
              <div className="muted" style={{ fontSize: 12.5, marginTop: 6 }}>{activeRound.integration.reason}</div>
            )}
            {Object.keys(activeRound.integration.points).length > 0 && (
              <div className="row wrap gap-8" style={{ marginTop: 10 }}>
                {['1', '8', '16'].filter((c) => activeRound.integration!.points[c]).map((c) => {
                  const pt = activeRound.integration!.points[c]
                  return (
                    <span key={c} className="tree-chip mono">
                      Official c={c}: {pt.tput ? Math.round(pt.tput).toLocaleString() : '—'} tok/s · {pt.p90i ?? '—'} p90i · {pt.p90_ttft ?? '—'}s TTFT
                    </span>
                  )
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )

  if (embedded) return content

  return (
    <section className="section" id="agents">
      <SectionHead
        n="02"
        title="Live Agent Orchestration Tree"
        lede={<>Real-time view of the <b style={{ color: 'var(--ink)' }}>orchestrator dispatching subagents</b>, what each agent is building on H200, what passes independent review, and what merges next.</>}
      />
      {content}
    </section>
  )
}
