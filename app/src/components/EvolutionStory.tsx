import { useMemo, useState } from 'react'
import { Seg, Skeleton } from './ui'
import { num } from '../lib/format'
import type { EvolutionChapter, EvolutionData } from '../lib/model'

type ChartKey = 'decode_b16_ms' | 'tput_per_gpu' | 'p50_ttft_ms' | 'p90_intvty'

const CHART_META: Record<ChartKey, { label: string; short: string; unit: string; better: 'up' | 'down'; fmt: (v: number) => string; refKey: string }> = {
  decode_b16_ms: { label: 'Decode b=16 step time', short: 'Decode b=16', unit: 'ms', better: 'down', fmt: (v) => `${v.toFixed(2)} ms`, refKey: 'vllm_b16_ms' },
  tput_per_gpu: { label: 'Throughput per GPU (c=16)', short: 'Throughput', unit: 'tok/s/GPU', better: 'up', fmt: (v) => `${num(v, 0)} tok/s`, refKey: 'vllm_tput' },
  p50_ttft_ms: { label: 'Median time to first token', short: 'p50 TTFT', unit: 'ms', better: 'down', fmt: (v) => `${num(v, 0)} ms`, refKey: 'vllm_ttft_ms' },
  p90_intvty: { label: 'p90 interactivity', short: 'p90 tok/s/u', unit: 'tok/s/u', better: 'up', fmt: (v) => `${v.toFixed(1)} tok/s/u`, refKey: 'vllm_p90i' },
}

const STATUS_STYLE: Record<EvolutionChapter['status'], { label: string; pill: string; dot: string }> = {
  start: { label: 'Start baseline', pill: 'outline', dot: 'var(--ink-3)' },
  merged: { label: 'Merged', pill: 'arc', dot: 'var(--arc)' },
  pending: { label: 'Pending merge', pill: 'amber', dot: 'var(--amber)' },
  rejected: { label: 'Dead end · Reverted', pill: 'rose', dot: 'var(--rose)' },
  shipped: { label: 'Shipped build', pill: 'arc', dot: 'var(--arc)' },
}

export function EvolutionStory({
  data,
  loading,
  showChart,
  focusChapterId,
  onSelectChapter,
  onInspectProfiler,
  onOpenExp,
}: {
  data?: EvolutionData
  loading?: boolean
  showChart?: boolean
  focusChapterId?: string
  onSelectChapter?: (id: string) => void
  onInspectProfiler?: (variantId: string) => void
  onOpenExp?: (tag: string) => void
}) {
  const [chartKey, setChartKey] = useState<ChartKey>('decode_b16_ms')
  const [showDeadEndsOnChart, setShowDeadEndsOnChart] = useState(false)
  const [showRef, setShowRef] = useState(true)
  const [timelineFilter, setTimelineFilter] = useState<'all' | 'accepted'>('all')

  const chapters = data?.chapters ?? []
  const deadEndCount = chapters.filter((c) => c.status === 'rejected').length
  const visibleChapters = timelineFilter === 'accepted' ? chapters.filter((c) => c.status !== 'rejected') : chapters

  if (loading && !data) return <Skeleton h={280} />
  if (!chapters.length) return null

  return (
    <div className="stack gap-16">
      {showChart && (
        <EvolutionChart
          chapters={chapters}
          summary={data?.summary}
          k={chartKey}
          setK={setChartKey}
          showDeadEnds={showDeadEndsOnChart}
          setShowDeadEnds={setShowDeadEndsOnChart}
          showRef={showRef}
          setShowRef={setShowRef}
          deadEndCount={deadEndCount}
          focusId={focusChapterId}
          onPick={(id) => {
            onSelectChapter?.(id)
            document.getElementById(`evo-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
          }}
        />
      )}

      {/* Chronological Lab-Notebook Discovery Trace */}
      <div className="card">
        <div className="row between wrap" style={{ gap: 12, marginBottom: 18 }}>
          <div>
            <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>DISCOVERY TRACE · START → SHIPPED</div>
            <h3 style={{ marginTop: 4 }}>How each bottleneck led to the next breakthrough</h3>
            <p className="muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
              Chronological record from Day-0 baseline through every measured step — including regressions caught and reverted along the way.
            </p>
          </div>
          <div className="row gap-8 wrap">
            {deadEndCount > 0 && (
              <Seg
                size="sm"
                value={timelineFilter}
                onChange={setTimelineFilter}
                options={[
                  { value: 'all', label: `Full trace (${chapters.length})` },
                  { value: 'accepted', label: `Accepted path (${chapters.length - deadEndCount})` },
                ]}
              />
            )}
          </div>
        </div>

        <div className="stack" style={{ position: 'relative' }}>
          {visibleChapters.map((ch, idx) => {
            const st = STATUS_STYLE[ch.status] ?? STATUS_STYLE.merged
            const isFocus = focusChapterId === ch.id
            const isLast = idx === visibleChapters.length - 1
            const m = ch.measured ?? {}
            return (
              <div
                key={ch.id}
                id={`evo-${ch.id}`}
                className="evo-row"
                style={{
                  display: 'grid',
                  gridTemplateColumns: '28px minmax(0, 1fr)',
                  gap: 14,
                  paddingBottom: isLast ? 0 : 18,
                  scrollMarginTop: 120,
                }}
              >
                {/* Vertical timeline rail */}
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                  <div
                    style={{
                      width: 14,
                      height: 14,
                      borderRadius: 99,
                      marginTop: 14,
                      background: ch.status === 'shipped' ? 'var(--arc)' : ch.status === 'rejected' ? 'var(--rose)' : ch.status === 'pending' ? 'var(--amber)' : 'var(--panel)',
                      border: `2.5px solid ${st.dot}`,
                      boxShadow: isFocus ? '0 0 0 4px var(--arc-soft)' : 'none',
                      flex: 'none',
                    }}
                  />
                  {!isLast && <div style={{ width: 2, flex: 1, marginTop: 6, background: 'var(--line)' }} />}
                </div>

                {/* Chapter Card */}
                <div
                  className="card inset evo-card"
                  style={{
                    padding: '16px 18px',
                    borderColor: isFocus ? 'var(--arc)' : ch.status === 'rejected' ? 'color-mix(in oklab, var(--rose) 35%, var(--line))' : ch.status === 'pending' ? 'color-mix(in oklab, var(--amber) 45%, var(--line))' : 'var(--line)',
                    boxShadow: isFocus ? '0 0 0 3px var(--arc-soft)' : 'none',
                    transition: 'border-color 0.2s, box-shadow 0.2s',
                  }}
                >
                  <div className="row between wrap" style={{ gap: 10 }}>
                    <div className="row gap-8 wrap" style={{ alignItems: 'center' }}>
                      <span className="pill outline mono" style={{ height: 24, fontSize: 12, fontWeight: 620 }}>{ch.version}</span>
                      <span className={`pill ${st.pill}`} style={{ height: 24, fontSize: 11.5 }}>{st.label}</span>
                      <span style={{ fontWeight: 620, fontSize: 14.5, color: 'var(--ink)' }}>{ch.title}</span>
                    </div>
                    {/* Measured headline pills */}
                    <div className="row gap-8 wrap tnum" style={{ fontSize: 12 }}>
                      {m.decode_b16_ms != null && (
                        <MetricBadge label="b=16" val={`${m.decode_b16_ms.toFixed(2)} ms`} bad={ch.status === 'rejected' && m.decode_b16_ms > 24} />
                      )}
                      {m.recovered_b16_ms != null && (
                        <MetricBadge label="v7 fix" val={`${m.recovered_b16_ms.toFixed(2)} ms`} good />
                      )}
                      {m.tput_per_gpu != null && (
                        <MetricBadge
                          label={m.duration_s ? `${m.duration_s}s` : 'tput'}
                          val={`${num(m.tput_per_gpu, 0)} tok/s`}
                          good={ch.status === 'shipped'}
                          bad={ch.status === 'rejected'}
                        />
                      )}
                      {m.p50_ttft_ms != null && <MetricBadge label="TTFT" val={`${num(m.p50_ttft_ms, 0)} ms`} />}
                      {m.hbm_kv_tokens != null && (
                        <MetricBadge label="HBM KV" val={`${(m.hbm_kv_tokens / 1e6).toFixed(2)}M tok`} good={m.hbm_kv_tokens > 20e6} />
                      )}
                      {m.gsm8k_accuracy != null && (
                        <MetricBadge label="GSM8K" val={`${(m.gsm8k_accuracy * 100).toFixed(2)}%`} />
                      )}
                    </div>
                  </div>

                  {/* 3-Beat Causal Chain: Profiler saw -> Arc changed -> H200 result */}
                  <div className="stack gap-8" style={{ marginTop: 12, fontSize: 13, lineHeight: 1.52 }}>
                    <CausalRow tag="Profiler saw" color="var(--amber)" text={ch.seen} />
                    <CausalRow tag="Arc changed" color="var(--ink-2)" text={ch.change} />
                    <CausalRow tag="H200 result" color={ch.status === 'rejected' ? 'var(--rose)' : 'var(--arc)'} text={ch.outcome} strong />
                  </div>

                  {/* Footer: flags + artifact + interactive trace jump */}
                  <div className="row between wrap" style={{ gap: 10, marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--line)' }}>
                    <div className="row wrap gap-6" style={{ gap: 6 }}>
                      {(ch.flags ?? []).map((fl) => (
                        <span key={fl} className="chip mono" style={{ fontSize: 11, padding: '2px 7px' }}>{fl}</span>
                      ))}
                      {ch.artifact && (
                        <span className="faint mono" style={{ fontSize: 11 }} title="Measured artifact file on disk">
                          · {ch.artifact}
                        </span>
                      )}
                    </div>
                    <div className="row gap-8 wrap">
                      {ch.profiler_variant && onInspectProfiler && (
                        <button
                          type="button"
                          className="btn ghost"
                          style={{ height: 26, fontSize: 12, padding: '0 9px', color: 'var(--arc-ink)' }}
                          onClick={() => onInspectProfiler(ch.profiler_variant!)}
                        >
                          Inspect in Profiler ↑
                        </button>
                      )}
                      {ch.exp_tag && onOpenExp && (
                        <button
                          type="button"
                          className="btn ghost"
                          style={{ height: 26, fontSize: 12, padding: '0 9px' }}
                          onClick={() => onOpenExp(ch.exp_tag!)}
                        >
                          Open experiment drawer →
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

function CausalRow({ tag, color, text, strong }: { tag: string; color: string; text: string; strong?: boolean }) {
  return (
    <div className="causal-row" style={{ display: 'grid', gridTemplateColumns: '116px minmax(0, 1fr)', gap: 12, alignItems: 'baseline' }}>
      <span className="row gap-6" style={{ fontSize: 11, fontWeight: 620, color: 'var(--ink-3)', textTransform: 'uppercase', letterSpacing: '0.03em', whiteSpace: 'nowrap' }}>
        <span style={{ width: 6, height: 6, borderRadius: 99, background: color, flex: 'none' }} />
        {tag}
      </span>
      <span style={{ color: strong ? 'var(--ink)' : 'var(--ink-2)', fontWeight: strong ? 500 : 420 }}>{text}</span>
    </div>
  )
}

function MetricBadge({ label, val, good, bad }: { label: string; val: string; good?: boolean; bad?: boolean }) {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 5,
        padding: '2px 8px',
        borderRadius: 6,
        background: good ? 'var(--arc-soft)' : bad ? 'var(--rose-soft)' : 'var(--sunk)',
        border: '1px solid var(--line)',
        color: good ? 'var(--arc-ink)' : bad ? 'var(--rose)' : 'var(--ink-2)',
      }}
    >
      <span className="faint" style={{ fontSize: 11 }}>{label}</span>
      <b style={{ fontWeight: 620 }}>{val}</b>
    </span>
  )
}

function EvolutionChart({
  chapters,
  summary,
  k,
  setK,
  showDeadEnds,
  setShowDeadEnds,
  showRef,
  setShowRef,
  deadEndCount,
  focusId,
  onPick,
}: {
  chapters: EvolutionChapter[]
  summary?: Record<string, any>
  k: ChartKey
  setK: (k: ChartKey) => void
  showDeadEnds: boolean
  setShowDeadEnds: (v: boolean) => void
  showRef: boolean
  setShowRef: (v: boolean) => void
  deadEndCount: number
  focusId?: string
  onPick: (id: string) => void
}) {
  const meta = CHART_META[k]
  const refVal = typeof summary?.[meta.refKey] === 'number' ? (summary[meta.refKey] as number) : undefined

  const { pts, keptPts, minY, maxY } = useMemo(() => {
    const raw = chapters
      .map((ch, idx) => ({ ch, idx, val: (ch.measured as any)?.[k] as number | null | undefined }))
      .filter((x): x is { ch: EvolutionChapter; idx: number; val: number } => typeof x.val === 'number')
    const vis = showDeadEnds ? raw : raw.filter((x) => x.ch.status !== 'rejected')
    const kept = raw.filter((x) => x.ch.status !== 'rejected')
    const ys = [...vis.map((x) => x.val), ...(showRef && refVal !== undefined ? [refVal] : [])]
    const lo = ys.length ? Math.min(...ys) : 0
    const hi = ys.length ? Math.max(...ys) : 1
    const pad = Math.max((hi - lo) * 0.18, hi * 0.06, 1)
    return { pts: vis, keptPts: kept, minY: Math.max(0, lo - pad), maxY: hi + pad }
  }, [chapters, k, showDeadEnds, showRef, refVal])

  const W = 860
  const H = 240
  const ML = 64
  const MR = 26
  const MT = 22
  const MB = 38
  const pw = W - ML - MR
  const ph = H - MT - MB

  const xOf = (i: number) => (pts.length <= 1 ? ML + pw / 2 : ML + (i / (pts.length - 1)) * pw)
  const yOf = (v: number) => MT + ph - ((v - minY) / Math.max(maxY - minY, 0.001)) * ph

  // Build line strictly across accepted milestones (so dead ends appear as detached markers when toggled on!)
  const keptCoords = pts
    .map((p, i) => ({ p, x: xOf(i), y: yOf(p.val) }))
    .filter((o) => o.p.ch.status !== 'rejected')
  const pathD = keptCoords.map((o, i) => `${i === 0 ? 'M' : 'L'} ${o.x.toFixed(1)} ${o.y.toFixed(1)}`).join(' ')
  const areaD = keptCoords.length > 1
    ? `${pathD} L ${keptCoords[keptCoords.length - 1].x.toFixed(1)} ${(MT + ph).toFixed(1)} L ${keptCoords[0].x.toFixed(1)} ${(MT + ph).toFixed(1)} Z`
    : ''

  const ticks = [0, 0.33, 0.66, 1].map((t) => minY + t * (maxY - minY))
  const firstKept = keptPts[0]
  const lastKept = keptPts[keptPts.length - 1]

  return (
    <div className="card" style={{ padding: 22 }}>
      <div className="row between wrap" style={{ gap: 12, marginBottom: 10 }}>
        <Seg
          size="sm"
          value={k}
          onChange={setK}
          options={(Object.keys(CHART_META) as ChartKey[]).map((key) => ({ value: key, label: CHART_META[key].short }))}
        />
        <div className="row wrap gap-8">
          <span className="pill arc" style={{ height: 26, fontSize: 12 }}>Accepted progression ({keptPts.length})</span>
          {deadEndCount > 0 && (
            <button
              type="button"
              onClick={() => setShowDeadEnds(!showDeadEnds)}
              className={`pill ${showDeadEnds ? 'rose' : 'outline'}`}
              style={{ height: 26, fontSize: 12, cursor: 'pointer', border: showDeadEnds ? '1px solid transparent' : '1px dashed var(--line-2)' }}
            >
              Dead ends caught ({deadEndCount})
            </button>
          )}
          {refVal !== undefined && (
            <button
              type="button"
              onClick={() => setShowRef(!showRef)}
              className={`pill ${showRef ? '' : 'outline'}`}
              style={{ height: 26, fontSize: 12, cursor: 'pointer', opacity: showRef ? 1 : 0.55 }}
            >
              <span style={{ display: 'inline-block', width: 10, borderTop: '2px dashed var(--ref)' }} />
              Ref · vLLM
            </button>
          )}
        </div>
      </div>

      <div className="faint" style={{ fontSize: 12, marginBottom: 8 }}>
        {meta.label} · {meta.better === 'down' ? 'lower is better' : 'higher is better'} · click any version node to jump to its discovery trace below
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}>
        <defs>
          <linearGradient id="evo-area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--arc)" stopOpacity="0.18" />
            <stop offset="100%" stopColor="var(--arc)" stopOpacity="0.01" />
          </linearGradient>
        </defs>
        {ticks.map((tv, i) => {
          const y = yOf(tv)
          return (
            <g key={i}>
              <line x1={ML} x2={W - MR} y1={y} y2={y} stroke="var(--line)" strokeWidth="1" />
              <text x={ML - 8} y={y + 4} textAnchor="end" fontSize="11" fill="var(--ink-3)" className="tnum">
                {k === 'tput_per_gpu' ? `${(tv / 1000).toFixed(1)}k` : tv.toFixed(k === 'decode_b16_ms' ? 1 : 0)}
              </text>
            </g>
          )
        })}

        {showRef && refVal !== undefined && (
          <g>
            <line x1={ML} x2={W - MR} y1={yOf(refVal)} y2={yOf(refVal)} stroke="var(--ref)" strokeWidth="1.5" strokeDasharray="5 4" />
            <text x={ML + 8} y={yOf(refVal) + 14} textAnchor="start" fontSize="11" fill="var(--ink-3)" className="tnum">
              Ref · vLLM ({meta.fmt(refVal)})
            </text>
          </g>
        )}

        {areaD && <path d={areaD} fill="url(#evo-area)" />}
        {pathD && <path d={pathD} fill="none" stroke="var(--arc)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />}

        {pts.map((p, i) => {
          const cx = xOf(i)
          const cy = yOf(p.val)
          const isRej = p.ch.status === 'rejected'
          const isFocus = focusId === p.ch.id
          return (
            <g key={p.ch.id} style={{ cursor: 'pointer' }} onClick={() => onPick(p.ch.id)}>
              {isRej ? (
                <path
                  d={`M ${cx - 5} ${cy - 5} L ${cx + 5} ${cy + 5} M ${cx + 5} ${cy - 5} L ${cx - 5} ${cy + 5}`}
                  stroke="var(--rose)"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
              ) : (
                <circle
                  cx={cx}
                  cy={cy}
                  r={isFocus || p.ch.status === 'shipped' ? 6 : 4.5}
                  fill={p.ch.status === 'shipped' ? 'var(--arc)' : p.ch.status === 'pending' ? 'var(--amber)' : 'var(--panel)'}
                  stroke={p.ch.status === 'pending' ? 'var(--amber)' : 'var(--arc)'}
                  strokeWidth="2.4"
                />
              )}
              <text
                x={cx}
                y={cy - 11}
                textAnchor="middle"
                fontSize="11"
                fontWeight={p.ch.status === 'shipped' || isRej ? 620 : 500}
                fill={isRej ? 'var(--rose)' : 'var(--ink)'}
                className="tnum"
              >
                {k === 'tput_per_gpu' ? `${(p.val / 1000).toFixed(1)}k` : k === 'decode_b16_ms' ? `${p.val.toFixed(1)}ms` : num(p.val, 0)}
              </text>
              <text x={cx} y={H - 12} textAnchor="middle" fontSize="11.5" fill={isRej ? 'var(--rose)' : 'var(--ink-2)'} className="mono">
                {p.ch.version}
              </text>
            </g>
          )
        })}
      </svg>

      {firstKept && lastKept && firstKept !== lastKept && (
        <div className="row wrap gap-24" style={{ marginTop: 10, paddingTop: 12, borderTop: '1px solid var(--line)', fontSize: 13 }}>
          <div>
            <div className="label">Start ({firstKept.ch.version}) → Shipped ({lastKept.ch.version})</div>
            <div className="tnum" style={{ fontWeight: 600, fontSize: 16 }}>
              {meta.fmt(firstKept.val)} → {meta.fmt(lastKept.val)}
            </div>
          </div>
          <div>
            <div className="label">Net improvement</div>
            <div className="tnum good" style={{ fontWeight: 620, fontSize: 16 }}>
              {meta.better === 'down'
                ? `${(((lastKept.val - firstKept.val) / firstKept.val) * 100).toFixed(1)}%`
                : `+${(((lastKept.val - firstKept.val) / firstKept.val) * 100).toFixed(1)}%`}
            </div>
          </div>
          <div>
            <div className="label">Measured versions on disk</div>
            <div className="tnum" style={{ fontWeight: 600, fontSize: 16 }}>
              {firstKept.ch.version} → {lastKept.ch.version} ({deadEndCount} {deadEndCount === 1 ? 'regression' : 'regressions'} caught &amp; reverted)
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
