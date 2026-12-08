import { useEffect, useMemo, useState } from 'react'
import { Info, Seg, Skeleton } from './ui'
import { ms, num } from '../lib/format'
import type { ForwardPassData, OpBlock, PassBreakdown } from '../lib/model'

/**
 * High-level Nsight-style forward-pass timeline:
 * Shows Decode (b=1, b=16) and Prefill time chunks side by side as proportional operator blocks,
 * with interactive kernel inspection, optional Start-vs-Current comparison, and a plain-language
 * diagnosis of why performance sits where it is today.
 */
export function ForwardPassTimeline({ data, loading }: { data?: ForwardPassData; loading?: boolean }) {
  const variants = data?.variants ?? []
  const [varId, setVarId] = useState('')
  const [selectedPassId, setSelectedPassId] = useState('decode_b1')
  const [selectedOpId, setSelectedOpId] = useState<string | null>(null)
  const [compareStart, setCompareStart] = useState(true)

  useEffect(() => {
    if (variants.length && !variants.some((v) => v.id === varId)) {
      setVarId(variants[0].id)
    }
  }, [variants, varId])

  const variant = variants.find((v) => v.id === varId) ?? variants[0]
  const startVariant = variants.find((v) => v.id === 'start')
  const canCompare = !!startVariant && variant?.id !== 'start'

  const passes = variant?.passes ?? []
  useEffect(() => {
    if (passes.length && !passes.some((p) => p.id === selectedPassId)) {
      setSelectedPassId(passes[0].id)
    }
  }, [passes, selectedPassId])

  const activePass = passes.find((p) => p.id === selectedPassId) ?? passes[0]

  useEffect(() => {
    if (activePass?.blocks.length) {
      if (!selectedOpId || !activePass.blocks.some((b) => b.id === selectedOpId)) {
        setSelectedOpId(activePass.blocks[0].id)
      }
    }
  }, [activePass?.id, activePass?.source_tag])

  // Categories actually present across the current variant's passes
  const presentCats = useMemo(() => {
    const seen = new Set<string>()
    for (const p of passes) for (const b of p.blocks) seen.add(b.id)
    return (data?.categories ?? []).filter((c) => seen.has(c.id))
  }, [data?.categories, passes])

  if (loading && !data) return <Skeleton h={300} />
  if (!variant || !passes.length) return null

  const activeBlock: OpBlock | undefined =
    activePass?.blocks.find((b) => b.id === selectedOpId) ?? activePass?.blocks[0]

  const startPass = canCompare ? startVariant?.passes.find((p) => p.id === activePass?.id) : undefined
  const startBlock = startPass?.blocks.find((b) => b.id === activeBlock?.id)

  return (
    <div className="card" style={{ marginBottom: 16 }}>
      <div className="row between wrap" style={{ gap: 16, alignItems: 'flex-start' }}>
        <div>
          <div className="eyebrow" style={{ color: 'var(--arc-ink)' }}>Forward-pass profiler · CUPTI timeline</div>
          <h3 style={{ fontSize: 20, marginTop: 4 }}>Where every millisecond of Decode and Prefill goes</h3>
          <p className="muted" style={{ margin: '4px 0 0', fontSize: 13, maxWidth: 680 }}>
            Measured GPU time divided into operator blocks side by side — like an Nsight Systems pass summary. Click any block to inspect its CUDA/Triton kernels and why performance is where it is today.
          </p>
        </div>
        <div className="row wrap gap-8" style={{ alignItems: 'center' }}>
          {variants.length > 1 && (
            <Seg
              size="sm"
              value={variant.id}
              onChange={setVarId}
              options={variants.map((v) => ({
                value: v.id,
                label: v.id === 'best' ? 'Fastest' : v.id === 'merged' ? 'Merged' : v.id === 'compiled' ? 'Compiled' : v.id === 'start' ? 'Start' : v.label,
              }))}
            />
          )}
          {canCompare && (
            <button
              className={`btn ${compareStart ? '' : 'ghost'}`}
              style={{ height: 30, fontSize: 12.5, padding: '0 11px', borderColor: compareStart ? 'var(--arc)' : 'var(--line)' }}
              onClick={() => setCompareStart((v) => !v)}
            >
              {compareStart ? 'Comparing vs start' : 'Compare vs start'}
            </button>
          )}
        </div>
      </div>

      {/* Category color legend (interactive filter/focus across all pass bars) */}
      <div className="row wrap gap-8" style={{ marginTop: 18 }}>
        {presentCats.map((c) => {
          const on = selectedOpId === c.id
          return (
            <button
              key={c.id}
              onClick={() => setSelectedOpId(c.id)}
              className="chip"
              style={{
                cursor: 'pointer',
                border: on ? `1px solid ${c.color}` : '1px solid transparent',
                background: on ? 'var(--panel-2)' : 'var(--sunk)',
                color: on ? 'var(--ink)' : 'var(--ink-2)',
              }}
            >
              <span style={{ width: 9, height: 9, borderRadius: 3, background: c.color, flex: 'none' }} />
              {c.name}
            </button>
          )
        })}
      </div>

      {/* Side-by-side Nsight block bars for EVERY measured pass (Decode b=1, Decode b=16, Prefill) */}
      <div className="stack gap-16" style={{ marginTop: 20 }}>
        {passes.map((ps) => {
          const base = canCompare && compareStart ? startVariant?.passes.find((x) => x.id === ps.id) : undefined
          const isSel = ps.id === activePass?.id
          const diffTokens = ps.kind === 'prefill' && !!base?.tokens && !!ps.tokens && base.tokens !== ps.tokens
          const diffTps =
            ps.kind === 'decode' &&
            !!base?.tokens_per_step &&
            !!ps.tokens_per_step &&
            Math.max(base.tokens_per_step, ps.tokens_per_step) / Math.min(base.tokens_per_step, ps.tokens_per_step) > 1.25
          let deltaVal: number | undefined
          let deltaSuffix = 'vs start'
          if (base && base.wall_ms && ps.wall_ms) {
            if (diffTokens) {
              const curRate = ps.wall_ms / ps.tokens!
              const baseRate = base.wall_ms / base.tokens!
              deltaVal = ((curRate - baseRate) / baseRate) * 100
              deltaSuffix = 'ms/tok vs start'
            } else if (diffTps) {
              const curRate = ps.wall_ms / ps.tokens_per_step!
              const baseRate = base.wall_ms / base.tokens_per_step!
              deltaVal = ((curRate - baseRate) / baseRate) * 100
              deltaSuffix = 'ms/tok vs start'
            } else {
              deltaVal = ((ps.wall_ms - base.wall_ms) / base.wall_ms) * 100
            }
          }
          const curMetric = diffTokens && ps.wall_ms ? ps.wall_ms / (ps.tokens! / 1000) : diffTps && ps.wall_ms ? ps.wall_ms / ps.tokens_per_step! : (ps.wall_ms ?? 0)
          const baseMetric = diffTokens && base?.wall_ms ? base.wall_ms / (base.tokens! / 1000) : diffTps && base?.wall_ms ? base.wall_ms / base.tokens_per_step! : (base?.wall_ms ?? 0)
          const maxMetric = Math.max(curMetric, baseMetric, 0.001)
          const curScale = base && baseMetric > 0 && curMetric > 0 ? Math.min(1, curMetric / maxMetric) : 1
          const baseScale = base && baseMetric > 0 && curMetric > 0 ? Math.min(1, baseMetric / maxMetric) : 1

          return (
            <div
              key={ps.id}
              onClick={() => setSelectedPassId(ps.id)}
              style={{
                padding: '14px 16px',
                borderRadius: 14,
                background: isSel ? 'var(--panel-2)' : 'transparent',
                border: isSel ? '1px solid var(--line-2)' : '1px solid var(--line)',
                cursor: 'pointer',
                transition: 'border-color 0.15s, background 0.15s',
              }}
            >
              <div className="row between wrap" style={{ gap: 12, marginBottom: 10 }}>
                <div className="row gap-12" style={{ alignItems: 'baseline' }}>
                  <span style={{ fontWeight: 620, fontSize: 14.5 }}>{ps.title}</span>
                  <span className="faint" style={{ fontSize: 12.5 }}>{ps.subtitle}</span>
                  {ps.total_calls > 0 && <span className="faint" style={{ fontSize: 12 }}>{num(ps.total_calls)} launches</span>}
                </div>
                <div className="row gap-12" style={{ alignItems: 'baseline' }}>
                  <span className="tnum" style={{ fontSize: 19, fontWeight: 600, letterSpacing: '-0.02em' }}>
                    {ms(ps.wall_ms ?? undefined)}
                  </span>
                  {diffTokens && ps.wall_ms && ps.tokens && (
                    <span className="faint tnum" style={{ fontSize: 12 }}>({(ps.wall_ms / (ps.tokens / 1000)).toFixed(1)} ms/1K tok)</span>
                  )}
                  {ps.v15_wall_ms !== undefined && (
                    <span className="pill arc" style={{ height: 22, fontSize: 11.5 }}>
                      v15 official: {ms(ps.v15_wall_ms)}
                      {ps.v15_tokens_per_step ? ` · ${ps.v15_tokens_per_step} tok/step` : ps.v15_tokens ? ` · ${num(ps.v15_tokens)} tok` : ''}
                    </span>
                  )}
                  {deltaVal !== undefined && Math.abs(deltaVal) >= 1 && (
                    <span className={`delta ${deltaVal < 0 ? 'up' : 'down'}`}>
                      {deltaVal > 0 ? '+' : ''}{deltaVal.toFixed(1)}% {deltaSuffix}
                    </span>
                  )}
                </div>
              </div>

              {/* Current forward-pass proportional block track */}
              <NsightBar
                blocks={ps.blocks}
                scale={curScale}
                selectedOpId={selectedOpId}
                height={38}
                onSelectOp={(opId) => {
                  setSelectedPassId(ps.id)
                  setSelectedOpId(opId)
                }}
              />

              {/* Optional baseline start bar directly beneath for visual shrinkage comparison */}
              {base && base.blocks.length > 0 && (
                <div style={{ marginTop: 8 }}>
                  <div className="row between" style={{ fontSize: 11.5, color: 'var(--ink-3)', marginBottom: 4 }}>
                    <span>
                      Starting engine ({base.source_tag}
                      {diffTokens && base.tokens ? ` · ${num(base.tokens)} tok` : diffTps && base.tokens_per_step ? ` · ${base.tokens_per_step} tok/step` : ''})
                    </span>
                    <span className="tnum">
                      {ms(base.wall_ms ?? undefined)}
                      {diffTokens && base.wall_ms && base.tokens ? ` · ${(base.wall_ms / (base.tokens / 1000)).toFixed(1)} ms/1K tok` : ''}
                    </span>
                  </div>
                  <NsightBar
                    blocks={base.blocks}
                    scale={baseScale}
                    selectedOpId={selectedOpId}
                    height={16}
                    muted
                    onSelectOp={(opId) => {
                      setSelectedPassId(ps.id)
                      setSelectedOpId(opId)
                    }}
                  />
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* Selected Pass + Selected Op Block Inspector + "Why performance is here today" */}
      {activePass && activeBlock && (
        <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 1.15fr) minmax(0, 1fr)', gap: 16, marginTop: 18, alignItems: 'start' }}>
          {/* Selected Op Block & Top Kernels */}
          <div className="card inset" style={{ padding: 18 }}>
            <div className="row between wrap" style={{ gap: 10 }}>
              <div className="row gap-8">
                <span style={{ width: 11, height: 11, borderRadius: 3, background: activeBlock.color }} />
                <span style={{ fontWeight: 620, fontSize: 15 }}>{activeBlock.name}</span>
                <span className="faint" style={{ fontSize: 12.5 }}>in {activePass.title}</span>
              </div>
              <div className="row gap-12 tnum" style={{ fontSize: 13.5 }}>
                <b>{ms(activeBlock.ms)}</b>
                <span className="faint">{Math.round(activeBlock.share * 100)}% of pass</span>
                {activeBlock.calls > 0 && <span className="faint">{num(activeBlock.calls)} calls</span>}
              </div>
            </div>
            <p className="muted" style={{ fontSize: 12.5, margin: '6px 0 0' }}>{activeBlock.about}</p>
            {startBlock && (
              <div className="faint" style={{ fontSize: 12, marginTop: 6 }}>
                Start baseline: <b style={{ color: 'var(--ink-2)' }}>{ms(startBlock.ms)}</b> ({Math.round(startBlock.share * 100)}%)
                {startBlock.ms > 0 && (
                  <>
                    {' · '}
                    <span className={activeBlock.ms <= startBlock.ms ? 'good' : 'bad'}>
                      {activeBlock.ms <= startBlock.ms ? '' : '+'}
                      {(((activeBlock.ms - startBlock.ms) / startBlock.ms) * 100).toFixed(0)}%
                    </span>
                  </>
                )}
              </div>
            )}

            {activeBlock.top_kernels.length > 0 && (
              <div className="stack gap-8" style={{ marginTop: 14 }}>
                <div className="label">Top measured GPU kernels in this block</div>
                {activeBlock.top_kernels.map((k, idx) => {
                  const mx = Math.max(...activeBlock.top_kernels.map((x) => x.ms), 0.001)
                  return (
                    <div key={`${k.name}-${idx}`}>
                      <div className="row between" style={{ fontSize: 12, gap: 12 }}>
                        <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', color: 'var(--ink)' }} title={k.raw_name}>
                          {k.name}
                        </span>
                        <span className="tnum faint" style={{ flex: 'none' }}>
                          <b style={{ color: 'var(--ink)' }}>{k.ms >= 1 ? `${k.ms.toFixed(2)} ms` : `${num(k.us, 0)} µs`}</b>
                          {k.calls > 0 ? ` · ${k.calls}×` : ''}
                        </span>
                      </div>
                      <div className="bar-track" style={{ height: 6, marginTop: 4 }}>
                        <div className="bar-fill" style={{ width: `${(k.ms / mx) * 100}%`, background: activeBlock.color }} />
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Why performance is where it is today */}
          <div className="card inset" style={{ padding: 18 }}>
            <div className="row gap-8">
              <h4 style={{ color: 'var(--ink)', fontSize: 14 }}>Why performance is here today</h4>
              <Info text="Derived strictly from the measured CUPTI kernel timings and launch counts for this pass." />
            </div>
            <div className="stack gap-10" style={{ marginTop: 12 }}>
              {activePass.diagnosis.map((line, i) => (
                <div key={i} className="row gap-8" style={{ alignItems: 'flex-start', fontSize: 13, lineHeight: 1.5, color: 'var(--ink-2)' }}>
                  <span style={{ width: 6, height: 6, borderRadius: 99, background: i === 0 ? 'var(--arc)' : 'var(--ink-3)', marginTop: 7, flex: 'none' }} />
                  <span>{line}</span>
                </div>
              ))}
            </div>
            <div className="hr" style={{ margin: '14px 0' }} />
            <div className="row wrap gap-16" style={{ fontSize: 12 }}>
              <div>
                <div className="label">Wall time</div>
                <div className="tnum" style={{ fontWeight: 600 }}>{ms(activePass.wall_ms ?? undefined)}</div>
              </div>
              {activePass.gpu_busy_ms !== null && (
                <div>
                  <div className="label">GPU kernel sum</div>
                  <div className="tnum" style={{ fontWeight: 600 }}>{ms(activePass.gpu_busy_ms)}</div>
                </div>
              )}
              <div>
                <div className="label">CPU gap</div>
                <div className="tnum" style={{ fontWeight: 600 }}>{ms(activePass.host_gap_ms)}</div>
              </div>
              <div>
                <div className="label">Source</div>
                <div className="mono">{activePass.source_tag}</div>
              </div>
            </div>
            {activePass.source_note && <div className="note" style={{ marginTop: 10 }}>{activePass.source_note}</div>}
          </div>
        </div>
      )}
    </div>
  )
}

function NsightBar({
  blocks,
  scale,
  selectedOpId,
  height,
  muted,
  onSelectOp,
}: {
  blocks: OpBlock[]
  scale: number
  selectedOpId: string | null
  height: number
  muted?: boolean
  onSelectOp: (opId: string) => void
}) {
  return (
    <div style={{ width: '100%', background: 'var(--sunk)', borderRadius: 9, padding: 2 }}>
      <div
        className="row"
        style={{
          width: `${Math.max(4, scale * 100)}%`,
          height,
          gap: 2,
          borderRadius: 7,
          overflow: 'hidden',
          transition: 'width 0.3s ease',
        }}
      >
        {blocks.map((b) => {
          const pctW = Math.max(0.5, b.share * 100)
          const sel = selectedOpId === b.id
          const showLabel = !muted && b.share >= 0.11
          const showShort = !muted && !showLabel && b.share >= 0.06
          return (
            <button
              key={b.id}
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                onSelectOp(b.id)
              }}
              title={`${b.name}: ${ms(b.ms)} (${Math.round(b.share * 100)}%)${b.calls ? ` · ${b.calls} calls` : ''}`}
              style={{
                width: `${pctW}%`,
                height: '100%',
                border: 0,
                padding: showLabel || showShort ? '0 8px' : 0,
                background: b.color,
                opacity: muted ? 0.45 : selectedOpId && !sel ? 0.58 : 0.96,
                color: '#fff',
                fontSize: 11.5,
                fontWeight: 600,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 6,
                overflow: 'hidden',
                whiteSpace: 'nowrap',
                cursor: 'pointer',
                borderRadius: 5,
                outline: sel && !muted ? '2px solid var(--ink)' : 'none',
                outlineOffset: -2,
                transition: 'opacity 0.15s',
              }}
            >
              {showLabel && (
                <>
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{b.short}</span>
                  <span className="tnum" style={{ opacity: 0.9 }}>{Math.round(b.share * 100)}%</span>
                </>
              )}
              {showShort && <span className="tnum">{Math.round(b.share * 100)}%</span>}
            </button>
          )
        })}
      </div>
    </div>
  )
}
