import { useState } from 'react'
import { Disclosure, Info, Seg } from './ui'
import rawData from '../data/aaSpeedBenchmarks.json'

export interface AaPromptRow {
  id: string
  label: string
  category: string
  category_label: string
  temperature: number
  prompt_tokens: number
  completion_tokens: number
  steps: number
  eff_tok_per_step: number | null
  step_ms: number | null
  ttft_ms: number | null
  e2e_s: number
  decode_s: number
  out_tok_s: number
  itl_tok_s: number
  e2e_tok_s: number
  finish_reason: string
}

export interface AaCategoryStat {
  key: string
  label: string
  n: number
  median_tok_s: number
  mean_tok_s: number
  min_tok_s: number | null
  max_tok_s: number | null
  median_ttft_ms: number | null
  mean_prompt_tokens: number
  mean_completion_tokens: number
  mean_eff_tok_per_step: number | null
  mean_step_ms: number | null
}

export interface AaSuite {
  id: string
  label: string
  subtitle: string
  n: number
  median_tok_s: number
  mean_tok_s: number
  p10_tok_s: number | null
  p90_tok_s: number | null
  min_tok_s: number | null
  max_tok_s: number | null
  median_itl_tok_s: number | null
  median_e2e_tok_s: number | null
  median_ttft_ms: number | null
  p90_ttft_ms: number | null
  mean_prompt_tokens: number
  total_output_tokens: number
  acceptance_length: number | null
  prefix_cache_hit_rate: number | null
  mean_step_ms: number | null
  categories: AaCategoryStat[]
  rows: AaPromptRow[]
}

export interface AaSpeedEntry {
  target_key: string
  related_target_keys?: string[]
  model: string
  revision: string
  setting: string
  hardware: string
  spec_decode: string
  measured_date: string
  worker_ready_s: number | null
  cupti_b1_step_ms: number
  h200_b1_floor_ms: number
  methodology: string
  suites: AaSuite[]
}

interface AaDataset {
  entries: AaSpeedEntry[]
}

const DATASET = rawData as unknown as AaDataset

export function findAaSpeed(targetKey: string): { entry: AaSpeedEntry; isSiblingBaseline: boolean } | null {
  const direct = DATASET.entries.find((e) => e.target_key === targetKey)
  if (direct) return { entry: direct, isSiblingBaseline: false }
  const related = DATASET.entries.find((e) => (e.related_target_keys ?? []).includes(targetKey))
  if (related) return { entry: related, isSiblingBaseline: true }
  return null
}

const CAT_COLORS: Record<string, string> = {
  math_reasoning: 'var(--arc)',
  coding: 'var(--violet)',
  structured_analysis: 'var(--amber)',
  technical_prose: 'var(--ref)',
  short_50tok: 'var(--arc)',
  medium_4ktok: 'var(--violet)',
}

function fmt1(v: number | null | undefined) {
  return v == null ? '—' : v.toFixed(1)
}

function fmt2(v: number | null | undefined) {
  return v == null ? '—' : v.toFixed(2)
}

export function SingleUserSpeedCard({ targetKey }: { targetKey: string }) {
  const match = findAaSpeed(targetKey)
  const [suiteId, setSuiteId] = useState<string>('aa_chat_t06')
  const [breakdown, setBreakdown] = useState<'category' | 'prompt'>('category')

  if (!match) return null
  const { entry, isSiblingBaseline } = match
  const stdSuite = entry.suites.find((s) => s.id === 'aa_chat_t06') ?? entry.suites[0]
  const greedySuite = entry.suites.find((s) => s.id === 'aa_greedy_t00')
  const scaleSuite = entry.suites.find((s) => s.id === 'length_scaling')
  const activeSuite = entry.suites.find((s) => s.id === suiteId) ?? stdSuite

  const showToggle = activeSuite.categories.length >= 2 && activeSuite.rows.length > activeSuite.categories.length
  const effectiveBreakdown = showToggle ? breakdown : 'prompt'
  const sortedRows = [...activeSuite.rows].sort((a, b) => b.out_tok_s - a.out_tok_s)
  const maxVal = Math.max(
    500,
    Math.ceil((Math.max(...activeSuite.rows.map((r) => r.out_tok_s), activeSuite.median_tok_s) + 15) / 100) * 100,
  )
  const ticks = Array.from({ length: Math.floor(maxVal / 100) + 1 }, (_, i) => i * 100)
  const allRows = entry.suites.flatMap((s) => s.rows.map((r) => ({ suiteLabel: s.label, ...r })))
  const shortCat = scaleSuite?.categories.find((c) => c.key === 'short_50tok')

  return (
    <div id="aa-speed" className="card" style={{ marginTop: 18, scrollMarginTop: 140 }}>
      <div className="row between wrap" style={{ alignItems: 'flex-start', gap: 16 }}>
        <div>
          <div className="row gap-8 wrap" style={{ marginBottom: 8 }}>
            <span className="pill arc">Artificial Analysis-style · c=1</span>
            <span className="pill outline">{entry.hardware}</span>
            <span className="pill outline mono">{entry.setting}</span>
            <span className="pill outline">{entry.spec_decode}</span>
            <span className="pill outline">0% prefix cache</span>
          </div>
          <h3 style={{ margin: '4px 0 4px', fontSize: 18, fontWeight: 580, letterSpacing: '-0.015em' }}>
            Single-user streaming output speed
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: 13.5, maxWidth: 740 }}>
            Sequential single-user (<span className="mono">c=1</span>) streaming <span className="mono">/v1/chat/completions</span> on{' '}
            <span className="mono">{entry.model}@{entry.revision}</span> with native EOS stopping and real draft verification.
          </p>
        </div>
        <div className="faint tnum" style={{ fontSize: 12.5, textAlign: 'right', whiteSpace: 'nowrap' }}>
          Measured {entry.measured_date}
          <br />
          24 streaming requests · 0 errors
        </div>
      </div>

      {isSiblingBaseline && (
        <div
          className="card inset"
          style={{
            marginTop: 14,
            padding: '10px 14px',
            borderRadius: 12,
            fontSize: 13,
            color: 'var(--ink-2)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            flexWrap: 'wrap',
          }}
        >
          <span>
            <b style={{ color: 'var(--ink)' }}>Baseline engine reference:</b> measured on starting{' '}
            <span className="mono">{entry.setting}</span> (<span className="mono">{entry.model}</span>, Oct-17 checkpoint) prior to 1214 climb optimizations.
          </span>
          <a
            href={`#/m/${encodeURIComponent(entry.target_key)}?s=aa-speed`}
            className="mono"
            style={{ color: 'var(--arc-ink)', fontWeight: 560, fontSize: 12.5, whiteSpace: 'nowrap' }}
          >
            View Oct-17 model →
          </a>
        </div>
      )}

      {/* 4 headline KPI tiles */}
      <div
        className="grid"
        style={{
          gridTemplateColumns: 'repeat(auto-fit, minmax(195px, 1fr))',
          gap: 12,
          marginTop: 18,
        }}
      >
        <div className="card inset stat" style={{ padding: '16px 18px', borderRadius: 14 }}>
          <div className="k">
            Median speed (temp=0.6)
            <Info text="Artificial Analysis output speed formula: completion_tokens / (t_end - t_first_token) across 16 diverse ~520-token prompts (max_tokens=1024)." />
          </div>
          <div className="v tnum">
            {fmt1(stdSuite.median_tok_s)}
            <small>tok/s</small>
          </div>
          <div className="ref tnum">
            <span>mean {fmt1(stdSuite.mean_tok_s)}</span>
            <span>·</span>
            <span>p10–p90 {fmt1(stdSuite.p10_tok_s)}–{fmt1(stdSuite.p90_tok_s)}</span>
          </div>
        </div>

        <div className="card inset stat" style={{ padding: '16px 18px', borderRadius: 14 }}>
          <div className="k">
            Greedy speed (temp=0.0)
            <Info text="Deterministic single-user decode across coding, math, structured analysis, and prose (1,024 output tokens each)." />
          </div>
          <div className="v tnum">
            {fmt1(greedySuite?.median_tok_s)}
            <small>tok/s</small>
          </div>
          <div className="ref tnum">
            <span>max {fmt1(greedySuite?.max_tok_s)} tok/s</span>
            <span>·</span>
            <span>AL {fmt2(greedySuite?.acceptance_length)}</span>
          </div>
        </div>

        <div className="card inset stat" style={{ padding: '16px 18px', borderRadius: 14 }}>
          <div className="k">
            Median TTFT
            <Info text="Time to first streamed token at c=1 with 0% prefix-cache overlap across prompts." />
          </div>
          <div className="v tnum">
            {stdSuite.median_ttft_ms != null ? Math.round(stdSuite.median_ttft_ms) : '—'}
            <small>ms</small>
          </div>
          <div className="ref tnum">
            <span>~{Math.round(stdSuite.mean_prompt_tokens)} in</span>
            {shortCat?.median_ttft_ms != null && (
              <>
                <span>·</span>
                <span>{Math.round(shortCat.median_ttft_ms)} ms @ 30 in</span>
              </>
            )}
          </div>
        </div>

        <div className="card inset stat" style={{ padding: '16px 18px', borderRadius: 14 }}>
          <div className="k">
            Real DSpark acceptance
            <Info text="Measured directly from Resin Prometheus counters (1 + resin:spec_accepted_tokens / resin:spec_verify_rows), no forced acceptance." />
          </div>
          <div className="v tnum">
            {fmt2(stdSuite.acceptance_length)}
            <small>tok/step</small>
          </div>
          <div className="ref tnum">
            <span>~{fmt2(stdSuite.mean_step_ms)} ms/step wall</span>
            <span>·</span>
            <span>CUPTI {entry.cupti_b1_step_ms} ms</span>
          </div>
        </div>
      </div>

      <div className="hr" />

      {/* Controls */}
      <div className="row between wrap" style={{ gap: 12, marginBottom: 14 }}>
        <Seg
          size="sm"
          value={activeSuite.id}
          onChange={(v) => setSuiteId(v)}
          options={entry.suites.map((s) => ({ value: s.id, label: `${s.label} (${s.n})` }))}
        />
        {showToggle && (
          <Seg
            size="sm"
            value={effectiveBreakdown}
            onChange={setBreakdown}
            options={[
              { value: 'category', label: 'By category' },
              { value: 'prompt', label: `All ${activeSuite.n} prompts` },
            ]}
          />
        )}
      </div>
      <div className="faint" style={{ fontSize: 12.5, marginBottom: 14 }}>
        {activeSuite.subtitle}
        {activeSuite.acceptance_length != null && (
          <>
            {' '}· Real acceptance <b className="tnum" style={{ color: 'var(--ink-2)' }}>{activeSuite.acceptance_length.toFixed(3)} tok/step</b>
          </>
        )}
        {activeSuite.mean_step_ms != null && (
          <>
            {' '}· Mean decode step <b className="tnum" style={{ color: 'var(--ink-2)' }}>{activeSuite.mean_step_ms.toFixed(2)} ms</b>
          </>
        )}
      </div>

      {/* Horizontal bar visualization */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {effectiveBreakdown === 'category'
          ? activeSuite.categories.map((cat) => {
              const barPct = Math.min(100, (cat.median_tok_s / maxVal) * 100)
              const minPct = cat.min_tok_s != null ? Math.min(100, (cat.min_tok_s / maxVal) * 100) : null
              const maxPct = cat.max_tok_s != null ? Math.min(100, (cat.max_tok_s / maxVal) * 100) : null
              const medPct = Math.min(100, (activeSuite.median_tok_s / maxVal) * 100)
              const color = CAT_COLORS[cat.key] ?? 'var(--arc)'
              return (
                <div
                  key={cat.key}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'minmax(150px, 195px) minmax(160px, 1fr) minmax(160px, 210px)',
                    alignItems: 'center',
                    gap: 14,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 560, fontSize: 13.5, color: 'var(--ink)' }}>{cat.label}</div>
                    <div className="faint tnum" style={{ fontSize: 11.5 }}>
                      n={cat.n} · TTFT {cat.median_ttft_ms != null ? `${Math.round(cat.median_ttft_ms)} ms` : '—'}
                    </div>
                  </div>
                  <div style={{ position: 'relative', height: 26, background: 'var(--sunk)', borderRadius: 7 }}>
                    {ticks.slice(1, -1).map((tk) => (
                      <div
                        key={tk}
                        style={{
                          position: 'absolute',
                          top: 0,
                          bottom: 0,
                          left: `${(tk / maxVal) * 100}%`,
                          width: 1,
                          background: 'var(--grid)',
                        }}
                      />
                    ))}
                    <div
                      style={{
                        position: 'absolute',
                        top: 3,
                        bottom: 3,
                        left: 0,
                        width: `${barPct}%`,
                        background: color,
                        opacity: 0.85,
                        borderRadius: 5,
                        transition: 'width 0.25s ease',
                      }}
                    />
                    {minPct != null && maxPct != null && maxPct > minPct + 0.5 && (
                      <div
                        title={`Range: ${fmt1(cat.min_tok_s)} – ${fmt1(cat.max_tok_s)} tok/s`}
                        style={{
                          position: 'absolute',
                          top: '50%',
                          left: `${minPct}%`,
                          width: `${Math.max(0.5, maxPct - minPct)}%`,
                          height: 2,
                          marginTop: -1,
                          background: 'var(--ink)',
                          opacity: 0.65,
                        }}
                      >
                        <span style={{ position: 'absolute', left: 0, top: -4, width: 1.5, height: 10, background: 'var(--ink)' }} />
                        <span style={{ position: 'absolute', right: 0, top: -4, width: 1.5, height: 10, background: 'var(--ink)' }} />
                      </div>
                    )}
                    <div
                      title={`Suite median: ${fmt1(activeSuite.median_tok_s)} tok/s`}
                      style={{
                        position: 'absolute',
                        top: -2,
                        bottom: -2,
                        left: `${medPct}%`,
                        borderLeft: '1.5px dashed var(--ink-3)',
                        pointerEvents: 'none',
                      }}
                    />
                  </div>
                  <div className="tnum" style={{ textAlign: 'right', fontSize: 13 }}>
                    <b style={{ color: 'var(--ink)', fontWeight: 620 }}>{fmt1(cat.median_tok_s)}</b>{' '}
                    <span className="faint">tok/s</span>
                    <div className="faint" style={{ fontSize: 11.5 }}>
                      {cat.min_tok_s != null && cat.max_tok_s != null ? `${fmt1(cat.min_tok_s)}–${fmt1(cat.max_tok_s)}` : ''}
                      {cat.mean_eff_tok_per_step != null ? ` · ~${cat.mean_eff_tok_per_step.toFixed(1)} tok/step` : ''}
                    </div>
                  </div>
                </div>
              )
            })
          : sortedRows.map((row) => {
              const barPct = Math.min(100, (row.out_tok_s / maxVal) * 100)
              const medPct = Math.min(100, (activeSuite.median_tok_s / maxVal) * 100)
              const color = CAT_COLORS[row.category] ?? 'var(--arc)'
              return (
                <div
                  key={row.id}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'minmax(160px, 240px) minmax(150px, 1fr) minmax(150px, 195px)',
                    alignItems: 'center',
                    gap: 12,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontWeight: 520,
                        fontSize: 13,
                        color: 'var(--ink)',
                        whiteSpace: 'nowrap',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                      }}
                      title={row.label}
                    >
                      {row.label}
                    </div>
                    <div className="faint tnum" style={{ fontSize: 11.5 }}>
                      {row.category_label} · {row.prompt_tokens}→{row.completion_tokens} tok
                    </div>
                  </div>
                  <div style={{ position: 'relative', height: 20, background: 'var(--sunk)', borderRadius: 6 }}>
                    {ticks.slice(1, -1).map((tk) => (
                      <div
                        key={tk}
                        style={{
                          position: 'absolute',
                          top: 0,
                          bottom: 0,
                          left: `${(tk / maxVal) * 100}%`,
                          width: 1,
                          background: 'var(--grid)',
                        }}
                      />
                    ))}
                    <div
                      style={{
                        position: 'absolute',
                        top: 2,
                        bottom: 2,
                        left: 0,
                        width: `${barPct}%`,
                        background: color,
                        opacity: 0.85,
                        borderRadius: 4,
                      }}
                    />
                    <div
                      style={{
                        position: 'absolute',
                        top: -2,
                        bottom: -2,
                        left: `${medPct}%`,
                        borderLeft: '1.5px dashed var(--ink-3)',
                        pointerEvents: 'none',
                      }}
                    />
                  </div>
                  <div className="tnum" style={{ textAlign: 'right', fontSize: 12.5 }}>
                    <b style={{ color: 'var(--ink)', fontWeight: 600 }}>{fmt1(row.out_tok_s)}</b>{' '}
                    <span className="faint">tok/s</span>
                    <span className="faint" style={{ fontSize: 11.5, marginLeft: 8 }}>
                      {row.eff_tok_per_step != null ? `${row.eff_tok_per_step.toFixed(1)}/st` : ''}
                      {row.step_ms != null ? ` · ${row.step_ms.toFixed(1)}ms` : ''}
                    </span>
                  </div>
                </div>
              )
            })}

        {/* Axis scale labels */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns:
              effectiveBreakdown === 'category'
                ? 'minmax(150px, 195px) minmax(160px, 1fr) minmax(160px, 210px)'
                : 'minmax(160px, 240px) minmax(150px, 1fr) minmax(150px, 195px)',
            gap: effectiveBreakdown === 'category' ? 14 : 12,
            marginTop: 2,
          }}
        >
          <div className="faint" style={{ fontSize: 11.5 }}>
            Dashed line = suite median ({fmt1(activeSuite.median_tok_s)} tok/s)
          </div>
          <div style={{ position: 'relative', height: 16 }}>
            {ticks.map((tk) => (
              <span
                key={tk}
                className="faint tnum"
                style={{
                  position: 'absolute',
                  left: `${(tk / maxVal) * 100}%`,
                  transform: tk === 0 ? 'none' : tk === maxVal ? 'translateX(-100%)' : 'translateX(-50%)',
                  fontSize: 11,
                }}
              >
                {tk}
              </span>
            ))}
          </div>
          <div className="faint" style={{ fontSize: 11, textAlign: 'right' }}>
            Output tok/s (AA formula)
          </div>
        </div>
      </div>

      <div className="hr" />

      <Disclosure summary={<span className="muted">Full per-prompt measurements ({allRows.length} requests)</span>}>
        <div style={{ overflowX: 'auto' }}>
          <table className="tbl">
            <thead>
              <tr>
                <th>Prompt</th>
                <th style={{ textAlign: 'left' }}>Suite</th>
                <th style={{ textAlign: 'left' }}>Category</th>
                <th>In</th>
                <th>Out</th>
                <th>Steps</th>
                <th>Tok/step</th>
                <th>Step ms</th>
                <th>TTFT</th>
                <th>Out tok/s</th>
              </tr>
            </thead>
            <tbody>
              {allRows.map((r) => (
                <tr key={r.id}>
                  <td style={{ fontWeight: 500 }}>{r.label}</td>
                  <td style={{ textAlign: 'left' }} className="faint">{r.suiteLabel}</td>
                  <td style={{ textAlign: 'left' }} className="muted">{r.category_label}</td>
                  <td>{r.prompt_tokens}</td>
                  <td>{r.completion_tokens}</td>
                  <td>{r.steps}</td>
                  <td>{r.eff_tok_per_step != null ? r.eff_tok_per_step.toFixed(2) : '—'}</td>
                  <td>{r.step_ms != null ? `${r.step_ms.toFixed(2)} ms` : '—'}</td>
                  <td>{r.ttft_ms != null ? `${Math.round(r.ttft_ms)} ms` : '—'}</td>
                  <td style={{ fontWeight: 600 }}>{r.out_tok_s.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Disclosure>

      <div className="note" style={{ marginTop: 12 }}>
        {entry.methodology} Decode step latency stays flat at ~{fmt1(stdSuite.mean_step_ms)} ms/step across tasks (vs{' '}
        {entry.cupti_b1_step_ms} ms CUPTI <span className="mono">b=1</span> and {entry.h200_b1_floor_ms} ms H200 roofline floor),
        so per-task speed (282–475 tok/s) tracks real draft acceptance (2.65–4.36 tok/step).
      </div>
    </div>
  )
}
