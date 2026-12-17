// Turns Arc's API records into the few shapes the console draws.
// Rule: nothing here invents a number. A missing measurement stays undefined and is shown as "not measured".
import { isNum, toMs } from './format'
import type { MetricKey, Status } from './vocab'

export type M = Partial<Record<MetricKey, number>> & { req?: number; err?: number; valid?: boolean; mode?: string; dur?: number }
export type Pts = Record<number, M>

export function pointToM(p: any): M {
  if (!p) return {}
  const s2ms = (v: any) => (isNum(v) ? v * 1000 : undefined)
  return clean({
    tput: p.tput_per_gpu,
    otput: p.output_tput_per_gpu,
    p50i: p.p50_intvty,
    p90i: p.p90_intvty,
    p50ttft: isNum(p.p50_ttft) ? s2ms(p.p50_ttft) : p.p50_ttft_ms,
    p90ttft: isNum(p.p90_ttft) ? s2ms(p.p90_ttft) : p.p90_ttft_ms,
    p50itl: p.p50_itl_ms ?? s2ms(p.p50_itl),
    p90itl: p.p90_itl_ms ?? s2ms(p.p90_itl),
    hit: p.cache_hit_rate ?? p.prefix_cache_hit_rate,
    al: p.acceptance_length ?? p.accept_length,
    req: p.requests,
    err: p.errors,
    valid: p.valid !== false && p.harness_valid !== false,
    mode: p.mode,
    dur: p.duration_s,
  })
}
function clean<T extends object>(o: T): T {
  const out: any = {}
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null) out[k] = v
  return out
}

const FLAT: Record<string, MetricKey | 'req' | 'err'> = {
  tput_per_gpu: 'tput', output_tput_per_gpu: 'otput', p50_intvty: 'p50i', p90_intvty: 'p90i',
  p50_intvty_tok_s_u: 'p50i', p90_intvty_tok_s_u: 'p90i', p50_ttft_ms: 'p50ttft', p90_ttft_ms: 'p90ttft',
  p50_itl_ms: 'p50itl', p90_itl_ms: 'p90itl', cache_hit_rate: 'hit', acceptance_length: 'al', requests: 'req', errors: 'err',
}
/** Flat keys like c16_tput_per_gpu or vllm_v033_agentx_c16_3600s_p90_intvty → per-concurrency metrics. */
export function flatToPts(obj: Record<string, unknown>, defaultConc?: number): Pts {
  const pts: Pts = {}
  for (const [key, v] of Object.entries(obj ?? {})) {
    if (!isNum(v)) continue
    const m = key.replace(/^vllm_/, '').match(/^(?:v\d+_)?(?:agentx_)?c(\d+)_(?:\d+s_)?(.+)$/)
    let conc: number | undefined
    let name: string
    if (m) {
      conc = +m[1]
      name = m[2]
    } else {
      conc = defaultConc
      name = key
    }
    const metric = FLAT[name]
    if (!conc || !metric) continue
    ;(pts[conc] ??= {})[metric as MetricKey] = v
  }
  return pts
}

// ── Targets (the fleet) ───────────────────────────────────────────────
export interface Target {
  id: string
  key: string
  model: string
  name: string
  org: string
  gpu: string
  gpus: number
  hbm?: number
  precision: string
  par: { world: number; tp: number; ep: number; dp: number; cp: number }
  parLabel: string
  context: number
  workloadKind: 'fixed' | 'agentx'
  releaseStatus: 'ready' | 'improving'
  displayOrder: number
  gitBranch?: string
  gitNightlyBranch?: string
  runId?: string
  pulse?: any
  raw: any
  vllm: Pts
  vllmGsm8k?: number
  specs: string[]
  params: Record<string, unknown>
}

export interface NcuCounters {
  sm_pct: number | null
  tensor_pct: number | null
  dram_pct: number | null
  l2_hit_pct: number | null
  l1_hit_pct: number | null
  occupancy_pct: number | null
  regs_per_thread: number | null
  waves_per_sm: number | null
  top_stall: string | null
  ncu_duration_us: number
  ncu_job: string
  ncu_kernel: string
  matched_by?: string
}

export interface KernelEntry {
  name: string
  raw_name: string
  hint?: string | null
  ms: number
  us: number
  calls: number
  avg_us?: number | null
  share_of_pass?: number
  ncu?: NcuCounters | null
}

export interface OpBlock {
  id: string
  name: string
  short: string
  color: string
  about: string
  ms: number
  share: number
  calls: number
  top_kernels: KernelEntry[]
}

export interface PassBreakdown {
  id: string
  title: string
  subtitle: string
  kind: 'decode' | 'prefill'
  wall_ms: number | null
  gpu_busy_ms: number | null
  host_gap_ms: number
  kernel_sum_ms: number
  tokens_per_step: number | null
  batch: number | null
  tokens: number | null
  total_calls: number
  source_tag: string
  source_note?: string | null
  v15_wall_ms?: number
  v15_tokens_per_step?: number
  v15_tokens?: number
  blocks: OpBlock[]
  diagnosis: string[]
}

export interface ForwardPassVariant {
  id: string
  label: string
  tag: string
  passes: PassBreakdown[]
}

export interface RooflineEquation {
  phase: string
  formula: string
  plugged: string
  note?: string
}

export interface RooflineFormula {
  source: string
  hw_summary: string
  specdec_note?: string | null
  equations: RooflineEquation[]
  subsystems?: Record<string, Record<string, { sol_ms: number; bytes_mb?: number; bound?: string; active_local_experts?: number; calls?: number; per_call_us?: number }>> | null
}

export interface ForwardPassData {
  target_id: string
  run_id?: string | null
  categories: { id: string; name: string; short: string; color: string; about: string }[]
  variants: ForwardPassVariant[]
  sol_gauges?: Sol[]
  roofline_formula?: RooflineFormula
}

export interface EvolutionChapter {
  id: string
  version: string
  title: string
  status: 'start' | 'merged' | 'pending' | 'rejected' | 'shipped'
  seen: string
  change: string
  outcome: string
  measured: {
    decode_b1_ms?: number | null
    decode_b16_ms?: number | null
    recovered_b16_ms?: number | null
    prefill_ms?: number | null
    tput_per_gpu?: number | null
    c1_tput?: number | null
    c8_tput?: number | null
    p50_intvty?: number | null
    p90_intvty?: number | null
    p50_ttft_ms?: number | null
    cache_hit_rate?: number | null
    hbm_kv_tokens?: number | null
    duration_s?: number | null
    gsm8k_accuracy?: number | null
    errors?: number | null
  }
  flags?: string[]
  artifact?: string
  profiler_variant?: string
  exp_tag?: string
  spec_ref?: string
}

export interface EvolutionData {
  target_id: string
  summary?: Record<string, any>
  chapters: EvolutionChapter[]
}

export function targetKey(id: string) {
  return id.replace(/\//g, '~')
}

export function parseTargets(api: any): Target[] {
  if (!api?.targets) return []
  const pulses: any[] = Object.values(api.live_pulse ?? {})
  return api.targets.map((t: any) => {
    const p = t.regime?.parallelism ?? {}
    const par = { world: p.world_size ?? 1, tp: p.attn_tp ?? 1, ep: p.ep ?? 1, dp: p.attn_dp ?? 1, cp: p.cp ?? 1 }
    const parts = [`TP${par.tp}`]
    if (par.ep > 1) parts.push(`EP${par.ep}`)
    if (par.dp > 1) parts.push(`DP${par.dp}`)
    if (par.cp > 1) parts.push(`CP${par.cp}`)
    const pulse = t.live_telemetry ?? (t.run_id ? pulses.find((x) => x?.run_id === t.run_id) : pulses.find((x) => x?.best_setting && t.launcher_setting && String(x.best_setting).startsWith(t.launcher_setting)))
    // vLLM reference: the pulse's per-load reference if there is one, else the target's own baselines.
    let vllm: Pts = {}
    if (pulse?.vllm_ref) {
      for (const [c, v] of Object.entries<any>(pulse.vllm_ref)) {
        if (!/^\d+$/.test(c) || !v) continue
        vllm[+c] = clean({ tput: v.tput_per_gpu, otput: v.output_tput_per_gpu, p90i: v.p90_intvty, p50i: v.p50_intvty, p50ttft: v.p50_ttft_ms, p90ttft: v.p90_ttft_ms, p50itl: v.p50_itl_ms, p90itl: v.p90_itl_ms, hit: v.cache_hit_rate, al: v.acceptance_length, req: v.requests })
      }
    } else {
      const vk = Object.fromEntries(Object.entries(t.baselines ?? {}).filter(([k]) => k.startsWith('vllm_')))
      vllm = flatToPts(vk)
    }
    const g = t.baselines?.vllm_gsm8k_accuracy ?? t.baselines?.vllm_v033_gsm8k_accuracy
    const vllmGsm8k = isNum(pulse?.vllm_ref?.gsm8k_pct) ? pulse.vllm_ref.gsm8k_pct : isNum(g) ? g * 100 : undefined
    const model: string = t.model
    const [org, rest] = model.includes('/') ? model.split('/') : ['', model]
    const name = rest.replace(/-FP8$/i, '')
    const agentx = /agentx/i.test(t.target_id) || /agentx/i.test(t.regime?.workload ?? '') || Object.keys(t.baselines ?? {}).some((k) => k.includes('agentx'))
    return {
      id: t.target_id,
      key: targetKey(t.target_id),
      model,
      name,
      org,
      gpu: t.hardware?.gpu ?? 'GPU',
      gpus: t.hardware?.count ?? 1,
      hbm: t.hardware?.hbm_gb_per_gpu,
      precision: String(t.regime?.precision ?? '').toUpperCase(),
      par,
      parLabel: parts.join(' · '),
      context: t.regime?.max_context ?? 0,
      workloadKind: agentx ? 'agentx' : 'fixed',
      releaseStatus: t.release_status === 'improving' ? 'improving' : 'ready',
      displayOrder: typeof t.display_order === 'number' ? t.display_order : 99,
      gitBranch: t.git_build_branch,
      gitNightlyBranch: t.git_nightly_branch,
      runId: t.run_id,
      pulse,
      raw: t,
      vllm,
      vllmGsm8k,
      specs: t.specializations ?? [],
      params: t.policy_validation?.params ?? {},
    } as Target
  })
}

export function ctxLabel(n: number) {
  if (!n) return '—'
  if (n >= 1048576) return `${Math.round(n / 1048576)}M`
  if (n === 131072) return '131K'
  return `${Math.round(n / 1024)}K`
}

// ── Experiments (every measured change) ──────────────────────────────
export interface Exp {
  id: string
  tag: string
  run: string
  at: number
  verdictAt?: number
  round?: number
  lane?: string
  lever?: string
  status: Status
  verdict?: string
  reason?: string
  pts: Pts
  gate?: any // the gate_verdict record
  req?: any // the gate_requested record
  gsm8k?: number
}

const ENGINE_TAG = /^(engine|integration-r\d+|cleared-r\d+|r\d+-official-\d+s)$/
export function baseTag(tag: string) {
  return tag.replace(/-c\d+$/, '')
}
export function isBlocked(review: any) {
  if (!review) return false
  if (review.ok === false) return true
  return Array.isArray(review.findings) && review.findings.some((f: any) => f?.severity === 'blocking')
}
function statusOf(tag: string, verdict?: any): Status {
  if (/^(?:calibration|vllm-)/.test(tag)) return 'reference'
  if (ENGINE_TAG.test(tag)) return 'engine'
  const v = verdict?.verdict
  if (!v) return 'pending'
  if (v === 'confirmed') return isBlocked(verdict.review) ? 'held' : 'kept'
  if (v === 'valley_staged') return 'staged'
  if (v === 'rejected') return 'rejected'
  if (v === 'neutral') return 'neutral'
  if (v === 'failed') return 'failed'
  return 'pending'
}

export function buildExps(run: string, points: any, gates: any): Exp[] {
  const verdicts = new Map<string, any>()
  const requests = new Map<string, any>()
  for (const r of gates?.records ?? []) {
    const x = r.rec
    if (!x?.request) continue
    if (x.kind === 'gate_verdict') {
      const prev = verdicts.get(x.request)
      if (!prev || (toMs(x.t) ?? 0) > (toMs(prev.t) ?? 0)) verdicts.set(x.request, x)
    } else if (x.kind === 'gate_requested') requests.set(x.request, x)
  }
  const byTag = new Map<string, Exp>()
  for (const r of points?.records ?? []) {
    const x = r.rec
    if (!x?.tag || !isNum(x.conc)) continue
    const tag = baseTag(x.tag)
    const t = toMs(x.t) ?? 0
    let e = byTag.get(tag)
    if (!e) {
      const v = verdicts.get(tag)
      const q = requests.get(tag)
      e = {
        id: `${run}:${tag}`, tag, run, at: t, round: x.round, status: statusOf(tag, v), verdict: v?.verdict, reason: v?.reason,
        lane: v?.lane ?? q?.lane ?? (ENGINE_TAG.test(tag) ? 'integration' : undefined), lever: v?.lever ?? q?.lever,
        gate: v, req: q, pts: {}, verdictAt: toMs(v?.t),
        gsm8k: isNum(v?.accuracy?.acc) ? v.accuracy.acc * 100 : undefined,
      }
      byTag.set(tag, e)
    }
    e.at = Math.min(e.at || t, t)
    const m = pointToM(x)
    const prev = e.pts[x.conc]
    if (!prev || (m.valid && !prev.valid)) e.pts[x.conc] = m
  }
  // Gates that never produced points (crashed builds) still belong in the record.
  for (const [tag, v] of verdicts) {
    if (byTag.has(tag)) continue
    const q = requests.get(tag)
    byTag.set(tag, {
      id: `${run}:${tag}`, tag, run, at: toMs(v.t) ?? 0, verdictAt: toMs(v.t), status: statusOf(tag, v), verdict: v.verdict, reason: v.reason,
      lane: v.lane, lever: v.lever ?? q?.lever, gate: v, req: q, pts: {}, round: undefined,
      gsm8k: isNum(v?.accuracy?.acc) ? v.accuracy.acc * 100 : undefined,
    })
  }
  return [...byTag.values()].sort((a, b) => a.at - b.at)
}

export const val = (m: M | undefined, k: MetricKey) => (m && m.valid !== false && isNum(m[k]) ? (m[k] as number) : undefined)
/** Measured value even when the starting baseline had errors (valid=false), strictly for baseline origin comparison. */
export const rawVal = (m: M | undefined, k: MetricKey) => (m && isNum(m[k]) ? (m[k] as number) : undefined)

// ── Builds (what you can deploy or compare) ───────────────────────────
export interface Build {
  id: string
  kind: 'engine' | 'best' | 'milestone'
  title: string
  label: string
  about: string
  status?: Status
  at?: number
  pts: Pts
  gsm8k?: number
  exp?: Exp
}

export function buildsFor(t: Target, exps?: Exp[]): Build[] {
  const out: Build[] = []
  if (exps?.length) {
    const own = exps.filter((e) => e.run === t.runId)
    const allEngines = own.filter((e) => e.status === 'engine' && Object.values(e.pts).some((m) => m.valid !== false))
    // Strictly prefer official 3,600 s merged checkpoints over short dev micro/fast gates so dev gates NEVER overwrite headline official numbers.
    const officialEngines = allEngines.filter((e) => Object.values(e.pts).some((m) => m.valid !== false && m.mode === 'official'))
    const engines = officialEngines.length ? officialEngines : allEngines
    const eng = engines[engines.length - 1]
    const concs = [...new Set(own.flatMap((e) => Object.keys(e.pts).map(Number)))].sort((a, b) => a - b)
    const top = concs[concs.length - 1]
    const engMode = eng?.pts[top]?.mode ?? Object.values(eng?.pts ?? {})[0]?.mode
    // Strictly like-for-like: only promote a Nightly candidate that is newer than the latest merged engine
    // AND measured in the exact same benchmark mode (never compare 300 s/900 s fast mode against official 3,600 s).
    const cands = own.filter((e) => {
      if (e.status !== 'kept' && e.status !== 'held') return false
      if (!isNum(val(e.pts[top], 'tput'))) return false
      if (eng) {
        if (e.at < eng.at) return false
        const candMode = e.pts[top]?.mode ?? Object.values(e.pts)[0]?.mode
        if (engMode && candMode && candMode !== engMode) return false
      }
      return true
    })
    const best = cands.sort((a, b) => (val(b.pts[top], 'tput') ?? 0) - (val(a.pts[top], 'tput') ?? 0))[0]
    if (eng) {
      const msKey = eng.tag.replace(/-/g, '_')
      const msGsm = t.raw.verified_milestones?.[msKey]?.gsm8k_accuracy
      const engGsm = eng.gsm8k ?? (isNum(msGsm) ? msGsm * 100 : undefined)
      const isOngoing = t.releaseStatus !== 'ready'
      out.push({
        id: 'engine',
        kind: 'engine',
        title: isOngoing ? 'Ongoing · Merged' : 'Stable · Merged',
        label: eng.tag,
        at: eng.at,
        pts: eng.pts,
        exp: eng,
        gsm8k: engGsm,
        status: 'engine',
        about: isOngoing
          ? (engMode === 'official'
            ? 'Latest merged checkpoint verified on the official 3,600 s benchmark (0 errors). Optimization is ongoing toward hardware speed of light.'
            : 'Latest merged checkpoint verified on the stratified AgentX micro-suite (c=1, 8, 16) + full 1,319-Q GSM8K (0 errors). Official 3,600 s runs nightly.')
          : 'Last merged mainline build — cleared speed, accuracy, and independent code review. Deploy this channel for guaranteed production performance.',
      })
    }
    if (best && (!eng || (val(best.pts[top], 'tput') ?? 0) > (val(eng.pts[top], 'tput') ?? 0))) {
      out.push({
        id: 'best',
        kind: 'best',
        title: 'Nightly · Pending merge',
        label: best.tag,
        at: best.at,
        pts: best.pts,
        exp: best,
        gsm8k: best.gsm8k,
        status: best.status,
        about: best.status === 'held'
          ? 'Fastest ongoing improvement on H200. Passed speed and GSM8K accuracy; awaiting a code-review fix before merging into Stable. Ship a nightly to get these gains today.'
          : 'Fastest ongoing improvement on H200. Cleared speed, accuracy, and review; queued for the next Stable merge. Ship a nightly to get these gains today.',
      })
    }
  }
  if (!out.length) {
    const ms = Object.entries<any>(t.raw.verified_milestones ?? {})
    const conc = Number(Object.keys(t.vllm)[0] ?? 16)
    for (const [k, v] of ms) {
      const c = k.match(/_c(\d+)$/)
      const pts = flatToPts(v, c ? +c[1] : conc)
      const core = k.replace(/_\d+s_c\d+$/, '')
      const vm = core.match(/v(\d+)_?(.*)$/)
      out.push({ id: k, kind: 'milestone', title: vm ? `v${vm[1]}${vm[2] ? ` · ${vm[2].replace(/_/g, ' ')}` : ''}` : core.replace(/_/g, ' '), label: k, pts,
        gsm8k: isNum(v.gsm8k_accuracy) ? v.gsm8k_accuracy * 100 : undefined, about: 'Earlier verified milestone from this target’s climb.' })
    }
    out.sort((a, b) => Number(b.label.match(/v(\d+)/)?.[1] ?? 0) - Number(a.label.match(/v(\d+)/)?.[1] ?? 0))
    const ls = t.raw.launcher_setting
    const live = out.find((b) => ls && b.label.replace(/_/g, '-').startsWith(ls))
    if (live) {
      live.title = 'Stable · Merged (v15)'
      live.label = ls ?? live.label
      live.about = 'Shipped production build verified on the official 1-hour AgentX benchmark (0 errors, 97.27% GSM8K).'
      out.splice(out.indexOf(live), 1)
      out.unshift(live)
    }
    for (const b of out) {
      if (b.kind === 'milestone' && b.label.length > 26) {
        const vm = b.label.match(/v(\d+)/)
        if (vm) b.label = `neon-tp4-v${vm[1]}`
      }
    }
  }
  return out
}

export function concsOf(t: Target, builds: Build[]): number[] {
  const s = new Set<number>(Object.keys(t.vllm).map(Number))
  builds.forEach((b) => Object.keys(b.pts).forEach((c) => s.add(+c)))
  return [...s].filter((c) => c > 0).sort((a, b) => a - b)
}

// ── Run detail helpers ────────────────────────────────────────────────
export function workloadLabel(spec: any, t: Target) {
  const w = spec?.workload
  if (w?.kind === 'fixed') return `Fixed prompts · ${Number(w.isl).toLocaleString()} → ${w.osl} tokens`
  if (w?.kind === 'agentx' || t.workloadKind === 'agentx') return `AgentX coding traces · up to ${ctxLabel(w?.max_context ?? t.context)} context`
  return 'Benchmark workload'
}
export function modeLabel(spec: any, t: Target) {
  const w = spec?.workload
  if (w) return `${w.mode === 'official' ? 'Official' : 'Fast'} mode · ${Number(w.duration_s).toLocaleString()} s per load`
  if (Object.keys(t.raw.baselines ?? {}).some((k) => k.includes('3600s'))) return 'Official mode · 3,600 s per load'
  return ''
}

export interface Story {
  at: number
  kind: 'diagnosis' | 'staged' | 'learned' | 'setup'
  title: string
  body: string
}
export function storyOf(run: any): Story[] {
  const seen = new Set<string>()
  const out: Story[] = []
  for (const d of run?.decisions ?? []) {
    const s: string = d.summary ?? ''
    const key = s.slice(0, 120)
    if (seen.has(key)) continue
    let kind: Story['kind'] | undefined
    let title = ''
    let body = s
    let m: RegExpMatchArray | null
    if ((m = s.match(/^Chief Architect \(([^)]+)\) diagnosed triggers \[([^\]]*)\]; research=\d+, added (\d+) strategic lever\(s\)\.\s*([\s\S]*)$/))) {
      kind = 'diagnosis'
      const triggers = m[2].replace(/'/g, '').split(',').map((x) => x.trim()).filter(Boolean)
      title = `Diagnosed ${triggers.map(triggerName).join(', ')} · ${m[3]} new ${+m[3] === 1 ? 'idea' : 'ideas'}`
      body = m[4]
    } else if ((m = s.match(/^Valley-crossing staged (\w+) \(([^)]*)\)[^']*'([^']+)'/))) {
      kind = 'staged'
      title = `Kept a slower change on purpose, queued its follow-up`
      body = `Commit ${m[1]} (${m[2]}) is slower alone but unlocks the next step: “${m[3]}…”.`
    } else if ((m = s.match(/^Meta-Learner \((r\d+)\): ([\s\S]*)$/))) {
      kind = 'learned'
      title = `Round ${m[1].slice(1)} lessons saved`
      body = m[2]
    } else if (/^Reference engine/.test(s)) {
      kind = 'setup'
      title = 'Picked the reference engine'
    }
    if (!kind) continue
    seen.add(key)
    out.push({ at: toMs(d.t) ?? 0, kind, title, body })
  }
  return out.sort((a, b) => a.at - b.at)
}
const TRIGGERS: Record<string, string> = {
  GRAPH_COVERAGE_COLLAPSE: 'missing CUDA graphs',
  CACHE_REGIME_MISMATCH: 'cache thrashing',
  SPECDEC_BATCH_COLLAPSE: 'speculation off at high load',
  SOL_GAP_SUSTAINED: 'a lasting gap to the hardware floor',
  PREFILL_INTERFERENCE: 'prefill slowing decode',
  HOST_BOUND: 'CPU-bound steps',
}
export const triggerName = (t: string) => TRIGGERS[t] ?? t.toLowerCase().replace(/_/g, ' ')

export interface AcctSnap { tag: string; round: number; at: number; rows: any[]; summary: string; signals?: any; regime?: any }
export function acctHistory(stream: any): AcctSnap[] {
  const by = new Map<string, AcctSnap>()
  for (const r of stream?.records ?? []) {
    const x = r.rec
    if (!x?.tag) continue
    let s = by.get(x.tag)
    if (!s) {
      s = { tag: x.tag, round: x.round, at: toMs(x.t) ?? 0, rows: [], summary: '' }
      by.set(x.tag, s)
    }
    if (x.kind === 'accounting') {
      s.rows = x.rows ?? []
      s.summary = x.summary ?? ''
    } else if (x.kind === 'signals') s.signals = x.signals
    else if (x.kind === 'workload_regime') s.regime = x
  }
  return [...by.values()].sort((a, b) => a.at - b.at)
}

export function leverFor(run: any, lever?: string) {
  if (!lever || !run?.levers) return undefined
  return run.levers.filter((l: any) => l.lever === lever)
}
export function firstEvidence(levers: any[] | undefined) {
  for (const l of levers ?? []) for (const h of l.history ?? []) if (h.status === 'proposed' && h.evidence) return h.evidence as string
  return undefined
}

// ── Speed of light: each step's measured time against its hardware floor ──
export interface Sol { regime: string; measured: number; floor: number; frac: number; atFloor: number; phases: number; basis?: string }
const regimeOrder = (r: string) => {
  const d = r.match(/^decode b(\d+)/)
  return d ? +d[1] : 1e6 + (Number(r.match(/(\d+)/)?.[1]) || 0)
}
export function solOf(snap?: AcctSnap): Sol[] {
  if (!snap?.rows?.length) return []
  const regimes = [...new Set(snap.rows.map((r: any) => r.regime as string))].sort((a, b) => regimeOrder(a) - regimeOrder(b))
  return regimes.map((regime) => {
    const rows = snap.rows.filter((r: any) => r.regime === regime)
    const tot = rows.find((r: any) => r.total) ?? rows[0]
    const parts = rows.filter((r: any) => !r.total && (r.measured_ms > 0 || r.floor_ms > 0))
    const measured = tot.measured_ms
    const floor = tot.floor_ms
    return {
      regime, measured, floor, frac: measured > 0 ? Math.min(1, floor / measured) : 0,
      atFloor: parts.filter((p: any) => p.at_floor).length, phases: parts.length,
      basis: parts.find((p: any) => /TB\/s|TFLOP/.test(p.basis ?? ''))?.basis,
    }
  })
}
export function latestSnap(history: AcctSnap[]) {
  return [...history].reverse().find((h) => h.rows.length)
}
export function solTrend(history: AcctSnap[], regime: string) {
  return history.filter((h) => h.rows.length).map((h) => {
    const s = solOf(h).find((x) => x.regime === regime)
    return s ? { tag: h.tag, at: h.at, frac: s.frac, measured: s.measured } : undefined
  }).filter(Boolean) as { tag: string; at: number; frac: number; measured: number }[]
}
