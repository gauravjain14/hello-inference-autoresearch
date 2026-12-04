// Turns API records into what the screens say. Every number shown comes from a record; when a comparison is not
// like for like (different measurement mode, no reference at that load), it is not made.
import type { Pareto, FlagCorrectness, Gate, KernelTask, Lever, Phase, Point, RunDetail, RunSummary } from './api';
import { dateTime, int, isNum, num, ratio, sci, signedPct } from './format';

export type Tone = 'neutral' | 'accent' | 'good' | 'warn' | 'bad';

// ---- names --------------------------------------------------------------------------------------------------------
export function modelName(model: string): string {
  return model.split('/').pop() || model;
}

export function modelOrg(model: string): string {
  return model.includes('/') ? model.split('/')[0] : '';
}

export function hardwareLabel(hw: { gpu: string; count: number }): string {
  return `${hw.count}× ${hw.gpu}`;
}

const REF: Record<string, string> = { vllm: 'vLLM', sglang: 'SGLang' };
export function refLabel(engine: unknown): string {
  const e = String(engine ?? '').toLowerCase().split(/[\s(-]/)[0];
  return REF[e] ?? (e ? e : 'the reference');
}

export function refEngine(run: RunSummary | RunDetail): string {
  const r = (run as any).reference;
  if (typeof r === 'string') return r;
  const fromSpec = (run as RunDetail).spec?.reference;
  return typeof fromSpec === 'string' ? fromSpec : 'vllm';
}

export function workloadLabel(w: RunSummary['workload']): string {
  if (!w) return '';
  if (w.kind === 'agentx') return 'AgentX coding agents';
  if (w.kind === 'fixed') return `Fixed lengths, ${int(w.isl)} in and ${int(w.osl)} out`;
  return w.trace_name ? `Your trace, ${w.trace_name}` : 'Your trace';
}

export function modeLabel(mode: string | null | undefined): string {
  if (!mode) return '';
  if (mode.startsWith('official')) return 'official (60 min per load)';
  if (mode.startsWith('fast')) return 'fast (20 min per load)';
  return mode;
}

export function modeShort(mode: string | null | undefined): string {
  if (!mode) return '';
  return mode.startsWith('official') ? 'Official' : mode.startsWith('fast') ? 'Fast' : mode;
}

export function usersLabel(conc: number): string {
  return `${int(conc)} concurrent ${conc === 1 ? 'user' : 'users'}`;
}

// ---- status and phases --------------------------------------------------------------------------------------------
const STATUS: Record<string, { label: string; tone: Tone; icon: string; pulse?: boolean }> = {
  running: { label: 'Running', tone: 'accent', icon: 'dotCircle', pulse: true },
  waiting: { label: 'Waiting for GPUs', tone: 'warn', icon: 'clock' },
  queued: { label: 'Queued', tone: 'neutral', icon: 'clock' },
  done: { label: 'Complete', tone: 'good', icon: 'checkCircle' },
  failed: { label: 'Failed', tone: 'bad', icon: 'xCircle' },
  refused: { label: 'Not feasible', tone: 'bad', icon: 'alertCircle' },
  stopped: { label: 'Stopped', tone: 'neutral', icon: 'pause' },
  idle: { label: 'Idle', tone: 'neutral', icon: 'pause' },
  over_budget: { label: 'Budget reached', tone: 'warn', icon: 'wallet' },
  timeline: { label: 'Time limit reached', tone: 'warn', icon: 'hourglass' },
};

export function statusInfo(status: string) {
  return STATUS[status] ?? { label: status ? status[0].toUpperCase() + status.slice(1) : 'Unknown', tone: 'neutral' as Tone, icon: 'circle' };
}

export function isActive(status: string): boolean {
  return status === 'running' || status === 'waiting' || status === 'queued';
}

const PHASE: Record<string, { label: string; doing: string; about: string }> = {
  plan: { label: 'Deployment plan', doing: 'Planning the deployment', about: 'Works out from first principles how many GPUs to use and how to split the model across them, and why.' },
  feasibility: { label: 'Fit check', doing: 'Checking fit', about: 'Checks that the weights and enough KV cache fit the chosen GPUs.' },
  weights: { label: 'Weights', doing: 'Fetching weights', about: 'Copies the model weights into the GPU cloud cache.' },
  hardware: { label: 'Hardware check', doing: 'Measuring the GPUs', about: 'Measures memory bandwidth, matrix-multiply speed per number format and GPU-to-GPU bandwidth on your GPUs, so every floor uses measured numbers.' },
  reference: { label: 'Reference outputs', doing: 'Recording reference outputs', about: 'Runs the reference engine to record correct outputs, log-probabilities and accuracy.' },
  calibration: { label: 'Baseline', doing: 'Benchmarking the baseline', about: 'Benchmarks the reference engine on your workload and GPUs: the bar to beat.' },
  engine: { label: 'Engine build', doing: 'Building the engine', about: 'Brings up the custom engine and checks its outputs against the reference.' },
  accounting: { label: 'Profiling', doing: 'Profiling', about: 'Measures each part of a step against its hardware floor to find where time goes.' },
  winner: { label: 'Optimization list', doing: 'Listing optimizations', about: 'Lists every optimization worth trying, ranked by the gap it can close.' },
  loop: { label: 'Optimizing', doing: 'Optimizing', about: 'Tries optimizations in parallel, gates each for correctness and speed, and keeps only the wins.' },
  release: { label: 'Release', doing: 'Releasing the engine', about: 'Builds the accepted engine as a release and, if asked, deploys it.' },
  report: { label: 'Report', doing: 'Writing the report', about: 'Writes the verdict, the final numbers and any gaps that remain.' },
};

export function phaseLabel(name: string): string {
  return PHASE[name]?.label ?? name;
}

export function phaseDoing(name: string): string {
  return PHASE[name]?.doing ?? name;
}

export function phaseAbout(name: string): string {
  return PHASE[name]?.about ?? '';
}

/** While a run is active, a report written when it stopped earlier is not its report: show that phase as pending. */
export function livePhases(run: RunSummary): Phase[] {
  const ph = run.phases ?? [];
  if (!isActive(run.status)) return ph;
  const open = ph.some((p) => p.name !== 'report' && (p.state === 'running' || p.state === 'waiting' || p.state === 'pending'));
  return ph.map((p) => (p.name === 'report' && p.state === 'done' && open
    ? { ...p, state: 'pending' as const, summary: `An earlier report was written when the run stopped; the final one comes when it ends.`, ended: null }
    : p));
}

/** A failed phase's error, as one plain line: the validation message or the last error line, not the traceback. */
export function failureCause(summary: string | null | undefined): string {
  const s = String(summary ?? '');
  const who = /vllm exited/i.test(s) ? 'The reference engine (vLLM) failed to start: ' : /sglang exited/i.test(s) ? 'The reference engine (SGLang) failed to start: ' : '';
  const v = s.match(/Value error, ([^\n]*?)(?:\.\s|\n|$)/);
  if (v) return `${who}${v[1].replace(/`/g, '')}.`;
  if (/does not recognize this architecture|update Transformers|no release version that supports this model/i.test(s)) {
    return `${who}its Transformers version does not support this model\u2019s architecture yet.`;
  }
  const lines = s.split('\n').map((l) => l.trim()).filter(Boolean);
  const err = [...lines].reverse().find((l) => /(Error|Exception)\b[:]/.test(l) && !/^Traceback/.test(l));
  const line = (err ?? lines[0] ?? '').replace(/^(\w+Error: )+/, '');
  return `${who}${line.length > 220 ? `${line.slice(0, 217)}...` : line}`;
}

/** A failed phase in one plain sentence: the launcher's error line when it has one, else the phase summary. */
export function phaseCause(p: Phase): string {
  return failureCause(p.cause || p.summary);
}

export function currentPhase(run: RunSummary): Phase | null {
  const ph = run.phases ?? [];
  return ph.find((p) => p.state === 'running' || p.state === 'waiting') ?? ph.find((p) => p.name === run.phase) ?? null;
}

export function statusLine(run: RunSummary): string {
  if (run.status === 'waiting') return `${phaseLabel(run.phase)}, waiting for a GPU`;
  if (isActive(run.status)) return run.activity ? `Running ${run.activity}` : phaseDoing(run.phase);
  if (run.status === 'done') return run.stop ? verdictLabel(run.stop.verdict) : 'Finished';
  if (run.status === 'refused') return `At ${phaseLabel(run.phase).toLowerCase()}`;
  if (run.status === 'failed' || run.status === 'stopped') return `During ${phaseLabel(run.phase).toLowerCase()}`;
  if (run.stop) return verdictLabel(run.stop.verdict);
  if (run.status === 'idle') return run.updated ? `No job is running. Last record ${dateTime(run.updated)}` : 'No job is running';
  return phaseLabel(run.phase);
}

const VERDICT: Record<string, string> = {
  at_floor: 'Reached the hardware floor',
  no_open_levers: 'No optimizations left to try',
  budget: 'Stopped at the budget',
  timeline: 'Stopped at the time limit',
  stopped: 'Stopped on request',
  continue: 'Continuing',
};

export function verdictLabel(v: string): string {
  return VERDICT[v] ?? v.replace(/_/g, ' ');
}

// ---- performance --------------------------------------------------------------------------------------------------
export interface Pt {
  conc: number;
  x: number;
  y: number;
  ttft: number | null;
  mode: string;
  sample: boolean;
  t: number | null;
  tag: string | null;
  engine: string | null;
  round: number | null;
  requests: number | null;
  errors?: number | null;
  valid: boolean;
  outputY?: number | null;
  invalidReason?: string | null;
  settings?: string | null;
  durationS?: number | null;
  modeDetail?: string | null;
  correction?: { why: string; t: number | null } | null;
  note?: string | null;
  runId: string | null;
  appId: string | null;
  commit: string | null;
  /** where the point is recorded, when it is not the run's own points stream (a fixed benchmark run's ledger) */
  record?: string | null;
  /** a fixed-benchmark point: the named engine setting, the engine's source checkout and a forced acceptance length */
  setting?: string | null;
  engineSrc?: string | null;
  forcedAcceptance?: number | null;
}

export function toPt(p: Point): Pt | null {
  if (!isNum(p.p90_intvty) || !isNum(p.tput_per_gpu) || p.p90_intvty <= 0 || p.tput_per_gpu <= 0) return null;
  const m = String(p.mode ?? 'fast');
  return {
    conc: p.conc, x: p.p90_intvty, y: p.tput_per_gpu, ttft: isNum(p.p90_ttft) ? p.p90_ttft : null,
    mode: m.startsWith('official') ? 'official' : m.startsWith('fast') ? 'fast' : m, sample: !!p.sample,
    t: p.t ?? null, tag: p.tag ?? null, engine: p.engine ?? null, round: p.round ?? null,
    requests: p.requests ?? null, errors: p.errors ?? null, valid: p.valid !== false, settings: p.settings ?? null, durationS: p.duration_s ?? null, modeDetail: p.mode_detail ?? null, correction: p.correction ?? null, outputY: p.output_tput_per_gpu ?? null, invalidReason: p.invalid_reason ?? null, note: p.note ?? null,
    runId: p.run_id ?? p.tag ?? null, appId: p.app_id ?? null, commit: p.commit ?? null, record: (p as { source?: string }).source ?? null,
    setting: (p as { setting?: string }).setting ?? null, engineSrc: (p as { engine_src?: string }).engine_src ?? null,
    forcedAcceptance: (p as { forced_acceptance?: number }).forced_acceptance ?? null,
  };
}

export function pts(list: Point[] | undefined | null): Pt[] {
  return (list ?? []).map(toPt).filter((p): p is Pt => p !== null);
}

/** A standard result: InferenceX AgentX defaults, 3,600 seconds a load. The harness's shorter tests are development runs: they
 *  are kept, with their settings, and never set against a reference (the owner, Dec 3). */
export const STANDARD = 'InferenceX AgentX defaults, 3,600 s a load';
export const isStandard = (p: Pt): boolean => p.mode === 'official';
export const std = (list: Point[] | undefined | null): Pt[] => pts(list).filter(isStandard);
/** The points of a run that are not standard, ours and the reference's. */
export function devPoints(run: { pareto?: Pareto | null }): { ours: Pt[]; ref: Pt[] } {
  const p = run.pareto, seen = new Set<string>(), key = (x: Pt) => `${x.tag}|${x.conc}|${x.mode}|${x.y}`;
  const uniq = (l: Pt[]) => l.filter((x) => !isStandard(x) && !seen.has(key(x)) && !!seen.add(key(x))).sort((a, b) => (b.t ?? 0) - (a.t ?? 0));
  return { ours: uniq([...pts(p?.ours?.history), ...pts(p?.ours?.latest), ...pts((p as any)?.candidates)]), ref: uniq(pts(p?.reference?.points)) };
}

export interface Comparison {
  conc: number;
  mode: string;
  ours: Pt;
  ref: Pt;
  tput: number;
  intvty: number;
  ttft: number | null;
}

/** What the test harness says is wrong with a comparison, or null. */
export function notValid(ours: Pt, ref: Pt, refName: string): string | null {
  const out = [[ours, 'our test'], [ref, `${refName}\u2019s test`]].filter(([p]) => !(p as Pt).valid).map(([p, who]) => `${who} is not valid${(p as Pt).invalidReason ? ` (${(p as Pt).invalidReason})` : ''}`);
  return out.length ? out.join('; ') : null;
}
/** A sentence's first letter, capital, except in "vLLM". */
export const sentence = (s: string): string => (s.startsWith('vLLM') ? s : `${s.charAt(0).toUpperCase()}${s.slice(1)}`);
/** The written tokens alone: the throughput of these tests counts the prompts too. */
export const outputOnly = (ours: Pt, ref: Pt): string | null =>
  (isNum(ours.outputY) && isNum(ref.outputY) && ref.outputY > 0 ? `Output tok/s/GPU: ${num(ours.outputY)} against ${num(ref.outputY)} (${ratio(ours.outputY / ref.outputY)})` : null);
/** How many requests each side of a comparison counted. */
export const samples = (ours: Pt, ref: Pt, refName: string): string | null =>
  (ours.requests !== null && ref.requests !== null ? `${int(ours.requests)} requests of ours, ${int(ref.requests)} of ${refName}` : null);

/** The engine build (recorded commit) of the newest measurement. */
export const newestBuild = (ps: Pt[]): string | null => (ps.length ? ps.reduce((a, b) => ((b.t ?? 0) > (a.t ?? 0) ? b : a)).commit : null);
/** The recorded commit of a point that an older build measured, else null. */
export const earlierBuild = (p: Pt, ps: Pt[]): string | null => { const c = newestBuild(ps); return p.commit && c && p.commit !== c ? p.commit : null; };

/** Ours against the reference at the same load and the same measurement mode. */
export function compareSameLoad(ours: Pt[], ref: Pt[]): Comparison[] {
  const out: Comparison[] = [];
  for (const o of ours) {
    const r = ref.find((x) => x.conc === o.conc && x.mode === o.mode);
    if (!r) continue;
    out.push({ conc: o.conc, mode: o.mode, ours: o, ref: r, tput: o.y / r.y, intvty: o.x / r.x,
               ttft: o.ttft && r.ttft ? o.ttft / r.ttft : null });
  }
  return out.sort((a, b) => a.conc - b.conc);
}

export interface EqualX {
  x: number;
  mode: string;
  ours: Pt;
  refY: number;
  ratio: number;
  between: [Pt, Pt];
}

/** Ours against the reference curve at the same interactivity, interpolated (log-log) between two measured
 *  reference loads of the same mode. Only inside the measured range; never extrapolated. */
export function compareSameInteractivity(ours: Pt[], ref: Pt[]): EqualX[] {
  const out: EqualX[] = [];
  for (const o of ours) {
    if (!o.valid) continue;  // a line through tests that are not valid proves nothing
    const curve = ref.filter((r) => r.mode === o.mode && r.valid).sort((a, b) => a.x - b.x);
    if (curve.length < 2) continue;
    for (let i = 0; i < curve.length - 1; i++) {
      const a = curve[i];
      const b = curve[i + 1];
      if (o.x < a.x || o.x > b.x || a.x === b.x) continue;
      const f = (Math.log(o.x) - Math.log(a.x)) / (Math.log(b.x) - Math.log(a.x));
      const y = Math.exp(Math.log(a.y) + f * (Math.log(b.y) - Math.log(a.y)));
      out.push({ x: o.x, mode: o.mode, ours: o, refY: y, ratio: o.y / y, between: [a, b] });
      break;
    }
  }
  return out;
}

export interface Headline {
  kind: 'result' | 'measured' | 'none' | 'refused' | 'failed';
  ratio: number | null;
  ratioText: string;
  text: string;
  context: string;
  sample: boolean;
  basis: 'intvty' | 'conc' | null;
  ref: string;
  range: [number, number] | null;
  count: number;
  comparison?: Comparison;
  equal?: EqualX;
}

export function headline(run: RunSummary): Headline {
  const ref = refLabel(refEngine(run));
  const sample = !!run.dry_run;
  const base = { ratio: null, ratioText: '', sample, basis: null, ref, range: null, count: 0 } as const;
  if (run.status === 'refused') {
    const ph = (run.phases ?? []).find((p) => p.state === 'refused');
    return { ...base, kind: 'refused', text: refusalShort(ph?.summary ?? run.headline ?? '', run.hardware), context: ph?.summary ?? '' };
  }
  const p = run.pareto;
  const all = std(p?.ours?.latest), every = [...pts(p?.ours?.latest), ...pts(p?.ours?.history)];  // which build is newest counts every test
  const refPts = std(p?.reference?.points);
  // the newest build's points; an older build's only when the newest has none to compare, and then it says so
  const newest = all.filter((o) => !earlierBuild(o, every));
  const compares = (o: Pt[]) => compareSameInteractivity(o, refPts).length > 0 || compareSameLoad(o, refPts).length > 0;
  const ours = compares(newest) || !compares(all) ? newest : all;
  const eq = compareSameInteractivity(ours, refPts);
  const same = compareSameLoad(ours, refPts);
  const built = (o: Pt) => (earlierBuild(o, every) ? `, earlier build ${earlierBuild(o, every)!.slice(0, 7)} (the newest engine has no standard result yet)` : '');
  if (eq.length) {
    const best = eq.reduce((a, b) => (b.ratio > a.ratio ? b : a));
    const rs = eq.map((e) => e.ratio);
    return { ...base, kind: 'result', ratio: best.ratio, ratioText: ratio(best.ratio), basis: 'intvty',
             text: `${ratio(best.ratio)} ${ref} total tok/s/GPU at ${num(best.x)} tok/s/user`,
             context: `Same interactivity, ${ref} interpolated between its ${best.between[0].conc} and ${best.between[1].conc} user loads · ${modeShort(best.mode).toLowerCase()} mode${built(best.ours)}`,
             range: [Math.min(...rs), Math.max(...rs)], count: eq.length, equal: best };
  }
  if (same.length) {
    const best = same.reduce((a, b) => (b.tput > a.tput ? b : a));
    const rs = same.map((c) => c.tput);
    return { ...base, kind: 'result', ratio: best.tput, ratioText: ratio(best.tput), basis: 'conc',
             text: `${ratio(best.tput)} ${ref} total tok/s/GPU at ${usersLabel(best.conc)}`,
             context: `Same load, ${modeShort(best.mode).toLowerCase()} mode${built(best.ours)}: ${int(best.ours.y)} vs ${int(best.ref.y)} total tok/s/GPU${[outputOnly(best.ours, best.ref), notValid(best.ours, best.ref, ref), best.ours.valid && best.ref.valid ? null : samples(best.ours, best.ref, ref)].filter(Boolean).map((x) => `. ${sentence(x!)}`).join('')}`,
             range: [Math.min(...rs), Math.max(...rs)], count: same.length, comparison: best };
  }
  if (ours.length) {
    const o = ours.reduce((a, b) => (b.y > a.y ? b : a));
    return { ...base, kind: 'measured', text: `${int(o.y)} total tok/s/GPU at ${num(o.x)} tok/s/user`,
             context: `No like-for-like ${ref} measurement yet${built(o)}`, ratioText: '' };
  }
  const dev = devPoints(run).ours.length;
  if (dev) return { ...base, kind: 'none', text: 'No standard result yet', context: `Standard means ${STANDARD}. ${int(dev)} development run${dev === 1 ? ' is' : 's are'} listed on the Performance tab.` };
  if (run.status === 'failed') {
    const f = (run.phases ?? []).find((x) => x.state === 'failed');
    return { ...base, kind: 'failed', text: 'No measurement', context: f ? `Stopped during ${phaseLabel(f.name).toLowerCase()}` : '' };
  }
  return { ...base, kind: 'none', text: 'No measurement yet', context: isActive(run.status) ? 'Results appear after the first engine measurement' : '' };
}

export function refusalShort(summary: string, hw: { gpu: string; count: number }): string {
  const m = summary.match(/needs at least (\d+)x ([\w-]+)/i);
  if (/doesn't fit|does not fit/i.test(summary)) return m ? `Doesn't fit on ${hardwareLabel(hw)}; needs ${m[1]}× ${m[2]}` : `Doesn't fit on ${hardwareLabel(hw)}`;
  if (/gated/i.test(summary)) return 'Gated model: needs your Hugging Face token';
  if (/not found/i.test(summary)) return 'Model not found on Hugging Face';
  return summary.split(/\.\s/)[0];
}

export function minGpus(summary: string): { count: number; gpu: string } | null {
  const m = summary.match(/needs at least (\d+)x ([\w-]+)/i);
  return m ? { count: Number(m[1]), gpu: m[2] } : null;
}

// ---- spend ----------------------------------------------------------------------------------------------------------
export function spendInfo(run: RunSummary) {
  const s = run.spend ?? ({} as RunSummary['spend']);
  const used = isNum(s.total_usd) ? s.total_usd : 0;
  const budget = isNum(s.budget_usd) ? s.budget_usd : run.budget_usd;
  const frac = budget > 0 ? used / budget : 0;
  return { used, budget, frac, simulated: !!s.simulated || !!run.dry_run, estimated: s.estimated_usd ?? 0,
           billed: s.billed_usd ?? 0, rule: s.rule ?? '', tone: (frac >= 1 ? 'bad' : frac >= 0.8 ? 'warn' : 'accent') as Tone };
}

// ---- optimizations ----------------------------------------------------------------------------------------------------
// Merged means passed the integration gate and merged into the engine; nothing else counts as merged.
export type LeverState = 'merged' | 'measured' | 'testing' | 'proposed' | 'parked' | 'rejected';
export const LEVER_STATES: LeverState[] = ['merged', 'measured', 'testing', 'proposed', 'parked', 'rejected'];
export const LEVER_STATE_INFO: Record<LeverState, { label: string; tone: Tone; icon: string; about: string }> = {
  merged: { label: 'Merged', tone: 'good', icon: 'checkCircle', about: 'Passed the integration gate (correctness and speed) and was merged into the engine.' },
  measured: { label: 'Measured', tone: 'accent', icon: 'gauge', about: 'In use or past its own gate and measured, but not yet merged through the integration gate.' },
  testing: { label: 'Testing', tone: 'accent', icon: 'dotCircle', about: 'Being built or measured now.' },
  proposed: { label: 'Proposed', tone: 'neutral', icon: 'circle', about: 'On the list, not started yet.' },
  parked: { label: 'Parked', tone: 'neutral', icon: 'pause', about: 'Set aside: no measurable gain, or deferred.' },
  rejected: { label: 'Rejected', tone: 'bad', icon: 'xCircle', about: 'Failed a correctness gate or made things slower.' },
};

export function leverState(raw: string | null | undefined): LeverState {
  const s = String(raw ?? '').toLowerCase().trim();
  const exact: Record<string, LeverState> = {
    proposed: 'proposed', staffed: 'testing', testing: 'testing', confirmed: 'measured', merged: 'merged', rejected: 'rejected',
    failed: 'rejected', neutral: 'parked', parked: 'parked',
  };
  if (exact[s]) return exact[s];
  if (/\b(rejected|failed)\b/.test(s)) return 'rejected';
  if (/^parked/.test(s)) return 'parked';
  if (/\bmerged\b/.test(s)) return 'merged';
  if (/\b(done|in use|confirmed)\b/.test(s)) return 'measured';
  if (/in progress|running|measuring|testing|top priority/.test(s)) return 'testing';
  return 'proposed';
}

/** Lever names merged by an integration that passed (and was not reverted). Null when the run records no integrations. */
export function mergedLevers(run: { loop?: { rounds?: any[] } | null }): Set<string> | null {
  const rounds = run.loop?.rounds ?? [];
  const ints = rounds.map((r) => r?.integration).filter(Boolean);
  if (!ints.length) return null;
  const out = new Set<string>();
  for (const i of ints) {
    if (i.verdict !== 'confirmed') continue;
    for (const m of i.merged ?? []) out.add(String(m));
    for (const r of i.reverted ?? []) out.delete(String(r));
  }
  return out;
}

/** A lever's state in this run: a change that passed its own gate counts as merged only once an integration merged it. */
export function stateOf(l: Lever, run: { loop?: { rounds?: any[] } | null }, merged = mergedLevers(run)): LeverState {
  const st = leverState(l.status);
  if (st === 'measured' && String(l.status).toLowerCase() === 'confirmed' && merged?.has(l.lever)) return 'merged';
  return st;
}

export function historyLabel(status: string): string {
  return ({ confirmed: 'Passed its gate', staffed: 'Assigned', testing: 'Testing', rejected: 'Rejected', neutral: 'No clear gain', parked: 'Parked', failed: 'Failed', proposed: 'Proposed', rediagnosed: 'Diagnosed again' } as Record<string, string>)[status]
    ?? LEVER_STATE_INFO[leverState(status)].label;
}

export function mergedCount(run: { levers?: Lever[]; loop?: { rounds?: any[] } | null }): number {
  const m = mergedLevers(run);
  return (run.levers ?? []).filter((l) => stateOf(l, run, m) === 'merged').length;
}

const AREA: Record<string, string> = {
  kernels: 'Kernels', step: 'Fusion and step', sched: 'Scheduling', runtime: 'Runtime',
  specdec: 'Speculative decoding', arith: 'Arithmetic', fidelity: 'Correctness', engine: 'Engine',
  integration: 'Integration', winner: 'Optimization list', review: 'Independent review', negctl: 'Negative control',
};

export function areaLabel(lane: string | null | undefined): string {
  return AREA[String(lane ?? '')] ?? (lane ? lane[0].toUpperCase() + lane.slice(1) : '');
}

export function cleanLeverTitle(t: string): string {
  return t.replace(/\s*\[advisor: [^\]]+\]\s*$/, '').trim();
}

export function leverSource(l: Lever): string {
  const s = String(l.source ?? '');
  if (s.startsWith('winner')) return 'Planning pass';
  if (s.includes('inference-observe')) return 'Live engine signals';
  if (s.includes('seed')) return 'Starting catalog';
  if (s.includes('levers.json')) return 'Run plan';
  return s;
}

export interface Gain {
  text: string;
  tone: Tone;
  measured: boolean;
}

export function leverGain(l: Lever, gates: Gate[]): Gain | null {
  const st = leverState(l.status);
  const mine = gates.filter((g) => g.lever === l.lever && g.verdict);
  const g = mine.find((x) => x.verdict === 'confirmed') ?? mine[mine.length - 1];
  const gg = g ? gateGain(g) : null;
  if (gg) return gg;
  if ((st === 'proposed' || st === 'testing') && isNum(l.est_gain_pct)) return { text: `Est. +${Math.round(l.est_gain_pct)}%`, tone: 'neutral', measured: false };
  return null;
}

/** What a gate measured, in the terms its verdict used. */
export function gateGain(g: Gate): Gain | null {
  const p = g.perf;
  if (g.verdict && p) {
    const d = p.delta_pct ?? 0;
    const tt = p.ttft_gain_pct ?? 0;
    if (g.verdict === 'rejected') {
      if (g.fidelity && g.fidelity.pass === false) return { text: 'Changed the outputs', tone: 'bad', measured: true };
      if (g.accuracy && g.accuracy.pass === false) return { text: 'Lost accuracy', tone: 'bad', measured: true };
      if (p.ttft_regression) return { text: 'Slower TTFT', tone: 'bad', measured: true };
      return { text: `${signedPct(d)} interactivity`, tone: 'bad', measured: true };
    }
    if (d >= 3) return { text: `${signedPct(d)} interactivity`, tone: 'good', measured: true };
    if (tt >= 5) {
      const f = 1 + tt / 100;
      return { text: f >= 2 ? `${ratio(f)} faster TTFT` : `${signedPct(-(1 - 1 / f) * 100)} TTFT`, tone: 'good', measured: true };
    }
    if (isNum(p.phase_gain_pct) && p.phase_gain_pct >= 20) return { text: `−${Math.round(p.phase_gain_pct)}% ${p.phase ?? ''} time`.trim(), tone: 'good', measured: true };
    return { text: `${signedPct(d)} interactivity`, tone: 'neutral', measured: true };
  }
  return null;
}

// ---- kernels --------------------------------------------------------------------------------------------------------
const KSTATUS: Record<string, { label: string; tone: Tone }> = {
  queued: { label: 'Queued', tone: 'neutral' },
  running: { label: 'Searching', tone: 'accent' },
  candidate: { label: 'Candidate found', tone: 'good' },
  merged: { label: 'Merged', tone: 'good' },
  accepted: { label: 'Merged', tone: 'good' },
  failed: { label: 'Failed', tone: 'bad' },
  rejected: { label: 'Rejected', tone: 'bad' },
};

export function kernelStatus(s: string | null | undefined) {
  return KSTATUS[String(s ?? '')] ?? { label: s ? s[0].toUpperCase() + s.slice(1) : 'Unknown', tone: 'neutral' as Tone };
}

export interface KernelRow {
  id: string;
  title: string;
  status: { label: string; tone: Tone };
  floor: number | null;
  before: number | null;
  after: number | null;
  speedup: number | null;
  speedupRange: [number, number] | null;
  ofFloor: number | null;
  correctness: { label: string; tone: Tone };
  shapes: { shape: string; before: number | null; after: number | null; floor: number | null; speedup: number | null }[];
  note: string | null;
  accumulation: string | null;
  sample: boolean;
  floorBasis: string | null;  // "task-declared": the kernel task's own op model, written by the lane's agent
}

export function kernelRows(ks: KernelTask[]): KernelRow[] {
  return ks.map((k) => {
    const shapes = (k.shapes ?? []).map((s) => ({ shape: s.shape, before: s.ref_us, after: s.best_us, floor: s.floor_us,
      speedup: isNum(s.ref_us) && isNum(s.best_us) && s.best_us > 0 ? s.ref_us / s.best_us : null }));
    const sp = shapes.map((s) => s.speedup).filter(isNum);
    const gate = k.gate ?? {};
    const vals = Object.values(gate).map((v) => String(v).toLowerCase());
    let correctness: { label: string; tone: Tone } = { label: 'Not checked yet', tone: 'neutral' };
    if (gate.parity) correctness = /pass/.test(String(gate.parity)) ? { label: 'Matches reference', tone: 'good' } : { label: 'Mismatch', tone: 'bad' };
    else if (vals.some((v) => /fail/.test(v))) correctness = { label: 'Failed a check', tone: 'bad' };
    else if (gate.op_tests && /passed/.test(String(gate.op_tests))) {
      const m = String(gate.op_tests).match(/passed (\d+\/\d+)/);
      correctness = { label: m ? `Op tests ${m[1]} passed` : 'Op tests passed', tone: 'good' };
    }  // anything else carries no verdict, so the label stays "Not checked yet"
    const before = isNum(k.ref_us) ? k.ref_us : null;
    const after = isNum(k.best_us) ? k.best_us : null;
    const floor = isNum(k.floor_us) ? k.floor_us : null;
    return {
      id: k.id, title: k.op ?? k.task ?? k.id, status: kernelStatus(k.status), floor, before, after,
      speedup: isNum(k.speedup) ? k.speedup : before && after ? before / after : null,
      speedupRange: sp.length ? [Math.min(...sp), Math.max(...sp)] : null,
      ofFloor: after && floor ? after / floor : null, correctness, shapes,
      note: k.note ?? null, accumulation: k.accumulation ?? null, sample: !!k.sample, floorBasis: (k as any).floor_basis ?? null,
    };
  });
}

// ---- correctness ------------------------------------------------------------------------------------------------------
export interface FidelityRow {
  label: string;
  unit: 'pct' | 'num' | 'sci';
  better: 'lower' | 'higher';
  ours: number | null;
  band: number | null;
  bandLabel: string | null;
  within: boolean | null;
  detail: string;
}

export interface AccuracyRow {
  label: string;
  evalName: string;
  metric: string;
  n: number | null;
  ours: number | null;
  oursErr: number | null;
  ref: number | null;
  refErr: number | null;
  floor: number | null;
  floorLabel: string | null;
  pass: boolean | null;
}

export interface CorrectnessVM {
  accuracy: AccuracyRow[];
  fidelity: FidelityRow[];
  fidelityIntro: string;
  gates: Gate[];
  counts: { total: number; superseded: number; passed: number; rejected: number; parked: number; running: number; failedOutputs: number; failedAccuracy: number };
  threshold: number | null;
  refFloor: FlagCorrectness['reference_floor'];
  tests: FlagCorrectness['tests'];
  note: string | null;
}

export function correctness(run: RunDetail): CorrectnessVM {
  const gates = run.gates ?? [];
  const counts = {
    total: gates.length,
    passed: gates.filter((g) => g.verdict === 'confirmed' && !(g as any).mark?.superseded).length,
    superseded: gates.filter((g) => (g as any).mark?.superseded).length,
    rejected: gates.filter((g) => g.verdict === 'rejected' || g.verdict === 'failed').length,
    parked: gates.filter((g) => g.verdict === 'neutral').length,
    running: gates.filter((g) => !g.verdict).length,
    failedOutputs: gates.filter((g) => g.fidelity && g.fidelity.pass === false).length,
    failedAccuracy: gates.filter((g) => g.accuracy && g.accuracy.pass === false).length,
  };
  const ref = refLabel(refEngine(run));
  const fc = run.extras?.correctness;
  if (fc) {
    return {
      accuracy: fc.accuracy.map((a) => ({ label: 'Full model on the GPUs', evalName: a.label, metric: a.metric, n: a.n, ours: a.acc, oursErr: a.stderr, ref: a.reference_acc, refErr: null,
        floor: a.floor, floorLabel: a.floor_source ? 'project default' : null, pass: isNum(a.acc) && isNum(a.floor) ? a.acc >= a.floor : null })),
      fidelity: fc.fidelity.map((f) => ({ label: f.label, unit: f.unit, better: f.better, ours: f.ours, band: f.band, bandLabel: f.band_label,
        within: isNum(f.ours) && isNum(f.band) ? (f.better === 'lower' ? f.ours <= f.band : f.ours >= f.band) : null, detail: f.detail })),
      fidelityIntro: `${ref} does not reproduce itself exactly. The gate asks that our engine differ from ${ref} by no more than ${ref} differs from itself.`,
      gates, counts, threshold: null, refFloor: fc.reference_floor, tests: fc.tests, note: fc.fidelity_note ?? null,
    };
  }
  const spec = run.spec ?? {};
  const thr = isNum(spec?.fidelity?.threshold) ? spec.fidelity.threshold : null;
  const tol = isNum(spec?.fidelity?.accuracy_tol) ? spec.fidelity.accuracy_tol : null;
  const refInfo = (run as any).reference && typeof (run as any).reference === 'object' ? (run as any).reference : null;
  const refAcc = refInfo?.accuracy ?? null;
  const eng = run.engine ?? null;
  const lastOk = [...gates].reverse().find((g) => g.verdict === 'confirmed');
  const latest = lastOk ?? null;
  const accuracy: AccuracyRow[] = [];
  const evalName = String(eng?.accuracy?.eval ?? refAcc?.eval ?? spec?.fidelity?.accuracy_eval ?? '');
  if (eng?.accuracy || refAcc) {
    const label = evalName === 'gsm8k' ? 'GSM8K (grade-school math)' : evalName.toUpperCase();
    const row = (name: string, acc: number | null | undefined, err: number | null | undefined, n: number | null | undefined): AccuracyRow => ({
      label: name, evalName: label, metric: 'accuracy', n: n ?? null, ours: acc ?? null, oursErr: err ?? null, ref: refAcc?.acc ?? null, refErr: refAcc?.stderr ?? null,
      floor: isNum(refAcc?.acc) && isNum(tol) ? refAcc.acc - tol : null, floorLabel: isNum(tol) ? `${ref} minus ${num(tol * 100)} points` : null,
      pass: isNum(acc) && isNum(refAcc?.acc) && isNum(tol) ? acc >= refAcc.acc - tol : null });
    accuracy.push(row('Engine at start', eng?.accuracy?.acc, eng?.accuracy?.stderr, eng?.accuracy?.n ?? refAcc?.n));
    if (latest?.accuracy) accuracy.push(row('After the latest confirmed change', latest.accuracy.acc, latest.accuracy.stderr, latest.accuracy.n));
  }
  const fid: FidelityRow[] = [];
  const addKl = (label: string, f: Gate['fidelity'] | undefined | null) => {
    if (!f) return;
    fid.push({ label, unit: 'sci', better: 'lower', ours: f.kl_k3_mean ?? null, band: thr, bandLabel: 'alert threshold',
      within: isNum(f.kl_k3_mean) && isNum(thr) ? f.kl_k3_mean <= thr : null,
      detail: `KL divergence from ${ref} (k3 estimator, mean per token${isNum(f.tokens) ? `, ${int(f.tokens)} tokens` : ''})` });
  };
  addKl('Output divergence, engine at start', eng?.fidelity);
  if (latest) addKl('Output divergence, latest confirmed change', latest.fidelity);
  if (isNum(eng?.fidelity?.top1_agree)) {
    fid.push({ label: `Same top-1 token as ${ref}`, unit: 'pct', better: 'higher', ours: eng!.fidelity!.top1_agree!, band: null, bandLabel: null, within: null,
      detail: 'engine at start, on the reference prompts' });
  }
  const ab = refInfo?.ab_band;
  const refFloor = ab?.overall ? {
    label: `${ref} against itself`, t: null,
    prompt_kl_mean: ab.by_class?.prompt?.kl_k3_mean ?? ab.overall.kl_k3_mean ?? null,
    decode_kl_mean: ab.by_class?.continuation?.kl_k3_mean ?? null,
    top1_agreement: ab.overall.top1_agree ?? null,
    identical: isNum(ab.overall.tokens) ? `Measured over ${int(ab.overall.tokens)} tokens, re-scored on a fresh server` : null,
  } : null;
  return { accuracy, fidelity: fid, gates, counts, threshold: thr, refFloor, tests: [], note: null,
    fidelityIntro: isNum(thr) ? `Every change must keep its accuracy within the tolerance. A KL divergence above ${sci(thr, 1)} from ${ref}'s outputs raises an alert and rejects nothing.` : '' };
}

// ---- ledger events in plain words ----------------------------------------------------------------------------------
/** A record's free-text field as one readable line: strings as is, a list of strings by its first line, data as null. */
export function asText(v: unknown): string | null {
  if (typeof v === 'string') return v.trim() || null;
  if (typeof v === 'number') return String(v);
  if (Array.isArray(v) && v.length && v.every((x) => typeof x === 'string')) return String(v[0]).trim() || null;
  return null;
}

const JOB_LABEL: Record<string, string> = { hwprobe: 'Hardware check', fetch: 'Weights download', reference: 'Reference', calibration: 'Baseline', engine: 'Engine build',
  profile: 'Profiling', accounting: 'Profiling', report: 'Report' };
function jobLabel(job: unknown): string {
  const j = String(job ?? '').trim();
  if (!j) return 'GPU';
  return JOB_LABEL[j] ?? (PHASE[j as keyof typeof PHASE] ? phaseLabel(j) : j.replace(/[_-]+/g, ' ').replace(/^\w/, (c) => c.toUpperCase()));
}

const TEST_NAME: Record<string, string> = { tests_rusttest: 'Rust unit tests', tests_resintests: 'Engine tests', tests_cputests: 'CPU tests', cpu_tests: 'CPU tests' };
const isTestKind = (k: string) => /^tests?_|_tests$|selftest/.test(k);

/** A test record in one line: which suite, passed or failed, and the counts when the record has them. */
function testText(k: string, rec: Record<string, any>): string {
  const name = TEST_NAME[k] ?? k.replace(/^tests?_/, '').replace(/_/g, ' ').replace(/\bcpu\b/i, 'CPU').replace(/^\w/, (c) => c.toUpperCase());
  const ok = rec.rc !== undefined && rec.rc !== null ? Number(rec.rc) === 0 : rec.pass !== undefined ? rec.pass === true || rec.pass === 'True'
    : rec.ok !== undefined ? rec.ok === true : null;
  const lines = Array.isArray(rec.result_lines) ? rec.result_lines.join(' ') : String(rec.result_lines ?? rec.summary ?? '');
  const passed = lines.match(/(\d+) passed/)?.[1];
  const failed = lines.match(/(\d+) failed/)?.[1];
  const counts = passed ? ` (${passed} passed${failed && failed !== '0' ? `, ${failed} failed` : ''})` : '';
  return ok === null ? `${name} ran${counts}` : `${name} ${ok ? 'passed' : 'failed'}${counts}`;
}

// ---- explicit verdicts ---------------------------------------------------------------------------------------------
// Pass or fail is shown only from an explicit verdict record (lane A's gate_verdict: {label, pass, checks}); a record
// that a measurement ran says nothing about whether it passed.
export interface VerdictView { short: string; pass: boolean; where: string[]; override: boolean }
export function verdictView(rec: Record<string, any>): VerdictView {
  const label = String(rec.label ?? '');
  const short = label.split(' (')[0].split(' on ')[0].split(';')[0].split(':')[0].trim() || 'change';
  // only checks the verdict judged: its `judged` list when it has one, else the entries with a result of their own.
  // Never its summary text, which has named checks nobody judged.
  const list: any[] = (Array.isArray(rec.checks) ? rec.checks : []).filter((c: any) => c && typeof c.pass === 'boolean' && c.judged !== false
    && (!Array.isArray(rec.judged) || rec.judged.includes(c.check)));
  const failed = list.filter((c) => c.pass === false);
  const override = list.some((c) => c.pass && /override/.test(String(c.fixed_positions?.verdict ?? '')));
  const where = [...new Set<string>(failed.flatMap((c: any) => (c.fixed_positions?.gating_positions ?? []).filter((p: any) => Array.isArray(p) && p.length >= 2)
    .map((p: any) => `row ${p[0]}, position ${p[1]}`)))];
  return { short, pass: rec.pass === true, where, override };
}
/** Fidelity runs by the Modal app that ran them, from the verdicts seen so far: names a run by what it judged. */
const judged = new Map<string, string>();
/** Whether a later record (a note, a replacement) is about a verdict: by its Modal app, or by its gate's tag. */
export function appliesTo(rec: Record<string, any>, ...keys: unknown[]): boolean {
  const on = [rec.applies_to, rec.applies_to_tag].flat().filter(Boolean).map(String);
  return keys.some((k) => !!k && on.includes(String(k)));
}
const NOTE_KIND = 'gate_verdict_note';
const REPLACED_KIND = 'gate_verdict_superseded';
/** What replaced a verdict, in the records' own words: every replacing record, oldest first, none dropped. */
const clean = (s: unknown) => String(s ?? '').trim().replace(/\.$/, '');
const joined = (xs: string[]) => [...new Set(xs.map(clean).filter(Boolean))].join('; ');
type Rec = { kind: string | null; t?: number | null; index?: number; rec: Record<string, any> };
const oldestFirst = (a: Rec, b: Rec) => (a.t ?? 0) - (b.t ?? 0) || (a.index ?? 0) - (b.index ?? 0);
export function replacedText(recs: Rec[], ...keys: unknown[]): { status: string; why: string | null } | null {
  const rs = recs.filter((x) => x.kind === REPLACED_KIND && appliesTo(x.rec, ...keys)).sort(oldestFirst);
  if (!rs.length) return null;
  return { status: joined(rs.map((r) => r.rec.status ?? r.rec.summary ?? 'replaced by a later record')), why: joined(rs.map((r) => r.rec.why)) || null };
}
/** Lane A's notes on a verdict. Nothing in a note is dropped except its address fields. */
const NOTE_ADDRESS = new Set(['t', 'kind', 'applies_to', 'applies_to_tag', 'commit', 'owner', 'by', 'recorded_by', 'show_with_pass']);
const lines = (v: unknown): string[] => (Array.isArray(v) ? v.flatMap(lines) : v && typeof v === 'object' ? [JSON.stringify(v)] : v === null || v === undefined || v === '' ? [] : [String(v)]);
export const noteHead = (r: Record<string, any>): string => String(r.status ?? r.summary ?? r.topic ?? '').trim();
export const noteText = (r: Record<string, any>): string => Object.entries(r).filter(([k]) => !NOTE_ADDRESS.has(k)).flatMap(([k, v]) => lines(v).map((x, i) => (['status', 'summary', 'topic'].includes(k) ? x : i ? `  ${x}` : `${k.replace(/_/g, ' ')}: ${x}`))).join('\n');
/** The notes to show beside a pass: those someone directed (they carry `by`), else the newest note. As written. */
export function besidePass(recs: { kind: string | null; t?: number | null; rec: Record<string, any> }[], ...keys: unknown[]): string[] {
  const n = recs.filter((r) => r.kind === NOTE_KIND && appliesTo(r.rec, ...keys)).sort((a, b) => (b.t ?? 0) - (a.t ?? 0));
  const marked = n.filter((r) => !!r.rec.by);
  return (marked.length ? marked : n.slice(0, 1)).map((r) => noteHead(r.rec)).filter(Boolean);
}
const beside = new Map<string, string[]>();
/** Verdicts replaced by a later record (kind gate_verdict_superseded, applies_to: the verdicts' Modal apps, status: what is
 *  true now). A replaced verdict is never a pass. */
const superseded = new Map<string, string>();
export const supersededBy = (app: unknown): string | null => superseded.get(String(app)) ?? null;
/** "4 verdicts: 2 failed, 2 passed with an override": worst first, so a worse one is never hidden. */
export function countVerdicts(words: string[]): string {
  const order = ['failed', 'rejected', 'superseded', 'withdrawn', 'no clear gain', 'passed with an override', 'passed', 'confirmed'];
  const n = new Map<string, number>();
  for (const w of words) n.set(w, (n.get(w) ?? 0) + 1);
  const rank = (w: string) => (order.indexOf(w) < 0 ? 0 : order.indexOf(w));
  return `${words.length} verdict${words.length === 1 ? '' : 's'}: ${[...n].sort((a, b) => rank(a[0]) - rank(b[0])).map(([w, k]) => `${k} ${w}`).join(', ')}`;
}
/** Verdicts withdrawn by a later erratum, by the Modal app of the verdict. */
const withdrawnApps = new Set<string>();
/** Corrections recorded later, by the Modal app of the verdict they correct. */
const corrected = new Map<string, { t: number | null; summary: string }[]>();
export const correctionsOf = (app: unknown) => corrected.get(String(app)) ?? [];
export function noteVerdicts(recs: { kind: string | null; rec: Record<string, any> }[]): void {
  for (const r of recs) if (r.kind === 'gate_verdict' && r.rec?.after_app && r.rec.label) judged.set(String(r.rec.after_app), verdictView(r.rec).short);
  for (const r of recs) if (r.kind === 'gate_verdict' && r.rec?.after_app) { const b = besidePass(recs as any, r.rec.after_app); if (b.length) beside.set(String(r.rec.after_app), b); }
  for (const r of recs) if (r.kind === REPLACED_KIND) for (const k of [r.rec.applies_to, r.rec.applies_to_tag].flat().filter(Boolean)) { const t = replacedText(recs as Rec[], k); if (t) superseded.set(String(k), t.status); }
  for (const e of recs) if (e.kind === 'erratum') for (const r of recs) if ((r as any).sha === e.rec.corrects && r.rec.after_app) withdrawnApps.add(String(r.rec.after_app));
  for (const r of recs) if (r.kind === 'gate_verdict_correction') for (const app of (r.rec.applies_to ?? []) as string[]) {
    const l = corrected.get(String(app)) ?? [];
    const c = { t: (r as any).t ?? null, summary: String(r.rec.summary ?? '') };
    if (!l.some((x) => x.summary === c.summary)) corrected.set(String(app), [...l, c]);
  }
}
/** What a measurement run measured: the change a verdict names for it, else its engine commit. */
function runSubject(rec: Record<string, any>): string {
  const name = rec.app_id ? judged.get(String(rec.app_id)) : undefined;
  if (name) return name;
  const c = String(rec.commit ?? '').split(' ')[0];
  return c ? `engine ${c.slice(0, 7)}` : 'engine';
}

/** When a saved result was measured, and whether the harness calls it valid. */
const measuredNote = (rec: Record<string, any>): string => `${rec.valid === false ? `, not valid (${rec.invalid_reason ?? 'no reason on record'})` : ''}${rec.measured_at ? `. Measured ${String(rec.measured_at).slice(5, 16)}` : ''}`;
export function eventText(kind: string | null, rec: Record<string, any>): string {
  const k = String(kind ?? '');
  if (isTestKind(k)) return testText(k, rec);
  const ph = rec.phase ? phaseLabel(String(rec.phase)) : '';
  const lever = rec.lever ? cleanLeverTitle(String(rec.lever)) : '';
  switch (k) {
    case 'run_created': return 'Run created';
    case 'orchestrator_start': return 'Started working';
    case 'stop_requested': return 'Stop requested';
    case 'resume_requested': return 'Resumed';
    case 'run_done': return 'Run complete';
    case 'run_stopped': return 'Run stopped';
    case 'run_failed': {
      const at = String(rec.phase ?? (String(rec.summary ?? '').match(/^([a-z_]+):/)?.[1] ?? ''));
      return at ? `Run failed at ${phaseLabel(at).toLowerCase()}` : 'Run failed';
    }
    case 'decision': {
      const what = String(asText(rec.summary) ?? '').split(':')[0].trim();
      return what && what.length < 60 ? `Decision recorded: ${what.charAt(0).toLowerCase()}${what.slice(1)}` : 'Decision recorded';
    }
    case 'run_refused': return 'Run refused';
    case 'phase_start': return `Started ${ph.toLowerCase()}`;
    case 'phase_done': return `Finished ${ph.toLowerCase()}`;
    case 'phase_waiting': return `${ph}: waiting for a GPU`;
    case 'phase_running': return `${ph}: running`;
    case 'phase_failed': return `${ph} failed`;
    case 'phase_refused': return `Refused at ${ph.toLowerCase()}`;
    case 'lever_proposed': return `Proposed: ${lever}`;
    case 'lever_status': return `${({ confirmed: 'Passed its gate', staffed: 'Assigned', testing: 'Testing', rejected: 'Rejected', neutral: 'No clear gain', parked: 'Parked', failed: 'Failed' } as Record<string, string>)[String(rec.status)] ?? LEVER_STATE_INFO[leverState(rec.status)].label}: ${lever}`;
    case 'agent_start': return lever ? `Agent started on ${lever}` : 'Agent started';
    case 'agent_done': return rec.agent ? `Agent ${rec.agent} finished` : 'Agent finished';
    case 'agent_report': return asText(rec.summary) ?? 'Agent reported';
    case 'gate_requested': return `Gate requested: ${lever}`;
    case 'gate_started': return 'Gate started';
    case 'gate_verdict': {
      // lane A's explicit fidelity and accuracy verdicts: {label, pass, checks}; the launcher's lever gates: {verdict, lever}
      if (typeof rec.pass === 'boolean' && rec.label) {
        const v = verdictView(rec);
        const gone = supersededBy(rec.after_app);
        if (gone) return `Gate verdict superseded: ${v.short}. ${gone.charAt(0).toUpperCase()}${gone.slice(1)}`;
        if (withdrawnApps.has(String(rec.after_app))) return `Gate verdict withdrawn: ${v.short}`;
        return rec.pass ? `Gate passed the checks it judged${v.override ? ', with an override' : ''}: ${v.short}${(beside.get(String(rec.after_app)) ?? []).map((x) => `. ${x}`).join('')}` : `Gate failed: ${v.short}${v.where.length ? ` (${v.where.join('; ')})` : ''}`;
      }
      return `${rec.verdict === 'confirmed' ? 'Passed the gate' : rec.verdict === 'neutral' ? 'No clear gain' : rec.verdict === 'rejected' ? 'Rejected' : 'Gated'}: ${lever}`;
    }
    case 'kar_requested': return 'Kernel rewrite requested';
    case 'kar_started': return 'Kernel rewrite started';
    case 'kar_verdict': return `Kernel rewrite: ${rec.op ?? rec.task ?? ''}${isNum(rec.speedup) ? `, ${ratio(rec.speedup)} faster` : ''}`;
    case 'round_start': return `Optimization round ${rec.round} started`;
    case 'round_done': return `Optimization round ${rec.round} finished`;
    case 'integration': return Array.isArray(rec.merged) && rec.merged.length ? `Merged ${rec.merged.length} change${rec.merged.length === 1 ? '' : 's'}` : 'Integration checked';
    case 'stop': return `Stopping rule: ${verdictLabel(String(rec.verdict ?? ''))}`;
    case 'job_done': return `${jobLabel(rec.job)} job ${rec.rc !== undefined && Number(rec.rc) !== 0 ? 'failed' : 'finished'}`;
    case 'job_start': return `${jobLabel(rec.job)} job started${rec.gpu === true || rec.gpu === 'True' ? ' on a GPU' : ''}`;
    // a record that is not labelled standard gives no number here: it may be a development run (the Performance tab lists it)
    case 'agentx_point': return `${String(rec.mode ?? '').startsWith('official') ? `Measured ${int(rec.tput_per_gpu)} total tok/s/GPU at ${num(rec.p90_intvty)} tok/s/user (${usersLabel(Number(rec.conc))})` : `Our engine measured at ${usersLabel(Number(rec.conc))}; the numbers are on the Performance tab`}${measuredNote(rec)}`;
    case 'ref_point': return `Reference measured at ${usersLabel(Number(rec.conc))}${measuredNote(rec)}`;
    case 'agentx_failed': return `A start crashed before any test (${usersLabel(Number(rec.conc))})${measuredNote(rec)}`;
    case 'benchmark_score': return `${String(rec.bench)}: ${String(rec.engine).startsWith('resin') ? `our engine ${String(rec.engine_commit ?? '').slice(0, 7)}` : 'vLLM'} got ${int(rec.right)} of ${int(rec.n)} right${measuredNote(rec)}`;
    case 'engine_note': return `${String(rec.commit)}: ${String(rec.note)}`;
    case 'oracle_recorded': return 'Reference outputs recorded';
    case 'kar_task': return `${rec.id ?? 'Kernel'}: ${kernelStatus(rec.status).label.toLowerCase()}`;
    case 'lane_k_job_start': return `Kernel search started (${String(rec.tag ?? '').replace(/^lane-k-/, '')})`;
    case 'lane_k_job_done': return `Kernel search ended (${String(rec.tag ?? '').replace(/^lane-k-/, '')})`;
    case 'lane_k_engine_bench': return `Kernel benchmark: ${String(rec.task ?? rec.id ?? '').replace(/_/g, ' ')}`;
    case 'op_tests': return rec.rc === 0 ? 'Operator tests passed' : 'Operator tests failed';
    case 'full_model_4xH200': return (rec.startup && rec.startup.ok === false) ? 'Full model failed to start' : `Full model run on 4× H200 (${runSubject(rec)})`;
    case 'gate_verdict_superseded': return `Verdict superseded: ${String(rec.status ?? rec.summary ?? '')}`;
    case 'erratum': return `Erratum: ${String(rec.label ?? rec.summary ?? '').replace(/^Erratum to /, 'to ')}`;
    case 'gate_verdict_correction': return `Verdict corrected: ${(Array.isArray(rec.applies_to) ? rec.applies_to : []).length} gate verdict${(rec.applies_to ?? []).length === 1 ? '' : 's'}`;
    case 'gate_done': {
      const n = Array.isArray(rec.merged) ? rec.merged.filter((m: unknown) => !/^\s/.test(String(m))).length : 0;
      const gone = supersededBy(rec.tag);
      const name = String(rec.tag ?? '').replace(/^gate-/, '').replace(/batch(\d)/, 'batch $1').replace(/-/g, ' ');
      if (gone) return `Gate verdict superseded (${name}). ${gone.charAt(0).toUpperCase()}${gone.slice(1)}`;
      return rec.verdict === 'confirmed' ? (n ? `Merged ${n} change${n === 1 ? '' : 's'} (${name})` : `Confirmed (${name})`) : rec.verdict === 'rejected' ? `Not merged (${name})` : `Gate judged (${name})`;
    }
    // a fidelity run is a measurement, not a verdict: pass or fail comes only from a gate_verdict record
    case 'fidelity_gate': return `Fidelity measured (${String(rec.vllm_tag ?? '').split('-')[0] || 'reference'}, ${runSubject(rec)})`;
    case 'gate_start': return `Integration gate ${String(rec.tag ?? '').replace(/^gate-batch/, 'batch ').replace(/^gate-/, '')} started`;
    case 'gate_note': return `Integration gate ${String(rec.tag ?? '').replace(/^gate-batch/, 'batch ').replace(/^gate-/, '')}: note added`;
    case 'image_build_check': return 'Engine image built';
    case 'vllm_ref_start': return 'Reference benchmark started';
    case 'vllm_ref_done': return 'Reference benchmark finished';
    case 'decode_bench_truncated_1xH200': return 'Decode benchmark (1× H200)';
    case 'handoff': return 'Lane handoff recorded';
    case 'note': return 'Note recorded';
    default: {
      const t = asText(rec.summary) ?? asText(rec.note) ?? asText(rec.text);
      return t ?? k.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
    }
  }
}

/** Events worth a line on the overview: phase changes, gate verdicts, merges, measurements and steering. The rest of
 *  the ledger (jobs, tests, kernel attempts, notes, decisions) stays in the Audit tab. */
export function isMilestone(kind: string | null, rec: Record<string, any>): boolean {
  const k = String(kind ?? '');
  if (/^run_(created|done|failed|stopped|refused)$/.test(k)) return true;
  if (/^phase_(start|done|failed|refused)$/.test(k)) return true;
  if (/^(gate_verdict|gate_verdict_correction|gate_verdict_superseded|gate_done|fidelity_gate|integration|kar_verdict|stop|agentx_point|ref_point|oracle_recorded)$/.test(k)) return true;
  if (k === 'lever_status') return /confirmed|merged|rejected/.test(String(rec.status ?? ''));
  return /^(stop|resume|pause)_requested$|nudge|redirect|proposal|steer|operator_intervention|priority_set/.test(k);
}

export function eventTone(kind: string | null, rec: Record<string, any>): Tone {
  if (isTestKind(String(kind ?? '')) && (rec.rc !== undefined || rec.pass !== undefined || rec.ok !== undefined)) {
    return (rec.rc !== undefined && rec.rc !== null ? Number(rec.rc) === 0 : rec.pass !== undefined ? rec.pass === true || rec.pass === 'True' : rec.ok === true) ? 'good' : 'bad';
  }
  if (String(kind) === 'gate_done' && supersededBy(rec.tag)) return 'warn';
  if (String(kind) === 'gate_done') return rec.verdict === 'confirmed' ? 'good' : rec.verdict === 'rejected' ? 'bad' : 'neutral';
  if (['gate_verdict_correction', 'gate_verdict_superseded', 'erratum'].includes(String(kind)) || (String(kind) === 'gate_verdict' && (withdrawnApps.has(String(rec.after_app)) || supersededBy(rec.after_app)))) return 'warn';
  if (String(kind) === 'gate_verdict' && typeof rec.pass === 'boolean') return rec.pass ? (verdictView(rec).override ? 'warn' : 'good') : 'bad';
  if (String(kind) === 'fidelity_gate') return 'neutral';
  const k = String(kind ?? '');
  if (/failed|refused/.test(k) || rec.error || (k === 'op_tests' && rec.rc !== 0) || (k === 'full_model_4xH200' && rec.startup?.ok === false)) return 'bad';
  if (k === 'gate_verdict') return rec.verdict === 'confirmed' ? 'good' : rec.verdict === 'rejected' ? 'bad' : 'neutral';
  if (k === 'phase_done' || k === 'run_done' || (k === 'op_tests' && rec.rc === 0)) return 'good';
  return 'neutral';
}
