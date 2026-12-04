// The run page around the owner's stages (docs/researcher_spec.md, v0 to v4). Mockup of Dec 3, at /next/runs/:id.
// It answers one question at a glance: where is this run, and is it winning? Every number comes from a record and opens
// its source on click; measured numbers carry a solid dot, calculated ones a hollow ring. Nothing here is typed in.
import { runDetail, type Point, type RunDetail } from '../api';
import { h, mount, type Child } from '../dom';
import { icon } from '../icons';
import { dateTime, duration, int, num, seconds, stamp } from '../format';
import { modelName, pts, refEngine, refLabel, std, statusInfo, usersLabel, type Pt } from '../model';
import type { Params } from '../router';
import { link } from '../ui';
import { LINE, METRICS, measuredFor, pctOf, pctText, type Target } from '../targets';
import { accountingSection, type Accounting } from './next-accounting';
import { steerSection } from './next-steer';

export type Kind = 'measured' | 'calculated' | 'inferred' | 'unstated' | 'count';
interface Finding { title: string; value: number | string | null; unit: string | null; kind: Kind; note: string | null; source: Record<string, unknown>; from?: From | null }
/** where a value came from when it is another run's (the evidence join: no box empty while a record exists) */
export interface From { run: string; t: number | null; setting?: string | null; stage?: string | null }
/** a running load's latest snapshot (infra/launcher/live_load.py): live, not final */
interface LiveSnap { t: number; elapsed_s: number | null; seq: number | null; final: false; note: string; lines: string[]; source: string }
interface Pending { stage: string; what: string; run_id: string; since: number; source: string; live?: LiveSnap | null }
interface DevSide { tput_per_gpu: number | null; p50_intvty: number | null; p90_intvty: number | null; p90_ttft: number | null; valid: boolean;
  invalid_reason: string | null; run: string | null; t: number | null; tag: string | null; source: Record<string, unknown> }
interface Key { label: string; value: number | string; unit?: string; kind: Kind; note?: string; detail?: string; source: Record<string, unknown>;
  from?: From | null; development?: boolean; test?: string; ours?: DevSide; reference?: DevSide | null }
type StateName = 'not_started' | 'running' | 'waiting' | 'done' | 'failed' | 'no_gate' | 'skipped';
interface Stage { id: string; name: string; question: string; records: number; first: number | null; last: number | null;
  state: StateName; label: string; key: Key | null; findings: Finding[]; people?: number; own_key?: Key | null; pending?: Pending[]; gap?: string | null }
interface Person { t: string; by: string; kind: string; title: string; text: string; when: 'before launch' | 'after launch' | null }
interface Step { label: string; measured: number; bound: number; projected: number | null; layout: string; binds: string; hardware: string | null; context: string; bound_context: string;
  source: Record<string, unknown>; bound_source: Record<string, unknown>; from?: From | null }
interface Stages { run: string; by_app: boolean; current: string; stages: Stage[]; step: Step | null;
  meta: { model: string | null; hardware: { gpu: string; count: number } | null; stage: string | null; reference: string | null }; launcher_knows: boolean;
  hardware: { gpu: string | null; measured: unknown[]; roofline_from: string | null };
  unsorted: { records: number }; people: { count: number; owner: number; lead: number; before_launch: number; after_launch: number; items: Person[] };
  targets?: { items: Target[]; source: string | null; who: string | null; at: string | null }; fixed_points?: Point[]; time_accounting?: Accounting[]; now: number;
  v1?: V1 | null }
/** a stage-v1 run's own measurements against its bounds, what it builds on and its open blocking gaps (arc/stages_app.v1_scenarios) */
interface BuildsOnPart { run: string; ref?: string; ok?: boolean; file?: string; kind?: string; summary?: string }
interface V1 { builds_on: { v0: BuildsOnPart | null; v05: BuildsOnPart | null; who?: string; t?: string; why?: string } | null;
  blocking_gaps: { id: string; gap: string; why: string; t: string }[]; layout: string | null; setting: string | null; summary_file: string | null;
  scenarios: { scenario: string; kind: string; batch: number | null; prompt_tokens: number | null; window: string | null; k: number | null; measured_ms: number | null;
    busy_ms: number | null; bound_ms: number | null; binds: string | null; hardware: string | null; speed_of_light_pct: number | null;
    source: { file?: string; what?: string }; bound_source: { file?: string; row?: string; how?: string; layout?: string } }[] }
interface StageRun { id: string; model: string | null; hardware: { gpu: string; count: number } | null; stage: string | null; by_app: boolean }

const LOADS = [1, 2, 4, 8, 16, 32, 64, 128];   // the fixed benchmark's loads (docs/benchmark_fixed.md)
const FIRST_LOAD = 16;                          // its first load to run, and the one the headline compares
const POLL_MS = 15_000;
const iso = (t: string | number | null | undefined): number | null => (t === null || t === undefined ? null : typeof t === 'number' ? t : Date.parse(t) / 1000);
const fmt = (v: number) => (Math.abs(v) >= 100 ? int(v) : num(v));

// ---------- popovers: one open at a time, closed by a click outside or Escape ----------
let open: { el: HTMLElement; anchor: HTMLElement } | null = null;
export function closePop(): void {
  if (!open) return;
  open.anchor.setAttribute('aria-expanded', 'false');
  open.el.remove();
  open = null;
}
document.addEventListener('pointerdown', (e) => { if (open && !open.el.contains(e.target as Node) && !open.anchor.contains(e.target as Node)) closePop(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && open) { const a = open.anchor; closePop(); a.focus(); } });
window.addEventListener('scroll', () => closePop(), { passive: true });

export function pop(anchor: HTMLElement, ...content: Child[]): void {
  if (open?.anchor === anchor) { closePop(); return; }
  closePop();
  const el = h('div', { class: 'nx-pop', role: 'dialog' }, ...content);
  (anchor.closest('.nx') ?? document.body).append(el);
  const r = anchor.getBoundingClientRect(), w = el.offsetWidth, ht = el.offsetHeight;
  el.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, r.left))}px`;
  el.style.top = `${r.bottom + 8 + ht < innerHeight ? r.bottom + 8 : Math.max(8, r.top - ht - 8)}px`;
  anchor.setAttribute('aria-expanded', 'true');
  open = { el, anchor };
}

/** An explanation, behind an (i) button: never a paragraph on the page. */
export function info(label: string, ...paras: string[]): HTMLElement {
  const b = h('button', { class: 'nx-info', type: 'button', 'aria-label': `About ${label}`, 'aria-expanded': 'false' }, icon('info'));
  b.addEventListener('click', () => pop(b, h('div', { class: 'pop-title' }, label), ...paras.map((p) => h('p', { class: 'muted', style: 'margin-top:8px' }, p))));
  return b;
}

export type Src = [string, Child][];
const NAMES: Record<string, string> = { stream: 'Ledger stream', kind: 'Record kind', t: 'Recorded', commit: 'Commit', app: 'Modal app', file: 'File',
  row: 'Roofline row', binds: 'What binds', hardware: 'Hardware values', settings: 'Settings', rank: 'GPU rank', kb: 'KB finding',
  measured_by: 'Measured by', date: 'Date', measured: 'Measured', bound: 'Bound' };
export const srcRows = (s: Record<string, unknown>): Src => Object.entries(s).filter(([, v]) => v !== null && v !== undefined && v !== '')
  .map(([k, v]) => [NAMES[k] ?? k, typeof v === 'string' && /^\d{4}-\d\d-\d\dT/.test(v) ? dateTime(iso(v)) : /^(commit|app|file|row|kb)$/.test(k) ? h('span', { class: 'mono' }, String(v)) : String(v)]);

/** A number that opens its source: what it is, measured or calculated, and the record, file, commit and settings behind it. */
export function numBtn(text: string, unit: string | null, kind: Kind, src: Src, mark = true): HTMLElement {
  const b = h('button', { class: 'nx-num', type: 'button', 'aria-expanded': 'false', 'aria-label': `${text}${unit ? ` ${unit}` : ''}, ${kind}. Show its source.` },
    kind !== 'count' && mark ? h('span', { class: `nx-mark ${kind}`, 'aria-hidden': 'true' }) : null,
    h('span', { class: kind === 'calculated' ? 'nx-calc' : '' }, text), unit ? h('span', { class: 'nx-unit' }, unit) : null);
  b.addEventListener('click', (e) => {
    e.stopPropagation();
    pop(b, h('div', { class: 'pop-title' }, kind !== 'count' ? h('span', { class: `nx-mark ${kind}` }) : null,
      kind === 'measured' ? 'Measured' : kind === 'calculated' ? 'Calculated' : kind === 'inferred' ? 'Inferred: measured time, named by a rule' : kind === 'unstated' ? 'Basis not stated' : 'Counted from records'),
    h('dl', null, src.filter(([, v]) => v !== null && v !== undefined && v !== '').flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])));
  });
  return b;
}

// ---------- the fixed benchmark, from the standard points only ----------
interface Bench { ours: Map<number, Pt>; ref: Map<number, Pt>; newest: string | null; newestHasStandard: boolean }
/** The latest valid standard point for each engine and load: the run's own points and every fixed-benchmark point of the
 *  same model on the same machine (/stages fixed_points, from the fixed benchmark runs), never an older one. */
function bench(run: RunDetail | null, fixed: Point[] = []): Bench {
  const p = run?.pareto;
  const fx = (role: string) => std(fixed.filter((x) => (x as { role?: string }).role === role));
  const every = [...pts(p?.ours?.latest), ...pts(p?.ours?.history), ...fx('ours')];
  const newest = buildOf([...every].sort((a, b) => (b.t ?? 0) - (a.t ?? 0))[0]);
  const pick = (list: Pt[]) => {
    const m = new Map<number, Pt>();
    for (const x of list) if (x.valid && (!m.has(x.conc) || (x.t ?? 0) > (m.get(x.conc)!.t ?? 0))) m.set(x.conc, x);
    return m;
  };
  const oursStd = [...std(p?.ours?.latest), ...std(p?.ours?.history), ...fx('ours')];
  return { ours: pick(oursStd), ref: pick([...std(p?.reference?.points), ...fx('reference')]), newest, newestHasStandard: oursStd.some((x) => buildOf(x) === newest && x.valid) };
}
/** a commit shortened to 7 characters; a named setting (frozen-1203) in full */
/** what a point was measured on: its commit, else its named setting (fixed-benchmark points record no commit yet) */
const buildOf = (p: Pt | undefined): string | null => (p ? p.commit ?? (p.setting ? `setting ${p.setting}` : null) : null);
/** a build for a sentence: "build 29e7fa5", or "setting frozen-1203" */
const buildText = (b: string | null) => (!b ? 'an unrecorded build' : b.startsWith('setting ') ? b : `build ${short(b)}`);
/** The development results per load, when the standard benchmark has none: ours (the newest valid) and the reference's
 *  from the same test (same mode, same load), valid or not. Never set against each other: shown side by side, labelled. */
function devBench(run: RunDetail | null, fixed: Point[] = []): { ours: Map<number, Pt>; ref: Map<number, Pt> } {
  const p = run?.pareto;
  const all = (role: string, own: Point[]) => [...pts(own), ...pts(fixed.filter((x) => (x as { role?: string }).role === role))].filter((x) => x.mode !== 'official');
  const ours = new Map<number, Pt>(), ref = new Map<number, Pt>();
  for (const x of all('ours', [...(p?.ours?.latest ?? []), ...(p?.ours?.history ?? [])])) if (x.valid && (!ours.has(x.conc) || (x.t ?? 0) > (ours.get(x.conc)!.t ?? 0))) ours.set(x.conc, x);
  const refs = all('reference', p?.reference?.points ?? []);
  for (const [c, o] of ours) {
    const same = refs.filter((r) => r.conc === c && (r.modeDetail ?? r.mode) === (o.modeDetail ?? o.mode)).sort((a, b) => (b.t ?? 0) - (a.t ?? 0))[0];
    if (same) ref.set(c, same);
  }
  return { ours, ref };
}
/** milliseconds, one rounding everywhere: two decimals under 10, one under 100, whole above */
const msText = (v: number) => (Math.abs(v) < 10 ? v.toFixed(2) : Math.abs(v) < 100 ? v.toFixed(1) : int(v));
const short = (c: string | null | undefined) => (c ? (/^[0-9a-f]{8,}$/.test(String(c)) ? String(c).slice(0, 7) : String(c)) : null);
function ptSrc(p: Pt, who: string): Src {
  // a corrected point: the corrected mode, the correction's own words and date, then the settings as first recorded
  const c = p.correction;
  return [['What', `${who}, ${usersLabel(p.conc)}`],
    ...(c ? [['Mode', `${p.modeDetail ?? p.mode}, by a correction`], ['Correction', `${c.why}${c.t ? ` (recorded ${dateTime(c.t)})` : ''}`], ['First recorded as', p.settings ?? 'not recorded']] as Src
      : [['Settings', p.settings ?? p.modeDetail ?? 'not recorded']] as Src),
    ['Commit', p.commit ? h('span', { class: 'mono' }, short(p.commit)) : p.record ? 'not recorded by the runner' : null],
    ['Setting', p.setting ? h('span', { class: 'mono' }, p.setting) : null], ['Engine source', p.engineSrc ? h('span', { class: 'mono' }, p.engineSrc) : null],
    ['Acceptance', p.forcedAcceptance ? `forced to ${p.forcedAcceptance} by the setting: not the model's own` : null], ['Test', p.tag ? h('span', { class: 'mono' }, p.tag) : null],
    ['Run', p.runId ? h('span', { class: 'mono' }, p.runId) : null],
    ['Modal app', p.appId ? h('span', { class: 'mono' }, p.appId) : null], ['Measured', p.t ? dateTime(p.t) : null],
    ['Requests', p.requests !== null ? `${int(p.requests)}${p.errors ? `, ${int(p.errors)} failed` : ', none failed'}` : null],
    ['Valid', p.valid ? 'yes, by the harness' : `no: ${p.invalidReason ?? 'no reason on record'}`], ['Note', p.note ?? null], ['Record', p.record ?? 'ledger stream points']];
}

// ---------- states ----------
const STATE_TONE: Record<StateName, string> = { not_started: 'idle', skipped: 'idle', no_gate: 'neutral', running: 'run', waiting: 'warn', failed: 'bad', done: 'good' };
const STATE_ICON: Partial<Record<StateName, string>> = { done: 'check', failed: 'x', waiting: 'hourglass', running: 'play' };

// ---------- the page ----------
export function nextRunPage(root: HTMLElement, params: Params): () => void {
  const id = params.id;
  const page = h('div', { class: 'nx' });
  root.append(page);
  let d: Stages | null = null, run: RunDetail | null = null, runs: StageRun[] = [], err: string | null = null, runErr = false;
  let opened: string | null = null, allPeople = false, metric: 'y' | 'x' | 'ttft' = 'y';
  const metricNow = () => metric;
  const shownPeople = new Set<string>();
  const draw = () => { if (!open) mount(page, ...view()); };
  let steerEl: HTMLElement | null = null;   // made once, when the run is known to be the app's: it keeps its own state
  /** "from run X, setting Y, at T": a value another run of this model measured */
  const fromText = (f: From) => `From run ${f.run}${f.setting ? `, setting ${f.setting}` : ''}${f.t ? `, ${dateTime(f.t)}` : ''}`;
  const fromEl = (f: From | null | undefined) => (f ? h('div', { class: 'small nx-from nx-one', title: fromText(f) }, fromText(f)) : null);
  /** what the app is doing to get a value nobody has measured, or a red gap when nothing is */
  /** a running load's latest snapshot, under its pending line: when it was taken and what it saw; never a result */
  const liveEl = (p: Pending) => !p.live ? null : h('div', { class: 'small nx-live', title: `${p.live.note} (${p.live.source})` },
    h('div', { class: 'nx-one' }, `Live, not final: ${p.what}, at ${dateTime(p.live.t)}`
      + (p.live.elapsed_s != null ? `, ${Math.round(p.live.elapsed_s / 60)} min into the load` : '')),
    h('ul', { class: 'nx-live-lines' }, p.live.lines.map((l) => h('li', null, l))));
  const pendingEl = (s: Stage | undefined) => !s ? null : (s.pending ?? []).length
    ? h('div', null,
      h('div', { class: 'small nx-pending nx-one', title: s.pending!.map((p) => `${p.what}, run ${p.run_id}, since ${dateTime(p.since)} (${p.source})`).join('; ') },
        (s.pending![0] as { state?: string }).state === 'queued' ? `Waiting for a GPU since ${dateTime(s.pending![0].since)}: ${s.pending![0].what}`
          : `Started ${dateTime(s.pending![0].since)}, no result yet: ${s.pending![0].what}`),   // queued: posted, its GPU lease not acquired yet
      ...s.pending!.map(liveEl))
    : s.gap ? h('div', { class: 'small nx-gap' }, h('span', { class: 'nx-state bad' }, icon('alert'), 'Nothing queued')) : null;
  /** which run measured a point, with what build or named setting, and when: shown wherever a point is used */
  const whence = (p: Pt): string => [p.setting ? `setting ${p.setting}` : p.commit ? `build ${short(p.commit)}` : null,
    `run ${p.record ? p.runId : id}`, p.t ? dateTime(p.t) : null].filter(Boolean).join(', ');

  const view = (): Child[] => {
    if (err && !d) return [h('p', { class: 'muted' }, err)];
    if (!d) return [h('div', { class: 'nx-skel', style: 'width:240px' }), h('div', { class: 'nx-skel', style: 'margin-top:24px;height:160px' })];
    return [header(), blockingGaps(), summary(), d.by_app ? null : notice(), targetsSection(), spine(), fixedBench(), qualitySection(),
      accountingSection(d.time_accounting, run ? refLabel(refEngine(run)) : d.meta.reference ? refLabel(d.meta.reference) : 'Reference', id,
        new Map([...bench(run, d.fixed_points).ours].map(([c, p]) => [c, p.setting ?? null]))), steerEl, people()];
  };
  const ready = () => run !== null || runErr;

  const header = () => {
    const model = run?.model ?? d!.meta.model ?? id, hw = run?.hardware ?? d!.meta.hardware;
    const st = run ? statusInfo(run.status) : null;
    const others = runs.filter((r) => r.id !== id);
    return h('div', null,
      h('nav', { class: 'nx-crumbs', 'aria-label': 'Breadcrumb' }, link('/runs', 'Runs'), h('span', null, '/'), h('span', null, modelName(model))),
      h('div', { class: 'nx-head' },
        h('div', null, h('h1', null, modelName(model), d!.meta.stage ? h('span', { class: 'nx-tag' }, `stage ${d!.meta.stage} run`) : null),
          h('div', { class: 'nx-meta' },
            hw ? h('span', null, `${hw.count}× ${hw.gpu}`) : null,
            run || d!.meta.reference ? h('span', null, `Reference: ${run ? refLabel(refEngine(run)) : refLabel(d!.meta.reference)}`) : null,
            h('span', null, 'Fixed benchmark: InferenceX AgentX, 3,600 s a load',
              info('the fixed benchmark', 'One benchmark per run, fixed at v0 and never changed: InferenceX AgentX with its standard settings, 3,600 seconds a load, loads of 1 to 128 users.',
                'Other settings are development runs, and they are never compared with the reference. Source: docs/benchmark_fixed.md.')),
            h('span', null, `${d!.by_app ? 'Started by the app' : 'Built by agents'}${st ? `, ${st.label.toLowerCase()}` : ''}`))),
        h('div', { class: 'nx-legend', 'aria-label': 'Legend' },
          h('span', null, h('span', { class: 'nx-mark measured' }), 'Measured'), h('span', null, h('span', { class: 'nx-mark calculated' }), 'Calculated'),
          h('span', null, 'Click a number for its source'))),
      others.length ? h('div', { class: 'nx-runs' }, h('span', { class: 'small muted' }, 'Other runs:'), others.map((r) => {
        const name = r.model ? modelName(r.model) : r.id.split(/-h\d+x\d+/)[0].split('-').map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join('-');
        const a = link(`/next/runs/${encodeURIComponent(r.id)}`, name, h('span', { class: 'faint' }, ` ${r.by_app ? `app, stage ${r.stage ?? ''}` : 'agents'}`));
        a.className = 'nx-run-chip';
        a.title = r.id;
        return a;
      })) : null);
  };

  const summary = () => {
    const ref = run ? refLabel(refEngine(run)) : d!.meta.reference ? refLabel(d!.meta.reference) : 'the reference';
    const b = bench(run, d?.fixed_points), o = b.ours.get(FIRST_LOAD), r = b.ref.get(FIRST_LOAD);
    const label = h('div', { class: 'nx-label' }, `Fixed benchmark, ${FIRST_LOAD} users`,
      info('this result', `Our engine's newest standard result at ${usersLabel(FIRST_LOAD)}, divided by ${ref}'s on the same GPUs and settings, run by us.`,
        'Total tok/s/GPU counts prompt and reply tokens. Interactivity is the tokens per second each user sees (p90).'));
    let res: HTMLElement;
    if (!ready()) res = h('div', null, label, h('div', { class: 'nx-skel', style: 'margin-top:16px;width:160px;height:40px' }));
    else if (!o || !r) {
      const v4 = d!.stages.find((x) => x.id === 'v4'), k = v4?.key;
      res = h('div', null, label, h('div', { class: 'nx-hero none' }, 'No standard result yet'),
        h('div', { class: 'nx-sub' }, o ? `${ref} has no standard result at this load yet.` : 'Our engine has not been measured with the fixed benchmark yet.'),
        k?.development ? devLine(k) : null,
        k?.development ? fromEl(k.from) : null, pendingEl(v4));
    }
    else {
      const older = b.newest && buildOf(o) !== b.newest;
      res = h('div', null, label,
        h('div', { class: 'nx-hero' }, numBtn(`${num(o.y / r.y)}×`, ref, 'measured', [['What', `Ours ÷ ${ref}, total tok/s/GPU, ${usersLabel(FIRST_LOAD)}`], ['Ours', `${int(o.y)}, ${whence(o)}`], [ref, `${int(r.y)}, ${whence(r)}`], ['Worked out', 'here, from the two measured points']])),
        h('div', { class: 'nx-sub' }, 'Total tok/s/GPU ', numBtn(int(o.y), null, 'measured', ptSrc(o, 'Our engine'), false), ' against ', numBtn(int(r.y), null, 'measured', ptSrc(r, ref), false)),
        h('div', { class: 'nx-sub' }, 'Interactivity ', numBtn(num(o.x), null, 'measured', ptSrc(o, 'Our engine'), false), ' against ', numBtn(num(r.x), 'tok/s/user', 'measured', ptSrc(r, ref), false)),
        h('div', { class: 'nx-sub nx-whence' }, `Ours: ${whence(o)}. ${ref}: ${whence(r)}.`),
        older ? h('div', { class: 'nx-sub' }, h('span', { class: 'nx-state warn' }, icon('alert'), `Earlier: ${buildText(buildOf(o))}. The newest engine, ${buildText(b.newest)}, has no standard result yet.`)) : null);
    }
    return h('section', { class: 'nx-panel nx-summary', 'aria-label': 'Summary' }, res, sol(), personCount());
  };

  /** The product in one picture: a step's measured time against its speed of light (its lower bound). */
  const sol = () => {
    const s = d!.step;
    const label = h('div', { class: 'nx-label' }, 'Speed of light',
      info('speed of light', 'The lower bound is the least time the step can take on this hardware: the bytes it must read over memory bandwidth, its math over peak compute, and its messages over the links, whichever is largest (arc/planner/roofline.py).',
        'The measured bar is the step as the engine runs it now. The goal is no gap.'));
    if (!s) return h('div', null, label, h('div', { class: 'nx-value' }, 'Not measured anywhere yet'),
      h('div', { class: 'nx-sub' }, 'No run of this model on these GPUs has a measured decode step with a roofline bound.'), pendingEl(d!.stages.find((x) => x.id === 'v1')));
    const max = Math.max(s.measured, s.bound, s.projected ?? 0);
    const bar = (v: number, cls: string) => h('div', { class: 'nx-solbar' }, h('i', { class: cls, style: `width:${(100 * v) / max}%` }));
    return h('div', null, label,
      h('div', { class: 'nx-value' }, `${Math.round((100 * s.bound) / s.measured)}%`, h('span', { class: 'nx-unit' }, `${s.label.toLowerCase()}, bound ÷ measured`)),
      h('div', { class: 'nx-sol' },
        h('div', { class: 'nx-sol-row' }, h('span', { class: 'small muted' }, 'Measured'), bar(s.measured, 'measured'),
          numBtn(msText(s.measured), 'ms', 'measured', [['What', `${s.label}, as the engine runs it`], ['Context', s.context], ...srcRows(s.source)], false)),
        h('div', { class: 'nx-sol-ctx small faint' }, s.context),
        h('div', { class: 'nx-sol-row' }, h('span', { class: 'small muted' }, 'Bound'), bar(s.bound, 'calculated'),
          numBtn(msText(s.bound), 'ms', 'calculated', [['What', `Lower bound, ${s.label.toLowerCase()}, ${s.layout}`], ['Context', s.bound_context], ['Binds', s.binds], ['Hardware values', s.hardware ?? 'not recorded'], ...srcRows(s.bound_source)], false)),
        h('div', { class: 'nx-sol-ctx small faint' }, `${s.layout}, ${s.bound_context}`),
        s.projected ? h('div', { class: 'nx-sol-row' }, h('span', { class: 'small muted' }, 'Projected'), bar(s.projected, 'projected'),
          numBtn(msText(s.projected), 'ms', 'calculated', [['What', `Projection, ${s.label.toLowerCase()}, ${s.layout}: the bound plus the message times measured on these GPUs`], ['Context', s.bound_context], ...srcRows(s.bound_source)], false)) : null),
      s.hardware === 'datasheet' ? h('div', { class: 'nx-sub small' }, 'Bound from datasheet hardware values. Measured values make it a little longer.') : null,
      fromEl(s.from));
  };

  const personCount = () => h('div', null, h('div', { class: 'nx-label' }, 'Steps needing a person',
    info('steps needing a person', d!.by_app ? 'In a run the app started: each intervention its operator recorded (code fixed between tries, a resume), before or after launch, and any stop or resume no account covers. An intervention marked as recorded in error is not counted.'
      : 'Each decision or correction the lead or the owner recorded for this run (its decisions stream, which only the lead writes). Observations are not counted.', 'The goal for a run is zero.')),
  h('div', { class: 'nx-value' }, h('a', { href: '#people', class: 'nx-num', 'aria-label': `${d!.people.count} steps needed a person. Show the list.` }, int(d!.people.count))),
  h('div', { class: 'nx-sub' }, d!.by_app ? (d!.people.count ? `${int(d!.people.before_launch)} before launch, ${int(d!.people.after_launch)} after` : 'none so far')
    : `${int(d!.people.owner)} by the owner, ${int(d!.people.lead)} by the lead`));

  /** The published numbers this run is judged against, ours next to each as a percent, and the 95% line. */
  // the run's model, GPUs and benchmark: a target counts only for these (arc/targets.py); the fixed benchmark is AgentX standard
  const runFacts = () => ({ model: run?.model ?? d!.meta.model, hardware: run?.hardware ?? d!.meta.hardware, bench: 'AgentX standard' });
  const noMatch = (t: Target, who: ReturnType<typeof runFacts>): string => {
    if (who.model && t.model !== who.model) return `not this model (${t.model})`;
    if (who.hardware && (t.hardware.gpu !== who.hardware.gpu || t.hardware.count !== who.hardware.count)) return `other hardware (${t.hardware.count}× ${t.hardware.gpu})`;
    if (t.benchmark.name !== who.bench) return `another benchmark (${t.benchmark.name})`;
    return 'not measured yet';
  };

  /** With no targets of its own, a run is judged against the reference's standard results, measured by us on the same
   *  GPUs and benchmark: one target per metric at each load vLLM was measured at. */
  const refTargets = (b: Bench): { t: Target; p: Pt }[] => {
    const who = runFacts();
    if (!who.model || !who.hardware) return [];
    return [...b.ref.values()].sort((a, c) => a.conc - c.conc).flatMap((p) => {
      const base = { users: p.conc, benchmark: { name: 'AgentX standard', settings: {} }, hardware: who.hardware!, model: who.model!,
        source: `measured by us, ${whence(p)}`, date: p.t ? new Date(p.t * 1000).toISOString().slice(0, 10) : '' };
      const list: (Target | null)[] = [
        { ...base, metric: 'total_tok_s_gpu', value: p.y, unit: 'tok/s/GPU', better: 'higher' },
        typeof p.outputY === 'number' && p.outputY > 0 ? { ...base, metric: 'output_tok_s_gpu', value: p.outputY, unit: 'tok/s/GPU', better: 'higher' } : null,
        p.ttft ? { ...base, metric: 'ttft_p90_s', value: p.ttft, unit: 's', better: 'lower' } : null,
        { ...base, metric: 'interactivity_p90', value: p.x, unit: 'tok/s/user', better: 'higher' }];
      return list.filter((t): t is Target => !!t).map((t) => ({ t, p }));
    });
  };

  const targetsSection = () => {
    const tg = d!.targets, own = tg?.items ?? [];
    const ref = run ? refLabel(refEngine(run)) : 'the reference';
    const fromRef = !own.length && ready() ? refTargets(bench(run, d?.fixed_points)) : [];
    const items = own.length ? own : fromRef.map((x) => x.t);
    const refPoint = new Map(fromRef.map((x) => [x.t, x.p]));
    const head = h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, own.length || !fromRef.length ? 'Against the published numbers' : `Against ${ref}, measured`),
      info('the targets', `Each target is a published number with its source and benchmark. Ours is shown as a percent of it: measured over target when higher is better, target over measured when lower is better. The bar is ${Math.round(LINE * 100)}%.`,
        tg?.source ? `The targets come from ${tg.source}${tg.who ? `, set by ${tg.who}` : ''}${tg.at ? ` at ${dateTime(iso(tg.at))}` : ''}.`
          : fromRef.length ? `This run has no targets of its own, so its targets are ${ref}'s standard results, measured by us on the same GPUs with the same benchmark.` : 'This run has no targets.')));
    const v4k = d!.stages.find((x) => x.id === 'v4')?.key;
    if (!items.length) return h('section', { class: 'nx-section', 'aria-label': 'Targets' }, head, h('div', { class: 'nx-panel', style: 'padding:16px 24px' },
      h('p', { class: 'muted' }, ready() ? `No targets set for this run, and no standard result of ${ref} to judge it against.` : 'Loading'),
      ready() && v4k?.development ? [h('p', { class: 'small muted', style: 'margin-top:8px' }, 'No percent of target is worked out from a development run. Its numbers, beside the reference\u2019s from the same test:'), devLine(v4k)] : null));
    const b = bench(run, d?.fixed_points), who = runFacts();
    const rows = items.map((t) => {
      const m = METRICS[t.metric], got = ready() ? measuredFor(t, b.ours, who) : null, pc = got ? pctOf(t, got.value) : null;
      const where = [`${int(t.users)} user${t.users === 1 ? '' : 's'}`, t.context ? `${int(t.context)}-token context` : null].filter(Boolean).join(', ');
      const meets = pc !== null && pc >= LINE;
      return h('tr', { dataset: { metric: t.metric } },
        h('td', null, h('div', { class: 'medium' }, m?.label ?? t.metric), h('span', { class: 'row-sub' }, where || 'no load given')),
        h('td', { dataset: { col: refPoint.has(t) ? `${ref}, measured` : 'Published' } }, refPoint.has(t) ? numBtn(num(t.value), t.unit, 'measured', ptSrc(refPoint.get(t)!, ref), false)
          : numBtn(num(t.value), t.unit, 'measured', [['What', `Published ${m?.label ?? t.metric}${where ? `, ${where}` : ''}`], ['Benchmark', `${t.benchmark.name} ${JSON.stringify(t.benchmark.settings)}`],
            ['Hardware', `${t.hardware.count}× ${t.hardware.gpu}`], ['Model', t.model], ['Source', t.source], ['Date', t.date], ['Note', t.note ?? null], ['Better', t.better]], false),
          h('span', { class: `row-sub${refPoint.has(t) ? ' nx-whence-sub' : ''}` }, refPoint.has(t) ? `${ref}, ${t.source}` : `${t.benchmark.name}, ${t.date}`)),
        h('td', { dataset: { col: 'Ours' } }, got ? [numBtn(num(got.value), t.unit, 'measured', ptSrc(got.point, 'Our engine'), false), h('span', { class: 'row-sub nx-whence-sub' }, whence(got.point))]
          : h('span', { class: 'faint small' }, ready() ? noMatch(t, who) : '')),
        h('td', { class: 'nx-tg-cell' }, pc === null ? h('span', { class: 'faint small' }, '\u2013')
          : h('div', { class: 'nx-tg' }, h('div', { class: 'nx-tg-bar', role: 'img', 'aria-label': `${Math.round(pc * 100)}% of target; the line is at ${Math.round(LINE * 100)}%` },
            h('i', { class: meets ? 'good' : 'warn', style: `width:${Math.min(100, (pc / 1.2) * 100)}%` }), h('b', { style: `left:${(LINE / 1.2) * 100}%`, title: `${Math.round(LINE * 100)}% line` })),
          h('span', { class: `nx-state ${meets ? 'good' : 'warn'}` }, pctText(pc)))));
    });
    return h('section', { class: 'nx-section', 'aria-label': 'Targets' }, head,
      h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table nx-targets' },
        h('thead', null, h('tr', null, h('th', null, 'Measure'), h('th', null, own.length ? 'Published' : `${ref}, measured`), h('th', null, 'Ours'), h('th', null, `% of target (line at ${Math.round(LINE * 100)}%)`))),
        h('tbody', null, rows))));
  };

  /** the reference engine's name: the run's, else the stage run's spec, else "the reference" */
  const refName_ = () => (run ? refLabel(refEngine(run)) : d?.meta.reference ? refLabel(d.meta.reference) : 'the reference');
  /** A development result of ours, always beside the reference's number from the same test (or saying it has none). */
  const devLine = (k: Key) => {
    const o = k.ours as DevSide | undefined, r = k.reference as DevSide | null | undefined, refName = refName_();
    const src = (x: DevSide, who: string): Src => [['What', `${who}, development run (${k.test ?? 'not standard'}), ${usersLabel(FIRST_LOAD)}`], ['Run', h('span', { class: 'mono' }, x.run ?? '')],
      ['Test', x.tag ? h('span', { class: 'mono' }, x.tag) : null], ['Measured', x.t ? dateTime(x.t) : null], ['Valid', x.valid ? 'yes, by the harness' : `no: ${x.invalid_reason ?? 'no reason recorded'}`],
      ['Record', h('span', { class: 'mono' }, String(x.source?.file ?? ''))]];
    const pair = (label: string, a: number | null | undefined, b: number | null | undefined, f: (v: number) => string, unit: string) =>
      h('div', { class: 'nx-sub' }, `${label}: ours `, typeof a === 'number' ? numBtn(f(a), unit, 'measured', src(o!, 'Ours'), false) : 'not recorded',
        ` against ${refName} `, r && typeof b === 'number' ? numBtn(f(b), unit, 'measured', src(r, refName), false) : 'none from the same test');
    return h('div', { class: 'nx-dev-ev' },
      h('div', { class: 'nx-sub' }, h('strong', null, 'Best evidence so far: '), `a development run (${k.test ?? 'not standard'}), not the standard benchmark, ${usersLabel(FIRST_LOAD)}.`,
        r && !r.valid ? h('span', { class: 'nx-state warn' }, ` ${refName}'s run in that test is not valid: ${r.invalid_reason ?? 'no reason recorded'}.`) : null),
      o ? pair('Total tok/s/GPU', o.tput_per_gpu, r?.tput_per_gpu, int, 'tok/s/GPU') : null,
      o ? pair('Interactivity p50', o.p50_intvty, r?.p50_intvty, num, 'tok/s/user') : null,
      o ? pair('TTFT p90', o.p90_ttft, r?.p90_ttft, (v) => seconds(v), '') : null);
  };
  /** development rows for the loads with no standard result: ours and the reference from the same test, labelled */
  const devRows = (dv: { ours: Map<number, Pt>; ref: Map<number, Pt> }, ref: string, val: (p: Pt) => string | null): HTMLElement[] => {
    const b = bench(run, d?.fixed_points), loads = LOADS.filter((c) => dv.ours.has(c) && !(b.ours.get(c) && b.ref.get(c)));
    if (!loads.length) return [];
    const cell = (p: Pt | undefined, who: string) => !p ? h('td', { class: 'nm' }, 'none from the same test')
      : h('td', { class: 'nx-dev-cell' }, numBtn(val(p) ?? '', null, 'measured', ptSrc(p, `${who}, development run`), false), !p.valid ? h('span', { class: 'row-sub nx-state warn' }, 'not valid') : null);
    const line = (name: string, m: Map<number, Pt>, who: string) => h('tr', { class: 'nx-dev-row' },
      h('td', null, h('span', { class: 'nx-mark measured' }), name, h('span', { class: 'row-sub' }, `development run (${dv.ours.get(loads[0])?.modeDetail ?? 'not standard'}), not the standard benchmark`)),
      ...LOADS.map((c) => (loads.includes(c) ? cell(m.get(c), who) : h('td', { class: 'nm' }, ''))));
    return [line('Ours, development', dv.ours, 'Our engine'), line(`${ref}, development`, dv.ref, ref)];
  };
  /** Quality of each setting of ours against the reference on the same questions (v4's quality rows): every benchmark,
   *  its points and the owner's rule's verdict (one point since 2026-12-04 01:54), with each session as its source. */
  const qualitySection = () => {
    const rows = (d!.stages.find((x) => x.id === 'v4')?.findings ?? []).filter((f) => (f as { sessions?: unknown[] }).sessions);
    if (!rows.length) return null;
    const ref = refName_();
    type S = { bench: string; about?: string | null; ours: { right: number; n: number; tag: string; file: string; t: number; commit?: string | null; commit_field?: string | null; session_error?: string | null; setting_basis?: string | null; settings_record?: string | null }; reference: { right: number; n: number; tag: string; file: string } | null; points: number | null; result: string | null; in_gate?: boolean };
    const QN: Record<string, string> = { gsm8k: 'GSM8K', math500: 'MATH-500', humaneval32k: 'HumanEval at 32k', trace32k: '68 long prompts', humaneval: 'HumanEval', long: 'Long prompts', mmlu_pro: 'MMLU-Pro' };
    return h('section', { class: 'nx-section', 'aria-label': 'Quality' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Quality by setting'),
        info('quality', `Each setting of ours against ${ref} on the same questions, from the graded sessions in runs/bench-*. The rule is docs/benchmark_fixed.md's (Quality): each block's note states the line in force; HumanEval at 32k and the 68 long prompts are judged by paired question orders.`))),
      h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table nx-quality' },
        h('thead', null, h('tr', null, h('th', null, 'Setting'), h('th', null, 'Benchmark'), h('th', null, 'Ours'), h('th', null, ref), h('th', null, 'Points'), h('th', null, 'Verdict'))),
        h('tbody', null, rows.flatMap((f) => ((f as unknown as { sessions: S[] }).sessions).map((x, i) => h('tr', { dataset: { setting: f.title } },
          h('td', null, i === 0 ? [f.title.replace(/^Quality, /, ''), h('span', { class: 'row-sub' }, String(f.value))] : ''),
          h('td', null, QN[x.bench] ?? x.bench, x.in_gate === false && x.about ? h('span', { class: 'row-sub nx-q-about', title: x.about }, x.about) : null),
          h('td', null, numBtn(`${int(x.ours.right)} of ${int(x.ours.n)}`, null, 'measured', [['Session', h('span', { class: 'mono' }, x.ours.tag)], ['Engine commit', x.ours.commit ? h('span', { class: 'mono' }, `${x.ours.commit} (${x.ours.commit_field?.startsWith('the bench') ? x.ours.commit_field : `the session's ${x.ours.commit_field}`})`) : 'not recorded by the session'],
            ['Setting', x.ours.setting_basis ?? null], ['Settings record', x.ours.settings_record ? h('span', { class: 'mono' }, x.ours.settings_record) : null],
            ['Session ended', x.ours.session_error ? `with an error: ${x.ours.session_error}` : null], ['File', h('span', { class: 'mono' }, x.ours.file)], ['Graded', dateTime(x.ours.t)], ['About', x.about ?? null]], false),
            h('span', { class: 'row-sub mono' }, x.ours.commit ? `engine ${String(x.ours.commit).slice(0, 8)}` : 'no commit recorded')),
          h('td', null, x.reference ? numBtn(int(x.reference.right), null, 'measured', [['Session', h('span', { class: 'mono' }, x.reference.tag)], ['File', h('span', { class: 'mono' }, x.reference.file)]], false) : h('span', { class: 'nm' }, 'no session on the same questions')),
          h('td', null, x.points === null ? '\u2013' : `${x.points > 0 ? '+' : ''}${x.points.toFixed(2)}`),
          h('td', null, x.in_gate === false ? h('span', { class: 'faint small' }, 'not in the gate') : x.result ? h('span', { class: `nx-state ${x.result === 'pass' ? 'good' : 'bad'}` }, x.result) : h('span', { class: 'faint small' }, 'not judged')))))))));
  };
  /** each open blocking gap of a stage run, as a banner: the run cannot be trusted past it */
  const blockingGaps = () => {
    const gaps = d!.v1?.blocking_gaps ?? [];
    return gaps.length ? h('div', { class: 'nx-blocking', role: 'alert' }, gaps.map((g) => h('div', { class: 'nx-blocking-row' }, icon('alert'),
      h('div', null, h('strong', null, `Blocking gap: ${g.gap}. `), g.why, h('span', { class: 'small muted' }, ` Recorded ${dateTime(iso(g.t))}.`))))) : null;
  };
  /** what a v1 run builds on, each part with its source */
  const buildsOn = () => {
    const b = d!.v1?.builds_on;
    if (!d!.v1) return null;
    const part = (name: string, p: BuildsOnPart | null | undefined) => h('li', null, h('span', { class: 'medium' }, `${name}: `),
      p ? [h('span', { class: 'mono small' }, p.run), p.file || p.ref ? h('span', { class: 'small muted' }, ` (${p.ref ?? p.file})`) : null, p.ok === false ? h('span', { class: 'nx-state bad' }, ' not found') : null]
        : h('span', { class: 'nx-state bad' }, icon('alert'), 'missing'));
    return h('div', { class: 'nx-builds-on' }, h('div', { class: 'small muted' }, 'Builds on'), h('ul', null, part('v0', b?.v0), part('v0.5', b?.v05)),
      b?.who ? h('p', { class: 'small faint' }, `Named by ${b.who}${b.t ? `, ${dateTime(iso(b.t))}` : ''}.`) : null);
  };
  const v1Table = () => {
    const rows = d!.v1?.scenarios ?? [];
    if (!rows.length) return null;
    return h('div', { class: 'nx-table-wrap' }, h('table', { class: 'nx-table nx-v1-table' },
      h('caption', { class: 'small muted nx-cap' }, `Each window's measured step against its bound${d!.v1?.layout ? `, ${d!.v1.layout}` : ''}${d!.v1?.setting ? `, setting ${d!.v1.setting}` : ''}.`),
      h('thead', null, h('tr', null, h('th', null, 'Scenario'), h('th', null, 'Measured step'), h('th', null, 'Bound'), h('th', null, 'Speed of light'))),
      h('tbody', null, rows.map((r) => h('tr', null,
        h('td', null, `${r.scenario}${r.window ? `, ${r.window}` : ''}`, h('span', { class: 'row-sub' }, `${r.kind}, ${r.batch ?? '?'} user${r.batch === 1 ? '' : 's'}${r.prompt_tokens ? `, ${int(r.prompt_tokens)} tokens` : ''}`)),
        h('td', null, r.measured_ms === null ? h('span', { class: 'nm' }, 'not measured') : numBtn(msText(r.measured_ms), 'ms', 'measured', [['What', r.source.what ?? 'measured step'], ['File', r.source.file ? h('span', { class: 'mono' }, r.source.file) : null], ['GPU busy', r.busy_ms !== null ? `${num(r.busy_ms)} ms` : null]], false)),
        h('td', null, r.bound_ms === null ? h('span', { class: 'nm' }, 'no bound') : numBtn(msText(r.bound_ms), 'ms', 'calculated', [['What', 'lower bound at the shape that ran'], ['How', r.bound_source.how ?? null], ['Row', r.bound_source.row ?? null], ['File', r.bound_source.file ? h('span', { class: 'mono' }, r.bound_source.file) : null], ['Layout', r.bound_source.layout ?? null], ['Binds', r.binds], ['Hardware values', r.hardware ?? 'not stated']], false)),
        h('td', null, r.speed_of_light_pct === null ? '\u2013' : `${r.speed_of_light_pct}%`))))));
  };

  const notice = () => h('div', { class: 'nx-notice', role: 'note' }, icon('info'),
    h('div', null, h('strong', null, 'Not run by the app. '),
      'Agents directed by the lead wrote these records by hand. None of the six stages ran as the app’s own job, so none counts toward the product.'));

  const keyEl = (s: Stage): HTMLElement => {
    let k = s.key;
    if (s.id === 'v4') {
      const b = bench(run, d?.fixed_points), o = b.ours.get(FIRST_LOAD), r = b.ref.get(FIRST_LOAD), ref = run ? refLabel(refEngine(run)) : d!.meta.reference ? refLabel(d!.meta.reference) : 'the reference';
      if (!ready()) return h('div', { class: 'nx-skel', style: 'width:80px;height:24px' });
      if (o && r) {
        return h('div', null, h('div', { class: 'nx-value' }, numBtn(`${num(o.y / r.y)}×`, ref, 'measured', [['What', `Ours ÷ ${ref}, total tok/s/GPU, ${usersLabel(FIRST_LOAD)}`], ['Ours', whence(o)], [ref, whence(r)]])),
          h('div', { class: 'small muted' }, `Fixed benchmark, ${FIRST_LOAD} users`),
          o.record && o.runId && o.runId !== id ? fromEl({ run: o.runId, t: o.t, setting: o.setting ?? null }) : null, pendingEl(s));
      }
      if (!k?.development) k = null;   // no standard result: the best development evidence, labelled, else nothing
      else return h('div', { dataset: { from: k.from?.run ?? '' } }, h('div', { class: 'nx-value' }, numBtn(int(Number(k.value)), k.unit ?? null, k.kind,
        [...srcRows(k.source), ['Note', k.note ?? null], ...(k.from ? [['Measured by', fromText(k.from)] as [string, Child]] : [])])),
        h('div', { class: 'small muted nx-one', title: `${k.label}: ${k.note ?? ''}` }, 'Development run: no standard result yet'), fromEl(k.from), pendingEl(s));
    }
    if (!k) return h('div', null, h('div', { class: 'nx-value faint' }, '–'),
      h('div', { class: 'small faint' }, s.id === 'v4' ? 'No standard result yet' : 'Not measured anywhere yet'), pendingEl(s));   // two short lines
    const v = typeof k.value === 'number' ? fmt(k.value) : String(k.value);
    const src = [...srcRows(k.source), ...(k.from ? [['Measured by', fromText(k.from)] as [string, Child]] : [])];
    return h('div', { dataset: { from: k.from?.run ?? '' } }, h('div', { class: 'nx-value' }, numBtn(v, k.unit ?? null, k.kind, src)),
      h('div', { class: 'small muted nx-one', title: k.label }, k.label), k.note ? h('div', { class: 'small faint nx-two', title: k.note }, k.note) : null, fromEl(k.from));
  };

  const spine = () => {
    const cells = d!.stages.map((s, i) => {
      const tone = STATE_TONE[s.state], cur = s.id === d!.current;
      const next = d!.stages[i + 1];
      const btn = h('button', { class: `nx-stage${cur ? ' is-current' : ''}`, type: 'button', 'aria-expanded': String(opened === s.id), 'aria-controls': 'nx-detail', 'data-stage': s.id, 'data-state': s.state },
        h('span', { class: `nx-node ${tone}`, 'aria-hidden': 'true' }, STATE_ICON[s.state] ? icon(STATE_ICON[s.state]!) : null),
        next ? h('span', { class: `nx-rail${s.state === 'done' ? ' done' : ''}`, 'aria-hidden': 'true' }) : null,
        h('span', { class: 'nx-stage-id' }, s.id, cur ? h('span', { class: 'nx-now' }, 'now') : null),
        h('div', { class: 'nx-stage-name' }, s.name),
        h('div', { class: 'nx-stage-state' }, h('span', { class: `nx-state ${tone}` }, s.label)),
        h('div', { class: 'nx-stage-key' }, keyEl(s)),
        s.people ? h('div', { class: 'nx-stage-people small' }, `${int(s.people)} step${s.people === 1 ? '' : 's'} needed a person`) : null,
        h('div', { class: 'nx-stage-foot' }, s.records ? `${duration((s.last ?? 0) - (s.first ?? 0)) || 'under a minute'}, ${int(s.records)} record${s.records === 1 ? '' : 's'}`
          : s.state === 'skipped' ? `Not part of a ${d!.meta.stage ?? 'this'} run` : 'No records'));
      btn.addEventListener('click', (e) => {
        if ((e.target as HTMLElement).closest('.nx-num')) return;  // a number opens its source, not the stage
        opened = opened === s.id ? null : s.id;
        draw();
      });
      return btn;
    });
    const s = d!.stages.find((x) => x.id === opened);
    const det = h('div', { class: 'nx-detail', id: 'nx-detail', hidden: !s });
    if (s) {
      const audit = link(`/runs/${encodeURIComponent(id)}/audit`, `All ${int(s.records)} records in the Audit tab`);
      audit.className = 'small nx-link';
      det.append(
        h('div', { class: 'nx-detail-head' }, h('div', null, h('h3', null, `${s.id} ${s.name}`), h('p', { class: 'muted', style: 'margin-top:4px' }, s.question),
          s.key?.detail ? h('p', { class: 'small', style: 'margin-top:8px' }, s.key.detail) : null,
          s.key?.from ? h('p', { class: 'small muted', style: 'margin-top:8px' }, `This run's own: ${s.own_key && s.own_key.value !== null ? `${s.own_key.label}: ${s.own_key.value}${s.own_key.note ? ` (${s.own_key.note})` : ''}` : s.label.toLowerCase()}. The number above is ${fromText(s.key.from).replace(/^From/, 'from')}.`) : null),
          s.records ? h('p', { class: 'small muted' }, `Records from ${dateTime(s.first)} to ${dateTime(s.last)}`) : null),
        s.findings.length ? h('ul', { class: 'nx-findings' }, s.findings.map((f) => h('li', null,
          h('span', { class: 'nx-f-title' }, f.title),
          h('span', { class: 'nx-f-value' }, f.value === null ? h('span', { class: 'faint small' }, f.note ?? 'not measured yet')
            : numBtn(typeof f.value === 'number' ? fmt(f.value) : f.value, f.unit, f.kind, [...srcRows(f.source), ...(f.from ? [['Measured by', fromText(f.from)] as [string, Child]] : [])])),
          h('span', { class: 'nx-f-note small muted' }, f.value === null ? '' : f.note ?? '', f.from ? h('span', { class: 'nx-from' }, ` ${fromText(f.from)}.`) : null)))) : h('p', { class: 'faint', style: 'margin-top:16px' }, s.records ? 'No findings with a number in these records yet.' : 'Not started.'),
        h('div', { class: 'row gap-2', style: 'display:flex;gap:16px;align-items:center' },
          s.id === 'v1' ? [buildsOn(), v1Table()] : null,
          ['v0.5', 'v1', 'v2', 'v3'].includes(s.id) ? (() => { const a = link(`/next/runs/${encodeURIComponent(id)}/${s.id}`, ({ v1: 'Open the v1 page: where each scenario\u2019s step time goes', 'v0.5': 'Open the v0.5 page: hardware, bounds by layout, choices', v2: 'Open the v2 page: the kernel loop, site by site', v3: 'Open the v3 page: overhead sites, drill-downs, lever gates' } as Record<string, string>)[s.id]); a.className = 'small nx-link'; return a; })() : null,
          ...(s.records ? [audit] : [])));
    }
    return h('section', { class: 'nx-section', 'aria-label': 'Stages' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Stages'),
        info('the stages', 'The owner’s stages: v0 does it run, v0.5 hardware and layout, v1 profiles and gaps, v2 kernels and fusions, v3 CPU and runtime, v4 benchmarks and live traffic.',
          d!.by_app ? 'In a run the app started, each phase belongs to a stage, and the phase records give its state.' : 'Each record kind belongs to one stage (arc/stages_app.py). A stage says "No gate yet" until a gate is recorded for it.',
          `${int(d!.unsorted.records)} records fit no stage (tests, and the gates that merged changes). They are in the Audit tab.`)),
        h('span', { class: 'small muted' }, 'Click a stage to open it')),
      h('div', { class: 'nx-panel' }, h('div', { class: 'nx-spine' }, cells), det));
  };

  /** In the fixed-benchmark table, for the measure shown: the published targets per load, and ours as a percent of them. */
  const targetRows = (b: Bench): HTMLElement[] => {
    const metric = ({ y: 'total_tok_s_gpu', x: 'interactivity_p90', ttft: 'ttft_p90_s' } as const)[metricNow()];
    const ts = (d!.targets?.items ?? []).filter((t) => t.metric === metric && !t.context);
    if (!ts.length) return [];
    const byLoad = new Map(ts.map((t) => [t.users as number, t]));
    const cells = (f: (t: Target) => HTMLElement | null) => LOADS.map((c) => (byLoad.has(c) ? f(byLoad.get(c)!) ?? h('td', { class: 'nm' }, '') : h('td', { class: 'nm' }, '')));
    return [h('tr', null, h('td', null, h('span', { class: 'nx-mark measured' }), 'Target', h('span', { class: 'row-sub' }, 'published')),
      ...cells((t) => h('td', null, numBtn(num(t.value), null, 'measured', [['What', `Published, ${int(t.users)} users`], ['Source', t.source], ['Date', t.date], ['Benchmark', t.benchmark.name]], false)))),
    h('tr', { class: 'ratio' }, h('td', null, h('span', { class: 'nx-mark measured' }), `Ours, % of target`, h('span', { class: 'row-sub' }, `line at ${Math.round(LINE * 100)}%`)),
      ...cells((t) => { const got = measuredFor(t, b.ours, runFacts()); if (!got) return h('td', { class: 'nm' }, noMatch(t, runFacts())); const pc = pctOf(t, got.value);
        return h('td', null, h('span', { class: `nx-state ${pc >= LINE ? 'good' : 'warn'}` }, pctText(pc))); }))];
  };

  const fixedBench = () => {
    const head = h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Fixed benchmark by load'),
      info('this table', 'Standard results only (InferenceX AgentX defaults, 3,600 s a load). Each cell is the newest standard result at that load.',
        'Results with other settings are development runs: they are on the Performance tab, never here.')),
    h('div', { class: 'nx-seg', role: 'group', 'aria-label': 'Measure' }, ([['y', 'Total tok/s/GPU'], ['x', 'Interactivity'], ['ttft', 'TTFT']] as const).map(([v, l]) => {
      const b = h('button', { type: 'button', 'aria-pressed': String(metric === v) }, l);
      b.addEventListener('click', () => { metric = v; draw(); });
      return b;
    })));
    if (!ready()) return h('section', { class: 'nx-section' }, head, h('div', { class: 'nx-panel', style: 'padding:24px' }, h('div', { class: 'nx-skel' })));
    const b = bench(run, d?.fixed_points), ref = run ? refLabel(refEngine(run)) : d!.meta.reference ? refLabel(d!.meta.reference) : 'Reference';
    const val = (p: Pt) => (metric === 'y' ? int(p.y) : metric === 'x' ? num(p.x) : p.ttft === null ? null : seconds(p.ttft));
    const unit = metric === 'y' ? 'total tok/s/GPU' : metric === 'x' ? 'tok/s/user, p90' : 'p90, lower is better';
    const dv = devBench(run, d?.fixed_points);
    const ratio = (c: number) => { const o = b.ours.get(c), r = b.ref.get(c); return o && r ? (metric === 'y' ? o.y / r.y : metric === 'x' ? o.x / r.x : o.ttft && r.ttft ? o.ttft / r.ttft : null) : null; };
    const cellOf = (p: Pt | undefined, who: string) => {
      const v = p ? val(p) : null;
      if (!p || v === null) return null;
      const older = who === 'Our engine' && b.newest && buildOf(p) !== b.newest;
      return h('td', null, numBtn(v, null, 'measured', ptSrc(p, who), false), older ? h('span', { class: 'row-sub' }, buildText(buildOf(p))) : null);
    };
    const row = (name: string, sub: string | null, m: Map<number, Pt>, who: string) => {
      const cells: HTMLElement[] = [];
      let gap = 0;
      const flush = () => { if (gap) cells.push(h('td', { class: 'nm', colspan: gap }, 'not measured yet')); gap = 0; };
      for (const c of LOADS) { const td = cellOf(m.get(c), who); if (!td) { gap++; continue; } flush(); cells.push(td); }
      flush();
      return h('tr', null, h('td', null, h('span', { class: 'nx-mark measured', title: 'Measured' }), name, sub ? h('span', { class: 'row-sub' }, sub) : null), ...cells);
    };
    const ratioCells: HTMLElement[] = [];
    let gap = 0;
    const flush = () => { if (gap) ratioCells.push(h('td', { class: 'nm', colspan: gap }, '')); gap = 0; };
    for (const c of LOADS) {
      const a = ratio(c);
      if (a === null) { gap++; continue; }
      flush();
      ratioCells.push(h('td', null, numBtn(`${num(a)}×`, null, 'measured', [['What', `Ours ÷ ${ref}, ${usersLabel(c)}`], ['Worked out', 'here, from the two measured points in this column']], false)));
    }
    flush();
    // a phone gets one row per load
    const narrow = h('div', { class: 'nx-panel nx-narrow-only nx-table-wrap' }, h('table', { class: 'nx-table by-load' },   // scrolls inside on a phone once loads land
      h('caption', { class: 'small muted nx-cap' }, `Values: ${unit}. Measured.`),
      h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Users'), h('th', { scope: 'col' }, 'Ours'), h('th', { scope: 'col' }, ref), h('th', { scope: 'col' }, 'Ratio'))),
      h('tbody', null, LOADS.map((c) => {
        const a = ratio(c);
        return h('tr', null, h('td', null, int(c)), cellOf(b.ours.get(c), 'Our engine') ?? h('td', { class: 'nm' }, 'not yet'),
          cellOf(b.ref.get(c), ref) ?? h('td', { class: 'nm' }, 'not yet'), h('td', null, a === null ? '' : `${num(a)}×`));
      }))));
    return h('section', { class: 'nx-section', 'aria-label': 'Fixed benchmark by load' }, head, narrow,
      h('div', { class: 'nx-panel nx-table-wrap nx-wide-only' }, h('table', { class: 'nx-table' },
        h('caption', { class: 'small muted nx-cap' }, `Values: ${unit}.`),
        h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Users'), LOADS.map((c) => h('th', { scope: 'col' }, int(c))))),
        h('tbody', null, row('Our engine', 'newest standard result per load', b.ours, 'Our engine'), row(ref, 'run by us, same GPUs and settings', b.ref, ref), ...targetRows(b),
          h('tr', { class: 'ratio' }, h('td', null, h('span', { class: 'nx-mark measured', title: 'Worked out from measured points' }), `Ours ÷ ${ref}`), ...ratioCells),
          ...devRows(dv, ref, val)))),
      // the loads with no standard result: what is in progress for them, or a red gap
      LOADS.some((c) => !b.ours.get(c) || !b.ref.get(c)) ? h('div', { class: 'nx-bench-pending' }, pendingEl(d!.stages.find((x) => x.id === 'v4'))
        ?? h('div', { class: 'small nx-gap' }, h('span', { class: 'nx-state bad' }, icon('alert'), 'Nothing queued for the loads not measured yet'))) : null);
  };

  const people = () => {
    const p = d!.people, items = allPeople ? p.items : p.items.slice(0, 5);
    const more = h('button', { class: 'nx-more', type: 'button' }, allPeople ? 'Show the newest 5' : `Show all ${int(p.count)}`);
    more.addEventListener('click', () => { allPeople = !allPeople; draw(); });
    const who = (x: Person) => (x.by === 'owner' ? 'Owner' : x.by === 'lead' ? 'Lead' : /agent/i.test(x.by) ? 'Agent' : 'Person');
    return h('section', { class: 'nx-section', id: 'people', 'aria-label': 'Steps that needed a person' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, `Steps that needed a person (${int(p.count)})`),
        info('this list', 'Newest first. Click a step for its record’s full text.'))),
      h('div', { class: 'nx-panel' }, p.count ? h('ul', { class: 'nx-people' }, items.map((x) => {
        const k = `${x.t}|${x.title}`, isOpen = shownPeople.has(k);
        const row = h('button', { class: 'nx-person', type: 'button', 'aria-expanded': String(isOpen) },
          h('span', { class: 'nx-who' }, who(x)), h('span', { class: 'small muted' }, stamp(iso(x.t))),
          h('span', { class: 'nx-p-title' }, x.when ? h('span', { class: 'nx-when' }, x.when) : null, x.title),
          icon(isOpen ? 'chevronDown' : 'chevronRight'));
        row.addEventListener('click', () => { if (isOpen) shownPeople.delete(k); else shownPeople.add(k); draw(); });
        return h('li', null, row, isOpen ? h('p', { class: 'nx-p-text muted' }, x.text, x.by === 'owner' || x.by === 'lead' ? '' : ` (Who: ${x.by}.)`) : null);
      })) : h('p', { class: 'muted', style: 'padding:16px 24px' }, 'None so far'),
      p.count > 5 ? more : null));
  };

  const load = async () => {
    const [a, c] = await Promise.allSettled([
      fetch(`/api/app/runs/${encodeURIComponent(id)}/stages`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`The stages could not be read (${r.status}).`)))),
      fetch('/api/app/stage-runs').then((r) => (r.ok ? r.json() : { runs: [] }))]);
    if (a.status === 'fulfilled') d = a.value; else err = String((a.reason as Error)?.message ?? a.reason);
    if (c.status === 'fulfilled') runs = c.value.runs ?? [];
    if (d && !steerEl) steerEl = steerSection(id, d.by_app);   // once: the panel keeps and refreshes its own state
    draw();
    // a run in another home has no launcher record: its stages carry its facts, and nothing is asked
    if (d && !d.launcher_knows) { runErr = true; draw(); return; }
    try { run = await runDetail(id); } catch { runErr = true; }
    draw();
  };
  // the stages are quick (cached on the server); draw them first, then the run detail when it arrives
  fetch(`/api/app/runs/${encodeURIComponent(id)}/stages`).then((r) => (r.ok ? r.json() : null)).then((x) => { if (x && !d) { d = x; draw(); } }).catch(() => {});
  load();
  const timer = window.setInterval(() => { if (document.visibilityState === 'visible') load(); }, POLL_MS);
  return () => { window.clearInterval(timer); closePop(); };
}
