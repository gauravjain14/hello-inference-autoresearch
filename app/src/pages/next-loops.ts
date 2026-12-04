// The v2 and v3 stage pages: what the kernel loop and the overhead loop recorded (arc/stage_pages.py through
// /app/runs/<id>/v2 and /v3). Every number opens its source: the ledger file and line it was read from.
import { h, type Child } from '../dom';
import { icon } from '../icons';
import { dateTime, int, num } from '../format';
import { link } from '../ui';
import { info, numBtn, type Src } from './next-run';

type Source = { file?: string; line?: number; kind?: string | null; how?: string };
interface Pending { stage: string; what: string; run_id: string; since: number; source: string }
interface Site { site: string; family: string | null; bound: string | null; us: number | null; floor_us: number | null; ratio: number | null;
  lost_s_per_h: number | null; top_regime: string | null; regimes: Record<string, { us: number | null; calls: number | null; weight: number | null }>;
  floor_basis: Record<string, string> | null }
interface Profile { id: string; commit: string | null; t: number | null; how: string | null; lost_s_per_h: number | null; floor_probed: boolean | null;
  regimes: Record<string, { wall_us: number | null; host_gap_us: number | null; weight: number | null }>; sites: Site[]; source: Source }
interface Step { kind: string; t: number | null; summary?: string | null; verdict?: string; gain_pct?: number; passed?: boolean; why?: string; speedup?: number;
  sha256?: string; approach?: string; commit?: string; reason?: string; source: Source }
interface Verdict { stream: string; kind: string; task: string; t: number | null; status?: string; verdict?: string; passed?: boolean; reason?: string; why?: string; source: Source }
interface Task { task: string; site: string | null; round: number | null; steps: Step[]; verdicts?: Verdict[] }
interface Round { round: number | null; profile?: string; picks?: unknown; t?: number | null; source?: Source; tasks: Task[];
  done?: { lost_s_per_h: number | null; t: number | null; source: Source } }
interface Gap { site: string; kind: string; how: string | null; why: string | null; measured_us: number | null; floor_us: number | null;
  lost_s_per_h: number | null; attempts: number; t: number | null; source: Source }
export interface V2 { run: string; from: { run: string } | null; probe: (Record<string, unknown> & { t: number | null; source: Source }) | null;
  profiles: Profile[]; site_map: { ok: boolean; why: string; author: string; sites: string[]; commit: string; t: number | null; source: Source } | null;
  rounds: Round[]; gaps: Gap[]; integration: { t: number | null; round?: number; branch?: string; merged?: string[]; commit?: string; verdict?: string; source: Source }[];
  pending: Pending[] }
interface OSite { scenario: string; regime: string; batch: number | null; prompt_tokens: number | null; kind: string; lost_ms: number; step_ms: number;
  busy_ms: number; gap_ms: number; seconds_lost_per_hour: number; share_of_traffic: number | null; weighted_by: string; source: Source }
export interface V3 { run: string; from: { run: string } | null; computed_here: boolean; sites: OSite[]; weighted_by?: string | null;
  steps: (Step & { lever?: string; scenario?: string; predicted?: unknown; results?: unknown; lost_ms?: number })[]; sites_source?: Source | null;
  pending: Pending[]; error?: string; t?: number }

const src = (s: Source, what: string, more: Src = []): Src => [['What', what], ...more,
  ['Record', s.file ? h('span', { class: 'mono' }, `${s.file}${s.line ? `, line ${s.line}` : ''}`) : 'not stated'], ['Kind', s.kind ?? s.how ?? null]];
const ms = (us: number | null | undefined) => (typeof us === 'number' ? (us / 1000 < 10 ? (us / 1000).toFixed(2) : (us / 1000).toFixed(1)) : null);
const fromLine = (f: { run: string } | null) => (f ? h('div', { class: 'nx-notice', role: 'note' }, icon('info'),
  h('div', null, h('strong', null, 'From another run. '), 'This run has no records of this stage; these are the newest of the same model on the same GPUs, from run ',
    link(`/next/runs/${encodeURIComponent(f.run)}`, f.run), '.')) : null);
const pendingLine = (p: Pending[]) => (p.length ? h('p', { class: 'small muted' }, `Started ${dateTime(p[0].since)}, no result yet: ${p[0].what} (run ${p[0].run_id}).`) : null);
const section = (title: string, about: string, ...body: Child[]) => h('section', { class: 'nx-section' },
  h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, title), info(title, about))), ...body);

export function v2View(d: V2): Child[] {
  const p = d.profiles[d.profiles.length - 1];
  if (!p) return [fromLine(d.from), h('div', { class: 'nx-notice', role: 'note' }, icon('info'), h('div', null, h('strong', null, 'No kernel loop has run for this model yet. '),
    d.pending.length ? `Started ${dateTime(d.pending[0].since)}, no result yet: ${d.pending[0].what}.` : 'Nothing queued.'))];
  const regs = Object.entries(p.regimes);
  const top = p.sites.slice(0, 15);
  const ranking = h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table nx-v2-rank' },
    h('caption', { class: 'small muted nx-cap' }, `Profile ${p.id} of engine ${String(p.commit ?? '').slice(0, 8)}, ${p.t ? dateTime(p.t) : ''}: each site's time per step at each traffic shape, and the seconds it loses per hour of the benchmark's traffic against its floor.`),
    h('thead', null, h('tr', null, h('th', null, 'Site'), ...regs.map(([g, v]) => h('th', null, g, h('span', { class: 'row-sub' }, `share ${v.weight !== null ? `${Math.round((v.weight ?? 0) * 100)}%` : 'not stated'}`))),
      h('th', null, 'Floor'), h('th', null, 'Lost, s per hour'))),
    h('tbody', null, top.map((s) => h('tr', { dataset: { site: s.site } },
      h('td', null, h('span', { class: 'mono nx-v2-site', title: s.site }, s.site.length > 48 ? `${s.site.slice(0, 48)}…` : s.site), h('span', { class: 'row-sub' }, `${s.family ?? 'family not stated'}${s.bound ? `, ${s.bound}-bound` : ''}`)),
      ...regs.map(([g]) => { const r = s.regimes[g]; return h('td', null, r && typeof r.us === 'number'
        ? numBtn(ms(r.us)!, 'ms', 'measured', src(p.source, `${s.site} per step at ${g}`, [['Calls per step', r.calls !== null ? num(r.calls) : null], ['Share of traffic', r.weight !== null ? `${Math.round((r.weight ?? 0) * 100)}%` : null]]), false)
        : h('span', { class: 'nm' }, 'not run')); }),
      h('td', null, typeof s.floor_us === 'number' && s.floor_us > 0 ? numBtn(ms(s.floor_us)!, 'ms', 'calculated', src(p.source, `${s.site}'s floor per step`, [['Basis', s.floor_basis ? Object.entries(s.floor_basis).map(([g, b]) => `${g}: ${b}`).join('; ') : 'the probed GPU rates']]), false)
        : h('span', { class: 'nm' }, 'no floor')),
      h('td', null, typeof s.lost_s_per_h === 'number' ? numBtn(num(s.lost_s_per_h), 's', 'calculated', src(p.source, `${s.site}: seconds lost per hour of traffic`, [['Measured', s.us !== null ? `${ms(s.us)} ms per step, traffic-weighted` : null], ['Floor', s.floor_us !== null ? `${ms(s.floor_us)} ms` : null], ['Ratio', s.ratio !== null ? `${num(s.ratio)}x the floor` : 'no floor']]), false) : '–'))))));
  const map = d.site_map ? h('p', { class: 'small' }, h('strong', null, 'Site map: '), `${d.site_map.sites.length} ops (${d.site_map.why}), by ${d.site_map.author}: `,
    h('span', { class: 'mono' }, d.site_map.sites.join(', ')), h('span', { class: 'faint' }, ` (${d.site_map.source.file}, line ${d.site_map.source.line})`)) : null;
  const rounds = d.rounds.length ? d.rounds.map((r) => h('div', { class: 'nx-panel nx-round', style: 'margin-top:16px;padding:16px 24px' },
    h('div', { class: 'medium' }, `Round ${r.round ?? '?'}`, r.t ? h('span', { class: 'faint small' }, ` ${dateTime(r.t)}`) : null),
    ...r.tasks.map((t) => h('div', { class: 'nx-task', style: 'margin-top:12px' },
      h('div', null, h('span', { class: 'mono' }, t.task), ` on ${t.site ?? 'a site not stated'}`),
      h('ul', { class: 'nx-findings' }, t.steps.map((s) => h('li', null, h('span', { class: 'nx-f-title' }, s.kind.replace(/_/g, ' ')),
        h('span', { class: 'nx-f-value' }, typeof s.gain_pct === 'number' ? numBtn(`${num(s.gain_pct)}%`, null, 'measured', src(s.source, `${t.task}: measured gain against the engine's own kernel`), false)
          : typeof s.speedup === 'number' ? numBtn(`${num(s.speedup)}x`, null, 'calculated', src(s.source, `${t.task}: the speed kar claims (not the gate's)`), false)
          : typeof s.passed === 'boolean' ? h('span', { class: `nx-state ${s.passed ? 'good' : 'bad'}` }, s.passed ? 'passed' : 'failed') : s.verdict ? s.verdict : ''),
        h('span', { class: 'nx-f-note small muted' }, s.summary ?? s.why ?? s.reason ?? '')))),
      t.verdicts?.length ? h('ul', { class: 'nx-findings' }, t.verdicts.map((v) => h('li', null, h('span', { class: 'nx-f-title' }, `${v.stream} ${v.kind.replace(/_/g, ' ')}`),
        h('span', { class: 'nx-f-value' }, h('span', { class: `nx-state ${v.passed === false || /fail|refus/.test(String(v.status ?? v.verdict)) ? 'bad' : 'good'}` }, String(v.verdict ?? v.status ?? (v.passed ? 'passed' : 'failed')))),
        h('span', { class: 'nx-f-note small muted' }, `${v.reason ?? v.why ?? ''} (${v.source.file}, line ${v.source.line})`)))) : null)),
    r.done ? h('p', { class: 'small muted' }, `Re-measured after the round: ${num(r.done.lost_s_per_h)} s lost per hour (${r.done.source.file}, line ${r.done.source.line}).`) : null))
    : [h('p', { class: 'muted' }, 'No round has started yet.', d.pending.length ? ` Started ${dateTime(d.pending[0].since)}, no result yet: ${d.pending[0].what}.` : '')];
  const gaps = d.gaps.length ? h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table' },
    h('thead', null, h('tr', null, h('th', null, 'Site'), h('th', null, 'How it ended'), h('th', null, 'Measured'), h('th', null, 'Floor'), h('th', null, 'Lost, s per hour'))),
    h('tbody', null, d.gaps.slice(0, 20).map((g) => h('tr', null, h('td', null, h('span', { class: 'mono', title: g.site }, g.site.length > 48 ? `${g.site.slice(0, 48)}…` : g.site)),
      h('td', { class: 'wrap' }, g.kind.replace(/_/g, ' '), h('span', { class: 'row-sub' }, g.why ?? g.how ?? '')),   // a reason is a sentence: it wraps
      h('td', null, typeof g.measured_us === 'number' ? numBtn(ms(g.measured_us)!, 'ms', 'measured', src(g.source, `${g.site}, measured per step`), false) : '–'),
      h('td', null, typeof g.floor_us === 'number' && g.floor_us > 0 ? `${ms(g.floor_us)} ms` : h('span', { class: 'nm' }, 'no floor')),
      h('td', null, typeof g.lost_s_per_h === 'number' ? num(g.lost_s_per_h) : '–')))))) : null;
  const integ = d.integration.length ? h('ul', { class: 'nx-findings' }, d.integration.map((x) => h('li', null, h('span', { class: 'nx-f-title' }, `Round ${x.round ?? '?'}: ${x.verdict ?? ''}`),
    h('span', { class: 'nx-f-value mono' }, String(x.commit ?? '').slice(0, 8)), h('span', { class: 'nx-f-note small muted' }, `${(x.merged ?? []).join(', ') || 'nothing merged'} (${x.source.file}, line ${x.source.line})`)))) : null;
  return [fromLine(d.from),
    d.probe ? h('p', { class: 'small muted' }, `GPU rates, ${String(d.probe.rates ?? 'basis not stated')}: DRAM ${num(d.probe.dram_gbs as number)} GB/s, BF16 ${num(d.probe.bf16_tflops as number)} TFLOP/s, launch ${num(d.probe.launch_us as number)} us (${d.probe.source.file}, line ${d.probe.source.line}).`) : null,
    section('Where step time goes, weighted by traffic', 'Each site (a kernel the engine runs) at each traffic shape of the fixed benchmark: its time per step, the shape’s share of the benchmark’s time, its floor from the probed GPU rates, and the seconds it loses per hour of traffic against that floor. Ranked by seconds lost.', ranking, map),
    section('Rounds: tasks, candidates, checks, verdicts', 'Each round picks the largest gaps; each task asks kar for a candidate kernel, checks it with planted faults and the engine’s recorded calls, gates it, measures it against the engine’s own kernel, merges it and measures the step again.', ...rounds, pendingLine(d.pending)),
    integ ? section('Integration', 'What was merged into the integration branch, gated and measured again.', integ) : null,
    gaps ? section('How each gap ended', 'A gap closes only when measured at its floor; otherwise it stops, with its numbers, and reopens when they change.', gaps) : null];
}

export function v3View(d: V3): Child[] {
  const note = d.computed_here
    ? h('div', { class: 'nx-notice', role: 'note' }, icon('info'), h('div', null, h('strong', null, 'Worked out here. '),
      `The overhead loop has not run for this model yet. These sites are ranked by its own functions (arc/overhead_loop.py sites and rank) from the newest profile records${d.from ? ` (run ${d.from.run})` : ' of this run'}${d.t ? `, ${dateTime(d.t)}` : ''}. ${d.weighted_by ? `Weighted by ${d.weighted_by}.` : ''}`))
    : fromLine(d.from);
  if (!d.sites.length) return [note, h('p', { class: 'muted' }, d.error ?? 'No overhead site recorded or measurable yet.', ' ', d.pending.length ? `Started ${dateTime(d.pending[0].since)}, no result yet: ${d.pending[0].what}.` : 'Nothing queued.')];
  const KIND: Record<string, string> = { H0: 'idle, kind not measured', H1: 'host before launch', H2: 'launched, not started', H3: 'launch-bound eager steps', H5: 'one-off long steps', H6: 'gaps under the threshold' };
  const table = h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table nx-v3-sites' },
    h('thead', null, h('tr', null, h('th', null, 'Scenario'), h('th', null, 'Kind'), h('th', null, 'Lost per step'), h('th', null, 'Step'), h('th', null, 'Share of traffic'), h('th', null, 'Lost, s per hour'))),
    h('tbody', null, d.sites.map((s) => h('tr', null,
      h('td', null, s.scenario, h('span', { class: 'row-sub' }, `${s.batch ?? '?'} user${s.batch === 1 ? '' : 's'}${s.prompt_tokens ? `, ${int(s.prompt_tokens)}-token prompts` : ''}`)),
      h('td', null, s.kind, h('span', { class: 'row-sub' }, KIND[s.kind] ?? '')),
      h('td', null, numBtn(num(s.lost_ms), 'ms', 'measured', src(s.source, `${s.kind} in ${s.scenario}: time per step the GPU waits`, [['GPU busy', `${num(s.busy_ms)} ms`], ['GPU idle', `${num(s.gap_ms)} ms`]]), false)),
      h('td', null, `${num(s.step_ms)} ms`),
      h('td', null, s.share_of_traffic === null ? h('span', { class: 'nm' }, 'not weighted') : `${(s.share_of_traffic * 100).toFixed(1)}%`),
      h('td', null, numBtn(num(s.seconds_lost_per_hour), 's', 'calculated', src(s.source, 'seconds lost per hour of traffic', [['Weighted by', s.weighted_by]]), false)))))));
  const steps = d.steps.length ? h('ul', { class: 'nx-findings' }, d.steps.map((s) => h('li', null, h('span', { class: 'nx-f-title' }, s.kind.replace(/_/g, ' ')),
    h('span', { class: 'nx-f-value' }, s.verdict ?? (typeof s.lost_ms === 'number' ? `${num(s.lost_ms)} ms` : '')),
    h('span', { class: 'nx-f-note small muted' }, `${s.summary ?? ''} (${s.source.file}, line ${s.source.line})`)))) : h('p', { class: 'muted' }, 'No drill-down or lever gate recorded yet.');
  return [note, section('Overhead sites, ranked', 'Every place where a step’s wall time is not GPU work, by kind (H0-H6, docs/v3_overheads.md), ranked by seconds lost per hour of the fixed benchmark’s traffic.', table),
    section('Drill-downs and lever gates', 'What each drill-down predicted and measured, and each lever’s gate on its site (the change on, and off through its flag).', steps, pendingLine(d.pending))];
}
