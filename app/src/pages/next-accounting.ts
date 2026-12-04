// Where a fixed-benchmark load's time goes, ours against the reference (arc/time_accounting.py through /stages
// time_accounting). Every term says how it was found, and nothing inferred is shown as measured (the owner, Dec 3):
//   measured      read from the harness's or the server's own records          filled dot
//   worked out    arithmetic on measured numbers only                          ring
//   inferred      a rule decides what measured time is called                  dashed ring
//   not measured  no record has it: no number is shown
//   basis not stated  a term this page does not know yet: shown, never as measured
import { h } from '../dom';
import { dateTime, int, num } from '../format';
import { usersLabel } from '../model';
import { info, numBtn, type Kind, type Src } from './next-run';

export type Mark = 'measured' | 'worked out' | 'inferred' | 'not measured' | 'basis not stated';
export interface Cell { value: number | null; mark: Mark; how: string | null }
export interface Term { group: string; key: string; label: string; unit: string; how: string | null; ours: Cell; ref: Cell }
export interface Accounting {
  run_id: string; file: string; load: number | null; setting: string | null; ours_label: string; ref_label: string;
  t: number | null; t_basis: string; app_id: string | null; terms: Term[]; sources: { ours: string | null; ref: string | null };
  step_at_batch: { batch: number; ours?: { p50: number | null; p90: number | null; chunks: number | null }; ref?: { p50: number | null; p90: number | null; chunks: number | null } }[];
  step_how: string; server_read: { ours: boolean; ref: boolean };
}

const KIND: Record<Mark, Kind | null> = { measured: 'measured', 'worked out': 'calculated', inferred: 'inferred', 'basis not stated': 'unstated', 'not measured': null };
const GROUPS: [string, string][] = [['per_token', 'Per output token'], ['ttft', 'First token'], ['load', 'The load'], ['server', 'The server'], ['other', 'Other terms in the record']];

/** a value in its unit: ms with two decimals under 10, a rate as a percent */
function fmt(v: number, t: Term): string {
  if (t.key.endsWith('cache_hit_rate')) return `${(v * 100).toFixed(1)}%`;
  if (t.unit === 'ms') return Math.abs(v) >= 100 ? int(v) : v.toFixed(Math.abs(v) < 10 ? 2 : 1);
  if (t.unit === 'tok/s/GPU' || Number.isInteger(v)) return int(v);
  return num(v);
}

export function accountingSection(list: Accounting[] | undefined, refName: string, runId: string, headline?: Map<number, string | null>): HTMLElement | null {
  if (!list?.length) return null;
  // one breakdown per load: the setting the headline and bars use for that load (the owner, Dec 4: an older losing
  // setting's breakdown under a winning headline read as a contradiction); other settings behind a disclosure
  const loads = [...new Set(list.map((a) => a.load))];
  const perLoad = loads.map((ld) => {
    const all = list.filter((a) => a.load === ld), want = ld != null ? headline?.get(ld) : undefined;
    const pick = want ? all.find((a) => a.setting === want) ?? null : all[0];
    return { ld, want, pick, others: all.filter((a) => a !== pick) };
  });
  const head = h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Where the time goes'),
    info('the time accounting', `Each fixed-benchmark load, ours against ${refName}, from the harness's own files (arc/time_accounting.py). The first group adds up to the time per output token, first token included.`,
      'Every term says how it was found. Measured: read from the harness\'s or the server\'s own records. Worked out: arithmetic on measured numbers only. Inferred: the time is measured, but a rule decides what it is called (the split into steady and stopped, and the cause of a stop). Not measured: no record has it, and no number is shown.')),
  h('div', { class: 'nx-legend', 'aria-label': 'How each term was found' },
    h('span', null, h('span', { class: 'nx-mark measured' }), 'Measured'), h('span', null, h('span', { class: 'nx-mark calculated' }), 'Worked out'),
    h('span', null, h('span', { class: 'nx-mark inferred' }), 'Inferred'), h('span', null, h('span', { class: 'nx-acct-nm' }, 'not measured'))));
  return h('section', { class: 'nx-section nx-acct', 'aria-label': 'Time accounting' }, head, ...perLoad.flatMap(({ ld, want, pick, others }) => [
    pick ? load(pick, refName, runId) : h('div', { class: 'nx-panel nx-acct-load', dataset: { load: String(ld ?? ''), missing: 'true' } },
      h('div', { class: 'medium' }, ld ? usersLabel(ld) : 'Load not stated'), h('p', { class: 'small muted' }, `No breakdown is recorded for setting ${want} at this load, the setting the headline uses.`)),
    others.length ? h('details', { class: 'nx-acct-others', dataset: { load: String(ld ?? '') } }, h('summary', null, `Other settings at ${ld ? usersLabel(ld) : 'this load'} (${others.length})`),
      ...others.map((a) => load(a, refName, runId))) : h('span')]));
}

function load(a: Accounting, refName: string, runId: string): HTMLElement {
  const ours = 'Ours', ref = refName;
  const src = (t: Term, who: string, c: Cell, side: 'ours' | 'ref'): Src => [['What', `${t.label}, ${who}${a.load ? `, ${usersLabel(a.load)}` : ''}`],
    ['How', c.how ?? t.how ?? 'not stated'], ['Run', h('span', { class: 'mono' }, a.run_id)], ['Harness files', a.sources[side] ? h('span', { class: 'mono' }, a.sources[side]) : null],
    ['Accounting file', h('span', { class: 'mono' }, a.file)], ['Setting', side === 'ours' ? a.setting : null], ['Modal app', side === 'ours' && a.app_id ? h('span', { class: 'mono' }, a.app_id) : null]];
  const cell = (t: Term, side: 'ours' | 'ref') => {
    const c = t[side], k = KIND[c.mark], col = side === 'ours' ? ours : ref;
    if (c.value === null || k === null) return h('td', { class: 'nx-acct-nm', dataset: { mark: 'not measured', col }, title: c.how ?? t.how ?? '' }, 'not measured');
    return h('td', { dataset: { mark: c.mark, col } }, numBtn(fmt(c.value, t), t.unit && t.unit !== 'ms' && !t.key.endsWith('cache_hit_rate') ? t.unit : null, k, src(t, side === 'ours' ? ours : ref, c, side)));
  };
  const diff = (t: Term) => {
    const o = t.ours, r = t.ref;
    const col = `Ours − ${ref}`;
    if (o.value === null || r.value === null || KIND[o.mark] === null || KIND[r.mark] === null || t.key.endsWith('cache_hit_rate') || t.unit !== 'ms') return h('td', { class: 'faint', dataset: { col } }, '–');
    const d = o.value - r.value;
    return h('td', { class: d > 0 ? 'nx-acct-worse' : '', dataset: { col } }, `${d > 0 ? '+' : d < 0 ? '−' : ''}${fmt(Math.abs(d), t)}`);
  };
  const rows: HTMLElement[] = [];
  for (const [g, name] of GROUPS) {
    const ts = a.terms.filter((t) => t.group === g);
    if (!ts.length) continue;
    rows.push(h('tr', { class: 'nx-acct-group' }, h('th', { colspan: 4, scope: 'colgroup' }, name, g === 'per_token' || g === 'ttft' ? h('span', { class: 'nx-unit' }, 'ms') : null)));
    for (const t of ts) rows.push(h('tr', { dataset: { key: t.key } }, h('td', { class: 'nx-acct-term' }, t.label), cell(t, 'ours'), cell(t, 'ref'), diff(t)));
  }
  const total = (side: 'ours' | 'ref') => a.terms.filter((t) => t.group === 'per_token' && t.key !== 'ms_per_output_token').reduce((s, t) => s + (t[side].value ?? 0), 0);
  const steps = a.step_at_batch.filter((s) => s.ours || s.ref);
  const when = a.t ? `${dateTime(a.t)} (${a.t_basis})` : null;
  return h('div', { class: 'nx-panel nx-acct-load', dataset: { load: String(a.load ?? '') } },
    h('div', { class: 'nx-acct-head' },
      h('div', { class: 'medium' }, a.load ? usersLabel(a.load) : 'Load not stated', a.setting ? h('span', { class: 'faint' }, ` · setting ${a.setting}`) : null),
      h('div', { class: 'small muted' }, [`Run ${a.run_id}${a.run_id === runId ? ' (this run)' : ''}`, when, `${ref}: ${a.sources.ref ?? 'source not stated'}`].filter(Boolean).join(' · ')),
      h('div', { class: 'small muted' }, `Per output token, first token included: ours ${total('ours').toFixed(2)} ms, ${ref} ${total('ref').toFixed(2)} ms (the per-token terms added here).`)),
    h('div', { class: 'nx-table-wrap' }, h('table', { class: 'nx-table nx-acct-table' },
      h('thead', null, h('tr', null, h('th', null, 'Term'), h('th', null, ours), h('th', null, ref), h('th', null, `Ours − ${ref}`))),
      h('tbody', null, rows))),
    steps.length ? h('details', { class: 'nx-acct-steps' }, h('summary', null, `Step at a batch, as the client sees it (${steps.length} batch sizes)`),
      h('p', { class: 'small muted' }, `${a.step_how}. Measured at the client.`),
      h('div', { class: 'nx-table-wrap' }, h('table', { class: 'nx-table' },
        h('thead', null, h('tr', null, h('th', null, 'Requests decoding'), h('th', null, `${ours}, p50`), h('th', null, `${ref}, p50`), h('th', null, `${ours}, p90`), h('th', null, `${ref}, p90`))),
        h('tbody', null, steps.map((s) => h('tr', null, h('td', null, String(s.batch)),
          ...[s.ours?.p50, s.ref?.p50, s.ours?.p90, s.ref?.p90].map((v) => (typeof v === 'number' ? h('td', null, `${v.toFixed(1)} ms`) : h('td', { class: 'nx-acct-nm' }, 'not measured')))))))))
      : null);
}
