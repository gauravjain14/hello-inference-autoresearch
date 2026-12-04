// How a run's alerts are shown. Two rules:
// 1. Every alert the launcher sends is shown, each on its own. None is merged, replaced, cut off or hidden.
// 2. What an alert is comes from its fields (arc/runs.py alerts()), never from its words, which anyone may have written.
// Alerts from an older launcher have no `id` or `type`. Those are spend alerts if they carry amounts, else "other".

export interface Resolution { id?: unknown; t?: unknown; how?: unknown; command?: unknown; parent?: unknown; trusted?: unknown; confirmed_from_this_computer?: unknown }
export interface AnyAlert {
  id?: unknown; type?: unknown; t?: unknown; level?: unknown; scope?: unknown; title?: unknown; summary?: unknown;
  spent_usd?: unknown; cap_usd?: unknown; app?: unknown; job_id?: unknown; resolved?: unknown; resolutions?: unknown;
  confirmation?: unknown; confirmation_id?: unknown; time?: unknown; reason?: unknown; said_by?: unknown; confirmed_from?: unknown; nothing_checks_who?: unknown;
}
export interface ResolutionView { how: string; t: number | null; command: string; parent: string; trusted: boolean; alsoConfirmed: boolean }
export interface AlertView {
  id: string;                 // the launcher's id as it is; only to tell alerts apart
  kind: 'spend' | 'job' | 'other';
  confirmation: boolean;
  resolved: boolean;          // the launcher says the job ended, from a trusted record; shown quietly, never hidden
  loud: boolean;
  title: string;
  text: string;
  facts: [string, string][];  // named fields, shown as they are
  note: string | null;
  resolutions: ResolutionView[];
  spend: { scope: string; spent_usd: number; cap_usd: number; level: string } | null;
  t: number | null;
}

const str = (v: unknown): string => (typeof v === 'string' ? v.trim() : typeof v === 'number' ? String(v) : '');
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const amounts = (a: AnyAlert) => { const s = num(a.spent_usd), c = num(a.cap_usd); return s !== null && c !== null && c > 0 ? { spent_usd: s, cap_usd: c } : null; };
const kindOf = (a: AnyAlert): AlertView['kind'] => {
  if (a.type === undefined || a.type === null) return amounts(a) && str(a.scope) !== 'job' ? 'spend' : 'other';
  return a.type === 'spend' || a.type === 'job' ? a.type : 'other';
};
/** A spend alert that says its cap was reached. */
export const capReached = (a: AnyAlert): boolean => !!a && typeof a === 'object' && kindOf(a) === 'spend' && a.level === 'reached';

function resolutionView(x: unknown): ResolutionView {
  const r = (x && typeof x === 'object' ? x : {}) as Resolution;
  return { how: str(r.how) || 'Something was recorded later; it does not say how', t: num(r.t), command: str(r.command) || 'not recorded', parent: str(r.parent) || 'not recorded',
    trusted: r.trusted === true, alsoConfirmed: r.confirmed_from_this_computer === true };
}

function view(x: unknown, n: number): AlertView {
  const bare = { id: `no-id-${n}`, confirmation: false, resolved: false, facts: [] as [string, string][], note: null, resolutions: [] as ResolutionView[], spend: null, t: null };
  if (!x || typeof x !== 'object' || Array.isArray(x)) return { ...bare, kind: 'other', loud: true, title: 'An alert could not be read', text: `Alert ${n + 1} of this run.` };
  const a = x as AnyAlert;
  const kind = kindOf(a);
  const base = { ...bare, id: str(a.id) || bare.id, kind, t: num(a.t), text: str(a.summary) };
  if (kind === 'spend') {
    const m = amounts(a), level = str(a.level);
    return { ...base, loud: level !== 'approaching', spend: m ? { scope: str(a.scope), level, ...m } : null, text: m ? '' : base.text || 'Its amounts are not recorded.',
      title: level === 'reached' ? 'Spend cap reached' : level === 'approaching' ? 'Spend cap approaching' : 'Spend alert' };
  }
  if (kind === 'other') return { ...base, loud: true, title: str(a.title) || 'Alert', text: base.text || 'No details are recorded.' };

  const list = a.resolutions === undefined || a.resolutions === null ? [] : Array.isArray(a.resolutions) ? a.resolutions : [a.resolutions];
  const resolutions = list.map(resolutionView);
  const confirmation = a.confirmation === true;
  // quiet only if the launcher says so and shows the trusted record behind it
  const resolved = !confirmation && a.resolved === true && resolutions.some((r) => r.trusted);
  const facts: [string, string][] = [];
  const fact = (k: string, v: unknown) => { const s = str(v); if (s) facts.push([k, s]); };
  fact('Job', a.job_id); fact('App', a.app);
  if (confirmation) { fact('Time', a.time); fact('Reason given', a.reason); fact('Role claimed, not checked', a.said_by); fact('From', a.confirmed_from); fact('Confirmation', a.confirmation_id); }
  const open = resolutions.some((r) => r.trusted) ? 'This alert is not marked as resolved.' : 'Nothing here shows that the job ended. It may still be running.';
  return { ...base, confirmation, resolved, loud: !resolved, resolutions, facts, text: base.text || 'No details are recorded.', title: str(a.title) || (confirmation ? 'Confirmed from this computer' : 'Job alert'),
    note: confirmation || a.nothing_checks_who === true ? 'Nothing checks who did it yet.' : resolved ? null : open };
}

/** One view for every alert, open ones first, then quiet ones, each in the launcher's order. */
export function alertViews(alerts: unknown): AlertView[] {
  if (alerts === undefined || alerts === null) return [];
  const list = Array.isArray(alerts) ? alerts : [alerts];
  const out = list.map(view);
  return [...out.filter((v) => v.loud), ...out.filter((v) => !v.loud)];
}
