// Gate verdicts for the lead's run, read from its ledger records: the only source of pass or fail for fidelity and
// accuracy. A check counts only when the verdict judged it. Two things are never a pass: a check named only in a
// verdict's summary text, and c_agentx_c16, whose "pass" means a 16-user measurement exists, not that it met a bar.
import { api, type RunDetail } from './api';
import { appliesTo, besidePass, noteHead, noteText, noteVerdicts, replacedText } from './model';

export interface CheckView { check: string; state: 'passed' | 'failed' | 'override' | 'measured' | 'not judged'; detail?: string }
export interface Correction { t: number | null; of: 'verdict' | 'decision'; summary: string; field?: string; by?: string }
export interface VerdictRow {
  t: number | null; short: string; pass: boolean; override: boolean; commit: string | null; vllm_tag: string | null;
  checks: CheckView[]; gsm8k: { after: number; before: number | null; n: number | null } | null; decision: string | null; corrections: Correction[]; notes: { t: number | null; head: string; text: string }[];  // head: the line shown next to the result
  beside: string[];           // the notes to show next to a pass
  supersededWhy: string | null;
  superseded: string | null;  // what is true now, when a later record replaced this verdict
  word: string;               // failed, superseded, passed with an override, passed
}

/** What later records say about one of the lead's merge gates, by its tag. */
export interface GateMark { superseded: { status: string; why: string | null } | null; beside: string[]; notes: { t: number | null; head: string; text: string }[] }

const NAMES: [string, string][] = [['a_fidelity', 'Fidelity against the gate’s baseline'], ['d_anchor_drift', 'Drift from the stage-1 anchor'],
  ['b_gsm8k', 'GSM8K'], ['c_agentx_c16', 'AgentX at 16 users'], ['op_tests', 'Operator tests']];
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

export function verdictRows(recs: { kind: string | null; t: number | null; rec: Record<string, any> }[]): { verdicts: VerdictRow[]; corrections: Correction[]; gateMark: (tag: string) => GateMark } {
  const corrections: Correction[] = recs.filter((r) => r.kind === 'gate_verdict_correction' || r.kind === 'correction')
    .map((r) => ({ t: r.t, of: (r.kind === 'correction' ? 'decision' : 'verdict') as Correction['of'], summary: String(r.rec.summary ?? '') })).sort((a, b) => (b.t ?? 0) - (a.t ?? 0));
  const fixes = (app: unknown) => recs.filter((r) => r.kind === 'gate_verdict_correction' && (r.rec.applies_to ?? []).includes(app))
    .map((r) => ({ t: r.t, of: 'verdict' as const, summary: String(r.rec.summary ?? ''), field: r.rec.field as string | undefined, by: r.rec.by as string | undefined }));
  // lane A's notes on a verdict: its status and limits, as recorded
  const notes = (...keys: unknown[]) => recs.filter((r) => r.kind === 'gate_verdict_note' && appliesTo(r.rec, ...keys)).sort((a, b) => (a.t ?? 0) - (b.t ?? 0))
    .map((r) => ({ t: r.t, head: noteHead(r.rec), text: noteText(r.rec) }));
  const verdicts = recs.filter((r) => r.kind === 'gate_verdict' && typeof r.rec.pass === 'boolean').map((r): VerdictRow => {
    const v = r.rec;
    const list: any[] = Array.isArray(v.checks) ? v.checks.filter((c: any) => c && typeof c === 'object') : [];
    const judged = (id: string) => (Array.isArray(v.judged) ? v.judged.includes(id) : true);
    const checks = NAMES.map(([id, check]): CheckView => {
      const c = list.find((x) => x.check === id && typeof x.pass === 'boolean' && x.judged !== false);
      if (!c || !judged(id)) return { check, state: 'not judged' };
      if (id === 'c_agentx_c16') return num(c.tput_per_gpu) === null ? { check, state: 'not judged' } : { check, state: 'measured', detail: `${Math.round(c.tput_per_gpu).toLocaleString('en-US')} total tok/s/GPU` };
      if (id === 'op_tests' && num(c.rc) === null) return { check, state: 'not judged' };  // no test run behind it
      if (c.pass) return /override/.test(String(c.fixed_positions?.verdict ?? '')) ? { check, state: 'override' } : { check, state: 'passed' };
      const where = (c.fixed_positions?.gating_positions ?? []).filter((p: any) => Array.isArray(p) && p.length >= 2).map((p: any) => `row ${p[0]}, position ${p[1]}`);
      return { check, state: 'failed', detail: where.join('; ') || undefined };
    });
    const g = list.find((x) => x.check === 'b_gsm8k');
    return { t: r.t, short: String(v.label ?? '').split(' (')[0].split(' on ')[0].split(';')[0].split(':')[0].trim() || 'change', pass: v.pass, override: checks.some((c) => c.state === 'override'),
      commit: v.commit ?? null, vllm_tag: v.vllm_tag ?? null, checks, decision: v.decision ?? null, corrections: fixes(v.after_app), notes: notes(v.after_app), beside: besidePass(recs, v.after_app), superseded: replacedText(recs, v.after_app)?.status ?? null, supersededWhy: replacedText(recs, v.after_app)?.why ?? null,
      word: replacedText(recs, v.after_app) ? 'superseded' : !v.pass ? 'failed' : checks.some((c) => c.state === 'override') ? 'passed with an override' : 'passed',
      gsm8k: g && num(g.after) !== null ? { after: g.after, before: num(g.before), n: num(g.n?.effective ?? g.n) } : null };
  }).sort((a, b) => (b.t ?? 0) - (a.t ?? 0));
  const gateMark = (tag: string): GateMark => ({ superseded: replacedText(recs, tag), beside: besidePass(recs, tag), notes: notes(tag) });
  return { verdicts, corrections, gateMark };
}

let cached: { t: number; v: Promise<ReturnType<typeof verdictRows>> } | null = null;
/** The lead's run with its verdicts and corrections attached (from the ledger, at most every 30 s). */
const fetchVerdicts = async (id: string) => {
  const [a, b] = await Promise.all([api.ledger(id, { stream: 'lane_a', q: 'gate_verdict', limit: 200 }), api.ledger(id, { stream: 'decisions', q: '"correction"', limit: 200 })]);
  const recs = [...a.records, ...b.records] as any[];
  noteVerdicts(recs);
  return verdictRows(recs);
};
const load = (id: string) => {
  if (!cached || Date.now() - cached.t > 30_000) cached = { t: Date.now(), v: fetchVerdicts(id) };
  return cached.v;
};
/** Start reading the lead's verdicts before its run detail arrives. */
export const prefetchVerdicts = (id: string): void => { if (id === 'dsv41-h200') load(id).catch(() => { cached = null; }); };
export async function withVerdicts(run: RunDetail): Promise<RunDetail> {
  if (run.source !== 'app_api') return run;
  // when the ledger cannot be read, no verdict is shown rather than one from another source
  const v = await load(run.id).catch(() => { cached = null; return { verdicts: [], corrections: [], gateMark: () => ({ superseded: null, beside: [], notes: [] }) as GateMark }; });
  const gates = (run.gates ?? []).map((g) => ({ ...g, mark: v.gateMark(String(g.request)) }));
  return { ...run, gates, extras: { ...(run.extras as any), verdicts: v.verdicts, corrections: v.corrections } } as RunDetail;
}
