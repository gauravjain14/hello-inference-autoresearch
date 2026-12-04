// Which model-and-GPU pairs have we tested? Read from the run records, never from a list written here.
// A pair is tested when a real (not simulated) run of ours got past its engine phase on that GPU, or when a gate judged
// our engine on it. Otherwise: "never". If a record cannot be read, the answer is "unknown", never "never" or "tested".
// Resin, the project our engine came from, lists some runs of its own in its docs. Those are not ours: they are quoted
// with their link, and they never count as tested.
import { api, type LedgerRecord } from './api';
import { besidePass, cleanLeverTitle, replacedText, verdictView } from './model';
import resinDoc from '../../engine/resin/docs/cuda-graphs.md?raw';

export type Tested = 'tested' | 'never' | 'unknown';
const norm = (s: string | null | undefined) => String(s ?? '').trim().toUpperCase();
const pairKey = (model: string, gpu: string) => `${model.trim().toLowerCase()}|${norm(gpu)}`;

/** The newest gate verdict on a pair. `what`: the thing it judged (usually one change, not the whole engine). */
export interface PairVerdict { t: number | null; what: string; word: string; bad: boolean; oneChange: boolean; now: string | null; beside: string[]; source: string; engine?: string | null; rule?: string | null }
export interface PairInfo { state: Tested; verdict: PairVerdict | 'none' | 'unreadable'; all: PairVerdict[]; withdrawn: Withdrawn[] }
export interface Withdrawn { parts: string[]; source: string }
interface Known { verdicts: PairVerdict[]; unreadable: boolean; withdrawn: Withdrawn[] }
let cached: { t: number; v: Promise<{ pairs: Map<string, Known>; complete: boolean }> } | null = null;

const WORD: Record<string, string> = { confirmed: 'confirmed', rejected: 'rejected', neutral: 'no clear gain' };
function verdictsOf(recs: LedgerRecord[], launched: boolean, rid: string): PairVerdict[] {
  const withdrawn = new Set(recs.filter((r) => r.kind === 'erratum').map((r) => String((r.rec as any).corrects)));
  const replaced = (app: unknown) => replacedText(recs as any, app)?.status ?? null;
  return recs.filter((r) => r.kind === 'gate_verdict').map((r): PairVerdict | null => {
    const x = r.rec as any;
    if (typeof x.pass === 'boolean') {
      const v = verdictView(x);
      return { engine: x.commit ? String(x.commit).split(' ')[0] : null, rule: x.criterion ? String(x.criterion) : null, t: r.t, what: v.short, now: replaced(x.after_app), word: replaced(x.after_app) ? 'superseded' : withdrawn.has(r.sha) ? 'withdrawn' : !x.pass ? 'failed' : v.override ? 'passed with an override' : 'passed', bad: !x.pass, oneChange: launched, beside: besidePass(recs as any, x.after_app), source: `${rid}, ${r.stream} record ${r.index + 1}` };
    }
    return x.verdict ? { t: r.t, what: cleanLeverTitle(String(x.lever ?? 'a change')), word: WORD[x.verdict] ?? String(x.verdict), bad: x.verdict === 'rejected', oneChange: true, now: null, beside: [], source: `${rid}, ${r.stream} record ${r.index + 1}` } : null;
  }).filter((v): v is PairVerdict => !!v);
}

async function readPairs(): Promise<{ pairs: Map<string, Known>; complete: boolean }> {
  const pairs = new Map<string, Known>();
  let complete = true;
  const unread = new Set<string>();
  const [l, a] = await Promise.allSettled([api.launcherRuns(), api.appRuns()]);
  if (l.status === 'rejected' || a.status === 'rejected') complete = false;
  const app = a.status === 'fulfilled' ? a.value.runs : [];
  const runs = [...(l.status === 'fulfilled' ? l.value.runs : []), ...app].filter((r) => !r.dry_run);
  await Promise.all(runs.map(async (r) => {
    if (!r.model || !r.hardware?.gpu) return;   // a folder with no model or machine (a test of the launcher, Dec 3 23:58) is no pair
    const ran = (r.phases ?? []).some((p) => p.name === 'engine' && p.state === 'done');
    if (!ran && r.created) return;  // launched, and never got past its engine phase
    const k = pairKey(r.model, r.hardware.gpu);
    const add = (v: PairVerdict[], unreadable = false, gone: Withdrawn[] = []) => {
      const cur = pairs.get(k) ?? { verdicts: [], unreadable: false, withdrawn: [] };
      pairs.set(k, { verdicts: [...cur.verdicts, ...v], unreadable: cur.unreadable || unreadable, withdrawn: [...cur.withdrawn, ...gone] });
    };
    if (ran) add([]);
    try {
      const lead = app.some((x) => x.id === r.id);
      const p = await api.ledger(r.id, { stream: lead ? 'lane_a' : 'gate', q: lead ? 'gate_verdict' : undefined, limit: 200 });
      const v = verdictsOf(p.records, !!r.created || lead, r.id);
      // a folder that was never launched counts only if a gate judged our engine there
      const gone = p.records.filter((x) => x.kind === 'erratum').map((x) => ({ parts: [(x.rec as any).withdrawn].flat().filter(Boolean).map(String), source: `${r.id}, ${x.stream} record ${x.index + 1}` }));
      if (ran || p.records.some((x) => x.kind === 'gate_verdict')) add(v, false, gone);
    } catch (e) {
      const missing = (e as { status?: number }).status === 404;  // no ledger at all is not a failed read
      if (ran) add([], !missing);
      else if (!missing) { complete = false; unread.add(k); }  // it may hold a verdict on this pair
    }
  }));
  for (const k of unread) { const cur = pairs.get(k); if (cur) pairs.set(k, { ...cur, unreadable: true }); }
  return { pairs, complete };
}

export async function pairInfo(model: string | null | undefined, gpu: string | null | undefined): Promise<PairInfo> {
  if (!model || !gpu) return { state: 'unknown', verdict: 'none', all: [], withdrawn: [] };
  if (!cached || Date.now() - cached.t > 60_000) cached = { t: Date.now(), v: readPairs().catch(() => ({ pairs: new Map<string, Known>(), complete: false })) };
  const { pairs, complete } = await cached.v;
  const k = pairs.get(pairKey(model, gpu));
  if (!k) return { state: complete ? 'never' : 'unknown', verdict: 'none', all: [], withdrawn: [] };
  const newest = [...k.verdicts].sort((x, y) => (y.t ?? 0) - (x.t ?? 0))[0];
  return { state: 'tested', verdict: k.unreadable ? 'unreadable' : newest ?? 'none', all: k.verdicts, withdrawn: k.withdrawn };
}
export const testedPair = async (model: string | null | undefined, gpu: string | null | undefined): Promise<Tested> => (await pairInfo(model, gpu)).state;

export interface ResinRun { name: string; gpu: string; link: string; sameModel?: boolean }
/** The rows of Resin's "completed generation runs" table, as written. */
export const resinRuns: ResinRun[] = resinDoc.split('\n').map((l) => l.match(/^\| \[([^/\]]+?) \/ ([^\]]+)\]\((https:\/\/[^)\s]+)\)/)).filter((m): m is RegExpMatchArray => !!m)
  .map((m) => ({ name: m[1].trim(), gpu: m[2].replace(/\s*×.*$/, '').trim(), link: m[3] }));
/** Resin's row for this model and GPU. Every word of its name must be in ours ("GPT-OSS 120B" is not our 20B). When ours
 *  has more words ("Inkling" against Inkling-2-Mini), the row does not say which model it was: sameModel is false. */
export function resinRun(model: string | null | undefined, gpu: string | null | undefined): ResinRun | null {
  const words = (s: string) => s.toLowerCase().split(/[^a-z0-9.]+/).filter(Boolean);
  const ours = new Set(words(String(model ?? '').split('/').pop() ?? ''));
  const row = resinRuns.find((r) => norm(r.gpu).replace(/\s+/g, '-') === norm(gpu) && words(r.name).every((w) => ours.has(w)));
  return row ? { ...row, sameModel: words(row.name).length === ours.size } : null;
}
