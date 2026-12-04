// The series a run's performance charts draw, in one place so the Pareto chart, the TTFT chart, the tables and
// the report always agree. Colours come from palette.ts: ours = violet (the accent), vLLM = orange, SGLang = aqua.
import { SERIES } from '../palette';
import type { RunDetail } from '../api';
import { num } from '../format';
import { newestBuild, pts, std, refEngine, refLabel, type Pt } from '../model';

export const COLORS = SERIES;

export interface Series {
  id: string;
  label: string;
  color: string;
  role: 'ours' | 'first' | 'reference' | 'published' | 'calibration' | 'goal';
  marker: 'dot' | 'ring' | 'ringdot' | 'none';
  pointLabel?: string;
  line: boolean;
  dashed?: boolean;
  points: Pt[];
  about: string;
}

function colorFor(engine: string): string {
  const e = engine.toLowerCase();
  return e.startsWith('sglang') ? COLORS.sglang : COLORS.vllm;
}

const p_ = (run: RunDetail) => run.pareto;
function samePoints(a: Pt[], b: Pt[]): boolean {
  return a.length === b.length && a.every((p) => b.some((q) => q.conc === p.conc && q.x === p.x && q.y === p.y));
}

const MINUTES: Record<string, number> = { fast: 20, official: 60 };
/** Our engine's points: one series for each engine build and kind of measurement, so a line never joins two of either. */
function ourSeries(ours: Pt[], first: Pt[], sim: string, dry: boolean, every: Pt[]): Series[] {
  const now = newestBuild(every);  // every test counts for which build is newest
  const known = [...ours, ...first].every((p) => !!p.commit);
  const firstBuild = first.length ? first.reduce((a, b) => ((b.t ?? 0) < (a.t ?? 0) ? b : a)).commit : null;
  const groups = new Map<string, { name: 'ours' | 'first' | 'earlier'; build: string | null; mode: string; points: Pt[] }>();
  const add = (p: Pt, name: 'ours' | 'first' | 'earlier') => {
    const k = `${name}|${known ? p.commit : ''}|${p.mode}`;
    const g = groups.get(k) ?? { name, build: p.commit, mode: p.mode, points: [] };
    if (!samePoints([p], g.points.filter((q) => q.conc === p.conc))) g.points.push(p);
    groups.set(k, g);
  };
  const of = (p: Pt) => (!known ? null : p.commit === now ? 'ours' as const : p.commit === firstBuild ? 'first' as const : 'earlier' as const);
  for (const p of ours) add(p, of(p) ?? 'ours');
  if (known || !samePoints(first, ours)) for (const p of first) add(p, of(p) ?? 'first');
  const list = [...groups.values()];
  const modes = new Set(list.map((g) => g.mode)).size > 1;
  const seq = { ours: 0, first: 1, earlier: 2 };
  return list.sort((a, b) => seq[a.name] - seq[b.name] || a.mode.localeCompare(b.mode)).map((g) => {
    const points = g.points.sort((a, b) => a.conc - b.conc);
    const name = g.name === 'ours' ? `Your engine${sim}` : g.name === 'first' ? 'First build' : `Earlier build ${String(g.build).slice(0, 7)}`;
    const what = g.name === 'ours' ? (dry ? 'Latest integrated measurement, simulated' : 'Latest measurement of the engine this run built')
      : g.name === 'first' ? 'The engine before any optimization' : 'An earlier engine build';
    return { id: g.name === 'ours' && !modes ? 'ours' : `${g.name}-${g.build ?? ''}-${g.mode}`, label: modes ? `${name}, ${g.mode}` : name, color: g.name === 'ours' ? COLORS.ours : COLORS.muted,
      role: g.name === 'ours' ? 'ours' as const : 'first' as const, marker: modes && g.mode === 'official' ? 'ringdot' as const : 'dot' as const, line: points.length > 1, points,
      about: `${what}${modes && MINUTES[g.mode] ? `, ${g.mode} mode (${MINUTES[g.mode]} minutes per load)` : ''}${known && g.build ? `, build ${g.build.slice(0, 7)}` : ''}` };
  });
}

export function runSeries(run: RunDetail): { series: Series[]; notes: string[] } {
  const p = run.pareto;
  const refName = refLabel(refEngine(run));
  const sim = run.dry_run ? ' (simulated)' : '';
  const out: Series[] = [];
  const notes: string[] = [];
  const ours = std(p?.ours?.latest).sort((a, b) => a.conc - b.conc);
  const first = std(p?.ours?.first).sort((a, b) => a.conc - b.conc);
  const ref = std(p?.reference?.points);
  const published = run.extras?.published ?? null;

  out.push(...ourSeries(ours, first, sim, !!run.dry_run, [...pts(p?.ours?.latest), ...pts(p?.ours?.history)]));
  // engines measured but not released: each its own point, never joined to the released engine's
  const rel = (run.extras as any)?.release as { commit: string; version: string } | null | undefined;
  if (rel) for (const o of out) if (o.role === 'ours') Object.assign(o, { label: `Your engine, ${rel.commit} (released)`, about: `${o.about}. The live system promoted it as ${rel.version}` });
  for (const p of std((p_(run) as any)?.candidates)) {
    if (p.commit && rel) out.push({ id: `cand-${p.tag}`, label: `${p.commit.slice(0, 7)}, not released${p.valid ? '' : ', not valid'}`, color: COLORS.ours, role: 'first', marker: 'ring', line: false, points: [p],
      about: `An engine that was measured but not released, build ${p.commit.slice(0, 7)}` });
  }

  if (published && Object.keys(published).length) {
    for (const eng of ['vllm', 'sglang']) {
      const s = published[eng];
      if (!s) continue;
      out.push({ id: `pub-${eng}`, label: `${refLabel(eng)}, published`, color: colorFor(eng), role: 'published', marker: 'dot', line: true,
        points: pts(s.points).sort((a, b) => a.conc - b.conc),
        about: `InferenceX published result${s.date ? `, ${s.date}` : ''}, official mode, ${run.hardware.count}× ${run.hardware.gpu}` });
    }
    for (const mode of ['fast', 'official']) {
      const pm = ref.filter((r) => r.mode === mode).sort((a, b) => a.conc - b.conc);
      if (pm.length) out.push({ id: `cal-${mode}`, label: `${refName}, our run, ${mode}`, color: colorFor(refEngine(run)), role: 'calibration',
        marker: mode === 'fast' ? 'ring' : 'ringdot', line: false, points: pm, pointLabel: mode,
        about: `${refName} measured by this run on the same GPUs and harness, ${mode} mode (${mode === 'fast' ? 20 : 60} minutes per load)` });
    }
    const pubRef = pts(published[refEngine(run)]?.points).sort((a, b) => a.conc - b.conc);
    const factor = p?.goal?.factor ?? 2;
    if (pubRef.length > 1 && p?.goal?.kind === 'pareto') out.push(goal(pubRef, factor, refName));
  } else {
    if (ref.length) out.push({ id: 'ref', label: `${refName}${sim}${ref.every((p) => !p.valid) ? ', not valid' : ''}`, color: colorFor(refEngine(run)), role: 'reference', marker: 'dot', line: ref.length > 1 && ref.every((p) => p.valid),
      points: ref.sort((a, b) => a.conc - b.conc), about: `${refName} measured by this run on the same ${run.hardware.count}× ${run.hardware.gpu} and harness` });
    const factor = p?.goal?.factor;
    if (p?.goal?.kind === 'pareto' && factor && ref.length > 1) out.push(goal(ref.sort((a, b) => a.conc - b.conc), factor, refName));
  }
  if (run.dry_run && out.length) notes.push('Dry run: every point on this chart is simulated. Nothing ran on a GPU.');
  return { series: out, notes };
}

function goal(ref: Pt[], factor: number, refName: string): Series {
  return { id: 'goal', label: `Goal: ${num(factor)}× ${refName}`, color: COLORS.ours, role: 'goal', marker: 'none', line: true, dashed: true,
    points: ref.map((r) => ({ ...r, y: r.y * factor })), about: `${num(factor)}× ${refName}'s throughput at the same interactivity` };
}
