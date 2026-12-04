// A run's targets: published numbers it is judged against (RunSpec.targets, checked by arc.spec.Target; the launcher copies
// them at launch into the ledger, stream control, kind targets_set). The rules here follow arc/targets.py: a target matches a
// point only for the run's benchmark, model, GPU type and count, and at its load; the percent is rounded to 0.1; met is 95.
import type { Pt } from './model';

export const METRICS = {
  total_tok_s_gpu: { label: 'Total tok/s/GPU', unit: 'tok/s/GPU', better: 'higher' },
  output_tok_s_gpu: { label: 'Output tok/s/GPU', unit: 'tok/s/GPU', better: 'higher' },
  ttft_p50_s: { label: 'TTFT p50', unit: 's', better: 'lower' },
  ttft_p90_s: { label: 'TTFT p90', unit: 's', better: 'lower' },
  itl_p50_ms: { label: 'ITL p50', unit: 'ms', better: 'lower' },
  itl_p90_ms: { label: 'ITL p90', unit: 'ms', better: 'lower' },
  interactivity_p50: { label: 'Interactivity p50', unit: 'tok/s/user', better: 'higher' },
  interactivity_p90: { label: 'Interactivity p90', unit: 'tok/s/user', better: 'higher' },
  acceptance_length: { label: 'Acceptance length', unit: 'tokens/step', better: 'higher' },
} as const;
export type Metric = keyof typeof METRICS;
export const LINE = 0.95;   // the owner's bar: at least 95% of the published number (arc/targets.py PASS_PCT)
/** The benchmark name a target must carry for a run's workload (arc/targets.py benchmark_name). */
export const benchmarkName = (w: { kind?: string; mode?: string } | null | undefined): string | null =>
  w?.kind === 'agentx' || !w ? (w?.mode === 'fast' ? 'AgentX fast' : 'AgentX standard') : null;

export interface Target {
  metric: Metric; value: number; unit: string; better: 'higher' | 'lower'; users: number; context?: number | null;
  benchmark: { name: string; settings: Record<string, unknown> }; hardware: { gpu: string; count: number }; model: string;
  source: string; date: string; note?: string | null;
}

/** Check a pasted list of targets field by field. Errors, never defaults: a target with a missing field is refused. */
export function validateTargets(text: string, bench: string | null = null): { targets: Target[]; errors: string[] } {
  if (!text.trim()) return { targets: [], errors: [] };
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (e) {
    return { targets: [], errors: [`Not JSON: ${(e as Error).message}`] };
  }
  if (!Array.isArray(data)) return { targets: [], errors: ['Paste a list of targets: [ {...}, {...} ]'] };
  const errors: string[] = [];
  const isInt = (v: unknown) => Number.isInteger(v);
  data.forEach((t: any, i) => {
    const at = `Target ${i + 1}`;
    if (!t || typeof t !== 'object') { errors.push(`${at}: not an object`); return; }
    if (!(t.metric in METRICS)) errors.push(`${at}: metric must be one of ${Object.keys(METRICS).join(', ')}`);
    if (typeof t.value !== 'number' || !Number.isFinite(t.value) || t.value <= 0) errors.push(`${at}: value must be a number above 0`);
    if (typeof t.unit !== 'string' || !t.unit) errors.push(`${at}: unit is missing`);
    else if (t.metric in METRICS && METRICS[t.metric as Metric].unit !== t.unit) errors.push(`${at}: the unit of ${t.metric} is ${METRICS[t.metric as Metric].unit}, not ${t.unit}`);
    if (t.better !== 'higher' && t.better !== 'lower') errors.push(`${at}: better must be "higher" or "lower"`);
    else if (t.metric in METRICS && METRICS[t.metric as Metric].better !== t.better) errors.push(`${at}: ${t.metric} is better ${METRICS[t.metric as Metric].better}, not ${t.better}`);
    if (!(isInt(t.users) && t.users >= 1)) errors.push(`${at}: users must be a whole number, 1 or more`);
    if (!(t.context === undefined || t.context === null || (isInt(t.context) && t.context > 0))) errors.push(`${at}: context must be a whole number of tokens, or left out`);
    if (!t.benchmark || typeof t.benchmark.name !== 'string' || !t.benchmark.name || typeof t.benchmark.settings !== 'object' || t.benchmark.settings === null)
      errors.push(`${at}: benchmark needs a name and a settings object`);
    else if (bench && t.benchmark.name !== bench) errors.push(`${at}: the benchmark name must be "${bench}" for this run's workload, not "${t.benchmark.name}"`);
    if (!t.hardware || typeof t.hardware.gpu !== 'string' || !t.hardware.gpu || !isInt(t.hardware.count) || t.hardware.count < 1)
      errors.push(`${at}: hardware needs a gpu and a count`);
    if (typeof t.model !== 'string' || !/^[\w.-]+\/[\w.-]+$/.test(t.model)) errors.push(`${at}: model must be a Hugging Face id (org/name)`);
    if (typeof t.source !== 'string' || !t.source.trim()) errors.push(`${at}: source (a URL or a file) is missing`);
    if (typeof t.date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(t.date)) errors.push(`${at}: date must be YYYY-MM-DD`);
    if (t.note !== undefined && t.note !== null && typeof t.note !== 'string') errors.push(`${at}: note must be text`);
    const known = ['metric', 'value', 'unit', 'better', 'users', 'context', 'benchmark', 'hardware', 'model', 'source', 'date', 'note'];
    const extra = Object.keys(t).filter((k) => !known.includes(k));
    if (extra.length) errors.push(`${at}: unknown field${extra.length > 1 ? 's' : ''} ${extra.join(', ')}`);
  });
  return { targets: errors.length ? [] : (data as Target[]), errors };
}

/** Percent of target: measured over target when higher is better, target over measured when lower is better; as a fraction,
 *  rounded the way arc/targets.py rounds the percent (to 0.1). */
export const pctOf = (t: Target, measured: number): number => Math.round(1000 * (t.better === 'higher' ? measured / t.value : t.value / measured)) / 1000;
export const pctText = (f: number): string => `${(Math.round(f * 1000) / 10).toFixed(1).replace(/\.0$/, '')}%`;

/** The run's measured number for a target, from its standard points at the target's load; null when nothing matches.
 *  Like arc/targets.py: the target's benchmark, model, GPU type and count must be the run's. */
export function measuredFor(t: Target, ours: Map<number, Pt>, run?: { model?: string | null; hardware?: { gpu: string; count: number } | null; bench?: string | null }): { value: number; point: Pt } | null {
  if (t.context !== undefined && t.context !== null) return null;   // the fixed benchmark's points carry no single context length
  if (run?.model && t.model !== run.model) return null;
  if (run?.hardware && (t.hardware.gpu !== run.hardware.gpu || t.hardware.count !== run.hardware.count)) return null;
  if (run?.bench && t.benchmark.name !== run.bench) return null;
  const p = ours.get(t.users);
  if (!p) return null;
  const v = t.metric === 'total_tok_s_gpu' ? p.y : t.metric === 'output_tok_s_gpu' ? p.outputY
    : t.metric === 'ttft_p90_s' ? p.ttft : t.metric === 'interactivity_p90' ? p.x : null;
  return typeof v === 'number' && v > 0 ? { value: v, point: p } : null;
}
