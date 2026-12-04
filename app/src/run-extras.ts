// What a run page shows beyond the core detail: the deployment plan it ran, the capabilities it turned on and off,
// signed gate verdicts and negative controls, spend alerts, the findings it recorded, and the report's limits.
// Lane P is adding these to GET /v1/runs/{id} (plan, capabilities, gates[].signature, gates[].negative_control,
// report.limits, findings; docs/app_api_requests.md). Until a field is there, it is read from the run's ledger streams.
import { api, type LedgerRecord, type RunDetail } from './api';
import { pairInfo, type PairInfo } from './tested';

export interface Capability {
  capability: string;
  id: string;
  origin: string;
  claim?: string | null;
  why?: string | null;
  switch?: unknown;
  measured?: unknown;
}

export interface PlanCandidateLite {
  id: string;
  label: string;
  engine?: string | null;
  gpus: number;
  pools?: PlanResult['pools'];
  at_slo?: PlanResult['at_slo'];
  meets_slo?: boolean;
  why?: string;
}

export interface PlanResult {
  errata?: (string | { text: string })[];  // known errors in how this plan was computed, set by lane P after the fact
  candidates?: PlanCandidateLite[];
  curves?: Record<string, { conc: number; p90_intvty: number; tput_per_gpu: number; p90_ttft: number; usd_per_mtok: number; healthy?: boolean }[]>;
  chosen?: string;
  chosen_by?: string;
  label?: string;
  engine?: string | null;
  gpus?: number;
  pools?: { role: string; gpus: number; engines?: number; tp: number; pp: number; ep: number; dp_attention: number; cp: number }[];
  at_slo?: { conc: number; p90_intvty: number; tput_per_gpu: number; p90_ttft: number; usd_per_mtok: number } | null;
  extrapolated?: string | null;
  slo?: { p90_intvty: number | null; p90_ttft: number | null };
  searched?: number;
  picks?: Record<string, string>;
  knowledge?: string[];
  calibration?: { points?: number; collapsed?: number; mape_tput_pct?: number; mape_intvty_pct?: number; mape_ttft_pct?: number } | null;
  deployment?: { pd_ratio?: [number, number] | null; af_ratio?: [number, number] | null; sample?: boolean } | null;
}

export interface Alert {
  t: number | null;
  level: 'approaching' | 'reached';
  scope: string;
  spent_usd: number;
  cap_usd: number;
  summary?: string;
}

export interface SignatureState {
  ok: boolean | null;   // null: signed, but this page can't verify it (lane P's launcher verifies)
  scheme?: string;
}

export interface NegativeControl {
  request: string;
  passed: boolean | null;
  test?: string;
  why?: string | null;
  summary?: string | null;
  signature: SignatureState | null;
}

export interface RunExtras {
  plan: { result: PlanResult; summary: string | null; t: number | null } | null;
  capabilities: { enabled: Capability[]; skipped: Capability[]; features: Record<string, unknown> | null; engineConfig: Record<string, unknown> | null } | null;
  signatures: Map<string, SignatureState>;   // gate request id -> its verdict's signature
  negctl: Map<string, NegativeControl>;      // gate request id -> its negative control
  alerts: Alert[];
  findings: { id: string; claim: string; kind?: string; confidence?: string }[];
  pair: PairInfo;            // what our records say about this model on this GPU
  interventions: string[];  // the operator's actions after launch, each with its account; empty: none recorded
}

const cache = new Map<string, { t: number; v: Promise<RunExtras> }>();

export function loadExtras(run: RunDetail): Promise<RunExtras> {
  const c = cache.get(run.id);
  if (c && Date.now() - c.t < 10_000) return c.v;
  const v = build(run);
  cache.set(run.id, { t: Date.now(), v });
  v.catch(() => cache.delete(run.id));
  return v;
}

async function stream(id: string, s: string): Promise<LedgerRecord[]> {
  try {
    const p = await api.ledger(id, { stream: s, limit: 2000 });
    return p.records.slice().reverse();  // oldest first
  } catch {
    return [];
  }
}

async function build(run: RunDetail): Promise<RunExtras> {
  const r = run as any;
  const need = (k: string) => r[k] === undefined;
  const [phases, caps, gate, negctl, alerts, kb, control] = await Promise.all([
    need('plan') ? stream(run.id, 'phases') : [],
    need('capabilities') ? stream(run.id, 'capabilities') : [],
    (run.gates ?? []).some((g: any) => g.signature === undefined) ? stream(run.id, 'gate') : [],
    (run.gates ?? []).some((g: any) => g.negative_control === undefined) ? stream(run.id, 'negctl') : [],
    need('alerts') ? stream(run.id, 'alerts') : [],
    need('findings') ? stream(run.id, 'kb') : [],
    r.report?.interventions ? [] : stream(run.id, 'control'),
  ]);

  // the plan phase's result
  let plan: RunExtras['plan'] = null;
  if (r.plan) {
    // the chosen layout's name, pools and engine live on its candidate and in `deployment`
    const chosen = (r.plan.candidates ?? []).find((c: any) => c.id === r.plan.chosen) ?? {};
    const dep = r.plan.deployment ?? {};
    const result: PlanResult = { ...r.plan, label: r.plan.label ?? chosen.label ?? dep.label, gpus: r.plan.gpus ?? chosen.gpus ?? dep.gpus,
      pools: r.plan.pools ?? chosen.pools ?? dep.pools, engine: r.plan.engine ?? chosen.engine ?? dep.engine ?? null };
    const done = (run.phases ?? []).find((x) => x.name === 'plan');
    plan = { result, summary: r.plan.summary ?? done?.summary ?? null, t: done?.ended ?? null };
  }
  else {
    const done = phases.filter((x) => x.rec.phase === 'plan' && x.kind === 'phase_done').pop();
    if (done) plan = { result: (done.rec.result ?? {}) as PlanResult, summary: (done.rec.summary as string) ?? null, t: done.t };
  }

  // capabilities on and off
  let capabilities: RunExtras['capabilities'] = null;
  if (r.capabilities) {
    capabilities = { enabled: r.capabilities.enabled ?? [], skipped: r.capabilities.skipped ?? [], features: r.capabilities.features ?? null, engineConfig: r.capabilities.engine_config ?? null };
  } else if (caps.length) {
    const on = new Map<string, Capability>();
    const off = new Map<string, Capability>();
    let planRec: Record<string, any> | null = null;
    for (const x of caps) {
      const c = x.rec as any;
      // the claim is the summary after "on: <capability> (<origin>): "
      if (x.kind === 'capability_enabled') { on.set(c.capability, { ...c, claim: c.claim ?? (String(c.summary ?? '').split('): ').slice(1).join('): ') || null) }); off.delete(c.capability); }
      else if (x.kind === 'capability_skipped') { off.set(c.capability, c); on.delete(c.capability); }
      else if (x.kind === 'capability_plan') planRec = c;
    }
    capabilities = { enabled: [...on.values()], skipped: [...off.values()], features: planRec?.features ?? null, engineConfig: planRec?.engine_config ?? null };
  }

  // signed verdicts: lane P's verification when present; else "signed" from the record's own signature field
  const signatures = new Map<string, SignatureState>();
  for (const g of run.gates ?? []) {
    const s = (g as any).signature;
    if (s) signatures.set(g.request, { ok: s.ok ?? null, scheme: s.scheme });
  }
  for (const x of gate) {
    if (x.kind !== 'gate_verdict' || signatures.has(String(x.rec.request))) continue;
    if (x.rec.mac) signatures.set(String(x.rec.request), { ok: null, scheme: 'hmac-sha256' });
  }

  // negative controls, keyed by the gate they belong to (n-<x> belongs to g-<x>)
  const negmap = new Map<string, NegativeControl>();
  for (const g of run.gates ?? []) {
    const n = (g as any).negative_control;
    if (n) negmap.set(g.request, { request: n.request, passed: n.passed ?? (n.verdict === 'passed' ? true : n.verdict === 'failed' ? false : null), test: n.test, why: n.why, summary: n.summary,
      signature: n.signature ? { ok: n.signature.ok ?? null, scheme: n.signature.scheme } : null });
  }
  // a gate's negative control ran on the same commit by the same agent (a retried gate keeps the earlier control)
  const verdicts = negctl.filter((x) => x.kind === 'negctl_verdict');
  for (const g of run.gates ?? []) {
    if (negmap.has(g.request)) continue;
    const mine = verdicts.filter((x) => (g.commit && x.rec.commit === g.commit)) ;
    const byAgent = verdicts.filter((x) => g.agent && x.rec.agent === g.agent);
    const x = (mine.length ? mine : byAgent).pop();
    if (!x) continue;
    negmap.set(g.request, { request: String(x.rec.request), passed: typeof x.rec.passed === 'boolean' ? x.rec.passed : null, test: x.rec.test as string,
      why: (x.rec.why as string) ?? null, summary: (x.rec.summary as string) ?? null, signature: x.rec.mac ? { ok: null, scheme: 'hmac-sha256' } : null });
  }

  const alertList: Alert[] = r.alerts ?? alerts.filter((x) => x.kind === 'spend_alert').map((x) => ({ ...(x.rec as any), t: x.t }));
  const findings = r.findings ?? kb.filter((x) => x.kind === 'finding').map((x) => (x.rec as any).finding).filter(Boolean);
  const interventions: string[] = r.report?.interventions
    ? (r.report.interventions as string[]).map((x) => x.replace(/^\s*\d+:\s*/, '')).filter((x) => !/^None\b/.test(x))
    : interventionsFrom(control.map((x) => ({ ...(x.rec as any), t: x.t })));
  return { plan, capabilities, signatures, negctl: negmap, alerts: alertList, findings, interventions, pair: await pairInfo(run.model, run.hardware?.gpu) };
}

/** The report's "Operator interventions", the orchestrator's rule (arc/orchestrator.py interventions): each recorded
 *  account, then any operator control record after launch that no account cites. */
const OPERATOR_KINDS = ['priority_set', 'stop_requested', 'resume_requested'];
export function interventionsFrom(ctl: Record<string, any>[]): string[] {
  const told = ctl.filter((r) => r.kind === 'operator_intervention');
  const cited = new Set(told.flatMap((r) => (Array.isArray(r.records) ? r.records : [])));
  const out = told.map((r) => `${r.summary}${r.by ? ` (by ${r.by})` : ''}`);
  ctl.forEach((r, i) => {
    if (OPERATOR_KINDS.includes(r.kind) && !r.default && !cited.has(i)) out.push(`${String(r.kind).replace(/_/g, ' ')}: ${r.summary ?? ''} (no account recorded)`);
  });
  return out;
}

export function scopeLabel(scope: string): string {
  if (scope === 'run:budget') return 'GPU budget';
  if (scope === 'run:api') return 'Model API budget';
  const m = scope.match(/^agent:(.+):(api|jobs)$/);
  if (m) return m[2] === 'api' ? `Agent ${m[1]}’s API cap` : `Agent ${m[1]}’s GPU job cap`;
  return scope;
}

const CAP_NAMES: Record<string, string> = {
  'cache.prefix': 'Prefix cache',
  'cache.host_prefix_tier': 'Host-memory prefix tier',
  'decode.cuda_graphs': 'CUDA graphs for decode',
  'scheduler.chunked_prefill': 'Chunked prefill',
  'scheduler.overlap': 'Overlap scheduling',
  'scheduler.global_prefill_cap': 'Global prefill cap',
  'scheduler.swa_replay_compact': 'Compact sliding-window replay',
  'attention.decode.k1_native': 'Native sparse decode attention (K1)',
  'attention.prefill.vllm_sparse_mla': 'vLLM sparse MLA prefill',
  'indexer.vllm_fp8': 'vLLM FP8 indexer',
  'moe.vllm_h200': 'vLLM MoE kernels for H200',
};

export function capabilityName(c: string): string {
  if (CAP_NAMES[c]) return CAP_NAMES[c];
  const last = c.split('.').pop() ?? c;
  return last.replace(/_/g, ' ').replace(/^\w/, (x) => x.toUpperCase());
}

/** "## Limits of this run" from the report markdown, as bullets (until lane P returns report.limits). */
export function limitsFromMarkdown(md: string | null | undefined): string[] {
  if (!md) return [];
  const i = md.indexOf('## Limits of this run');
  if (i < 0) return [];
  const body = md.slice(i).split('\n').slice(1);
  const out: string[] = [];
  for (const ln of body) {
    if (/^##\s/.test(ln)) break;
    const m = ln.match(/^\s*[-*]\s+(.*)$/);
    if (m) out.push(m[1].replace(/`([^`]+)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1'));
    else if (out.length && ln.trim() && /^\s{2,}/.test(ln)) out[out.length - 1] += ` ${ln.trim()}`;
  }
  return out;
}
