// Typed access to the two local APIs (see vite.config.ts):
//   /api/v1   lane P's launcher API (docs/api.md): launcher runs, preview, launch, stop, resume
//   /api/app  arc/app_api.py: runs the launcher doesn't own (the lead's run), ledger records, live status

import { RESUME_OFF_NOTE, resumeOff } from './flags';

export interface Point {
  conc: number;
  p90_intvty: number | null;
  tput_per_gpu: number | null;
  p90_ttft: number | null;
  engine?: string | null;
  mode?: string | null;
  duration_s?: number | null;
  requests?: number | null;
  errors?: number | null;
  valid?: boolean;
  output_tput_per_gpu?: number | null;  // written tokens only; tput_per_gpu counts the prompts too
  invalid_reason?: string | null;  // why the test harness calls it not valid
  note?: string | null;            // the harness's own note on the point
  round?: number | null;
  tag?: string | null;
  t?: number | null;
  sample?: boolean;
  source?: string;
  settings?: string | null;
  commit?: string | null;
  run_id?: string | null;   // the run that measured it: our run tag, or the InferenceX row (infx:<id>)
  app_id?: string | null;
  date?: string | null;
  mode_detail?: string | null;
  correction?: { why: string; t: number | null } | null;  // a later record changed this point's mode: why, and when
}

export interface Phase {
  name: string;
  title: string;
  state: 'pending' | 'running' | 'waiting' | 'done' | 'failed' | 'refused';
  started: number | null;
  ended: number | null;
  summary: string | null;
  derived?: boolean;
  cause?: string | null;  // a failed phase's error line, read from its job log by the launcher
}

export interface Spend {
  budget_usd: number;
  total_usd: number | null;
  billed_usd?: number | null;
  estimated_usd?: number | null;
  billed_through?: number | null;
  rule?: string | null;
  left_out?: { usd: number; apps: number; largest: [string, number][] } | null;  // apps the number does not cover
  all_usd?: number | null;
  has_lane_apps?: boolean;  // whether the bill we hold has the lane- apps yet
  simulated?: boolean;
  by_app?: Record<string, number>;
  series?: { t: number; usd: number }[];
  billing_age_s?: number | null;
  billing_error?: string | null;
}

export interface Workload {
  kind: 'agentx' | 'fixed' | 'trace';
  mode?: string | null;
  conc: number[];
  duration_s?: number | null;
  isl?: number | null;
  osl?: number | null;
  trace_name?: string | null;
}

export interface Pareto {
  reference: { engine: string; points: Point[] };
  ours: { latest: Point[]; first: Point[]; history: Point[] };
  candidates?: Point[];
  comparison?: unknown[];
  goal?: { kind: 'pareto' | 'target'; factor?: number; target?: TargetPoint | null };
}

export interface TargetPoint {
  conc?: number | null;
  p90_intvty?: number | null;
  tput_per_gpu?: number | null;
  p90_ttft?: number | null;
}

export interface Stop {
  verdict: string;
  reason: string;
  open_gaps?: AccountingRow[] | number;
  open_levers?: number;
  round?: number;
}

export interface AccountingRow {
  regime: string;
  phase: string;
  measured_ms: number;
  floor_ms: number;
  gap_ms: number;
  gap_pct: number | null;
  at_floor: boolean;
  lane: string | null;
  basis?: string;
  total?: boolean;
}

export interface RunSummary {
  id: string;
  activity?: string | null;       // the GPU jobs running now, by name
  ideas_updated?: number | null;  // when the list of ideas was last changed
  source?: 'app_api';
  model: string;
  hardware: { gpu: string; count: number };
  budget_usd: number;
  timeline_h: number | null;
  dry_run: boolean;
  workload: Workload;
  reference: string;
  created: number;
  updated?: number | null;
  status: string;
  phase: string;
  phases: Phase[];
  spend: Spend;
  gpus?: { active: number; gpu_hours: number; waiting: null | { in_use: number; cap: number; free: number; want: number } };
  agents?: { running: number; done: number; api_usd: number } | null;
  pid_alive?: boolean;
  headline?: string | null;
  round?: number | null;
  stop?: Stop | null;
  links?: Record<string, string>;
  pareto?: Pareto;
  extras?: Extras;
  error?: string;
}

export interface Lever {
  lever: string;
  lane: string;
  phase?: string | null;
  regime?: string | null;
  est_gain_pct?: number | null;
  source?: string | null;
  status: string;
  evidence?: string | null;
  owner?: string | null;
  branch?: string | null;
  commit?: string | null;
  gates?: string[];
  history?: { t: number; status: string; evidence?: string | null }[];
}

export interface KernelTask {
  id: string;
  task?: string | null;
  op?: string | null;
  status?: string | null;
  agent?: string | null;
  ref_us?: number | null;
  floor_us?: number | null;
  best_us?: number | null;
  speedup?: number | null;
  speedups?: Record<string, number> | null;
  gate?: Record<string, string> | null;
  shapes?: { shape: string; ref_us: number | null; best_us: number | null; floor_us: number | null }[];
  accumulation?: string | null;
  note?: string | null;
  t?: number | null;
  sample?: boolean;
}

export interface Gate {
  request: string;
  agent?: string | null;
  lane?: string | null;
  lever: string;
  branch?: string | null;
  commit?: string | null;
  state: string;
  verdict: string | null;
  reason: string | null;
  requested?: number | null;
  judged?: number | null;
  fidelity?: { kl_k3_mean?: number | null; kl_k3_p99?: number | null; top1_agree?: number | null; mean_abs_dlogprob?: number | null; pass?: boolean; tokens?: number | null; method?: string | null } | null;
  accuracy?: { eval?: string; n?: number; acc?: number | null; stderr?: number | null; pass?: boolean } | null;
  perf?: { metric?: string; delta_pct?: number | null; ttft_gain_pct?: number | null; phase?: string | null; phase_gain_pct?: number | null; ttft_regression?: boolean } | null;
  steps?: { kind: string; t: number | null; ok: boolean }[];
  steps_planned?: string[];
}

export interface Extras {
  operator?: string;
  published?: Record<string, { engine: string; date?: string | null; image?: string | null; tp?: number | null; mode: string; points: Point[] }>;
  published_source?: string;
  targets?: { id: string; kind: string; text: string; factor?: number; of?: string; conc?: number; x?: number }[];
  correctness?: FlagCorrectness;
}

export interface FlagCorrectness {
  accuracy: { eval: string; label: string; metric: string; n: number | null; acc: number | null; stderr: number | null; reference_acc: number | null; floor: number | null; floor_source?: string; t: number | null; commit?: string | null }[];
  fidelity: { metric: string; label: string; unit: 'pct' | 'num' | 'sci'; better: 'lower' | 'higher'; ours: number | null; band: number | null; band_label: string | null; n: number | null; detail: string }[];
  fidelity_note?: string;
  fidelity_t?: number | null;
  reference_floor: null | { label: string; t: number | null; prompt_kl_mean: number | null; decode_kl_mean: number | null; top1_agreement: number | null; identical?: string | null; config?: string | null };
  tests: { t: number | null; name: string; selector: string; passed: boolean; checks: number; commit?: string | null; files?: string | null }[];
}

export interface RunDetail extends RunSummary {
  spec: Record<string, any>;
  feasibility?: Feasibility | null;
  reference_info?: unknown;
  engine?: { runner?: string | null; ready_s?: number | null; fidelity?: Gate['fidelity']; accuracy?: Gate['accuracy'] } | null;
  pareto: Pareto;
  accounting?: { rows: AccountingRow[]; summary?: string | null; round?: number | null };
  loop?: { rounds: unknown[]; stop: Stop | null; stop_rule: string | null };
  levers: Lever[];
  kernels: KernelTask[];
  gates: Gate[];
  agents_api_usd?: number;
  api?: ApiSpend;
  alerts?: SpendAlert[];
  ledger?: { ok: boolean | null; streams: Record<string, { ok: boolean; records: number }> };
  extras?: Extras;
  // v1 returns `reference` as an object in detail; summaries carry the engine name. Normalized in model.ts.
  [k: string]: unknown;
}

/** The agents' model-API spend against the run's caps (metered by the proxy). */
export interface ApiSpend {
  spent_usd: number;
  cap_usd: number;
  cap_derived: boolean;
  agent_cap_usd: number;
  job_cap_usd?: number;
}

/** An owner alert: a cap at 80% ("approaching") or reached (or a request refused at it). */
export interface SpendAlert {
  t: number | null;
  level: 'approaching' | 'reached';
  scope: string;
  spent_usd: number;
  cap_usd: number;
  summary: string;
}

export interface Feasibility {
  fits: boolean;
  verdict: string;
  model?: string;
  model_type?: string;
  weights_gb?: number;
  host_gb?: number;
  per_gpu_weights_gb?: number;
  overhead_gb?: number;
  gpu_mem_gb?: number;
  kv_gb_per_gpu?: number;
  kv_bytes_per_token?: number;
  kv_method?: string;
  kv_approximate?: boolean;
  max_context?: number | null;
  workload_context?: number;
  max_tokens_kv?: number;
  seqs_at_context?: number;
  usd_per_h?: number;
  budget_hours?: number;
  notes?: string[];
  gated?: boolean | null;
  error?: string | null;
  revision?: string | null;
  active_params_note?: string | null;
}

export interface Preview {
  spec: Record<string, unknown>;
  feasibility: Feasibility;
  would_refuse: boolean;
  queue?: { queues: boolean; reasons: string[]; operator_queue_limit: number | null } | null;
  usd_per_h: number;
  budget_hours: number;
  evals?: unknown;  // the size of each accuracy check (accuracy.ts)
}

export interface HardwareGpu {
  type: string;
  mem_gb: number;
  hbm_tbs: number;
  usd_per_h: number;
  cc: string;
  // Proposed additions (docs/app_api_requests.md); the app falls back to known values until /v1/hardware has them.
  domain?: string;          // the scale-up domain: "NVLink node", "NVL72 rack", "PCIe server", "Infinity Fabric node"
  domain_size?: number;     // GPUs in one domain: 8 for an HGX node, 72 for an NVL72 rack
  max_gpus?: number;        // the most the planner and a run may use (several domains over the scale-out network)
  fp8_tflops?: number;
  link_gbs?: number;        // scale-up bandwidth per GPU, one direction
  launchable?: boolean;     // false: the planner can analyze it, but runs can't start on it yet
  sample?: boolean;         // mock catalog entry
}

export interface Hardware {
  cap?: number;
  operator_queue_limit?: number;
  in_use: number;
  price_source: string;
  gpus: HardwareGpu[];
}

// ---- deployment plan: the proposed POST /v1/plan contract (docs/app_api_requests.md) ------------------------------------
export interface PlanRequest {
  model: string;
  revision?: string | null;
  hardware: { gpu: string; count: number | null };   // count null: the planner chooses, up to the domain size
  workload: Record<string, unknown>;
  slo: { p90_intvty: number | null; p90_ttft: number | null };
}

export interface PlanPool {
  role: 'prefill' | 'decode' | 'serve' | 'attention' | 'ffn';
  gpus: number;
  tp: number;
  pp: number;
  ep: number;
  dp_attention: number;  // degree of data-parallel attention; 1 = off
  cp: number;
  engines?: number;          // engine copies in the pool
  gpus_per_engine?: number;
}

export interface PlanPoint {
  conc: number;
  p90_intvty: number;
  tput_per_gpu: number;
  p90_ttft: number;
  usd_per_mtok: number;  // dollars per million output tokens at list price
  healthy?: boolean;     // false: the predicted point is past a cliff (KV overflow, unbounded queue)
  note?: string;
}

export interface PlanCandidate {
  id: string;
  engine?: string;        // whose measured efficiency the prediction uses: vllm, sglang, dynamo-sglang, ...
  label: string;          // short name, e.g. "Prefill/decode split, 1:3"
  gpus: number;
  pd_ratio: [number, number] | null;   // prefill GPUs : decode GPUs, when disaggregated
  af_ratio: [number, number] | null;   // attention GPUs : FFN GPUs, when disaggregated
  pools: PlanPool[];
  kv: { tiers: { tier: 'hbm' | 'host' | 'ssd'; gb: number; tokens: number | null }[]; sessions_at_context: number | null };
  memory_per_gpu: { weights_gb: number; kv_gb: number; working_gb: number; total_gb: number };
  curve: PlanPoint[];
  at_slo: PlanPoint | null;
  meets_slo: boolean;
  binding: { phase: 'prefill' | 'decode' | 'communication'; resource: string; share: number; detail: string }[];
  why: string;
  tradeoffs: string[];
  extrapolated?: string | null;  // why this prediction lies outside the calibration data (lane P's planner), or null
}

export interface PlanCalibrationRow {
  label: string;
  conc: number;
  measured: { p90_intvty: number; tput_per_gpu: number };
  predicted: { p90_intvty: number; tput_per_gpu: number };
  err_tput_pct: number;
  err_intvty_pct: number;
  err_ttft_pct?: number | null;
  healthy?: boolean;      // false: the published run collapsed; listed, not counted in the mean errors
  source?: string;
  sample?: boolean;
}

export interface Plan {
  plan_version: string;
  mock?: boolean;
  model: { id: string; family: string | null; weights_gb: number | null; moe: { experts: number; per_token: number } | null; kv_bytes_per_token: number | null };
  hardware: { gpu: string; domain: string; domain_size: number; mem_gb: number; hbm_tbs: number; usd_per_h: number; max_gpus?: number };
  workload: { label: string; isl: number; osl: number };
  slo: { p90_intvty: number | null; p90_ttft: number | null };
  candidates: PlanCandidate[];
  picks: { latency: string; throughput: string; cost: string; slo: string | null };
  pick_points?: Partial<Record<'latency' | 'throughput' | 'cost' | 'slo', { conc: number; intvty_p90: number; tput_per_gpu: number; ttft_p90_s: number; usd_per_mtok_out: number }>>;
  searched?: number;
  notes?: string[];
  knowledge?: { id: string; claim: string; kind?: string; confidence?: string; date?: string; measured_by?: string; source?: string }[];
  calibration: { source: string; rows: PlanCalibrationRow[]; mape_tput_pct: number | null; mape_intvty_pct: number | null; mape_ttft_pct?: number | null;
    median_tput_pct?: number | null; median_intvty_pct?: number | null; points?: number; collapsed?: number; note?: string | null } | null;
  assumptions: string[];
}

export interface LedgerRecord {
  id: string;
  stream: string;
  index: number;
  t: number | null;
  kind: string | null;
  summary: string;
  sha: string;
  prev: string;
  ok: boolean;
  rec: Record<string, unknown>;
}

export interface LedgerPage {
  id: string;
  ok: boolean | null;
  streams: { name: string; ok: boolean; records: number; head: string | null }[];
  total: number;
  offset: number;
  records: LedgerRecord[];
}

export interface LiveStatus {
  board: { url: string; up: boolean };
  collector: { url: string; up: boolean };
  view: string;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { ...init, headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) } });
  } catch (e) {
    throw new ApiError(0, 'The service could not be reached.', String(e));
  }
  const text = await res.text();
  let body: any = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!res.ok) {
    const msg = typeof body?.detail === 'string' ? body.detail : res.status >= 500 || res.status === 0 ? 'The service could not be reached.' : `Request failed (${res.status}).`;
    throw new ApiError(res.status, msg, body?.detail ?? text);
  }
  if (body === null) throw new ApiError(res.status, 'The service returned an unreadable response.', text.slice(0, 200));
  return body as T;
}

export const api = {
  launcherRuns: () => req<{ runs: RunSummary[]; cap: number; in_use: number; now: number }>('/api/v1/runs'),
  appRuns: () => req<{ runs: RunSummary[]; now: number }>('/api/app/runs'),
  launcherRun: (id: string) => req<RunDetail>(`/api/v1/runs/${encodeURIComponent(id)}`),
  appRun: (id: string) => req<RunDetail>(`/api/app/runs/${encodeURIComponent(id)}`),
  models: () => req<{ models: { slug: string; model: string; run: string }[] }>('/api/app/models'),
  modelResults: (slug: string) => req<import('./pages/model-results').ModelResults>(`/api/app/models/${encodeURIComponent(slug)}/results`),
  hardware: () => req<Hardware>('/api/v1/hardware'),
  preview: (spec: unknown, signal?: AbortSignal) => req<Preview>('/api/v1/preview', { method: 'POST', body: JSON.stringify(spec), signal }),
  create: (spec: unknown) => req<{ id: string; status: string }>('/api/v1/runs', { method: 'POST', body: JSON.stringify(spec) }),
  stop: (id: string) => req<{ ok: boolean }>(`/api/v1/runs/${encodeURIComponent(id)}/stop`, { method: 'POST', body: '{}' }),
  resume: async (id: string) => {
    if (resumeOff(await api.launcherRun(id))) throw new Error(RESUME_OFF_NOTE);  // checked again here, whatever the page shows
    return req<{ ok: boolean }>(`/api/v1/runs/${encodeURIComponent(id)}/resume`, { method: 'POST', body: '{}' });
  },
  report: (id: string) => req<{ markdown: string | null; final: boolean }>(`/api/v1/runs/${encodeURIComponent(id)}/report`),
  ledger: (id: string, params: { stream?: string; q?: string; offset?: number; limit?: number } = {}) => {
    const u = new URLSearchParams();
    if (params.stream) u.append('stream', params.stream);
    if (params.q) u.set('q', params.q);
    u.set('offset', String(params.offset ?? 0));
    u.set('limit', String(params.limit ?? 50));
    return req<LedgerPage>(`/api/app/runs/${encodeURIComponent(id)}/ledger?${u}`);
  },
  live: () => req<LiveStatus>('/api/app/live'),
  liveRun: (id: string) => req<import('./pages/run-live2').LiveRun>(`/api/app/runs/${encodeURIComponent(id)}/live`),
  turning: (id: string) => req<import('./charts/turning').TurnData>(`/api/app/runs/${encodeURIComponent(id)}/inflections`),
  plan: (body: PlanRequest, signal?: AbortSignal) => req<Plan>('/api/v1/plan', { method: 'POST', body: JSON.stringify(body), signal }),
};

let planProbe: Promise<boolean> | null = null;
/** Whether the launcher serves POST /v1/plan yet, read once from its OpenAPI schema (no probing 404s). */
export function hasPlanEndpoint(): Promise<boolean> {
  planProbe ??= fetch('/api/openapi.json').then((r) => (r.ok ? r.json() : { paths: {} })).then((j) => '/v1/plan' in (j.paths ?? {})).catch(() => false);
  return planProbe;
}

/** Every run, from both sources. A source that fails is reported, and the other still shows. */
export async function allRuns(): Promise<{ runs: RunSummary[]; failed: string[]; cap: number | null; inUse: number | null }> {
  const [a, b] = await Promise.allSettled([api.launcherRuns(), api.appRuns()]);
  const runs: RunSummary[] = [];
  const failed: string[] = [];
  let cap: number | null = null;
  let inUse: number | null = null;
  if (a.status === 'fulfilled') {
    runs.push(...a.value.runs);
    cap = a.value.cap;
    inUse = a.value.in_use;
  } else failed.push('launcher');
  if (b.status === 'fulfilled') runs.push(...b.value.runs.filter((r) => !runs.some((x) => x.id === r.id)));
  else failed.push('app');
  if (failed.length === 2) throw a.status === 'rejected' ? a.reason : new ApiError(0, 'No run source could be reached.');
  // a folder with no creation time was never launched (a lane's qualification record): it is evidence, not a run
  return { runs: runs.filter((r) => r.created), failed, cap, inUse };
}

const appIds = new Set<string>(['dsv41-h200', 'inkling-2-mini-h200x1-1203']);

/** One run in full: the launcher owns most runs; the app API serves the rest. */
export async function runDetail(id: string): Promise<RunDetail> {
  if (appIds.has(id)) return api.appRun(id);
  try {
    return await api.launcherRun(id);
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) {
      const d = await api.appRun(id);
      appIds.add(id);
      return d;
    }
    throw e;
  }
}
