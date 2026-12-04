// New run: model, hardware, workload, then the deployment plan, then goal, budget, review, launch.
// The fit check runs live beside every step; the plan step takes the full width.
import { MEMORY } from '../palette';
import { api, ApiError, hasPlanEndpoint, type Feasibility, type Hardware, type HardwareGpu, type Plan, type PlanCandidate, type Preview } from '../api';
import { mockPlan, withDomains } from '../mock/plan';
import { planStep, poolText } from './plan-step';
import { accuracyWords, gsm8kSize } from '../accuracy';
import { h } from '../dom';
import { hours, int, isNum, num, usd } from '../format';
import { icon } from '../icons';
import { STANDARD, minGpus, refusalShort } from '../model';
import { METRICS, benchmarkName, validateTargets } from '../targets';
import { navigate } from '../router';
import { badge, banner, button, card, disclosure, field, link, loadingBlock, segmented, statusIcon, switchInput, tag, tip } from '../ui';
import { pairNotice } from './notice';

const STEPS = [
  { id: 'model', label: 'Model' },
  { id: 'hardware', label: 'Hardware' },
  { id: 'workload', label: 'Workload' },
  { id: 'plan', label: 'Plan' },
  { id: 'goal', label: 'Goal' },
  { id: 'budget', label: 'Budget' },
  { id: 'review', label: 'Review' },
] as const;
type Step = (typeof STEPS)[number]['id'];

const HF_ID = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
const SUGGESTED = ['openai/gpt-oss-20b', 'Qwen/Qwen3-8B', 'deepseek-ai/DeepSeek-V4.1-Flash'];
const LOADS = [1, 2, 4, 8, 16, 32, 64, 128];
const LANES: { key: string; label: string; about: string }[] = [
  { key: 'kernels', label: 'Kernel rewrites', about: 'Rewrite hot kernels with the agent harness, each gated against the current kernel.' },
  { key: 'step', label: 'Fusion and step structure', about: 'Fuse kernels, overlap launches, capture whole steps in graphs.' },
  { key: 'sched', label: 'Scheduling', about: 'Batching, prefill and decode interleaving, KV cache tiers, admission.' },
  { key: 'runtime', label: 'Runtime', about: 'Rewrite the host path when it shows up in the profile.' },
  { key: 'specdec', label: 'Speculative decoding', about: 'Tune drafting under real acceptance on your workload.' },
  { key: 'arith', label: 'Arithmetic', about: 'Fold scales, remove redundant conversions, cheaper math inside the fidelity gate.' },
];

interface Draft {
  model: string;
  gpu: string;
  count: number | null;  // null: the plan chooses
  sloIntvty: number | null;
  sloTtft: number | null;
  plan: PlanCandidate | null;
  kind: 'agentx' | 'fixed' | 'trace';
  mode: 'official';      // the standard measurement; the form offers no other
  conc: number[];
  isl: number;
  osl: number;
  traceName: string | null;
  traceText: string | null;
  goalKind: 'pareto' | 'target';
  factor: number;
  tConc: number;
  tIntvty: number | null;
  tTput: number | null;
  tTtft: number | null;
  budget: number;
  timeline: number;
  lanes: Record<string, boolean>;
  agents: 'auto' | 'mock' | 'claude';
  maxConcurrent: number;
  maxAgentUsd: number;
  maxApiUsd: number | null; // null: the server derives it from the budget and the agents (RunSpec.api_cap)
  threshold: number;
  accEval: 'gsm8k' | 'none';
  accN: number | null;   // null: the launcher picks the size
  accSmall: boolean;     // the owner accepts a size the launcher calls too small
  accTol: number;
  dry: boolean;
  note: string;
  targetsText: string;   // published targets, pasted as JSON (src/targets.ts); checked field by field
}

export function newRunPage(root: HTMLElement, _p: unknown, query: URLSearchParams): () => void {
  const d: Draft = {
    model: query.get('model') ?? '', gpu: query.get('gpu') ?? 'H200', count: Number(query.get('count')) || null,
    sloIntvty: 50, sloTtft: 2, plan: null,
    kind: 'agentx', mode: 'official', conc: [8], isl: 8000, osl: 1000, traceName: null, traceText: null,
    goalKind: 'pareto', factor: 2, tConc: 1, tIntvty: null, tTput: null, tTtft: null,
    budget: 100, timeline: 24, lanes: Object.fromEntries(LANES.map((l) => [l.key, true])), agents: 'auto',
    maxConcurrent: 3, maxAgentUsd: 25, maxApiUsd: null, threshold: 1e-5, accEval: 'gsm8k', accN: null, accSmall: false, accTol: 0.005, dry: false, note: '', targetsText: '',
  };
  let step: Step = d.model ? 'hardware' : 'model';
  let hw: Hardware | null = null;
  let preview: Preview | null = null;
  let previewErr: string | null = null;
  let checking = false;
  let launching = false;
  let launchErr: string | null = null;
  let touched = false;
  let alive = true;
  let ctrl: AbortController | null = null;
  let debounce = 0;
  const mockMode = query.get('mock') === 'plan';
  const ps: { key: string; plan: Plan | null; loading: boolean; error: string | null; selected: string | null; note?: string | null; noFit?: boolean } = { key: '', plan: null, loading: false, error: null, selected: null };
  let planCtrl: AbortController | null = null;
  const gpuNow = (): HardwareGpu => hw?.gpus.find((g) => g.type === d.gpu) ?? { type: d.gpu, mem_gb: 80, hbm_tbs: 3.35, usd_per_h: 0, cc: '', domain: 'node', domain_size: 8 };
  /** The most GPUs the operator runs at a time (null: not known, or this GPU can only be planned for). */
  const operatorCap = (): number | null => (gpuNow().launchable === false ? null : hw?.operator_queue_limit ?? null);
  /** Why this run could never start: more GPUs than the operator runs at a time. A dry run uses none. */
  const overCap = (): string | null => {
    const cap = operatorCap(), n = d.plan?.gpus ?? d.count ?? 1;
    return cap === null || d.dry || n <= cap ? null : `It needs ${n} GPUs, and the operator runs at most ${cap} at a time. Choose ${cap} or fewer.`;
  };
  const maxGpus = () => gpuNow().max_gpus ?? gpuNow().domain_size ?? 8;
  const sloText = () => [d.sloIntvty ? `at least ${num(d.sloIntvty)} tok/s/user` : '', d.sloTtft ? `TTFT within ${num(d.sloTtft)} s` : ''].filter(Boolean).join(', ') || 'No service level set';

  const page = h('div', { class: 'page new-run' });
  const stepperEl = h('ol', { class: 'wizard-steps', 'aria-label': 'Steps' });
  const bodyEl = h('div', { class: 'wizard-body' });
  const footEl = h('div', { class: 'wizard-foot' });
  const fitEl = h('div');
  const sumEl = h('div');
  page.append(
    h('div', { class: 'crumbs' }, link('/runs', 'Runs'), h('span', { class: 'faint' }, '/'), h('span', null, 'New run')),
    h('div', { class: 'page-head' }, h('div', null, h('h1', { class: 'page-title' }, 'New run'),
      h('div', { class: 'page-sub' }, 'Bring a model, pick your GPUs and a budget. The stack builds and tunes the engine, gates every change, and reports against the best open engines.'))),
    h('div', { class: 'grid main-side wizard', id: 'wizard' },
      h('section', { class: 'card wizard-card' }, stepperEl, bodyEl, footEl),
      h('aside', { class: 'stack gap-3 wizard-side' }, fitEl, sumEl)));
  root.append(page);

  const spec = () => {
    const workload: Record<string, unknown> = { kind: d.kind, mode: d.mode, conc: [...d.conc].sort((a, b) => a - b) };
    if (d.kind === 'fixed') Object.assign(workload, { isl: d.isl, osl: d.osl });
    if (d.kind === 'trace') Object.assign(workload, { trace_name: d.traceName, trace_jsonl: d.traceText });
    const goal = d.goalKind === 'pareto' ? { kind: 'pareto', factor: d.factor, target: null }
      : { kind: 'target', factor: d.factor, target: { conc: d.tConc, p90_intvty: d.tIntvty, tput_per_gpu: d.tTput, p90_ttft: d.tTtft } };
    const count = d.plan?.gpus ?? d.count ?? 1;
    return {
      model: d.model.trim(), hardware: { gpu: d.gpu, count }, budget_usd: d.budget, timeline_h: d.timeline, workload, goal, reference: 'vllm',
      slo: { p90_intvty: d.sloIntvty, p90_ttft: d.sloTtft },
      deployment: d.plan ? { candidate: d.plan.id, label: d.plan.label, gpus: d.plan.gpus, pd_ratio: d.plan.pd_ratio, af_ratio: d.plan.af_ratio, pools: d.plan.pools,
        plan_version: ps.plan?.plan_version ?? null, sample: !!ps.plan?.mock } : null,
      fidelity: { metric: 'kl_k3', threshold: d.threshold, accuracy_eval: d.accEval, accuracy_tol: d.accTol,
        ...(d.accN ? { accuracy_n: d.accN, ...(d.accSmall ? { accuracy_accept_small: true } : {}) } : {}) },
      lanes: { ...d.lanes, max_agent_usd: d.maxAgentUsd, max_api_usd: d.maxApiUsd, max_concurrent: d.maxConcurrent, agents: d.agents },
      dry_run: d.dry, note: d.note.trim() || null,
      ...(validateTargets(d.targetsText, benchmarkName({ kind: d.kind, mode: d.mode })).targets.length ? { targets: validateTargets(d.targetsText, benchmarkName({ kind: d.kind, mode: d.mode })).targets } : {}),
    };
  };

  const modelOk = () => HF_ID.test(d.model.trim());
  const stepIssue = (s: Step): string | null => {
    if (s === 'model') return !d.model.trim() ? 'Enter a model to continue.' : !modelOk() ? 'Use the Hugging Face form org/name, for example openai/gpt-oss-20b.' : null;
    if (s === 'workload') {
      if (!d.conc.length) return 'Choose at least one load.';
      if (d.kind === 'fixed' && !(d.isl > 0 && d.osl > 0)) return 'Enter input and output lengths.';
      if (d.kind === 'trace' && !d.traceText) return 'Upload a trace file.';
    }
    if (s === 'hardware' && d.count !== null && !(d.count >= 1 && d.count <= maxGpus())) return `Choose between 1 and ${maxGpus()} GPUs.`;
    if (s === 'plan') {
      if (ps.loading) return 'The plan is still being worked out.';
      if (ps.noFit) return ps.note ?? 'No layout fits.';
      if (!ps.selected && d.count === null) return 'Choose a deployment, or set a GPU count on the Hardware step.';
    }
    if (s === 'goal') {
      const tv = validateTargets(d.targetsText, benchmarkName({ kind: d.kind, mode: d.mode }));
      if (tv.errors.length) return `Targets: ${tv.errors[0]}${tv.errors.length > 1 ? ` (and ${tv.errors.length - 1} more)` : ''}`;
      if (d.goalKind === 'pareto' && !(d.factor > 0)) return 'Enter a factor above zero.';
      if (d.goalKind === 'target' && !isNum(d.tIntvty)) return 'Enter the interactivity to reach.';
    }
    if (s === 'budget') {
      if (!(d.budget > 0 && d.budget <= 800)) return 'Budget must be between $1 and $800.';
      if (!(d.timeline > 0 && d.timeline <= 168)) return 'Time limit must be between 1 and 168 hours.';
    }
    return null;
  };

  const runPreview = () => {
    clearTimeout(debounce);
    if (d.kind === 'trace' && !d.traceText) {
      checking = false;
      drawSide();
      return;
    }
    if (!modelOk()) {
      preview = null;
      previewErr = null;
      checking = false;
      drawSide();
      return;
    }
    if (blockedReason()) {
      checking = false;
      drawSide();
      if (step === 'review') draw();
      return;
    }
    checking = true;
    drawSide();
    debounce = window.setTimeout(async () => {
      ctrl?.abort();
      ctrl = new AbortController();
      try {
        const p = await api.preview(spec(), ctrl.signal);
        if (!alive) return;
        preview = p;
        previewErr = null;
      } catch (e) {
        if ((e as Error).name === 'AbortError' || !alive) return;
        const err = e as ApiError;
        preview = null;
        previewErr = err.status === 422 ? friendly(validationText(err.detail)) : 'The fit check is unavailable: the launcher did not answer.';
      }
      checking = false;
      drawSide();
      if (step === 'review') draw();
    }, 450);
  };

  /** Why this spec can't be checked or launched here, if it can't: a plan-only GPU, or more GPUs than the operator allows. */
  const blockedReason = (): string | null => {
    const g = gpuNow();
    if (g.launchable === false) return `Runs can\u2019t start on ${g.type} yet. The plan is still yours to keep.`;
    return null;
  };
  const planKey = () => JSON.stringify([d.model.trim(), d.gpu, d.count, d.kind, d.mode, d.isl, d.osl, d.traceName, d.sloIntvty, d.sloTtft, mockMode]);
  const loadPlan = async () => {
    const key = planKey();
    if (ps.key === key && (ps.plan || ps.loading)) return;
    planCtrl?.abort();
    planCtrl = new AbortController();
    Object.assign(ps, { key, loading: true, error: null, plan: null, note: null, noFit: false });
    if (step === 'plan') draw();
    const w = spec().workload as Record<string, unknown>;
    const body = { model: d.model.trim(), hardware: { gpu: d.gpu, count: d.count }, workload: { ...w, trace_jsonl: undefined }, slo: { p90_intvty: d.sloIntvty, p90_ttft: d.sloTtft } };
    let plan: Plan | null = null;
    let error: string | null = null;
    try {
      if (mockMode || !(await hasPlanEndpoint())) throw new ApiError(404, 'no planner endpoint yet');
      plan = await api.plan(body, planCtrl.signal);
    } catch (e) {
      if ((e as Error).name === 'AbortError') return;
      const err = e as ApiError;
      // the planner endpoint isn't there yet: a clearly marked sample from the app's placeholder model
      if (err.status === 404 || err.status === 405) {
        // the model's own facts (weights, KV bytes, experts) don't depend on the GPU; read them on one launchable GPU
        const feas = preview?.feasibility?.weights_gb ? preview.feasibility
          : await api.preview({ ...spec(), hardware: { gpu: gpuNow().launchable === false ? 'H200' : d.gpu, count: 1 } }).then((x) => x.feasibility).catch(() => null);
        plan = mockPlan(body, feas, gpuNow());
      }
      else error = err.message;
    }
    // the planner may suggest more GPUs than the operator runs: ask again for the most that can run
    const cap = operatorCap();
    let note: string | null = null, noFit = false;
    const gpusOf = (p: Plan, id: string | null | undefined) => p.candidates.find((c) => c.id === id)?.gpus ?? 0;
    if (plan && cap !== null && d.count === null && Object.values(plan.picks).some((id) => gpusOf(plan!, id as string | null) > cap)) {
      const least = Math.min(...plan.candidates.map((c) => c.gpus));
      let under: Plan | null = null;
      for (let n = cap; n >= 1 && !under && !error; n--) {
        const b = { ...body, hardware: { ...body.hardware, count: n } };
        try {
          const q = plan.mock ? mockPlan(b, preview?.feasibility ?? null, gpuNow()) : await api.plan(b, planCtrl.signal);
          if (q.candidates.length) { under = q; note = `The operator runs at most ${cap} GPUs at a time, so this is the largest size that can run: ${n} GPU${n === 1 ? '' : 's'}.`; }
        } catch (e) {
          if ((e as Error).name === 'AbortError') return;
          if (![400, 404, 409, 422].includes((e as ApiError).status)) error = (e as Error).message;  // not an answer about this size
        }
      }
      if (under) plan = under;
      else if (!error) { noFit = true; note = `This model doesn\u2019t fit on ${cap} GPUs, the most the operator runs at a time. The smallest layout the planner lists needs ${least}.`; }
      else plan = null;
    }
    if (!alive || ps.key !== key) return;
    Object.assign(ps, { plan, error, loading: false, note, noFit });
    if (noFit) ps.selected = null;
    else
    if (plan && !plan.candidates.some((c) => c.id === ps.selected)) ps.selected = plan.picks.slo ?? plan.picks.latency ?? plan.candidates[0]?.id ?? null;
    if (step === 'plan') draw();
  };

  const go = (s: Step) => {
    step = s;
    touched = false;
    launchErr = null;
    if (s === 'plan') loadPlan();
    draw();
    (bodyEl.querySelector('input, button, select') as HTMLElement | null)?.focus({ preventScroll: true });
  };

  const next = () => {
    const issue = stepIssue(step);
    if (issue) {
      touched = true;
      draw();
      return;
    }
    if (step === 'plan') {
      d.plan = ps.plan?.candidates.find((x) => x.id === ps.selected) ?? null;
      runPreview();
    }
    const i = STEPS.findIndex((s) => s.id === step);
    if (i < STEPS.length - 1) go(STEPS[i + 1].id);
  };

  const draw = () => {
    const idx = STEPS.findIndex((s) => s.id === step);
    page.querySelector('#wizard')?.classList.toggle('wide', step === 'plan');
    stepperEl.replaceChildren(...STEPS.map((s, i) => {
      const done = i < idx;
      const b = h('button', { type: 'button', class: ['wstep', i === idx ? 'current' : '', done ? 'done' : ''], 'aria-current': i === idx ? 'step' : undefined,
        disabled: i > idx && STEPS.slice(0, i).some((x) => stepIssue(x.id)) ? true : undefined, onclick: () => go(s.id) },
        h('span', { class: 'wstep-num' }, done ? icon('check') : String(i + 1)), h('span', null, s.label));
      return h('li', null, b);
    }));
    bodyEl.replaceChildren(STEP_RENDER[step]());
    const issue = touched ? stepIssue(step) : null;
    footEl.replaceChildren(
      idx > 0 ? button({ label: 'Back', icon: 'arrowLeft', variant: 'ghost', onClick: () => go(STEPS[idx - 1].id) }) : h('span'),
      h('div', { class: 'row gap-2' }, issue ? h('span', { class: 'field-error' }, icon('alertCircle'), issue) : null,
        step === 'review' ? launchButton() : step === 'plan' && ps.plan && ps.selected
          ? button({ label: 'Use this plan', iconRight: 'arrowRight', variant: 'primary', onClick: next, attrs: { 'data-act': 'continue' } })
          : button({ label: 'Continue', iconRight: 'arrowRight', variant: 'primary', onClick: next, attrs: { 'data-act': 'continue' } })));
    drawSide();
  };

  const launchButton = () => {
    const blocked = !!blockedReason() || !!overCap() || !preview || preview.would_refuse;
    const b = button({ label: launching ? 'Launching' : d.dry ? 'Launch dry run' : 'Launch run', icon: launching ? undefined : 'play', variant: 'primary', size: 'lg',
      disabled: launching || blocked || checking, attrs: { 'data-act': 'launch' }, onClick: async () => {
        launching = true;
        launchErr = null;
        draw();
        try {
          const r = await api.create(spec());
          navigate(`/runs/${encodeURIComponent(r.id)}`);
        } catch (e) {
          const err = e as ApiError;
          launching = false;
          launchErr = err.status === 422 ? friendly(validationText(err.detail)) : err.message;
          draw();
        }
      } });
    if (launching) b.prepend(h('span', { class: 'spinner', style: 'border-color:color-mix(in srgb, var(--on-ink) 35%, transparent);border-top-color:var(--on-ink)' }));
    return b;
  };

  // ---- steps ----
  const STEP_RENDER: Record<Step, () => HTMLElement> = {
    model: () => {
      const input = h('input', { class: 'input input-lg mono', id: 'model', value: d.model, placeholder: 'org/model', autocomplete: 'off', spellcheck: 'false',
        'aria-invalid': touched && stepIssue('model') ? 'true' : undefined });
      input.addEventListener('input', () => {
        d.model = input.value;
        runPreview();
        chips.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.textContent === d.model.trim())));
      });
      input.addEventListener('keydown', (e) => { if (e.key === 'Enter') next(); });
      const chips = h('div', { class: 'row gap-1 wrap' }, SUGGESTED.map((m) => h('button', { type: 'button', class: 'chip mono', 'aria-pressed': String(d.model === m),
        onclick: () => { d.model = m; runPreview(); draw(); } }, m)));
      return h('div', { class: 'stack gap-3' },
        stepHead('Which model?', 'Any public model on Hugging Face. The fit check on the right reads its configuration and tells you whether it fits your GPUs.'),
        field({ label: 'Hugging Face model', id: 'model', control: h('div', { class: 'input-group' }, h('span', { class: 'input-prefix' }, icon('box')), input),
          hint: 'Written as org/name, for example openai/gpt-oss-20b' }),
        h('div', { class: 'stack gap-1' }, h('div', { class: 'stat-label' }, 'Models this stack has run'), chips));
    },
    hardware: () => {
      const g = gpuNow();
      const max = maxGpus();
      const auto = d.count === null;
      const quick = [1, 2, 4, 8, 16, 32, 36, 64, 72].filter((n) => n <= max);
      const countInput = numInput('count', d.count ?? Math.min(max, 8, operatorCap() ?? 8), (v) => { d.count = Number.isFinite(v) ? Math.round(v) : null; d.plan = null; runPreview(); drawSide(); }, 1);
      countInput.setAttribute('max', String(max));
      countInput.setAttribute('min', '1');
      return h('div', { class: 'stack gap-3' },
        stepHead('Which GPUs?', 'The engine is built and tuned for exactly this hardware. Results are only ever compared on the same GPUs.'),
        hw ? h('div', { class: 'gpu-grid', role: 'radiogroup', 'aria-label': 'GPU type' }, hw.gpus.map((x) => {
          const sel = d.gpu === x.type;
          return h('button', { type: 'button', role: 'radio', 'aria-checked': String(sel), class: ['gpu-card', sel ? 'selected' : ''],
            onclick: () => { d.gpu = x.type; if (d.count !== null) d.count = Math.min(d.count, x.max_gpus ?? x.domain_size ?? 8); d.plan = null; runPreview(); draw(); } },
          h('div', { class: 'row between' }, h('span', { class: 'strong' }, x.type), h('span', { class: 'row gap-half' }, x.sample ? tag('Sample', 'tag-sim', 'Sample catalog entry, shown in mock mode') : null, sel ? icon('checkCircle', 'sel-icon') : null)),
          h('div', { class: 'gpu-specs' }, h('span', { class: 'num' }, `${x.mem_gb} GB`), h('span', { class: 'faint' }, '·'), h('span', { class: 'num' }, `${num(x.hbm_tbs)} TB/s`)),
          h('div', { class: 'subtle t-13' }, (x.max_gpus ?? 0) > (x.domain_size ?? 8) ? `Up to ${x.max_gpus}, ${x.domain_size} per ${x.domain}` : `Up to ${x.max_gpus ?? x.domain_size} in one ${x.domain}`),
          h('div', { class: 'num subtle' }, `${usd(x.usd_per_h)}/h per GPU`));
        })) : loadingBlock('Loading GPU types'),
        field({ label: 'How many', control: h('div', { class: 'stack gap-1' },
          segmented([{ value: 'auto', label: 'Let the plan decide' }, { value: 'fixed', label: 'A fixed number' }], auto ? 'auto' : 'fixed',
            (v) => { d.count = v === 'auto' ? null : Math.min(max, Number(countInput.value) || 1); d.plan = null; runPreview(); draw(); }, 'GPU count'),
          auto ? null : h('div', { class: 'row gap-1 wrap' }, h('div', { style: 'width:120px' }, countInput),
            quick.map((n) => h('button', { type: 'button', class: 'chip num', 'aria-pressed': String(d.count === n), onclick: () => { d.count = n; d.plan = null; runPreview(); draw(); } }, String(n))))),
          hint: auto ? `The plan works out how many to use, up to ${Math.min(max, operatorCap() ?? max)}, and why.` : `1 to ${max} ${g.type}${max > (g.domain_size ?? 8) ? `, ${g.domain_size} per ${g.domain}` : ''}.`,
          error: touched ? stepIssue('hardware') : null }),
        g.launchable === false ? banner('accent', 'info', h('strong', null, 'Plan only. '), `Runs can\u2019t start on ${g.type} yet; the plan still shows how to deploy on it.`) : null);
    },
    workload: () => {
      const kinds = [
        { v: 'agentx', title: 'AgentX coding agents', body: 'Multi-turn coding-agent sessions from InferenceX: long contexts, short answers. The industry benchmark for agentic serving.', ic: 'terminal' },
        { v: 'fixed', title: 'Fixed lengths', body: 'Every request has the same input and output length. Simple and repeatable.', ic: 'list' },
        { v: 'trace', title: 'Your own trace', body: 'Upload a request log (JSONL) and the engine is tuned for your real traffic.', ic: 'upload' },
      ] as const;
      const extra = d.kind === 'agentx'
        ? field({ label: 'Measurement', control: h('div', { class: 'medium standard-measure' }, `Standard: ${STANDARD}, 10 warm-ups per lane`), hint: measureCost() })
        : d.kind === 'fixed'
          ? h('div', { class: 'grid cols-2' },
            field({ label: 'Input tokens', id: 'isl', control: numInput('isl', d.isl, (v) => { d.isl = v; runPreview(); }) }),
            field({ label: 'Output tokens', id: 'osl', control: numInput('osl', d.osl, (v) => { d.osl = v; runPreview(); }) }))
          : traceInput();
      return h('div', { class: 'stack gap-3' },
        stepHead('What traffic?', 'The engine is tuned for the traffic you choose, and measured on it against the reference.'),
        h('div', { class: 'option-grid', role: 'radiogroup', 'aria-label': 'Workload' }, kinds.map((k) => optionCard(d.kind === k.v, k.title, k.body, k.ic, () => { d.kind = k.v; runPreview(); draw(); }))),
        extra,
        h('div', { class: 'stack gap-1' }, h('div', { class: 'field-label' }, 'Service level'),
          h('div', { class: 'grid cols-2' },
            field({ label: h('span', { class: 'subtle', style: 'font-weight:400' }, 'Each user sees at least'), id: 'slo-x', control: h('div', { class: 'input-group' }, numInput('slo-x', d.sloIntvty, (v) => { d.sloIntvty = Number.isFinite(v) && v > 0 ? v : null; }, 1, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'tok/s')), hint: 'p90 tokens per second per user. Leave empty for no floor.' }),
            field({ label: h('span', { class: 'subtle', style: 'font-weight:400' }, 'TTFT within'), id: 'slo-t', control: h('div', { class: 'input-group' }, numInput('slo-t', d.sloTtft, (v) => { d.sloTtft = Number.isFinite(v) && v > 0 ? v : null; }, 0.1, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'seconds')), hint: 'p90 TTFT. The plan picks the deployment that serves the most traffic per GPU within both.' }))),
        field({ label: 'Loads to measure', control: h('div', { class: 'row gap-1 wrap', role: 'group', 'aria-label': 'Concurrent users' }, LOADS.map((c) => h('button', { type: 'button', class: 'chip num',
          'aria-pressed': String(d.conc.includes(c)), onclick: () => { d.conc = d.conc.includes(c) ? d.conc.filter((x) => x !== c) : [...d.conc, c]; runPreview(); draw(); } }, String(c)))),
          hint: 'Concurrent users. Each load is measured for your engine and for the reference; more loads draw a fuller curve and cost more.' }));
    },
    plan: () => h('div', { class: 'stack gap-3' },
      stepHead('Deployment plan', `A first-principles analysis of ${d.model.trim().split('/').pop()} on ${gpuNow().type}: memory, compute, bandwidth and interconnect, for your traffic and service level. Pick a deployment; the run builds and tunes the engine for it.`),
      ps.note ? banner(ps.noFit ? 'bad' : 'accent', ps.noFit ? 'alertCircle' : 'info', h('strong', null, ps.noFit ? 'No layout can run. ' : 'Limited by the operator. '), ps.note) : null,
      planStep({ plan: ps.plan, loading: ps.loading, error: ps.error, selected: ps.selected,
        onSelect: (id) => { ps.selected = id; draw(); },
        onRetry: () => { ps.key = ''; loadPlan(); },
        onEdit: () => go('workload') })),
    goal: () => {
      const refSeg = segmented([{ value: 'vllm', label: 'vLLM' }, { value: 'sglang', label: 'SGLang', disabled: true, title: 'SGLang as the reference is not available yet' }], 'vllm', () => {}, 'Reference engine');
      const goalBody = d.goalKind === 'pareto'
        ? field({ label: 'Factor', id: 'factor', control: h('div', { class: 'input-group', style: 'width:160px' }, numInput('factor', d.factor, (v) => { d.factor = v; drawSide(); }, 0.1, 'input-affix'), h('span', { class: 'input-suffix-text' }, '× vLLM')),
          hint: 'Total tok/s/GPU at every interactivity level, against vLLM on the same GPUs.' })
        : h('div', { class: 'grid cols-2' },
          field({ label: 'At this load', control: segmented(LOADS.slice(0, 6).map((c) => ({ value: String(c), label: String(c) })), String(d.tConc), (v) => { d.tConc = Number(v); drawSide(); }, 'Target load'), hint: 'Concurrent users' }),
          field({ label: 'Interactivity to reach', id: 'tint', control: h('div', { class: 'input-group' }, numInput('tint', d.tIntvty, (v) => { d.tIntvty = v; drawSide(); }, 1, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'tok/s/user')), hint: 'p90 tokens per second each user sees' }),
          field({ label: 'Throughput, optional', id: 'ttput', control: h('div', { class: 'input-group' }, numInput('ttput', d.tTput, (v) => { d.tTput = v; }, 1, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'tok/s/GPU')) }),
          field({ label: 'TTFT, optional', id: 'tttft', control: h('div', { class: 'input-group' }, numInput('tttft', d.tTtft, (v) => { d.tTtft = v; }, 0.01, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'seconds')), hint: 'p90 TTFT' }));
      return h('div', { class: 'stack gap-3' },
        stepHead('What does winning look like?', 'Goals are checkpoints. The run keeps optimizing until every part of the step reaches its hardware floor, or the budget or time runs out.'),
        field({ label: 'Compare against', control: refSeg, hint: 'The reference engine provides the correct outputs and the bar to beat, measured on your GPUs.' }),
        h('div', { class: 'option-grid two', role: 'radiogroup', 'aria-label': 'Goal' },
          optionCard(d.goalKind === 'pareto', 'Beat the reference across the curve', 'More total tok/s/GPU than vLLM at every interactivity level.', 'chart', () => { d.goalKind = 'pareto'; draw(); }),
          optionCard(d.goalKind === 'target', 'Hit a specific target', 'A tokens-per-user target at one load, with optional total tok/s/GPU and TTFT limits.', 'target', () => { d.goalKind = 'target'; draw(); })),
        goalBody, targetsField());
    },
    budget: () => {
      const rate = rateNow();
      const quick = (vals: number[], cur: number, fmt: (v: number) => string, set: (v: number) => void, label: string) =>
        h('div', { class: 'row gap-1 wrap', role: 'group', 'aria-label': label }, vals.map((v) => h('button', { type: 'button', class: 'chip num', 'aria-pressed': String(cur === v), onclick: () => { set(v); runPreview(); draw(); } }, fmt(v))));
      return h('div', { class: 'stack gap-3' },
        stepHead('How much, and how long?', 'The run stops at whichever comes first: the hardware floor, the budget, or the time limit. You get a full report either way.'),
        h('div', { class: 'grid cols-2' },
          field({ label: 'Budget', id: 'budget', control: h('div', { class: 'stack gap-1' }, h('div', { class: 'input-group' }, h('span', { class: 'input-prefix' }, '$'), numInput('budget', d.budget, (v) => { d.budget = v; runPreview(); drawSide(); }, 1)),
            quick([25, 100, 250, 800], d.budget, (v) => `$${v}`, (v) => (d.budget = v), 'Budget presets')),
            hint: 'GPU spend on the cloud, at list price. Up to $800.' }),
          field({ label: 'Time limit', id: 'timeline', control: h('div', { class: 'stack gap-1' }, h('div', { class: 'input-group' }, numInput('timeline', d.timeline, (v) => { d.timeline = v; drawSide(); }, 1, 'input-affix'), h('span', { class: 'input-suffix-text' }, 'hours')),
            quick([4, 12, 24, 72, 168], d.timeline, (v) => (v === 168 ? '1 week' : `${v} h`), (v) => (d.timeline = v), 'Time presets')),
            hint: 'Wall-clock time, up to one week.' })),
        rate ? banner('accent', 'info', `At ${usd(rate)} an hour for ${d.plan?.gpus ?? d.count}× ${d.gpu}, ${usd(d.budget, { cents: false })} covers about `, h('strong', null, hours(d.budget / rate)), ' of GPU time.')
          : banner('accent', 'info', 'The cost per hour follows from the GPU count the plan chooses.'));
    },
    review: () => {
      const sec = (title: string, s: Step, rows: [string, string | HTMLElement][]) => h('div', { class: 'review-sec' },
        h('div', { class: 'row between' }, h('div', { class: 'strong' }, title), s === 'review' ? null : button({ label: 'Edit', size: 'sm', variant: 'ghost', onClick: () => go(s) })),
        h('dl', { class: 'kv' }, rows.flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])));
      const wl = d.kind === 'agentx' ? `AgentX coding agents, standard measurement (3,600 s a load)` : d.kind === 'fixed' ? `Fixed lengths, ${int(d.isl)} in and ${int(d.osl)} out` : `Your trace, ${d.traceName}`;
      const goal = d.goalKind === 'pareto' ? `At least ${num(d.factor)}× vLLM total tok/s/GPU at every interactivity level`
        : `${num(d.tIntvty)} tok/s/user at ${d.tConc} concurrent ${d.tConc === 1 ? 'user' : 'users'}`;
      const refused = preview?.would_refuse;
      return h('div', { class: 'stack gap-3' },
        stepHead('Review and launch', 'Launching starts the run right away. You can stop it at any time from its page.'),
        launchErr ? banner('bad', 'alertCircle', h('strong', null, 'The run did not start. '), launchErr) : null,
        refused && !blockedReason() ? banner('bad', 'alertCircle', h('strong', null, 'This model does not fit the chosen GPUs. '), 'Change the hardware to launch.') : null,
        blockedReason() ? banner('warn', 'info', h('strong', null, 'Can\u2019t launch here yet. '), blockedReason()!) : null,
        !blockedReason() && overCap() ? banner('bad', 'alertCircle', h('strong', null, 'This run can\u2019t start. '), overCap()!) : null,
        !blockedReason() && !overCap() && preview?.queue?.queues ? banner('accent', 'clock', h('strong', null, 'This run will queue. '),
          preview.queue.operator_queue_limit ? `The operator runs at most ${preview.queue.operator_queue_limit} GPUs at a time, so the run\u2019s GPU phases wait their turn.` : 'Its GPU phases wait until GPUs are free.') : null,
        h('div', { class: 'review' },
          sec('Model', 'model', [['Model', h('span', { class: 'mono' }, d.model)]]),
          sec('Hardware', 'hardware', [['GPUs', `${d.plan?.gpus ?? d.count ?? 1}× ${d.gpu}`]]),
          sec('Deployment', 'plan', d.plan ? [['Layout', `${d.plan.label}, ${d.plan.gpus} GPUs`], ['Parallelism', d.plan.pools.map((pl) => `${pl.role === 'serve' ? '' : `${pl.role}: `}${poolText(pl)}`).join('; ')],
            ...(ps.plan?.mock ? [['Source', h('span', { class: 'row gap-half' }, tag('Sample', 'tag-sim'), 'from the placeholder planner')] as [string, HTMLElement]] : [])] : [['Layout', 'Not chosen: the run plans it in its first phase']]),
          sec('Workload', 'workload', [['Traffic', wl], ['Service level', sloText()], ['Loads', `${[...d.conc].sort((a, b) => a - b).join(', ')} concurrent users`]]),
          sec('Goal', 'goal', [['Reference', 'vLLM on the same GPUs'], ['Goal', goal]]),
          sec('Budget', 'budget', [['Budget', usd(d.budget)], ['Time limit', hours(d.timeline)], ...(d.kind === 'agentx' ? [['Measuring takes', measureCost()] as [string, string]] : [])]),
          sec('Accuracy check', 'review', [['GSM8K', accuracyRow()]])),
        advanced(),
        d.dry ? banner('warn', 'info', h('strong', null, 'Dry run. '), 'The whole loop runs with simulated GPU jobs and agents. Nothing is spent; every number is simulated.') : null);
    },
  };

  let autoEl: HTMLInputElement | null = null; // the run's API cap input: its placeholder shows the derived value
  const refreshAuto = () => { if (autoEl) autoEl.placeholder = `Auto: ${usd(apiCapAuto(d), { cents: false })}`; };
  // read when the field is left, so that a redraw never interrupts typing
  const accInput = () => {
    const el = h('input', { class: 'input num', id: 'accn', type: 'number', min: 1, step: 1, value: d.accN ?? '', placeholder: 'Auto', inputmode: 'numeric' }) as HTMLInputElement;
    el.addEventListener('change', () => { const v = Math.round(Number(el.value)); d.accN = el.value !== '' && v > 0 ? v : null; d.accSmall = false; runPreview(); draw(); });
    return el;
  };
  const wrongFail = (): string => {
    const e = d.accEval === 'gsm8k' && !checking ? gsm8kSize(preview?.evals) : null;
    return e ? ` With ${int(e.n)} questions, a harmless change would wrongly fail up to ${num(e.wrong_fail * 100)}% of the time.` : '';
  };
  const smallChoice = () => {
    const e = gsm8kSize(preview?.evals);
    if (d.accEval !== 'gsm8k' || !d.accN || (!d.accSmall && !(e && e.asked === d.accN && d.accN < e.n))) return null;
    return switchInput(d.accSmall, (v) => { d.accSmall = v; runPreview(); draw(); }, `Accept the smaller size: ${int(d.accN)} questions`, 'accsmall');
  };
  const accuracyRow = (): string | HTMLElement => {
    if (d.accEval !== 'gsm8k') return 'Off: no change can pass.';
    if (checking) return 'Checking the size.';
    const e = gsm8kSize(preview?.evals);
    return e ? accuracyWords(e) : 'The launcher did not say how many questions this run asks.';
  };
  let advancedOpen = false;  // stays as the owner left it when the form redraws
  const advanced = () => {
    const el = disclosure(h('span', null, 'Advanced', h('span', { class: 'subtle', style: 'font-weight:400;margin-left:8px' }, 'Optimization lanes, correctness gate, agents')), h('div', { class: 'stack gap-3' },
    h('div', { class: 'stack gap-1' }, h('div', { class: 'strong' }, 'Optimization lanes'),
      h('div', { class: 'grid cols-2', style: 'gap:12px 24px' }, LANES.map((l) => {
        const sw = switchInput(d.lanes[l.key], (v) => { d.lanes[l.key] = v; }, l.label);
        tip(sw, l.about);
        return sw;
      }))),
    h('div', { class: 'stack gap-1' }, h('div', { class: 'strong' }, 'Correctness gate'),
      h('div', { class: 'grid cols-2' },
        field({ label: 'Output fidelity', control: segmented([{ value: '1e-5', label: 'Strict' }, { value: '1e-4', label: 'Standard' }, { value: '1e-3', label: 'Loose' }], String(d.threshold.toExponential(0)).replace('e-', 'e-'),
          (v) => { d.threshold = Number(v); }, 'Fidelity threshold'), hint: 'A KL divergence from the reference above this raises an alert: strict 10⁻⁵, standard 10⁻⁴, loose 10⁻³. It rejects nothing; the accuracy check decides.' }),
        field({ label: 'Accuracy check', control: segmented([{ value: 'gsm8k', label: 'GSM8K' }, { value: 'none', label: 'Off' }], d.accEval, (v) => { d.accEval = v as Draft['accEval']; runPreview(); draw(); }, 'Accuracy eval'),
          hint: `A change may score at most ${num(d.accTol * 100)} points below the reference.${wrongFail()} Off: no change can pass.` }),
        d.accEval === 'gsm8k' ? field({ label: 'Questions', id: 'accn', control: accInput(), hint: 'Empty: the launcher picks the size.' }) : null,
        smallChoice())),
    h('div', { class: 'stack gap-1' }, h('div', { class: 'strong' }, 'Agents'),
      h('div', { class: 'grid cols-3' },
        field({ label: 'Working at once', id: 'mc', control: numInput('mc', d.maxConcurrent, (v) => { d.maxConcurrent = Math.max(1, Math.round(v)); refreshAuto(); }) }),
        field({ label: 'Per agent, API $', id: 'mau', control: numInput('mau', d.maxAgentUsd, (v) => { d.maxAgentUsd = v; refreshAuto(); }, 0.5),
          hint: 'A hard cap: each request first reserves its worst case. Claude Code asks for up to 128k output tokens, about $2.81 a request on Opus 5.5, so an agent stops once less than that is left.' }),
        field({ label: 'All agents, API $', id: 'mapi', control: (() => {
          autoEl = numInput('mapi', d.maxApiUsd, (v) => { d.maxApiUsd = Number.isFinite(v) && v > 0 ? v : null; }, 1);
          refreshAuto();
          return autoEl;
        })(), hint: 'Empty: the larger of one wave of agents at their cap and half the GPU budget. Alerts at 80% and when reached.' }))),
    h('div', { class: 'stack gap-1' }, switchInput(d.dry, (v) => { d.dry = v; draw(); }, 'Dry run: rehearse with simulated GPUs and agents, no spend'),
      field({ label: 'Note', id: 'note', control: (() => {
        const t = h('input', { class: 'input', id: 'note', value: d.note, placeholder: 'Optional, for your own reference' });
        t.addEventListener('input', () => { d.note = t.value; });
        return t;
      })() }))), advancedOpen);
    el.addEventListener('toggle', () => { if (el.isConnected) advancedOpen = el.open; });
    return el;
  };

  const traceInput = () => {
    const file = h('input', { type: 'file', accept: '.jsonl,.json,application/x-ndjson', id: 'trace', class: 'sr-only' });
    file.addEventListener('change', async () => {
      const f = file.files?.[0];
      if (!f) return;
      if (f.size > 50 * 1024 * 1024) {
        d.traceName = null;
        d.traceText = null;
        touched = true;
        draw();
        return;
      }
      d.traceText = await f.text();
      d.traceName = f.name;
      runPreview();
      draw();
    });
    const lines = d.traceText ? d.traceText.split('\n').filter((x) => x.trim()).length : 0;
    return field({ label: 'Trace file', control: h('label', { class: 'dropzone', for: 'trace' }, file, icon('upload'),
      d.traceName ? h('div', null, h('div', { class: 'medium mono' }, d.traceName), h('div', { class: 'subtle' }, `${int(lines)} requests · choose another`))
        : h('div', null, h('div', { class: 'medium' }, 'Choose a JSONL file'), h('div', { class: 'subtle' }, 'One request per line, mooncake format. Up to 50 MB.'))) });
  };

  const rateNow = () => {
    const g = hw?.gpus.find((x) => x.type === d.gpu);
    const n = d.plan?.gpus ?? d.count;
    if (!g || n === null) return null;
    return g.usd_per_h * n;
  };

  /** The least time and money the standard measurement takes: one hour for each load, on the reference and on our engine. */
  const measureCost = (): string => {
    const hours_ = d.conc.length * 2, rate = rateNow();
    return `At least ${hours_} hours for ${d.conc.length} load${d.conc.length === 1 ? '' : 's'}: one hour each on the reference engine and on yours${rate ? `, about ${usd(rate * hours_)} of GPU time at ${usd(rate)} an hour` : ''}. Warm-ups, loading the model and every later measurement of a change come on top.`;
  };

  /** The published numbers the run is judged against: a pasted list, checked field by field, never filled in. */
  const targetsField = () => {
    const errs = h('ul', { class: 'target-errors' });
    const showErrs = () => {
      const v = validateTargets(d.targetsText, benchmarkName({ kind: d.kind, mode: d.mode }));
      errs.replaceChildren(...v.errors.slice(0, 6).map((e) => h('li', { class: 'bad-text t-13' }, e)),
        ...(v.errors.length > 6 ? [h('li', { class: 'bad-text t-13' }, `and ${v.errors.length - 6} more`)] : []),
        ...(!v.errors.length && v.targets.length ? [h('li', { class: 'subtle t-13' }, `${v.targets.length} target${v.targets.length === 1 ? '' : 's'} checked`)] : []));
    };
    const area = h('textarea', { class: 'input mono targets-input', id: 'targets', rows: 6, spellcheck: 'false', 'aria-describedby': 'targets-hint',
      placeholder: '[{"metric": "total_tok_s_gpu", "value": 26696, "unit": "tok/s/GPU", "better": "higher", "users": 16,\n  "benchmark": {"name": "AgentX standard", "settings": {"seconds": 3600}}, "hardware": {"gpu": "H200", "count": 4},\n  "model": "org/name", "source": "https://...", "date": "2026-12-01"}]' }) as HTMLTextAreaElement;
    area.value = d.targetsText;
    area.addEventListener('input', () => { d.targetsText = area.value; showErrs(); drawSide(); });
    showErrs();
    return field({ label: 'Published targets, optional', id: 'targets', control: h('div', { class: 'stack gap-1' }, area, errs),
      hint: h('span', { id: 'targets-hint' }, `A list of published numbers to be judged against. Each needs metric (${Object.keys(METRICS).join(', ')}), value, unit, better, users, benchmark {name, settings}, hardware {gpu, count}, model, source and date. Every measured number is shown as a percent of its target, with a line at 95%.`) });
  };

  const drawSide = () => {
    fitEl.replaceChildren(fitCard());
    sumEl.replaceChildren(summaryCard());
  };

  const fitCard = () => h('div', { class: 'stack gap-2' }, pairNotice(d.model, d.gpu, true), fitOnly());
  const fitOnly = () => {
    const title = 'Fit check';
    if (!d.model.trim() || !modelOk()) {
      return card({ title, body: h('div', { class: 'fit-empty' }, icon('cpu'), h('div', { class: 'subtle' }, 'Choose a model to check that its weights and KV cache fit your GPUs.')) });
    }
    if (blockedReason()) {
      const m = d.plan?.memory_per_gpu;
      return card({ title, body: m ? h('div', { class: 'stack gap-1' }, h('div', { class: 'fit-verdict good' }, icon('checkCircle'), h('span', null, `Fits on ${d.plan!.gpus}× ${d.gpu}`)),
        h('div', { class: 'subtle' }, `From the plan: ${num(m.weights_gb)} GB of weights and ${num(m.kv_gb)} GB of KV cache per GPU.`))
        : h('div', { class: 'subtle' }, 'The fit is worked out in the plan for this hardware.') });
    }
    if (checking && !preview) return card({ title, body: h('div', { class: 'row subtle' }, h('div', { class: 'spinner' }), `Checking ${d.model} on ${d.plan?.gpus ?? d.count ?? 1}× ${d.gpu}`) });
    if (previewErr) return card({ title, body: h('div', { class: 'stack' }, statusIcon('alertCircle', 'warn', h('span', { class: 'medium' }, 'Fit check unavailable')), h('div', { class: 'subtle' }, previewErr)) });
    if (!preview) return card({ title, body: h('div', { class: 'subtle' }, 'Waiting for the model id') });
    const f = preview.feasibility;
    return card({ title, actions: checking ? h('div', { class: 'spinner', 'aria-label': 'Updating' }) : null, body: fitBody(f, preview, d, (n) => { d.count = n; d.plan = null; runPreview(); draw(); }, maxGpus()), cls: checking ? 'refreshing' : '' });
  };

  const summaryCard = () => {
    const rate = rateNow();
    return card({ title: 'Your run', body: h('dl', { class: 'kv summary-kv' },
      h('dt', null, 'Model'), h('dd', { class: 'mono ellipsis' }, d.model.trim() || h('span', { class: 'faint' }, 'Not chosen')),
      h('dt', null, 'GPUs'), h('dd', null, d.plan ? `${d.plan.gpus}× ${d.gpu}` : d.count ? `${d.count}× ${d.gpu}` : `${d.gpu}, count from the plan`),
      d.plan ? [h('dt', null, 'Deployment'), h('dd', { class: 'ellipsis' }, d.plan.label)] : null,
      h('dt', null, 'Service level'), h('dd', { class: 'num' }, [d.sloIntvty ? `≥ ${num(d.sloIntvty)} tok/s` : '', d.sloTtft ? `≤ ${num(d.sloTtft)} s` : ''].filter(Boolean).join(', ') || 'None'),
      h('dt', null, 'Traffic'), h('dd', null, d.kind === 'agentx' ? 'AgentX' : d.kind === 'fixed' ? `${int(d.isl)} in, ${int(d.osl)} out` : d.traceName ?? 'Trace, not uploaded'),
      h('dt', null, 'Loads'), h('dd', { class: 'num' }, d.conc.length ? [...d.conc].sort((a, b) => a - b).join(', ') : h('span', { class: 'faint' }, 'None')),
      h('dt', null, 'Goal'), h('dd', null, d.goalKind === 'pareto' ? `${num(d.factor)}× vLLM` : `${num(d.tIntvty) || '?'} tok/s/user`),
      h('dt', null, 'Budget'), h('dd', { class: 'num' }, `${usd(d.budget)} · ${hours(d.timeline)}`),
      rate ? [h('dt', null, 'Rate'), h('dd', { class: 'num' }, `${usd(rate)}/h`)] : null,
      d.dry ? [h('dt', null, 'Mode'), h('dd', null, badge('Dry run', 'warn'))] : null) });
  };

  api.hardware().then((x) => {
    if (!alive) return;
    hw = withDomains(x, mockMode);
    if (!hw.gpus.some((g) => g.type === d.gpu)) d.gpu = hw.gpus[0]?.type ?? 'H200';
    if (d.count !== null) d.count = Math.min(d.count, gpuNow().domain_size ?? 8);
    draw();
    if (d.model) runPreview();
  }).catch(() => { if (d.model) runPreview(); /* the fit check reports the launcher being down */ });
  draw();
  return () => {
    alive = false;
    clearTimeout(debounce);
    ctrl?.abort();
  };
}

function stepHead(title: string, sub: string): HTMLElement {
  return h('div', null, h('h2', { class: 'section-title t-20' }, title), h('p', { class: 'section-sub' }, sub));
}

function optionCard(sel: boolean, title: string, body: string, ic: string, onPick: () => void): HTMLElement {
  return h('button', { type: 'button', role: 'radio', 'aria-checked': String(sel), class: ['option-card', sel ? 'selected' : ''], onclick: onPick },
    h('div', { class: 'row between' }, h('span', { class: 'option-icon' }, icon(ic)), h('span', { class: ['radio-dot', sel ? 'on' : ''] })),
    h('div', { class: 'strong' }, title), h('div', { class: 'subtle t-13' }, body));
}

/** The run's API cap the server derives when the form leaves it empty (arc/spec.py RunSpec.api_cap). */
function apiCapAuto(d: Pick<Draft, 'maxAgentUsd' | 'maxConcurrent' | 'budget'>): number {
  return Math.ceil(Math.max((d.maxAgentUsd || 0) * (d.maxConcurrent || 1), 0.5 * (d.budget || 0)));
}

function numInput(id: string, v: number | null, set: (v: number) => void, step = 1, cls = ''): HTMLInputElement {
  const el = h('input', { class: ['input', 'num', cls], id, type: 'number', step, min: 0, value: v ?? '', inputmode: 'decimal' });
  el.addEventListener('input', () => set(el.value === '' ? NaN : Number(el.value)));
  return el;
}

function validationText(detail: unknown): string {
  if (Array.isArray(detail)) return detail.map((x: any) => String(x?.msg ?? '').replace(/^Value error, /, '')).filter(Boolean).join(' ');
  return typeof detail === 'string' ? detail : 'The run spec did not validate.';
}

function fitBody(f: Feasibility, p: Preview, d: Draft, setCount: (n: number) => void, max: number): HTMLElement {
  const count = d.plan?.gpus ?? d.count ?? 1;
  if (!f.fits) {
    const need = minGpus(f.verdict);
    if (d.count === null && !d.plan && need && need.count <= max) {
      return h('div', { class: 'stack gap-2' },
        h('div', { class: 'fit-verdict good' }, icon('checkCircle'), h('span', null, `Fits on ${need.count} or more ${d.gpu}`)),
        h('div', { class: 'subtle' }, `The weights need at least ${need.count} GPUs. The plan chooses how many to use, up to ${max}.`));
    }
    const title = f.gated ? 'Gated model' : f.error ? 'Model not readable' : refusalShort(f.verdict, { gpu: d.gpu, count });
    return h('div', { class: 'stack gap-2' },
      h('div', { class: 'fit-verdict bad' }, icon('xCircle'), h('span', null, title)),
      h('div', { class: 'subtle' }, withoutCap(f.verdict)),
      need && need.count <= max && need.gpu.toUpperCase() === d.gpu.toUpperCase() ? button({ label: `Use ${need.count}× ${need.gpu}`, variant: 'secondary', size: 'sm', onClick: () => setCount(need.count) }) : null,
      need && need.count > max ? h('div', { class: 'subtle t-13' }, `That is more than the ${max} ${d.gpu} a run can use. Try GPUs with more memory.`) : null);
  }
  const mem = f.gpu_mem_gb ?? 0;
  const w = f.per_gpu_weights_gb ?? 0;
  const o = f.overhead_gb ?? 0;
  const kv = f.kv_gb_per_gpu ?? 0;
  const free = Math.max(0, mem - w - o - kv);
  const seg = (v: number, color: string, label: string) => {
    const s = h('span', { style: { width: `${(v / mem) * 100}%`, background: color } });
    tip(s, `${label}: ${num(v)} GB`);
    return s;
  };
  return h('div', { class: 'stack gap-2' },
    h('div', { class: 'fit-verdict good' }, icon('checkCircle'), h('span', null, d.count === null && !d.plan ? `Fits on 1 ${d.gpu}` : `Fits on ${count}× ${d.gpu}`)),
    h('div', { class: 'stack gap-1' },
      h('div', { class: 'row between t-13' }, h('span', { class: 'subtle' }, 'Memory per GPU'), h('span', { class: 'num' }, `${num(mem)} GB`)),
      h('div', { class: 'segbar mem-bar', role: 'img', 'aria-label': `weights ${num(w)} GB, working memory ${num(o)} GB, KV cache ${num(kv)} GB, reserve ${num(free)} GB` },
        seg(w, MEMORY.weights, 'Weights'), seg(o, MEMORY.working, 'Working memory'), seg(kv, MEMORY.kv, 'KV cache'), seg(free, MEMORY.reserve, 'Reserve')),
      h('div', { class: 'legend' },
        h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: MEMORY.weights } }), 'Weights'),
        h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: MEMORY.working } }), 'Working'),
        h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: MEMORY.kv } }), 'KV cache'),
        h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: MEMORY.reserve } }), 'Reserve'))),
    h('dl', { class: 'kv fit-kv' },
      h('dt', null, 'Weights per GPU'), h('dd', { class: 'num' }, `${num(w)} GB`),
      isNum(f.host_gb) && f.host_gb > 0 ? [h('dt', null, 'Kept in host memory'), h('dd', { class: 'num' }, `${num(f.host_gb)} GB`)] : null,
      h('dt', null, 'KV cache room'), h('dd', { class: 'num' }, `${num(kv)} GB`, isNum(f.max_tokens_kv) ? h('span', { class: 'subtle' }, ` · ${num(f.max_tokens_kv / 1e6)}M tokens`) : null),
      isNum(f.seqs_at_context) && isNum(f.workload_context) ? [h('dt', null, 'Full-length sessions'), h('dd', { class: 'num' }, `${int(f.seqs_at_context)} at ${int(Math.round(f.workload_context / 1000))}k tokens`)] : null,
      h('dt', null, 'Price'), h('dd', { class: 'num' }, `${usd(p.usd_per_h)}/h`),
      h('dt', null, 'Budget buys'), h('dd', { class: 'num' }, hours(p.budget_hours))),
    (f.notes ?? []).length ? disclosure(h('span', { class: 't-13' }, `${f.notes!.length} note${f.notes!.length === 1 ? '' : 's'}`), h('ul', { class: 'plain-list t-13 muted' }, f.notes!.map((n) => h('li', null, n)))) : null);
}

/** Server wording that describes the operator's own GPU limit, rephrased so it never reads as a product limit. */
function friendly(msg: string): string {
  if (/exceeds the project's cap|GPU cap/i.test(msg)) return 'The launcher does not accept this many GPUs yet: the operator\u2019s GPU limit is still enforced. Lower the GPU count, or ask your operator to raise the limit.';
  return msg;
}

/** "...needs at least 6x H100, over the 5-GPU cap." reads as a product limit; the cap is the operator's queue setting. */
function withoutCap(verdict: string): string {
  return verdict.replace(/,? over the \d+-GPU cap/i, '').replace(/\s+\./g, '.');
}
