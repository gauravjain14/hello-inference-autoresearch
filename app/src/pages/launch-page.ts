// New run, in the design language (/launch; docs/app_ia.md job 1): the model, the hardware, the reference engine, what
// to run, the budget and the time; beside it, what the launcher would do with it, asked of the launcher itself as the
// form changes (POST /api/v1/preview: whether it fits, the cost per hour, how long the budget lasts, whether its GPU
// work will wait and why). Starting asks once more, saying what it spends; a dry run spends nothing.
// Data: GET /api/v1/hardware, POST /api/v1/preview, POST /api/v1/runs (arc/api_v1.py).
import { api, type Hardware, type Preview } from '../api';
import { PRODUCT } from '../config';
import { h } from '../dom';
import { navigate } from '../router';

const STAGES: [string, string, string][] = [
  ['full', 'Everything (v0 → v4)', 'Bring-up, v0.5 SoL layout, v1 profiling, autonomous Forge optimization & serving gate'],
  ['v0', 'v0 · Bring-up', 'Run the model on Resin and lock the fixed representative benchmark'],
  ['v0.5', 'v0.5 · Roofline & layout', 'Hardware Speed-of-Light analysis and multi-axis parallelism winner'],
  ['v1', 'v1 · Profile & gaps', 'Multi-scenario CUPTI profiling across b=1..max and context lengths'],
  ['v2', 'v2 · Kernels & fusion', 'Autonomous ForgeMegakernel cycles gated by Tier-1 CUDA-Graph Oracle'],
  ['v3', 'v3 · Runtime & graphs', 'Zero CPU/Python overhead, persistent CUDA graphs & deployment'],
];
const COUNTS = [1, 2, 4, 8];
const QUICK_MODELS = [
  'deepseek-ai/DeepSeek-V4.1-Flash',
  'Qwen/Qwen4-35B-A3B-FP8',
  'Qwen/Qwen3-235B-A22B-FP8',
  'Qwen/Qwen3-30B-A3B-Instruct',
  'meta-llama/Llama-3.3-70B-Instruct',
  'openai/gpt-oss-20b',
];

/** A segmented choice; an option the backend cannot run yet is shown, disabled, with why (never offered as a choice). */
function seg<T extends string | number>(label: string, options: [T, string, string?][], value: T, on: (v: T) => void): HTMLElement {
  const wrap = h('div', { class: 'fx-seg', role: 'radiogroup', 'aria-label': label });
  const draw = (v: T) => wrap.replaceChildren(...options.map(([k, t, off]) => off
    ? h('button', { type: 'button', role: 'radio', 'aria-checked': 'false', 'aria-disabled': 'true', disabled: true, class: 'is-off', title: off, dataset: { value: String(k) } }, t, h('small', null, off))
    : h('button', { type: 'button', role: 'radio', 'aria-checked': String(k === v), class: k === v ? 'is-on' : '', dataset: { value: String(k) },
      onclick: () => { draw(k); on(k); } }, t)));
  draw(value);
  return wrap;
}

const row = (label: string, hint: string | null, ...body: (HTMLElement | null)[]) =>
  h('div', { class: 'fx-form-row' }, h('div', { class: 'fx-form-l' }, h('label', null, label), hint ? h('span', null, hint) : null), h('div', { class: 'fx-form-c' }, ...body));

export function launchPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, ctl: AbortController | null = null;
  const spec = { model: '', hardware: { gpu: 'H200', count: 1 }, reference: 'vllm', stage: 'full', budget_usd: 100, timeline_h: 8, priority: 'lane', note: '', dry_run: false };
  let contributePolicy: 'ask' | 'auto' | 'private' = 'ask';
  let modelInput: HTMLInputElement | null = null;
  const slugOf = (m: string) => (m.split('/').pop() || 'model').toLowerCase().replace(/[^a-z0-9.-]+/g, '-');
  const targetBlueprint = () => {
    const slug = spec.model.includes('/') ? slugOf(spec.model) : '<model>';
    const gpuSlug = spec.hardware.gpu.toLowerCase();
    const par = spec.hardware.count > 1 ? `tp${spec.hardware.count}-ep${spec.hardware.count}` : 'tp1';
    const ctx = slug.includes('deepseek') ? '1m' : '32k';
    return h('div', { style: 'margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid var(--fx-line)' },
      h('div', { style: 'font:500 10.5px/1.2 var(--fx-mono);letter-spacing:0.08em;text-transform:uppercase;color:var(--fx-ink-3);margin-bottom:6px' }, 'COMPILED TARGET DIRECTORY'),
      h('code', { style: 'display:block;font:500 12.5px/1.45 var(--fx-mono);color:var(--fx-accent);word-break:break-all' },
        `targets/${slug}/${gpuSlug}x${spec.hardware.count}/fp8_${par}_${ctx}/`),
      h('div', { style: 'margin-top:6px;font:400 11.5px/1.4 var(--fx-mono);color:var(--fx-ink-3)' },
        'Copy-over-couple · Z3 Tier 0.5 Formal Gate · Zero cross-target coupling'));
  };
  const side = h('aside', { class: 'fx-launch-side', 'aria-live': 'polite' },
    targetBlueprint(),
    h('p', { class: 'fx-small', style: 'margin:0' }, 'Select a preset or enter a Hugging Face ID to compute feasibility, hardware SoL floor, and run budget.'));
  const start = h('button', { class: 'fx-btn', type: 'button', disabled: true }, 'Start run') as HTMLButtonElement;
  const msg = h('div', { class: 'fx-act-msg', role: 'status' });
  let last: Preview | null = null;

  const ask = () => {
    clearTimeout(timer);
    timer = window.setTimeout(async () => {
      if (!spec.model.includes('/')) {
        last = null; start.disabled = true;
        side.replaceChildren(targetBlueprint(), h('p', { class: 'fx-small', style: 'margin:0' }, 'Name a model as on Hugging Face: organisation/name.'));
        return;
      }
      ctl?.abort(); ctl = new AbortController();
      side.classList.add('is-busy');
      try {
        const p = await api.preview(spec, ctl.signal);
        if (!alive) return;
        last = p; start.disabled = p.would_refuse; side.replaceChildren(targetBlueprint(), ...preview(p, spec));
      } catch (e) {
        if ((e as Error).name === 'AbortError' || !alive) return;
        last = null; start.disabled = true; side.replaceChildren(targetBlueprint(), h('p', { class: 'fx-small' }, `The launcher could not check this: ${(e as Error).message}`));
      } finally { side.classList.remove('is-busy'); }
    }, 500);
  };

  const field = (attrs: Record<string, string>, set: (v: string) => void) => {
    const el = h('input', { class: 'fx-field', ...attrs }) as HTMLInputElement;
    el.addEventListener('input', () => { set(el.value.trim()); ask(); });
    return el;
  };

  api.hardware().then((hw: Hardware) => {
    if (!alive) return;
    const gpus = hw.gpus.filter((g) => g.launchable !== false);
    const later = hw.gpus.filter((g) => g.launchable === false);   // the planner knows them; this operator cannot run them yet
    if (!gpus.some((g) => g.type === spec.hardware.gpu) && gpus[0]) spec.hardware.gpu = gpus[0].type;
    const cap = hw.cap ?? hw.operator_queue_limit ?? null;
    start.onclick = () => confirmStart();
    page.replaceChildren(h('div', { class: 'fx-wrap' },
      h('section', { class: 'fx-hero fx-in' }, h('div', { class: 'fx-eyebrow' }, 'New run'), h('h1', { class: 'fx-dep-h' }, 'Launch a model'),
        h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-2' }, 'The run makes the engine serve the model, measures it against the reference engine on the same GPUs, and works on the largest gaps to the hardware\u2019s limit.'))),
      h('div', { class: 'fx-launch' },
        h('div', { class: 'fx-form' },
          row('Model', 'paste any Hugging Face ID, or pick a preset',
            (() => {
              const inp = field({ type: 'text', placeholder: 'organisation/model', 'aria-label': 'Model', autocomplete: 'off', spellcheck: 'false' }, (v) => { spec.model = v; });
              modelInput = inp;
              return h('div', { style: 'display:flex;flex-direction:column;gap:8px' },
                inp,
                h('div', { style: 'display:flex;gap:6px;flex-wrap:wrap' },
                  ...QUICK_MODELS.map((m) =>
                    h('button', {
                      type: 'button',
                      class: 'fx-btn is-quiet',
                      style: 'font-size:12px;padding:4px 9px',
                      onclick: () => { spec.model = m; if (modelInput) modelInput.value = m; ask(); },
                    }, m.split('/').pop() || m))));
            })()),
          row('GPU', `${cap != null ? `this operator runs ${cap} at a time` : ''}`,
            seg('GPU type', [...gpus.map((g) => [g.type, `${g.type} \u00b7 ${g.mem_gb} GB`] as [string, string]),
              ...later.map((g) => [g.type, g.type, 'not available yet'] as [string, string, string])], spec.hardware.gpu, (v) => { spec.hardware.gpu = v; ask(); }),
            seg('GPU count', COUNTS.map((n) => [n, `${n}×`] as [number, string]), spec.hardware.count, (v) => { spec.hardware.count = v; ask(); })),
          row('Compare against', 'same model, same GPUs, same test', seg('Reference engine', [['vllm', 'vLLM'], ['sglang', 'SGLang', 'not available yet']], spec.reference, (v) => { spec.reference = v; ask(); })),
          row('What to run', null, stagePicker((v) => { spec.stage = v; ask(); })),
          row('Budget', 'the run stops spending here', h('div', { class: 'fx-form-pair' },
            field({ type: 'number', min: '1', max: '800', step: '1', value: String(spec.budget_usd), 'aria-label': 'Budget in dollars' }, (v) => { spec.budget_usd = Number(v) || 0; }), h('span', null, 'dollars'),
            field({ type: 'number', min: '0.5', max: '168', step: '0.5', value: String(spec.timeline_h), 'aria-label': 'Time in hours' }, (v) => { spec.timeline_h = Number(v) || 0; }), h('span', null, 'hours'))),
          row('Priority', 'when GPUs are short', seg('Priority', [['lane', 'Normal'], ['low', 'Low']], spec.priority, (v) => { spec.priority = v; ask(); })),
          row('Note', 'for the record', field({ type: 'text', placeholder: 'Why this run', 'aria-label': 'Note' }, (v) => { spec.note = v; })),
          row('Kernel Factory', 'when Arc discovers a verified speedup for your model',
            seg('Kernel Factory contribution', [
              ['ask', 'Ask before contributing to main'],
              ['auto', 'Auto-contribute verified kernels'],
              ['private', 'Keep private in workspace'],
            ] as ['ask' | 'auto' | 'private', string][], contributePolicy, (v) => {
              contributePolicy = v;
              spec.note = `[kernel_factory:${v}] ${spec.note.replace(/^\[kernel_factory:\w+\]\s*/, '')}`.trim();
            })),
          row('Dry run', 'simulated: no GPU, nothing spent', seg('Dry run', [['no', 'Real run'], ['yes', 'Dry run']], 'no', (v) => { spec.dry_run = v === 'yes'; ask(); })),
          h('div', { class: 'fx-form-go' }, start, msg)),
        side)));
  }).catch((e) => { if (alive) page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, `The launcher could not be reached: ${(e as Error).message}`))); });

  /** Asked once more before anything starts: what it spends, on what. */
  const confirmStart = () => {
    if (!last) return;
    const prev = document.activeElement as HTMLElement | null;
    const close = () => { back.remove(); prev?.focus(); };
    const go = h('button', { class: 'fx-btn', type: 'button' }, spec.dry_run ? 'Start dry run' : 'Start run') as HTMLButtonElement;
    const back = h('div', { class: 'fx-sheet-back' }, h('div', { class: 'fx-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'fx-go-t' },
      h('h2', { id: 'fx-go-t' }, spec.dry_run ? 'Start a dry run?' : 'Start this run?'),
      h('p', { class: 'fx-small' }, spec.dry_run ? `${spec.model} on ${spec.hardware.count}× ${spec.hardware.gpu}, simulated. Nothing is spent.`
        : `${spec.model} on ${spec.hardware.count}× ${spec.hardware.gpu}. It spends up to $${spec.budget_usd} ($${last.usd_per_h.toFixed(2)} per hour) and stops after ${spec.timeline_h} hours.`),
      h('div', { class: 'fx-sheet-foot' }, h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: close }, 'Cancel'), go)));
    go.onclick = async () => {
      go.disabled = true;
      try { const r = await api.create(spec); close(); navigate(`/run/${encodeURIComponent(r.id)}`); }
      catch (e) { close(); msg.textContent = `Not started: ${(e as Error).message}`; }
    };
    document.body.append(back);
    go.focus();
  };

  document.title = `New run · ${PRODUCT.name}`;
  return () => { alive = false; clearTimeout(timer); ctl?.abort(); document.title = PRODUCT.name; };
}

function stagePicker(on: (v: string) => void): HTMLElement {
  const list = h('div', { class: 'fx-stage-pick', role: 'radiogroup', 'aria-label': 'What to run' });
  const draw = (v: string) => list.replaceChildren(...STAGES.map(([k, t, q]) => h('button', { type: 'button', role: 'radio', 'aria-checked': String(k === v), class: k === v ? 'is-on' : '',
    dataset: { stage: k }, onclick: () => { draw(k); on(k); } }, h('b', null, t), h('span', null, q))));
  draw('full');
  return list;
}

/** What the launcher says it would do with this spec, in plain words — plus live v0.5 SoL & M1->M10 preview. */
function preview(p: Preview, spec: { model: string; hardware: { gpu: string; count: number }; budget_usd: number; dry_run: boolean }): HTMLElement[] {
  const f = p.feasibility;
  const anyP = p as Preview & { refusal?: string | null; v05_plan?: Record<string, any> | null; milestones?: Record<string, any>[] | null };
  const win = anyP.v05_plan?.recommended;
  const ms = anyP.milestones || [];
  return [
    h('div', { class: `fx-launch-fit ${f.fits ? 'is-ok' : 'is-no'}` }, h('b', null, f.fits ? `Fits on ${spec.hardware.count}× ${spec.hardware.gpu}` : 'Does not fit'),
      h('span', null, f.verdict)),
    h('dl', { class: 'fx-launch-dl' },
      h('dt', null, 'Cost'), h('dd', null, spec.dry_run ? 'nothing: a dry run' : `$${p.usd_per_h.toFixed(2)} per hour; the budget lasts ${p.budget_hours} hours`),
      f.weights_gb != null ? h('dt', null, 'Weights') : null, f.weights_gb != null ? h('dd', null, `${f.weights_gb} GB${f.per_gpu_weights_gb != null ? `, ${f.per_gpu_weights_gb} GB per GPU` : ''}`) : null,
      f.max_context != null ? h('dt', null, 'Longest prompt') : null, f.max_context != null ? h('dd', null, `${f.max_context.toLocaleString('en-US')} tokens of cache per GPU`) : null,
      win ? h('dt', null, 'v0.5 Layout') : null, win ? h('dd', null, `${win.label} · b=1 SoL ${win.b1_sol_ms} ms · b=16 SoL ${win.b16_sol_ms} ms`) : null,
      h('dt', null, 'GPUs'), h('dd', null, p.queue?.queues ? `will wait: ${p.queue.reasons.join('; ')}` : 'start when free')),
    ms.length ? h('div', { style: 'margin-top:12px;padding-top:10px;border-top:1px solid var(--line, #e2e8f0)' },
      h('div', { style: 'font-size:12px;font-weight:600;margin-bottom:6px' }, `Auto-Synthesized Roadmap (${ms.length} Milestones)`),
      h('ul', { style: 'margin:0;padding-left:16px;font-size:12px;line-height:1.45;opacity:.88' },
        ...ms.slice(0, 5).map((m) => h('li', null, `${m.id}: ${m.name}`))),
      h('div', { style: 'margin-top:8px' },
        h('a', {
          href: `/forge?model=${encodeURIComponent(spec.model)}&hw=${encodeURIComponent(spec.hardware.gpu)}&gpus=${spec.hardware.count}`,
          style: 'font-size:12px;font-weight:600',
        }, 'Open full v0.5 SoL & M1 → M10 in Forge →'))) : h('span'),
    anyP.refusal ? h('p', { class: 'fx-small' }, String(anyP.refusal)) : h('span'),
  ];
}
