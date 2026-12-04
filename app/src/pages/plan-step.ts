// The deployment plan: recommended deployments, their predicted curves, and why. Renders a Plan (POST /v1/plan).
import { MEMORY, SERIES, slot } from '../palette';
import type { Plan, PlanCandidate, PlanPoint, PlanPool } from '../api';
import { h } from '../dom';
import { int, num, seconds, signedPct, usd } from '../format';
import { icon } from '../icons';
import { legend, paretoChart } from '../charts/pareto';
import type { Series } from '../charts/series';
import type { Pt } from '../model';
import { badge, banner, button, card, disclosure, emptyState, errorState, segmented, skel, statusIcon, tag, tip } from '../ui';

// Categorical slots 1-4 of the validated dataviz palette (adjacent pairs pass in light mode; direct labels on).
const POOL_COLOR: Record<PlanPool['role'], string> = { serve: SERIES.ours, decode: SERIES.ours, prefill: SERIES.vllm, attention: SERIES.sglang, ffn: SERIES.fourth };
const POOL_LABEL: Record<PlanPool['role'], string> = { serve: 'Serving', prefill: 'Prefill', decode: 'Decode', attention: 'Attention', ffn: 'Experts (FFN)' };

export interface PlanView {
  plan: Plan | null;
  loading: boolean;
  error: string | null;
  selected: string | null;
  onSelect: (id: string) => void;
  onRetry: () => void;
  onEdit: () => void;
}

type Kind = 'slo' | 'latency' | 'throughput' | 'cost';
const KIND: Record<Kind, { title: string; point: string }> = {
  slo: { title: 'Best for your service level', point: 'at the busiest load that meets your service level' },
  latency: { title: 'Best for latency', point: 'at 1 user' },
  throughput: { title: 'Best for throughput', point: 'at its highest-throughput load' },
  cost: { title: 'Best for cost', point: 'at its cheapest load' },
};

export function planStep(v: PlanView): HTMLElement {
  if (v.loading && !v.plan) return planSkeleton();
  if (v.error && !v.plan) return h('div', { class: 'card' }, errorState({ title: 'The plan could not be made', body: 'The planner did not answer.', detail: v.error, retry: v.onRetry, compact: true }));
  const p = v.plan!;
  if (!p.candidates.length) {
    return h('div', { class: 'card' }, emptyState({ icon: 'cpu', title: 'No deployment fits', compact: true,
      body: `${p.model.id} needs more memory than ${p.hardware.domain_size} ${p.hardware.gpu} GPUs hold. Try GPUs with more memory.`,
      actions: button({ label: 'Change hardware', icon: 'arrowLeft', onClick: v.onEdit }) }));
  }
  const byId = new Map(p.candidates.map((c) => [c.id, c]));
  const selected = byId.get(v.selected ?? '') ?? byId.get(p.picks.slo ?? '') ?? p.candidates[0];
  const sample = !!p.mock;

  // one card per distinct recommendation; a deployment that wins several categories says so once
  const kinds: Kind[] = ['slo', 'latency', 'throughput', 'cost'];
  const recs: { c: PlanCandidate; kinds: Kind[] }[] = [];
  for (const k of kinds) {
    const id = p.picks[k];
    const c = id ? byId.get(id) : null;
    if (!c) continue;
    const e = recs.find((r) => r.c.id === c.id);
    if (e) e.kinds.push(k);
    else recs.push({ c, kinds: [k] });
  }
  const color = new Map(recs.map((r, i) => [r.c.id, slot(i)]));

  const series: Series[] = recs.map((r) => {
    const healthy = r.c.curve.filter((q) => q.healthy !== false);  // past a predicted cliff is not a place to operate
    return { id: r.c.id, label: `${shortLabel(r.c)}, ${r.c.gpus} GPU${r.c.gpus === 1 ? '' : 's'}`, color: color.get(r.c.id)!, role: 'reference' as const,
      marker: 'dot' as const, line: healthy.length > 1, points: healthy.map((q) => toPt(q, sample)), about: r.c.why };
  });
  const cut = recs.some((r) => r.c.curve.some((q) => q.healthy === false));
  const maxGpus = p.hardware.max_gpus ?? p.hardware.domain_size;
  const sloLine = p.slo.p90_intvty ? { x: p.slo.p90_intvty, label: `Your service level, ${num(p.slo.p90_intvty)} tok/s/user` } : undefined;
  const chartView = h('div');
  const showChart = () => chartView.replaceChildren(paretoChart(series, { height: 380, labelLoads: false, vline: sloLine }));
  const showTable = () => chartView.replaceChildren(curveTable(recs.map((r) => r.c), color));
  showChart();

  return h('div', { class: 'stack gap-3 plan' },
    sample ? banner('warn', 'flask', h('strong', null, 'Sample plan. '), 'The planner service is not available yet, so these figures come from a simplified model in the app. They show how the plan will read; they are not predictions.') : null,
    h('div', { class: 'plan-for' },
      h('div', { class: 'row gap-2 wrap' },
        h('span', { class: 'subtle' }, 'Planned for'),
        h('span', { class: 'medium' }, `${p.model.id.split('/').pop()} on ${p.hardware.gpu}`),
        h('span', { class: 'faint' }, '·'), h('span', null, /^agentx/i.test(p.workload.label) ? 'AgentX coding agents' : p.workload.label.replace(/\s*\(.*\)\s*$/, '')),
        p.slo.p90_intvty ? [h('span', { class: 'faint' }, '·'), h('span', null, `at least ${num(p.slo.p90_intvty)} tok/s/user`)] : null,
        p.slo.p90_ttft ? [h('span', { class: 'faint' }, '·'), h('span', null, `TTFT within ${seconds(p.slo.p90_ttft)}`)] : null,
        h('span', { class: 'faint' }, '·'), h('span', null, maxGpus > p.hardware.domain_size ? `up to ${maxGpus} GPUs, ${p.hardware.domain_size} per ${p.hardware.domain}` : `up to ${maxGpus} GPUs, one ${p.hardware.domain}`),
        p.searched ? [h('span', { class: 'faint' }, '·'), h('span', { class: 'subtle' }, `${int(p.searched)} layouts searched`)] : null),
      button({ label: 'Edit', size: 'sm', variant: 'ghost', onClick: v.onEdit })),
    ...(p.notes ?? []).map((n) => banner('accent', 'info', n[0].toUpperCase() + n.slice(1) + (/[.]$/.test(n) ? '' : '.'))),
    evidenceLine(p),
    !p.picks.slo && (p.slo.p90_intvty || p.slo.p90_ttft) ? banner('bad', 'alertCircle', h('strong', null, 'No deployment meets your service level. '),
      'The closest options are below. Relax the service level, or choose GPUs with more memory bandwidth.') : null,
    h('div', { class: 'rec-grid', role: 'radiogroup', 'aria-label': 'Recommended deployments' },
      recs.map((r) => recCard(r.c, r.kinds, r.c.id === selected.id, color.get(r.c.id)!, sample, () => v.onSelect(r.c.id), p))),
    card({ title: 'Predicted throughput against interactivity', sub: 'Each recommended deployment across load. Up and to the right is better.',
      actions: segmented([{ value: 'chart', label: 'Chart' }, { value: 'table', label: 'Table' }], 'chart', (x) => (x === 'chart' ? showChart() : showTable()), 'Show as'),
      body: h('div', { class: 'stack gap-2' }, legend(series), chartView,
        h('div', { class: 'chart-note' }, sample ? 'Sample curves from the placeholder model.' : 'Predicted by the planner from the model’s structure and the hardware’s rooflines.', ' Throughput counts input and output tokens, as InferenceX does; cost counts output tokens at list price.',
          cut ? ' Loads the planner predicts past a cliff (KV overflow or an unbounded queue) are left off the curves.' : '')) }),
    detail(selected, p, color.get(selected.id) ?? SERIES.muted, sample),
    card({ title: `All deployments considered (${p.candidates.length})`, sub: 'Sorted by total tok/s/GPU at your service level. Select any one to use it instead.',
      body: candidateTable(p, selected.id, v.onSelect, sample), bodyCls: 'flush' }),
    calibration(p),
    p.knowledge?.length ? disclosure(h('span', null, `What earlier runs found (${p.knowledge.length})`), h('ul', { class: 'kb-list' }, p.knowledge.map((k) => h('li', null,
      h('div', null, k.claim), h('div', { class: 'cell-sub' }, [k.kind?.replace(/_/g, ' '), k.confidence ? `${k.confidence} confidence` : '', k.measured_by, k.date].filter(Boolean).join(' · ')))))) : null,
    disclosure(h('span', null, 'Assumptions'), h('ul', { class: 'plain-list t-13 muted' }, p.assumptions.map((a) => h('li', null, a)))));
}

const ENGINE: Record<string, string> = { vllm: 'vLLM', sglang: 'SGLang', 'dynamo-sglang': 'Dynamo + SGLang', 'dynamo-vllm': 'Dynamo + vLLM', trtllm: 'TensorRT-LLM', resin: 'Resin' };
export function engineName(e: string | undefined): string {
  return e ? ENGINE[e] ?? e : '';
}

/** A plain-English name for a layout; the planner's own label stays available as the technical name. */
export function friendlyLabel(c: PlanCandidate): string {
  if (c.pd_ratio) return `Prefill/decode split, ${c.pd_ratio[0]} + ${c.pd_ratio[1]} GPUs`;
  if (c.af_ratio) return `Attention/FFN split, ${c.af_ratio[0]} + ${c.af_ratio[1]} GPUs`;
  const s = c.pools[0];
  const copies = s.engines ?? (s.tp > 1 ? c.gpus / s.tp : c.gpus);
  const core = s.dp_attention > 1 ? `Data-parallel attention with expert parallel ${s.ep}` : s.tp > 1 ? `Tensor parallel ${s.tp}` : 'One GPU per copy';
  return copies > 1 ? `${core}, ${copies} copies` : core;
}

/** The planner's evidence, next to the plan: its error against measured results. */
function evidenceLine(p: Plan): HTMLElement | null {
  const cal = p.calibration;
  if (p.mock || !cal || cal.mape_tput_pct === null) return null;
  const used = (cal.points ?? cal.rows.length) - (cal.collapsed ?? 0);
  const bits = [[cal.mape_tput_pct, 'throughput'], [cal.mape_intvty_pct, 'speed per user'], [cal.mape_ttft_pct, 'TTFT']]
    .filter(([v]) => v !== null && v !== undefined).map(([v, l]) => `${Math.round(Number(v))}% on ${l}`);
  const list = bits.length > 1 ? `${bits.slice(0, -1).join(', ')} and ${bits[bits.length - 1]}` : bits[0] ?? '';
  return h('div', { class: 'evidence' }, statusIcon('gauge', 'neutral', h('span', null,
    `How close these predictions are: checked against ${used} published results on this hardware, they were off by ${list} on average. `)),
    h('a', { href: '#planner-accuracy', class: 'subtle' }, 'Details'));
}

export function shortLabel(c: PlanCandidate): string {
  if (c.pd_ratio) return `Prefill/decode ${c.pd_ratio[0]} + ${c.pd_ratio[1]}`;
  if (c.af_ratio) return `Attention/FFN ${c.af_ratio[0]} + ${c.af_ratio[1]}`;
  const s = c.pools[0];
  if (s.dp_attention > 1) return `DP-attention + EP${s.ep}`;
  if (s.tp > 1) return c.gpus > s.tp ? `TP${s.tp} × ${c.gpus / s.tp}` : `TP${s.tp}`;
  return c.gpus === 1 ? 'Single GPU' : `${c.gpus} replicas`;
}

export function poolText(pl: PlanPool): string {
  const bits = [pl.tp > 1 ? `TP${pl.tp}` : '', pl.pp > 1 ? `PP${pl.pp}` : '', pl.ep > 1 ? `EP${pl.ep}` : '', pl.dp_attention > 1 ? `DP-attention ${pl.dp_attention}` : '', pl.cp > 1 ? `CP${pl.cp}` : ''].filter(Boolean);
  const core = bits.join(' · ') || 'One GPU per copy';
  return pl.engines && pl.engines > 1 ? `${core}, ${pl.engines} copies` : core;
}

const TERM: Record<string, string> = {
  TP: 'Tensor parallel: each layer’s math is split across these GPUs.',
  PP: 'Pipeline parallel: consecutive layers run on different GPUs.',
  EP: 'Expert parallel: the model’s experts are spread across these GPUs.',
  'DP-attention': 'Data-parallel attention: each GPU runs attention for its own users, so their KV cache is never copied.',
  CP: 'Context parallel: one long prompt is split across GPUs.',
  PD: 'Prefill/decode split: prompts are processed on separate GPUs from token generation.',
  AF: 'Attention/FFN split: attention and the experts run on separate GPU pools.',
};

function chips(c: PlanCandidate): HTMLElement {
  const out: HTMLElement[] = [];
  const add = (text: string, key: string) => {
    const t = tag(text, 'term');
    tip(t, TERM[key]);
    out.push(t);
  };
  if (c.engine) {
    const t = tag(engineName(c.engine), 'term');
    tip(t, `Predicted with ${engineName(c.engine)}\u2019s measured efficiency on comparable hardware.`);
    out.push(t);
  }
  if (c.pd_ratio) add(`Prefill/decode ${c.pd_ratio[0]}:${c.pd_ratio[1]}`, 'PD');
  if (c.af_ratio) add(`Attention/FFN ${c.af_ratio[0]}:${c.af_ratio[1]}`, 'AF');
  const seen = new Set<string>();
  for (const pl of c.pools) {
    for (const [k, v] of [['TP', pl.tp], ['PP', pl.pp], ['EP', pl.ep], ['DP-attention', pl.dp_attention], ['CP', pl.cp]] as [string, number][]) {
      if (v <= 1) continue;
      const text = `${c.pools.length > 1 ? `${POOL_LABEL[pl.role]} ` : ''}${k === 'DP-attention' ? `DP-attention ${v}` : `${k}${v}`}`;
      if (!seen.has(text)) { seen.add(text); add(text, k); }
    }
  }
  return h('div', { class: 'row gap-half wrap' }, out);
}

function cardPoint(c: PlanCandidate, kind: Kind, p?: Plan): PlanPoint | null {
  const pp = p?.pick_points?.[kind];
  if (pp && p?.picks[kind] === c.id) return { conc: pp.conc, p90_intvty: pp.intvty_p90, tput_per_gpu: pp.tput_per_gpu, p90_ttft: pp.ttft_p90_s, usd_per_mtok: pp.usd_per_mtok_out };
  if (kind === 'slo') return c.at_slo;
  if (kind === 'latency') return c.curve[0] ?? null;
  if (kind === 'throughput') return c.curve.reduce((a, b) => (b.tput_per_gpu > a.tput_per_gpu ? b : a), c.curve[0]);
  return c.curve.reduce((a, b) => (b.usd_per_mtok < a.usd_per_mtok ? b : a), c.curve[0]);
}

function recCard(c: PlanCandidate, kinds: Kind[], selected: boolean, color: string, sample: boolean, onPick: () => void, p?: Plan): HTMLElement {
  const main = kinds[0];
  const pt = cardPoint(c, main, p);
  const kv = c.kv.tiers.map((t) => `${t.tier === 'hbm' ? 'HBM' : t.tier === 'host' ? 'host memory' : 'SSD'} ${t.gb >= 1000 ? `${num(t.gb / 1000)} TB` : `${int(t.gb)} GB`}`).join(' + ');
  const el = h('button', { type: 'button', role: 'radio', 'aria-checked': String(selected), class: ['rec-card', selected ? 'selected' : ''], onclick: onPick, dataset: { cand: c.id } },
    h('div', { class: 'row between top gap-1' },
      h('div', { class: 'rec-kind' }, h('span', { class: 'legend-swatch', style: { background: color } }), kinds.map((k) => KIND[k].title.replace('Best for ', '')).join(', ').replace(/^/, 'Best for ')),
      h('span', { class: 'row gap-half' }, c.extrapolated ? extrapolatedTag(c.extrapolated) : null, kinds.includes('slo') ? badge('Recommended', 'accent') : null)),
    h('div', { class: 'rec-gpus' }, h('span', { class: 'rec-n' }, int(c.gpus)), h('span', { class: 'rec-unit' }, c.gpus === 1 ? 'GPU' : 'GPUs'), h('span', { class: 'rec-layout' }, friendlyLabel(c))),
    chips(c),
    pt ? h('dl', { class: 'rec-figs' },
      fig('Per GPU', int(pt.tput_per_gpu), 'tok/s'), fig('Per user', num(pt.p90_intvty), 'tok/s'),
      fig('TTFT', seconds(pt.p90_ttft), ''), fig('Cost', usd(pt.usd_per_mtok), 'per M tokens')) : h('div', { class: 'subtle t-13' }, 'Does not meet your service level at any load'),
    h('div', { class: 'rec-point' }, pt ? `Predicted ${KIND[main].point}${main === 'slo' || main === 'throughput' || main === 'cost' ? ` (${pt.conc} users)` : ''}${sample ? ', sample' : ''}. KV: ${kv}.` : `KV: ${kv}.`),
    h('div', { class: 'rec-pick' }, selected ? [icon('checkCircle'), 'Selected'] : 'Select'));
  return el;
}

function fig(label: string, value: string, unit: string): HTMLElement[] {
  return [h('div', { class: 'rec-fig' }, h('dt', null, label), h('dd', null, h('span', { class: 'num strong' }, value), unit ? h('span', { class: 'subtle' }, ` ${unit}`) : null))];
}

function toPt(q: PlanPoint, sample: boolean): Pt {
  return { conc: q.conc, x: q.p90_intvty, y: q.tput_per_gpu, ttft: q.p90_ttft, mode: 'predicted', sample, t: null, tag: null, engine: null, round: null, requests: null, valid: true, runId: null, appId: null, commit: null };
}

function detail(c: PlanCandidate, p: Plan, color: string, sample: boolean): HTMLElement {
  const m = c.memory_per_gpu;
  const free = Math.max(0, m.total_gb - m.weights_gb - m.kv_gb - m.working_gb);
  const seg = (v: number, col: string, label: string) => {
    const s = h('span', { style: { width: `${(v / m.total_gb) * 100}%`, background: col } });
    tip(s, `${label}: ${num(v)} GB`);
    return s;
  };
  const PHASE: Record<string, string> = { prefill: 'Prefill', decode: 'Decode', communication: 'Communication' };
  return card({
    title: h('span', { class: 'row gap-1' }, h('span', { class: 'legend-swatch', style: { background: color } }), `Why ${c.gpus} GPUs: ${friendlyLabel(c).toLowerCase()}`),
    sub: sample ? 'Sample reasoning from the placeholder model' : h('span', null, 'What limits each phase, and how this layout answers it. Planner name: ', h('span', { class: 'mono' }, c.label)),
    body: h('div', { class: 'grid cols-2 plan-detail' },
      h('div', { class: 'stack gap-3' },
        c.extrapolated ? banner('warn', 'alert', h('strong', null, 'Extrapolated. '), `${c.extrapolated}. This prediction comes from the model alone; no measurement backs it yet.`) : null,
        h('p', { class: 'why' }, c.why),
        h('div', { class: 'stack gap-1' }, h('div', { class: 'stat-label' }, 'What limits each phase'),
          h('ul', { class: 'binding' }, c.binding.map((b) => h('li', null,
            h('div', { class: 'row between' }, h('span', null, h('span', { class: 'medium' }, PHASE[b.phase] ?? b.phase), h('span', { class: 'subtle' }, ` · ${b.resource}`)),
              h('span', { class: 'num subtle' }, b.phase === 'prefill' ? '' : `${Math.round(b.share * 100)}% of a step`)),
            b.phase === 'prefill' ? null : h('div', { class: 'meter thin' }, h('div', { class: 'meter-fill', style: { width: `${Math.round(b.share * 100)}%` } })),
            h('div', { class: 'cell-sub' }, b.detail))))),
        c.tradeoffs.length ? h('div', { class: 'stack gap-half' }, h('div', { class: 'stat-label' }, 'Trade-offs'), h('ul', { class: 'plain-list t-13 muted' }, c.tradeoffs.map((t) => h('li', null, t)))) : null),
      h('div', { class: 'stack gap-3' },
        h('div', { class: 'stack gap-1' }, h('div', { class: 'stat-label' }, `Layout on ${c.gpus} ${p.hardware.gpu}`),
          gpuMap(c), h('div', { class: 'stack gap-half' }, c.pools.map((pl) => h('div', { class: 'row gap-1 t-13' },
            h('span', { class: 'legend-swatch', style: { background: POOL_COLOR[pl.role] } }), h('span', { class: 'medium' }, `${POOL_LABEL[pl.role]}`),
            h('span', { class: 'subtle' }, `${pl.gpus} GPU${pl.gpus === 1 ? '' : 's'}, ${poolText(pl)}`))))),
        h('div', { class: 'stack gap-1' }, h('div', { class: 'row between' }, h('span', { class: 'stat-label' }, 'Memory per GPU'), h('span', { class: 'num t-13' }, `${num(m.total_gb)} GB`)),
          h('div', { class: 'segbar mem-bar' }, seg(m.weights_gb, MEMORY.weights, 'Weights'), seg(m.working_gb, MEMORY.working, 'Working memory'), seg(m.kv_gb, MEMORY.kv, 'KV cache'), seg(free, MEMORY.reserve, 'Reserve')),
          h('div', { class: 'legend' }, ...[['Weights', MEMORY.weights, m.weights_gb], ['Working', MEMORY.working, m.working_gb], ['KV cache', MEMORY.kv, m.kv_gb]].map(([l, col, v]) =>
            h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: String(col) } }), `${l} `, h('span', { class: 'num' }, `${num(Number(v))} GB`))))),
        h('div', { class: 'stack gap-1' }, h('div', { class: 'stat-label' }, 'KV cache tiers'),
          h('ul', { class: 'plain-list t-13' }, c.kv.tiers.map((t) => h('li', { class: 'row between' },
            h('span', null, t.tier === 'hbm' ? 'GPU memory (HBM)' : t.tier === 'host' ? 'Host memory' : 'SSD'),
            h('span', { class: 'num' }, `${t.gb >= 1000 ? `${num(t.gb / 1000)} TB` : `${int(t.gb)} GB`}${t.tokens ? ` · ${tokens(t.tokens)}` : ''}`)))),
          c.kv.sessions_at_context !== null ? h('div', { class: 'cell-sub' }, `${int(c.kv.sessions_at_context)} full-length sessions fit in GPU memory at once.`) : null))),
  });
}

function gpuMap(c: PlanCandidate): HTMLElement {
  const cells: HTMLElement[] = [];
  for (const pl of c.pools) for (let i = 0; i < pl.gpus; i++) cells.push(h('span', { class: 'gpu-cell', style: { background: POOL_COLOR[pl.role] }, title: POOL_LABEL[pl.role] }));
  return h('div', { class: ['gpu-map', c.gpus > 36 ? 'dense' : ''], role: 'img', 'aria-label': c.pools.map((pl) => `${pl.gpus} ${POOL_LABEL[pl.role]}`).join(', ') }, cells);
}

const SHOWN = 10;
let showAll = false;

function candidateTable(p: Plan, selectedId: string, onSelect: (id: string) => void, sample: boolean): HTMLElement {
  const selIdx = p.candidates.findIndex((c) => c.id === selectedId);
  const list = showAll ? p.candidates : p.candidates.filter((_, i) => i < SHOWN || i === selIdx);
  const rows = list.map((c) => {
    const pt = c.at_slo;
    const tr = h('tr', { class: ['clickable', c.id === selectedId ? 'selected-row' : ''], tabindex: 0, 'aria-selected': String(c.id === selectedId), dataset: { cand: c.id } },
      h('td', null, h('div', { class: 'row gap-1' }, h('span', { class: ['radio-dot', c.id === selectedId ? 'on' : ''] }),
        h('div', { class: 'stack gap-half' }, h('span', { class: 'row gap-half' }, h('span', { class: 'cell-title' }, friendlyLabel(c)), c.engine ? h('span', { class: 'tag' }, engineName(c.engine)) : null, c.extrapolated ? extrapolatedTag(c.extrapolated) : null),
          h('span', { class: 'cell-sub' }, c.pools.map((pl) => `${POOL_LABEL[pl.role]}: ${poolText(pl)}`).join('; '))))),
      h('td', { class: 'num' }, int(c.gpus)),
      h('td', { class: 'num' }, pt ? int(pt.tput_per_gpu) : none()),
      h('td', { class: 'num' }, pt ? num(pt.p90_intvty) : none()),
      h('td', { class: 'num' }, pt ? seconds(pt.p90_ttft) : none()),
      h('td', { class: 'num' }, pt ? usd(pt.usd_per_mtok) : none()),
      h('td', null, c.meets_slo ? statusIcon('checkCircle', 'good', 'Meets') : statusIcon('xCircle', 'bad', 'Misses')),
      h('td', { class: 'subtle nowrap' }, c.binding.find((b) => b.phase === 'decode')?.resource ?? ''));
    tr.addEventListener('click', () => onSelect(c.id));
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(c.id); } });
    return tr;
  });
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact cand-table' },
    h('thead', null,
      h('tr', { class: 'group-row' }, h('th', null), h('th', null), h('th', { class: 'num', colspan: 4 }, `At your service level${sample ? ' (sample)' : ''}`), h('th', null), h('th', null)),
      h('tr', null, h('th', null, 'Deployment'), h('th', { class: 'num' }, 'GPUs'), h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity, tok/s/user'),
        h('th', { class: 'num' }, 'TTFT'), h('th', { class: 'num' }, '$ per M tokens'), h('th', null, 'Service level'), h('th', null, 'Decode is limited by'))),
    h('tbody', null, rows)),
    p.candidates.length > SHOWN ? h('div', { class: 'list-more' }, button({ label: showAll ? 'Show the top 10' : `Show all ${p.candidates.length}`, size: 'sm', variant: 'ghost',
      onClick: () => { showAll = !showAll; onSelect(selectedId); } })) : null);
}

function extrapolatedTag(why: string): HTMLElement {
  return tag('Extrapolated', 'tag-sim', `Outside the measured data: ${why}`);
}

function tokens(n: number): string {
  return n >= 1e9 ? `${num(n / 1e9)}B tokens` : n >= 1e6 ? `${num(n / 1e6)}M tokens` : `${int(n)} tokens`;
}

function none(): HTMLElement {
  return h('span', { class: 'faint', 'aria-label': 'not reached' }, '–');
}

function curveTable(cs: PlanCandidate[], color: Map<string, string>): HTMLElement {
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
    h('thead', null, h('tr', null, h('th', null, 'Deployment'), h('th', { class: 'num' }, 'Load, users'), h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity, tok/s/user'),
      h('th', { class: 'num' }, 'TTFT, p90'), h('th', { class: 'num' }, '$ per M tokens'), h('th', null, ''))),
    h('tbody', null, cs.flatMap((c) => c.curve.map((q) => h('tr', null,
      h('td', null, h('span', { class: 'row gap-half' }, h('span', { class: 'legend-dot', style: { background: color.get(c.id) } }), `${shortLabel(c)}, ${c.gpus} GPUs`)),
      h('td', { class: 'num' }, int(q.conc)), h('td', { class: 'num' }, int(q.tput_per_gpu)), h('td', { class: 'num' }, num(q.p90_intvty)),
      h('td', { class: 'num' }, seconds(q.p90_ttft)), h('td', { class: 'num' }, usd(q.usd_per_mtok)),
      h('td', null, q.healthy === false ? h('span', { class: 'bad-text t-13' }, q.note || 'Past a predicted cliff') : null)))))));
}

function calibration(p: Plan): HTMLElement {
  if (p.mock) {
    // never show an error figure from the sample planner: it would read as a real accuracy claim
    return card({ title: 'How accurate is the planner', body: h('div', { class: 'subtle' }, statusIcon('info', 'neutral',
      'Calibration against InferenceX\u2019s published results appears when the planner service is live.')) });
  }
  const cal = p.calibration;
  if (!cal || !cal.rows.length) {
    return card({ title: 'How accurate is the planner', body: h('div', { class: 'subtle' }, 'No measured results exist yet for this model on this hardware, so the prediction error can’t be shown. It appears once a run measures the deployment.') });
  }
  const err = (v: number | null | undefined, counted: boolean) => (v === null || v === undefined ? none()
    : h('span', { class: ['num', !counted ? 'faint' : Math.abs(v) <= 10 ? '' : Math.abs(v) <= 25 ? 'warn-text' : 'bad-text'] }, signedPct(v)));
  const rows = calShowAll ? cal.rows : cal.rows.slice(0, 10);
  const stat = (label: string, mean: number | null | undefined, median: number | null | undefined) => (mean === null || mean === undefined ? null
    : h('span', null, h('span', { class: 'num strong' }, `${num(mean)}%`), h('span', { class: 'subtle' }, ` ${label}${median !== null && median !== undefined ? ` (median ${num(median)}%)` : ''}`)));
  return card({
    id: 'planner-accuracy',
    title: 'How accurate is the planner',
    sub: `Predicted against measured results: ${cal.source}`,
    actions: h('div', { class: 'row gap-2 t-13 wrap' }, h('span', { class: 'subtle' }, 'Mean error'), stat('throughput', cal.mape_tput_pct, cal.median_tput_pct),
      stat('interactivity', cal.mape_intvty_pct, cal.median_intvty_pct), stat('TTFT', cal.mape_ttft_pct, null)),
    bodyCls: 'flush',
    body: h('div', null,
      h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
        h('thead', null,
          h('tr', { class: 'group-row' }, h('th', null), h('th', null), h('th', { class: 'num', colspan: 3 }, 'Total tok/s/GPU'), h('th', { class: 'num', colspan: 3 }, 'Interactivity, tok/s/user'), h('th', { class: 'num' }, 'TTFT')),
          h('tr', null, h('th', null, 'Measured deployment'), h('th', { class: 'num' }, 'Load, users'), h('th', { class: 'num' }, 'Measured'), h('th', { class: 'num' }, 'Predicted'), h('th', { class: 'num' }, 'Error'),
            h('th', { class: 'num' }, 'Measured'), h('th', { class: 'num' }, 'Predicted'), h('th', { class: 'num' }, 'Error'), h('th', { class: 'num' }, 'Error'))),
        h('tbody', null, rows.map((r) => {
          const counted = r.healthy !== false;
          return h('tr', null,
            h('td', null, h('span', { class: 'row gap-half' }, r.label, counted ? null : tag('Collapsed', '', 'The published run lost its prefix cache or queued without bound. The planner does not predict collapse, so this row is not counted in the mean errors.'))),
            h('td', { class: 'num' }, int(r.conc)),
            h('td', { class: 'num' }, int(r.measured.tput_per_gpu)), h('td', { class: 'num' }, int(r.predicted.tput_per_gpu)), h('td', { class: 'num' }, err(r.err_tput_pct, counted)),
            h('td', { class: 'num' }, num(r.measured.p90_intvty)), h('td', { class: 'num' }, num(r.predicted.p90_intvty)), h('td', { class: 'num' }, err(r.err_intvty_pct, counted)),
            h('td', { class: 'num' }, err(r.err_ttft_pct, counted)));
        })))),
      cal.rows.length > 10 ? h('div', { class: 'list-more' }, button({ label: calShowAll ? 'Show the first 10' : `Show all ${cal.rows.length}`, size: 'sm', variant: 'ghost',
        onClick: (e) => { calShowAll = !calShowAll; const host = (e.currentTarget as HTMLElement).closest('#planner-accuracy'); host?.replaceWith(calibration(p)); } })) : null,
      cal.note ? h('div', { class: 'card-foot' }, cal.note) : null),
  });
}

let calShowAll = false;

function planSkeleton(): HTMLElement {
  const c = () => h('div', { class: 'rec-card', 'aria-hidden': 'true' }, skel(120, 12), skel(80, 32, { marginTop: '8px' }), skel('90%', 12, { marginTop: '12px' }), skel('100%', 64, { marginTop: '12px' }));
  return h('div', { class: 'stack gap-3', role: 'status', 'aria-label': 'Planning' },
    h('div', { class: 'row gap-1 subtle' }, h('div', { class: 'spinner' }), 'Working out the deployment from the model and the hardware'),
    h('div', { class: 'rec-grid' }, c(), c(), c(), c()), h('div', { class: 'card card-body' }, skel('100%', 320)));
}
