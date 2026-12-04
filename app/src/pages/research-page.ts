// The research view (/models/:slug, and the landing page): the autoresearcher's own page for one model on its
// hardware, top to bottom: the goal and where we stand per load against vLLM, what is being tested now, what needs
// you, the experiment log, where the speed is against the hardware's floor with the next levers, and whether it can
// ship. Data: GET /api/app/research/<slug> (the bench lane's assembler) when it exists, else
// GET /api/app/models/<slug>/research (arc/model_research.py, the same shape). Plain words; record ids behind Details.
import { PRODUCT } from '../config';
import { h, s } from '../dom';
import { int, num } from '../format';
import type { Params } from '../router';
import { link } from '../ui';
import { modelTabs } from './deployments-page';
import { clock } from './model-page';

interface Src { label: string; path: string; line?: number }
interface Row { users: number; ours: { tok_s_per_gpu: number; setting?: string } | null;
  vllm: { tok_s_per_gpu: number; kind?: string | null; published?: { config?: string; date?: string; source?: string; run_url?: string; record?: string } } | null; ratio: number | null; ok: boolean | null; measuring?: string | null }
interface R {
  model: string; slug: string; gpu?: string | null; count?: number | null; errors?: Record<string, string>;
  goal: { sentence: string; loads: number[]; sources?: Src[] };
  loads: { reference_note?: string | null; reference_kind?: string | null; rows: Row[]; worst: { users: number; ratio: number } | null; series: { t: number; worst_ratio: number; users?: number; loads_compared?: number }[]; setting_label?: string | null; sources?: Src[] };
  now_testing: { hypotheses: { id: string; hypothesis: string; prediction: string | null; resolves_when: string | null; since: string | number | null; lane?: string | null; source?: string }[];
    agents: { who: string; on: string; since: number | string | null; state: string; gpus: number | null; held_h?: number | null }[]; sources?: Src[] };
  experiments: { items: { when: string | number | null; title?: string; effect_words?: string | null; hypothesis: string; prediction: string | null; result: string | null; verdict: string;
    effect: Record<string, unknown> | null; lane?: string | null; sources?: Src[] }[] };
  headroom: { step: { context: number; kernel_ms: number; bytes_floor_ms: number; kernels?: number } | null; by_cause: { cause: string; ms: number; share: number }[];
    sites?: { site: string; ms: number }[]; levers: { lever: string; predicted_gain_pct: number | null; predicted_gain_ms?: number | null; gain_words?: string | null; status: string | null; rank: number; source?: string }[]; sources?: Src[] };
  needs_you: { items: { kind: string; title: string; since: string | number | null; what_to_do: string; href?: string; command?: string; source?: string }[] };
  ship: { launchable: boolean; status: string; blockers: { kind: string; what: string }[]; setting_label?: string | null };
  endpoint?: { serving?: boolean; live?: boolean };
  speed_of_light?: { rows: Sol[]; generated?: string | null; source: string } | null;
}
interface Sol { phase: string; layout: string; users: number | null; prompt_tokens: number | null; bound_ms: number; measured_ms: number | null; measured_how: string | null;
  binds: string | null; gap_x: number | null; source: string | null; ours: boolean }

const t2s = (t: string | number | null | undefined) => (t == null ? '' : typeof t === 'number' ? clock(t) : /^\d{4}-\d\d-\d\d$/.test(t) ? new Date(`${t}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : clock(Date.parse(t) / 1000));
const users = (n: number) => `${n} user${n === 1 ? '' : 's'}`;
const details = (summary: string, ...body: (HTMLElement | null)[]) => h('details', { class: 'fx-src' }, h('summary', null, summary), h('div', { class: 'fx-src-b' }, ...body));
const srcList = (xs: Src[] | undefined) => (xs?.length ? h('ul', { class: 'fx-src-list' }, ...xs.map((x) => h('li', null, `${x.label}: `, h('span', { class: 'fx-addr' }, `${x.path}${x.line ? `, record ${x.line}` : ''}`)))) : null);

export function researchPage(root: HTMLElement, params: Params): () => void {
  const slug = params.slug ?? 'inkling-2-mini';
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, modelTabs(slug, 'results'), h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  const get = async (): Promise<R> => {
    const b = await fetch(`/api/app/models/${encodeURIComponent(slug)}/research`);
    if (!b.ok) throw Object.assign(new Error(String(b.status)), { status: b.status });
    return b.json();
  };
  const load = () => get().then((d) => {
    if (!alive) return;
    const now = JSON.stringify([d.loads.rows, d.now_testing, d.experiments.items.length, d.needs_you.items.length, d.ship]);
    if (now !== sig) { sig = now; document.title = `${d.model.split('/').pop()} research · ${PRODUCT.name}`; page.replaceChildren(h('div', { class: 'fx-wrap fx-research' }, modelTabs(slug, 'results'), ...view(d))); }
    timer = window.setTimeout(load, 30_000);
  }).catch((e) => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, modelTabs(slug, 'results'), h('p', { class: 'fx-lede' }, (e as { status?: number }).status === 404 ? `No model called ${slug}.` : 'The research could not be loaded. It will be retried in half a minute.')));
    timer = window.setTimeout(load, 30_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

function view(d: R): HTMLElement[] {
  const name = d.model.split('/').pop() ?? d.model, hw = d.gpu ? `${d.count ?? 1}× ${d.gpu}` : '';
  const rows = d.loads.rows, measured = rows.filter((r) => r.ratio != null), met = measured.filter((r) => r.ok);
  const finding = d.now_testing.hypotheses[0] ?? null;
  const stage = (id: string, tag: string, title: string, sub: string, ...body: (HTMLElement | null)[]) =>
    h('section', { class: 'fx-sec fx-in fx-stage-sec', id }, h('div', { class: 'fx-stage-tag' }, tag), h('h2', null, title), h('p', { class: 'fx-sub' }, sub), ...body);
  const out: HTMLElement[] = [];

  // the goal, and where we stand
  out.push(h('section', { class: 'fx-hero fx-in', id: 'goal' }, h('div', { class: 'fx-eyebrow' }, [name, hw, 'Research'].filter(Boolean).join(' · ')),
    h('h1', { class: 'fx-goal' }, d.goal.sentence),
    h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-1' }, measured.length ? `Met at ${met.length} of ${measured.length} measured loads.` : d.loads.reference_note ? 'No valid vLLM load to compare with yet.' : 'No load measured on both engines yet.'),
      d.loads.worst && d.loads.worst.ratio < 1 ? h('span', { class: 'fx-lede-2' }, ` Furthest behind: ${d.loads.worst.ratio.toFixed(2)}× vLLM at ${users(d.loads.worst.users)}.`) : null,
      d.loads.reference_note ? h('span', { class: 'fx-lede-2' }, ` The ${d.loads.reference_note}.`) : null)));

  // needs you: only what the owner can do
  if (d.needs_you.items.length) out.push(h('section', { class: 'fx-sec fx-in', id: 'needs' }, h('h2', null, 'Needs you'),
    h('ul', { class: 'fx-needs' }, ...d.needs_you.items.map((n) => h('li', null, h('div', { class: 'fx-needs-t' }, n.title), h('div', { class: 'fx-needs-s' }, `${n.what_to_do}${n.since ? ` · since ${t2s(n.since)}` : ''}`),
      n.command ? h('code', { class: 'fx-needs-c' }, n.command) : null, n.href ? link(n.href, 'Open') : null)))));

  // v0: it runs, and the fixed benchmark per load against vLLM
  const lat = (v: number | null | undefined, unit: 's' | 'tok') => (v == null ? '—' : unit === 's' ? `${num(v)} s` : `${num(v)}`);
  out.push(stage('v0', 'v0', 'The fixed benchmark, per load', `InferenceX AgentX on ${hw || 'the same GPUs'}, ours against ${d.loads.reference_kind === 'published' ? 'vLLM’s published InferenceX numbers on the same setup' : 'vLLM run by us on the same setup'}.`,
    h('div', { class: 'fx-stand' }, standChart(rows, d.loads.setting_label ?? null, d.loads.reference_kind === 'published')),
    finding ? h('p', { class: 'fx-note' }, `Measured on the engine with the open correctness finding; the loads are re-measured once the fix lands.`) : null,
    h('table', { class: 'fx-table fx-v0' }, h('thead', null, h('tr', null, ...['Users', 'Ours, tok/s/GPU', 'vLLM', 'Ratio', 'First token p90, ours / vLLM', 'Tokens per second per user p90, ours / vLLM'].map((x) => h('th', null, x)))),
      h('tbody', null, ...rows.map((r) => { const l = (r as Row & { latency?: { ours_ttft_s: number | null; ours_user_tok_s: number | null; vllm_ttft_s: number | null; vllm_user_tok_s: number | null } }).latency;
        return h('tr', { dataset: { users: String(r.users) } }, h('td', null, String(r.users)), h('td', null, r.ours ? int(r.ours.tok_s_per_gpu) : '—'), h('td', null, r.vllm ? int(r.vllm.tok_s_per_gpu) : '—'),
          h('td', null, r.ratio != null ? `${r.ratio.toFixed(2)}×` : '—'), h('td', null, `${lat(l?.ours_ttft_s, 's')} / ${lat(l?.vllm_ttft_s, 's')}`), h('td', null, `${lat(l?.ours_user_tok_s, 'tok')} / ${lat(l?.vllm_user_tok_s, 'tok')}`)); }))),
    details('Sources', srcList([...(d.goal.sources ?? []), ...(d.loads.sources ?? []),
      ...rows.filter((r) => r.vllm?.published).map((r) => ({ label: `vLLM at ${users(r.users)}, InferenceX published`, path: `${r.vllm!.published!.config ?? ''}, ${r.vllm!.published!.date ?? ''}: ${r.vllm!.published!.run_url ?? r.vllm!.published!.source ?? ''}` }))]))));

  // v0.5: the hardware's limits and the layouts
  if (d.speed_of_light?.rows.length) { const sl = speedOfLight(d.speed_of_light); sl.id = 'v0.5'; sl.classList.add('fx-stage-sec');
    sl.prepend(h('div', { class: 'fx-stage-tag' }, 'v0.5')); out.push(sl); }

  // v1: profiles and gaps per scenario
  const sc = (d as R & { scenarios?: { context: number; kernel_ms: number; bytes_floor_ms: number; kernels: number; by_cause: { cause: string; ms: number; share: number }[]; sites: { site: string; ms: number }[] }[] }).scenarios ?? [];
  out.push(stage('v1', 'v1', 'Profiles and gaps', sc.length ? 'Where one decode step’s time goes, per scenario, against what the GPU needs at its full memory rate.' : 'No profile of this model and hardware is recorded yet.',
    ...sc.map((c) => h('div', { class: 'fx-scn' }, h('h3', null, `${users((c as { users?: number }).users ?? 1)}, ${int(c.context)} tokens of history: ${num(c.kernel_ms)} ms per step${c.bytes_floor_ms ? ` against ${num(c.bytes_floor_ms)} ms (${(c.kernel_ms / c.bytes_floor_ms).toFixed(1)}×)` : ''}`),
      causeBar(c.by_cause, c.kernel_ms),
      details(`By site (${c.sites.length})`, h('ul', { class: 'fx-src-list' }, ...c.sites.map((x) => h('li', null, `${x.site}: ${num(x.ms)} ms`)))))),
    sc.length ? details('Sources', srcList(d.headroom.sources)) : null));

  // v2: kernel experiments, kept and rejected with their effect
  const items = d.experiments.items;
  const word: Record<string, string> = { kept: 'Kept', rejected: 'Rejected', open: 'Open', measured: 'Measured' };
  out.push(stage('v2', 'v2', 'Kernel experiments', `${items.filter((x) => x.verdict === 'kept').length} kept, ${items.filter((x) => x.verdict === 'rejected').length} rejected, ${items.filter((x) => x.verdict === 'open').length} open, newest first.`,
    h('ol', { class: 'fx-log' }, ...items.slice(0, 30).map((x) => h('li', { class: `fx-log-i is-${x.verdict}` },
      h('span', { class: 'fx-log-v' }, word[x.verdict] ?? x.verdict), h('div', { class: 'fx-log-b' }, h('div', { class: 'fx-log-t' }, x.title ?? x.hypothesis.slice(0, 160)),
        x.effect_words !== undefined ? (x.effect_words ? h('div', { class: 'fx-log-e' }, x.effect_words) : null) : effectLine(x.effect),
        details('Details', h('p', { class: 'fx-small' }, x.hypothesis), x.result ? h('p', { class: 'fx-small' }, x.result) : null, srcList(x.sources))),
      h('span', { class: 'fx-log-d' }, t2s(x.when))))),
    items.length > 30 ? h('p', { class: 'fx-small' }, `${items.length - 30} older entries not shown.`) : null));

  // v3: overheads: the fixed cost per kernel, and the levers against it
  const hr = d.headroom, deep = sc[sc.length - 1];
  const fixed = deep?.by_cause.find((c) => /fixed cost per kernel/.test(c.cause));
  out.push(stage('v3', 'v3', 'Overheads', fixed && deep ? `A fixed cost per kernel takes ${num(fixed.ms)} ms of each ${num(deep.kernel_ms)} ms decode step (${Math.round(100 * fixed.ms / deep.kernel_ms)}%): ${int(deep.kernels)} kernels at about ${num(fixed.ms * 1000 / deep.kernels)} µs each.` : 'No overhead measurement is recorded yet.',
    hr.levers.length ? h('div', { class: 'fx-levers' }, h('h3', null, 'Next levers'), h('ol', null, ...hr.levers.map((l) => h('li', null, h('span', { class: 'fx-lever-n' }, l.lever),
      h('span', { class: 'fx-lever-g' }, l.gain_words ?? (l.predicted_gain_pct != null ? `about ${num(l.predicted_gain_pct)}% of the step` : 'gain not predicted yet')), h('span', { class: 'fx-lever-s' }, l.status ?? ''))))) : null));

  // v4: continuous: what is being tested and what runs now
  out.push(stage('v4', 'v4', 'Now', 'What is being tested, and what runs on the GPUs for this model right now.',
    finding ? h('div', { class: 'fx-hyp' }, h('p', { class: 'fx-hyp-t' }, finding.hypothesis),
      h('dl', { class: 'fx-launch-dl' }, h('dt', null, 'Prediction'), h('dd', null, finding.prediction ?? 'not recorded'), h('dt', null, 'Resolves'), h('dd', null, finding.resolves_when ?? 'not recorded'),
        h('dt', null, 'Since'), h('dd', null, t2s(finding.since)))) : null,
    d.now_testing.agents.length ? h('ul', { class: 'fx-agents-now' }, ...d.now_testing.agents.map((a) => h('li', null, h('span', { class: `fx-ver-dot ${a.state === 'running' ? 'is-on' : ''}`, 'aria-hidden': 'true' }),
      h('b', null, a.who), ` ${a.state === 'queued' ? 'waits for a GPU for' : 'is on'} ${a.on}${a.gpus ? `, ${a.gpus} GPU${a.gpus === 1 ? '' : 's'}` : ''}`,
      a.held_h != null ? h('span', { class: 'fx-small' }, ` · for ${a.held_h < 1 ? `${Math.round(a.held_h * 60)} min` : `${num(a.held_h)} h`}`) : null)))
      : h('p', { class: 'fx-small' }, 'Nothing runs on a GPU for this model right now.')));

  // ship: quality as one line, and exactly what blocks
  const q = (d as R & { quality?: { passes: boolean | null; line: string; title?: string } }).quality;
  out.push(h('section', { class: 'fx-sec fx-in', id: 'ship' }, h('div', { class: `fx-ship ${d.ship.launchable ? 'is-ready' : ''}` },
    h('h2', null, d.ship.launchable ? 'Ready to deploy' : 'Not ready to deploy'),
    q ? h('p', { class: 'fx-ship-q' }, q.line) : null,
    d.ship.launchable ? h('p', null, `${d.ship.setting_label ?? 'The best setting'} meets the goal at every load.`)
      : h('ul', null, ...d.ship.blockers.map((b) => h('li', null, b.what))),
    h('p', { class: 'fx-small' }, d.endpoint?.serving ? `The private endpoint serves ${d.ship.setting_label ?? 'a test version'} as a private test. ` : '', link(`/models/${d.slug}/deployments`, d.ship.launchable ? 'Deploy' : 'Deployments')))));
  return out;
}

function effectLine(e: Record<string, unknown> | null): HTMLElement | null {
  if (!e) return null;
  const v = e.value as number | undefined, b = e.baseline as number | undefined, pct = e.delta_pct as number | undefined;
  const txt = [e.metric ? String(e.metric) : null, v != null && b != null ? `${num(b)} → ${num(v)}` : null, pct != null ? `${pct > 0 ? '+' : ''}${num(pct)}%` : null].filter(Boolean).join(': ');
  return txt ? h('div', { class: 'fx-log-e' }, txt) : null;
}

/** Ours against vLLM at each load: a pair of bars per load on one scale, the ratio above, "not measured" in place. */
function standChart(rows: Row[], label: string | null, published = false): HTMLElement {
  const max = Math.max(1, ...rows.flatMap((r) => [r.ours?.tok_s_per_gpu ?? 0, r.vllm?.tok_s_per_gpu ?? 0]));
  return h('figure', { class: 'fx-standc', 'aria-label': 'Throughput per GPU at each load, ours against vLLM' },
    h('div', { class: 'fx-standc-plot' }, ...rows.map((r) => h('div', { class: `fx-standc-col ${r.ok === false ? 'is-behind' : r.ok ? 'is-ahead' : 'is-none'}`, dataset: { users: String(r.users) } },
      h('div', { class: 'fx-standc-r' }, r.ratio != null ? `${r.ratio.toFixed(2)}\u00d7` : r.measuring ? (r.measuring === 'queued' ? 'queued' : 'measuring') : r.ours && !r.vllm ? 'no valid vLLM load' : 'not measured'),
      h('div', { class: 'fx-standc-bars' }, h('i', { class: 'is-ours', style: `--h:${(100 * (r.ours?.tok_s_per_gpu ?? 0)) / max}%`, title: r.ours ? `ours ${int(r.ours.tok_s_per_gpu)} tok/s/GPU` : 'ours not measured' }),
        h('i', { class: 'is-ref', style: `--h:${(100 * (r.vllm?.tok_s_per_gpu ?? 0)) / max}%`, title: r.vllm ? `vLLM ${int(r.vllm.tok_s_per_gpu)} tok/s/GPU` : 'vLLM not measured' })),
      h('div', { class: 'fx-standc-k' }, users(r.users))))),
    h('figcaption', null, h('span', { class: 'fx-lg-ours' }, label ? `Ours (${label})` : 'Ours'), h('span', { class: 'fx-lg-ref' }, published ? 'vLLM (InferenceX published)' : 'vLLM'), h('span', null, 'total tokens per second per GPU')));
}

/** The furthest-behind load's ratio over time: a step line against the 1.0 line (the goal). */
export function progress(series: R['loads']['series']): HTMLElement {
  if (series.length < 2) return h('div', { class: 'fx-prog' }, h('p', { class: 'fx-small' }, 'Progress shows once two loads are measured.'));
  const W = 320, H = 140, t0 = series[0].t, t1 = series[series.length - 1].t || t0 + 1;
  const ys = series.map((p) => p.worst_ratio), lo = Math.min(0.6, ...ys), hi = Math.max(1.2, ...ys);
  const x = (t: number) => 8 + ((t - t0) / Math.max(1, t1 - t0)) * (W - 16), y = (v: number) => H - 18 - ((v - lo) / (hi - lo)) * (H - 30);
  let d = `M ${x(series[0].t)} ${y(series[0].worst_ratio)}`;
  for (let i = 1; i < series.length; i++) d += ` H ${x(series[i].t)} V ${y(series[i].worst_ratio)}`;
  const last = series[series.length - 1];
  return h('div', { class: 'fx-prog' }, h('div', { class: 'fx-prog-h' }, 'Furthest-behind load, over time'),
    s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'fx-prog-svg', role: 'img', 'aria-label': `Furthest-behind load ratio over time, now ${last.worst_ratio.toFixed(2)}` },
      s('line', { x1: 8, x2: W - 8, y1: y(1), y2: y(1), class: 'fx-prog-goal' }),
      s('text', { x: W - 8, y: y(1) - 4, 'text-anchor': 'end', class: 'fx-prog-lbl' }, 'vLLM'),
      s('path', { d, class: 'fx-prog-line' }),
      s('circle', { cx: x(last.t), cy: y(last.worst_ratio), r: 4, class: 'fx-prog-dot' }),
      s('text', { x: 8, y: H - 4, class: 'fx-prog-lbl' }, clock(t0)), s('text', { x: W - 8, y: H - 4, 'text-anchor': 'end', class: 'fx-prog-lbl' }, clock(t1))),
    h('div', { class: 'fx-small' }, `Now ${last.worst_ratio.toFixed(2)}×${last.users ? ` at ${users(last.users)}` : ''}${last.loads_compared ? `, over ${last.loads_compared} loads` : ''}.`));
}

/** The step's time by cause, one stacked bar against the floor. */
function causeBar(causes: { cause: string; ms: number; share: number }[], total: number): HTMLElement {
  const tones = ['is-floor', 'is-rate', 'is-launch', 'is-rest'];
  return h('div', { class: 'fx-cause' },
    h('div', { class: 'fx-cause-bar' }, ...causes.map((c, i) => h('i', { class: tones[i] ?? 'is-rest', style: `--w:${(100 * c.ms) / total}%`, title: `${c.cause}: ${num(c.ms)} ms` }))),
    h('ul', { class: 'fx-cause-k' }, ...causes.map((c, i) => h('li', null, h('span', { class: `fx-cause-sw ${tones[i] ?? 'is-rest'}`, 'aria-hidden': 'true' }), h('b', null, `${num(c.ms)} ms`), ` ${c.cause}`))));
}

/** Each step's hardware bound against its measured time: decode per load, prompt reading per prompt size; ours first,
 *  the other layouts behind a disclosure. A row not measured says so; the gap is a multiple of the bound. */
function speedOfLight(sl: NonNullable<R['speed_of_light']>): HTMLElement {
  const layouts = [...new Set(sl.rows.map((r) => r.layout))];
  const ours = layouts.filter((l) => sl.rows.some((r) => r.layout === l && r.ours));
  const others = layouts.filter((l) => !ours.includes(l));
  const label = (r: Sol) => (r.phase === 'decode' ? `Decode, ${users(r.users ?? 0)}` : `Reading a ${int(r.prompt_tokens ?? 0)}-token prompt`);
  const block = (l: string) => {
    const rs = sl.rows.filter((r) => r.layout === l);
    const max = Math.max(1, ...rs.map((r) => Math.max(r.bound_ms, r.measured_ms ?? 0)));
    return h('div', { class: 'fx-sol-l' }, h('h3', null, l.replace(/\s*\(ours\)/, '')),
      h('ol', { class: 'fx-sol' }, ...rs.map((r) => h('li', { dataset: { phase: r.phase, users: String(r.users ?? ''), tokens: String(r.prompt_tokens ?? '') } },
        h('div', { class: 'fx-sol-n' }, label(r)),
        h('div', { class: 'fx-sol-bars' }, h('i', { class: 'is-bound', style: `--w:${(100 * r.bound_ms) / max}%` }), r.measured_ms != null ? h('i', { class: 'is-meas', style: `--w:${(100 * r.measured_ms) / max}%` }) : null),
        h('div', { class: 'fx-sol-w' }, r.measured_ms != null
          ? `${num(r.measured_ms)} ms against a ${num(r.bound_ms)} ms bound (${r.binds ?? 'limit'}): ${r.gap_x != null ? `${num(r.gap_x)}×` : ''} from the hardware's limit`
          : `bound ${num(r.bound_ms)} ms (${r.binds ?? 'limit'}); not measured`)))));
  };
  return h('section', { class: 'fx-sec fx-in', id: 'speed-of-light' }, h('h2', null, 'Speed of light'),
    h('p', { class: 'fx-sub' }, 'The fastest each step could run on this hardware, set by its memory, compute or network, against what we measure. The gap says how far from the limit we are.'),
    h('div', { class: 'fx-sol-k' }, h('span', { class: 'fx-lg-bound' }, 'hardware bound'), h('span', { class: 'fx-lg-ours' }, 'measured')),
    ...ours.map(block),
    others.length ? details(`Other layouts (${others.length})`, ...others.map(block)) : h('span'),
    details('Sources', srcList([{ label: 'roofline', path: sl.source }, ...sl.rows.filter((r) => r.source).slice(0, 12).map((r) => ({ label: label(r), path: `${r.source}${r.measured_how ? ` (${r.measured_how})` : ''}` }))])));
}
