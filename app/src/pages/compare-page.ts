// Compare two settings of one model (/models/:slug/compare?a=&b=; docs/app_ia.md job 13): at each load of the sweep,
// each one's throughput per GPU against the reference engine and against each other; their quality, launch status and
// cost; and what differs in their configuration. Every number from the records (GET /api/app/models/<slug>/compare);
// a load one side has not measured is said, never filled in.
import { PRODUCT } from '../config';
import { h } from '../dom';
import { int, num } from '../format';
import { navigate, type Params } from '../router';
import { modelTabs } from './deployments-page';
import { sources } from './model-page';

interface Side { setting: string; label: string; gate: string | null; engine_commit: string | null;
  launch_rule: { launchable?: boolean | null; swappable?: boolean | null; why?: string } | null; quality: { title: string; value: string; config: string[] }[];
  cost: { ours?: number | null; reference?: number | null } | null; from: string | null }
interface Pt { tput_per_gpu: number; p90_intvty: number | null; source?: { file?: string; line?: number } | null }
interface Cmp { model: string; slug: string; a: Side; b: Side; reference_engine: string | null; benchmark: string | null;
  loads: { users: number; a: Pt | null; b: Pt | null; reference: Pt | null; ratio_a: number | null; ratio_b: number | null; b_over_a: number | null }[];
  config_diff: { key: string; a: unknown; b: unknown }[]; config_same: number; settings: { name: string; label: string | null }[] }

const shown = (v: unknown) => (v == null ? 'not set' : typeof v === 'object' ? JSON.stringify(v) : String(v));

export function comparePage(root: HTMLElement, params: Params, query: URLSearchParams): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, modelTabs(params.slug, 'compare'), h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true;
  const slug = encodeURIComponent(params.slug);
  const go = async (a: string | null, b: string | null) => {
    if (!a || !b) {   // default: what the endpoint serves against the best candidate, from the results
      const r = await fetch(`/api/app/models/${slug}/results`).then((x) => x.json());
      const ep = r.live?.endpoint?.setting as string | undefined;
      const cands: { setting: string; conc: number }[] = r.candidates ?? [];
      const picks = [...new Set([ep, ...cands.filter((c) => c.conc === 16).map((c) => c.setting)].filter(Boolean))] as string[];
      a = a ?? picks[0] ?? null; b = b ?? picks.find((x) => x !== a) ?? null;
      if (!a || !b) { page.replaceChildren(h('div', { class: 'fx-wrap' }, modelTabs(params.slug, 'compare'), h('p', { class: 'fx-lede' }, 'Two settings are needed to compare; this model has fewer measured.'))); return; }
      navigate(`/models/${params.slug}/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`, true);
      return;
    }
    const r = await fetch(`/api/app/models/${slug}/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    if (!alive) return;
    if (!r.ok) { page.replaceChildren(h('div', { class: 'fx-wrap' }, modelTabs(params.slug, 'compare'), h('p', { class: 'fx-lede' }, r.status === 404 ? 'One of these settings is not known for this model.' : 'The comparison could not be loaded.'))); return; }
    const d = (await r.json()) as Cmp;
    document.title = `${d.a.label} against ${d.b.label} · ${PRODUCT.name}`;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, modelTabs(params.slug, 'compare'), ...view(d, params.slug)));
  };
  go(query.get('a'), query.get('b')).catch(() => { if (alive) page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, 'The comparison could not be loaded.'))); });
  return () => { alive = false; document.title = PRODUCT.name; };
}

function view(d: Cmp, slug: string): HTMLElement[] {
  const ref = d.reference_engine === 'vllm' ? 'vLLM' : d.reference_engine ?? 'the reference';
  const pick = (side: 'a' | 'b') => {
    const sel = h('select', { class: 'fx-field fx-cmp-sel', 'aria-label': side === 'a' ? 'First setting' : 'Second setting' },
      ...d.settings.map((x) => h('option', { value: x.name, selected: x.name === d[side].setting }, x.label ?? x.name))) as HTMLSelectElement;
    sel.onchange = () => navigate(`/models/${slug}/compare?a=${encodeURIComponent(side === 'a' ? sel.value : d.a.setting)}&b=${encodeURIComponent(side === 'b' ? sel.value : d.b.setting)}`);
    return sel;
  };
  const both = d.loads.filter((l) => l.a && l.b && l.b_over_a != null);
  const max = Math.max(1, ...d.loads.flatMap((l) => [l.a?.tput_per_gpu ?? 0, l.b?.tput_per_gpu ?? 0, l.reference?.tput_per_gpu ?? 0]));
  const word = (s: Side) => (s.launch_rule?.launchable ? 'Launch candidate' : s.launch_rule?.swappable ? 'Serves privately; sweep incomplete' : s.launch_rule ? 'Not a launch candidate' : 'Not judged');
  const out: HTMLElement[] = [];
  out.push(h('section', { class: 'fx-hero fx-in', id: 'compare' }, h('div', { class: 'fx-eyebrow' }, `${d.model.split('/').pop()} · ${d.benchmark ?? 'InferenceX AgentX'}`),
    h('div', { class: 'fx-cmp-pick' }, pick('a'), h('span', null, 'against'), pick('b')),
    h('p', { class: 'fx-lede' }, both.length
      ? h('span', { class: 'fx-lede-2' }, `${d.b.label} against ${d.a.label}, where both are measured: ${both.map((l) => `${l.b_over_a!.toFixed(2)}\u00d7 at ${l.users} user${l.users === 1 ? '' : 's'}`).join(', ')}.`)
      : h('span', { class: 'fx-lede-2' }, 'No load is measured on both yet.'))));

  // each load: both settings and the reference, one row per load
  out.push(h('section', { class: 'fx-sec fx-in', id: 'loads' }, h('h2', null, 'By load'),
    h('p', { class: 'fx-sub' }, `Total tokens per second per GPU, each against ${ref} at the same load.`),
    h('div', { class: 'fx-cmp-legend' }, h('span', { class: 'is-a' }, d.a.label), h('span', { class: 'is-b' }, d.b.label), h('span', { class: 'is-ref' }, ref)),
    h('div', { class: 'fx-cmp-loads' }, ...d.loads.map((l) => h('div', { class: 'fx-cmp-load', dataset: { users: String(l.users) } },
      h('div', { class: 'fx-cmp-u' }, `${l.users} user${l.users === 1 ? '' : 's'}`),
      h('div', { class: 'fx-cmp-bars' }, ...(['a', 'b', 'reference'] as const).map((k) => {
        const p = l[k];
        const ratio = k === 'a' ? l.ratio_a : k === 'b' ? l.ratio_b : null;
        return h('div', { class: `fx-cmp-bar is-${k === 'reference' ? 'ref' : k}` }, p ? h('i', { style: `--w:${(100 * p.tput_per_gpu) / max}%` }) : null,
          h('span', null, p ? `${int(p.tput_per_gpu)}${ratio != null ? ` · ${ratio.toFixed(2)}×` : ''}` : 'not measured'));
      })),
      h('div', { class: 'fx-cmp-r' }, l.b_over_a != null ? `${l.b_over_a.toFixed(2)}×` : ''))))));

  // quality, launch, cost: one column per setting
  const col = (s: Side) => h('div', { class: 'fx-cmp-col' }, h('h3', null, s.label),
    h('dl', { class: 'fx-launch-dl' }, h('dt', null, 'Quality'), h('dd', null, s.quality.map((q) => q.value).join('; ') || 'not checked'),
      h('dt', null, 'Gate'), h('dd', null, s.gate ?? 'not recorded'), h('dt', null, 'Launch'), h('dd', null, word(s)),
      h('dt', null, 'Cost'), h('dd', null, s.cost?.ours != null ? `$${num(s.cost.ours)} per 1M tokens at 16 users` : 'not measured')));
  out.push(h('section', { class: 'fx-sec fx-in', id: 'sides' }, h('h2', null, 'Quality, launch and cost'), h('div', { class: 'fx-cmp-cols' }, col(d.a), col(d.b))));

  // what differs
  out.push(h('section', { class: 'fx-sec fx-in', id: 'config' }, h('h2', null, 'What differs'),
    h('p', { class: 'fx-sub' }, d.config_diff.length ? `${d.config_diff.length} setting${d.config_diff.length === 1 ? '' : 's'} differ; ${d.config_same} are the same.` : 'Their configurations are the same.'),
    d.config_diff.length ? h('table', { class: 'fx-table' }, h('thead', null, h('tr', null, h('th', null, 'Switch'), h('th', null, d.a.label), h('th', null, d.b.label))),
      h('tbody', null, ...d.config_diff.map((x) => h('tr', null, h('td', { class: 'fx-addr' }, x.key), h('td', null, shown(x.a)), h('td', null, shown(x.b)))))) : h('span'),
    sources([['Settings', `the model's settings registry (infra/launcher), ${d.a.setting} and ${d.b.setting}; engines ${d.a.engine_commit ?? 'unrecorded'} and ${d.b.engine_commit ?? 'unrecorded'}`],
      ['Loads', d.loads.flatMap((l) => (['a', 'b', 'reference'] as const).map((k) => l[k]?.source?.file ? `${l.users} users ${k}: ${l[k]!.source!.file}, record ${l[k]!.source!.line}` : '')).filter(Boolean).join('; ')]])));
  return out;
}
