// Home (/): your workspace. What needs you (only what the owner can do), your models (one card each: a plain status
// sentence and the one next action), and what runs now (the GPU jobs, one line each). Launch a model is the primary
// button. Data: each model's research view (GET /api/app/models/<slug>/research) and GET /api/app/capacity.
import { PRODUCT } from '../config';
import { h } from '../dom';
import { num } from '../format';
import { link } from '../ui';

interface Research {
  model: string; slug: string; gpu?: string | null; count?: number | null;
  loads: { rows: { users: number; ratio: number | null; ok: boolean | null; ours: unknown; vllm: unknown }[]; worst: { users: number; ratio: number } | null; reference_note?: string | null };
  now_testing: { hypotheses: { hypothesis: string }[]; agents: { who: string; on: string; held_h?: number | null }[] };
  needs_you: { items: { kind: string; title: string; what_to_do: string; href?: string; command?: string }[] };
  ship: { launchable: boolean; blockers: { kind: string; what: string }[] };
}

const users = (n: number) => `${n} user${n === 1 ? '' : 's'}`;

export function homePage(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0;
  const load = async () => {
    try {
      const { models } = await fetch('/api/app/models').then((r) => r.json()) as { models: { slug: string; model: string }[] };
      const rs = (await Promise.all(models.map((m) => fetch(`/api/app/models/${encodeURIComponent(m.slug)}/research`).then((r) => (r.ok ? r.json() : null)).catch(() => null)))) as (Research | null)[];
      if (!alive) return;
      document.title = PRODUCT.name;
      page.replaceChildren(h('div', { class: 'fx-wrap' }, ...view(rs.filter((r): r is Research => !!r))));
    } catch {
      if (alive) page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, 'Your workspace could not be loaded. It will be retried in half a minute.')));
    }
    if (alive) timer = window.setTimeout(load, 30_000);
  };
  load();
  return () => { alive = false; clearTimeout(timer); };
}

function status(r: Research): string {
  const m = r.loads.rows.filter((x) => x.ratio != null), met = m.filter((x) => x.ok);
  if (!m.length) return r.loads.reference_note ? `No valid vLLM load to compare with yet; the ${r.loads.reference_note}.` : 'No load measured on both engines yet.';
  const behind = r.loads.worst && r.loads.worst.ratio < 1 ? ` Furthest behind: ${r.loads.worst.ratio.toFixed(2)}× vLLM at ${users(r.loads.worst.users)}.` : '';
  return `Beats vLLM at ${met.length} of ${m.length} measured loads.${behind}`;
}

function nextAction(r: Research): [string, string] {
  if (r.ship.launchable) return ['Deploy', `/models/${r.slug}/deployments`];
  if (r.now_testing.hypotheses.length) return ['See what is being tested', `/models/${r.slug}#now`];
  return ['See what blocks shipping', `/models/${r.slug}#ship`];
}

function view(rs: Research[]): HTMLElement[] {
  const ready = rs.filter((r) => r.ship.launchable).length;
  // what only the owner can do, once each (the same item can come from every model)
  const seen = new Set<string>();
  const needs = rs.flatMap((r) => r.needs_you.items).filter((n) => !seen.has(n.title) && (seen.add(n.title), true));
  const live = rs.flatMap((r) => r.now_testing.agents.map((a) => ({ ...a, model: r.model.split('/').pop() ?? r.model })));
  const out: HTMLElement[] = [];
  out.push(h('section', { class: 'fx-hero fx-in', id: 'home' }, h('div', { class: 'fx-eyebrow' }, 'Your workspace'),
    h('h1', { class: 'fx-goal' }, `${rs.length} model${rs.length === 1 ? '' : 's'} in research. ${ready ? `${ready} ready to deploy.` : 'None ready to deploy yet.'}`),
    h('div', { class: 'fx-home-acts' }, link('/launch', 'Launch a model'))));
  if (needs.length) out.push(h('section', { class: 'fx-sec fx-in', id: 'needs' }, h('h2', null, 'Needs you'),
    h('ul', { class: 'fx-needs' }, ...needs.map((n) => h('li', null, h('div', { class: 'fx-needs-t' }, n.title), h('div', { class: 'fx-needs-s' }, n.what_to_do),
      n.command ? h('code', { class: 'fx-needs-c' }, n.command) : null, n.href ? link(n.href, 'Open') : null)))));
  out.push(h('section', { class: 'fx-sec fx-in', id: 'models' }, h('h2', null, 'Your models'),
    h('div', { class: 'fx-cards' }, ...rs.map((r) => {
      const [act, href] = nextAction(r);
      const hyp = r.now_testing.hypotheses[0]?.hypothesis;
      return h('article', { class: 'fx-card', dataset: { slug: r.slug } },
        h('div', { class: 'fx-card-n' }, r.model.split('/').pop(), h('span', null, r.gpu ? `${r.count ?? 1}× ${r.gpu}` : '')),
        h('p', { class: 'fx-card-s' }, status(r)),
        hyp ? h('p', { class: 'fx-card-h' }, `Now: ${hyp}`) : null,
        h('div', { class: 'fx-card-a' }, link(href, act), link(`/models/${r.slug}`, 'Research')));
    }))));
  out.push(h('section', { class: 'fx-sec fx-in', id: 'live' }, h('h2', null, 'Running now'),
    live.length ? h('ul', { class: 'fx-agents-now' }, ...live.map((a) => h('li', null, h('span', { class: 'fx-ver-dot is-on', 'aria-hidden': 'true' }),
      h('b', null, a.model), ` · ${a.who} is on ${a.on}`, a.held_h != null ? h('span', { class: 'fx-small' }, ` · for ${a.held_h < 1 ? `${Math.round(a.held_h * 60)} min` : `${num(a.held_h)} h`}`) : null)))
      : h('p', { class: 'fx-sub' }, 'Nothing runs on a GPU for your models right now.'),
    h('p', { class: 'fx-small' }, 'Every GPU and the queue: ', link('/operations', 'Operations'))));
  return out;
}
