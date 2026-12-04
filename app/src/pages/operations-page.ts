// Operations (/operations): what is costing GPUs or blocking work right now, and nothing else (the owner, Dec 4: the
// Runs page opened on rows of internal plumbing). The GPUs this operator runs and what holds them, the work waiting
// for a GPU and why, and any call on Modal that nobody is collecting but that can still run (it costs GPU time).
// Past leftovers (a lease whose owner died, a call whose time ran out) are not shown: they cost and block nothing.
// Data: GET /api/app/capacity (arc/capacity.py) and GET /api/app/detached (infra/launcher/detached.py).
import { PRODUCT } from '../config';
import { h } from '../dom';
import { capacity } from './insights-page';
import { clock, sources } from './model-page';

interface Detached { available: boolean; now: number;
  open_calls: { record: string; app: string | null; call_id: string | null; driver_alive: boolean; called_at: string; runs_until_at_most: string }[] }

export function operationsPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0;
  const load = () => Promise.all([fetch('/api/app/capacity').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch('/api/app/detached').then((r) => (r.ok ? r.json() : null)).catch(() => null) as Promise<Detached | null>]).then(([cap, det]) => {
    if (!alive) return;
    document.title = `Operations · ${PRODUCT.name}`;
    const now = Date.now() / 1000;
    // a call nobody collects is worth an operator's attention only while it can still run (and so still cost)
    const loose = (det?.available ? det.open_calls : []).filter((c) => !c.driver_alive && !(/^\d{4}-/.test(c.runs_until_at_most) && Date.parse(c.runs_until_at_most) / 1000 < now));
    const cs = capacity(cap);
    cs.querySelector('h2')!.textContent = 'GPUs';
    page.replaceChildren(h('div', { class: 'fx-wrap' },
      h('section', { class: 'fx-hero fx-in', id: 'ops' }, h('div', { class: 'fx-eyebrow' }, 'Operations'),
        h('h1', { class: 'fx-dep-h' }, loose.length ? `${loose.length} call${loose.length === 1 ? '' : 's'} on Modal with nobody collecting` : 'Nothing needs you'),
        h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-2' }, 'What is using GPUs or waiting for one right now. Leftovers that cost and block nothing are not listed.'))),
      loose.length ? h('section', { class: 'fx-sec fx-in', id: 'loose' }, h('h2', null, 'Calls nobody is collecting'),
        h('p', { class: 'fx-sub' }, 'Each can still run, and so still bill GPU time, but the process that started it is gone.'),
        h('ol', { class: 'fx-vers' }, ...loose.map((c) => h('li', { class: 'fx-ver is-firing', dataset: { call: c.call_id ?? '' } },
          h('div', { class: 'fx-ver-n' }, c.app ?? 'an unnamed app', h('span', null, `started ${clock(Date.parse(c.called_at) / 1000)}`)),
          h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), 'Nobody collecting'),
          h('div', { class: 'fx-ver-r' }, /^\d{4}-/.test(c.runs_until_at_most) ? `can run until ${clock(Date.parse(c.runs_until_at_most) / 1000)}` : c.runs_until_at_most),
          sources([['Record', c.record], ['Call', c.call_id ?? '']]))))) : h('span'),
      cs));
    timer = window.setTimeout(load, 30_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}
