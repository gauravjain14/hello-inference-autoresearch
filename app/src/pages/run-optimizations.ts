// Optimizations: every lever with its status, evidence and measured gain; kernel rewrites against their floor.
import type { Lever, RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, micros, ratio, shortSha, usd } from '../format';
import { icon } from '../icons';
import {
  areaLabel, cleanLeverTitle, kernelRows, LEVER_STATE_INFO, LEVER_STATES, historyLabel, leverGain, leverSource, mergedLevers, stateOf, type KernelRow, type LeverState, isActive } from '../model';
import { badge, banner, card, emptyState, idChip, statusIcon, loadingBlock, tip } from '../ui';
import { leverBar, leverCounts } from './parts';
import { onSteer, publishSteer, refreshSteer, steerClient } from '../steer';
import { leverQueue, previewNote } from './steer-ui';

export function optimizationsTab(el: HTMLElement, run: RunDetail): () => void {
  const levers = run.levers ?? [];
  const counts = leverCounts(run);
  let filter: LeverState | 'all' = 'all';
  const tableHost = h('div');

  const chips = h('div', { class: 'row gap-half wrap', role: 'group', 'aria-label': 'Filter by status' });
  const drawChips = () => chips.replaceChildren(
    chip('all', 'All', levers.length),
    ...LEVER_STATES.map((s) => chip(s, LEVER_STATE_INFO[s].label, counts[s])));
  const chip = (v: LeverState | 'all', label: string, n: number) => {
    const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(filter === v), disabled: n === 0 && v !== 'all' ? true : undefined,
      onclick: () => { filter = v; drawChips(); drawTable(); } }, label, h('span', { class: 'chip-count num' }, String(n)));
    if (v !== 'all') tip(b, LEVER_STATE_INFO[v].about);
    return b;
  };
  const drawTable = () => {
    const ml = mergedLevers(run);
    const list = levers.filter((l) => filter === 'all' || stateOf(l, run, ml) === filter);
    tableHost.replaceChildren(list.length ? leverTable(list, run) : emptyState({ compact: true, icon: 'filter', title: 'Nothing with this status' }));
  };
  drawChips();
  drawTable();

  const parts: HTMLElement[] = [];
  if (run.dry_run) parts.push(banner('warn', 'info', h('strong', null, 'Dry run. '), 'Every gain and timing on this page is simulated.'));
  // the queue: what the agent will try next, in order; yours to approve, veto, reorder and budget
  const queueHost = h('div', null, loadingBlock('Loading the queue'));
  const queueCard = card({ id: 'queue', title: 'Queue', sub: 'What the agent tries next, in order. Veto one, drag to reorder, nudge one, or accept the order as it is.', body: queueHost });
  const steerable = run.status !== 'done' && (levers.length > 0 || isActive(run.status));
  if (steerable) parts.push(queueCard);
  let unsub = () => {};
  if (steerable) {
    steerClient(run).then((steer) => {
      unsub = onSteer(run.id, (st) => queueHost.replaceChildren(h('div', { class: 'stack gap-2' }, previewNote(st), run.source === 'app_api' ? h('div', { class: 'subtle t-13 ideas-note' }, `A list of ideas, last changed ${run.ideas_updated ? dateTime(run.ideas_updated) : 'at a time not on record'}. None of them is waiting to start.`) : null, leverQueue(run, st, steer, (x) => publishSteer(run.id, x)))));
      return refreshSteer(run);
    }).catch((e) => queueHost.replaceChildren(h('p', { class: 'subtle' }, `The queue could not be loaded: ${(e as Error).message}`)));
  }
  if (!levers.length) {
    parts.push(card({ body: emptyState({ icon: 'layers', title: 'No optimizations yet',
      body: 'After profiling, a planning pass lists every optimization worth trying: kernel rewrites, fusion, scheduling, runtime and arithmetic. Each one then gets an owner, a gate, and a verdict.' }) }));
  } else {
    parts.push(card({
      title: 'Optimizations', sub: 'A change is merged only after it passes the integration gate for correctness and speed',
      body: h('div', { class: 'stack gap-2' }, leverBar(counts), chips), cls: 'flush-bottom',
    }));
    parts[parts.length - 1].append(tableHost);
  }
  const agents = Array.isArray((run as any).agents) ? ((run as any).agents as any[]) : [];
  if (agents.length) parts.push(card({ title: 'Lanes', sub: 'Agents working the open gaps, each in its own branch and sandbox, each change gated', body: lanesTable(agents, !!run.dry_run), bodyCls: 'flush' }));
  const ks = kernelRows(run.kernels ?? []);
  parts.push(card({
    title: 'Kernel rewrites', sub: 'Hot kernels rewritten by an agent harness: the reference is the current kernel, the floor is the hardware bound',
    body: ks.length ? kernelTable(ks) : emptyState({ compact: true, icon: 'cpu', title: 'No kernel rewrites yet', body: 'A rewrite starts when profiling shows a kernel far from its hardware floor.' }),
    bodyCls: ks.length ? 'flush' : undefined,
  }));
  el.append(h('div', { class: 'stack gap-3' }, ...parts));
  if (location.hash === '#queue') queueCard.scrollIntoView();
  return () => unsub();
}

/** An agent's report as one line of prose: the text before any code block. */
function proseOf(s: unknown): string | null {
  if (typeof s !== 'string') return null;
  const t = s.split('```')[0].replace(/\s+/g, ' ').trim();
  return t || null;
}

function lanesTable(agents: any[], sample: boolean): HTMLElement {
  const st: Record<string, [string, 'good' | 'accent' | 'bad' | 'neutral']> = { running: ['Working', 'accent'], done: ['Finished', 'good'], failed: ['Failed', 'bad'], lost: ['Stopped without a report', 'neutral'] };
  const order = (a: any) => ['running', 'done', 'failed', 'lost'].indexOf(a.state);
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact lanes-table' },
    h('thead', null, h('tr', null, h('th', null, 'Agent'), h('th', null, 'Area'), h('th', null, 'Working on'), h('th', null, 'State'), h('th', { class: 'num' }, 'Turns'), h('th', { class: 'num' }, 'API spend'), h('th', null, 'Outcome'))),
    h('tbody', null, [...agents].sort((a, b) => order(a) - order(b) || (b.started ?? 0) - (a.started ?? 0)).map((a) => {
      const [label, tone] = st[a.state] ?? [a.state, 'neutral'];
      return h('tr', null,
        h('td', { class: 'mono t-13 nowrap' }, a.id),
        h('td', { class: 'nowrap' }, a.lane === 'winner' ? 'Planning' : areaLabel(a.lane)),
        h('td', null, h('div', { class: 'clamp-2' }, cleanLeverTitle(String(a.lever ?? '')))),
        h('td', { class: 'nowrap' }, badge(label, tone, { dot: true, pulse: a.state === 'running' })),
        h('td', { class: 'num' }, a.turns ?? ''),
        h('td', { class: 'num' }, `${usd(a.cost_usd ?? 0)}${sample || a.mode === 'mock' ? '' : ''}`),
        h('td', null, h('div', { class: 'cell-sub clamp-2' }, proseOf(a.summary) ?? (a.mode === 'mock' ? 'Simulated agent' : a.state === 'running' ? 'Working' : 'No report'))));
    }))));
}

function leverTable(list: Lever[], run: RunDetail): HTMLElement {
  const ml = mergedLevers(run);
  const order = (l: Lever) => LEVER_STATES.indexOf(stateOf(l, run, ml));
  const rows = [...list].sort((a, b) => order(a) - order(b)).flatMap((l, i) => {
    const st = stateOf(l, run, ml);
    const info = LEVER_STATE_INFO[st];
    const gain = leverGain(l, run.gates ?? []);
    const detail = h('tr', { class: 'detail-row', hidden: true }, h('td', { colspan: 5 }, leverDetail(l, run)));
    const id = `lever-${i}`;
    const tr = h('tr', { class: 'clickable', tabindex: 0, 'aria-expanded': 'false', 'aria-controls': id },
      h('td', { class: 'lever-cell' }, h('div', { class: 'row gap-1 top' }, icon('chevronRight', 'row-chev'),
        h('div', { class: 'cell-title lever-title grow' }, cleanLeverTitle(l.lever)))),
      h('td', { class: 'nowrap' }, areaLabel(l.lane)),
      h('td', null, badge(info.label, info.tone, { icon: info.icon })),
      h('td', { class: 'right' }, gain ? h('span', { class: ['gain', 'nowrap', gain.tone === 'good' ? 'good-text' : gain.tone === 'bad' ? 'bad-text' : 'subtle'] }, gain.text)
        : h('span', { class: 'faint' }, st === 'measured' ? 'Not measured separately' : 'Not measured')),
      h('td', { class: 'subtle nowrap' }, leverSource(l)));
    detail.firstElementChild!.setAttribute('id', id);
    const toggle = () => {
      const open = !!detail.hidden;
      detail.hidden = !open;
      tr.classList.toggle('expanded', open);
      tr.setAttribute('aria-expanded', String(open));
    };
    tr.addEventListener('click', (e) => { if (!(e.target as HTMLElement).closest('.idchip')) toggle(); });
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    return [tr, detail];
  });
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table lever-table' },
    h('thead', null, h('tr', null, h('th', null, 'Optimization'), h('th', null, 'Area'), h('th', null, 'Status'), h('th', { class: 'right' }, 'Measured gain'), h('th', null, 'Proposed by'))),
    h('tbody', null, rows)));
}

function leverDetail(l: Lever, run: RunDetail): HTMLElement {
  const gates = (run.gates ?? []).filter((g) => g.lever === l.lever);
  return h('div', { class: 'detail-grid' },
    h('dl', { class: 'kv' },
      h('dt', null, 'Evidence'), h('dd', null, l.evidence || h('span', { class: 'faint' }, 'None recorded')),
      h('dt', null, 'Status, as recorded'), h('dd', { class: 'mono t-13' }, l.status),
      l.owner ? [h('dt', null, 'Owner'), h('dd', null, l.owner)] : null,
      l.phase ? [h('dt', null, 'Targets'), h('dd', null, `${l.phase}${l.regime ? `, ${l.regime}` : ''}`)] : null,
      l.branch ? [h('dt', null, 'Branch'), h('dd', null, idChip(l.branch, { label: 'branch', max: 48 }))] : null,
      l.commit ? [h('dt', null, 'Commit'), h('dd', null, idChip(l.commit, { label: 'commit', max: 12 }))] : null,
      gates.length ? [h('dt', null, 'Gate'), h('dd', null, gates.map((g) => h('div', null, h('span', { class: 'medium' }, g.verdict ?? g.state), ': ', g.reason ?? '')))] : null),
    l.history && l.history.length ? h('ol', { class: 'history' }, l.history.map((x) => h('li', null,
      h('span', { class: 'num subtle' }, dateTime(x.t)), ' ', h('span', { class: 'medium' }, historyLabel(x.status)), x.evidence ? h('span', { class: 'subtle' }, `: ${x.evidence}`) : null))) : null);
}

function kernelTable(ks: KernelRow[]): HTMLElement {
  const rows = ks.flatMap((k, i) => {
    const hasShapes = k.shapes.length > 0;
    const id = `kernel-${i}`;
    const detail = h('tr', { class: 'detail-row', hidden: true }, h('td', { colspan: 7, id }, shapeTable(k)));
    const speed = k.speedup !== null ? ratio(k.speedup) : k.speedupRange ? (k.speedupRange[0] === k.speedupRange[1] ? ratio(k.speedupRange[0]) : `${ratio(k.speedupRange[0]).replace('×', '')} to ${ratio(k.speedupRange[1])}`) : null;
    const tr = h('tr', { class: hasShapes ? 'clickable' : '', tabindex: hasShapes ? 0 : undefined, 'aria-expanded': hasShapes ? 'false' : undefined, 'aria-controls': hasShapes ? id : undefined },
      h('td', null, h('div', { class: 'row gap-1 top' }, hasShapes ? icon('chevronRight', 'row-chev') : h('span', { class: 'row-chev-space' }),
        h('div', { class: 'stack gap-half' }, h('div', { class: 'row gap-half' }, h('span', { class: 'mono strong' }, k.id), h('span', { class: 'cell-title' }, k.title)),
          hasShapes ? h('div', { class: 'cell-sub' }, `${k.shapes.length} benchmark shapes`) : null))),
      h('td', null, badge(k.status.label, k.status.tone, { dot: true })),
      h('td', { class: 'num' }, k.before !== null ? micros(k.before) : hasShapes ? h('span', { class: 'subtle' }, 'Per shape') : h('span', { class: 'faint' }, 'Not measured')),
      h('td', { class: 'num' }, k.after !== null ? micros(k.after) : hasShapes && k.shapes.some((s) => s.after !== null) ? h('span', { class: 'subtle' }, 'Per shape') : h('span', { class: 'faint' }, 'None yet')),
      h('td', { class: 'num' }, speed ? h('span', { class: 'good-text strong' }, speed) : h('span', { class: 'faint' }, 'None yet')),
      h('td', { class: 'num' }, k.floor !== null ? h('span', null, micros(k.floor),
        k.floorBasis === 'task-declared' ? taskDeclared() : null,
        k.ofFloor ? h('div', { class: 'cell-sub' }, `${ratio(k.ofFloor)} the ${k.floorBasis === 'task-declared' ? 'declared ' : ''}floor`) : null) : h('span', { class: 'faint' }, 'Not measured')),
      h('td', null, statusIcon(k.correctness.tone === 'good' ? 'checkCircle' : k.correctness.tone === 'bad' ? 'xCircle' : 'circle', k.correctness.tone, k.correctness.label)));
    if (hasShapes) {
      const toggle = () => {
        const open = !!detail.hidden;
        detail.hidden = !open;
        tr.classList.toggle('expanded', open);
        tr.setAttribute('aria-expanded', String(open));
      };
      tr.addEventListener('click', toggle);
      tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    }
    return hasShapes ? [tr, detail] : [tr];
  });
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table kernel-table' },
    h('thead', null, h('tr', null, h('th', null, 'Kernel'), h('th', null, 'Status'), h('th', { class: 'num' }, 'Before'), h('th', { class: 'num' }, 'After'),
      h('th', { class: 'num' }, 'Speedup'), h('th', { class: 'num' }, 'Hardware floor'), h('th', null, 'Correctness'))),
    h('tbody', null, rows)));
}

function taskDeclared(): HTMLElement {
  const t = h('div', { class: 'cell-sub' }, 'task-declared');
  tip(t, 'From the kernel task\u2019s own op model, which the lane\u2019s agent wrote. It is not the run\u2019s own measured floor.');
  return t;
}

function shapeTable(k: KernelRow): HTMLElement {
  return h('div', { class: 'stack gap-2', style: 'padding:8px 0 8px 24px' },
    k.accumulation ? h('div', { class: 'subtle t-13' }, h('span', { class: 'medium', style: 'color:var(--text-2)' }, 'Precision: '), k.accumulation) : null,
    k.note ? h('div', { class: 'subtle t-13' }, k.note) : null,
    h('table', { class: 'table compact inner-table' },
      h('thead', null, h('tr', null, h('th', null, 'Shape'), h('th', { class: 'num' }, 'Before'), h('th', { class: 'num' }, 'After'), h('th', { class: 'num' }, 'Speedup'))),
      h('tbody', null, k.shapes.map((s) => h('tr', null, h('td', { class: 'mono t-13' }, s.shape), h('td', { class: 'num' }, s.before !== null ? micros(s.before) : none()),
        h('td', { class: 'num' }, s.after !== null ? micros(s.after) : none()),
        h('td', { class: 'num' }, s.speedup !== null ? h('span', { class: 'good-text' }, ratio(s.speedup)) : none()))))),
      h('div', { class: 'subtle t-12' }, 'A dash means that shape has no measurement yet.'));
}

function none(): HTMLElement {
  return h('span', { class: 'faint', 'aria-label': 'not measured' }, '–');
}

export { shortSha };
