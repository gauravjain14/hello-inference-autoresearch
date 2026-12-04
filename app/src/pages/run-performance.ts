// Performance: the Pareto chart against the reference (with targets), the load-by-load comparison, first-token
// latency, and every point as a table.
import type { RunDetail } from '../api';
import { h } from '../dom';
import { legend, paretoChart } from '../charts/pareto';
import { ttftChart } from '../charts/dots';
import { runSeries } from '../charts/series';
import { STANDARD, refEngine, refLabel } from '../model';
import { card, emptyState, segmented } from '../ui';
import { comparisonTable, pointsTable, targetsList } from './parts';
import { accountingTable } from './run-accounting';
import { devRuns } from './dev-runs';

export function performanceTab(el: HTMLElement, run: RunDetail): void {
  const { series, notes } = runSeries(run);
  const ref = refLabel(refEngine(run));
  const hasOurs = series.some((s) => s.role === 'ours');
  if (!series.length) {
    const dev = devRuns(run);
    if (dev) { el.append(h('div', { class: 'stack gap-3' }, card({ body: emptyState({ icon: 'chart', title: 'No standard result yet', body: `Standard means ${STANDARD}. The development runs below did not use those settings.` }) }), dev)); return; }
    el.append(card({ body: emptyState({ icon: 'chart', title: 'No measurements yet',
      body: `Points appear after the baseline benchmark of ${ref} and the first measurement of your engine. Both run on the same GPUs with the same workload.` }) }));
    return;
  }
  const view = h('div');
  const showChart = () => view.replaceChildren(paretoChart(series, { height: 420 }));
  const showTable = () => view.replaceChildren(pointsTable(series));
  showChart();
  const toggle = segmented([{ value: 'chart', label: 'Chart' }, { value: 'table', label: 'Table' }], 'chart',
    (v) => (v === 'chart' ? showChart() : showTable()), 'Show as');
  const sub = hasOurs ? 'Up and to the right is better: more tokens per GPU while each user still gets fast tokens.'
    : series.some((s) => s.role === 'first') ? 'Your newest engine has no standard result yet. The grey line is an earlier build\u2019s.' : `${ref} is measured; your engine has no standard result yet.`;
  const main = card({
    title: 'Total tok/s/GPU against interactivity', sub, actions: toggle,
    body: h('div', { class: 'stack gap-2' }, legend(series), view, ...notes.map((n) => h('div', { class: 'chart-note' }, n))),
  });

  const cmp = comparisonTable(run);
  const tl = targetsList(run);
  const ttft = series.some((s) => s.role !== 'goal' && s.points.some((p) => p.ttft !== null));
  el.append(h('div', { class: 'stack gap-3' },
    main,
    card({ title: `Load by load against ${ref}`, sub: 'Same load and same measurement mode only', body: cmp ?? emptyState({ compact: true, icon: 'table', title: 'No like-for-like comparison yet',
      body: `A comparison needs your engine and ${ref} measured at the same load in the same mode.` }), bodyCls: cmp ? 'flush' : undefined }),
    (run.accounting?.rows ?? []).length ? card({ title: 'Where the time goes', sub: 'Each part of a step, measured against its hardware floor. The largest gap gets an optimization lane first.', body: accountingTable(run.accounting!.rows), bodyCls: 'flush' }) : null,
    h('div', { class: ttft ? 'grid side-main align-start' : '' },
      card({ title: 'Targets', sub: 'Checkpoints, not finish lines. The run keeps going until it reaches the hardware floor.', body: tl ?? emptyState({ compact: true, icon: 'target', title: 'No targets set' }) }),
      ttft ? card({ title: 'TTFT (time to first token)', sub: 'p90 at each load. Lower is better.', body: h('div', { class: 'stack gap-2' }, legend(series.filter((s) => s.role !== 'goal')), ttftChart(series)) }) : null),
    devRuns(run)));
}
