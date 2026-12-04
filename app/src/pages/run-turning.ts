// The turning points card: the live chart of the engine's measurements and the run's recorded decisions (charts/turning.ts).
import { api, type RunDetail } from '../api';
import { METRIC_LABEL, concs, decisionList, turningChart, turningList, type Metric, type TurnData } from '../charts/turning';
import { h } from '../dom';
import { isActive } from '../model';
import { card, loadingBlock, segmented } from '../ui';

const LIVE_POLL_MS = 3_000;
const IDLE_POLL_MS = 15_000;

/** Adds the card to `el` and keeps it current; returns the function that stops it. */
export function turningCard(el: HTMLElement, run: RunDetail): () => void {
  const body = h('div', null, loadingBlock('Reading the run\u2019s decisions'));
  let metric: Metric = 'tput_per_gpu';
  let conc: number | null = null;
  let data: TurnData | null = null;
  let alive = true;
  let timer = 0;
  let seen = '';
  const controls = h('div', { class: 'row' });
  const host = card({ title: 'Turning points', sub: 'The engine\u2019s measurements, the decisions recorded for this run, and where the agent changed its approach', actions: controls, body });
  el.append(host);
  const draw = (): void => {
    if (!data) return;
    const cs = concs(data);
    if (conc === null || !cs.includes(conc)) conc = cs.length ? cs[cs.length - 1] : null;
    controls.replaceChildren(
      segmented<Metric>([{ value: 'tput_per_gpu', label: 'Total tok/s/GPU' }, { value: 'p90_intvty', label: 'Interactivity' }], metric, (v) => { metric = v; draw(); }, 'What to plot'),
      ...(cs.length > 1 ? [segmented<string>(cs.map((c) => ({ value: String(c), label: `${c} ${c === 1 ? 'user' : 'users'}` })), String(conc), (v) => { conc = Number(v); draw(); }, 'Users')] : []));
    body.replaceChildren(
      h('div', { class: 'chart-note' }, METRIC_LABEL[metric] + (conc !== null ? `, ${conc} ${conc === 1 ? 'user' : 'users'}` : '')),
      conc === null ? h('p', { class: 'subtle' }, 'Nothing has reached the main deployment yet. This fills in as decisions are merged.') : turningChart(data, conc, metric),
      ...(data.points.length && !data.events.length && !(data.decisions ?? []).length
        ? [h('p', { class: 'subtle' }, 'These are measurements of the engine. No decision has been recorded for this run yet.')]
        : [h('div', { class: 'turn-legend' }, 'Numbered circle: a change of approach. Dot: another merged change. Cross: tried and refused. Triangle: undone. Hollow circle: waiting. Dash: left out.'), turningList(data), ...[decisionList(data)].filter((x): x is HTMLElement => x !== null)]));
  };
  const load = async (): Promise<void> => {
    try {
      const d = await api.turning(run.id);
      if (!alive) return;
      const sig = JSON.stringify([d.points.length, d.events.map((e) => [e.t, e.kind, e.lever]), (d.decisions ?? []).length, d.live]);
      if (sig !== seen) { seen = sig; data = d; draw(); }
    } catch (e) {
      if (alive && !data) body.replaceChildren(h('p', { class: 'subtle' }, `Could not read the decisions: ${e instanceof Error ? e.message : String(e)}`));
    }
    if (alive) timer = window.setTimeout(load, isActive(run.status) ? LIVE_POLL_MS : IDLE_POLL_MS);
  };
  void load();
  return () => { alive = false; window.clearTimeout(timer); };
}
