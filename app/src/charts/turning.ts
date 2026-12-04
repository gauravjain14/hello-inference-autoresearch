// Turning points: how the main deployment's measured speed moved as the agent's decisions reached it, and where the
// agent changed its kind of approach (one kernel, then fused kernels, a megakernel, a drafter rewrite, a new GPU layout).
// One line (the deployment), numbered marks on it for the turning points, small marks below for what was tried and
// refused. Marks are told apart by shape and number, never by colour alone, and the list under the chart is its table.
import { h, s } from '../dom';
import { SERIES } from '../palette';
import { disclosure, hideTip, showTipAt } from '../ui';
import { dateTime, int, num } from '../format';
import { linear } from './scale';

export interface TurnEvent {
  t: number; kind: 'merged' | 'rejected' | 'rolled_back' | 'deployed'; lever: string | null; approach: string; title: string;
  inferred: boolean; round: number | null; commit: string | null; why: string; result: string; turning: boolean;
  from_title?: string; points: { conc: number; tput_per_gpu: number | null; p90_intvty: number | null; mode?: string | null }[];
}
/** One option the stack considered: what it is, what it was predicted to gain, and why it was chosen, kept waiting or left out. */
export interface TurnOption { title: string; type: string; gain_pct: number | null; band_pct: number | null; reason: string }
export interface TurnDecision { t: number; round: number | null; kind: string; try: TurnOption[]; watch: TurnOption[]; skip: TurnOption[] }
export interface TurnData {
  decisions?: TurnDecision[];
  points: { t: number; conc: number; tput_per_gpu: number | null; p90_intvty: number | null; sample: boolean; mode?: string | null }[];
  events: TurnEvent[]; approaches: Record<string, string>; live: { release: string; t: number } | null;
  bars_by_kind?: Record<string, Record<string, { engine: string; tput_per_gpu: number | null; p90_intvty: number | null; mode?: string | null }>>;
  bars: Record<string, { engine: string; tput_per_gpu: number | null; p90_intvty: number | null; mode?: string | null }>;
  counts: Record<string, number>; now: number;
}
export type Metric = 'tput_per_gpu' | 'p90_intvty';
export const METRIC_LABEL: Record<Metric, string> = { tput_per_gpu: 'Total tok/s/GPU', p90_intvty: 'Interactivity, p90 (tok/s/user)' };

/** The concurrencies with a measured main deployment, fewest first. */
export function concs(d: TurnData): number[] {
  return [...new Set([...d.points.map((p) => p.conc), ...d.events.flatMap((e) => e.points.map((p) => p.conc))])]
    .filter((c): c is number => typeof c === 'number').sort((a, b) => a - b);
}

interface Step { t: number; v: number; event: TurnEvent | null; sample: boolean; mode: string | null }
const kindName = (k: string | null): string => (k ? `${k} measurements` : 'kind not recorded');
const DASH: Record<string, [string, string | undefined]> = { official: ['Dotted', '2 5'], fast: ['Solid', undefined] };
const dash = (k: string | null): [string, string | undefined] => DASH[k ?? ''] ?? ['Dashed', '9 5'];
/** The measured value after each change that reached the main deployment, in time order. */
export function steps(d: TurnData, conc: number, m: Metric): Step[] {
  const out: Step[] = d.points.filter((p) => p.conc === conc && p[m] !== null && p[m] !== undefined)
    .map((p) => ({ t: p.t, v: p[m] as number, event: null, sample: p.sample, mode: p.mode ?? null }));
  for (const e of d.events) {
    if (e.kind !== 'merged') continue;
    const q = e.points.find((p) => p.conc === conc);
    if (q && q[m] !== null && q[m] !== undefined) out.push({ t: e.t, v: q[m] as number, event: e, sample: false, mode: q.mode ?? null });
  }
  return out.sort((a, b) => a.t - b.t);
}

const W = 960, H = 424, L = 66, R = 24, T = 98, B = 114, LANE = H - 84, LANE2 = H - 44;

export function turningChart(d: TurnData, conc: number, m: Metric): HTMLElement {
  const line = steps(d, conc, m).filter((p) => p.mode === 'official');  // standard results only; shorter tests are development runs
  const host = h('div', { class: 'turn-chart' });
  const names = [...new Set(line.map((p) => p.mode))];
  if (names.length) host.append(h('div', { class: 'turn-legend turn-kinds' }, names.map((k) => `${dash(k)[0]} line: ${kindName(k)}.`).join(' ')));
  if (!line.length) {
    host.append(h('p', { class: 'subtle no-standard' }, 'No standard result yet, so there is nothing to draw. Development runs are listed on the Performance tab.'));
    return host;
  }
  // the reference's line for each kind of measurement this chart has: a fast point is never set against a one-hour line
  const ours = new Set(line.map((p) => p.mode ?? ''));
  const kindBars = Object.entries(d.bars_by_kind?.[String(conc)] ?? {}).filter(([k, b]) => ours.has(k) && b[m] !== null && b[m] !== undefined).map(([k, b]) => ({ k, engine: b.engine, v: b[m] as number }));
  const refs = line.map((p) => p.v).concat(kindBars.map((b) => b.v));
  const choices = d.decisions ?? [];
  const times = [...line.map((p) => p.t), ...d.events.map((e) => e.t), ...choices.map((c) => c.t)];
  const t0 = Math.min(...times), t1 = Math.max(...times, t0 + 1);
  const span = t1 - t0;
  const unit = span < 7200 ? 60 : 3600;
  const xs = linear(0, span / unit, L, W - R, 5, true);
  const x = (t: number): number => xs((t - t0) / unit);
  const y = linear(0, Math.max(...refs) * 1.12, H - B, T, 5, true);
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, width: '100%', class: 'chart-svg', role: 'img',
    'aria-label': `${METRIC_LABEL[m]} at ${conc} ${conc === 1 ? 'user' : 'users'} over the run, with ${d.events.filter((e) => e.turning).length} turning points` });
  for (const v of y.ticks) {
    svg.append(s('g', { class: 'grid' }, s('line', { x1: L, x2: W - R, y1: y(v), y2: y(v) })),
      s('text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, int(v)));
  }
  for (const v of xs.ticks) svg.append(s('text', { x: xs(v), y: H - B + 18, 'text-anchor': 'middle' }, `${num(v)} ${unit === 60 ? 'min' : 'h'}`));
  svg.append(s('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, class: 'axis' }));
  for (const b of kindBars) {
    svg.append(s('line', { class: 'turn-bar', 'data-kind': b.k, x1: L, x2: W - R, y1: y(b.v), y2: y(b.v), stroke: SERIES.vllm, 'stroke-width': 1.5, 'stroke-dasharray': b.k === 'official' ? '2 5' : '5 4' }),
      s('text', { x: W - R, y: y(b.v) - 6, 'text-anchor': 'end' }, `${b.engine}${b.k ? `, ${b.k}` : ''} ${int(b.v)}`));
  }
  // one line for each kind of measurement: a line never joins two kinds
  const kinds = [...new Set(line.map((p) => p.mode))].sort((a, b) => kindName(b).localeCompare(kindName(a)));
  for (const k of kinds) {
    const own = line.filter((p) => p.mode === k);
    let path = '';
    own.forEach((p, i) => { const px = x(p.t), py = y(p.v); path += i === 0 ? `M${px},${py}` : `H${px}V${py}`; });
    path += `H${x(t1)}`;
    svg.append(s('path', { d: path, class: 'turn-line', 'data-kind': k ?? '', stroke: SERIES.ours, fill: 'none', 'stroke-dasharray': dash(k)[1] }));
  }
  if (d.events.length) svg.append(s('text', { x: L, y: LANE + 26 }, 'Tried and refused'));
  for (const e of d.events.filter((q) => q.kind === 'rejected')) {
    const g = s('g', { class: 'turn-x', tabindex: 0, role: 'button', 'aria-label': `Refused: ${e.lever ?? e.title}` },
      s('path', { d: `M${x(e.t) - 4},${LANE + 36}l8,8m0,-8l-8,8`, stroke: SERIES.muted, 'stroke-width': 1.5, fill: 'none' }),
      s('circle', { cx: x(e.t), cy: LANE + 40, r: 10, fill: 'transparent' }));
    tip(g, [e], null);
    svg.append(g);
  }
  if (choices.some((c) => c.watch.length || c.skip.length)) {
    svg.append(s('text', { x: L, y: LANE2 + 26 }, 'Waiting and left out'));
    for (const c of choices) {
      const px = x(c.t), py = LANE2 + 40;
      if (c.skip.length) {
        const g = s('g', { class: 'turn-x', tabindex: 0, role: 'button', 'aria-label': `Round ${c.round ?? ''}: ${c.skip.length} options left out` },
          s('path', { d: `M${px + 4},${py}h10`, stroke: SERIES.muted, 'stroke-width': 1.5, fill: 'none' }),
          s('rect', { x: px + 1, y: py - 10, width: 18, height: 20, fill: 'transparent' }));
        optionTip(g, 'Left out', c.round, c.skip);
        svg.append(g);
      }
      if (c.watch.length) {
        const g = s('g', { class: 'turn-x', tabindex: 0, role: 'button', 'aria-label': `Round ${c.round ?? ''}: ${c.watch.length} options waiting` },
          s('circle', { cx: px - 6, cy: py, r: 4, fill: 'none', stroke: SERIES.muted, 'stroke-width': 1.5 }),
          s('circle', { cx: px - 6, cy: py, r: 10, fill: 'transparent' }));
        optionTip(g, 'Waiting', c.round, c.watch);
        svg.append(g);
      }
    }
  }
  const order = new Map(d.events.filter((e) => e.turning).map((e, i) => [e, i + 1]));
  const groups: { t: number; v: number; list: TurnEvent[] }[] = [];
  for (const p of line.filter((q) => q.event)) {
    const e = p.event as TurnEvent;
    if (!e.turning) {
      const px = x(p.t), py = y(p.v);
      const g = s('g', { class: 'turn-dot', tabindex: 0, role: 'button', 'aria-label': `${e.title}: ${e.lever ?? ''}` },
        s('circle', { cx: px, cy: py, r: 4, fill: SERIES.ours, stroke: SERIES.surface, 'stroke-width': 2 }));
      tip(g, [e], p.v);
      svg.append(g);
      continue;
    }
    const last = groups[groups.length - 1];
    if (last && Math.abs(x(last.t) - x(p.t)) < 30) { last.list.push(e); last.v = p.v; last.t = p.t; } else groups.push({ t: p.t, v: p.v, list: [e] });
  }
  const boxes: { x: number; y: number; half: number }[] = groups.map((q) => ({ x: x(q.t), y: y(q.v) - 0, half: 16 }));
  groups.forEach((q) => {
    const px = x(q.t), py = y(q.v);
    const first = order.get(q.list[0]) as number, lastN = order.get(q.list[q.list.length - 1]) as number;
    const tag = first === lastN ? String(first) : `${first}\u2013${lastN}`;
    const label = q.list.length > 2 ? `${q.list.length} changes of approach` : q.list.map((e) => e.title).join(' + ');
    const half = label.length * 3.6;
    const tx = Math.min(W - R - half, Math.max(L + half, px));
    // the first height where the label touches no other label or mark
    let up = 22;
    const hits = (u: number): boolean => boxes.some((b) => Math.abs(b.x - tx) < b.half + half + 6 && Math.abs(b.y - (py - u)) < 15);
    while (up < 82 && hits(up)) up += 14;
    boxes.push({ x: tx, y: py - up, half });
    const g = s('g', { class: 'turn-mark', tabindex: 0, role: 'button', 'aria-label': `Turning points ${tag}: ${label}` },
      s('circle', { cx: px, cy: py, r: tag.length > 2 ? 15 : 12, fill: SERIES.surface, stroke: SERIES.ours, 'stroke-width': 2.5 }),
      s('text', { x: px, y: py + 4, class: 'turn-n', 'text-anchor': 'middle' }, tag),
      s('text', { x: tx, y: py - up, class: 'turn-label', 'text-anchor': 'middle' }, label));
    tip(g, q.list, q.v);
    svg.append(g);
  });
  for (const e of d.events.filter((q) => q.kind === 'rolled_back')) {
    const px = x(e.t);
    const g = s('g', { class: 'turn-back', tabindex: 0, role: 'button', 'aria-label': `Undone: ${e.lever ?? ''}` },
      s('path', { d: `M${px - 7},${H - B - 2}h14l-7,10z`, class: 'bad-fill' }), s('text', { x: px, y: H - B + 24, 'text-anchor': 'middle' }, 'undone'));
    tip(g, [e], null);
    svg.append(g);
  }
  if (d.live) {
    const px = Math.min(W - R, Math.max(L, x(d.live.t)));
    svg.append(s('line', { x1: px, x2: px, y1: T - 12, y2: H - B, class: 'live-line' }), s('text', { x: px, y: T - 18, 'text-anchor': 'middle' }, 'in production'));
  }
  host.append(svg);
  return host;
}

/** The first plain clause of a gate's reason: the speed change, without the quality numbers behind it. */
const short = (r: string): string => r.split(';')[0].trim();

function tip(g: SVGElement, list: TurnEvent[], value: number | null): void {
  const body = (): HTMLElement => h('div', { class: 'tt' }, ...list.flatMap((e) => [
    h('div', { class: 'tt-title' }, e.turning ? `${e.from_title} \u2192 ${e.title}` : e.title),
    h('div', null, e.lever ?? ''),
    e.why ? h('div', { class: 'subtle' }, `Why: ${e.why}`) : null,
    e.result ? h('div', { class: 'subtle' }, `Result: ${short(e.result)}`) : null,
    h('div', { class: 'subtle' }, `${dateTime(e.t)}${e.commit ? `, commit ${e.commit.slice(0, 8)}` : ''}${e.inferred ? ', approach worked out from its description' : ''}`)]),
    value !== null ? h('div', { class: 'tt-row' }, h('span', { class: 'tt-k' }, 'Measured after'), h('span', { class: 'tt-v' }, num(value))) : null);
  const show = (): void => { const r = g.getBoundingClientRect(); showTipAt(r.left + r.width / 2, r.top, body()); };
  g.addEventListener('mouseenter', show);
  g.addEventListener('focus', show);
  g.addEventListener('mouseleave', () => hideTip());
  g.addEventListener('blur', () => hideTip());
}

const gain = (o: TurnOption): string => (o.gain_pct === null || o.gain_pct === undefined ? 'no prediction'
  : `predicted ${o.gain_pct > 0 ? '+' : ''}${num(o.gain_pct)}%`);
/** Best predicted gain first. */
const ranked = (list: TurnOption[]): TurnOption[] => [...list].sort((a, b) => (b.gain_pct ?? -1e9) - (a.gain_pct ?? -1e9));

function optionTip(g: SVGElement, what: string, round: number | null, list: TurnOption[]): void {
  const top = ranked(list).slice(0, 4);
  const body = (): HTMLElement => h('div', { class: 'tt' },
    h('div', { class: 'tt-title' }, `${what}: ${list.length} ${list.length === 1 ? 'option' : 'options'}${round !== null ? `, round ${round}` : ''}`),
    ...top.flatMap((o) => [h('div', null, `${o.title} (${gain(o)})`), h('div', { class: 'subtle' }, o.reason)]),
    list.length > top.length ? h('div', { class: 'subtle' }, `and ${list.length - top.length} more, in the list below`) : null);
  const show = (): void => { const r = g.getBoundingClientRect(); showTipAt(r.left + r.width / 2, r.top, body()); };
  g.addEventListener('mouseenter', show);
  g.addEventListener('focus', show);
  g.addEventListener('mouseleave', () => hideTip());
  g.addEventListener('blur', () => hideTip());
}

/** What the stack considered in each round, newest first: chosen, waiting and left out, each with its predicted gain and reason. */
export function decisionList(d: TurnData): HTMLElement | null {
  const all = (d.decisions ?? []).filter((c) => c.try.length || c.watch.length || c.skip.length);
  if (!all.length) return null;
  const part = (name: string, list: TurnOption[]): HTMLElement | null => (list.length ? h('div', { class: 'turn-part' },
    h('div', { class: 'medium' }, `${name}: ${list.length}`),
    h('ul', null, ...ranked(list).map((o) => h('li', null, `${o.title} `, h('span', { class: 'subtle' }, `${gain(o)}. ${o.reason}`))))) : null);
  const total = (k: 'try' | 'watch' | 'skip'): number => all.reduce((n, c) => n + c[k].length, 0);
  return disclosure(`Considered but not done: ${total('watch')} waiting, ${total('skip')} left out`, h('div', { class: 'turn-choices' },
    ...[...all].reverse().map((c) => h('section', null,
      h('div', { class: 'subtle' }, `${c.kind === 'kernel_order' ? 'Kernel round' : 'Round'} ${c.round ?? ''}, ${dateTime(c.t)}`),
      part('Chosen', c.try), part('Waiting', c.watch), part('Left out', c.skip)))));
}

/** The same decisions as a numbered list, newest first. */
export function turningList(d: TurnData): HTMLElement {
  const marks: TurnEvent[] = d.events.filter((e) => e.turning);
  const rows = marks.map((e, i) => ({ e, n: i + 1 })).reverse();
  if (!rows.length) return h('p', { class: 'subtle' }, 'No turning points yet.');
  return h('ol', { class: 'turn-list' }, rows.map(({ e, n }) => h('li', null,
    h('span', { class: 'turn-num' }, String(n)), h('div', null,
      h('div', { class: 'medium' }, `${e.from_title} → ${e.title}`),
      h('div', { class: 'subtle' }, e.lever ?? ''),
      e.why ? h('div', { class: 'subtle' }, `Why: ${e.why}`) : null,
      h('div', { class: 'subtle' }, `${short(e.result) || 'No measured result recorded'}${e.round !== null ? `, round ${e.round}` : ''}`)))));
}
