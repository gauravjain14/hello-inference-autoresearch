// Total tok/s/GPU against interactivity (p90 tok/s/user): the Pareto view of a serving engine.
// One axis per dimension; legend plus selective direct labels; per-point hover and keyboard focus; a table twin.
import { h, s } from '../dom';
import { axisFormatter, int, num, seconds } from '../format';
import { modeShort, usersLabel, type Pt } from '../model';
import { hideTip, showTipAt } from '../ui';
import { auto, type Scale } from './scale';
import type { Series } from './series';

export interface ChartOpts {
  height?: number;
  interactive?: boolean;
  labelLoads?: boolean;
  vline?: { x: number; label: string };  // a threshold on the interactivity axis, e.g. the user's service level
}

export function legend(series: Series[]): HTMLElement {
  return h('div', { class: 'legend', role: 'list', 'aria-label': 'Legend' }, series.map((sr) => h('span', { class: 'legend-item', role: 'listitem' },
    sr.marker === 'ring' ? h('span', { class: 'legend-ring', style: { borderColor: sr.color } })
      : sr.marker === 'ringdot' ? h('span', { class: 'legend-ring dotted', style: { borderColor: sr.color, color: sr.color } })
      : sr.dashed ? h('span', { class: 'legend-line dashed', style: { color: sr.color } })
        : sr.line ? h('span', { class: 'legend-key' }, h('span', { class: 'legend-line', style: { background: sr.color } }), h('span', { class: 'legend-key-dot', style: { background: sr.color } }))
          : h('span', { class: 'legend-dot', style: { background: sr.color } }),
    sr.label)));
}

export function pointTip(sr: Series, p: Pt): HTMLElement {
  return h('div', null,
    h('div', { class: 'tt-title' }, h('span', { class: 'tt-key', style: { background: sr.color } }), sr.label),
    row('Load', usersLabel(p.conc)),
    row('Total tok/s/GPU', int(p.y)),
    row('Interactivity', `${num(p.x)} tok/s/user`),
    p.ttft !== null ? row('TTFT, p90', seconds(p.ttft)) : null,
    sr.role !== 'goal' ? row('Measurement', `${modeShort(p.mode)}${p.sample ? ', simulated' : ''}`) : null,
    p.runId ? row('Run', p.runId) : null);
}

function row(k: string, v: string): HTMLElement {
  return h('div', { class: 'tt-row' }, h('span', { class: 'tt-k' }, k), h('span', { class: 'tt-v' }, v));
}

export function paretoChart(series: Series[], o: ChartOpts = {}): HTMLElement {
  const wrap = h('div', { class: 'chart', style: { height: `${o.height ?? 400}px` } });
  const draw = () => {
    const W = Math.max(320, wrap.clientWidth);
    const H = o.height ?? 400;
    wrap.replaceChildren(render(series, W, H, o));
  };
  const ro = new ResizeObserver(() => draw());
  ro.observe(wrap);
  requestAnimationFrame(draw);
  return wrap;
}

function render(series: Series[], W: number, H: number, o: ChartOpts): SVGSVGElement {
  const M = { l: 64, r: 136, t: 16, b: 52 };
  const all = series.flatMap((sr) => sr.points);
  const xs = all.map((p) => p.x).concat(o.vline ? [o.vline.x] : []);
  const ys = all.map((p) => p.y);
  const x = auto(Math.min(...xs), Math.max(...xs), M.l, W - M.r);
  const y = auto(Math.min(...ys), Math.max(...ys), H - M.b, M.t);
  const svg = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: 'chart-svg', role: 'img',
    'aria-label': `Total tok/s/GPU against interactivity. ${series.map((sr) => sr.label).join(', ')}.` });

  // grid and axes
  const g = s('g', { class: 'grid' });
  for (const t of y.ticks) g.appendChild(s('line', { x1: M.l, x2: W - M.r, y1: y(t), y2: y(t) }));
  for (const t of x.ticks) g.appendChild(s('line', { y1: M.t, y2: H - M.b, x1: x(t), x2: x(t) }));
  svg.appendChild(g);
  svg.appendChild(s('line', { class: 'axis', x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }));
  svg.appendChild(s('line', { class: 'axis', x1: M.l, x2: M.l, y1: M.t, y2: H - M.b }));
  const ticks = s('g', { class: 'ticks' });
  const fy = axisFormatter(y.ticks);
  const xt = thin(x.ticks, x, 44);
  const fx = axisFormatter(xt);
  for (const t of y.ticks) ticks.appendChild(s('text', { x: M.l - 8, y: y(t), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, fy(t)));
  for (const t of xt) ticks.appendChild(s('text', { x: x(t), y: H - M.b + 18, 'text-anchor': 'middle' }, fx(t)));
  svg.appendChild(ticks);
  svg.appendChild(s('text', { class: 'axis-title', x: (M.l + W - M.r) / 2, y: H - 10, 'text-anchor': 'middle' },
    `Interactivity, p90 (tok/s/user)${x.log ? ', log scale' : ''}  →`));
  svg.appendChild(s('text', { class: 'axis-title', x: 14, y: (M.t + H - M.b) / 2, transform: `rotate(-90 14 ${(M.t + H - M.b) / 2})`, 'text-anchor': 'middle' },
    `Total tok/s/GPU${y.log ? ', log scale' : ''}  →`));

  if (o.vline) {
    const vx = x(o.vline.x);
    svg.appendChild(s('rect', { class: 'slo-zone', x: vx, y: M.t, width: Math.max(0, W - M.r - vx), height: H - M.b - M.t }));
    svg.appendChild(s('line', { class: 'slo-line', x1: vx, x2: vx, y1: M.t, y2: H - M.b }));
    svg.appendChild(s('text', { class: 'slo-label', x: vx + 6, y: M.t + 14 }, o.vline.label));
  }

  // series: lines under markers; reference series first so ours sits on top
  const order = [...series].sort((a, b) => rank(a) - rank(b));
  const lines = s('g');
  const marks = s('g');
  for (const sr of order) {
    const p = sr.points;
    if (sr.line && p.length > 1) {
      lines.appendChild(s('path', { d: p.map((q, i) => `${i ? 'L' : 'M'}${x(q.x).toFixed(1)},${y(q.y).toFixed(1)}`).join(''), fill: 'none', stroke: sr.color,
        'stroke-width': sr.role === 'goal' ? 1.5 : 2, 'stroke-dasharray': sr.dashed ? '6 5' : undefined, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        opacity: sr.role === 'goal' ? 0.75 : 1 }));
    }
    if (sr.marker === 'none') continue;
    for (const q of p) {
      const cx = x(q.x);
      const cy = y(q.y);
      marks.appendChild(marker(sr, cx, cy));
    }
  }
  svg.append(lines, marks);

  // direct labels: each series at its most interactive end; a label that would collide is left to the legend
  const boxes: { x: number; y: number; w: number; h: number }[] = [];
  const labels = s('g', { class: 'dlabels' });
  const taken = (b: { x: number; y: number; w: number; h: number }) => boxes.some((o2) => b.x < o2.x + o2.w && b.x + b.w > o2.x && b.y < o2.y + o2.h && b.y + b.h > o2.y);
  if (o.labelLoads !== false) {
    const oursS = series.find((sr) => sr.role === 'ours');
    if (oursS && oursS.points.length <= 8) for (const q of oursS.points) {
      const w = usersLabel(q.conc).length * 6.6 + 4;  // the words' real width, so the labels after it can make room
      const bx = { x: x(q.x) - w / 2, y: y(q.y) - 26, w, h: 14 };
      if (taken(bx)) continue;
      boxes.push(bx);
      labels.appendChild(s('text', { class: 'load-label', x: x(q.x), y: y(q.y) - 14, 'text-anchor': 'middle' }, usersLabel(q.conc)));
    }
  }
  for (const sr of order.filter((x) => x.pointLabel)) for (const q of sr.points) {
    const w = sr.pointLabel!.length * 6.6 + 4;
    const bx = { x: x(q.x) - w - 10, y: y(q.y) - 8, w, h: 16 };
    if (taken(bx)) continue;
    boxes.push(bx);
    labels.appendChild(s('text', { x: x(q.x) - 10, y: y(q.y), 'dominant-baseline': 'middle', 'text-anchor': 'end' }, sr.pointLabel!));
  }
  for (const sr of order.slice().reverse()) {
    if (!sr.points.length || sr.pointLabel) continue;
    const end = sr.points.reduce((a, b) => (b.x > a.x ? b : a));
    const tx = x(end.x) + 10;
    const ty = y(end.y);
    const w = sr.label.length * 6.6 + 4;
    const right = tx + w < W - 4;
    const bx = { x: right ? tx : x(end.x) - 10 - w, y: ty - 8, w, h: 16 };
    if (taken(bx)) continue;
    boxes.push(bx);
    labels.appendChild(s('text', { x: right ? tx : x(end.x) - 10, y: ty, 'dominant-baseline': 'middle', 'text-anchor': right ? 'start' : 'end' }, sr.label));
  }
  svg.appendChild(labels);

  // hover and focus: a 24 px target around every point
  if (o.interactive !== false) {
    const hits = s('g', { class: 'hits' });
    for (const sr of order) {
      if (sr.marker === 'none') continue;
      for (const q of sr.points) {
        const cx = x(q.x);
        const cy = y(q.y);
        const hl = s('circle', { cx, cy, r: 8, fill: 'none', stroke: sr.color, 'stroke-width': 2, opacity: 0, class: 'hl' });
        const hit = s('circle', { cx, cy, r: 12, fill: 'transparent', tabindex: 0, role: 'img', class: 'hit',
          'aria-label': `${sr.label}, ${usersLabel(q.conc)}: ${int(q.y)} total tok/s/GPU at ${num(q.x)} tok/s/user` });
        const show = () => {
          hl.setAttribute('opacity', '1');
          const r = hit.getBoundingClientRect();
          showTipAt(r.left + r.width / 2, r.top + r.height / 2, pointTip(sr, q));
        };
        const hide = () => {
          hl.setAttribute('opacity', '0');
          hideTip();
        };
        hit.addEventListener('pointerenter', show);
        hit.addEventListener('pointerleave', hide);
        hit.addEventListener('focus', show);
        hit.addEventListener('blur', hide);
        hits.append(hl, hit);
      }
    }
    svg.appendChild(hits);
  }
  return svg;
}

export function marker(sr: Series, cx: number, cy: number): SVGElement {
  if (sr.marker === 'ring') return s('circle', { cx, cy, r: 5, fill: 'var(--chart-surface)', stroke: sr.color, 'stroke-width': 2.5 });
  if (sr.marker === 'ringdot') return s('g', null, s('circle', { cx, cy, r: 5.5, fill: 'var(--chart-surface)', stroke: sr.color, 'stroke-width': 2.5 }), s('circle', { cx, cy, r: 2, fill: sr.color }));
  return s('circle', { cx, cy, r: sr.role === 'ours' ? 5 : 4, fill: sr.color, stroke: 'var(--chart-surface)', 'stroke-width': 2 });
}

function rank(sr: Series): number {
  return { goal: 0, published: 1, reference: 2, calibration: 3, first: 4, ours: 5 }[sr.role];
}

/** Drop x ticks that would crowd each other. */
export function thin(ticks: number[], sc: Scale, minPx: number): number[] {
  const out: number[] = [];
  for (const t of ticks) if (!out.length || Math.abs(sc(t) - sc(out[out.length - 1])) >= minPx) out.push(t);
  return out;
}
