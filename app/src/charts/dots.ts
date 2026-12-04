// TTFT (time to first token) by load: one row per load, one dot per series, on a shared axis.
// And small band bullets for correctness: where our value sits against the reference's own band.
import { h, s } from '../dom';
import { seconds, sci, pct, num } from '../format';
import { usersLabel, type Pt } from '../model';
import { hideTip, showTipAt } from '../ui';
import { marker, pointTip, thin } from './pareto';
import { auto, log as logScale } from './scale';
import type { Series } from './series';

export function ttftChart(series: Series[]): HTMLElement {
  const use = series.filter((sr) => sr.role !== 'goal' && sr.points.some((p) => p.ttft !== null));
  const loads = [...new Set(use.flatMap((sr) => sr.points.filter((p) => p.ttft !== null).map((p) => p.conc)))].sort((a, b) => a - b);
  const rowH = 36;
  const H = loads.length * rowH + 56;
  const wrap = h('div', { class: 'chart', style: { height: `${H}px` } });
  const draw = () => {
    const W = Math.max(320, wrap.clientWidth);
    const M = { l: 104, r: 24, t: 8, b: 44 };
    const vals = use.flatMap((sr) => sr.points.map((p) => p.ttft)).filter((v): v is number => v !== null && v > 0);
    const x = auto(Math.min(...vals), Math.max(...vals), M.l, W - M.r);
    const svg = s('svg', { width: W, height: H, class: 'chart-svg', role: 'img', 'aria-label': 'TTFT (time to first token), p90, by load' });
    const g = s('g', { class: 'grid' });
    for (const t of x.ticks) g.appendChild(s('line', { x1: x(t), x2: x(t), y1: M.t, y2: H - M.b }));
    svg.appendChild(g);
    svg.appendChild(s('line', { class: 'axis', x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }));
    const tk = s('g', { class: 'ticks' });
    for (const t of thin(x.ticks, x, 48)) tk.appendChild(s('text', { x: x(t), y: H - M.b + 18, 'text-anchor': 'middle' }, seconds(t)));
    svg.appendChild(tk);
    svg.appendChild(s('text', { class: 'axis-title', x: (M.l + W - M.r) / 2, y: H - 8, 'text-anchor': 'middle' },
      `TTFT (time to first token), p90${x.log ? ', log scale' : ''}  (lower is better)`));
    loads.forEach((c, i) => {
      const cy = M.t + i * rowH + rowH / 2;
      svg.appendChild(s('text', { class: 'row-label', x: M.l - 12, y: cy, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, usersLabel(c)));
      svg.appendChild(s('line', { class: 'row-rule', x1: M.l, x2: W - M.r, y1: cy, y2: cy }));
      const here = use.flatMap((sr) => sr.points.filter((p) => p.conc === c && p.ttft !== null).map((p) => ({ sr, p })));
      const xsAt = here.map((d) => x(d.p.ttft!));
      if (xsAt.length > 1) svg.appendChild(s('line', { class: 'span', x1: Math.min(...xsAt), x2: Math.max(...xsAt), y1: cy, y2: cy }));
      for (const { sr, p } of here) {
        const cx = x(p.ttft!);
        svg.appendChild(marker(sr, cx, cy));
        const hit = s('circle', { cx, cy, r: 12, fill: 'transparent', tabindex: 0, class: 'hit', role: 'img',
          'aria-label': `${sr.label}, ${usersLabel(c)}: TTFT ${seconds(p.ttft)}` });
        const show = () => {
          const r = hit.getBoundingClientRect();
          showTipAt(r.left + r.width / 2, r.top + r.height / 2, pointTip(sr, p));
        };
        hit.addEventListener('pointerenter', show);
        hit.addEventListener('focus', show);
        hit.addEventListener('pointerleave', hideTip);
        hit.addEventListener('blur', hideTip);
        svg.appendChild(hit);
      }
    });
    wrap.replaceChildren(svg);
  };
  new ResizeObserver(draw).observe(wrap);
  requestAnimationFrame(draw);
  return wrap;
}

/** A single bullet: the band the reference allows, and where we sit. */
export function bandBullet(o: { ours: number; band: number | null; better: 'lower' | 'higher'; unit: 'pct' | 'num' | 'sci'; width?: number }): SVGSVGElement {
  const W = o.width ?? 200;
  const H = 24;
  const fmt = (v: number) => (o.unit === 'pct' ? pct(v) : o.unit === 'sci' ? sci(v) : num(v));
  const lo = o.unit === 'pct' ? Math.min(o.ours, o.band ?? o.ours) * 0.97 : 0;
  const hi = o.unit === 'pct' ? 1 : Math.max(o.ours, o.band ?? 0) * 1.35;
  const sx = (v: number) => 4 + ((v - lo) / (hi - lo || 1)) * (W - 8);
  const svg = s('svg', { width: W, height: H, class: 'bullet', role: 'img',
    'aria-label': `ours ${fmt(o.ours)}${o.band !== null ? `, band ${fmt(o.band)}` : ''}` });
  svg.appendChild(s('rect', { x: 4, y: 10, width: W - 8, height: 4, rx: 2, class: 'bullet-track' }));
  if (o.band !== null) {
    const a = o.better === 'lower' ? sx(lo) : sx(o.band);
    const b = o.better === 'lower' ? sx(o.band) : sx(hi);
    svg.appendChild(s('rect', { x: a, y: 8, width: Math.max(2, b - a), height: 8, rx: 2, class: 'bullet-band' }));
    svg.appendChild(s('line', { x1: sx(o.band), x2: sx(o.band), y1: 4, y2: 20, class: 'bullet-edge' }));
  }
  svg.appendChild(s('circle', { cx: sx(o.ours), cy: 12, r: 5, class: 'bullet-ours' }));
  return svg;
}

/** Each gated change's KL divergence against the gate's threshold, on a log axis. */
export function klStrip(items: { label: string; kl: number; pass: boolean }[], threshold: number | null): HTMLElement {
  const H = 112;
  const wrap = h('div', { class: 'chart', style: { height: `${H}px` } });
  const draw = () => {
    const W = Math.max(320, wrap.clientWidth);
    const M = { l: 16, r: 16, t: 24, b: 44 };
    const vals = items.map((i) => i.kl).concat(threshold ? [threshold] : []).filter((v) => v > 0);
    if (!vals.length) return;
    const x = logScale(Math.min(...vals), Math.max(...vals), M.l, W - M.r);
    const svg = s('svg', { width: W, height: H, class: 'chart-svg', role: 'img', 'aria-label': 'KL divergence of each gated change against the threshold' });
    const cy = M.t + 20;
    svg.appendChild(s('line', { class: 'axis', x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }));
    const tk = s('g', { class: 'ticks' });
    for (const t of thin(x.ticks, x, 56)) tk.appendChild(s('text', { x: x(t), y: H - M.b + 18, 'text-anchor': 'middle' }, sci(t, 1)));
    svg.appendChild(tk);
    svg.appendChild(s('text', { class: 'axis-title', x: (M.l + W - M.r) / 2, y: H - 6, 'text-anchor': 'middle' }, 'Divergence from the reference (KL, log scale)  →'));
    if (threshold) {
      svg.appendChild(s('rect', { x: M.l, y: M.t, width: Math.max(0, x(threshold) - M.l), height: H - M.b - M.t, class: 'pass-zone' }));
      svg.appendChild(s('line', { x1: x(threshold), x2: x(threshold), y1: M.t - 8, y2: H - M.b, class: 'threshold' }));
      svg.appendChild(s('text', { class: 'threshold-label', x: x(threshold) + 6, y: M.t - 2 }, `Gate: ${sci(threshold, 1)}`));
    }
    items.forEach((it, i) => {
      const cx = x(it.kl);
      const jitter = ((i % 5) - 2) * 4;
      const mark = it.pass
        ? s('circle', { cx, cy: cy + jitter, r: 4.5, class: 'kl-pass' })
        : s('path', { d: `M${cx - 4},${cy + jitter - 4}L${cx + 4},${cy + jitter + 4}M${cx + 4},${cy + jitter - 4}L${cx - 4},${cy + jitter + 4}`, class: 'kl-fail' });
      svg.appendChild(mark);
      const hit = s('circle', { cx, cy: cy + jitter, r: 12, fill: 'transparent', class: 'hit', tabindex: 0, role: 'img',
        'aria-label': `${it.label}: KL ${sci(it.kl)}, ${it.pass ? 'passed' : 'failed'}` });
      const show = () => {
        const r = hit.getBoundingClientRect();
        showTipAt(r.left + r.width / 2, r.top + r.height / 2, h('div', null, h('div', { class: 'tt-title' }, it.label),
          h('div', { class: 'tt-row' }, h('span', { class: 'tt-k' }, 'KL divergence'), h('span', { class: 'tt-v' }, sci(it.kl))),
          h('div', { class: 'tt-row' }, h('span', { class: 'tt-k' }, 'Gate'), h('span', { class: 'tt-v' }, it.pass ? 'passed' : 'failed'))));
      };
      hit.addEventListener('pointerenter', show);
      hit.addEventListener('focus', show);
      hit.addEventListener('pointerleave', hideTip);
      hit.addEventListener('blur', hideTip);
      svg.appendChild(hit);
    });
    wrap.replaceChildren(svg);
  };
  new ResizeObserver(draw).observe(wrap);
  requestAnimationFrame(draw);
  return wrap;
}

export type { Pt };
