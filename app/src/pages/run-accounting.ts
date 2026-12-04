// Time accounting: each part of a step, measured against its hardware floor, per load regime.
import type { AccountingRow } from '../api';
import { h } from '../dom';
import { num } from '../format';
import { areaLabel } from '../model';
import { statusIcon, tip } from '../ui';

function ms(v: number): string {
  if (v === 0) return '0';
  if (v < 0.1) return `${num(v * 1000)} µs`;
  return `${num(v)} ms`;
}

export function accountingTable(rows: AccountingRow[]): HTMLElement {
  const regimes = [...new Set(rows.map((r) => r.regime))];
  const body: HTMLElement[] = [];
  for (const reg of regimes) {
    const rs = rows.filter((r) => r.regime === reg);
    const total = rs.find((r) => r.total);
    const parts = rs.filter((r) => !r.total).sort((a, b) => b.gap_ms - a.gap_ms);
    const scale = Math.max(...parts.map((r) => Math.max(r.measured_ms, r.floor_ms)), 1e-9);
    body.push(h('tr', { class: 'acct-regime' },
      h('td', null, reg.replace(/^decode b(\d+)/, 'Decode, batch $1').replace(/^prefill/, 'Prefill').replace(' @', ' at ')),
      h('td', { class: 'num' }, total ? ms(total.measured_ms) : ''),
      h('td', { class: 'num' }, total ? ms(total.floor_ms) : ''),
      h('td', { class: 'num' }, total ? `${num(total.measured_ms / Math.max(total.floor_ms, 1e-9))}× the floor` : ''),
      h('td', null), h('td', null)));
    for (const r of parts) {
      const bar = h('div', { class: 'acct-bar', role: 'img', 'aria-label': `measured ${ms(r.measured_ms)}, floor ${ms(r.floor_ms)}` },
        h('span', { class: 'floor', style: { width: `${(r.floor_ms / scale) * 100}%` } }),
        h('span', { class: 'measured', style: { width: `${Math.max(1, (r.measured_ms / scale) * 100)}%` } }));
      tip(bar, r.basis ? `Floor: ${r.basis}` : 'Measured against its floor');
      body.push(h('tr', null,
        h('td', null, h('div', { class: 'medium' }, r.phase.replace(/^\w/, (c) => c.toUpperCase())), r.lane ? h('div', { class: 'cell-sub' }, `Lane: ${areaLabel(r.lane)}`) : null),
        h('td', { class: 'num' }, ms(r.measured_ms)),
        h('td', { class: 'num' }, ms(r.floor_ms)),
        h('td', { class: 'num' }, r.gap_ms > 0 ? `+${ms(r.gap_ms)}` : h('span', { class: 'faint' }, 'none'), r.gap_pct !== null && r.gap_pct !== undefined ? h('div', { class: 'cell-sub' }, `${num(r.gap_pct)}% of the step`) : null),
        h('td', null, bar),
        h('td', { class: 'nowrap' }, r.at_floor ? statusIcon('checkCircle', 'good', 'At the floor') : statusIcon('circle', 'neutral', 'Open'))));
    }
  }
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact acct-table' },
    h('thead', null, h('tr', null, h('th', null, 'Part of the step'), h('th', { class: 'num' }, 'Measured'), h('th', { class: 'num' }, 'Floor'), h('th', { class: 'num' }, 'Gap'),
      h('th', null, h('span', { class: 'row gap-half' }, h('span', { class: 'legend-swatch', style: { background: 'var(--accent)' } }), 'measured', h('span', { class: 'legend-swatch', style: { background: 'var(--band-fill)' } }), 'floor')),
      h('th', null, 'State'))),
    h('tbody', null, body)));
}
