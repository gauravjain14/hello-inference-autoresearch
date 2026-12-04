// Development runs, not standard: every measured point that did not use the standard settings, with its own settings. Never set
// against a reference: ours and the reference's are two lists, with no ratios.
import type { RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, int, num, seconds } from '../format';
import { STANDARD, devPoints, type Pt } from '../model';
import { disclosure } from '../ui';

const settings = (p: Pt): string => [p.durationS ? `${int(Math.round(p.durationS))} s a load` : null, p.mode ? `${p.mode} mode` : null, p.settings, p.note].filter(Boolean).join('. ') || 'not recorded';
function list(title: string, points: Pt[], engine: (p: Pt) => string): HTMLElement | null {
  if (!points.length) return null;
  return h('div', { class: 'stack gap-1' }, h('div', { class: 'medium' }, title), h('div', { class: 'table-wrap' }, h('table', { class: 'table compact dev-table' },
    h('thead', null, h('tr', null, h('th', null, 'Engine'), h('th', { class: 'num' }, 'Users'), h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Output tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity, p90'), h('th', { class: 'num' }, 'TTFT, p90'), h('th', null, 'Requests'), h('th', null, 'Settings'), h('th', { class: 'num' }, 'Measured'))),
    h('tbody', null, points.map((p) => h('tr', null,
      h('td', null, h('span', { class: 'mono t-13' }, engine(p)), p.sample ? h('div', { class: 'cell-sub' }, 'simulated') : null),
      h('td', { class: 'num' }, int(p.conc)), h('td', { class: 'num' }, int(p.y)), h('td', { class: 'num' }, typeof p.outputY === 'number' ? num(p.outputY) : 'not recorded'),
      h('td', { class: 'num' }, num(p.x)), h('td', { class: 'num' }, p.ttft === null ? 'not recorded' : seconds(p.ttft)),
      h('td', null, p.requests === null ? 'not recorded' : int(p.requests), p.valid ? null : h('div', { class: 'cell-sub warn-text' }, `not valid: ${p.invalidReason ?? 'no reason on record'}`)),
      h('td', { class: 't-13 dev-settings' }, settings(p)), h('td', { class: 'num nowrap' }, p.t ? dateTime(p.t) : '')))))));
}

export function devRuns(run: RunDetail): HTMLElement | null {
  const d = devPoints(run), n = d.ours.length + d.ref.length;
  if (!n) return null;
  return disclosure(`Development runs, not standard (${int(n)})`, h('div', { class: 'stack gap-2 dev-runs' },
    h('div', { class: 'subtle t-13' }, `These did not use the standard settings (${STANDARD}), so they are not results and are not compared with a reference. Each shows its own settings.`),
    list('Our engine', d.ours, (p) => (p.commit ? p.commit.slice(0, 7) : p.engine ?? 'not recorded')),
    list('The reference engine', d.ref, (p) => p.engine ?? 'not recorded')));
}
