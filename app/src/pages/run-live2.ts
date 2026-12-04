// Live: what the live system did with this engine, from its own ledger (arc/live2_app.py). Void records stay, marked void.
import { api, type RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, int, stamp } from '../format';
import { badge, banner, card, emptyState, loadingBlock } from '../ui';

export interface LiveEvent { t: number | null; stream: string; line: number; kind: string; text: string; void: boolean; void_why: string | null }
export interface LiveRun {
  line: string; events: LiveEvent[]; void: { t: number | null; what: string; why: string; by: string }[];
  promoted: { version: string; engine: string | null; t: number | null; why: string } | null; tries: number; split: number | null; verdicts: number;
  last_record: number | null; limits: { source: string | null; bullets: string[]; promotion: string }; chain: Record<string, boolean>;
  other_records: { live: number }; folder: string;
}
const nth = (n: number) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] ?? 'th'}`;
const tone = (e: LiveEvent): string => (e.void ? 'neutral' : e.kind === 'deploy_failed' || /: worse|rolled back|regressed/.test(e.text) || e.kind === 'rollback_done' && /regressed|not shown/.test(e.text) ? 'bad'
  : e.kind === 'kill_switch' || e.kind === 'drift' || e.kind === 'records_void' ? 'warn' : e.kind === 'canary_ended' && /promoted/.test(e.text) ? 'good' : 'neutral');

export function live2Tab(el: HTMLElement, run: RunDetail): () => void {
  const host = h('div', null, loadingBlock('Reading the live system\u2019s records'));
  el.append(host);
  let alive = true;
  api.liveRun(run.id).then((d) => { if (alive) host.replaceChildren(view(d)); }).catch((e) => {
    if (alive) host.replaceChildren(card({ body: emptyState({ icon: 'wifiOff', title: 'The live system\u2019s records could not be read', body: e instanceof Error ? e.message : 'The app service did not answer.' }) }));
  });
  return () => { alive = false; };
}

function view(d: LiveRun): HTMLElement {
  const broken = Object.entries(d.chain).filter(([, ok]) => !ok).map(([k]) => k);
  const item = (k: string, ...v: (string | HTMLElement | null)[]) => [h('dt', null, k), h('dd', null, ...v)];
  return h('div', { class: 'stack gap-3 live2' },
    banner('warn', 'info', h('strong', null, 'Test traffic, not real users. '), 'A generator made every request. Live speeds are not shown: they are not to be quoted.'),
    broken.length ? banner('bad', 'alertCircle', h('strong', null, 'Some records do not check out. '), `The chain is broken in: ${broken.join(', ')}.`) : null,
    card({ title: 'The live system', sub: `From the ledger of ${d.line}`, body: h('dl', { class: 'kv' },
      ...(d.promoted ? item('Released', `Engine ${d.promoted.engine ?? 'not recorded'} as ${d.promoted.version}, ${dateTime(d.promoted.t)}. ${d.promoted.why.charAt(0).toUpperCase()}${d.promoted.why.slice(1)}.`) : item('Released', 'Nothing was promoted.')),
      ...item('Tries', d.promoted ? `It was promoted on its ${nth(d.tries)} try as a canary.` : 'No promotion on record.'),
      ...(d.split !== null ? item('Traffic split', `${int(Math.round(d.split * 100))}% of new sessions went to the canary in the ${int(d.verdicts)} verdicts that promoted it. The plan was 50%.`) : []),
      ...item('What a promotion means', d.limits.promotion.replace(/^What a promotion means: (.)/, (_, c: string) => c.toUpperCase()) || 'The document that says so could not be read.'),
      ...item('Last record', d.last_record ? `${dateTime(d.last_record)}. Nothing on record after that, so nothing shows that it is serving now.` : 'none'),
      ...item('Where it is', h('span', { class: 'mono t-13' }, d.folder))) }),
    card({ title: 'What to know before relying on it', sub: d.limits.source ? `In the live lane\u2019s words, from ${d.limits.source}` : undefined,
      body: d.limits.bullets.length ? h('ul', { class: 'live-limits' }, d.limits.bullets.map((b) => h('li', null, b))) : h('p', { class: 'subtle' }, 'The document with the limits could not be read.') }),
    d.void.length ? card({ title: 'Records declared void', sub: 'They stay in the timeline, marked void. Nothing was edited or removed.', body: h('div', { class: 'stack gap-2' }, d.void.map((v) => h('div', null,
      h('div', { class: 'medium' }, `${dateTime(v.t)}, by ${v.by}`), h('div', null, `Void: ${v.what}`), h('div', { class: 'subtle' }, `Why: ${v.why}`)))) }) : null,
    card({ title: 'Timeline', sub: `${int(d.events.length)} events, oldest first. ${int(d.other_records.live)} routine records (data pulls, traffic profiles and the like) are left out, and so are records that repeat another.`,
      body: h('ul', { class: 'activity live-events' }, d.events.map((e) => h('li', { class: e.void ? 'is-void' : '' },
        h('span', { class: ['activity-dot', `tone-${tone(e)}`] }),
        h('span', { class: 'activity-text grow' }, e.void ? h('span', { class: 'row gap-half wrap' }, badge('Void', 'warn'), h('span', { class: 'subtle' }, `${e.void_why}. `)) : null, e.text),
        h('span', { class: 'activity-time num', title: `${e.stream} record ${e.line}` }, stamp(e.t))))) }));
}
