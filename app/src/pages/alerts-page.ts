// Alerts (/alerts, docs/app_ia.md job 9): what is firing now, every rule in plain words with whether it watches and
// why not, the history of state changes, and where alerts are sent (webhook, Slack, email relay) with each delivery.
// The owner sets a rule's target and adds or turns off a destination; each is recorded with who and why.
// Data: GET /api/app/alerts and /api/app/notifications (arc/alerts.py).
import { PRODUCT } from '../config';
import { h } from '../dom';
import { num } from '../format';
import { clock, sources } from './model-page';
import { action, secretBox, shownOnce, write } from './deployments-page';

interface Rule { id: string; alert: string; scope: Record<string, string>; target: number | null; window_min: number | null; param: Record<string, unknown>;
  enabled: boolean; by: string; active: boolean; inactive_because: string | null }
interface State { rule: string; alert: string; subject: string; state: 'firing' | 'resolved' | 'ok'; since?: number | string | null; t?: number | string | null;
  value?: number | null; target?: number | null; evidence?: unknown; summary?: string | null }
interface Finding { subject: string; line: string; scope: string; since: string | null; summary: string; value: number;
  evidence: { run: string; stream: string; record: number; t: string; title: string | null }[] }
interface Alerts { open_findings?: Finding[]; rules: Rule[]; current: State[]; firing: number; history: State[]; kinds: Record<string, { scope: string; target: number | null; unit: string | null; window_min: number | null }>; now: number }
interface Notes { subscriptions: { id: string; channel: string; url?: string | null; to?: string | null; events: string[]; enabled: boolean; by?: string; t?: number | string }[];
  deliveries: { t?: number | string; subscription?: string; status?: number | null; ok?: boolean; error?: string | null; event?: string; attempt?: number }[]; channels: string[] }

// the kinds with a threshold the owner sets (arc/alerts.py KINDS: a target in their unit); the others fire on an event
const TARGETED = new Set(['latency_p95', 'error_rate', 'cost_per_1m', 'run_stalled', 'lease_stuck']);
const UNIT: Record<string, string> = { s: 'seconds', share: 'share of requests, 0 to 1', minutes: 'minutes', 'USD per 1M tokens': 'dollars per 1M tokens' };
const when = (t: number | string | null | undefined) => (t == null ? '' : clock(typeof t === 'number' ? t : Date.parse(String(t)) / 1000));

/** A rule in the words of what it watches: its threshold and window when it has them. */
function ruleText(r: Rule, unit: string | null): string {
  const tgt = r.target, win = r.window_min ? ` over ${r.window_min >= 60 ? `${num(r.window_min / 60)} h` : `${r.window_min} min`}` : '';
  switch (r.alert) {
    case 'latency_p95': return `Latency p95 above ${tgt != null ? `${num(tgt)} s` : 'a target'}${win}`;
    case 'error_rate': return `More than ${tgt != null ? `${num(tgt * 100)}%` : 'a share'} of requests fail${win}`;
    case 'cost_per_1m': return `Cost above ${tgt != null ? `$${num(tgt)}` : 'a target'} per 1M tokens${win}`;
    case 'traffic_shift': return 'Live traffic shifts away from what was measured';
    case 'sweep_point_lost': return 'The serving setting falls below vLLM at a load of the sweep';
    case 'gate_failed': return 'A setting’s quality gate fails';
    case 'proposal_waiting': return 'A run’s proposal waits for review';
    case 'run_halted': return 'A run stops early: failed, out of budget or time, or its process died';
    case 'run_stalled': return `A running run records nothing for ${tgt ?? 60} minutes`;
    case 'lease_stuck': return `Work waits more than ${tgt ?? 120} minutes for a GPU`;
    case 'unleased_gpu': return 'A GPU runs on Modal that no lease covers';
    case 'gpu_over_cap': return 'More GPUs run on Modal than the operator\u2019s cap';
    case 'quality_open': return 'A served version has an open correctness finding';
    case 'slo_burn': return 'The endpoint uses up its error budget faster than its objective allows';
    case 'crash_loop': return 'A served app restarts again and again';
    default: return `${r.alert.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase())}${tgt != null ? ` above ${num(tgt)}${unit ? ` ${unit}` : ''}` : ''}`;
  }
}

export function alertsPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  const load = () => Promise.all([fetch('/api/app/alerts').then((r) => (r.ok ? r.json() : Promise.reject(r.status))) as Promise<Alerts>,
    fetch('/api/app/notifications').then((r) => (r.ok ? r.json() : null)).catch(() => null) as Promise<Notes | null>]).then(([a, n]) => {
    if (!alive) return;
    const now = JSON.stringify([a.rules, a.current, a.history.length, n?.subscriptions, n?.deliveries.length]);
    if (now !== sig && shownOnce.on) sig = '';   // a secret shown once stays until Done
    else if (now !== sig) { sig = now; document.title = `Alerts \u00b7 ${PRODUCT.name}`;
      page.replaceChildren(h('div', { class: 'fx-wrap' }, ...view(a, n, () => { sig = ''; clearTimeout(timer); timer = window.setTimeout(load, 2500); }))); }
    timer = window.setTimeout(load, 30_000);
  }).catch(() => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, 'Alerts could not be loaded. They will be retried in half a minute.')));
    timer = window.setTimeout(load, 30_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

function view(a: Alerts, n: Notes | null, reload: () => void): HTMLElement[] {
  // open correctness findings come first and are counted even before the evaluator records them (their own rule's
  // recorded state is then the same finding, so it is not counted twice)
  const found = a.open_findings ?? [];
  const firing = a.current.filter((s) => s.state === 'firing' && !(s.alert === 'quality_open' && found.some((f) => f.subject === s.subject)));
  const byId = new Map(a.rules.map((r) => [r.id, r]));
  const out: HTMLElement[] = [];
  out.push(h('section', { class: 'fx-hero fx-in', id: 'firing' }, h('div', { class: 'fx-eyebrow' }, 'Alerts'),
    h('h1', { class: 'fx-dep-h' }, firing.length + found.length ? `${firing.length + found.length} firing` : 'Nothing firing'),
    h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-2' }, `${a.rules.filter((r) => r.active && r.enabled).length} of ${a.rules.length} rules watching; checked from the records the app already keeps.`)),
    found.length ? h('ol', { class: 'fx-vers fx-findings' }, ...found.map((f) => h('li', { class: 'fx-ver is-firing', dataset: { finding: f.subject } },
      h('div', { class: 'fx-ver-n' }, f.scope.startsWith('release:') ? 'A served version\u2019s replies can differ from the model\u2019s' : 'An open correctness finding',
        h('span', null, f.evidence[f.evidence.length - 1]?.title ?? f.summary)),
      h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), `open since ${when(f.since)}`),
      h('div', { class: 'fx-ver-r' }, `${f.value} record${f.value === 1 ? '' : 's'}`),
      sources([['Records', f.evidence.map((e) => `runs/${e.run}/ledger/${e.stream}.jsonl record ${e.record} (${e.t}): ${e.title ?? ''}`).join('; ')], ['Scope', f.scope]])))) : h('span'),
    firing.length ? h('ol', { class: 'fx-vers' }, ...firing.map((s) => h('li', { class: 'fx-ver is-firing', dataset: { rule: s.rule, subject: s.subject } },
      h('div', { class: 'fx-ver-n' }, ruleText(byId.get(s.rule) ?? ({ alert: s.alert, target: s.target ?? null, window_min: null } as Rule), a.kinds[s.alert]?.unit ?? null), h('span', null, s.subject)),
      h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), `firing since ${when(s.since ?? s.t)}`),
      h('div', { class: 'fx-ver-r' }, s.value != null ? `${num(s.value)}${s.target != null ? ` against ${num(s.target)}` : ''}` : ''),
      h('div', { class: 'fx-ver-r' }, s.summary ?? '')))) : h('span')));

  // the rules
  out.push(h('section', { class: 'fx-sec fx-in', id: 'rules' }, h('h2', null, 'Rules'),
    h('p', { class: 'fx-sub' }, 'What is watched. A rule whose threshold is the owner’s call waits until one is set.'),
    h('ol', { class: 'fx-vers' }, ...a.rules.map((r) => {
      const unit = a.kinds[r.alert]?.unit ?? null;
      const tgt = h('input', { class: 'fx-field fx-field-n', type: 'number', min: '0', step: 'any', placeholder: unit ?? 'target', 'aria-label': `Target for ${r.alert}`,
        value: r.target != null ? String(r.target) : '' }) as HTMLInputElement;
      return h('li', { class: `fx-ver ${r.active && r.enabled ? 'is-serving' : ''}`, dataset: { rule: r.id } },
        h('div', { class: 'fx-ver-n' }, ruleText(r, unit), r.by === 'built-in' ? null : h('span', null, `set by ${r.by}`)),
        h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), !r.enabled ? 'Off' : r.active ? 'Watching' : `Waiting: ${r.inactive_because ?? 'inactive'}`),
        h('div', { class: 'fx-ver-r' }, TARGETED.has(r.alert) && unit ? `target in ${UNIT[unit] ?? unit}` : ''),
        TARGETED.has(r.alert) ? action(r.target != null ? 'Change' : 'Set target', [tgt], async (why) => {
          await write('/api/app/alerts', { why, id: r.id, alert: r.alert, scope: r.scope, target: Number(tgt.value), window_min: r.window_min, param: r.param, enabled: true }, { method: 'POST' });
          reload(); return 'Set. The next check uses it.';
        }, { quiet: true }) : h('span'));
    })),
    sources([['Rules', 'GET /app/alerts (arc/alerts.py), stream rules; state changes in run app-alerts, stream alerts']])));

  // history
  out.push(h('section', { class: 'fx-sec fx-in', id: 'history' }, h('h2', null, 'History'),
    a.history.length ? h('ol', { class: 'fx-vers' }, ...a.history.slice(0, 50).map((s) => h('li', { class: 'fx-ver' },
      h('div', { class: 'fx-ver-n' }, ruleText(byId.get(s.rule) ?? ({ alert: s.alert, target: s.target ?? null, window_min: null } as Rule), a.kinds[s.alert]?.unit ?? null), h('span', null, s.subject)),
      h('div', { class: 'fx-ver-s' }, s.state === 'firing' ? 'Fired' : s.state === 'resolved' ? 'Resolved' : 'OK'),
      h('div', { class: 'fx-ver-r' }, when(s.t ?? s.since)), h('div', { class: 'fx-ver-r' }, s.value != null ? num(s.value) : ''))))
      : h('p', { class: 'fx-sub' }, 'No alert has fired yet.')));

  // where alerts go
  out.push(destinations(n, a, reload));
  return out;
}

function destinations(n: Notes | null, a: Alerts, reload: () => void): HTMLElement {
  const sec = h('section', { class: 'fx-sec fx-in', id: 'notifications' }, h('h2', null, 'Where alerts go'),
    h('p', { class: 'fx-sub' }, 'Each change of state is posted to every destination that asks for its kind, signed so the receiver can check it came from here.'));
  if (!n) { sec.append(h('p', { class: 'fx-small' }, 'Destinations could not be read.')); return sec; }
  sec.append(n.subscriptions.length ? h('ol', { class: 'fx-vers' }, ...n.subscriptions.map((s) => h('li', { class: `fx-ver ${s.enabled ? 'is-serving' : ''}`, dataset: { subscription: s.id } },
    h('div', { class: 'fx-ver-n' }, s.channel === 'slack' ? 'Slack' : s.channel === 'email' ? 'Email' : 'Webhook', h('span', { class: 'fx-addr' }, s.to ?? s.url ?? '')),
    h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), s.enabled ? 'On' : 'Off'),
    h('div', { class: 'fx-ver-r' }, !s.events.length || s.events.includes('*') ? 'every kind' : s.events.map((e) => e.replace(/_/g, ' ')).join(', ')),
    action(s.enabled ? 'Turn off' : 'Turn on', [], async (why) => {
      await write(`/api/app/notifications/${encodeURIComponent(s.id)}`, { why, enabled: !s.enabled }, { method: 'POST' });
      reload(); return s.enabled ? 'Off.' : 'On.';
    }, { quiet: true })))) : h('p', { class: 'fx-small' }, 'No destination yet: alerts are kept on this page only.'));
  const ch = h('select', { class: 'fx-field', 'aria-label': 'Channel' }, ...n.channels.map((c) => h('option', { value: c }, c === 'slack' ? 'Slack incoming webhook' : c === 'email' ? 'Email relay webhook' : 'Webhook'))) as HTMLSelectElement;
  const url = h('input', { class: 'fx-field', type: 'url', placeholder: 'https://', 'aria-label': 'Address' }) as HTMLInputElement;
  const to = h('input', { class: 'fx-field', type: 'email', placeholder: 'Recipient (email relay only)', 'aria-label': 'Recipient' }) as HTMLInputElement;
  const kinds = Object.keys(a.kinds);
  const boxes = h('div', { class: 'fx-checks' }, ...kinds.map((k) => h('label', null, h('input', { type: 'checkbox', value: k, checked: true }), k.replace(/_/g, ' '))));
  sec.append(action('Add destination', [ch, url, to, boxes], async (why) => {
    const events = [...boxes.querySelectorAll('input:checked')].map((x) => (x as HTMLInputElement).value);
    const j = await write('/api/app/notifications', { why, channel: ch.value, url: url.value.trim(), to: to.value.trim() || undefined, events: events.length === kinds.length ? ['*'] : events }, { method: 'POST' });
    return secretBox('Signing secret', String(j.secret ?? ''), 'Shown once. The receiver checks X-Arc-Signature: the SHA-256 HMAC of timestamp.body with this secret.', reload);
  }));
  const dl = n.deliveries.slice(0, 20);
  sec.append(dl.length ? h('details', { class: 'fx-more' }, h('summary', null, h('span', { class: 'fx-more-t' }, 'Deliveries'), h('span', { class: 'fx-more-s' }, `last ${dl.length}`)),
    h('div', { class: 'fx-more-b' }, h('ol', { class: 'fx-vers' }, ...dl.map((d) => h('li', { class: 'fx-ver' }, h('div', { class: 'fx-ver-n' }, (d.event ?? '').replace(/_/g, ' ')),
      h('div', { class: 'fx-ver-s' }, d.ok ? 'Delivered' : `Failed${d.status ? ` (${d.status})` : ''}`), h('div', { class: 'fx-ver-r' }, when(d.t)), h('div', { class: 'fx-ver-r' }, d.error ?? '')))))) : h('span'));
  return sec;
}
