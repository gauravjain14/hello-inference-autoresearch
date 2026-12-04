// A model's deployments (/models/:slug/deployments), for the engineer who ships it: what serves now and since when,
// every version with where it is, the one a rollback returns to, the keys clients use, usage per key and day from the
// gateway's meter, and the price. The owner's writes (price, keys, swap, rollback) need the operator token and a reason;
// each is recorded by the launch code with who and why. A swap or a rollback is a request the launch line carries out
// (build, deploy, smoke test, then serve): the current version serves until then.
// Data: GET /api/app/models/<slug>/deployments (arc/deployments.py) and /results (the launch rule per setting).
import { api } from '../api';
import { PRODUCT } from '../config';
import { h } from '../dom';
import { int } from '../format';
import { link } from '../ui';
import { signIn, signOut } from '../operator';
import type { Params } from '../router';
import { clock, fact, rankCandidates, sources } from './model-page';
import type { ModelResults } from './model-results';

interface Version {
  version: string; setting: string | null; engine_commit: string | null; built: number | null; deployed: number | null; ready: number | null;
  failed: number | null; current_since: number | null; stopped: number | null; url: string | null; smoke_ok: boolean | null; status: string | null;
  swap_failed: number | null; state: 'serving' | 'stopped' | 'swap failed' | 'deploy failed' | 'ready' | 'deploying' | 'built';
  launch_rule: { launchable: boolean | null; swappable?: boolean | null; why: string | null } | null;   // as the build recorded it
  smoke_t: number | null;
  // the launch rule as it judges the setting now (launch.verdict, the owner's v4 sweep rule)
  verdict: { launchable: boolean | null; swappable: boolean | null; status: string | null; why: string | null; measured: number[] | null;
    missing: number[] | null; required: number[] | null; loads: { users: number; ratio?: number; ok?: boolean }[] } | null;
  events: { kind: string; t: number | null; source: { file: string; line: number } }[];
}
export interface Deployments {
  model: string; current: string | null; rollback_to: string | null; versions: Version[];
  keys: { id: string; name: string | null; added: number | null; revoked: number | null;
    // per-key limits and the gateway's counts (launch.keys_limits); null when the launch code has no limits
    limits?: { limits: Partial<Record<LimitName, number>>; counts: { day?: { tokens?: number; usd?: number }; month?: { usd?: number } } | null; error: string | null } | null }[];
  price: { usd_per_1m_input: number; usd_per_1m_cached_input: number; usd_per_1m_output: number; set_by: string; why: string; t: number | null;
    source: { file: string; line: number } } | null;
  requests: { kind: string; setting: string | null; version: string | null; by: string | null; why: string | null; t: number | null; pending: boolean;
    record: string | null; taken: number | null; outcome: 'served' | 'failed' | 'refused' | null; outcome_why: string | null; source: { file: string; line: number } }[];
  findings?: { scope: string; version: string | null; title: string | null; first_title: string | null; since: number | null; records: number;
    source: { file: string; records: number[] } }[];
  usage: { rows: { key: string; day: string; requests: number; prompt_tokens: number; cached_tokens: number; output_tokens: number }[];
    records: number; error: string | null; source: string };
  now: number;
}

const SHOWN = 4;   // versions shown before "Show all"
type LimitName = 'requests_per_minute' | 'concurrent_requests' | 'tokens_per_day' | 'usd_per_day' | 'usd_per_month';
const LIMITS: [LimitName, string, (v: number) => string][] = [
  ['requests_per_minute', 'Requests per minute', (v) => `${int(v)} requests a minute`], ['concurrent_requests', 'At once', (v) => `${int(v)} at once`],
  ['tokens_per_day', 'Tokens per day', (v) => `${int(v)} tokens a day`], ['usd_per_day', 'Dollars per day', (v) => `$${v} a day`],
  ['usd_per_month', 'Dollars per month', (v) => `$${v} a month`]];
const usd = (v: number) => `$${v.toFixed(2)}`;

/** One owner's write: signed in, with a reason; the route's own words on refusal (never a key or a token). */
export async function write(path: string, body: Record<string, unknown>, init: { method: 'POST' }): Promise<any> {
  const o = await signIn();
  if (!o) throw new Error('Not signed in');
  const r = await fetch(path, { method: init.method, headers: { 'Content-Type': 'application/json', 'X-Arc-Operator-Token': o.token }, body: JSON.stringify({ ...body, by: o.by }) });
  if (r.status === 403) signOut();
  const j = await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof j?.detail === 'string' ? j.detail : `The change was refused (${r.status}).`);
  return j;
}

/** While a secret shown once is on screen the page does not redraw (a refresh would take it away); Done lets it. */
export const shownOnce = { on: false };

/** The box for a secret shown once: the value, Copy, and Done, which lets the page refresh again. */
export function secretBox(title: string, value: string, note: string, done: () => void): HTMLElement {
  shownOnce.on = true;
  const box = h('div', { class: 'fx-key-new' }, h('b', null, title), h('code', { class: 'fx-addr' }, value), h('p', { class: 'fx-small' }, note),
    h('div', { class: 'fx-act-row' }, h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: () => navigator.clipboard?.writeText(value) }, 'Copy'),
      h('button', { class: 'fx-btn', type: 'button', onclick: () => { shownOnce.on = false; box.remove(); done(); } }, 'Done')));
  return box;
}

/** A small form that asks why before it acts; its result or refusal is said in place. */
export function action(label: string, fields: HTMLElement[], run: (why: string) => Promise<string | HTMLElement>, opts: { quiet?: boolean; why?: string } = {}): HTMLElement {
  const why = h('input', { class: 'fx-field', type: 'text', placeholder: opts.why ?? 'Why (recorded)', 'aria-label': 'Why' }) as HTMLInputElement;
  const msg = h('div', { class: 'fx-act-msg', role: 'status' });
  const go = h('button', { class: 'fx-btn', type: 'button' }, label) as HTMLButtonElement;
  const form = h('div', { class: 'fx-act-form', hidden: true }, ...fields, why, h('div', { class: 'fx-act-row' }, go,
    h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: () => { form.hidden = true; open.hidden = false; } }, 'Cancel')));
  const open = h('button', { class: opts.quiet ? 'fx-btn is-quiet' : 'fx-btn', type: 'button', onclick: () => { form.hidden = false; open.hidden = true; why.focus(); } }, label) as HTMLButtonElement;
  go.onclick = async () => {
    if (!why.value.trim()) { msg.textContent = 'Say why: it is recorded with the change.'; return; }
    go.disabled = true; msg.textContent = '';
    try { const out = await run(why.value.trim()); msg.replaceChildren(out); form.hidden = true; open.hidden = false; }
    catch (e) { msg.textContent = (e as Error).message; }
    finally { go.disabled = false; }
  };
  return h('div', { class: 'fx-act' }, open, form, msg);
}

export function deploymentsPage(root: HTMLElement, params: Params): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  const slug = encodeURIComponent(params.slug);
  const load = () => Promise.all([fetch(`/api/app/models/${slug}/deployments`).then(async (r) => { if (!r.ok) throw Object.assign(new Error(String(r.status)), { status: r.status }); return r.json() as Promise<Deployments>; }),
    api.modelResults(params.slug)]).then(([d, res]) => {
    if (!alive) return;
    const now = JSON.stringify([d.current, d.versions.map((v) => [v.version, v.state]), d.keys, d.price, d.requests, d.usage.records, res.candidates.map((c) => c.launch_rule.launchable)]);
    if (now !== sig) {
      sig = now;
      document.title = `${d.model.split('/').pop()} deployments · ${PRODUCT.name}`;
      // after a write: its confirmation stays readable a moment, then the page shows the new records
      if (!shownOnce.on) page.replaceChildren(h('div', { class: 'fx-wrap' }, ...view(d, res, params.slug, () => { sig = ''; clearTimeout(timer); timer = window.setTimeout(load, 2500); })));
      else sig = '';
    }
    timer = window.setTimeout(load, 30_000);
  }).catch((e) => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, (e as { status?: number }).status === 404
      ? `No model called ${params.slug}.` : 'The deployments could not be loaded. They will be retried in half a minute.')));
    timer = window.setTimeout(load, 30_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

/** The model's two screens, as tabs under its name. */
export function modelTabs(slug: string, on: 'results' | 'deployments' | 'compare'): HTMLElement {
  const a = (k: string, label: string, href: string) => {
    const el = link(href, label);
    if (k === on) { el.classList.add('is-on'); el.setAttribute('aria-current', 'page'); }
    return el;
  };
  return h('nav', { class: 'fx-tabs', 'aria-label': 'Model' }, a('results', 'Research', `/models/${slug}`), a('deployments', 'Deployments', `/models/${slug}/deployments`),
    a('compare', 'Compare', `/models/${slug}/compare`));
}

function view(d: Deployments, res: ModelResults, slug: string, reload: () => void): HTMLElement[] {
  const name = d.model.split('/').pop() ?? d.model;
  const label = (s: string | null | undefined) => (s ? res.settings.find((x) => x.name === s)?.label ?? 'an unnamed setting' : 'unknown setting');
  const cur = d.versions.find((v) => v.version === d.current) ?? null;
  const hw = res.gpu ? `${res.count ?? 1}× ${res.gpu}` : '';
  const best = rankCandidates(res, res.comparison[0]?.conc)[0] ?? null;
  // a faster setting the launch rule lets serve privately (swappable: gate passed, every measured load at or above vLLM)
  const better = best && (best.launch_rule.swappable ?? best.launch_rule.launchable) && cur && best.setting !== cur.setting ? best : null;
  const back = d.rollback_to ? d.versions.find((v) => v.version === d.rollback_to) ?? null : null;
  // requests still open, and the newest answered one of the last day (what came of the owner's last ask)
  const answered = d.requests.find((q) => !q.pending && q.t && d.now - q.t < 86400);
  const shownReqs = [...d.requests.filter((q) => q.pending), ...(answered ? [answered] : [])];
  const out: HTMLElement[] = [modelTabs(slug, 'deployments')];

  // what serves now
  const live = cur?.status === 'live';
  out.push(h('section', { class: 'fx-hero fx-in fx-dep-hero' },
    h('div', { class: 'fx-eyebrow' }, [name, hw, 'Deployments'].filter(Boolean).join(' · ')),
    h('h1', { class: 'fx-dep-h' }, cur ? label(cur.setting) : 'Not deployed yet'),
    h('div', { class: 'fx-status' }, h('span', { class: live ? 'fx-pill is-ready' : 'fx-pill' }, cur ? (live ? 'Live, private' : 'Serving, private test') : 'No endpoint'),
      cur?.url ? h('span', { class: 'fx-status-s fx-addr' }, cur.url.replace(/^https?:\/\//, '')) : null),
    // an open correctness finding on the serving version, said at once (the launch line's alerts stream; /alerts)
    ...(d.findings ?? []).filter((f) => cur && f.version === cur.version).map((f) => h('p', { class: 'fx-finding', role: 'alert' },
      h('b', null, 'The serving version\u2019s replies can differ from the model\u2019s.'), ` ${f.title ?? 'An open correctness finding'}. Open since ${f.since ? clock(f.since) : 'an unrecorded time'}. `,
      link('/alerts', 'See Alerts'))),
    cur ? null : h('p', { class: 'fx-note' }, `${name} has no endpoint yet. A version serves once the launch rule passes its setting and the launch line deploys it.`),
    h('div', { class: 'fx-facts' },
      fact('Serving since', cur?.current_since ? clock(cur.current_since) : '—', cur ? `version built ${cur.built ? clock(cur.built) : 'at an unrecorded time'}` : 'nothing serves'),
      smokeFact(cur, d.versions),
      ruleFact(cur, res),
      fact('Price', d.price ? `${usd(d.price.usd_per_1m_output)}` : 'Not set', d.price ? `per 1M output tokens; ${usd(d.price.usd_per_1m_input)} input, ${usd(d.price.usd_per_1m_cached_input)} cached`
        : 'your call; set it below')),
    h('div', { class: 'fx-dep-acts' },
      better ? action(`Serve ${label(better.setting)}`, [], async (why) => {
        await write(`/api/app/models/${slug}/deployments/swap`, { setting: better.setting, why }, { method: 'POST' }); reload();
        return 'Requested. The launch line builds, deploys and smoke-tests it; the current version serves until then.';
      }) : null,
      back ? action(back.setting === cur?.setting ? `Roll back to the ${back.built ? clock(back.built) : 'earlier'} version` : `Roll back to ${label(back.setting)}`, [], async (why) => {
        await write(`/api/app/models/${slug}/deployments/rollback`, { why }, { method: 'POST' }); reload();
        return 'Requested. The earlier version is redeployed and smoke-tested before it serves.';
      }, { quiet: true }) : null),
    better ? h('p', { class: 'fx-note' }, better.launch_rule.launchable
      ? `${label(better.setting)} is faster on InferenceX AgentX at every load and passes the launch rule; ${cur ? label(cur.setting) : 'nothing'} serves now.`
      : `${label(better.setting)} measured faster on InferenceX AgentX at ${better.conc} users. It would serve privately until its sweep passes; ${cur ? label(cur.setting) : 'nothing'} serves now.`) : null,
    shownReqs.length ? h('div', { class: 'fx-dep-pending' }, ...shownReqs.map((q) => h('p', { dataset: { request: q.record ?? '' } },
      h('b', null, q.kind === 'rollback_requested' ? `Rollback to ${label(q.setting)}` : `Swap to ${label(q.setting)}`),
      ` requested by ${q.by ?? 'someone'}${q.t ? ` at ${clock(q.t)}` : ''}: \u201c${q.why ?? ''}\u201d. `,
      !q.pending ? (q.outcome === 'served' ? 'Done: it serves now.' : q.outcome === 'refused' ? 'Refused by the launch line.' : q.outcome === 'failed' ? 'It failed; the version before kept serving.' : 'Closed.')
        : q.outcome === 'served' ? 'It serves now; the launch line is finishing its records.' : q.outcome ? `It ${q.outcome === 'refused' ? 'was refused' : 'failed'}.`
          : q.taken ? `The launch line took it at ${clock(q.taken)}: building, deploying and smoke-testing.` : 'Waiting for the launch line.'))) : null,
    sources([['Launch rule', cur?.verdict?.why ?? cur?.verdict?.status ?? cur?.launch_rule?.why ?? 'not recorded'], ['Endpoint records', cur ? cur.events.map((e) => `${e.source.file}, record ${e.source.line}: ${e.kind.replace(/_/g, ' ')}`).join('; ') : 'none'],
      ['Version', cur ? `${cur.version}, engine ${cur.engine_commit ?? 'unrecorded'}` : 'none']])));

  // every version, newest first
  const vrow = (v: Version) => h('li', { class: `fx-ver is-${v.state.replace(/\s/g, '-')}`, dataset: { version: v.version } },
    h('div', { class: 'fx-ver-n' }, label(v.setting), h('span', null, v.built ? `built ${clock(v.built)}` : '')),
    h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), where(v)),
    h('div', { class: 'fx-ver-r' }, ruleWord(v.verdict)),
    sources([['Records', v.events.map((e) => `${e.source.file}, record ${e.source.line}: ${e.kind.replace(/_/g, ' ')}`).join('; ')], ['Version', `${v.version}, engine ${v.engine_commit ?? 'unrecorded'}`]]));
  const vs = d.versions;
  out.push(h('section', { class: 'fx-sec fx-in', id: 'versions' }, h('h2', null, 'Versions'),
    h('p', { class: 'fx-sub' }, 'Every version the launch line built, newest first. One serves at a time; the one before it is where a rollback returns.'),
    vs.length ? h('ol', { class: 'fx-vers' }, ...vs.slice(0, SHOWN).map(vrow)) : h('p', { class: 'fx-small' }, 'No version built yet.'),
    vs.length > SHOWN ? h('details', { class: 'fx-more' }, h('summary', null, h('span', { class: 'fx-more-t' }, `Show all ${vs.length}`), h('span', { class: 'fx-more-s' }, `${vs.length - SHOWN} older`)),
      h('ol', { class: 'fx-vers' }, ...vs.slice(SHOWN).map(vrow))) : null));

  // keys
  const keyName = h('input', { class: 'fx-field', type: 'text', placeholder: 'Name, e.g. acme-prod', 'aria-label': 'Key name' }) as HTMLInputElement;
  out.push(h('section', { class: 'fx-sec fx-in', id: 'keys' }, h('h2', null, 'Keys'),
    h('p', { class: 'fx-sub' }, 'Each client calls the endpoint with its own key. The gateway keeps only a hash; a new key is shown once.'),
    d.keys.length ? h('ul', { class: 'fx-keys' }, ...d.keys.map((k) => h('li', { class: k.revoked ? 'fx-key is-revoked' : 'fx-key', dataset: { key: k.id } },
      h('div', { class: 'fx-key-n' }, k.name ?? 'unnamed', h('span', { class: 'fx-addr' }, k.id)),
      h('div', { class: 'fx-small' }, k.revoked ? `Revoked ${clock(k.revoked)}` : k.added ? `Active since ${clock(k.added)}` : 'Active',
        k.limits ? h('span', { class: 'fx-key-lim' }, limitsText(k.limits)) : null),
      k.revoked ? h('div') : h('div', { class: 'fx-key-acts' }, k.limits ? limitsAction(slug, k.id, k.limits.limits, reload, !!d.price) : null, action('Revoke', [], async (why) => {
        await write(`/api/app/models/${slug}/deployments/keys/${encodeURIComponent(k.id)}/revoke`, { why }, { method: 'POST' }); reload();
        return 'Revoked. Calls with this key are refused within a minute.';
      }, { quiet: true, why: k.name === 'owner' ? 'Why (Try it uses this key)' : undefined }))))) : h('p', { class: 'fx-small' }, 'No keys yet.'),
    action('Create key', [keyName], async (why) => {
      const j = await write(`/api/app/models/${slug}/deployments/keys`, { name: keyName.value.trim(), why }, { method: 'POST' });
      return secretBox(`Key for ${j.name}`, String(j.key), 'Shown once. Store it now: the app keeps only its hash.', reload);
    })));

  // usage, from the gateway's meter
  const u = d.usage, price = d.price;
  out.push(h('section', { class: 'fx-sec fx-in', id: 'usage' }, h('h2', null, 'Usage'),
    h('p', { class: 'fx-sub' }, 'Requests and tokens per key and day, as the gateway metered them.'),
    u.error ? h('p', { class: 'fx-small' }, `The meter could not be read: ${u.error}`)
      : !u.rows.length ? h('p', { class: 'fx-small' }, 'No requests yet.')
        : h('table', { class: 'fx-table' },
          h('thead', null, h('tr', null, ...['Day', 'Key', 'Requests', 'Input tokens', 'Cached', 'Output tokens', ...(price ? ['At your price'] : [])].map((x) => h('th', null, x)))),
          h('tbody', null, ...u.rows.map((r) => h('tr', null, h('td', null, new Date(`${r.day}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })), h('td', null, r.key), h('td', null, int(r.requests)), h('td', null, int(r.prompt_tokens)),
            h('td', null, int(r.cached_tokens)), h('td', null, int(r.output_tokens)),
            price ? h('td', null, usd(((r.prompt_tokens - r.cached_tokens) * price.usd_per_1m_input + r.cached_tokens * price.usd_per_1m_cached_input
              + r.output_tokens * price.usd_per_1m_output) / 1e6)) : null)))),
    sources([['Meter', `${u.source}; ${u.records} request records`]])));

  // price
  const cost = best?.cost?.ours ?? null;
  const f = (ph: string, v: number | null | undefined) => h('input', { class: 'fx-field fx-field-n', type: 'number', min: '0', step: '0.01', placeholder: ph, 'aria-label': ph,
    value: v != null ? String(v) : '' }) as HTMLInputElement;
  const pin = f('Input, $ per 1M', price?.usd_per_1m_input), pca = f('Cached input, $ per 1M', price?.usd_per_1m_cached_input), pout = f('Output, $ per 1M', price?.usd_per_1m_output);
  out.push(h('section', { class: 'fx-sec fx-in', id: 'price' }, h('h2', null, 'Price'),
    h('p', { class: 'fx-sub' }, price ? `${usd(price.usd_per_1m_input)} input, ${usd(price.usd_per_1m_cached_input)} cached input, ${usd(price.usd_per_1m_output)} output, per 1M tokens. Set by ${price.set_by}${price.t ? ` on ${clock(price.t)}` : ''}: “${price.why}”.`
      : `Not set. ${cost != null && best ? costLine(best, res, label(best.setting)) : ''}`),
    action(price ? 'Change price' : 'Set price', [h('div', { class: 'fx-act-grid' }, pin, pca, pout)], async (why) => {
      await write(`/api/app/models/${slug}/deployments/price`, { input: Number(pin.value), cached: Number(pca.value), output: Number(pout.value), why }, { method: 'POST' }); reload();
      return 'Set. The gateway charges it within a minute.';
    }),
    sources([['Price', price ? `${price.source.file}, record ${price.source.line}` : 'no price record'], ['Cost', best?.cost?.basis ?? 'not measured']])));
  return out;
}

/** Where a version is, in one sentence from its records. */
function where(v: Version): string {
  switch (v.state) {
    case 'serving': return `Serving since ${v.current_since ? clock(v.current_since) : 'an unrecorded time'}`;
    case 'stopped': return `Served ${v.current_since ? clock(v.current_since) : ''}${v.stopped ? ` to ${clock(v.stopped)}` : ''}`.trim();
    case 'swap failed': return `Swap failed ${v.swap_failed ? clock(v.swap_failed) : ''}; the version before kept serving`.replace('  ', ' ');
    case 'deploy failed': return `Deploy failed ${v.failed ? clock(v.failed) : ''}`;
    case 'ready': return `Deployed${v.smoke_ok ? ' and smoke-tested' : ''}, not serving`;
    case 'deploying': return 'Deploying';
    default: return 'Built, not deployed';
  }
}

const users = (xs: number[]) => (xs.length === 1 ? `${xs[0]} user${xs[0] === 1 ? '' : 's'}` : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]} users`);

/** A version's launch status in a few words, from launch.verdict now. */
function ruleWord(v: Version['verdict']): string {
  if (!v || v.launchable == null) return 'Launch rule not judged';
  return v.launchable ? 'Launch candidate' : v.swappable ? 'Serves privately; sweep incomplete' : 'Not a launch candidate';
}

/** The Launch rule tile, from launch.verdict now (the owner's v4 rule: every load of the sweep at or above vLLM, gate
 *  passed): "Passes" only then; "Not yet" with what is measured and what is measuring or waiting for a GPU, and
 *  "Serves privately" when the rule lets it serve the private endpoint meanwhile. */
function ruleFact(cur: Version | null, res: ModelResults): HTMLElement {
  const v = cur?.verdict;
  if (!cur || !v || v.launchable == null) return fact('Launch rule', '\u2014', v?.why ?? 'not judged');
  if (v.launchable) return fact('Launch rule', 'Passes', `at or above vLLM at every load, ${users(v.required ?? [])}; quality passes`);
  if (!v.swappable) {   // say which: the measured loads it loses (each named), or its quality gate
    const lose = (v.loads ?? []).filter((l) => l.ok === false).map((l) => l.users);
    const left = (v.missing ?? []).length;
    return fact('Launch rule', 'Does not pass', lose.length ? `slower than vLLM at ${users(lose)}${left ? `; ${left} load${left === 1 ? '' : 's'} not measured yet` : ''}`
      : (v as { gate?: string | null }).gate && (v as { gate?: string | null }).gate !== 'passed' ? `its quality gate has not passed (${(v as { gate?: string | null }).gate})` : 'see Sources for the launch rule\u2019s words');
  }
  const miss = v.missing ?? [];
  const inflight = (st: string) => [...new Set((res.sweep?.measuring ?? []).filter((m) => miss.includes(m.conc) && (m.side === 'reference' || m.setting === cur.setting)
    && (m.state ?? 'measuring') === st).map((m) => m.conc))].sort((a, b) => a - b);
  const run = inflight('measuring'), wait = inflight('queued').filter((k) => !run.includes(k));
  const idle = miss.filter((k) => !run.includes(k) && !wait.includes(k));
  const parts = [`Measured at ${users(v.measured ?? [])}`, run.length ? `${users(run)} measuring` : '', wait.length ? `${users(wait)} waiting for a GPU` : '',
    idle.length ? `${users(idle)} not started` : ''].filter(Boolean);
  const el = fact('Launch rule', 'Not yet', `${parts.join('; ')}.`);
  el.append(h('div', { class: 'fx-fact-s fx-fact-s2' }, 'Serves privately'));
  return el;
}

/** A key's limits and today's counts in words, from launch.keys_limits. */
function limitsText(l: NonNullable<NonNullable<Deployments['keys'][number]['limits']>>): string {
  if (l.error) return `Limits could not be read: ${l.error}`;
  const set = LIMITS.filter(([k]) => l.limits[k] != null).map(([k, , say]) => say(l.limits[k]!));
  const day = l.counts?.day;
  return `${set.length ? `Limits: ${set.join(', ')}` : 'No limits'}${day ? `. Today: ${int(day.tokens ?? 0)} tokens${day.usd != null ? `, $${day.usd.toFixed(2)}` : ''}` : ''}.`;
}

/** Set a key's limits: one field per limit, blank removes it; dollar caps apply once a price is set. */
function limitsAction(slug: string, keyId: string, cur: Partial<Record<LimitName, number>>, reload: () => void, priced: boolean): HTMLElement {
  const fields = LIMITS.map(([k, label]) => h('input', { class: 'fx-field fx-field-n', type: 'number', min: '0', step: k.startsWith('usd') ? '0.01' : '1',
    placeholder: `${label}${k.startsWith('usd') && !priced ? ' (once a price is set)' : ''}`, 'aria-label': label, value: cur[k] != null ? String(cur[k]) : '', dataset: { limit: k } }) as HTMLInputElement);
  return action('Limits', [h('div', { class: 'fx-act-grid' }, ...fields)], async (why) => {
    const limits = Object.fromEntries(fields.map((f) => [f.dataset.limit!, f.value.trim() === '' ? null : Number(f.value)]));
    await write(`/api/app/models/${slug}/deployments/keys/${encodeURIComponent(keyId)}/limits`, { why, limits }, { method: 'POST' }); reload();
    return 'Set. The gateway applies it within 30 seconds; a key over a limit gets 429 with when it resets.';
  }, { quiet: true });
}

/** The smoke test of the serving version from its own records; when it has none, said precisely, with the line's last. */
function smokeFact(cur: Version | null, vs: Version[]): HTMLElement {
  if (cur?.smoke_t) return fact('Smoke test', cur.smoke_ok ? 'Passed' : 'Failed', `Checked from outside, ${clock(cur.smoke_t)}`);
  const last = vs.filter((v) => v.smoke_t).sort((a, b) => (b.smoke_t ?? 0) - (a.smoke_t ?? 0))[0];
  return fact('Smoke test', 'No record', `No smoke record for this version${last ? `; the line’s last: ${clock(last.smoke_t!)}, ${last.smoke_ok ? 'passed' : 'failed'}, on an earlier version` : ''}`);
}

/** What serving costs, naming the load, its throughput and the billed rate; and the range over the setting's measured loads. */
function costLine(best: ModelResults['candidates'][number], res: ModelResults, name: string): string {
  const c = best.cost!;
  const at = `at ${best.conc} users (${c.tput_per_gpu != null ? `${int(c.tput_per_gpu)} tok/s/GPU` : 'its measured throughput'}${c.usd_per_gpu_hour != null ? ` on ${c.gpus ?? 1} ${res.gpu ?? 'GPU'} at $${c.usd_per_gpu_hour.toFixed(2)} per GPU-hour, our Modal bill for that load, GPU, CPU and memory together` : ''})`;
  const all = res.candidates.filter((x) => x.setting === best.setting && x.cost?.ours != null).map((x) => ({ u: x.conc, v: x.cost!.ours! })).sort((a, b) => a.v - b.v);
  const range = all.length > 1 ? ` Across its measured loads: $${all[0].v.toFixed(2)} (${all[0].u} users) to $${all[all.length - 1].v.toFixed(2)} (${all[all.length - 1].u} users).` : '';
  return `Serving ${name} costs $${c.ours!.toFixed(2)} per 1M tokens, prompt and output together, ${at}.${range}`;
}
