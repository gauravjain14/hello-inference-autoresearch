// Insights (/insights, docs/app_ia.md jobs 6 and 10): the launch endpoint's live traffic over the last day, as the
// gateway metered each answer (requests, errors, TTFT and ITL as clients saw them, output speed, tokens, per hour), and
// GPU capacity (what holds the GPUs, the queue in order and why each waits). Data: GET /api/app/insights
// (arc/insights.py) and GET /api/app/capacity (the knowledge lane's lease reader), each said plainly when unavailable.
import { PRODUCT } from '../config';
import { h } from '../dom';
import { int, num } from '../format';
import { clock, fact, sources } from './model-page';

interface Sum { requests: number; errors: number; prompt_tokens: number; cached_tokens: number; output_tokens: number; first_byte_p50_s: number | null;
  first_byte_p90_s: number | null; total_p50_s: number | null; total_p90_s: number | null; output_tok_s_p50: number | null; usd: number; keys: string[];
  ttft_p50_s?: number | null; ttft_p90_s?: number | null; ttft_n?: number; itl_p50_s?: number | null; tpot_p50_s?: number | null }
interface Insights { model: string; now: number; traffic: { error: string | null; window_h?: number; total: Sum | null; hours: (Sum & { t: number })[]; source?: string } }

const secs = (v: number | null | undefined) => (v == null ? '—' : v < 1 ? `${Math.round(v * 1000)} ms` : `${num(v)} s`);

export function insightsPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  const load = () => Promise.all([fetch('/api/app/insights').then((r) => (r.ok ? r.json() : Promise.reject(r.status))) as Promise<Insights>,
    fetch('/api/app/capacity').then((r) => (r.ok ? r.json() : null)).catch(() => null)]).then(([d, cap]) => {
    if (!alive) return;
    const now = JSON.stringify([d.traffic.total, d.traffic.hours.length, cap]);
    if (now !== sig) { sig = now; document.title = `Insights · ${PRODUCT.name}`; page.replaceChildren(h('div', { class: 'fx-wrap' }, ...view(d, cap))); }
    timer = window.setTimeout(load, 60_000);
  }).catch(() => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, 'Insights could not be loaded. They will be retried in a minute.')));
    timer = window.setTimeout(load, 60_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

function view(d: Insights, cap: unknown): HTMLElement[] {
  const name = d.model.split('/').pop() ?? d.model, t = d.traffic, s = t.total;
  const out: HTMLElement[] = [];
  out.push(h('section', { class: 'fx-hero fx-in', id: 'traffic' },
    h('div', { class: 'fx-eyebrow' }, `${name} · launch endpoint · last ${t.window_h ?? 24} hours`),
    t.error ? h('h1', { class: 'fx-dep-h' }, 'The meter could not be read') : h('h1', { class: 'fx-num' }, int(s?.requests ?? 0), h('span', { class: 'fx-num-u' }, `request${s?.requests === 1 ? '' : 's'}`)),
    t.error ? h('p', { class: 'fx-note' }, t.error)
      : s && s.requests ? h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-1' }, `${s.errors ? `${int(s.errors)} failed. ` : 'None failed. '}`),
        h('span', { class: 'fx-lede-2' }, `From ${s.keys.length} key${s.keys.length === 1 ? '' : 's'}: ${s.keys.join(', ')}.`))
        : h('p', { class: 'fx-lede' }, 'No requests in this window.'),
    s ? h('div', { class: 'fx-facts' },
      fact('Time to first token', secs(s.ttft_p50_s), s.ttft_n ? `median; p90 ${secs(s.ttft_p90_s)}; ${int(s.ttft_n)} answer${s.ttft_n === 1 ? '' : 's'} with a token time` : 'not metered yet (older records carry only the first byte)'),
      fact('Inter-token latency', secs(s.itl_p50_s), s.itl_p50_s != null ? `median between token chunks${s.tpot_p50_s != null ? `; ${secs(s.tpot_p50_s)} per output token` : ''}` : 'not metered yet'),
      fact('Output speed', s.output_tok_s_p50 != null ? `${num(s.output_tok_s_p50)}` : '—', 'tokens per second per answer, median'),
      fact('Tokens', int(s.prompt_tokens + s.output_tokens), `${int(s.prompt_tokens)} in (${int(s.cached_tokens)} cached), ${int(s.output_tokens)} out`)) : h('span'),
    sources([['Meter', t.source ?? 'the gateway’s meter'], ['First byte', s ? `median ${secs(s.first_byte_p50_s)}, p90 ${secs(s.first_byte_p90_s)} (a stream’s first byte can come before its first token)` : '']])));

  // requests per hour, the last day
  if (!t.error && t.hours.length) {
    // every hour of the window, an hour without requests as an empty slot, so the axis is time
    const end = Math.floor(d.now / 3600) * 3600, n = t.window_h ?? 24;
    const slots = Array.from({ length: n }, (_, i) => end - (n - 1 - i) * 3600)
      .map((ts) => t.hours.find((x) => x.t === ts) ?? ({ t: ts, requests: 0, errors: 0 } as Sum & { t: number }));
    const max = Math.max(1, ...slots.map((x) => x.requests));
    out.push(h('section', { class: 'fx-sec fx-in', id: 'hours' }, h('h2', null, 'By hour'),
      h('p', { class: 'fx-sub' }, 'Requests each hour of the last day; failed ones are drawn hollow.'),
      h('div', { class: 'fx-hours', role: 'list' }, ...slots.map((x, i) => h('div', { class: x.requests ? 'fx-hour' : 'fx-hour is-empty', role: 'listitem', dataset: { t: String(x.t) },
        title: `${clock(x.t)}: ${x.requests} requests, ${x.errors} failed; TTFT median ${secs(x.ttft_p50_s)}; first byte median ${secs(x.first_byte_p50_s)}` },
        h('div', { class: 'fx-hour-bar' }, h('i', { style: `--h:${(100 * (x.requests - x.errors)) / max}%` }), x.errors ? h('i', { class: 'is-err', style: `--h:${(100 * x.errors) / max}%` }) : null),
        h('span', null, i % 3 === 0 ? new Date(x.t * 1000).toLocaleTimeString('en-US', { hour: 'numeric' }).toLowerCase().replace(/\s/g, '') : ''))))));
  }

  // capacity: the knowledge lane's lease reader, when this server has it
  out.push(capacity(cap as Cap | null));
  return out;
}

/** GPU capacity from GET /api/app/capacity (arc/capacity.py, the lease log): every GPU and what holds it, the queue in
 *  the order it will be served with why each waits, and the last day's use; said plainly when this server has none. */
interface Cap { now: { cap: number; in_use: number; free: number; held: Held[] }; queue: Want[];
  history?: { hours: number; gpu_hours_total: number; gpu_hours_available: number; idle_gpu_hours_while_wants_waited: number; gpu_hours_by_model?: Record<string, number> };
  source?: string }
interface Held { id: string; gpus: number; since: string | null; held_h: number | null; class: string; label: string | null; kind: string | null; model: string | null;
  engine?: string | null; setting?: string | null; conc?: number | null }
interface Want { position: number; id: string; gpus: number; class: string; waited_min: number | null; held_back: boolean; label: string | null; kind: string | null;
  model: string | null; grantable_now: boolean; why: string | null; reserving: boolean }
const CLASS: Record<string, string> = { launch: 'Launch path', lane: 'Lane', run: 'Run', low: 'Low priority' };
const short = (m: string | null | undefined) => (m ? m.split('/').pop() ?? m : '');
/** What a lease is for, in words: a benchmark load by engine and users; anything else by its job name. */
const what = (x: { kind: string | null; engine?: string | null; conc?: number | null; model: string | null; label: string | null }) =>
  x.kind === 'fixed-benchmark load' ? `${x.engine === 'resin' ? 'Our engine' : x.engine === 'vllm' ? 'vLLM' : x.engine ?? 'A'} load at ${x.conc ?? '?'} user${x.conc === 1 ? '' : 's'}${x.model ? `, ${short(x.model)}` : ''}`
    : x.label ?? 'a job';

export function capacity(cap: Cap | null): HTMLElement {
  const sec = h('section', { class: 'fx-sec fx-in', id: 'capacity' }, h('h2', null, 'Capacity'),
    h('p', { class: 'fx-sub' }, 'The GPUs this operator runs: what holds them now, and what waits, in the order it will be served.'));
  if (!cap?.now) { sec.append(h('p', { class: 'fx-small' }, 'Not available on this server yet.')); return sec; }
  const n = cap.now, hist = cap.history;
  sec.append(
    h('div', { class: 'fx-cap' }, ...Array.from({ length: n.cap }, (_, i) => h('i', { class: i < n.in_use ? 'is-used' : '' })),
      h('span', null, `${n.in_use} of ${n.cap} GPUs in use${n.free ? `, ${n.free} free` : ''}`)),
    hist ? h('p', { class: 'fx-small' }, `Last ${hist.hours} hours: ${num(hist.gpu_hours_total)} of ${num(hist.gpu_hours_available)} GPU-hours used; ${num(hist.idle_gpu_hours_while_wants_waited)} GPU-hours sat idle while work waited.`) : h('span'),
    n.held.length ? h('ol', { class: 'fx-vers fx-cap-list' }, ...n.held.map((x) => h('li', { class: 'fx-ver is-serving', dataset: { lease: x.id } },
      h('div', { class: 'fx-ver-n' }, what(x), h('span', null, CLASS[x.class] ?? x.class)),
      h('div', { class: 'fx-ver-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), `${x.gpus} GPU${x.gpus === 1 ? '' : 's'}`),
      h('div', { class: 'fx-ver-r' }, x.held_h != null ? `held ${x.held_h < 1 ? `${Math.round(x.held_h * 60)} min` : `${num(x.held_h)} h`}` : ''),
      h('div', { class: 'fx-ver-r' }, x.model ? short(x.model) : '')))) : h('p', { class: 'fx-small' }, 'No GPU is held.'),
    h('h3', { class: 'fx-cap-h' }, cap.queue.length ? `Waiting (${cap.queue.length})` : 'Nothing waiting'),
    cap.queue.length ? h('ol', { class: 'fx-vers fx-cap-list' }, ...cap.queue.map((x) => h('li', { class: 'fx-ver', dataset: { want: x.id } },
      h('div', { class: 'fx-ver-n' }, `${x.position}. ${what(x)}`, h('span', null, CLASS[x.class] ?? x.class)),
      h('div', { class: 'fx-ver-s' }, `${x.gpus} GPU${x.gpus === 1 ? '' : 's'}${x.waited_min != null ? `, waiting ${x.waited_min < 60 ? `${Math.round(x.waited_min)} min` : `${num(x.waited_min / 60)} h`}` : ''}`),
      h('div', { class: 'fx-ver-r' }, x.held_back ? 'its caller holds it back' : x.grantable_now ? 'starts at the next check' : (x.why ?? '')),
      h('div', { class: 'fx-ver-r' }, x.reserving ? 'reserving GPUs as they free' : '')))) : h('span'),
    sources([['Leases', `${cap.source ?? 'the lease log'} (arc/capacity.py)`], ['Jobs', [...n.held.map((x) => `${x.id}: ${x.label ?? ''}`), ...cap.queue.map((x) => `${x.id}: ${x.label ?? ''}`)].join('; ')]]));
  return sec;
}
