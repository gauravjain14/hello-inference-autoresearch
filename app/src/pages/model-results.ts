// A model's results, for the customer (/models/:slug): ours against vLLM on the standard benchmark at the same load, every
// standard metric with its record, the cost at measured throughput from our own bill, quality per setting with the rule,
// what the app did to get there, and what is live. Every number comes from GET /api/app/models/<slug>/results
// (arc/model_results.py), with the run, file and record it comes from; a number not measured says so.
import { api } from '../api';
import { PRODUCT } from '../config';
import { h, type Child } from '../dom';
import { dateTime, int, num } from '../format';
import type { Params } from '../router';
import { settingsQualityCard, type SettingGroup } from '../quality';
import { badge, banner, card, emptyState, errorState, link, loadingBlock } from '../ui';

interface Src { run: string | null; file: string | null; line: number | null; t: number | null; setting: string | null; commit: string | null; forced_acceptance: number | null }
interface Row { key: string; label: string; better: 'higher' | 'lower' | null; unit: string; ours: number | null; reference: number | null; ratio: number | null; forced: boolean }
interface Kind { kind: string; tok_s_gpu: number | null; tok_per_gpu_hour?: number; how: string; usd_per_1m: number | null }
interface Check { list_usd_per_gpu_hour: number | null; list_source: string | null; vs_list: number | null; full_hours_usd_per_gpu: number[];
  bill_implies_minutes: number | null; wall_minutes: number; flags: string[] }
interface Cost { billed: number | null; why?: string; app_id?: string; usd_per_gpu_hour?: number; kinds?: Kind[]; basis?: string; cache_hit_rate_means?: string; check?: Check;
  attribution?: Attribution;
  wall_minutes?: number; gpus?: number; hours_billed?: string[]; source?: { bill: string; load: string } }
interface AttrRow { kind: string; phase: string | null; share: number | null; tokens: number | null; tok_per_gpu_hour: number | null; usd_per_1m: number | null; bound: string | null; what: string }
interface Attribution { measured: boolean; why: string[]; sources: string[]; mixed_share?: number; rows?: AttrRow[]; seconds?: Record<string, number>; busy_s?: number;
  window_s?: number; rate?: number; gpus?: number; caveat?: string; server_file?: string; replay?: number; request_seconds?: Record<string, number> }
interface Market { about: string | null; file: string | null; params: string | null; params_source: string | null; rows: MarketRow[];
  similar: { model: string; params: string | null; params_source: string | null; rows: MarketRow[] }[] }
interface MarketRow { model: string; provider: string; listed_as: string; input: number | null; cached_input: number | null; output: number | null; url: string; date_read: string; quote: string; note?: string }
interface Step { kind: string; t: number | null; version?: string; engine_commit?: string; setting?: string; url?: string; status?: string; summary?: string;
  reason?: string; error?: string; source: { file: string; line: number } }
export interface ModelResults {
  slug: string; model: string; gpu: string | null; count: number | null; run: string; reference_engine: string | null;
  release: { setting: string; engine_commit: string | null; source: { file?: string } } | null;
  comparison: { conc: number; rows: Row[]; ours: Src; reference: Src; reference_engine: string; cost: { ours: Cost | null; reference: Cost | null } }[];
  quality: { rule: string; groups: SettingGroup[]; rule_doc: { paragraphs: string[]; file: string; loss_points?: number; min_orders?: number; code?: string; method_markdown?: string } | null };
  settings: { name: string; label?: string; gate: string; engine_commit: string | null; source: { file?: string }; quality: { config: string | null; value: string }[];
    speed: { conc: number; tput_per_gpu: number; source: Src }[] }[];
  history: { conc: number; tput_per_gpu: number; p90_ttft: number | null; source: Src }[];
  levers: { lever: string; what: string | null; result: string | null; status: string | null; numbers: Record<string, unknown>; source: { file: string; line: number } }[];
  market: Market;
  sweep?: { loads: number[]; ours: Record<string, { conc: number; tput_per_gpu: number; p90_intvty: number | null; p90_ttft: number | null; source: Src }[]>;
    reference: { conc: number; tput_per_gpu: number; p90_intvty: number | null; p90_ttft: number | null; source: Src }[];
    measuring: { side: string; setting: string | null; conc: number; since?: number; state?: 'measuring' | 'queued' }[]; benchmark: string };
  candidates: { setting: string; label?: string; conc: number; ours: Src; reference: Src | null; forced_acceptance: number | null;
    cost?: { ours: number | null; reference: number | null; basis: string | null; reference_basis: string | null; flags?: string[]; provisional?: boolean;
      usd_per_gpu_hour?: number | null; gpus?: number | null; tput_per_gpu?: number | null };
    rows: { key: string; label: string; unit: string; better: 'higher' | 'lower' | null; ours: number; reference: number | null; ratio: number | null; forced?: boolean }[];
    gate: { gate: string | null; source: string | null }; quality: { block: string; value: string; config: string | null }[];
    launch_rule: { launchable: boolean; why: string; by: string; note?: string | null; swappable?: boolean | null; status?: string | null; claim?: string | null;
      required?: number[] | null; measured?: number[] | null; missing?: number[] | null;
      loads?: { users: number; ours: { tok_s_per_gpu: number; record: string } | null; vllm: { tok_s_per_gpu: number; record: string } | null; ratio: number | null; ok: boolean | null }[] | null } }[];
  live: { state: string | null; live: boolean; serving?: boolean; url: string | null; built: Step | null; endpoint: (Step & Record<string, unknown>) | null; steps: Step[];
    earlier_system: { version: string | null; engine_commit: string | null; since: number | null; reason: string | null; source: { file: string } } | null; price: string };
}

const REF = (e: string | null | undefined) => (e === 'vllm' ? 'vLLM' : e ?? 'the reference engine');
const where = (s: Src | null | undefined) => (s?.file ? `${s.file}${s.line ? ` record ${s.line}` : ''}` : s?.run ?? 'not recorded');
const short = (c: string | null | undefined) => (c ? String(c).slice(0, 8) : null);
const value = (v: number | null, unit: string) => (v === null ? 'not measured' : `${unit === 'tok/s/GPU' && v >= 1000 ? int(v) : num(v)} ${unit}`);

export function modelsPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'page model-results' }, loadingBlock('Loading the models'));
  root.append(page);
  api.models().then(({ models }) => page.replaceChildren(h('h1', { class: 'page-title' }, 'Results by model'),
    h('p', { class: 'subtle' }, 'Each model on its machine against vLLM on the same standard benchmark. Every number names its record.'),
    h('ul', { class: 'mr-models' }, models.map((m) => h('li', null, link(`/models/${encodeURIComponent(m.slug)}`, m.model.split('/').pop() ?? m.model))))))
    .catch((e) => page.replaceChildren(errorState({ title: 'The models could not be loaded', detail: String((e as Error).message ?? e) })));
  return () => {};
}

export function modelResultsPage(root: HTMLElement, params: Params): () => void {
  const page = h('div', { class: 'page model-results' }, loadingBlock('Loading the results'));
  root.append(page);
  let alive = true, timer = 0;
  const load = () => api.modelResults(params.slug).then((d) => {
    if (!alive) return;
    document.title = `${d.model.split('/').pop()}: results · ${PRODUCT.name}`;
    page.replaceChildren(...view(d));
    timer = window.setTimeout(load, 60_000);   // the launch records land through the night
  }).catch((e) => {
    if (!alive) return;
    const st = (e as { status?: number }).status;
    page.replaceChildren(st === 404 ? emptyState({ icon: 'search', title: 'No such model', body: `No results for ${params.slug}.`, actions: link('/models', 'All models') })
      : errorState({ title: 'The results could not be loaded', detail: String((e as Error).message ?? e), retry: () => location.reload() }));
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

function view(d: ModelResults): HTMLElement[] {
  const name = d.model.split('/').pop() ?? d.model, hw = d.gpu ? `${d.count ?? 1}× ${d.gpu}` : 'its machine';
  const rel = d.quality.groups.find((g) => g.setting === d.release?.setting && g.config.some((c) => /own serving config/.test(c)));
  return [
    h('div', { class: 'mr-head' }, h('h1', { class: 'page-title' }, `${name} on ${hw}`),
      h('p', { class: 'subtle' }, `Ours against ${REF(d.reference_engine)} on the same standard benchmark and machine. Every number below names the record it comes from; anything not measured says so.`)),
    releaseCard(d, rel),
    ...d.comparison.map((c) => compareCard(d, c)),
    ...(d.comparison.length ? [] : [card({ title: 'Ours against vLLM', body: h('p', null, 'No load of ours and of the reference engine on the same standard benchmark is recorded yet.') })]),
    ...d.comparison.map((c) => costCard(c)),
    candidatesCard(d),
    marketCard(d),
    // the release's own gate first; every other setting and config measured, one click away (each still names its config)
    d.quality.groups.length ? h('div', { class: 'mr-quality' }, settingsQualityCard(rel ? [rel] : d.quality.groups, d.release?.setting ?? null),
      rel && d.quality.groups.length > 1 ? h('details', { class: 'mr-more' }, h('summary', null, `Every other setting and config measured (${d.quality.groups.length - 1})`),
        settingsQualityCard(d.quality.groups.filter((g) => g !== rel), null)) : null,
      ruleBlock(d))
      : card({ title: 'Quality', body: h('p', null, 'No graded quality session is recorded for this model yet.') }),
    didCard(d),
    liveCard(d),
  ];
}

/** The quality rule as the benchmark's document states it: the rule, its date and the owner's words, the paired-orders rule
 *  and why; read from docs/benchmark_fixed.md by the data service, never typed here. */
function ruleBlock(d: ModelResults): HTMLElement {
  const r = d.quality.rule_doc;
  if (!r || !r.paragraphs.length) return h('p', { class: 'subtle t-13 mr-rule' }, `The rule: ${d.quality.rule}.`);
  return h('div', { class: 'mr-rule t-13' }, h('div', { class: 'medium' }, 'The rule'),
    ...r.paragraphs.map((t) => h('p', null, t.replace(/\*\*/g, '').replace(/`/g, ''))),
    h('p', { class: 'subtle' }, `From ${r.file}${r.code ? `; the paired-orders verdicts are computed by ${r.code}` : ''}.`));
}

function releaseCard(d: ModelResults, rel: SettingGroup | undefined): HTMLElement {
  const allPass = rel ? /^(\d+) of \1 pass$/.test(rel.value) : false;   // "3 of 3 pass, 2 without a verdict" is not all
  return card({ title: 'Release', cls: 'mr-release', body: d.release
    ? h('div', null, h('p', null, h('strong', null, `Engine ${short(d.release.engine_commit) ?? '(commit not recorded)'}, setting ${d.release.setting}. `),
        rel ? ['Quality gate on its own serving config: ', badge(rel.value, allPass ? 'good' : 'warn'), '.'] : 'No quality gate on its own serving config is recorded.'),
      h('p', { class: 'subtle t-13' }, `Source: ${d.release.source.file ?? 'the settings registry'}. Live: ${d.live.live ? 'yes' : d.live.state ? `not yet (${d.live.state})` : 'no launch recorded'}.`))
    : h('p', null, 'No release is recorded for this model: no named setting has passed its gate as the release.') });
}

function compareCard(d: ModelResults, c: ModelResults['comparison'][number]): HTMLElement {
  const ref = REF(c.reference_engine);
  const ratio = (r: Row) => {
    if (r.ratio === null) return r.better ? '' : 'not compared';
    const good = r.better === 'higher' ? r.ratio >= 1 : r.ratio <= 1;
    return h('span', { class: good ? 'tone-good-text' : 'tone-bad-text' }, `${r.ratio.toFixed(2)}×`);
  };
  return card({ title: `Ours against ${ref} on the standard benchmark, ${c.conc} users`, cls: 'mr-compare', bodyCls: 'flush',
    sub: `The same load and test for both: the fixed benchmark's ${c.conc}-user load, official mode, on ${d.count ?? 1}× ${d.gpu ?? 'GPU'}.`,
    body: h('div', null, forced(c), h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
      h('thead', null, h('tr', null, h('th', null, 'Metric'), h('th', { class: 'num' }, 'Ours'), h('th', { class: 'num' }, ref), h('th', { class: 'num' }, `Ours ÷ ${ref}`), h('th', null, 'Better'))),
      h('tbody', null, c.rows.map((r) => h('tr', { dataset: { metric: r.key } },
        h('td', null, r.label, r.forced ? h('div', { class: 'cell-sub' }, 'forced in this load, not measured') : null),
        h('td', { class: 'num' }, value(r.ours, r.unit)), h('td', { class: 'num' }, value(r.reference, r.unit)), h('td', { class: 'num' }, ratio(r)),
        h('td', null, r.better ?? 'not a speed')))))),
      h('div', { class: 'mr-sources t-13' },
        h('div', null, h('span', { class: 'medium' }, 'Ours: '), `${where(c.ours)}, ${c.ours.t ? dateTime(c.ours.t) : 'time not recorded'}`, c.ours.setting ? `, setting ${c.ours.setting}` : '', c.ours.commit ? `, engine ${short(c.ours.commit)}` : ''),
        h('div', null, h('span', { class: 'medium' }, `${ref}: `), `${where(c.reference)}, ${c.reference.t ? dateTime(c.reference.t) : 'time not recorded'}`))) });
}

/** A load of ours that ran with its draft acceptance forced (the record's synthetic_al): its speed is what that acceptance
 *  gives, not what real drafts gave, and the page says so before any number. */
function forced(c: ModelResults['comparison'][number]): HTMLElement | null {
  const al = c.ours.forced_acceptance;
  return al === null || al === undefined ? null : h('div', { class: 'mr-forced' }, banner('warn', 'alert',
    h('strong', null, `Ours in this load ran with the draft acceptance length forced to ${num(al)}. `),
    `Its speed is what that acceptance gives, not what real drafts gave in the run (the record's synthetic_al; ${where(c.ours)}).`));
}

/** A load's cost split by what the GPU was doing, from its own counters (ours: GPU execution seconds by phase), with the
 *  arithmetic, the bound each figure is and the one caveat; a load whose engine has no such counter says which it lacks. */
function split(x: Cost | null, who: string): HTMLElement | null {
  const a = x?.attribution;
  if (!x?.billed || !a) return null;
  const usd = (v: number) => `$${v < 1 ? v.toFixed(4) : v.toFixed(2)}`;
  if (!a.measured || !a.rows) return h('p', null, h('span', { class: 'medium' }, `${who}, cost per kind of token: not measured. `), a.why.join('; '), '.');
  const sec = a.seconds ?? {};
  return h('div', { class: 'mr-split' },
    h('p', null, h('span', { class: 'medium' }, `${who}, split by the GPU\u2019s own time by phase. `),
      `GPU execution seconds over the measured window (${num(a.window_s ?? null)} s): prefill ${num(sec.prefill)} s, decode ${num(sec.decode)} s`,
      `${sec.target_verify ? `, verify ${num(sec.target_verify)} s` : ''}${sec.draft ? `, draft ${num(sec.draft)} s` : ''}; busy ${num(a.busy_s ?? null)} s. `,
      `Each phase\u2019s cost is $${(a.rate ?? 0).toFixed(4)} per GPU-hour \u00d7 its share of the busy seconds, over its tokens per GPU-hour.`),
    h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
      h('thead', null, h('tr', null, h('th', null, 'Tokens'), h('th', { class: 'num' }, 'Share of GPU time'), h('th', { class: 'num' }, 'Tokens per GPU-hour'), h('th', { class: 'num' }, 'Cost per 1M'), h('th', null, 'Counted from'))),
      h('tbody', null, a.rows.map((row) => h('tr', { dataset: { kind: row.phase ?? 'cache' } },
        h('td', null, row.kind),
        h('td', { class: 'num' }, row.share === null ? 'none of its own' : `${(row.share * 100).toFixed(1)}%`),
        h('td', { class: 'num' }, row.tok_per_gpu_hour === null ? 'not measured' : int(row.tok_per_gpu_hour)),
        h('td', { class: 'num' }, row.usd_per_1m === null ? 'no GPU time of its own' : `${row.bound ? `${row.bound} ` : ''}${usd(row.usd_per_1m)}`,
          row.usd_per_1m !== null && row.share !== null && row.tok_per_gpu_hour ? h('div', { class: 'cell-sub' }, `$${(a.rate ?? 0).toFixed(4)} \u00d7 ${row.share.toFixed(4)} \u00f7 ${int(row.tok_per_gpu_hour)} \u00d7 1,000,000`) : null),
        h('td', { class: 't-13' }, row.what)))))),
    h('p', null, h('span', { class: 'medium' }, 'Caveat, measured: '), `${a.caveat}${a.mixed_share !== undefined ? `; ${(a.mixed_share * 100).toFixed(1)}% of busy time had prompts and replies in the same steps (client-side traffic shares)` : ''}.`,
      a.replay ? ` Prompt tokens computed including replays after a retraction: ${int(a.replay)}.` : ''),
    h('p', null, `Sources: ${a.server_file ?? 'the server\u2019s metrics export'}; ${a.sources.join(', ')}.`));
}

/** Every named setting's scored load against vLLM at the same load, with its gate, its quality by the rule in force and
 *  the launch rule's verdict (launchable, or the shortfall), from the records; new loads appear as they land. */
function candidatesCard(d: ModelResults): HTMLElement {
  const ref = REF(d.reference_engine);
  const cell = (c: ModelResults['candidates'][number], key: string) => {
    const r = c.rows.find((x) => x.key === key);
    if (!r) return h('td', { class: 'num' }, 'not measured');
    const good = r.ratio === null ? null : r.better === 'higher' ? r.ratio >= 1 : r.ratio <= 1;
    return h('td', { class: 'num' }, value(r.ours, r.unit), h('div', { class: 'cell-sub' }, r.reference === null ? `${ref}: not measured`
      : [`${ref} ${value(r.reference, r.unit)}, `, h('span', { class: good ? 'tone-good-text' : 'tone-bad-text' }, `${(r.ratio ?? 0).toFixed(2)}\u00d7`)]));
  };
  return card({ title: 'Candidates: each setting\u2019s scored load', cls: 'mr-cands', bodyCls: 'flush',
    sub: `Each named setting\u2019s newest load on the fixed benchmark against ${ref}\u2019s at the same load, with its gate and the launch rule: launchable only when its gate has passed and its total tok/s/GPU is at or above ${ref}\u2019s (the owner, 2026-12-04 01:05: \u201cWe don\u2019t launch a product that fails\u201d).`,
    body: d.candidates.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
      h('thead', null, h('tr', null, h('th', null, 'Setting'), h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity p90'),
        h('th', { class: 'num' }, 'TTFT p90'), h('th', null, 'Gate and quality'), h('th', null, 'Launch rule'))),
      h('tbody', null, d.candidates.map((c) => h('tr', { dataset: { setting: c.setting } },
        h('td', null, h('div', { class: 'medium' }, c.setting), h('div', { class: 'cell-sub' }, `${c.conc} users; ${where(c.ours)}${c.ours.t ? `, ${dateTime(c.ours.t)}` : ''}`),
          c.forced_acceptance != null ? h('div', { class: 'cell-sub warn-text' }, `acceptance forced to ${num(c.forced_acceptance)} in this load: not measured`) : null),
        cell(c, 'tput_per_gpu'), cell(c, 'p90_intvty'), cell(c, 'p90_ttft'),
        h('td', null, h('div', null, `gate: ${c.gate.gate ?? 'not recorded'}`, h('span', { class: 'cell-sub' }, ` (${c.gate.source ?? 'the settings registry'})`)),
          ...(c.quality.length ? c.quality.map((x) => h('div', { class: 'cell-sub' }, `${x.block !== c.setting ? `${x.block}: ` : ''}${x.value}, ${x.config ?? 'config not recorded'}`))
            : [h('div', { class: 'cell-sub' }, 'no graded quality session')])),
        h('td', null, badge(c.launch_rule.launchable ? 'Launchable' : 'Not launchable', c.launch_rule.launchable ? 'good' : 'bad'),
          h('div', { class: 'cell-sub' }, c.launch_rule.why), c.launch_rule.note ? h('div', { class: 'cell-sub warn-text' }, c.launch_rule.note) : null,
          h('div', { class: 'cell-sub' }, `by ${c.launch_rule.by}`))))))) : h('p', { class: 'pad' }, 'No named setting has a scored load on the fixed benchmark yet.') });
}

/** Published prices for this model and for open models of similar size, each with its page, date read and the page's words. */
function marketCard(d: ModelResults): HTMLElement {
  const m = d.market, price = (v: number | null) => (v === null ? 'not listed' : `$${v.toFixed(Math.max(2, (String(v).split('.')[1] ?? '').length))}`);   // as the page states it, at least to the cent
  const table = (rows: MarketRow[]) => h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
    h('thead', null, h('tr', null, h('th', null, 'Provider'), h('th', { class: 'num' }, 'Input, per 1M'), h('th', { class: 'num' }, 'Cached input, per 1M'), h('th', { class: 'num' }, 'Output, per 1M'), h('th', null, 'Source, read'))),
    h('tbody', null, rows.map((r) => h('tr', null,
      h('td', null, r.provider, h('div', { class: 'cell-sub' }, `listed as ${r.listed_as}`), r.note ? h('div', { class: 'cell-sub' }, r.note) : null),
      h('td', { class: 'num' }, price(r.input)), h('td', { class: 'num' }, price(r.cached_input)), h('td', { class: 'num' }, price(r.output)),
      h('td', { class: 't-13 mr-src' }, h('a', { href: r.url, target: '_blank', rel: 'noopener noreferrer' }, r.url), `, ${r.date_read}`, h('div', { class: 'cell-sub' }, `\u201c${r.quote}\u201d`)))))));
  const name = d.model.split('/').pop();
  return card({ title: 'Published prices', cls: 'mr-market', bodyCls: 'flush',
    sub: `What providers charge per 1M tokens for ${name}${m.similar.length ? ' and for open models of similar size' : ''}, as their pages state it. Not our price.`,
    body: h('div', null,
      m.rows.length ? table(m.rows) : h('p', { class: 'pad' }, `No provider price for ${name} is recorded.`),
      ...m.similar.map((x) => h('div', null, h('p', { class: 'mr-sim' }, h('span', { class: 'medium' }, x.model), x.params ? ` (${x.params}; ${x.params_source})` : ''), table(x.rows))),
      h('div', { class: 'mr-sources t-13' }, m.params ? h('p', null, `${name}: ${m.params} (${m.params_source}).`) : null, m.about ? h('p', null, `${m.about} File: ${m.file}.`) : null)) });
}

function costCard(c: ModelResults['comparison'][number]): HTMLElement {
  const ref = REF(c.reference_engine), o = c.cost.ours, r = c.cost.reference;
  const money = (v: number | null | undefined) => (v === null || v === undefined ? 'not measured' : `$${v < 1 ? v.toFixed(4) : v.toFixed(2)}`);
  const math = (k: Kind | undefined, rate: number | undefined) => (k && k.tok_s_gpu && rate ? `$${rate.toFixed(4)} ÷ (${num(k.tok_s_gpu)} × 3,600) × 1,000,000` : '');
  const ALL = 'every token (prompt and output together)';
  const of = (x: Cost | null) => x?.kinds?.find((k) => k.kind === ALL);
  // the rate's own check beside it: Modal's list rate for the GPU (cited), and the hours billed in full, which say how long the
  // app ran without the record's wall time; a rate off by more than 20% from the list, or a wall time the bill does not bear out, is flagged
  const check = (x: Cost) => {
    const k = x.check;
    if (!k) return null;
    const vs = k.vs_list !== null ? `${k.vs_list > 0 ? '+' : ''}${(k.vs_list * 100).toFixed(1)}%` : '';
    return h('div', { class: 'mr-check' }, k.flags.length ? badge(`Check: ${k.flags.join('; ')}`, 'warn') : badge('Check passed', 'good'), ' ',
      k.list_usd_per_gpu_hour !== null ? `Modal's list rate for the GPU alone: $${k.list_usd_per_gpu_hour.toFixed(4)} per GPU-hour (${k.list_source}); this rate is ${vs} from it. ` : 'No list rate recorded for this GPU. ',
      k.full_hours_usd_per_gpu.length
        ? `Each hour billed in full: ${k.full_hours_usd_per_gpu.map((v) => `$${v.toFixed(4)}`).join(', ')} per GPU; at that rate the bill covers ${k.bill_implies_minutes} minutes, against the record's ${k.wall_minutes}.`
        : 'No hour billed in full (the load ran under two hours), so the wall time is checked only against the list rate.');
  };
  const basis = (who: string, x: Cost | null) => h('div', null, h('span', { class: 'medium' }, `${who}: `),
    x?.billed ? [`${x.basis}. Load: ${x.source?.load}; bill: ${x.source?.bill}.`, check(x)] : `no cost: ${x?.why ?? 'no load record'}${x?.app_id ? ` (${x.app_id})` : ''}.`);
  return card({ title: `Cost at measured throughput, ${c.conc} users`, cls: 'mr-cost', bodyCls: 'flush',
    sub: 'Not a price we charge (pricing is the owner’s call). Our own Modal bill for each load, over that load’s own token counters.',
    // only the exact row: the bill over every token the load made. A cost per kind of token needs the load's GPU time split by
    // what the GPU was doing; until a load measures that, the card says why it is not shown (the owner, Dec 4)
    body: h('div', null, forced(c), (() => {
      const a = of(o), b = of(r), ratio = a?.usd_per_1m && b?.usd_per_1m ? a.usd_per_1m / b.usd_per_1m : null;
      return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
        h('thead', null, h('tr', null, h('th', null, 'Tokens'), h('th', { class: 'num' }, 'Ours, per 1M'), h('th', { class: 'num' }, `${ref}, per 1M`), h('th', { class: 'num' }, `Ours \u00f7 ${ref}`))),
        h('tbody', null, h('tr', { dataset: { kind: 'all' } }, h('td', null, 'Every token, prompt and output together'),
          h('td', { class: 'num' }, money(a?.usd_per_1m), h('div', { class: 'cell-sub' }, math(a, o?.usd_per_gpu_hour))),
          h('td', { class: 'num' }, money(b?.usd_per_1m), h('div', { class: 'cell-sub' }, math(b, r?.usd_per_gpu_hour))),
          h('td', { class: 'num' }, ratio === null ? '' : h('span', { class: ratio <= 1 ? 'tone-good-text' : 'tone-bad-text' }, `${ratio.toFixed(2)}\u00d7`), ratio === null ? null : h('div', { class: 'cell-sub' }, 'lower is cheaper'))))));
    })(),
      h('div', { class: 'mr-sources t-13' },
        split(o, 'Ours'), split(r, ref),
        h('p', null, 'Tokens each load made per GPU-second, as measured: ', [['Ours', o], [ref, r] as const].map(([who, x]) => {
          const k = (x as Cost | null)?.kinds ?? [];
          return k.length ? `${who}: ${k.filter((y) => y.tok_s_gpu !== null).map((y) => `${num(y.tok_s_gpu)} ${y.kind.replace(' (prompt and output together)', '')}`).join(', ')}` : `${who}: not measured`;
        }).join('. '), '.'),
        o?.cache_hit_rate_means ? h('p', null, `Prefix cache hit rate: ${o.cache_hit_rate_means}.`) : null,
        basis('Ours', o), basis(ref, r))) });
}

function didCard(d: ModelResults): HTMLElement {
  const sp = (s: ModelResults['settings'][number]) => (s.speed.length ? s.speed.map((x) => `${int(x.tput_per_gpu)} tok/s/GPU at ${x.conc} users (${where(x.source)})`).join('; ') : 'not measured on the standard benchmark');
  const hist = d.history;
  return card({ title: 'What the app did to get here', cls: 'mr-did', bodyCls: 'flush', sub: 'Each named setting the app built and gated, with its measured quality and speed; and ours on the standard benchmark over time.',
    body: h('div', null,
      h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
        h('thead', null, h('tr', null, h('th', null, 'Setting'), h('th', null, 'Engine'), h('th', null, 'Gate'), h('th', null, 'Quality'), h('th', null, 'Speed, standard benchmark'))),
        h('tbody', null, d.settings.map((s) => h('tr', { dataset: { setting: s.name } },
          h('td', null, s.name, s.name === d.release?.setting ? h('div', { class: 'cell-sub' }, 'the release') : null),
          h('td', { class: 'mono t-13' }, short(s.engine_commit) ?? 'not recorded'),
          h('td', null, s.gate, h('div', { class: 'cell-sub' }, s.source.file ?? 'the settings registry')),
          h('td', null, s.quality.length ? s.quality.map((q) => h('div', null, `${q.value}`, h('span', { class: 'cell-sub' }, ` ${q.config ?? 'config not recorded'}`))) : 'not graded'),
          h('td', { class: 't-13' }, sp(s))))))),
      h('div', { class: 'mr-sources t-13' },
        h('p', null, h('span', { class: 'medium' }, 'Ours on the standard benchmark, oldest first: '), hist.length
          ? hist.map((x) => `${int(x.tput_per_gpu)} tok/s/GPU at ${x.conc} users${x.source.setting ? ` (setting ${x.source.setting})` : x.source.commit ? ` (engine ${short(x.source.commit)})` : ''}, ${x.source.t ? dateTime(x.source.t) : ''}`).join('; ') + '.'
          : 'none recorded.'),
        h('p', null, h('span', { class: 'medium' }, 'Levers with a measured outcome: '), d.levers.length
          ? h('ul', { class: 'mr-steps' }, d.levers.map((l) => h('li', null, h('span', { class: 'medium' }, l.what ?? l.lever), l.result ? `: ${l.result}` : '',
            ` (${l.status ?? 'status not recorded'}; numbers in ${l.source.file} record ${l.source.line})`)))
          : 'none recorded with numbers yet. Proposed and testing levers are on the research pages.'),
        h('p', null, 'The full research record, stage by stage: ', link(`/next/runs/${encodeURIComponent(d.run)}`, 'the run’s stages'), '.'))) });
}

function liveCard(d: ModelResults): HTMLElement {
  const L = d.live;
  const step = (s: Step): Child => h('li', null, h('span', { class: 'medium' }, s.kind.replace(/_/g, ' ')), ` ${s.t ? dateTime(s.t) : ''}`,
    s.version ? `, ${s.version}` : '', s.engine_commit ? `, engine ${short(s.engine_commit)}` : '', s.setting ? `, setting ${s.setting}` : '',
    s.status ? `, ${s.status}` : '', s.error ? `: ${s.error}` : '', h('span', { class: 'subtle' }, ` (${s.source.file} record ${s.source.line})`));
  return card({ title: 'What is live', cls: 'mr-live',
    body: h('div', null,
      L.steps.length ? h('div', null,
        h('p', null, h('strong', null, L.live ? 'Live. ' : `Not live yet: ${L.state}. `),
          L.built ? `Release ${L.built.version}: engine ${short(L.built.engine_commit)}, setting ${L.built.setting}. ` : '',
          L.url ? ['Endpoint: ', h('span', { class: 'mono t-13 mr-url' }, L.url), ' (private: every path but /health and /v1/pricing needs a key).'] : 'No endpoint address recorded yet.'),
        h('ul', { class: 'mr-steps t-13' }, L.steps.map(step)))
        : h('p', null, 'No launch endpoint is recorded for this model yet.'),
      h('p', null, h('span', { class: 'medium' }, 'Price: '), L.price, '.'),
      L.earlier_system ? h('p', { class: 'subtle t-13' }, `An earlier deployment, by its own records: ${L.earlier_system.version}, engine ${short(L.earlier_system.engine_commit)} (not the release), current since ${L.earlier_system.since ? dateTime(L.earlier_system.since) : 'a time not recorded'} (${L.earlier_system.source.file}).`) : null) });
}
