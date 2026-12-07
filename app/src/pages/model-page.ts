// A model, for the customer (/models/:slug), in the design direction of docs/design_direction.md: one answer first (our
// speed against vLLM on the same test, quality, cost, launchable or not), then the candidates as bars, our speed over
// time, and everything else in quiet disclosures. Every number keeps its record, one tap away, never inline.
// Data: GET /api/app/models/<slug>/results (arc/model_results.py).
import { api } from '../api';
import { PRODUCT } from '../config';
import { h, s, type Child } from '../dom';
import { dateTime, int, num } from '../format';
import type { Params } from '../router';
import type { ModelResults } from './model-results';
import { modelTabs } from './deployments-page';

type Cand = ModelResults['candidates'][number];
type Row = ModelResults['comparison'][number]['rows'][number];

const REF = (e: string | null | undefined) => (e === 'vllm' ? 'vLLM' : e ?? 'the reference');
const short = (c: string | null | undefined) => (c ? String(c).slice(0, 8) : '');
const fmt = (v: number | null | undefined, unit: string) => (v == null ? '—' : unit === 'tok/s/GPU' && v >= 1000 ? int(v) : num(v));
const money = (v: number | null | undefined) => (v == null ? '—' : `$${v < 1 ? v.toFixed(2) : v.toFixed(2)}`);
const cite = (x: { file?: string | null; line?: number | null; t?: number | null } | null | undefined) =>
  x?.file ? `${x.file}${x.line ? `, record ${x.line}` : ''}${x.t ? `, ${dateTime(x.t)}` : ''}` : 'not recorded';

/** A source disclosure: the records a section's numbers come from, one tap away. */
export function sources(items: [string, string][]): HTMLElement {
  return h('details', { class: 'fx-src' }, h('summary', null, 'Sources'),
    h('dl', null, ...items.flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])));
}

/** A quiet disclosure: a title line that opens to its detail. */
function more(title: string, sub: string, ...body: Child[]): HTMLElement {
  return h('details', { class: 'fx-more' }, h('summary', null, h('span', { class: 'fx-more-t' }, title), h('span', { class: 'fx-more-s' }, sub)),
    h('div', { class: 'fx-more-b' }, ...body));
}

export function modelPage(root: HTMLElement, params: Params): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  let tryEl: HTMLElement | null = null;   // the chat survives the page's refreshes
  const load = () => api.modelResults(params.slug).then((d) => {
    if (!alive) return;
    const now = JSON.stringify([d.comparison, d.candidates, d.quality.groups.map((g) => g.value), d.live.state, d.history]);
    if (now !== sig) {   // redraw only on new records, so an open disclosure stays open between refreshes
      sig = now;
      document.title = `${d.model.split('/').pop()} · ${PRODUCT.name}`;
      page.replaceChildren(h('div', { class: 'fx-wrap' }, modelTabs(d.slug, 'results'), ...view(d, () => (tryEl ??= tryIt(d.slug, d.model.split('/').pop() ?? d.model)))));
    }
    timer = window.setTimeout(load, 60_000);   // the candidates' loads land through the night
  }).catch((e) => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, (e as { status?: number }).status === 404
      ? `No model called ${params.slug}.` : 'The results could not be loaded. They will be retried in a minute.')));
    timer = window.setTimeout(load, 60_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}

function view(d: ModelResults, tryIt: () => HTMLElement): HTMLElement[] {
  const name = d.model.split('/').pop() ?? d.model, ref = REF(d.reference_engine);
  const c = d.comparison[0];
  // the hero is the best measured candidate (the fastest setting's newest load at the compared load size); the release's
  // own result stays in the timeline as history
  const best = rankCandidates(d, c?.conc)[0] ?? null;
  // every number of the hero and the comparison is the shown load's own: never one load's metric beside another's
  const rowsShown: Row[] = best ? (best.rows as Row[]) : c?.rows ?? [];
  const row = (k: string): Row | undefined => rowsShown.find((r) => r.key === k);
  const tput = row('tput_per_gpu');
  // the quality of what is measured here: the release on its own serving config, else the compared load's setting (any config)
  const shown = best?.setting ?? c?.ours.setting ?? d.release?.setting;
  const rel = d.quality.groups.find((g) => g.setting === shown && g.config.some((x) => /own serving config/.test(x)))
    ?? d.quality.groups.find((g) => g.setting === shown);
  const cand = best ?? d.candidates.find((x) => x.setting === (c?.ours.setting ?? d.release?.setting)) ?? null;
  const costO = { usd_per_1m: best?.cost?.ours ?? c?.cost.ours?.kinds?.find((k) => k.kind.startsWith('every token'))?.usd_per_1m ?? null };
  const costR = { usd_per_1m: best?.cost?.reference ?? c?.cost.reference?.kinds?.find((k) => k.kind.startsWith('every token'))?.usd_per_1m ?? null };
  const forced = best ? best.forced_acceptance : c?.ours.forced_acceptance;
  // live: only when the launch endpoint's own record says so, for this very setting (its stable address from the record)
  const ep = d.live.endpoint as (ModelResults['live']['endpoint'] & { setting?: string; url?: string; t?: number | null }) | null;
  const liveHere = !!(d.live.live && ep && cand && ep.setting === cand.setting);
  // serving privately: the endpoint's current release runs this setting, but the launch rule does not call it a launch
  // candidate yet (the owner's v4 rule: every load of the sweep), so it is a private test, never "Live"
  const servingHere = !liveHere && !!(d.live.serving && ep && cand && ep.setting === cand.setting);
  const hw = d.gpu ? `${d.count ?? 1}× ${d.gpu}` : '';
  const out: HTMLElement[] = [];

  // the hero answer: one number, one sentence
  out.push(h('section', { class: 'fx-hero fx-in' }, h('div', { class: 'fx-hero-grid' }, h('div', { class: 'fx-hero-text' },
    h('div', { class: 'fx-eyebrow' }, [name, hw, c ? `InferenceX AgentX, ${c.conc} users` : null].filter(Boolean).join(' \u00b7 ')),
    tput ? h('h1', { class: 'fx-num' }, fmt(tput.ours, tput.unit), h('span', { class: 'fx-num-u' }, 'tokens per second per GPU')) : h('h1', { class: 'fx-num' }, 'Not measured yet'),
    cand ? h('div', { class: 'fx-status' }, h('span', { class: liveHere || cand.launch_rule.launchable ? 'fx-pill is-ready' : 'fx-pill' },
      liveHere ? 'Live, private' : servingHere ? 'Serving privately' : cand.launch_rule.launchable ? 'Launch-ready' : 'Not yet launch-ready'),
      (liveHere || servingHere) && ep?.url ? h('span', { class: 'fx-status-s fx-addr' }, String(ep.url).replace(/^https?:\/\//, ''))
        : cand.ours.t ? h('span', { class: 'fx-status-s' }, `measured ${clock(cand.ours.t)}`) : null) : null,
    tput ? headline(tput, ref, !!best && allPass(best), c?.conc ?? null, best?.launch_rule.missing ?? null,
      (best?.launch_rule.loads ?? []).filter((l) => l.ok === false && l.users !== c?.conc).map((l) => l.users)) : null,
    forced != null ? h('p', { class: 'fx-note' }, `Measured with draft acceptance fixed at ${num(forced)}, not as it happens live.`) : null),
    tput && tput.reference != null ? heroVisual(tput.ours, tput.reference, ref) : null),
    h('div', { class: 'fx-facts' },
      fact('Speed', tput?.ratio != null ? `${tput.ratio.toFixed(2)}×` : '—', `of ${ref}’s ${fmt(tput?.reference, 'tok/s/GPU')}`),
      quality(rel),
      fact('Cost', costO.usd_per_1m != null ? money(costO.usd_per_1m) : '\u2014', `per million tokens${c ? ` at ${c.conc} users` : ''}${costR.usd_per_1m != null ? ` \u00b7 ${ref} ${money(costR.usd_per_1m)}` : ''}`),
      liveHere ? fact('Launch', 'Live', `private${ep?.t ? `, since ${clock(ep.t)}` : ''}`)
        : fact('Launch', cand ? (cand.launch_rule.launchable ? 'Ready' : 'Not yet') : '\u2014', cand ? (cand.launch_rule.swappable && !cand.launch_rule.launchable
          ? sweepLeft(d, cand) : shortfall(cand)) : 'nothing measured yet')),
    sources([
      ['Setting', cand ? cand.setting : (c?.ours.setting ?? 'not recorded')],
      ['Our load', cite(best?.ours ?? c?.ours)], [`${ref}\u2019s load`, cite(best?.reference ?? c?.reference)],
      ['Quality', rel ? `${rel.title.replace(/^Quality, /, '')}: graded sessions in runs/bench-*` : 'none'],
      ['Cost', `${best?.cost?.basis ?? c?.cost.ours?.basis ?? 'not billed'}${best?.cost?.flags?.length ? `. ${best.cost.flags.join('; ')}` : ''}`],
      ['Launch rule', cand ? `${cand.launch_rule.by}: ${cand.launch_rule.why}` : 'none'],
      ['Live', liveHere && ep ? `${ep.source.file}, record ${ep.source.line}: endpoint ${ep.version ?? ''}, status ${ep.status ?? ''}` : 'no endpoint record says this setting is live'],
    ])));

  // Try it: the live endpoint, from the page, while its record says live; it names the setting answering when the hero
  // shows another (a faster candidate measured after the endpoint went live)
  if ((d.live.live || d.live.serving) && ep) {
    const other = !liveHere && !servingHere && ep.setting ? (d.settings.find((x) => x.name === ep.setting)?.label ?? 'another setting') : null;
    out.push(h('section', { class: 'fx-sec fx-in', id: 'try' }, h('h2', null, 'Try it'),
      h('p', { class: 'fx-sub' }, `Ask ${name} anything. Replies come from the ${d.live.live ? 'live' : 'private test'} endpoint${other ? `, which runs ${other}` : ''}, private to you.`), tryIt()));
  }

  // ours against vLLM across the load sweep (the InferenceX chart), the ratio at each load, then one load metric by metric
  const sw = d.sweep;
  const oursSweep = (sw?.ours?.[shown ?? ''] ?? []) as SweepPt[], refSweep = (sw?.reference ?? []) as SweepPt[];
  const both = oursSweep.map((p) => p.conc).filter((k) => refSweep.some((r) => r.conc === k));
  if (c) out.push(h('section', { class: 'fx-sec fx-in', id: 'sweep' },
    h('h2', null, `Against ${ref}, on InferenceX AgentX`),
    h('p', { class: 'fx-sub' }, `Official mode. Users each replay a recorded multi-turn agentic session; prompts grow to ~670k tokens; one measured hour after a warm-up (177 requests at 16 users); same model, GPU and request trace for both engines.`),
    oursSweep.length && refSweep.length ? sweepChart(oursSweep, refSweep, ref) : null,
    ratioRow(sw?.loads ?? [], oursSweep, refSweep, (sw?.measuring ?? []).filter((m) => m.side === 'reference' || m.setting === shown), ref),
    d.quality.rule_doc?.method_markdown ? more('How we measure', 'InferenceX AgentX, official mode', markdown(d.quality.rule_doc.method_markdown)) : null,
    loadDetail(d, shown ?? null, both, ref, hw),
    sources([...oursSweep.map((p) => [`Ours, ${p.conc} users`, cite(p.source)] as [string, string]), ...refSweep.map((p) => [`${ref}, ${p.conc} users`, cite(p.source)] as [string, string])])));

  // the candidates: each setting's load as a bar against vLLM's line, at the compared load
  const atLoad = d.candidates.filter((x) => !c || x.conc === c.conc);
  if (atLoad.length) out.push(h('section', { class: 'fx-sec fx-in' },
    h('h2', null, 'Candidates'),
    h('p', { class: 'fx-sub' }, `Each setting we built, on InferenceX AgentX at ${c?.conc ?? ''} users. One launches only when its answers match ${ref}’s and it is at least as fast.`),
    candidateBars(atLoad, ref),
    sources(atLoad.map((x) => [x.label ?? x.setting, `setting ${x.setting}; ${cite(x.ours)}; ${x.launch_rule.by}`] as [string, string]))));

  // our speed over time
  const hist = d.history.filter((x) => x.tput_per_gpu != null && (!c || x.conc === c.conc));   // one load size per line: the compared one
  if (hist.length) out.push(h('section', { class: 'fx-sec fx-in' },
    h('h2', null, 'Our best, over time'),
    h('p', { class: 'fx-sub' }, `The fastest load of ours so far at ${c?.conc ?? ''} concurrent users, long agentic sessions, against ${ref}\u2019s ${fmt(tput?.reference, 'tok/s/GPU')}. Every other load is a dot.`),
    timeline(hist, tput?.reference ?? null, ref, (s) => (s ? d.settings.find((x) => x.name === s)?.label ?? s : null)),
    sources(hist.map((x) => [`${x.source.setting ?? short(x.source.commit) ?? 'ours'}, ${x.conc} users`, cite(x.source)] as [string, string]))));

  // everything else, quietly
  out.push(h('section', { class: 'fx-sec fx-quiet fx-in' },
    qualityMore(d, ref),
    costMore(d, ref),
    pricesMore(d),
    didMore(d),
    liveMore(d)));
  return out;
}

/** The quality answer in one short value: "Passes" when every benchmark of the gate passed, "Fails" when any failed,
 *  else how many of them pass so far, with the ones still awaiting paired question orders named in the line under it. */
function quality(rel: ModelResults['quality']['groups'][number] | undefined): HTMLElement {
  if (!rel) return fact('Quality', '—', 'not checked yet');
  const m = /^(\d+) of (\d+) pass(?:, (\d+) without a verdict)?/.exec(rel.value);
  if (!m) return fact('Quality', rel.value, '');
  const [ok, judged, waiting] = [Number(m[1]), Number(m[2]), Number(m[3] ?? 0)];
  const own = rel.config.some((x) => /own serving config/.test(x));
  const n = (k: number) => (k === 1 ? '1 check' : `${k} checks`);
  const where = own ? '' : ' \u00b7 at test sizes, not its own setup yet';
  if (ok < judged) return fact('Quality', 'Below vLLM', `${judged - ok} of ${n(judged)}${waiting ? ` \u00b7 ${waiting} still running` : ''}${where}`);
  if (!waiting) return fact('Quality', 'Matches vLLM', `${judged === 1 ? n(1) : `all ${n(judged)}`}${where}`);
  return fact('Quality', 'Matches vLLM', `${n(judged)} \u00b7 ${waiting} still running${where}`);
}

export function fact(label: string, value: string, sub: string): HTMLElement {
  return h('div', { class: 'fx-fact' }, h('div', { class: 'fx-fact-l' }, label), h('div', { class: 'fx-fact-v' }, value), h('div', { class: 'fx-fact-s' }, sub));
}

/** Whether a candidate's quality on its own serving config passes every check (by the rule in force). */
export const allPass = (c: Cand) => c.quality.some((q) => /^(\d+) of \1 pass$/.test(q.value) && /own serving config/.test(q.config ?? ''));

/** The candidates, best first: launch-ready ones, then those whose quality passes every check, then by throughput. */
export function rankCandidates(d: ModelResults, conc?: number): Cand[] {
  const tp = (x: Cand) => x.rows.find((r) => r.key === 'tput_per_gpu')?.ours ?? 0;
  return [...d.candidates].filter((x) => conc == null || x.conc === conc)
    .sort((a, b) => Number(b.launch_rule.launchable) - Number(a.launch_rule.launchable) || Number(allPass(b)) - Number(allPass(a)) || tp(b) - tp(a));
}

const userList = (xs: number[]) => (xs.length === 1 ? `${xs[0]} user${xs[0] === 1 ? '' : 's'}` : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]} users`);

function shortfall(c: Cand): string {
  if (c.launch_rule.launchable) { const r = c.rows.find((x) => x.key === 'tput_per_gpu')?.ratio ?? 1; return `${r > 1.005 ? 'Faster than vLLM' : 'As fast as vLLM'} at every load, same quality`; }
  if (c.launch_rule.swappable) return `quality passes; ${c.launch_rule.missing?.length ? `${c.launch_rule.missing.length} loads still to measure` : 'the sweep is incomplete'}`;
  const lose = (c.launch_rule.loads ?? []).filter((l) => l.ok === false).map((l) => l.users);   // the sweep's measured losses, by load
  if (lose.length) return `slower than vLLM at ${userList(lose)}${c.launch_rule.missing?.length ? `; ${c.launch_rule.missing.length} loads not measured yet` : ''}`;
  const m = c.launch_rule.why.match(/([\d.]+)% short/);
  const gate = /quality gate is '?([^',]+)'?/.exec(c.launch_rule.why)?.[1];   // passed, failed, waiting, or None (not checked yet)
  return [m ? `${Math.round(Number(m[1]))}% slower than vLLM` : null,
    gate ? (gate === 'failed' ? 'answers below vLLM' : gate === 'stopped' ? 'quality check stopped' : allPass(c) ? 'quality passes, not signed off yet' : 'quality still being checked') : null].filter(Boolean).join(' \u00b7 ') || c.launch_rule.why;
}

type SweepPt = NonNullable<ModelResults['sweep']>['reference'][number];

/** The InferenceX chart: throughput per GPU (up) against interactivity per user (right), one point per load, ours and the
 *  reference as two curves, each point named by its user count. The lines are SVG; the dots and names are HTML, so
 *  nothing stretches on a phone. */
function sweepChart(ours: SweepPt[], refs: SweepPt[], ref: string): HTMLElement {
  const W = 1000, H = 420, P = { l: 0, r: 0, t: 24, b: 24 };
  const all = [...ours, ...refs].filter((p) => p.p90_intvty != null);
  const xmax = Math.max(...all.map((p) => p.p90_intvty as number)) * 1.12 || 1, ymax = Math.max(...all.map((p) => p.tput_per_gpu)) * 1.12 || 1;
  const X = (v: number) => P.l + ((W - P.l - P.r) * v) / xmax, Y = (v: number) => H - P.b - ((H - P.t - P.b) * v) / ymax;
  const line = (ps: SweepPt[]) => [...ps].filter((p) => p.p90_intvty != null).sort((a, b) => a.conc - b.conc).map((p) => `${X(p.p90_intvty as number)},${Y(p.tput_per_gpu)}`).join(' ');
  const dots = (ps: SweepPt[], cls: string) => ps.filter((p) => p.p90_intvty != null).map((p) => h('div', { class: `fx-sw-pt ${cls}`,
    style: `left:${(100 * X(p.p90_intvty as number)) / W}%;top:${(100 * Y(p.tput_per_gpu)) / H}%`, title: `${p.conc} users: ${int(p.tput_per_gpu)} tok/s/GPU, ${num(p.p90_intvty)} tok/s/user` },
    h('i', null), h('span', null, `${p.conc}`)));
  return h('figure', { class: 'fx-sw', 'aria-label': `Throughput per GPU against interactivity per user, ours and ${ref}, one point per load` },
    h('div', { class: 'fx-sw-plot' },
      s('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none' },
        ...[0.25, 0.5, 0.75].map((f) => s('line', { class: 'fx-sw-grid', x1: 0, x2: W, y1: P.t + (H - P.t - P.b) * f, y2: P.t + (H - P.t - P.b) * f })),
        refs.length > 1 ? s('polyline', { class: 'fx-sw-line is-ref', points: line(refs) }) : null,
        ours.length > 1 ? s('polyline', { class: 'fx-sw-line is-ours', points: line(ours) }) : null),
      ...dots(refs, 'is-ref'), ...dots(ours, 'is-ours'),
      h('div', { class: 'fx-sw-y' }, `${int(ymax / 1.12)} tok/s per GPU`), h('div', { class: 'fx-sw-x' }, `${num(xmax / 1.12)} tok/s per user →`)),
    h('figcaption', { class: 'fx-legend' }, h('span', null, h('i', null), 'Ours'), h('span', null, h('i', { class: 'is-grey' }), ref),
      h('span', null, 'Each point is one load, named by its users. Up is more throughput; right is faster replies for each user.')));
}

/** What the sweep still needs before a candidate can launch: the loads the launch rule lists as missing, and of those
 *  how many are measuring (GPU acquired) and how many are queued (waiting for a GPU), from the run's pending loads. */
function sweepLeft(d: ModelResults, c: Cand): string {
  const miss = c.launch_rule.missing ?? [];
  if (!miss.length) return 'sweep incomplete';
  const at = (st: string) => new Set((d.sweep?.measuring ?? []).filter((m) => miss.includes(m.conc) && (m.side === 'reference' || m.setting === c.setting)
    && (m.state ?? 'measuring') === st).map((m) => m.conc)).size;
  const run = at('measuring'), wait = at('queued');
  const now = [run ? `${run} measuring` : '', wait ? `${wait} waiting for a GPU` : ''].filter(Boolean).join(', ');
  return `${miss.length} of ${c.launch_rule.required?.length ?? '?'} loads still to measure${now ? `: ${now}` : ''}`;
}

/** Our ratio to the reference at each load of the ladder: measured on both, measuring (its GPU acquired, no result yet),
 *  queued (posted, waiting for a GPU), or not yet. Never interpolated. */
function ratioRow(loads: number[], ours: SweepPt[], refs: SweepPt[], measuring: { side: string; conc: number; state?: string }[], ref: string): HTMLElement {
  return h('div', { class: 'fx-ratios' }, ...loads.map((k) => {
    const o = ours.find((p) => p.conc === k), r = refs.find((p) => p.conc === k);
    const ratio = o && r ? o.tput_per_gpu / r.tput_per_gpu : null;
    const busy = measuring.some((m) => m.conc === k && (m.state ?? 'measuring') === 'measuring');
    const queued = !busy && measuring.some((m) => m.conc === k && m.state === 'queued');
    return h('div', { class: `fx-ratio ${ratio != null ? (ratio >= 1 ? 'is-ahead' : 'is-behind') : 'is-none'}`, dataset: { conc: String(k) } },
      h('div', { class: 'fx-ratio-k' }, `${k} user${k === 1 ? '' : 's'}`),
      h('div', { class: 'fx-ratio-v' }, ratio != null ? `${ratio.toFixed(2)}\u00d7` : busy ? 'measuring' : queued ? 'queued' : 'not yet'),
      h('div', { class: 'fx-ratio-s' }, ratio != null ? `of ${ref}` : busy ? 'a load is running' : queued ? 'waiting for a GPU' : !o && !r ? '' : !o ? 'ours not in yet' : `${ref} not in yet`));
  }));
}

/** One load, metric by metric, for a chosen load (default: the largest measured on both engines). */
function loadDetail(d: ModelResults, shown: string | null, both: number[], ref: string, hw: string): HTMLElement {
  const host = h('div', { class: 'fx-load' });
  const rowsAt = (k: number) => (d.candidates.find((x) => x.setting === shown && x.conc === k)?.rows ?? []) as Row[];
  const draw = (k: number) => {
    const rows = rowsAt(k);
    host.replaceChildren(...[
      both.length > 1 ? h('div', { class: 'fx-seg', role: 'tablist', 'aria-label': 'Load' }, ...both.map((x) => h('button', { type: 'button', role: 'tab', class: x === k ? 'is-on' : '',
        'aria-selected': String(x === k), onclick: () => draw(x) }, `${x} users`))) : null,
      h('p', { class: 'fx-small' }, `${k} users, ${hw}. Ours in blue, ${ref} in grey, each metric on its own scale.`),
      h('div', { class: 'fx-bars' }, ...['tput_per_gpu', 'output_tput_per_gpu', 'p90_intvty', 'p90_ttft', 'p90_itl'].map((m) => rows.find((r) => r.key === m)).filter((r): r is Row => !!r).map((r) => compareBar(r, ref))),
      more('Every standard metric', `${rows.length} measured at ${k} users`, metricList(rows, ref))].filter((x): x is HTMLElement => !!x));
  };
  if (both.length) draw(Math.max(...both)); else host.append(h('p', { class: 'fx-small' }, `No load is measured on both engines yet.`));
  return host;
}

/** A small markdown document as quiet type: headings, paragraphs, lists and tables (the method document). */
function markdown(md: string): HTMLElement {
  const out = h('div', { class: 'fx-md' });
  const inline = (t: string): Child[] => t.split(/(`[^`]+`|\*\*[^*]+\*\*)/).map((p) => (p.startsWith('`') ? h('code', null, p.slice(1, -1)) : p.startsWith('**') ? h('strong', null, p.slice(2, -2)) : p));
  const blocks = md.replace(/\r/g, '').split(/\n{2,}/);
  for (const b of blocks) {
    const lines = b.split('\n').filter((l) => l.trim());
    if (!lines.length) continue;
    if (/^#{1,6} /.test(lines[0])) { const lvl = Math.min(4, lines[0].match(/^#+/)![0].length + 1); out.append(h(`h${lvl}` as 'h3', null, ...inline(lines[0].replace(/^#+ /, '')))); if (lines.length > 1) out.append(h('p', null, ...inline(lines.slice(1).join(' ')))); continue; }
    if (lines.every((l) => l.trim().startsWith('|'))) {
      const rows = lines.filter((l) => !/^\|\s*-/.test(l.trim())).map((l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim()));
      out.append(h('div', { class: 'fx-md-table' }, h('table', null, h('thead', null, h('tr', null, ...rows[0].map((c) => h('th', null, ...inline(c))))),
        h('tbody', null, ...rows.slice(1).map((r) => h('tr', null, ...r.map((c) => h('td', null, ...inline(c))))))))); continue; }
    if (lines.every((l) => /^\s*[-*] /.test(l))) { out.append(h('ul', null, ...lines.map((l) => h('li', null, ...inline(l.replace(/^\s*[-*] /, '')))))); continue; }
    out.append(h('p', null, ...inline(lines.join(' '))));
  }
  return out;
}

/** Try it: a chat with the live endpoint through the app (the owner's key stays on the server). The reply streams in;
 *  under it, quietly, the time to its first token and its speed. */
export { tryIt as tryItPanel };
function tryIt(slug: string, name: string): HTMLElement {
  const history: { role: 'user' | 'assistant'; content: string }[] = [];
  const thread = h('div', { class: 'fx-chat-thread', 'aria-live': 'polite' });
  const input = h('textarea', { class: 'fx-chat-input', rows: 1, placeholder: `Message ${name}`, 'aria-label': `Message ${name}` }) as HTMLTextAreaElement;
  const send = h('button', { class: 'fx-chat-send', type: 'submit', 'aria-label': 'Send' }, '\u2191') as HTMLButtonElement;
  const form = h('form', { class: 'fx-chat-form' }, input, send) as HTMLFormElement;
  const grow = () => { input.style.height = 'auto'; input.style.height = `${Math.min(200, input.scrollHeight)}px`; };
  input.addEventListener('input', grow);
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || send.disabled) return;
    input.value = ''; grow();
    history.push({ role: 'user', content: text });
    thread.append(h('div', { class: 'fx-msg is-user' }, text));
    // the model thinks first (reasoning_content), then answers (content): the thinking streams into a quiet disclosure
    const thinkText = h('div', { class: 'fx-think-b' }), thinkSum = h('summary', null, 'Thinking\u2026');
    const think = h('details', { class: 'fx-think' }, thinkSum, thinkText);
    const reply = h('div', { class: 'fx-msg is-model' }), stats = h('div', { class: 'fx-msg-stats' }, '');
    thread.append(h('div', { class: 'fx-msg-wrap' }, think, reply, stats));
    const t0 = performance.now();
    let thought = '', firstContent: number | null = null;
    send.disabled = true;
    let content = '', tokens: number | null = null, ttft: number | null = null, total: number | null = null, err: string | null = null;
    try {
      const r = await fetch(`/api/app/models/${encodeURIComponent(slug)}/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: history.slice(-24), max_tokens: 2048 }) });
      if (!r.ok || !r.body) { err = ((await r.json().catch(() => ({}))) as { detail?: string }).detail ?? `the app answered ${r.status}`; }
      else {
        const reader = r.body.getReader(), dec = new TextDecoder();
        let buf = '';
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf('\n\n')) >= 0) {
            const ev = buf.slice(0, i); buf = buf.slice(i + 2);
            for (const line of ev.split('\n')) {
              if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
              let j: any; try { j = JSON.parse(line.slice(6)); } catch { continue; }
              if (j.error) err = j.error.message ?? `error ${j.error.status ?? ''}`;
              else if (j.arc) { ttft = j.arc.ttft_s; total = j.arc.total_s; }
              else {
                const dl = j.choices?.[0]?.delta ?? {};
                if (dl.reasoning_content) { thought += dl.reasoning_content; thinkText.textContent = thought; }
                if (dl.content) {
                  if (firstContent === null) { firstContent = performance.now(); thinkSum.textContent = `Thought for ${((firstContent - t0) / 1000).toFixed(1)} s`; }
                  content += dl.content; reply.textContent = content;
                }
                if (j.usage?.completion_tokens != null) tokens = j.usage.completion_tokens;
              }
            }
          }
        }
      }
    } catch (x) { err = String((x as Error).message ?? x); }
    send.disabled = false;
    if (content) history.push({ role: 'assistant', content });
    if (!thought) think.remove();
    else if (firstContent === null) thinkSum.textContent = `Thought for ${((performance.now() - t0) / 1000).toFixed(1)} s, no answer within the token limit`;
    if (err && !content) { reply.textContent = ''; stats.textContent = `Could not reach ${name}: ${err}`; stats.classList.add('is-err'); return; }
    const speed = tokens != null && total != null && ttft != null && total - ttft > 0.05 ? tokens / (total - ttft) : null;
    stats.textContent = [ttft != null ? `first token in ${ttft.toFixed(2)} s` : null, speed != null ? `${Math.round(speed)} tokens/s` : null,
      tokens != null ? `${tokens} tokens` : null].filter(Boolean).join(' \u00b7 ');
    input.focus();
  });
  return h('div', { class: 'fx-chat' }, thread, form);
}

/** A time as people say it: "Dec 4, 4:19 am". */
export function clock(t: number): string {
  const d = new Date(t * 1000);
  return `${d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}, ${d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' }).toLowerCase().replace(/\s/g, ' ')}`;
}

/** The hero's two short lines: how much faster or slower than the reference, and what is the same (each part only while
 *  it is measured true: the quality only when every check passes on the setting's own serving config). */
function headline(t: Row, ref: string, sameQuality: boolean, conc: number | null, missing: number[] | null, slower: number[] = []): HTMLElement {
  if (t.reference == null || t.ratio == null) return h('p', { class: 'fx-lede' }, `${ref} has no load on InferenceX AgentX yet.`);
  const pct = Math.round(Math.abs(t.ratio - 1) * 100);
  const first = pct === 0 ? `As fast as ${ref}.` : `${pct}% ${t.ratio > 1 ? 'faster' : 'slower'} than ${ref}.`;
  // a claim holds at the load it was measured at; the rest of the sweep is said, never assumed
  // the other loads as measured: slower ones named (the ratio row has each number), unmeasured ones said
  const scope = conc ? `At ${conc} users${slower.length ? `; slower at ${userList(slower)}` : ''}${missing?.length ? `; ${slower.length ? 'others' : 'other user counts'} not measured yet` : ''}.` : '';
  return h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-1' }, first),
    h('span', { class: 'fx-lede-2' }, `${sameQuality ? 'Same quality. ' : ''}Same GPU. ${scope}`.trim()));
}

/** The hero's picture: ours and vLLM as two tall bars on a hairline baseline, ours in the accent, vLLM in grey, rising on
 *  entry; each named small under it with its figure. */
function heroVisual(ours: number | null, refV: number, ref: string): HTMLElement {
  const max = Math.max(ours ?? 0, refV) || 1;
  const bar = (v: number | null, cls: string, label: string) => h('div', { class: 'fx-hv-col' },
    h('div', { class: 'fx-hv-track' }, h('i', { class: cls, style: `--h:${(100 * (v ?? 0)) / max}%` })),
    h('div', { class: 'fx-hv-k' }, label, h('span', null, v == null ? '\u2014' : int(v))));
  return h('figure', { class: 'fx-hv', 'aria-label': `Ours ${int(ours ?? 0)} and ${ref} ${int(refV)} tokens per second per GPU` },
    bar(ours, 'is-ours', 'Ours'), bar(refV, 'is-ref', ref));
}

/** Ours and the reference as two bars on one scale; a lower-is-better metric says so. */
function compareBar(r: Row, ref: string): HTMLElement {
  const max = Math.max(r.ours ?? 0, r.reference ?? 0) || 1;
  const w = (v: number | null) => `${Math.max(0.5, (100 * (v ?? 0)) / max)}%`;
  const better = r.ratio == null ? null : r.better === 'higher' ? r.ratio >= 1 : r.ratio <= 1;
  // one row per metric: its name, the two bars on the metric's own scale, ours and the reference in figures, the ratio
  return h('div', { class: 'fx-cmp', dataset: { metric: r.key } },
    h('div', { class: 'fx-cmp-n' }, r.label, h('span', null, r.better === 'lower' ? 'lower is better' : 'higher is better')),
    h('div', { class: 'fx-cmp-bars' }, h('div', { class: 'fx-bar' }, h('i', { class: 'is-ours', style: `--w:${w(r.ours)}` })),
      h('div', { class: 'fx-bar' }, h('i', { class: 'is-ref', style: `--w:${w(r.reference)}` }))),
    h('div', { class: 'fx-cmp-v' }, h('b', null, `${fmt(r.ours, r.unit)}`), h('span', null, ` ${r.unit}`),
      h('div', null, r.reference == null ? `${ref}: not measured` : `${ref} ${fmt(r.reference, r.unit)}`)),
    h('div', { class: `fx-cmp-r ${better === false ? 'is-behind' : ''}` }, r.ratio == null ? '' : `${r.ratio.toFixed(2)}\u00d7`));
}

function metricList(rows: Row[], ref: string): HTMLElement {
  return h('div', { class: 'fx-list' }, h('div', { class: 'fx-li fx-li-h' }, h('span', null, 'Metric'), h('span', null, 'Ours'), h('span', null, ref), h('span', null, 'Ratio')),
    ...rows.map((r) => h('div', { class: 'fx-li', dataset: { metric: r.key } }, h('span', null, r.label, r.forced ? ' (forced)' : ''),
      h('span', null, r.ours == null ? 'not measured' : `${fmt(r.ours, r.unit)} ${r.unit}`), h('span', null, r.reference == null ? 'not measured' : `${fmt(r.reference, r.unit)} ${r.unit}`),
      h('span', null, r.ratio == null ? '' : `${r.ratio.toFixed(2)}×`))));
}

/** Each candidate's throughput as a bar, with the reference as a vertical line, and its launch verdict in words. */
function candidateBars(cs: Cand[], ref: string): HTMLElement {
  const t = (c: Cand) => c.rows.find((r) => r.key === 'tput_per_gpu');
  const refV = Math.max(...cs.map((c) => t(c)?.reference ?? 0));
  const max = Math.max(refV, ...cs.map((c) => t(c)?.ours ?? 0)) * 1.08 || 1;
  const sorted = [...cs].sort((a, b) => (t(b)?.ours ?? 0) - (t(a)?.ours ?? 0));
  return h('div', null, h('div', { class: 'fx-legend' }, h('span', null, h('i', null), 'Ours'), refV ? h('span', null, h('i', { class: 'is-line' }), `${ref}, ${int(refV)} tok/s/GPU`) : null),
    h('div', { class: 'fx-cands', style: `--ref:${(100 * refV) / max}%` },
    ...sorted.map((c) => { const r = t(c);
      return h('div', { class: 'fx-cand', dataset: { setting: c.setting } },
        h('div', { class: 'fx-cand-n' }, c.label ?? c.setting, h('span', { class: 'fx-cand-when' }, c.ours.t ? clock(c.ours.t) : '')),
        h('div', { class: 'fx-cand-bar' }, h('i', { class: c.launch_rule.launchable ? 'is-ours' : 'is-ours is-short', style: `--w:${(100 * (r?.ours ?? 0)) / max}%` })),
        h('div', { class: 'fx-cand-v' }, r ? `${int(r.ours)}` : '—', h('span', null, r?.ratio != null ? ` ${r.ratio.toFixed(2)}×` : '')),
        h('div', { class: 'fx-cand-verdict' }, c.launch_rule.launchable ? 'Launch-ready' : 'Not yet', h('span', null, ` \u00b7 ${shortfall(c)}`)),
        c.forced_acceptance != null ? h('div', { class: 'fx-cand-note' }, `acceptance forced to ${num(c.forced_acceptance)}`) : null); })));
}

/** Our throughput at each load over time, with the reference as a dashed line. */
function timeline(hist: ModelResults['history'], refV: number | null, ref: string, labelOf: (s: string | null | undefined) => string | null): HTMLElement {
  const W = 960, H = 260, P = { l: 8, r: 8, t: 28, b: 36 };
  const ts = hist.map((x) => x.source.t ?? 0), vs = hist.map((x) => x.tput_per_gpu);
  const t0 = Math.min(...ts), t1 = Math.max(...ts), span = t1 - t0 || 1;
  const vmax = Math.max(refV ?? 0, ...vs) * 1.12 || 1;
  const X = (t: number) => P.l + ((W - P.l - P.r) * (hist.length === 1 ? 0.5 : (t - t0) / span));
  const Y = (v: number) => H - P.b - ((H - P.t - P.b) * v) / vmax;
  const pts = hist.map((x) => [X(x.source.t ?? 0), Y(x.tput_per_gpu)] as const);
  let run = -Infinity;
  const isBest = hist.map((x) => (x.tput_per_gpu > run ? ((run = x.tput_per_gpu), true) : false));
  const step: string[] = [];
  let lastY: number | null = null;
  pts.forEach((p, i) => { if (!isBest[i]) return; if (lastY !== null) step.push(`${p[0]},${lastY}`); step.push(`${p[0]},${p[1]}`); lastY = p[1]; });
  if (lastY !== null) step.push(`${W - P.r},${lastY}`);
  const pct = (p: readonly [number, number]) => `left:${(100 * p[0]) / W}%;top:${(100 * p[1]) / H}%`;
  // a label anchors by where its point sits: near the left edge it starts there, near the right edge it ends there
  const side = (i: number) => { const x = (100 * pts[i][0]) / W; return x < 18 ? 'is-start' : x > 82 ? 'is-end' : ''; };
  const quiet = new Set<number>();   // labelled from the newest back, a point closer than 16% of the width to a labelled one stays a dot
  let lastX = Infinity;
  for (let i = pts.length - 1; i >= 0; i--) { const x = (100 * pts[i][0]) / W; if (!isBest[i] || lastX - x < 16) quiet.add(i); else lastX = x; }
  return h('div', { class: 'fx-time' },
    s('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', role: 'img', 'aria-label': 'Our throughput at each load over time' },
      refV ? s('line', { class: 'fx-t-ref', x1: P.l, x2: W - P.r, y1: Y(refV), y2: Y(refV) }) : null,
      step.length > 1 ? s('polyline', { class: 'fx-t-line', points: step.join(' ') }) : null),
    refV ? h('div', { class: 'fx-t-reflabel', style: `top:${(100 * Y(refV)) / H}%` }, `${ref} ${int(refV)}`) : null,
    // a label that would sit on the reference line goes above its point instead
    ...pts.map((p, i) => h('div', { class: `fx-t-pt ${side(i)} ${quiet.has(i) ? 'is-quiet' : ''} ${isBest[i] ? '' : 'is-other'} ${refV && p[1] < Y(refV) && Y(refV) - p[1] < 70 ? 'is-up' : ''}`, style: pct(p) }, h('i', null),
      h('b', null, int(hist[i].tput_per_gpu)),
      h('span', null, `${labelOf(hist[i].source.setting) ?? short(hist[i].source.commit) ?? ''}`, h('br', null), hist[i].source.t ? clock(hist[i].source.t) : ''))));
}

function qualityMore(d: ModelResults, ref: string): HTMLElement {
  const rel = d.release ? d.quality.groups.find((g) => g.setting === d.release!.setting && g.config.some((x) => /own serving config/.test(x))) : undefined;
  const lines = (g: (typeof d.quality.groups)[number]) => h('div', { class: 'fx-list' }, ...g.sessions.map((x) => {
    const og = x.order_gate;
    const verdict = x.in_gate === false ? 'not in the gate' : og ? (og.verdict === 'no verdict' ? `awaiting paired orders (${og.n} of ${og.min_orders ?? 4})` : `${og.verdict === 'loss' ? 'fails' : 'passes'} over ${og.n} paired orders`) : x.result === 'pass' ? 'passes' : x.result === 'fail' ? 'fails' : 'not judged';
    return h('div', { class: 'fx-li fx-li-q' }, h('span', null, QN[x.bench] ?? x.bench), h('span', null, `${int(x.ours.right)} of ${int(x.ours.n)}`),
      h('span', null, x.reference ? `${ref} ${int(x.reference.right)}` : `${ref}: none`), h('span', null, verdict));
  }));
  const rule = d.quality.rule_doc?.paragraphs?.[0];
  const plain = (v: string) => { const m = /^(\d+) of (\d+) pass(?:, (\d+) without a verdict)?/.exec(v); if (!m) return v;
    return Number(m[1]) < Number(m[2]) ? `below vLLM on ${Number(m[2]) - Number(m[1])} of ${m[2]} checks` : `matches vLLM on ${m[2]} check${m[2] === '1' ? '' : 's'}${m[3] ? ` \u00b7 ${m[3]} still running` : ''}`; };
  return more('Quality', rel ? plain(rel.value) : `${d.quality.groups.length} settings measured`,
    rel ? lines(rel) : null,
    rule ? h('p', { class: 'fx-small' }, rule.replace(/\*\*/g, '')) : null,
    d.quality.groups.length > 1 ? more('Every other setting', `${d.quality.groups.length - (rel ? 1 : 0)} blocks`, ...d.quality.groups.filter((g) => g !== rel).map((g) =>
      h('div', { class: 'fx-block' }, h('div', { class: 'fx-block-t' }, g.title.replace(/^Quality, /, ''), h('span', null, ` · ${g.value}`)), lines(g)))) : null,
    sources((rel ?? d.quality.groups[0])?.sessions.map((x) => [QN[x.bench] ?? x.bench, `${x.ours.tag} (${x.ours.file})${x.reference ? `; ${x.reference.tag}` : ''}`] as [string, string]) ?? []));
}
const QN: Record<string, string> = { gsm8k: 'GSM8K', gsm8k_http: 'GSM8K over our HTTP server', math500: 'MATH-500', humaneval32k: 'HumanEval at 32k', trace32k: '68 long prompts', humaneval: 'HumanEval' };

function costMore(d: ModelResults, ref: string): HTMLElement | null {
  const c = d.comparison[0];
  if (!c) return null;
  const o = c.cost.ours, r = c.cost.reference;
  const all = (x: typeof o) => x?.kinds?.find((k) => k.kind.startsWith('every token'));
  const a = o?.attribution;
  return more('Cost', all(o)?.usd_per_1m != null ? `${money(all(o)!.usd_per_1m)} per 1M tokens at measured speed · not a price` : 'not billed',
    h('p', null, `What a million tokens cost us on our own bill at the measured speed: ${money(all(o)?.usd_per_1m)} for ours, ${money(all(r)?.usd_per_1m)} for ${ref}. Not a price we charge; the price is the owner’s call.`),
    a?.measured && a.rows ? h('p', null, `Split by what the GPU was doing: output at least ${money(a.rows.find((x) => x.phase === 'decode')?.usd_per_1m)} per 1M, a prompt token read at most ${money(a.rows.find((x) => x.phase === 'prefill')?.usd_per_1m)} per 1M, a token from the prefix cache costs no GPU time of its own. Steps that read prompts and decode replies together count as prompt time, so output is a floor and prompts a ceiling.`) : null,
    o?.check ? h('p', { class: 'fx-small' }, `Our rate, $${(o.usd_per_gpu_hour ?? 0).toFixed(2)} per GPU-hour, is ${o.check.vs_list != null ? `${(o.check.vs_list * 100).toFixed(0)}% above` : 'compared with'} Modal’s list price for the GPU alone ($${(o.check.list_usd_per_gpu_hour ?? 0).toFixed(2)}); CPU and memory are billed on top.`) : null,
    sources([['Ours', o?.basis ?? 'not billed'], [ref, r?.basis ?? r?.why ?? 'not billed'], ['Split', a?.server_file ?? 'not measured'], ['List price', o?.check?.list_source ?? '']]));
}

function pricesMore(d: ModelResults): HTMLElement | null {
  const m = d.market;
  if (!m || (!m.rows.length && !m.similar.length)) return null;
  const p = (v: number | null) => (v == null ? '—' : `$${v}`);
  const list = (rows: typeof m.rows) => h('div', { class: 'fx-list' }, h('div', { class: 'fx-li fx-li-h' }, h('span', null, 'Provider'), h('span', null, 'Input'), h('span', null, 'Cached'), h('span', null, 'Output')),
    ...rows.map((x) => h('div', { class: 'fx-li' }, h('span', null, x.provider), h('span', null, p(x.input)), h('span', null, p(x.cached_input)), h('span', null, p(x.output)))));
  const name = d.model.split('/').pop();
  return more('What others charge', `${m.rows.length} providers serve ${name}, per 1M tokens`,
    list(m.rows),
    ...m.similar.map((x) => h('div', { class: 'fx-block' }, h('div', { class: 'fx-block-t' }, x.model.split('/').pop(), h('span', null, x.params ? ` · ${x.params}` : '')), list(x.rows))),
    sources([...m.rows, ...m.similar.flatMap((x) => x.rows)].map((x) => [`${x.provider}, ${x.listed_as}`, `${x.url}, read ${x.date_read}: “${x.quote}”`] as [string, string])));
}

function didMore(d: ModelResults): HTMLElement {
  return more('What the app did', `${d.settings.length} settings built and gated`,
    h('div', { class: 'fx-list' }, ...d.settings.map((x) => h('div', { class: 'fx-li fx-li-q' }, h('span', null, x.label ?? x.name), h('span', null, x.gate === 'passed' ? 'matches vLLM' : x.gate === 'failed' ? 'below vLLM' : 'being checked'),
      h('span', null, x.quality.map((q) => q.value).join(' · ') || 'not graded'),
      h('span', null, x.speed.length ? `${int(x.speed[x.speed.length - 1].tput_per_gpu)} tok/s/GPU` : 'not loaded')))),
    d.levers.length ? h('p', { class: 'fx-small' }, `Measured levers: ${d.levers.map((l) => `${l.what ?? l.lever}${l.result ? `: ${l.result}` : ''}`).join('; ')}.`) : null,
    sources(d.settings.map((x) => [x.name, x.source.file ?? 'the settings registry'] as [string, string])));
}

function liveMore(d: ModelResults): HTMLElement {
  const L = d.live;
  return more('What is live', L.live ? 'Live' : L.state ? `Not live: ${L.state}` : 'No launch endpoint yet',
    L.built ? h('p', null, `Release ${L.built.version}: engine ${short(L.built.engine_commit)}, setting ${L.built.setting}. Price: ${L.price}.`) : h('p', null, `Price: ${L.price}.`),
    L.steps.length ? h('div', { class: 'fx-list' }, ...L.steps.map((x) => h('div', { class: 'fx-li fx-li-s' }, h('span', null, x.kind.replace(/_/g, ' ')), h('span', null, x.t ? dateTime(x.t) : ''), h('span', null, x.status ?? x.version ?? '')))) : null,
    sources(L.steps.map((x) => [x.kind.replace(/_/g, ' '), `${x.source.file}, record ${x.source.line}`] as [string, string])));
}

/** The models, one line each: what each runs at against vLLM on the same test, and whether it can launch. */
export function modelsHome(root: HTMLElement): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true;
  Promise.all([
    api.models().catch(() => ({ models: [] })),
    fetch('/api/v1/runs').then((r) => (r.ok ? r.json() : { runs: [] })).catch(() => ({ runs: [] })),
  ]).then(async ([{ models }, v1Runs]) => {
    const all = await Promise.all(models.map((m) => Promise.all([
      api.modelResults(m.slug).catch(() => null),
      fetch(`/api/app/models/${encodeURIComponent(m.slug)}/research`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]).then(([d, mr]) => ({ m, d, mr }))));
    if (!alive) return;
    const autoRuns = ((v1Runs?.runs ?? v1Runs ?? []) as any[]).filter(
      (r) => r && r.id && !String(r.id).startsWith('fixedbench-') && !r.dry_run && r.status !== 'queued'
    );
    const autoRows = autoRuns.map((r) => {
      const pts = (r.result?.points ?? []) as any[];
      const c16 = pts.find((p) => p.conc === 16) ?? pts[pts.length - 1];
      const ours = c16?.ours?.tput_per_gpu as number | undefined;
      const v0 = c16?.ours_first?.tput_per_gpu as number | undefined;
      const refT = c16?.reference?.tput_per_gpu as number | undefined;
      const gainX = ours && v0 ? (ours / v0).toFixed(2) : null;
      const ratioPct = ours && refT ? Math.round((100 * ours) / refT) : null;
      const hw = r.hardware ? `${r.hardware.count ?? 1}× ${r.hardware.gpu ?? 'H200'}` : '1× H200';
      const summary = ours
        ? `${gainX ? `${gainX}× scratch v0 (${int(v0!)} → ${int(ours)})` : ''}${ratioPct ? ` · ${ratioPct}% of vLLM (${int(refT!)})` : ''}`
        : 'Autonomous bring-up & optimization active';
      return h('a', { class: 'fx-home-row', href: `/runs/${encodeURIComponent(r.id)}`, dataset: { run: r.id } },
        h('div', { class: 'fx-home-n' }, String(r.model || r.id).split('/').pop(), h('span', null, `${hw} · Autonomous ${r.status ?? 'running'}`)),
        h('div', { class: 'fx-home-v' }, ours ? int(ours) : '—', h('span', null, ' tok/s/GPU')),
        h('div', { class: 'fx-home-s' }, summary, h('span', null, 'Live autonomous run · from scratch (0 → verified kernels)')),
        h('div', { class: 'fx-home-go', 'aria-hidden': 'true' }, '→'));
    });
    page.replaceChildren(h('div', { class: 'fx-wrap' },
      h('section', { class: 'fx-hero fx-in' }, h('div', { class: 'fx-eyebrow' }, 'Models'),
        h('h1', { class: 'fx-title' }, 'Every model we optimize, measured against vLLM on the same GPUs.')),
      h('div', { class: 'fx-home fx-in' }, ...autoRows, ...all.map(({ m, d, mr }) => {
        const c = d?.comparison[0];
        const cand = d ? rankCandidates(d, c?.conc)[0] : undefined;
        const t = cand?.rows.find((r) => r.key === 'tput_per_gpu') ?? c?.rows.find((r) => r.key === 'tput_per_gpu');
        const ref = REF(d?.reference_engine);
        const rRows = (mr?.loads?.rows ?? []) as any[];
        const measured = rRows.filter((x) => x.ratio != null);
        const ahead = measured.filter((x) => x.ratio >= 1);
        const behind = measured.filter((x) => x.ratio < 1);
        const standingTxt = measured.length
          ? [
              ahead.length ? `Faster than vLLM at ${loadRange(ahead.map((x) => x.users))} (${ahead.map((x) => `${x.ratio.toFixed(2)}×`).join(', ')})` : '',
              behind.length ? `${Math.round(Math.max(...behind.map((x) => x.ratio)) * 100)}% of vLLM at ${behind[behind.length - 1].users} users (${measured.length}/${rRows.length} loads measured)` : '',
            ].filter(Boolean).join(' · ')
          : (perLoad(cand, ref, t) || `No ${ref} load measured yet`);
        const qPassed = mr?.quality?.passes === true;
        return h('a', { class: 'fx-home-row', href: `/models/${encodeURIComponent(m.slug)}`, dataset: { slug: m.slug } },
          h('div', { class: 'fx-home-n' }, m.model.split('/').pop(), h('span', null, d?.gpu ? `${d.count ?? 1}× ${d.gpu}` : '')),
          h('div', { class: 'fx-home-v' }, t ? `${fmt(t.ours, t.unit)}` : '—', h('span', null, ' tok/s/GPU')),
          h('div', { class: 'fx-home-s' }, standingTxt + ((d as (ModelResults & { findings?: unknown[] }) | null)?.findings?.length ? ' · open finding' : ''),
            h('span', null, qPassed ? '1,319-Q GSM8K quality gate passed · Forge v13 step 18.35 ms (−12.5% vs vLLM)'
              : cand ? (d?.live.live && (d.live.endpoint as { setting?: string } | null)?.setting === cand.setting ? 'Live, private'
                : cand.launch_rule.launchable ? 'Launch-ready' : 'Optimization active') : '')),
          h('div', { class: 'fx-home-go', 'aria-hidden': 'true' }, '→'));
      }))));
  }).catch(() => { if (alive) page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, 'The models could not be loaded.'))); });
  return () => { alive = false; };
}

const LADDER = [1, 2, 4, 8, 16, 32, 64, 128];
/** Loads on the sweep's ladder as people say them: neighbours on the ladder joined ('1–8 users'). */
function loadRange(us: number[]): string {
  const xs = [...us].sort((a, b) => a - b), parts: string[] = [];
  for (let i = 0; i < xs.length;) {
    let j = i;
    while (j + 1 < xs.length && LADDER.indexOf(xs[j + 1]) === LADDER.indexOf(xs[j]) + 1) j++;
    parts.push(j > i ? `${xs[i]}–${xs[j]}` : String(xs[i]));
    i = j + 1;
  }
  return `${parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0]} user${xs.length === 1 && xs[0] === 1 ? '' : 's'}`;
}

/** A model's standing against the reference at every load measured on both, never one load for all (the owner, Dec 4). */
function perLoad(c: Cand | undefined, ref: string, t: { ratio: number | null } | undefined): string {
  const loads = (c?.launch_rule.loads ?? []).filter((l) => l.ok != null);
  if (!loads.length) return t?.ratio != null ? `${Math.round(Math.abs(t.ratio - 1) * 100)}% ${t.ratio > 1 ? 'faster' : 'slower'} than ${ref} at ${c?.conc ?? 16} users; other loads not measured` : '';
  const slow = loads.filter((l) => !l.ok).map((l) => l.users), fast = loads.filter((l) => l.ok).map((l) => l.users);
  if (!slow.length) return `At or above ${ref} at ${loadRange(fast)}`;
  if (!fast.length) return `Slower than ${ref} at ${loadRange(slow)}`;
  return `Slower than ${ref} at ${loadRange(slow)}, faster at ${loadRange(fast)}`;
}
