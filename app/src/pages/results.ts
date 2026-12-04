// Results: what a run measured on its workload, against the reference engines on the same GPUs. Every point names the
// run that measured it, every number comes from the run's ledger (through the API), and points not yet measured show
// as such. The page refreshes itself while the run is active, so points posted tonight fill in without a reload.
import { api, ApiError, runDetail, type LedgerPage, type RunDetail } from '../api';
import { PRODUCT } from '../config';
import { h } from '../dom';
import { legend, paretoChart } from '../charts/pareto';
import { COLORS, type Series } from '../charts/series';
import { dateFull, dateTime, int, isNum, num, pct, ratio, seconds, shortSha } from '../format';
import {
  compareSameLoad, correctness, hardwareLabel, isActive, LEVER_STATE_INFO, LEVER_STATES, modelName, pts, std, STANDARD, refEngine, refLabel,
  usersLabel, workloadLabel, type Pt,
} from '../model';
import type { Params } from '../router';
import { banner, button, copyText, emptyState, errorState, loadingBlock, segmented, statusIcon, tag, tip } from '../ui';
import { leverBar, leverCounts, pointsTable } from './parts';
import { navigate } from '../router';
import { prefetchVerdicts, withVerdicts, type GateMark, type VerdictRow } from '../verdicts';
import { erratumNotice } from './notice';
import { countVerdicts } from '../model';

const POLL_MS = 30_000;

export function resultsPage(root: HTMLElement, params: Params): () => void {
  const id = params.id;
  const page = h('div', { class: 'page report-page' });
  root.append(page);
  page.append(loadingBlock('Loading the results'));
  let alive = true;
  let timer = 0;
  let sig = '';
  const load = async () => {
    try {
      const [run, ledger] = await Promise.all([(prefetchVerdicts(id), runDetail(id)).then(withVerdicts), api.ledger(id, { limit: 1 }).catch(() => null)]);
      if (!alive) return;
      const s = JSON.stringify([run.pareto, run.gates, run.levers, (run as any).extras?.published ? 1 : 0, ledger?.total]);
      if (s !== sig) {
        sig = s;
        document.title = `${modelName(run.model)} on ${hardwareLabel(run.hardware)}: results · ${PRODUCT.name}`;
        page.replaceChildren(toolbar(run), results(run, ledger));
      }
      if (isActive(run.status) || run.source === 'app_api') timer = window.setTimeout(load, POLL_MS);
    } catch (e) {
      if (!alive) return;
      const err = e as ApiError;
      if (sig) { timer = window.setTimeout(load, POLL_MS * 2); return; }
      page.replaceChildren(err.status === 404
        ? emptyState({ icon: 'search', title: 'Run not found', body: `No run has the id ${id}.`, actions: button({ label: 'All runs', href: '/runs' }) })
        : errorState({ title: 'The results could not be loaded', detail: err.message, retry: () => location.reload() }));
    }
  };
  load();
  return () => {
    alive = false;
    clearTimeout(timer);
    document.title = PRODUCT.name;
  };
}

function toolbar(run: RunDetail): HTMLElement {
  return h('div', { class: 'report-toolbar no-print' },
    button({ label: 'Back to the run', icon: 'arrowLeft', variant: 'ghost', href: `/runs/${encodeURIComponent(run.id)}` }),
    h('div', { class: 'row' },
      button({ label: 'Copy link', icon: 'link', variant: 'secondary', onClick: () => copyText(location.href, 'Link copied') }),
      button({ label: 'Print or save as PDF', icon: 'printer', variant: 'primary', onClick: () => window.print() })));
}

function section(title: string, ...children: (HTMLElement | HTMLElement[] | null)[]): HTMLElement {
  return h('section', { class: 'rsec' }, h('h2', { class: 'rsec-title' }, title), ...children);
}

const withRun = (list: Pt[]) => list.filter((p) => !!p.runId);  // no point without the run that measured it

interface Sets {
  ref: string;
  oursLatest: Pt[];
  oursAll: Pt[];
  cal: Pt[];
  pubRef: Pt[];
  pubOther: { name: string; pts: Pt[] }[];
}

function sets(run: RunDetail): Sets {
  const ref = refEngine(run);
  const pub = run.extras?.published ?? {};
  return {
    ref,
    oursLatest: withRun(std(run.pareto?.ours?.latest)),
    oursAll: withRun(std(run.pareto?.ours?.history ?? run.pareto?.ours?.latest)),
    cal: withRun(std(run.pareto?.reference?.points)),
    pubRef: withRun(pts(pub[ref]?.points)).sort((a, b) => a.conc - b.conc),
    pubOther: Object.keys(pub).filter((k) => k !== ref).map((k) => ({ name: k, pts: withRun(pts(pub[k]?.points)).sort((a, b) => a.conc - b.conc) })),
  };
}

function chartSeries(s: Sets): Series[] {
  const out: Series[] = [];
  const refName = refLabel(s.ref);
  const latestKeys = new Set(s.oursLatest.map((p) => `${p.conc}|${p.mode}|${p.runId}`));
  const earlier = s.oursAll.filter((p) => !latestKeys.has(`${p.conc}|${p.mode}|${p.runId}`));
  for (const mode of ['official', 'fast']) {
    const m = s.oursLatest.filter((p) => p.mode === mode).sort((a, b) => a.conc - b.conc);
    // joined by a line only when one engine build measured them all: a curve across builds would read as one engine's curve
    if (m.length) out.push({ id: `ours-${mode}`, label: `Our engine, latest (${mode})`, color: COLORS.ours, role: 'ours', marker: mode === 'fast' ? 'dot' : 'ringdot',
      line: m.length > 1 && new Set(m.map((p) => p.commit)).size === 1, points: m, pointLabel: mode, about: `Our engine's latest measurement per load, ${mode} mode` });
  }
  if (earlier.length) out.push({ id: 'ours-earlier', label: 'Our engine, earlier runs', color: COLORS.muted, role: 'first', marker: 'dot', line: false, points: earlier,
    about: 'Earlier measurements of our engine, each with its run' });
  for (const mode of ['fast', 'official']) {
    const c = s.cal.filter((p) => p.mode === mode);
    if (c.length) out.push({ id: `cal-${mode}`, label: `${refName}, our run (${mode})`, color: COLORS.vllm, role: 'calibration', marker: mode === 'fast' ? 'ring' : 'ringdot',
      line: false, points: c, pointLabel: mode, about: `${refName} measured by our harness on the same GPUs, ${mode} mode` });
  }
  if (s.pubRef.length) out.push({ id: 'pub-ref', label: `${refName}, InferenceX published (official)`, color: COLORS.vllm, role: 'published', marker: 'dot', line: true,
    points: s.pubRef, about: 'InferenceX published, official mode, same hardware' });
  for (const o of s.pubOther) if (o.pts.length) out.push({ id: `pub-${o.name}`, label: `${refLabel(o.name)}, InferenceX published (official)`, color: COLORS.sglang,
    role: 'published', marker: 'dot', line: true, points: o.pts, about: 'InferenceX published, official mode, same hardware' });
  return out;
}

function cell(p: Pt | undefined, placeholder: string, mode?: string): HTMLElement {
  if (!p) return h('span', { class: 'faint' }, placeholder);
  const el = h('div', { class: 'res-cell' },
    h('div', { class: 'num' }, mode ? h('span', { class: 'res-mode' }, mode) : null, h('span', { class: 'strong' }, int(p.y)), h('span', { class: 'faint' }, ' / '), num(p.x)),
    p.ttft !== null ? h('div', { class: 'res-sub' }, `TTFT ${seconds(p.ttft)}`) : null);
  if (p.runId) {
    el.tabIndex = 0;
    tip(el, () => h('div', null, h('div', null, p.runId!.startsWith('infx:') ? 'InferenceX result' : 'Measured by run'), h('div', { class: 'mono', style: 'margin-top:2px' }, p.runId!)));
  }
  return el;
}

function loadTable(s: Sets): HTMLElement {
  const refName = refLabel(s.ref);
  const loads = [...new Set([...s.pubRef, ...s.oursLatest, ...s.cal, ...s.pubOther.flatMap((o) => o.pts)].map((p) => p.conc))].sort((a, b) => a - b);
  const at = (list: Pt[], c: number, mode?: string) => list.filter((p) => p.conc === c && (!mode || p.mode === mode)).sort((a, b) => (b.t ?? 0) - (a.t ?? 0))[0];
  const other = s.pubOther[0];
  const th = (t: string) => h('th', null, h('div', null, t), h('div', { class: 'res-unit' }, 'total tok/s/GPU and interactivity'));
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact res-table' },
    h('thead', null, h('tr', null, h('th', null, 'Load'),
      th('Our engine'), th(`${refName}, our runs`),
      th(`${refName}, published (official)`), other ? th(`${refLabel(other.name)}, published (official)`) : null)),
    h('tbody', null, loads.map((c) => {
      const calO = at(s.cal, c, 'official');
      return h('tr', null,
        h('td', { class: 'medium nowrap' }, usersLabel(c)),
        h('td', null, cell(at(s.oursLatest, c, 'official'), 'Not measured yet')),   // one load: the page-level line says whether any standard result exists
        h('td', null, calO ? cell(calO, '', 'official') : h('span', { class: 'faint' }, 'Not measured')),
        h('td', null, cell(at(s.pubRef, c), 'Not published')),
        other ? h('td', null, cell(at(other.pts, c), 'Not published')) : null);
    }))));
}

function results(run: RunDetail, ledger: LedgerPage | null): HTMLElement {
  const refName = refLabel(refEngine(run));
  const s = sets(run);
  const series = chartSeries(s);
  const same = compareSameLoad(s.oursLatest, s.cal);
  const best = same.length ? same.reduce((a, b) => (b.tput > a.tput ? b : a)) : null;
  const latestT = Math.max(0, ...s.oursAll.map((p) => p.t ?? 0));
  // progress at one load and mode: the first and the latest measurement of our engine
  const prog = (() => {
    const key = best ? `${best.conc}|${best.mode}` : null;
    const list = s.oursAll.filter((p) => `${p.conc}|${p.mode}` === key).sort((a, b) => (a.t ?? 0) - (b.t ?? 0));
    return list.length > 1 ? { first: list[0], last: list[list.length - 1], n: list.length } : null;
  })();
  const gates = (run.gates ?? []).filter((g) => g.verdict || g.state === 'running');
  // a re-judgement confirms an earlier merge under a newer rule; it merges nothing new
  const isRejudge = (g: any) => /rejudged$/.test(String(g.request)) || (g.merged ?? []).every((m: string) => /^re-judgement/i.test(m));
  const replacedGates = gates.filter((g: any) => g.mark?.superseded);
  const confirmed = gates.filter((g: any) => g.verdict === 'confirmed' && !g.mark?.superseded);
  const merges = confirmed.filter((g) => !isRejudge(g));
  const rejudged = confirmed.filter((g) => isRejudge(g));
  const rejected = gates.filter((g) => g.verdict === 'rejected');
  const changes = new Set(merges.flatMap((g: any) => (g.merged ?? []) as string[]));
  const vm = correctness(run);
  const counts = leverCounts(run);

  return h('article', { class: 'report results' },
    h('header', { class: 'report-head' },
      h('div', { class: 'report-kicker' }, 'Results'),
      h('h1', { class: 'report-title' }, `${modelName(run.model)} on ${hardwareLabel(run.hardware)}`),
      h('p', { class: 'report-sub' }, `${workloadLabel(run.workload)}: our engine against ${refName} and SGLang on the same GPUs. Every point names the run that measured it; every number comes from the run’s hash-chained ledger.`),
      h('dl', { class: 'report-facts' },
        fact('Model', run.model), fact('Hardware', hardwareLabel(run.hardware)), fact('Workload', workloadLabel(run.workload)),
        fact('Latest measurement', latestT ? dateTime(latestT) : 'None yet'), fact('Points', `${int(s.oursAll.length)} ours, ${int(s.cal.length)} ${refName} runs, ${int(s.pubRef.length + s.pubOther.reduce((a, o) => a + o.pts.length, 0))} published`),
        fact('Ledger', ledger ? (ledger.ok ? `verified, ${int(ledger.streams.reduce((a, x) => a + x.records, 0))} records` : 'check failed') : 'not read'))),

    isActive(run.status) || run.source === 'app_api' ? banner('accent', 'clock', h('strong', null, 'Live. '), 'Points are added as the run measures them; this page refreshes itself every 30 seconds.') : null,

    erratumNotice(run),
    section('Where it stands',
      best ? h('div', { class: 'hero' },
        h('div', { class: 'row base gap-2 wrap' }, h('div', { class: ['hero-figure', best.tput >= 1 ? 'good' : 'behind'] }, ratio(best.tput)),
          h('div', { class: 'hero-text' }, `${refName} throughput at ${usersLabel(best.conc)}`), tag(`${best.mode} mode`)),
        h('div', { class: 'hero-context' }, `${int(best.ours.y)} against ${int(best.ref.y)} total tok/s/GPU; ${num(best.ours.x)} against ${num(best.ref.x)} tok/s/user; TTFT ${seconds(best.ours.ttft)} against ${seconds(best.ref.ttft)}. Same load, same mode, same GPUs.`),
        h('div', { class: 'hero-context mono t-13' }, `Runs: ours ${best.ours.runId}, ${refName} ${best.ref.runId}`))
        : h('p', { class: 'report-p subtle' }, `${s.oursLatest.length ? 'No like-for-like comparison yet' : 'No standard result yet'}: our engine and ${refName} need a standard measurement (${STANDARD}) at the same load.`),
      prog ? h('p', { class: 'report-p' }, h('strong', null, 'Progress at this load. '),
        `${int(prog.first.y)} to ${int(prog.last.y)} total tok/s/GPU and ${num(prog.first.x)} to ${num(prog.last.x)} tok/s/user over ${prog.n} measurements, ${dateTime(prog.first.t)} to ${dateTime(prog.last.t)} (${prog.first.runId} to ${prog.last.runId}).`) : null),

    section('Total tok/s/GPU against interactivity',
      h('p', { class: 'report-p subtle' }, 'Up and to the right is better. Every point is labelled with its mode, and its run is in the tooltip and the table below.'),
      series.length ? chartOrTable(series) : emptyState({ compact: true, icon: 'chart', title: 'No measured points yet' }),
      h('p', { class: 'chart-note' }, `Only standard results: ${STANDARD}, 10 warm-ups per lane. Development runs are listed on the Performance tab.`)),

    section('Load by load', h('p', { class: 'report-p subtle' }, 'Each cell is one measured point: total tok/s/GPU / speed per user, and TTFT. Loads our engine has not been measured at yet say so; they fill in as the run posts them.'), loadTable(s),
      h('p', { class: 'chart-note' }, 'Every figure names the run that measured it: hover it, or open the chart\u2019s table view. InferenceX figures carry their published result id.')),

    section('Fidelity', fidelitySection(run, vm)),

    section('What the loop did',
      h('div', { class: 'grid cols-3 res-stats' },
        stat('Gates judged', int(confirmed.length + rejected.length + replacedGates.length), [`${merges.length} confirmed and merged`, rejudged.length ? `${rejudged.length} re-judged` : '', `${rejected.length} rejected`, replacedGates.length ? `${replacedGates.length} superseded` : ''].filter(Boolean).join(', ')),
        stat('Changes merged', int(changes.size), 'distinct branches and settings merged into main through those gates'),
        stat('Optimizations tracked', int((run.levers ?? []).length), LEVER_STATES.filter((x) => counts[x]).map((x) => `${counts[x]} ${LEVER_STATE_INFO[x].label.toLowerCase()}`).join(', '))),
      (run.levers ?? []).length ? leverBar(counts) : null,
      gates.length ? loopTimeline(run, gates) : null),

    ((run as any).extras?.corrections ?? []).length ? section('Corrections on the record',
      h('p', { class: 'report-p subtle' }, 'Statements in the ledger that were later corrected. The ledger keeps both; the correction wins.'),
      h('ul', { class: 'verdicts' }, ((run as any).extras.corrections as { t: number | null; of: string; summary: string | null }[]).map((c) => h('li', null,
        h('details', { class: 'tl-more' }, h('summary', null, `${c.t ? dateTime(c.t) : ''} · ${c.of === 'verdict' ? 'Gate verdicts' : 'A decision'}`), h('p', { class: 'subtle' }, c.summary ?? '')))))) : null,

    h('footer', { class: 'report-foot' }, `Generated by ${PRODUCT.name} on ${dateFull(Date.now() / 1000)} from run ${run.id}.`));
}

/** The chart, or every point as a table (the chart's twin: each row names its run). */
function chartOrTable(series: Series[]): HTMLElement {
  const view = h('div', { class: 'stack gap-2' });
  const showChart = () => view.replaceChildren(legend(series), paretoChart(series, { height: 420, labelLoads: true }));
  const showTable = () => view.replaceChildren(pointsTable(series));
  showChart();
  return h('div', { class: 'stack gap-2' },
    h('div', { class: 'row end no-print' }, segmented([{ value: 'chart', label: 'Chart' }, { value: 'table', label: 'Table' }], 'chart',
      (v) => (v === 'chart' ? showChart() : showTable()), 'Show as')),
    view);
}

/** A gate's merged changes in plain words: each change's own description where the record gives one, the rest
 *  counted. Branch names and commits are evidence, shown behind the Evidence disclosure. */
function changeList(merged: string[]): HTMLElement {
  const plain: string[] = [];
  let unnamed = 0;
  for (const m of merged) {
    const cfg = m.match(/^config:\s*(.*?)(?:\s*\(.*\))?$/);
    const desc = m.match(/\(([^)]*)\)\s*$/)?.[1];
    if (cfg) plain.push(`Setting: ${cfg[1].replace(/_/g, ' ')}`);
    else if (desc && !/^default decision/i.test(desc)) plain.push(/^[a-z][A-Z]/.test(desc) ? desc : desc.charAt(0).toUpperCase() + desc.slice(1));  // keep "vLLM" as written
    else unnamed++;
  }
  return h('ul', { class: 'tl-changes' }, plain.map((p) => h('li', null, p)),
    unnamed ? h('li', { class: 'subtle' }, plain.length ? `and ${unnamed} more engine change${unnamed === 1 ? '' : 's'}` : `${unnamed} engine change${unnamed === 1 ? '' : 's'}`) : null);
}

const gateName = (tag: string) => tag.replace(/^gate-/, '').replace(/batch(\d)/, 'batch $1').replace(/-/g, ' ').replace(/^\w/, (c) => c.toUpperCase());

/** What the loop did, newest first: each gate's verdict, what it merged, the evidence it was judged on, and a link to
 *  that evidence in the ledger. */
function loopTimeline(run: RunDetail, gates: RunDetail['gates']): HTMLElement {
  const audit = (tag: string) => `/runs/${encodeURIComponent(run.id)}/audit?q=${encodeURIComponent(tag)}`;
  const items = [...(gates ?? [])].sort((a, b) => (b.judged ?? b.requested ?? 0) - (a.judged ?? a.requested ?? 0));
  return h('ol', { class: 'timeline' }, items.map((g: any) => {
    const merged: string[] = g.merged ?? [];
    const rejudge = /rejudged$/.test(String(g.request)) || (merged.length > 0 && merged.every((m) => /^re-judgement/i.test(m)));
    const mark = g.mark as GateMark | undefined;
    const gone = mark?.superseded ?? null;
    const tone = gone ? 'warn' : g.verdict === 'confirmed' ? 'good' : g.verdict === 'rejected' ? 'bad' : 'accent';
    const verdict = gone ? `Superseded, not a pass${merged.length ? ` (it had merged ${merged.length} change${merged.length === 1 ? '' : 's'})` : ''}` : g.verdict === 'confirmed' ? (rejudge ? 'Confirmed again under the final rule' : merged.length ? `Confirmed and merged ${merged.length} change${merged.length === 1 ? '' : 's'}` : 'Confirmed')
      : g.verdict === 'rejected' ? 'Rejected, nothing merged' : 'In progress';
    const ev: string[] = [];
    const acc = g.accuracy;
    if (acc && isNum(acc.acc)) ev.push(`GSM8K ${pct(acc.acc, 2)}${isNum(acc.before) ? ` (before ${pct(acc.before, 2)})` : ''}`);
    const pt = g.point;
    // a before/after belongs to this gate only when the point ran on this gate's own engine (engine=gate/<tag>); any other
    // engine (a side branch, an older main) is named, and no gain is credited to this change
    if (pt && isNum(pt.tput_per_gpu)) {
      const eng = String(pt.commit ?? '').match(/engine=([^\s]+)/)?.[1] ?? null;
      const own = !!eng && eng.replace(/@.*$/, '').replace(/\W/g, '-') === String(g.request);
      ev.push(own ? `AgentX at 16 users: ${int(pt.tput_per_gpu)} total tok/s/GPU${pt.before && isNum(pt.before.tput_per_gpu) ? ` (before ${int(pt.before.tput_per_gpu)})` : ''}`
        : `AgentX at 16 users on engine ${eng ?? String(pt.commit ?? 'not recorded').split(' ')[0]}: ${int(pt.tput_per_gpu)} total tok/s/GPU (not a before/after for this change)`);
    }
    // no pass or fail from this record: verdicts come only from lane A's gate_verdict records (the Fidelity section)
    const why = !rejudge && g.verdict !== 'confirmed' && g.reason && g.reason !== 'In progress.' && !/c_agentx_c16|op_tests:/.test(String(g.reason)) ? String(g.reason) : rejudge ? String(g.note ?? merged[0] ?? '') : '';
    return h('li', { class: ['tl-item', `tone-${tone}`] },
      h('div', { class: 'tl-when num' }, dateTime(g.judged ?? g.requested)),
      h('div', { class: 'tl-mark' }, statusIcon(tone === 'good' ? 'checkCircle' : tone === 'bad' ? 'xCircle' : tone === 'warn' ? 'alert' : 'dotCircle', tone, null)),
      h('div', { class: 'tl-body' },
        h('div', { class: 'row gap-1 wrap base' }, h('span', { class: 'tl-title' }, gateName(String(g.request))), h('span', { class: ['tl-verdict', `${tone}-text`] }, verdict)),
        gone ? h('p', { class: 'tl-why warn-text' }, `${gone.status.charAt(0).toUpperCase()}${gone.status.slice(1)}.`, gone.why ? h('span', { class: 'subtle' }, ` ${gone.why}`) : null) : null,
        (mark?.beside ?? []).map((x) => h('p', { class: 'tl-why warn-text' }, x)),
        merged.length && !rejudge ? changeList(merged) : null,
        why ? h('p', { class: 'tl-why clamp-2', title: why }, why) : null,
        ev.length ? h('div', { class: 'tl-evidence' }, `${ev.join(' · ')}.`) : null,
        h('details', { class: 'tl-more' }, h('summary', null, 'Evidence'),
          h('div', { class: 'stack gap-1' },
            merged.length ? h('div', null, h('div', { class: 'stat-label' }, 'Branches and commits merged'), h('ul', { class: 'tl-chips' }, merged.map((m) => h('li', { class: 'mono' }, m)))) : null,
            g.main_commit ? h('div', { class: 'tl-sub' }, 'Main after the merge: ', h('span', { class: 'mono' }, shortSha(g.main_commit, 8))) : null,
            h('a', { href: audit(String(g.request)), onclick: (e: MouseEvent) => { if (e.metaKey || e.ctrlKey) return; e.preventDefault(); navigate(audit(String(g.request))); } }, 'The gate\u2019s records in the ledger')))));
  }));
}

const CHECK_ICON = { passed: ['checkCircle', 'good'], failed: ['xCircle', 'bad'], override: ['alert', 'warn'], measured: ['circle', 'neutral'], 'not judged': ['circle', 'neutral'] } as const;

/** Fidelity: pass or fail only from lane A's explicit verdict records, check by check. A check the verdict did not judge
 *  says so; a pass that rests on an override says so; a later correction sits with the verdict it corrects. */
export function fidelitySection(run: RunDetail, vm: ReturnType<typeof correctness>): HTMLElement {
  const verdicts: VerdictRow[] = (run as any).extras?.verdicts ?? [];
  const refName = refLabel(refEngine(run));
  const measured = vm.fidelity.filter((f) => isNum(f.ours));
  const ok = (v: VerdictRow) => v.pass && !v.superseded;
  const name = (v: VerdictRow) => (v.superseded ? 'Superseded, not a pass' : v.pass ? `Passed the checks it judged${v.override ? ', with an override' : ''}` : 'Failed');
  return h('div', { class: 'stack gap-3' },
    verdicts.length ? h('p', { class: 'medium' }, `${countVerdicts(verdicts.map((v) => v.word))}.`) : null,
    verdicts.length ? h('ol', { class: 'verdicts' }, verdicts.map((v) => h('li', { class: ['verdict', ok(v) ? 'pass' : 'fail'] },
      statusIcon(v.superseded ? 'alert' : v.pass ? (v.override ? 'alert' : 'checkCircle') : 'xCircle', v.superseded ? 'warn' : v.pass ? (v.override ? 'warn' : 'good') : 'bad', h('span', { class: 'medium' }, `${name(v)}: ${v.short}`)),
      h('div', { class: 'verdict-body' },
        v.superseded ? h('div', { class: 'warn-text medium' }, `${v.superseded.charAt(0).toUpperCase()}${v.superseded.slice(1)}.`) : null,
        v.supersededWhy ? h('div', { class: 'subtle' }, v.supersededWhy) : null,
        h('ul', { class: 'check-list' },
          v.checks.map((c) => { const [ic, tone] = v.superseded && c.state !== 'failed' ? CHECK_ICON['not judged'] : CHECK_ICON[c.state]; return h('li', null, statusIcon(ic, tone, `${c.check}: ${v.superseded && c.state !== 'failed' && c.state !== 'not judged' ? 'old result, superseded' : c.state === 'override' ? 'passed with an override' : c.state}${c.detail ? ` (${c.detail})` : ''}`)); })),
        v.gsm8k && isNum(v.gsm8k.after) ? h('div', null, `GSM8K score ${pct(v.gsm8k.after, 2)}${isNum(v.gsm8k.before) ? `, ${pct(v.gsm8k.before, 2)} before` : ''}${isNum(v.gsm8k.n) ? `, all ${int(v.gsm8k.n)} questions` : ''}.`) : null,
        // who set an override, when a correction on the record says so
        v.corrections.filter((c) => c.by && /override/.test(c.field ?? '')).map((c) => h('div', { class: 'warn-text' }, `${c.field!.charAt(0).toUpperCase()}${c.field!.slice(1)}: by ${c.by}.`)),
        v.word.startsWith('passed') ? v.beside.map((x) => h('div', { class: 'warn-text' }, x)) : null,
        v.notes.length ? h('details', { class: 'tl-more' }, h('summary', null, `Limits and notes (${v.notes.length})`), v.notes.map((n) => h('p', { class: 'subtle', style: 'white-space:pre-line' }, n.text))) : null,
        v.corrections.map((c) => h('details', { class: 'tl-more' }, h('summary', null, `Corrected ${c.t ? dateTime(c.t) : 'later'}`), h('p', { class: 'subtle' }, c.summary ?? ''))),
        // lane A's note is kept as written, one click away: a correction may limit what it claims
        v.decision ? h('details', { class: 'tl-more' }, h('summary', null, v.corrections.length ? 'Original note (read with the correction)' : 'Note from lane A'), h('p', { class: 'subtle' }, v.decision)) : null,
        h('div', { class: 'tl-sub' }, [v.t ? dateTime(v.t) : '', v.commit ? `engine ${v.commit}` : '', v.vllm_tag ? `against ${refName} reference ${v.vllm_tag}` : ''].filter(Boolean).join(' · '))))))
      : h('p', { class: 'report-p subtle' }, 'No fidelity verdict recorded yet. A fidelity run that finished is a measurement, not a pass; the verdict comes from the gate.'),
    measured.length ? h('div', { class: 'stack gap-1' },
      h('div', { class: 'stat-label' }, `Measured against ${refName} (measurements, not verdicts)`),
      h('ul', { class: 'plain-list measured-list' }, measured.map((f) => h('li', null,
        `${f.label}: ours ${f.unit === 'pct' ? pct(f.ours) : num(f.ours ?? 0)}${isNum(f.band) ? `; ${f.bandLabel} ${f.unit === 'pct' ? pct(f.band) : num(f.band)}` : ''}.`)))) : null);
}

function fact(k: string, v: string): HTMLElement {
  return h('div', { class: 'fact' }, h('dt', null, k), h('dd', null, v));
}

function stat(label: string, value: string, sub: string): HTMLElement {
  return h('div', { class: 'stat res-stat' }, h('div', { class: 'stat-label' }, label), h('div', { class: 'stat-value' }, value), h('div', { class: 'stat-sub' }, sub));
}
