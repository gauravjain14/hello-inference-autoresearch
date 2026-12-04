// The run report: one clean page a buyer can forward. Prints to PDF from the browser.
import { api, ApiError, runDetail, type LedgerPage, type RunDetail } from '../api';
import { PRODUCT } from '../config';
import { h } from '../dom';
import { legend, paretoChart } from '../charts/pareto';
import { runSeries } from '../charts/series';
import { dateFull, dateTime, int, isNum, micros, num, pct, ratio, sci, shortSha, usd } from '../format';
import {
  cleanLeverTitle, correctness, hardwareLabel, headline, isActive, kernelRows, LEVER_STATE_INFO, leverGain, mergedLevers, modelName, phaseCause, phaseLabel, stateOf,
  refEngine, refLabel, spendInfo, statusInfo, verdictLabel, workloadLabel,
} from '../model';
import { reportMarkdown } from '../report-md';
import type { Params } from '../router';
import { banner, button, copyText, download, emptyState, errorState, loadingBlock, statusIcon } from '../ui';
import { comparisonTable, keyFigures, leverBar, leverCounts, leverLegend, resultHero, targetsList } from './parts';
import { capabilitiesBlock, deploymentBlock } from './run-plan';
import { limitsFromMarkdown, loadExtras, type RunExtras } from '../run-extras';
import { prefetchVerdicts, withVerdicts, type VerdictRow } from '../verdicts';
import { erratumNotice } from './notice';

export function reportPage(root: HTMLElement, params: Params): () => void {
  const id = params.id;
  const page = h('div', { class: 'page report-page' });
  root.append(page);
  page.append(loadingBlock('Preparing the report'));
  let alive = true;
  Promise.all([(prefetchVerdicts(id), runDetail(id)).then(withVerdicts), api.ledger(id, { limit: 1 }).catch(() => null)]).then(async ([run, ledger]) => {
    const [extras, rep] = await Promise.all([loadExtras(run).catch(() => null), run.source === 'app_api' ? Promise.resolve(null) : api.report(id).catch(() => null)]);
    if (!alive) return;
    document.title = `${modelName(run.model)} on ${hardwareLabel(run.hardware)}: report · ${PRODUCT.name}`;
    const limits: string[] = (rep as any)?.limits ?? limitsFromMarkdown(rep?.markdown);
    page.replaceChildren(toolbar(run, ledger), report(run, ledger, extras, limits));
  }).catch((e: ApiError) => {
    if (!alive) return;
    page.replaceChildren(e.status === 404
      ? emptyState({ icon: 'search', title: 'Run not found', body: `No run has the id ${id}.`, actions: button({ label: 'All runs', href: '/runs' }) })
      : errorState({ title: 'The report could not be prepared', detail: e.message, retry: () => location.reload() }));
  });
  return () => {
    alive = false;
    document.title = PRODUCT.name;
  };
}

function toolbar(run: RunDetail, ledger: LedgerPage | null): HTMLElement {
  return h('div', { class: 'report-toolbar no-print' },
    button({ label: 'Back to the run', icon: 'arrowLeft', variant: 'ghost', href: `/runs/${encodeURIComponent(run.id)}` }),
    h('div', { class: 'row' },
      button({ label: 'Copy link', icon: 'link', variant: 'secondary', onClick: () => copyText(location.href, 'Link copied') }),
      button({ label: 'Markdown', icon: 'download', variant: 'secondary', onClick: () => download(`${run.id}-report.md`, reportMarkdown(run, ledger), 'text/markdown') }),
      button({ label: 'Print or save as PDF', icon: 'printer', variant: 'primary', onClick: () => window.print(), attrs: { 'data-act': 'print' } })));
}

function section(title: string, ...children: (HTMLElement | null)[]): HTMLElement {
  return h('section', { class: 'rsec' }, h('h2', { class: 'rsec-title' }, title), ...children);
}

function report(run: RunDetail, ledger: LedgerPage | null, extras: RunExtras | null = null, limits: string[] = []): HTMLElement {
  const ref = refLabel(refEngine(run));
  const hl = headline(run);
  const sp = spendInfo(run);
  const st = statusInfo(run.status);
  const { series, notes } = runSeries(run);
  const counts = leverCounts(run);
  const ml = mergedLevers(run);
  const accepted = (run.levers ?? []).filter((l) => stateOf(l, run, ml) === 'merged');
  const open = (run.levers ?? []).filter((l) => ['measured', 'testing', 'proposed'].includes(stateOf(l, run, ml)));
  const ks = kernelRows(run.kernels ?? []);
  const vm = correctness(run);
  const cmp = comparisonTable(run);
  const kf = keyFigures(run);
  const tl = targetsList(run);
  const end = Math.max(run.created, ...(run.phases ?? []).map((p) => p.ended ?? 0));

  return h('article', { class: 'report' },
    erratumNotice(run),
    h('header', { class: 'report-head' },
      h('div', { class: 'report-kicker' }, 'Inference optimization report'),
      h('h1', { class: 'report-title' }, `${modelName(run.model)} on ${hardwareLabel(run.hardware)}`),
      h('p', { class: 'report-sub' }, `${workloadLabel(run.workload)}, against ${ref} on the same GPUs. Every figure in this report comes from the run’s hash-chained ledger.`),
      h('dl', { class: 'report-facts' },
        fact('Model', run.model), fact('Hardware', hardwareLabel(run.hardware)), fact('Status', st.label),
        fact('Started', dateTime(run.created)), fact('Spend', sp.budget <= 0 ? `${usd(sp.used)} billed` : `${usd(sp.used)} of ${usd(sp.budget, { cents: false })}${sp.simulated ? ', simulated' : ''}`),
        fact('Run', run.id))),
    run.dry_run ? banner('warn', 'info', h('strong', null, 'Dry run. '), 'GPU jobs and agents were simulated to rehearse the whole loop. Every number here is simulated and nothing was spent.') : null,

    section('Result',
      resultHero(run),
      run.stop ? h('p', { class: 'report-p' }, h('strong', null, `${verdictLabel(run.stop.verdict)}. `), stopText(run)) : null,
      kf ? h('div', { class: 'report-kpis' }, kf) : null,
      cmp ? h('div', { class: 'report-table' }, cmp) : null,
      hl.kind !== 'result' && hl.kind !== 'measured' ? h('p', { class: 'report-p subtle' }, 'This run has no measurement of its engine yet. The report fills in as the run measures.') : null),

    extras?.plan ? section('Deployment', deploymentBlock(run, extras, false), extras.capabilities ? h('div', { class: 'stack gap-1' }, h('div', { class: 'strong' }, 'Capabilities'), capabilitiesBlock(extras, false)) : null) : null,

    series.length ? section('Total tok/s/GPU against interactivity',
      h('p', { class: 'report-p subtle' }, 'Up and to the right is better: more tokens per GPU while each user still gets fast tokens.'),
      legend(series), paretoChart(series, { height: 360, interactive: true }),
      ...notes.map((n) => h('p', { class: 'chart-note' }, n))) : null,

    tl ? section('Targets', tl) : null,

    section('Optimizations',
      (run.levers ?? []).length ? h('div', { class: 'stack gap-2' }, leverBar(counts), leverLegend(counts)) : h('p', { class: 'report-p subtle' }, 'No optimizations tracked yet.'),
      accepted.length ? h('table', { class: 'table compact report-tbl' },
        h('thead', null, h('tr', null, h('th', null, 'Merged into the engine'), h('th', null, 'Measured gain'), h('th', null, 'Evidence'))),
        h('tbody', null, accepted.map((l) => {
          const g = leverGain(l, run.gates ?? []);
          return h('tr', null, h('td', { class: 'medium' }, cleanLeverTitle(l.lever)), h('td', { class: 'nowrap' }, g ? g.text : h('span', { class: 'faint' }, 'Not measured separately')),
            h('td', { class: 'subtle t-13' }, String(l.evidence ?? '').slice(0, 160)));
        }))) : null,
      !accepted.length && (run.levers ?? []).length ? h('p', { class: 'report-p' }, h('strong', null, 'No changes merged yet. '), 'Nothing has passed the integration gate so far.') : null,
      open.length ? h('div', { class: 'stack gap-half' }, h('div', { class: 'strong' }, `Still open (${open.length})`),
        h('ul', { class: 'plain-list t-13' }, open.slice(0, 8).map((l) => { const i = LEVER_STATE_INFO[stateOf(l, run, ml)]; return h('li', null, statusIcon(i.icon, i.tone, h('span', null, cleanLeverTitle(l.lever), h('span', { class: 'subtle' }, `, ${i.label.toLowerCase()}`)))); }),
          open.length > 8 ? h('li', { class: 'subtle' }, `and ${open.length - 8} more`) : null)) : null,
      ks.length ? h('div', { class: 'stack gap-half' }, h('div', { class: 'strong' }, 'Kernel rewrites'),
        h('table', { class: 'table compact report-tbl' },
          h('thead', null, h('tr', null, h('th', null, 'Kernel'), h('th', null, 'Status'), h('th', { class: 'num' }, 'Before'), h('th', { class: 'num' }, 'After'), h('th', { class: 'num' }, 'Speedup'), h('th', { class: 'num' }, ks.some((k) => k.floorBasis === 'task-declared') ? 'Floor (task-declared)' : 'Floor'), h('th', null, 'Correctness'))),
          h('tbody', null, ks.map((k) => h('tr', null, h('td', null, h('span', { class: 'mono strong' }, k.id), ' ', k.title), h('td', null, k.status.label),
            h('td', { class: 'num' }, k.before !== null ? micros(k.before) : k.shapes.length ? 'per shape' : ''),
            h('td', { class: 'num' }, k.after !== null ? micros(k.after) : ''),
            h('td', { class: 'num' }, k.speedup !== null ? ratio(k.speedup) : k.speedupRange ? `${ratio(k.speedupRange[0]).replace('×', '')} to ${ratio(k.speedupRange[1])}` : ''),
            h('td', { class: 'num' }, k.floor !== null ? micros(k.floor) : 'not measured'), h('td', null, k.correctness.label)))))) : null),

    section('Correctness',
      h('p', { class: 'report-p' }, `A change is merged only after it passes the gate: its outputs must stay within the fidelity band of ${ref}, its accuracy must hold, and it must be measurably faster.`),
      h('ul', { class: 'plain-list' },
        // a measurement against its floor, not a verdict: no pass or fail icon (verdicts come from the gate's records)
        ...vm.accuracy.map((a) => h('li', null, statusIcon('circle', 'neutral',
          `${a.label}: ${a.evalName} ${isNum(a.ours) ? pct(a.ours) : 'not measured'}${isNum(a.oursErr) ? ` ± ${num(a.oursErr * 100)}` : ''}${isNum(a.ref) ? `, ${ref} ${pct(a.ref)}` : ''}${isNum(a.floor) ? `, must stay above ${pct(a.floor)}` : ''}`))),
        ...vm.fidelity.map((f) => {
          const v = (x: number | null) => (isNum(x) ? (f.unit === 'pct' ? pct(x) : f.unit === 'sci' ? sci(x) : num(x)) : '');
          return h('li', null, statusIcon('circle', 'neutral',
            `${f.label}: ${v(f.ours)}${isNum(f.band) ? ` against ${f.bandLabel} ${v(f.band)}` : ''}`));
        }),
        ...(((run as any).extras?.verdicts ?? []) as VerdictRow[]).map((v) => h('li', null, statusIcon(v.superseded ? 'alert' : v.pass ? (v.override ? 'alert' : 'checkCircle') : 'xCircle', v.superseded ? 'warn' : v.pass ? (v.override ? 'warn' : 'good') : 'bad',
          v.superseded ? `Gate verdict superseded, not a pass: ${v.short}. ${v.superseded.charAt(0).toUpperCase()}${v.superseded.slice(1)}.` :
          `Gate ${v.pass ? `passed the checks it judged${v.override ? ', with an override' : ''}` : 'failed'}: ${v.short}.${v.word.startsWith('passed') ? v.beside.map((x) => ` ${x}`).join('') : ''}${v.notes.length ? ` ${v.notes.length} note${v.notes.length === 1 ? '' : 's'} limit${v.notes.length === 1 ? 's' : ''} it (see Results).` : ''} ${v.checks.map((c) => `${c.check}: ${c.state === 'override' ? 'passed with an override' : c.state}${c.detail ? ` (${c.detail})` : ''}`).join('; ')}`))),
        h('li', null, statusIcon('shield', 'neutral', `${int(vm.counts.total)} change${vm.counts.total === 1 ? '' : 's'} gated: ${vm.counts.passed} confirmed, ${vm.counts.superseded ? `${vm.counts.superseded} superseded, ` : ''}${vm.counts.rejected} rejected, ${vm.counts.parked} with no clear gain${vm.counts.running ? `, ${vm.counts.running} in progress` : ''}.`)))),

    section('Progress',
      h('ol', { class: 'report-phases' }, (run.phases ?? []).map((p) => h('li', { class: `st-${p.state}` },
        h('span', { class: 'rp-name' }, phaseLabel(p.name)), h('span', { class: 'rp-state' }, p.state === 'done' ? `Done${p.ended ? `, ${dateTime(p.ended)}` : ''}` : p.state[0].toUpperCase() + p.state.slice(1)),
        p.summary ? h('div', { class: 'rp-sum' }, p.state === 'failed' ? phaseCause(p) : firstSentence(p.summary)) : null)))),

    extras && (extras.interventions.length || !isActive(run.status)) ? section('Operator interventions',
      extras.interventions.length ? h('ol', { class: 'limits' }, extras.interventions.map((t) => h('li', null, t)))
        : h('p', { class: 'report-p' }, 'None: no operator action after launch.')) : null,

    limits.length || run.status === 'done' ? section('Limits of this run',
      limits.length ? h('ul', { class: 'limits' }, limits.map((l) => h('li', null, l))) : h('p', { class: 'report-p subtle' }, 'The run recorded no limits.'),
      apiLine(run)) : null,

    ledger ? section('Verification',
      h('p', { class: 'report-p' }, statusIcon(ledger.ok ? 'shield' : 'alert', ledger.ok ? 'good' : 'bad', ledger.ok ? 'Hash chain intact' : 'Hash chain broken'),
        ` ${int(ledger.streams.reduce((a, s) => a + s.records, 0))} records in ${ledger.streams.length} streams. Each record carries the hash of the one before it, so the history can only be appended to. Latest hash per stream:`),
      h('table', { class: 'table compact report-tbl' }, h('tbody', null, ledger.streams.map((s) => h('tr', null, h('td', { class: 'mono t-13' }, s.name), h('td', { class: 'num' }, `${s.records} record${s.records === 1 ? '' : 's'}`),
        h('td', { class: 'mono t-12 subtle' }, shortSha(s.head, 32))))))) : null,

    h('footer', { class: 'report-foot' }, `Generated by ${PRODUCT.name} on ${dateFull(Date.now() / 1000)} from run ${run.id}${end > run.created ? `, last recorded ${dateTime(end)}` : ''}.`));
}

function apiLine(run: RunDetail): HTMLElement | null {
  const a = (run as any).api;
  if (!a || a.cap_usd === null || a.cap_usd === undefined) return null;
  return h('p', { class: 'report-p' }, `Agents\u2019 model API spend, metered by the proxy: ${usd(a.spent_usd)} of ${usd(a.cap_usd, { cents: false })}.`);
}

function fact(k: string, v: string): HTMLElement {
  return h('div', { class: 'fact' }, h('dt', null, k), h('dd', null, v));
}

function firstSentence(s: string): string {
  const prose = s.replace(/\s*\w*\s*\{['"][^}]*\}/g, '').replace(/[;,]\s*$/, '').trim();  // drop raw data such as {'testing': 1}
  const m = prose.match(/^(.{20,}?[.;])(\s|$)/);
  return (m ? m[1] : prose).replace(/[;.]$/, '');
}

function stopText(run: RunDetail): string {
  const s = run.stop!;
  if (s.verdict === 'at_floor') return 'Every part of the step measured at its hardware floor, and every optimization was tried and closed.';
  const gaps = Array.isArray(s.open_gaps) ? s.open_gaps.length : s.open_gaps ?? 0;
  return gaps ? `${gaps} gap${gaps === 1 ? '' : 's'} to the hardware floor remained when the run stopped.` : String(s.reason ?? '');
}
