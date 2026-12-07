// Pieces shared by the run tabs and the report.
import type { Phase, RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, duration, hours, int, isNum, num, ratio, seconds, usd, stamp } from '../format';
import { icon } from '../icons';
import {
  compareSameInteractivity, compareSameLoad, earlierBuild, notValid, outputOnly, samples, sentence, type Comparison, type Pt, headline, LEVER_STATE_INFO, LEVER_STATES, mergedLevers, modeShort, phaseAbout, phaseCause, phaseLabel, stateOf,
  std, pts, refEngine, refLabel, spendInfo, usersLabel, type LeverState,
} from '../model';
import type { Series } from '../charts/series';
import { meter, simTag, statusIcon, tip } from '../ui';
import { capReached } from '../alerts';

// ---- the result --------------------------------------------------------------------------------------------------------
export function resultHero(run: RunDetail, o: { compact?: boolean } = {}): HTMLElement {
  const hl = headline(run);
  if (hl.kind === 'result') {
    const good = (hl.ratio ?? 0) >= 1, sure = !hl.comparison || (hl.comparison.ours.valid && hl.comparison.ref.valid);
    // When headline uses iso-interactivity (often lower-concurrency c=1), also show the peak same-load ratio & v0 speedup!
    let extraNote: string | null = null;
    if (!o.compact && hl.basis === 'intvty') {
      const oursLatest = std(run.pareto?.ours?.latest);
      const refPts = std(run.pareto?.reference?.points);
      const same = compareSameLoad(oursLatest, refPts);
      const peakSame = same.length ? same.reduce((a, b) => (b.ours.y > a.ours.y ? b : a)) : null;
      const firstPts = std(run.pareto?.ours?.first);
      const firstMatch = peakSame ? firstPts.find((p) => p.conc === peakSame.conc) : null;
      const bits: string[] = [];
      if (peakSame) {
        bits.push(`Same load (${usersLabel(peakSame.conc)}): ${ratio(peakSame.tput)} ${hl.ref} (${int(peakSame.ours.y)} vs ${int(peakSame.ref.y)} tok/s/GPU)`);
      }
      if (peakSame && firstMatch && firstMatch.y > 0 && peakSame.ours.y > firstMatch.y * 1.05) {
        bits.push(`${ratio(peakSame.ours.y / firstMatch.y)} vs first build (${int(firstMatch.y)} → ${int(peakSame.ours.y)})`);
      }
      if (bits.length) extraNote = bits.join(' · ');
    }
    return h('div', { class: 'hero' },
      h('div', { class: 'row base gap-2 wrap' },
        h('div', { class: ['hero-figure', sure ? (good ? 'good' : 'behind') : ''] }, hl.ratioText),
        h('div', { class: 'hero-text' }, hl.text.replace(hl.ratioText, '').trim()),
        hl.sample ? simTag() : null),
      h('div', { class: 'hero-context' }, hl.context),
      extraNote ? h('div', { class: 'hero-context', style: 'color:var(--text);font-weight:500;margin-top:4px' }, extraNote) : null,
      !o.compact && hl.range && hl.count > 1 ? h('div', { class: 'hero-context' },
        `Across ${hl.count} like-for-like comparisons: ${ratio(hl.range[0])} to ${ratio(hl.range[1])}.`) : null);
  }
  if (hl.kind === 'measured') {
    return h('div', { class: 'hero' }, h('div', { class: 'hero-label' }, 'Measured so far'),
      h('div', { class: 'row base gap-2' }, h('div', { class: 'hero-sentence' }, hl.text), hl.sample ? simTag() : null),
      h('div', { class: 'hero-context' }, hl.context));
  }
  if (hl.kind === 'refused') {
    return h('div', { class: 'hero' }, h('div', { class: 'row gap-1' }, statusIcon('alertCircle', 'bad', h('span', { class: 'hero-sentence' }, hl.text))),
      h('div', { class: 'hero-context' }, hl.context));
  }
  return h('div', { class: 'hero' }, h('div', { class: 'hero-sentence subtle' }, hl.text), hl.context ? h('div', { class: 'hero-context' }, hl.context) : null);
}

export function keyFigures(run: RunDetail): HTMLElement | null {
  const all = std(run.pareto?.ours?.latest), every = [...pts(run.pareto?.ours?.latest), ...pts(run.pareto?.ours?.history)];
  const newest = all.filter((p) => !earlierBuild(p, every)), ours = newest.length ? newest : all;  // the newest build's points, or an earlier build's, named
  if (!ours.length) return null;
  const kind = (p: Pt) => `, ${modeShort(p.mode).toLowerCase()} mode${earlierBuild(p, every) ? `, earlier build ${earlierBuild(p, every)!.slice(0, 7)}` : (run.extras as any)?.release && p.commit ? `, engine ${p.commit.slice(0, 7)}` : ''}`;
  const bestY = ours.reduce((a, b) => (b.y > a.y ? b : a));
  const bestX = ours.reduce((a, b) => (b.x > a.x ? b : a));
  const ttfts = ours.filter((p) => p.ttft !== null);
  const bestT = ttfts.length ? ttfts.reduce((a, b) => (b.ttft! < a.ttft! ? b : a)) : null;
  const sim = run.dry_run ? ' (simulated)' : '';
  const loads = [...new Set(ours.map((p) => p.conc))].sort((a, b) => a - b);
  const item = (label: string, value: string, unit: string, sub: string, ref?: string) => h('div', { class: 'stat' },
    h('div', { class: 'stat-label' }, label), h('div', { class: 'stat-value' }, value, h('span', { class: 'unit' }, unit)), h('div', { class: 'stat-sub' }, sub),
    ref ? h('div', { class: 'stat-sub stat-ref' }, ref) : null);
  // the reference's number from the same test at the same load, beside each of ours (never ours alone)
  const refName = refLabel(refEngine(run));
  const refAt = (p: Pt) => std(run.pareto?.reference?.points).filter((r) => r.conc === p.conc && r.mode === p.mode).sort((a, b) => (b.t ?? 0) - (a.t ?? 0))[0] ?? null;
  // a published row with the fixed benchmark's own config is the same test's reference (arc/fixed_benchmark.py published_differs), named as published
  const pub = (r: Pt) => /published by InferenceX/.test(r.settings ?? '');
  const beside = (p: Pt, f: (r: Pt) => string | null) => { const r = refAt(p), v = r ? f(r) : null; return v ? `${refName}${pub(r!) ? ', published by InferenceX' : ''}: ${v} at the same load and test` : `${refName}: none from the same test`; };
  return h('div', { class: 'kpis' },
    item('Best total tok/s/GPU', int(bestY.y), 'total tok/s/GPU', `at ${usersLabel(bestY.conc)}${kind(bestY)}${sim}`, beside(bestY, (r) => int(r.y))),
    item('Best interactivity', num(bestX.x), 'tok/s/user', `p90, at ${usersLabel(bestX.conc)}${kind(bestX)}${sim}`, beside(bestX, (r) => `${num(r.x)} tok/s/user`)),
    bestT ? item('Best TTFT', seconds(bestT.ttft).replace(/ (ms|s)$/, ''), seconds(bestT.ttft).replace(/^[\d.,]+ /, ''), `p90, at ${usersLabel(bestT.conc)}${kind(bestT)}`,
      beside(bestT, (r) => (r.ttft === null ? null : seconds(r.ttft))))
      : item('Best TTFT', '', '', 'Not measured'),
    item('Loads measured', String(loads.length), loads.length === 1 ? 'load' : 'loads', loads.join(', ') + ' concurrent users'));
}

// ---- like-for-like comparison table ---------------------------------------------------------------------------------------
export function comparisonTable(run: RunDetail): HTMLElement | null {
  const ref = refLabel(refEngine(run));
  const ours = std(run.pareto?.ours?.latest);
  const refPts = std(run.pareto?.reference?.points);
  const every = [...pts(run.pareto?.ours?.latest), ...pts(run.pareto?.ours?.history)];
  const extra = std((run.pareto as any)?.candidates).filter((p) => (run.extras as any)?.release && p.commit);
  const rel = (run.extras as any)?.release as { commit: string } | null | undefined;
  const same = [...compareSameLoad(ours, refPts), ...compareSameLoad(extra, refPts)].sort((a, b) => a.conc - b.conc);
  const eq = compareSameInteractivity(ours, refPts);
  // a load the reference measured and ours did not (in the same mode) is a row too: ours "not measured", never left out
  const unmeasured = refPts.filter((r) => !same.some((c) => c.conc === r.conc && c.mode === r.mode))
    .sort((a, b) => a.conc - b.conc || (b.t ?? 0) - (a.t ?? 0)).filter((r, i, l) => i === 0 || l[i - 1].conc !== r.conc || l[i - 1].mode !== r.mode);
  if (!same.length && !eq.length && !unmeasured.length) return null;
  const bad = (c: Comparison) => !c.ours.valid || !c.ref.valid;
  const plain = (v: number | null) => (v === null ? h('span', { class: 'faint' }, 'n/a') : h('span', { class: 'num' }, ratio(v)));
  const r = (v: number | null) => (v === null ? h('span', { class: 'faint' }, 'n/a') : h('span', { class: ['num', v >= 1 ? 'good-text' : 'bad-text'] }, ratio(v)));
  const rInv = (v: number | null) => (v === null ? h('span', { class: 'faint' }, 'n/a')
    : h('span', { class: ['gain', 'nowrap', v <= 1 ? 'good-text' : 'bad-text'] }, v <= 1 ? `${ratio(1 / v)} faster` : `${ratio(v)} slower`));
  const plainInv = (v: number | null) => (v === null ? h('span', { class: 'faint' }, 'n/a') : h('span', { class: 'nowrap' }, v <= 1 ? `${ratio(1 / v)} faster` : `${ratio(v)} slower`));
  const build = (p: Pt) => (rel && p.commit ? `, ${p.commit.slice(0, 7)}${p.commit.startsWith(rel.commit) ? ' (released)' : ', not released'}` : earlierBuild(p, every) ? `, earlier build ${earlierBuild(p, every)!.slice(0, 7)}` : '');
  const rows = same.map((c) => h('tr', null,
    h('td', null, h('div', { class: 'medium' }, usersLabel(c.conc)), h('div', { class: 'cell-sub' }, `${modeShort(c.mode)} mode${c.ours.sample ? ', simulated' : ''}${build(c.ours)}`),
      samples(c.ours, c.ref, ref) && rel ? h('div', { class: 'cell-sub' }, `${samples(c.ours, c.ref, ref)}.`) : null,
      outputOnly(c.ours, c.ref) ? h('div', { class: 'cell-sub' }, `${outputOnly(c.ours, c.ref)}.`) : null,
      bad(c) ? h('div', { class: 'cell-sub warn-text' }, `${sentence(notValid(c.ours, c.ref, ref)!)}.`) : null),
    h('td', { class: 'num' }, int(c.ours.y)), h('td', { class: 'num' }, int(c.ref.y)), h('td', { class: 'num' }, bad(c) ? plain(c.tput) : r(c.tput)),
    h('td', { class: 'num' }, num(c.ours.x)), h('td', { class: 'num' }, num(c.ref.x)), h('td', { class: 'num' }, bad(c) ? plain(c.intvty) : r(c.intvty)),
    h('td', { class: 'num' }, seconds(c.ours.ttft)), h('td', { class: 'num' }, seconds(c.ref.ttft)), h('td', { class: 'num' }, bad(c) ? plainInv(c.ttft) : rInv(c.ttft))));
  const none = () => h('td', { class: 'num' }, h('span', { class: 'faint' }, 'not measured'));
  const na = () => h('td', { class: 'num' }, h('span', { class: 'faint' }, 'n/a'));
  const missing = unmeasured.map((x) => h('tr', null,
    h('td', null, h('div', { class: 'medium' }, usersLabel(x.conc)), h('div', { class: 'cell-sub' }, `${modeShort(x.mode)} mode`)),
    none(), h('td', { class: 'num' }, int(x.y)), na(), none(), h('td', { class: 'num' }, num(x.x)), na(),
    none(), h('td', { class: 'num' }, seconds(x.ttft)), na()));
  const ordered = [...same.map((c, i) => [c.conc, rows[i]] as const), ...unmeasured.map((x, i) => [x.conc, missing[i]] as const)]
    .sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const table = h('table', { class: 'table compare-table' },
    h('thead', null,
      h('tr', { class: 'group-row' }, h('th', null), h('th', { class: 'num', colspan: 3 }, 'Total tok/s/GPU'), h('th', { class: 'num', colspan: 3 }, 'Interactivity, p90 (tok/s/user)'), h('th', { class: 'num', colspan: 3 }, 'TTFT, p90')),
      h('tr', null, h('th', null, 'Load'), h('th', { class: 'num' }, 'Yours'), h('th', { class: 'num' }, ref), h('th', { class: 'num' }, 'Ratio'),
        h('th', { class: 'num' }, 'Yours'), h('th', { class: 'num' }, ref), h('th', { class: 'num' }, 'Ratio'),
        h('th', { class: 'num' }, 'Yours'), h('th', { class: 'num' }, ref), h('th', { class: 'num' }, 'Yours vs.'))),
    h('tbody', null, ordered));
  const eqBlock = eq.length ? h('div', { class: 'eq-block' },
    h('div', { class: 'medium' }, 'At the same interactivity'),
    h('ul', { class: 'plain-list' }, eq.map((e) => h('li', null,
      h('span', { class: 'num strong' }, ratio(e.ratio)), ` ${ref} throughput at ${num(e.x)} tok/s/user: ${int(e.ours.y)} against ${int(e.refY)} total tok/s/GPU. `,
      h('span', { class: 'subtle' }, `${ref} interpolated between its ${e.between[0].conc} and ${e.between[1].conc} user loads.`))))) : null;
  return h('div', null, same.length || unmeasured.length ? h('div', { class: 'table-wrap' }, table) : null, eqBlock);
}

// ---- all points, the chart's table twin -----------------------------------------------------------------------------------
export function pointsTable(series: Series[]): HTMLElement {
  const rows = series.filter((s) => s.role !== 'goal').flatMap((s) => s.points.map((p) => ({ s, p })));
  const withRun = rows.some(({ p }) => p.runId);  // the run that measured each point, when the data names it
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table compact', 'aria-label': 'Every point on the chart' },
    h('thead', null, h('tr', null, h('th', null, 'Series'), h('th', { class: 'num' }, 'Load, users'), h('th', null, 'Mode'),
      h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity (tok/s/user)'), h('th', { class: 'num' }, 'TTFT, p90'), h('th', { class: 'num' }, 'Measured'), withRun ? h('th', null, 'Run') : null)),
    h('tbody', null, rows.map(({ s, p }) => h('tr', null,
      h('td', null, h('span', { class: 'row gap-half' }, h('span', { class: s.marker === 'ring' ? 'legend-ring' : s.marker === 'ringdot' ? 'legend-ring dotted' : 'legend-dot', style: s.marker === 'ring' || s.marker === 'ringdot' ? { borderColor: s.color, color: s.color } : { background: s.color } }), s.label)),
      h('td', { class: 'num' }, int(p.conc)), h('td', null, `${modeShort(p.mode)}${p.sample ? ', simulated' : ''}`),
      h('td', { class: 'num' }, int(p.y)), h('td', { class: 'num' }, num(p.x)), h('td', { class: 'num' }, seconds(p.ttft)),
      h('td', { class: 'num' }, p.t ? dateTime(p.t) : h('span', { class: 'faint' }, 'Published')),
      withRun ? h('td', { class: 'mono t-12 nowrap' }, p.runId ?? '') : null)))));
}

// ---- targets -------------------------------------------------------------------------------------------------------------
export interface TargetVM {
  text: string;
  state: 'met' | 'not_met' | 'not_measured';
  detail: string;
}

export function targets(run: RunDetail): TargetVM[] {
  const refName = refLabel(refEngine(run));
  const ours = std(run.pareto?.ours?.latest);
  const refPts = std(run.pareto?.reference?.points);
  const eq = compareSameInteractivity(ours, refPts);
  const same = compareSameLoad(ours, refPts);
  const list = run.extras?.targets ?? (run.pareto?.goal?.kind === 'pareto' && run.pareto.goal.factor
    ? [{ id: 'T1', kind: 'curve', factor: run.pareto.goal.factor, text: `At least ${num(run.pareto.goal.factor)}× ${refName} total tok/s/GPU at every interactivity level` }] : []);
  const out: TargetVM[] = [];
  for (const t of list) {
    if (t.kind === 'curve') {
      const rs = eq.length ? eq.map((e) => e.ratio) : same.map((c) => c.tput);
      const f = t.factor ?? 2;
      if (!rs.length) out.push({ text: t.text, state: 'not_measured', detail: `No like-for-like ${refName} point yet` });
      else out.push({ text: t.text, state: rs.every((r) => r >= f) ? 'met' : 'not_met',
        detail: `Measured ${rs.map((r) => ratio(r)).join(', ')} ${eq.length ? 'at equal interactivity' : 'at equal load'}` });
    } else if (t.kind === 'x_at_conc') {
      const p = ours.find((o) => o.conc === t.conc);
      if (!p) out.push({ text: t.text, state: 'not_measured', detail: `No point at ${usersLabel(t.conc ?? 1)} yet` });
      else out.push({ text: t.text, state: p.x >= (t.x ?? 0) ? 'met' : 'not_met', detail: `Measured ${num(p.x)} tok/s/user (${modeShort(p.mode).toLowerCase()} mode)` });
    } else if (t.kind === 'no_collapse') {
      const hi = ours.filter((o) => o.conc >= (t.conc ?? 128));
      out.push({ text: t.text, state: hi.length ? 'met' : 'not_measured', detail: hi.length ? `Measured up to ${usersLabel(Math.max(...hi.map((o) => o.conc)))}` : `Highest load measured: ${ours.length ? usersLabel(Math.max(...ours.map((o) => o.conc))) : 'none'}` });
    } else if (t.kind === 'ttft') {
      const rs = same.map((c) => c.ttft).filter(isNum);
      if (!rs.length) out.push({ text: t.text, state: 'not_measured', detail: 'No like-for-like point yet' });
      else out.push({ text: t.text, state: rs.every((r) => r <= 1) ? 'met' : 'not_met', detail: same.map((c) => `${usersLabel(c.conc)}: ${seconds(c.ours.ttft)} against ${seconds(c.ref.ttft)}`).join('; ') });
    }
  }
  const tgt = run.pareto?.goal?.kind === 'target' ? run.pareto.goal.target : null;
  if (tgt && isNum(tgt.p90_intvty)) {
    const p = ours.find((o) => o.conc === (tgt.conc ?? 1));
    const text = `At least ${num(tgt.p90_intvty)} tok/s/user at ${usersLabel(tgt.conc ?? 1)}` + (isNum(tgt.tput_per_gpu) ? `, with ${int(tgt.tput_per_gpu)} total tok/s/GPU` : '');
    out.push(p ? { text, state: p.x >= tgt.p90_intvty && (!isNum(tgt.tput_per_gpu) || p.y >= tgt.tput_per_gpu) ? 'met' : 'not_met', detail: `Measured ${num(p.x)} tok/s/user, ${int(p.y)} total tok/s/GPU` }
      : { text, state: 'not_measured', detail: 'No point at that load yet' });
  }
  return out;
}

export function targetsList(run: RunDetail): HTMLElement | null {
  const ts = targets(run);
  if (!ts.length) return null;
  const info = { met: ['checkCircle', 'good', 'Met'], not_met: ['xCircle', 'bad', 'Not met yet'], not_measured: ['circle', 'neutral', 'Not measured yet'] } as const;
  return h('ul', { class: 'target-list' }, ts.map((t) => h('li', null,
    h('div', { class: 'row between top gap-2' }, h('div', { class: 'medium grow' }, t.text), h('span', { class: 'nowrap' }, statusIcon(info[t.state][0], info[t.state][1], info[t.state][2]))),
    h('div', { class: 'cell-sub' }, t.detail))));
}

// ---- progress --------------------------------------------------------------------------------------------------------------
const PH_ICON: Record<Phase['state'], [string, string]> = {
  done: ['checkCircle', 'good'], running: ['dotCircle', 'accent'], waiting: ['clock', 'warn'], failed: ['xCircle', 'bad'], refused: ['alertCircle', 'bad'], pending: ['circle', 'neutral'],
};

export function phaseStepper(phases: Phase[]): HTMLElement {
  return h('ol', { class: 'stepper', 'aria-label': 'Run phases', style: { gridTemplateColumns: `repeat(${phases.length}, minmax(0, 1fr))` } }, phases.map((p, i) => {
    const [ic, tone] = PH_ICON[p.state] ?? PH_ICON.pending;
    const when = p.state === 'done' ? (p.ended ? stamp(p.ended) : 'Done') : p.state === 'running' ? 'Now' : p.state === 'waiting' ? 'Waiting' : p.state === 'failed' ? 'Failed' : p.state === 'refused' ? 'Refused' : (p.state as string) === 'idle' ? 'No job running' : '';
    const li = h('li', { class: ['step', `st-${p.state}`], 'aria-current': p.state === 'running' || p.state === 'waiting' ? 'step' : undefined },
      h('div', { class: 'step-track' }, h('span', { class: ['step-icon', tone] }, icon(ic)), i < phases.length - 1 ? h('span', { class: 'step-line' }) : null),
      h('div', { class: 'step-label' }, phaseLabel(p.name)),
      h('div', { class: 'step-when' }, when));
    tip(li, () => h('div', null, h('div', { class: 'tt-title' }, phaseLabel(p.name)), h('div', null, phaseAbout(p.name)),
      p.summary ? h('div', { style: 'margin-top:6px;color:var(--pop-text);opacity:.85' }, p.state === 'failed' ? phaseCause(p) : p.summary.length > 220 ? `${p.summary.slice(0, 220)}…` : p.summary) : null,
      p.started && p.ended ? h('div', { style: 'margin-top:6px;color:var(--pop-key)' }, `Took ${duration(p.ended - p.started) || 'under a minute'}`) : null));
    return li;
  }));
}

// ---- budget ----------------------------------------------------------------------------------------------------------------
export function budgetBlock(run: RunDetail): HTMLElement {
  const sp = spendInfo(run);
  const now = Date.now() / 1000;
  const end = !['running', 'waiting', 'queued'].includes(run.status) ? Math.max(...(run.phases ?? []).map((p) => p.ended ?? 0), run.created) : now;
  const elapsed = Math.max(0, end - run.created);
  const tl = isNum(run.timeline_h) ? run.timeline_h * 3600 : null;
  const gpus = run.gpus;
  return h('div', { class: 'stack gap-3' },
    h('div', { class: 'stack' },
      h('div', { class: 'row between base' }, h('span', { class: 'stat-label' }, 'Spend'), sp.simulated ? simTag() : null),
      h('div', { class: 'row base gap-half' }, h('span', { class: 'big-num' }, usd(sp.used)), h('span', { class: 'subtle' }, sp.budget > 0 ? `of ${usd(sp.budget, { cents: false })} budget` : 'no budget of its own')),
      sp.budget > 0 ? meter(sp.frac, sp.simulated ? 'sim' : sp.tone, 'Spend against budget') : null,
      h('div', { class: 'cell-sub' }, sp.simulated ? 'Simulated GPU time at list price. Nothing was spent.'
        : `${usd(sp.billed)} billed${sp.estimated ? `, ${usd(sp.estimated)} estimated for GPU time not billed yet` : ''}`),
      sp.rule && (sp.budget <= 0 || run.spend?.left_out) ? h('div', { class: 'cell-sub spend-covers' }, `Covers: ${sp.rule}.`) : null,
      run.spend?.left_out ? h('div', { class: 'cell-sub' }, `Left out: ${usd(run.spend.left_out.usd)} in ${int(run.spend.left_out.apps)} product-run apps, the largest ${run.spend.left_out.largest.map(([k, v]) => `${k} ${usd(v)}`).join(', ')}. With them, the bill we have is ${usd(run.spend.all_usd ?? 0)}${run.spend.billed_through ? ` through ${stamp(run.spend.billed_through)}` : ''}. The last hours are often not fully billed.${run.spend.has_lane_apps === false ? ' The bill we hold has no lane- apps yet.' : ''}`) : null),
    run.status === 'idle' || (run.extras as any)?.release ? null : h('div', { class: 'stack' },
      h('span', { class: 'stat-label' }, 'Time'),
      h('div', { class: 'row base gap-half' }, h('span', { class: 'big-num' }, duration(elapsed) || '0 min'), h('span', { class: 'subtle' }, tl ? `of ${hours(run.timeline_h)} limit` : 'no time limit')),
      tl ? meter(elapsed / tl, elapsed / tl >= 1 ? 'bad' : elapsed / tl >= 0.8 ? 'warn' : 'accent', 'Time against the limit') : null),
    run.api ? apiBlock(run.api, run.alerts ?? []) : null,
    gpus && gpus.gpu_hours !== null ? h('div', { class: 'row between' }, h('span', { class: 'stat-label' }, 'GPUs'),
      h('span', null, run.dry_run ? 'None used: simulated' : gpus.waiting ? 'Waiting for GPUs to free up' : `${int(gpus.active)} in use now · ${num(gpus.gpu_hours)} GPU-hours so far`)) : null);
}

function apiBlock(a: NonNullable<RunDetail['api']>, alerts: NonNullable<RunDetail['alerts']>): HTMLElement {
  const frac = a.cap_usd > 0 ? a.spent_usd / a.cap_usd : 0;
  // caps, not alerts: a cap can have more than one alert
  const reached = new Set((Array.isArray(alerts) ? alerts : []).filter(capReached).map((x) => x.scope)).size;
  return h('div', { class: 'stack' },
    h('span', { class: 'stat-label' }, 'Agents’ API'),
    h('div', { class: 'row base gap-half' }, h('span', { class: 'big-num' }, usd(a.spent_usd)),
      h('span', { class: 'subtle' }, `of ${usd(a.cap_usd, { cents: a.cap_usd < 10 })} cap${a.cap_derived ? ', from the budget' : ''}`)),
    meter(frac, frac >= 1 || reached ? 'bad' : frac >= 0.8 ? 'warn' : 'accent', 'Agents’ API spend against the cap'),
    h('div', { class: 'cell-sub' }, `Up to ${usd(a.agent_cap_usd, { cents: a.agent_cap_usd < 10 })} per agent`
      + (reached ? ` · ${reached} cap${reached === 1 ? '' : 's'} reached` : '')));
}

// ---- optimization summary --------------------------------------------------------------------------------------------------
export function leverCounts(run: RunDetail): Record<LeverState, number> {
  const c: Record<LeverState, number> = { merged: 0, measured: 0, testing: 0, proposed: 0, parked: 0, rejected: 0 };
  const m = mergedLevers(run);
  for (const l of run.levers ?? []) c[stateOf(l, run, m)]++;
  return c;
}

// lever states: status colours for the two outcomes, the accent for what is active now, ink greys for the rest
export const STATE_COLOR: Record<LeverState, string> = { merged: 'var(--good)', measured: 'var(--text-2)', testing: 'var(--accent)', proposed: 'var(--border-strong)', parked: 'var(--text-4)', rejected: 'var(--bad)' };

export function leverBar(c: Record<LeverState, number>): HTMLElement {
  const total = LEVER_STATES.reduce((a, s) => a + c[s], 0) || 1;
  const bar = h('div', { class: 'segbar', role: 'img', 'aria-label': LEVER_STATES.map((s) => `${LEVER_STATE_INFO[s].label} ${c[s]}`).join(', ') },
    LEVER_STATES.filter((s) => c[s] > 0).map((s) => {
      const seg = h('span', { style: { width: `${(c[s] / total) * 100}%`, background: STATE_COLOR[s] } });
      tip(seg, `${LEVER_STATE_INFO[s].label}: ${c[s]}`);
      return seg;
    }));
  return bar;
}

export function leverLegend(c: Record<LeverState, number>): HTMLElement {
  return h('div', { class: 'legend' }, LEVER_STATES.map((s) => h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: { background: STATE_COLOR[s] } }),
    `${LEVER_STATE_INFO[s].label} `, h('span', { class: 'num strong', style: 'color:var(--text)' }, String(c[s])))));
}
