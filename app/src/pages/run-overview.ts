// Overview: the result, where the run is, what it costs, and what it is doing right now.
import { allRuns, api, type LedgerRecord, type Phase, type RunDetail } from '../api';
import { h } from '../dom';
import { icon as iconEl } from '../icons';
import { ago, dateTime, int, stamp } from '../format';
import {
  cleanLeverTitle, currentPhase, eventText, eventTone, headline, isMilestone, noteVerdicts, isActive, leverGain, mergedLevers, phaseAbout, phaseCause, phaseDoing, stateOf,
  phaseLabel, STANDARD, devPoints, std, refEngine, refLabel, refusalShort, minGpus, statusInfo, usersLabel, verdictLabel,
} from '../model';
import { banner, button, card, emptyState, link, loadingBlock, statusIcon, tip, toast } from '../ui';
import { budgetBlock, keyFigures, leverBar, leverCounts, leverLegend, phaseStepper, resultHero } from './parts';
import { capabilitiesBlock, deploymentBlock } from './run-plan';
import { loadExtras, scopeLabel } from '../run-extras';
import { turningCard } from './run-turning';
import { isEarlierInkling } from './runs';
import { oneUserCard } from './one-user';
import { onSteer, publishSteer, refreshSteer, steerClient, type LeversProposal, type Steer, type SteerState } from '../steer';
import { nudgeComposer, previewNote, steerThread, windowNote } from './steer-ui';
import { usd } from '../format';
import { erratumNotice } from './notice';
import { RESUME_OFF_NOTE, resumeOff } from '../flags';
import { control } from '../controls';
import { alertViews, type AlertView } from '../alerts';

export function overviewTab(el: HTMLElement, run: RunDetail): () => void {
  const base = `/runs/${encodeURIComponent(run.id)}`;
  const hl = headline(run);
  const parts: HTMLElement[] = [];

  const note = erratumNotice(run);
  if (note) parts.push(note);
  if (run.dry_run) parts.push(banner('warn', 'info', h('strong', null, 'Dry run. '), 'GPU jobs and agents were simulated to rehearse the whole loop. Every number on this page is simulated and nothing was spent.'));
  if (run.stop && run.status !== 'running' && run.status !== 'stopped') {  // a stopped run has its own card below
    const gaps = Array.isArray(run.stop.open_gaps) ? run.stop.open_gaps.length : run.stop.open_gaps ?? 0;
    parts.push(banner(run.stop.verdict === 'at_floor' ? 'good' : 'accent', run.stop.verdict === 'at_floor' ? 'checkCircle' : 'info',
      h('strong', null, `${verdictLabel(run.stop.verdict)}. `),
      run.stop.verdict === 'at_floor' ? 'Every part of the step measured at its hardware floor, and every optimization was tried and closed.'
        : gaps ? `${gaps} gap${gaps === 1 ? '' : 's'} to the hardware floor remain; the report lists them.` : String(run.stop.reason ?? '')));
  }
  const views = alertViews(run.alerts);
  const curRunCap = (run as any).api?.cap_usd as number | undefined;
  const curAgentCap = (run as any).api?.agent_cap_usd as number | undefined;
  const isHistorical = (v: AlertView): boolean => {
    if (v.kind === 'spend' && v.spend) {
      if (v.spend.scope === 'run:api' && curRunCap && v.spend.cap_usd < curRunCap) return true;
      if (v.spend.scope.startsWith('agent:') && curAgentCap && v.spend.cap_usd < curAgentCap) return true;
      if (!v.loud) return true;
    }
    if (v.kind === 'other' && /not a rejection|outside the reference's A\/B band/i.test(v.text)) return true;
    return false;
  };
  const activeAlerts = views.filter((v) => !isHistorical(v));
  const earlierAlerts = views.filter(isHistorical);
  // Only genuinely active alerts sit above the Result hero; superseded / non-blocking notices sit neatly below the fold.
  for (const v of activeAlerts) parts.push(alertBanner(v, !!run.dry_run));
  if (run.status === 'refused') {
    const ph = run.phases.find((p) => p.state === 'refused');
    const need = minGpus(ph?.summary ?? '');
    parts.push(banner('bad', 'alertCircle', h('strong', null, `${refusalShort(ph?.summary ?? '', run.hardware)}. `), ph?.summary ?? '',
      need && need.count <= 5 ? h('div', { style: 'margin-top:8px' }, button({ label: `Start again on ${need.count}× ${need.gpu}`, size: 'sm', variant: 'secondary',
        href: `/runs/new?model=${encodeURIComponent(run.model)}&gpu=${encodeURIComponent(need.gpu)}&count=${need.count}` })) : null));
  }

  // row A FIRST (above the fold): the live Result hero + Budget card!
  const measured = hl.kind === 'result' || hl.kind === 'measured' || hl.text === 'No standard result yet';
  const failedPhase = run.status === 'failed' ? run.phases.find((p) => p.state === 'failed') ?? null : null;
  const cur = currentPhase(run);
  let lead: HTMLElement;
  if (measured) {
    lead = card({
      title: 'Result', sub: hl.kind === 'result' ? `Against ${refLabel(refEngine(run))} on the same ${run.hardware.count}× ${run.hardware.gpu}, like for like` : undefined,
      actions: button({ label: 'Performance', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `${base}/performance` }),
      body: resultHero(run), cls: 'result-card',
    });
    const kf = keyFigures(run);
    if (kf) lead.append(kf);
  } else if (failedPhase) {
    lead = failureCard(run, failedPhase);
  } else if (run.status === 'stopped') {
    lead = stoppedCard(run);
  } else if (isActive(run.status) && cur) {
    lead = nowCard(run, cur);
  } else {
    lead = card({ title: 'Result', body: resultHero(run), cls: 'result-card' });
  }
  parts.push(h('div', { class: 'grid main-side' }, lead, card({ title: run.budget_usd > 0 ? 'Budget' : 'Spend', body: budgetBlock(run) })));
  if ((run.extras as any)?.release) parts.push(aboutResults(run));
  const one = oneUserCard(run);
  if (one) parts.push(one);
  const turnHost = h('div');
  parts.push(turnHost);
  // a run of saved results has several engines and no decisions, so one line through them would mean nothing
  const stopTurning = (run.extras as any)?.release ? () => {} : turningCard(turnHost, run);

  // progress right under the results & turning points
  const now = measured && isActive(run.status) && cur
    ? h('div', { class: 'now-panel' }, h('div', { class: 'now-label' }, run.status === 'waiting' ? 'Waiting' : 'Now'),
      h('div', { class: 'stack gap-half grow' }, h('div', { class: 'medium' }, run.status === 'waiting' ? `${phaseLabel(cur.name)}: waiting for a GPU to free up` : phaseDoing(cur.name)),
        h('div', { class: 'subtle' }, plainSummary(cur.summary) || phaseAbout(cur.name))))
    : null;
  parts.push(card({ title: 'Progress', sub: run.phases.some((p) => p.derived) ? 'Phases read from the run’s ledger records' : undefined,
    body: h('div', { class: 'stack gap-3' }, phaseStepper(run.phases), now) }));

  // steering controls (below the result & progress so results stay hero-first)
  const steerHost = h('div', { class: 'collapse-empty' });
  const steerable = isActive(run.status) || ['stopped', 'failed', 'over_budget', 'timeline'].includes(run.status);
  if (steerable) parts.push(steerHost);
  let unsubSteer = () => {};
  if (steerable) {
    steerClient(run).then((steer) => {
      unsubSteer = onSteer(run.id, (st) => steerHost.replaceChildren(steerCard(run, st, steer)));
      return refreshSteer(run);
    }).catch(() => steerHost.replaceChildren());
  }

  // the deployment and the capabilities come from the run's extras (detail fields, or its ledger)
  const planHost = h('div', null, loadingBlock('Loading the plan'));
  const intHost = h('div', { class: 'collapse-empty' });
  const capsHost = h('div', null, loadingBlock('Loading capabilities'));
  const deployCard = card({ title: 'Deployment', sub: 'Planned in phase 0 from the model and the hardware', actions: button({ label: 'Plan', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `${base}/plan` }), body: planHost });
  const capsCard = card({ title: 'Capabilities', sub: 'Turned on from the template engine\u2019s registry before any lane starts', actions: button({ label: 'All', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `${base}/plan` }), body: capsHost });

  // activity + optimizations
  const activity = h('div', null, loadingBlock('Loading activity'));
  const c = leverCounts(run);
  const ml = mergedLevers(run);
  const merged = (run.levers ?? []).filter((l) => stateOf(l, run, ml) === 'merged');
  const total = (run.levers ?? []).length;
  const optBody = total
    ? h('div', { class: 'stack gap-2' }, leverBar(c), leverLegend(c),
      merged.length ? h('div', { class: 'stack gap-half', style: 'margin-top:8px' }, h('div', { class: 'stat-label' }, 'Merged into the engine'),
        h('ul', { class: 'mini-list' }, merged.slice(0, 5).map((l) => {
          const g = leverGain(l, run.gates ?? []);
          return h('li', null, statusIcon('checkCircle', 'good', h('span', { class: 'ellipsis' }, cleanLeverTitle(l.lever))), g ? h('span', { class: ['num', 'nowrap', g.tone === 'good' ? 'good-text' : 'subtle'] }, g.text) : null);
        }))) : h('div', { class: 'subtle' }, ['No changes merged yet.', c.measured ? `${c.measured} measured, waiting for the integration gate.` : '', c.testing ? `${c.testing} being tested.` : ''].filter(Boolean).join(' ')))
    : null;
  // one grid for the rest; a card with nothing to show is left out, and an odd last card spans the row
  const pairs = h('div', { class: 'grid cols-2 overview-pairs' },
    deployCard,
    card({ title: 'Recent activity', sub: 'From the run’s ledger', actions: button({ label: 'Audit', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `${base}/audit` }), body: activity, bodyCls: 'flush' }),
    capsCard,
    optBody ? card({ title: 'Optimizations', sub: `${total} tracked, ${c.merged} merged`,
      actions: button({ label: 'All', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `${base}/optimizations` }), body: optBody }) : null);
  parts.push(pairs);

  // Quiet collapsed audit trail banners (operator actions + superseded spend caps / non-blocking fidelity notices)
  parts.push(intHost);
  if (earlierAlerts.length) {
    const nSpend = earlierAlerts.filter((v) => v.kind === 'spend').length;
    const nOther = earlierAlerts.length - nSpend;
    const summaryBits = [
      nSpend ? `${nSpend} superseded spend cap${nSpend === 1 ? '' : 's'} from earlier limits` : '',
      nOther ? `${nOther} non-blocking fidelity notice${nOther === 1 ? '' : 's'}` : '',
    ].filter(Boolean).join(', ');
    parts.push(banner('accent', 'info',
      h('strong', null, `${earlierAlerts.length} earlier ledger notice${earlierAlerts.length === 1 ? '' : 's'}. `),
      `${summaryBits}. Current API budget: ${curRunCap ? `${usd((run as any).api?.spent_usd ?? 0)} of ${usd(curRunCap)} (agent cap ${usd(curAgentCap ?? 0)})` : 'active'}.`,
      h('details', { class: 'err-details' },
        h('summary', null, `Show all ${earlierAlerts.length}`),
        h('div', { class: 'stack gap-1', style: 'margin-top:8px' }, earlierAlerts.map((v) => alertBanner(v, !!run.dry_run))))));
  }

  el.append(h('div', { class: 'stack gap-3' }, ...parts));

  let alive = true;
  loadExtras(run).then((x) => {
    if (!alive) return;
    if (x.plan?.result) planHost.replaceChildren(deploymentBlock(run, x));
    else deployCard.remove();
    if (x.interventions.length) {
      const item = (t: string) => {
        const m = t.match(/^(.*?)\s*\(ledger: (.*)\)\s*$/);
        return h('span', null, m ? m[1] : t, m ? h('span', { class: 'cell-sub', style: 'display:block;margin-top:2px' }, `Ledger: ${m[2]}`) : null);
      };
      // one line, with the full account one click away: steering makes these many, and each is in the ledger
      const n = x.interventions.length;
      intHost.replaceChildren(banner('accent', 'info', h('strong', null, `${n} operator action${n === 1 ? '' : 's'} after launch. `),
        n === 1 ? item(x.interventions[0]) : h('span', null, 'Latest: ', item(x.interventions[n - 1])),
        n > 1 ? h('details', { class: 'err-details' }, h('summary', null, `All ${n}`), h('ol', { class: 'plain-list', style: 'margin-top:4px' }, x.interventions.map((t) => h('li', null, item(t))))) : null));
    } else if (run.status === 'done' && run.phases.some((p) => p.name === 'plan')) {
      intHost.replaceChildren(banner('good', 'checkCircle', h('strong', null, 'No operator action after launch. '), 'The run went from launch to its report on its own.'));
    }
    if (x.capabilities) capsHost.replaceChildren(capabilitiesBlock(x));
    else capsCard.remove();
  }).catch(() => {
    if (!alive) return;
    planHost.replaceChildren(h('div', { class: 'subtle' }, 'The plan could not be read.'));
    capsHost.replaceChildren(h('div', { class: 'subtle' }, 'Capabilities could not be read.'));
  });
  // the overview shows milestones only; every record is in the Audit tab
  api.ledger(run.id, { limit: 200 }).then((p) => {
    if (!alive) return;
    noteVerdicts(p.records as any);
    const recs = p.records.filter((r) => isMilestone(r.kind, r.rec as any)).slice(0, 7);
    activity.replaceChildren(recs.length ? activityList(recs) : emptyState({ compact: true, icon: 'list', title: 'No milestones yet', body: 'Every record so far is in the Audit tab.' }));
  }).catch(() => {
    if (!alive) return;
    activity.replaceChildren(h('div', { class: 'card-body subtle' }, 'Activity could not be loaded. ', link(`${base}/audit`, 'Open the audit log')));
  });
  return () => { alive = false; unsubSteer(); stopTurning(); };
}

/** Steer this run: a free-text nudge to the whole run, what is up next in the queue (approve or veto in place), and
 *  your steering so far. */
function steerCard(run: RunDetail, st: SteerState, steer: Steer): HTMLElement {
  const base = `/runs/${encodeURIComponent(run.id)}`;
  const pub = (x: SteerState) => publishSteer(run.id, x);
  const q = [...st.proposals].reverse().find((p): p is LeversProposal => p.type === 'levers');
  // a run the launcher does not own has no queue: its list of ideas is a note, and nothing in it waits to start
  const queue = run.source === 'app_api' ? [] : (q?.items ?? []).filter((i) => !i.vetoed);
  const plan = st.proposals.find((p) => p.type === 'plan');
  const veto = (id: string) => [...(q?.items ?? []).filter((i) => i.vetoed).map((i) => i.id), id];
  const act = async (f: () => Promise<SteerState>, done: string) => { try { pub(await f()); toast(st.live ? done : `${done} (preview, not sent)`); } catch (e) { toast(`Not done: ${(e as Error).message}`, 'alertCircle'); } };
  const failed = run.status === 'failed' || run.status === 'stopped';
  const noResume = resumeOff(run);
  const next = h('div', { class: 'stack gap-1' },
    h('div', { class: 'row between base' }, h('div', { class: 'stat-label' }, queue.length ? 'Up next in the queue' : run.source === 'app_api' ? 'Up next' : plan ? 'The plan' : 'Proposals'),
      queue.length ? link(`${base}/optimizations#queue`, `All ${queue.length}`) : plan ? link(`${base}/plan#change-plan`, 'Change it') : null),
    queue.length && q ? h('ol', { class: 'next-list' }, queue.slice(0, 3).map((p, i) => h('li', null,
      h('span', { class: 'queue-rank num' }, String(i + 1)),
      h('span', { class: 'grow ellipsis', title: p.title }, p.title),
      p.testing ? h('span', { class: 'accent-text t-12 nowrap' }, 'Testing now') : null,
      button({ icon: 'x', variant: 'ghost', size: 'sm', ariaLabel: `Veto ${p.title}`, onClick: () => act(() => steer.vetoLevers(q.id, veto(p.id)), `Vetoed: ${p.title}`) }))))
      : run.source !== 'app_api' && plan && plan.type === 'plan' ? h('div', { class: 'stack gap-1' }, h('p', { class: 't-13' }, plan.title, plan.status === 'edited' ? h('span', { class: 'subtle' }, ' (changed by you)') : null),
        plan.status === 'proposed' && plan.until ? h('div', { class: 'row gap-1 wrap base' }, windowNote(plan.until),
          button({ label: 'Accept', icon: 'check', variant: 'secondary', size: 'sm', onClick: () => act(() => steer.approve(plan.id), 'Plan accepted') }),
          button({ label: 'Change', variant: 'ghost', size: 'sm', iconRight: 'arrowRight', href: `${base}/plan#change-plan` })) : null)
        : h('p', { class: 'subtle t-13' }, run.source === 'app_api' ? `Nothing is waiting. The list of ideas was last changed ${run.ideas_updated ? dateTime(run.ideas_updated) : 'at a time not on record'}.` : 'No open proposals.'));
  const previewPause = !st.live && isActive(run.status)
    ? button({ label: st.paused ? 'Resume (preview)' : 'Pause (preview)', icon: st.paused ? 'play' : 'pauseBars', variant: 'secondary', size: 'sm', attrs: { 'data-act': st.paused ? 'steer-resume' : 'steer-pause' },
      onClick: () => act(() => (st.paused ? steer.resume() : steer.pause()), st.paused ? 'Resumed' : 'Paused') })
    : null;
  return card({
    title: failed && !noResume ? 'Steer before you resume' : 'Steer this run',
    actions: previewPause,
    sub: failed && noResume ? `${RESUME_OFF_NOTE}.` : failed ? 'Tell the agent what to do differently; it reads this when the run resumes.' : 'Nudge it in a direction, or change what it does next. ⌘K opens this from any tab.',
    cls: 'steer-card',
    body: h('div', { class: 'stack gap-2' }, previewNote(st),
      !st.live && st.paused && isActive(run.status) ? h('div', { class: 'row gap-1 t-13 warn-text' }, iconEl('pauseBars'), 'Paused in the preview. The run itself is still running.') : null,
      h('div', { class: 'grid main-side', style: 'gap:24px' },
        h('div', { class: 'stack gap-2' },
          nudgeComposer({ steer, target: null, onState: pub, live: st.live, placeholder: failed ? 'For example: “use SGLang as the reference for this model”' : 'For example: “try a host KV tier before CP”',
            suggestions: failed ? ['Retry with the newest reference image', 'Skip the reference and measure ours only'] : ['Focus on decode at 16 users', 'Try a host KV tier before CP', 'Hold merges until GSM8K reruns'] }),
          h('p', { class: 'subtle t-13' }, `Redirect. ${control('redirect', run).off ?? control('redirect', run).note}`),
          steerThread(st, 'all', 4)),
        next)),
  });
}

/** A failed run, in place of an empty result: what failed, why in one plain sentence, and what to do next. */
function failureCard(run: RunDetail, f: Phase): HTMLElement {
  const done = run.phases.filter((p) => p.state === 'done').map((p) => phaseLabel(p.name).toLowerCase());
  const raw = f.cause && f.summary && f.cause !== f.summary ? `${f.cause}\n\n${f.summary}` : (f.summary ?? f.cause ?? '');
  const cause = phaseCause(f);
  const engineGap = /reference engine/i.test(cause) && /support/i.test(cause);
  return card({
    title: h('span', { class: 'row gap-1' }, statusIcon('xCircle', 'bad', `Failed at ${phaseLabel(f.name).toLowerCase()}`)),
    sub: f.ended ? `${dateTime(f.ended)}, ${ago(f.ended)}` : undefined,
    cls: 'failure-card',
    body: h('div', { class: 'stack gap-3' },
      h('p', { class: 'failure-cause' }, cause),
      h('div', { class: 'stack gap-1' },
        h('div', { class: 'stat-label' }, 'Next step'),
        h('p', { class: 'report-p' }, resumeOff(run) ? `${RESUME_OFF_NOTE}. Fix the cause, then start a new run.` : engineGap
          ? `The run compares against the reference engine, so it cannot go on until that engine supports this model. Once it does, resume: the run restarts at ${phaseLabel(f.name).toLowerCase()} and skips the phases already finished.`
          : `Fix the cause, then resume: the run restarts at ${phaseLabel(f.name).toLowerCase()} and skips the phases already finished${done.length ? ` (${done.join(', ')})` : ''}.`),
        h('div', { class: 'row gap-1 wrap', style: 'margin-top:4px' },
          button({ label: 'Start a new run', icon: 'plus', variant: 'secondary', size: 'sm', href: `/runs/new?model=${encodeURIComponent(run.model)}` }),
          button({ label: 'Audit log', variant: 'ghost', size: 'sm', iconRight: 'arrowRight', href: `/runs/${encodeURIComponent(run.id)}/audit` }))),
      h('p', { class: 'subtle t-13' }, 'Nothing after this phase ran: no measurements, optimizations or gates.'),
      raw ? h('details', { class: 'err-details' }, h('summary', null, 'Error details'), h('pre', { class: 'code' }, raw)) : null),
  });
}

/** A stopped run: where it stopped and why, in the words of its ledger (who stopped it, the reason recorded). */
function stoppedCard(run: RunDetail): HTMLElement {
  // only what the record says: the phase it was in, else the first one that never ran
  const during = run.phases.find((p) => ['stopped', 'running', 'waiting'].includes(p.state) && p.name !== 'report');
  const before = run.phases.find((p) => p.state === 'pending' && p.name !== 'report');
  const host = h('div', { class: 'stack gap-1' }, h('p', { class: 'subtle' }, 'Reading the reason from the ledger.'));
  Promise.all([api.ledger(run.id, { stream: 'control', limit: 100 }), api.ledger(run.id, { stream: 'decisions', limit: 100 })]).then(([c, d]) => {
    const recs = [...c.records, ...d.records].filter((r) => /^(stop_requested|run_stopped|operator_intervention|stop)$/.test(String(r.kind)) || (r.stream === 'decisions' && /\bstop|withdraw/i.test(String((r.rec as any).summary ?? ''))))
      .sort((a, b) => Number(b.kind === 'operator_intervention') - Number(a.kind === 'operator_intervention') || (b.t ?? 0) - (a.t ?? 0));
    const line = (r: LedgerRecord) => { const x = r.rec as any; const by = x.by ?? x.owner; const why = x.why || x.reason || x.summary; return why ? `${by ? `${by}: ` : ''}${why}` : null; };
    const lines = [...new Set(recs.map(line).filter((x): x is string => !!x))];
    host.replaceChildren(...(lines.length ? lines.slice(0, 5).map((t, i) => h('p', { class: i ? 'subtle' : 'failure-cause' }, t)) : [h('p', { class: 'failure-cause' }, run.stop?.reason ? String(run.stop.reason) : 'No reason is recorded.')]));
  }).catch(() => host.replaceChildren(h('p', { class: 'failure-cause' }, run.stop?.reason ? String(run.stop.reason) : 'The ledger could not be read.')));
  return card({ title: h('span', { class: 'row gap-1' }, statusIcon('stop', 'neutral', `Stopped${during ? ` during ${phaseLabel(during.name).toLowerCase()}` : before ? ` before ${phaseLabel(before.name).toLowerCase()}` : ''}`)), cls: 'failure-card-neutral',
    body: h('div', { class: 'stack gap-3' }, h('div', { class: 'stack gap-1' }, h('div', { class: 'stat-label' }, 'Recorded reason'), host),
      h('p', { class: 'subtle t-13' }, resumeOff(run) ? `${RESUME_OFF_NOTE}.` : 'You can resume this run; finished phases are kept.'),
      button({ label: 'Audit log', variant: 'ghost', size: 'sm', iconRight: 'arrowRight', href: `/runs/${encodeURIComponent(run.id)}/audit` })) });
}

/** An active run with nothing measured yet: what it is doing, instead of an empty result. */
function nowCard(run: RunDetail, cur: Phase): HTMLElement {
  const i = run.phases.findIndex((p) => p.name === cur.name);
  const firstMeasure = run.phases.find((p) => p.name === 'calibration' || p.name === 'engine');
  return card({
    title: run.status === 'waiting' ? 'Waiting' : 'Now', sub: `Phase ${i + 1} of ${run.phases.length}`, cls: 'now-card',
    body: h('div', { class: 'stack gap-2' },
      h('div', { class: 'now-title' }, run.status === 'waiting' ? `${phaseLabel(cur.name)}: waiting for a GPU to free up` : phaseDoing(cur.name)),
      h('p', { class: 'subtle' }, plainSummary(cur.summary) || phaseAbout(cur.name)),
      firstMeasure && firstMeasure.state === 'pending' ? h('p', { class: 'subtle t-13' }, `The first measurement comes at ${phaseLabel(firstMeasure.name).toLowerCase()}.`) : null),
  });
}

/** What the results on this page are, and what they do not show: all from the run's records. */
function aboutResults(run: RunDetail): HTMLElement {
  const x = run.extras as any, rel = x.release as { commit: string; version: string; t: number | null; reason: string };
  const all = [...std(run.pareto?.ours?.history), ...std(run.pareto?.reference?.points)], dev = devPoints(run);  // standard results only
  const earlier = h('div', { class: 'stack gap-half' });
  allRuns().then(({ runs }) => earlier.replaceChildren(...runs.filter(isEarlierInkling).map((r) => h('div', null, link(`/runs/${encodeURIComponent(r.id)}`, `${statusInfo(r.status).label}, ${dateTime(r.created)}`), h('span', { class: 'subtle' }, ` ${r.id}`))))).catch(() => earlier.replaceChildren('The earlier runs could not be read.'));
  const item = (k: string, ...v: (string | HTMLElement | null)[]) => [h('dt', null, k), h('dd', null, ...v)];
  return card({ title: 'About these results', sub: 'Read from the result files. Each number names its file in the Audit tab.', body: h('dl', { class: 'kv about-results' },
    ...item('Released engine', `${rel.commit}, ${rel.version}${rel.t ? `, ${dateTime(rel.t)}` : ''}. ${rel.reason.charAt(0).toUpperCase()}${rel.reason.slice(1)}.`,
      (rel as any).source?.file ? h('div', { class: 'subtle t-13' }, `From ${(rel as any).source.file}`) : null,
      ...(((rel as any).superseded ?? []) as { what: string; why: string }[]).map((x) => h('div', { class: 'subtle t-13' }, `Superseded: ${x.what}${x.why ? `: ${x.why}` : ''}.`)),
      (rel as any).live ? h('div', { class: 't-13' }, `What the live system last promoted, by its own records: ${(rel as any).live.commit}, as ${(rel as any).live.version}${(rel as any).live.t ? `, ${dateTime((rel as any).live.t)}` : ''}.`) : null),
    ...(x.engine_notes ?? []).flatMap((n: any) => item(String(n.commit).slice(0, 7), String(n.note))),
    ...item('Standard result', all.length ? `${int(all.length)} measured with ${STANDARD}.` : `None yet. Standard means ${STANDARD}. ${int(dev.ours.length + dev.ref.length)} development runs with other settings are listed on the Performance tab.`),
    ...((x.crashed ?? []).length ? item('Crashed starts', h('div', { class: 'stack gap-half' }, (x.crashed as any[]).map((c) => h('div', null, `${usersLabel(c.conc)}, ${dateTime(c.t)}: ${c.reason}`)))) : []),
    ...item('Earlier Inkling runs', earlier)) });
}

/** A phase summary fit to show: one line, without the scheduler's internals. */
function plainSummary(s: string | null | undefined): string {
  const t = String(s ?? '').split('\n')[0].trim();
  if (!t || /lease|want is posted|\{|\}|Error|Traceback/.test(t)) return '';
  return t.length > 200 ? `${t.slice(0, 197)}...` : t;
}

/** One alert, with what was recorded about it later. A resolved one is quiet, but it stays. */
function alertBanner(v: AlertView, dry: boolean): HTMLElement {
  const tone = !v.loud ? 'accent' : v.kind === 'spend' ? 'warn' : 'bad';
  const s = v.spend;
  const el = banner(tone, v.loud ? 'alertCircle' : 'info', h('strong', null, `${v.title.replace(/\.$/, '')}. `),
    s ? `${scopeLabel(s.scope)}: ${usd(s.spent_usd)} of ${usd(s.cap_usd)} (${Math.round((s.spent_usd / s.cap_usd) * 100)}%)${s.level === 'reached' ? (s.spent_usd < s.cap_usd ? ' — next in-flight request reservation exceeded this cap.' : '. Further spend in this scope is refused.') : '.'}${dry ? ' Simulated.' : ''}` : v.text,
    v.facts.length ? h('div', { class: 'alert-facts t-13' }, v.facts.map(([k, x]) => h('div', null, h('span', { class: 'subtle' }, `${k}: `), x))) : null,
    v.resolutions.map((r) => h('div', { class: ['alert-resolution', 't-13', r.trusted ? 'is-trusted' : 'is-claim'] },
      h('div', null, h('strong', null, r.how), r.t !== null ? ` at ${dateTime(r.t)}.` : '.', r.trusted && r.alsoConfirmed ? ' It was also confirmed from this computer.' : ''),
      h('div', { class: 'subtle' }, `Command: ${r.command}`), h('div', { class: 'subtle' }, `Parent process: ${r.parent}`))),
    v.note ? h('div', { class: 'alert-note t-13' }, v.note) : null);
  el.classList.add('run-alert');
  el.dataset.alertId = v.id;
  return el;
}

export function activityList(recs: LedgerRecord[]): HTMLElement {
  return h('ul', { class: 'activity' }, recs.map((r) => {
    const tone = eventTone(r.kind, r.rec as any);
    const when = h('span', { class: 'activity-time num' }, stamp(r.t));
    tip(when, ago(r.t));
    return h('li', null,
      h('span', { class: ['activity-dot', `tone-${tone}`] }),
      h('span', { class: ['activity-text grow', r.kind === 'gate_verdict' ? '' : 'ellipsis'] }, eventText(r.kind, r.rec as any)),
      when);
  }));
}

export { cleanLeverTitle };
