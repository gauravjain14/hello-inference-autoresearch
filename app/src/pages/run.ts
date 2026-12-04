// Run detail: header, tabs, and the refresh loop. Each tab renders from the same detail record.
import { api, ApiError, runDetail, type RunDetail } from '../api';
import { h } from '../dom';
import { icon as iconEl } from '../icons';
import { ago, dateTime } from '../format';
import { hardwareLabel, isActive, livePhases, mergedCount, modelName, refEngine, refLabel, statusInfo, workloadLabel } from '../model';
import type { Params } from '../router';
import { badge, button, confirmDialog, emptyState, errorState, idChip, link, skel, tabs, tag, toast } from '../ui';
import { overviewTab } from './run-overview';
import { performanceTab } from './run-performance';
import { optimizationsTab } from './run-optimizations';
import { correctnessTab } from './run-correctness';
import { liveTab } from './run-live';
import { auditTab } from './run-audit';
import { planTab } from './run-plan';
import { onSteer, publishSteer, refreshSteer, steerClient, type SteerState } from '../steer';
import { openCommandBar } from './command-bar';
import { prefetchVerdicts, withVerdicts } from '../verdicts';
import { RESUME_OFF_NOTE, resumeOff } from '../flags';
import { control, controlOff } from '../controls';

const TABS = ['overview', 'plan', 'performance', 'optimizations', 'correctness', 'live', 'audit'] as const;
type Tab = (typeof TABS)[number];
const POLL_MS = 15_000;
const memo = new Map<string, RunDetail>();

export function runPage(root: HTMLElement, params: Params): () => void {
  const id = params.id;
  const tab = (TABS as readonly string[]).includes(params.tab ?? 'overview') ? (params.tab ?? 'overview') as Tab : null;
  const page = h('div', { class: 'page run-page' });
  root.append(page);
  if (!tab) {
    page.append(emptyState({ icon: 'search', title: 'Page not found', body: 'This run has no such section.',
      actions: button({ label: 'Back to the run', href: `/runs/${encodeURIComponent(id)}` }) }));
    return () => {};
  }
  const head = h('div');
  const nav = h('div');
  const content = h('div', { class: 'tab-content', role: 'tabpanel' });
  page.append(head, nav, content);

  let alive = true;
  let timer = 0;
  let sig = '';
  let disposeTab: (() => void) | null = null;
  let current: RunDetail | null = null;
  let steerState: SteerState | null = null;
  const unsub = onSteer(id, (st) => { steerState = st; if (current) head.replaceChildren(header(current, () => refresh(true), steerState)); });
  // ⌘K (Ctrl+K) opens the command bar on any tab of a run
  const onKey = (e: KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k' && current && steerState) {
      e.preventDefault();
      const run = current;
      steerClient(run).then((steer) => openCommandBar({ run, steer, state: steerState!, onState: (x) => publishSteer(id, x) }));
    }
  };
  document.addEventListener('keydown', onKey);

  const draw = (d: RunDetail) => {
    d = { ...d, phases: livePhases(d) };
    const first = !current;
    current = d;
    head.replaceChildren(header(d, () => refresh(true), steerState));
    if (first) refreshSteer(d).catch(() => { /* steering is optional: the page works without it */ });
    nav.replaceChildren(tabs(TABS.map((t) => ({ id: t, label: TAB_LABEL[t], href: `/runs/${encodeURIComponent(id)}${t === 'overview' ? '' : `/${t}`}`,
      count: t === 'optimizations' ? (d.levers?.length || null) : null })), tab));
    disposeTab?.();
    content.replaceChildren();
    const r = TAB_RENDER[tab](content, d);
    disposeTab = typeof r === 'function' ? r : null;
  };

  const refresh = async (force = false) => {
    try {
      const d = await (prefetchVerdicts(id), runDetail(id)).then(withVerdicts);
      if (!alive) return;
      memo.set(id, d);
      const s = signature(d);
      if (force || s !== sig) {
        sig = s;
        draw(d);
      }
      content.classList.remove('refreshing');
      if (isActive(d.status) || d.source === 'app_api') timer = window.setTimeout(() => refresh(), POLL_MS);
    } catch (e) {
      if (!alive) return;
      const err = e as ApiError;
      if (memo.has(id) && err.status !== 404) {
        timer = window.setTimeout(() => refresh(), POLL_MS * 2);
        return;
      }
      head.replaceChildren();
      nav.replaceChildren();
      content.replaceChildren(err.status === 404
        ? h('div', { class: 'card' }, emptyState({ icon: 'search', title: 'Run not found', body: `No run has the id ${id}. It may have been started from another checkout.`,
          actions: button({ label: 'All runs', href: '/runs', variant: 'secondary', icon: 'arrowLeft' }) }))
        : h('div', { class: 'card' }, errorState({ title: 'This run could not be loaded', body: 'The run service did not answer. Your run is unaffected; this page only reads its records.',
          detail: err.status ? `${err.status}: ${err.message}` : err.message, retry: () => { content.replaceChildren(loading()); refresh(true); } })));
    }
  };

  const cached = memo.get(id);
  if (cached) {
    sig = signature(cached);
    draw(cached);
    content.classList.add('refreshing');
  } else {
    head.replaceChildren(headerSkeleton());
    content.replaceChildren(loading());
  }
  refresh(!cached);
  return () => {
    alive = false;
    clearTimeout(timer);
    disposeTab?.();
    unsub();
    document.removeEventListener('keydown', onKey);
  };
}

const TAB_LABEL: Record<Tab, string> = {
  overview: 'Overview', plan: 'Plan', performance: 'Performance', optimizations: 'Optimizations', correctness: 'Correctness', live: 'Live', audit: 'Audit',
};

const TAB_RENDER: Record<Tab, (el: HTMLElement, d: RunDetail) => void | (() => void)> = {
  overview: overviewTab, plan: planTab, performance: performanceTab, optimizations: optimizationsTab, correctness: correctnessTab, live: liveTab, audit: auditTab,
};

function signature(d: RunDetail): string {
  const { spend, gpus, ...rest } = d as any;
  return JSON.stringify({ ...rest, spend: spend ? { t: spend.total_usd } : null, gpus: gpus ? { a: gpus.active } : null, extras: undefined, ledger: d.ledger?.ok });
}

/** Pausing a run whose Resume is off cannot be undone from the app: say so first. */
export async function confirmPause(d: RunDetail): Promise<boolean> {
  return !resumeOff(d) || confirmDialog({ title: 'Pause this run?', confirm: 'Pause', body: `${RESUME_OFF_NOTE}. If you pause this run, you cannot resume it from the app for now.` });
}

/** Steering in the header: Pause or Resume, and Redirect (the command bar aimed at the whole run). */
function steerActions(d: RunDetail, st: SteerState): HTMLElement[] {
  const steerable = isActive(d.status) || ['stopped', 'failed', 'over_budget', 'timeline'].includes(d.status);
  if (!steerable) return [];
  const pub = (x: SteerState) => publishSteer(d.id, x);
  const out: HTMLElement[] = [];
  // the header shows the run's real state, so Pause and Resume live here only when steering is live; the preview keeps
  // its pause inside the steering card
  if (isActive(d.status) && st.live) {
    out.push(st.paused
      ? button({ label: 'Resume', icon: 'play', variant: 'secondary', disabled: resumeOff(d), attrs: { 'data-act': 'steer-resume', title: resumeOff(d) ? RESUME_OFF_NOTE : undefined }, onClick: async () => {
        try { pub(await (await steerClient(d)).resume()); toast(st.live ? 'Resume sent' : 'Resumed in the preview; the run was not touched'); } catch (e) { toast(`Not resumed: ${(e as Error).message}`, 'alertCircle'); }
      } })
      : button({ label: 'Pause', icon: 'pauseBars', variant: 'secondary', attrs: { 'data-act': 'steer-pause' }, onClick: async () => {
        if (!(await confirmPause(d))) return;
        try { pub(await (await steerClient(d)).pause()); toast(st.live ? 'Pause sent: agents finish their current step, then wait' : 'Paused in the preview; the run was not touched'); } catch (e) { toast(`Not paused: ${(e as Error).message}`, 'alertCircle'); }
      } }));
  }
  out.push(button({ label: 'Redirect', icon: 'compass', variant: 'secondary', disabled: !!controlOff('redirect', d), attrs: { 'data-act': 'steer-redirect', title: control('redirect', d).off ?? control('redirect', d).note ?? undefined }, onClick: async () => {
    openCommandBar({ run: d, steer: await steerClient(d), state: st, redirect: true, onState: pub });
  } }));
  return out;
}

function header(d: RunDetail, reload: () => void, st: SteerState | null = null): HTMLElement {
  const status = statusInfo(d.status);
  const stState = st;
  const ref = refLabel(refEngine(d));
  const isLauncher = d.source !== 'app_api';
  const actions: HTMLElement[] = [
    (d.pareto?.ours?.history ?? d.pareto?.ours?.latest ?? []).length
      ? button({ label: 'Results', icon: 'chart', href: `/results/${encodeURIComponent(d.id)}`, variant: 'secondary', attrs: { 'data-act': 'results' } }) : null,
    button({ label: 'Report', icon: 'file', href: `/runs/${encodeURIComponent(d.id)}/report`, variant: 'secondary', attrs: { 'data-act': 'report' } }),
  ].filter((x): x is HTMLElement => !!x);
  if (isLauncher && isActive(d.status)) {
    actions.push(button({ label: 'Stop run', icon: 'stop', variant: 'danger', attrs: { 'data-act': 'stop' }, onClick: async () => {
      const ok = await confirmDialog({ title: 'Stop this run?', danger: true, confirm: 'Stop run',
        body: 'The stack stops its own GPU jobs and agents, then writes a report of what it measured and what is left. '.concat(resumeOff(d) ? `${RESUME_OFF_NOTE}.` : 'You can resume later; finished phases are kept.') });
      if (!ok) return;
      try {
        await api.stop(d.id);
        toast('Stop requested. The run stops within about 30 seconds.');
        reload();
      } catch (e) {
        toast(`Could not stop the run: ${(e as Error).message}`, 'alertCircle');
      }
    } }));
  } else if (isLauncher && ['stopped', 'failed', 'over_budget', 'timeline'].includes(d.status)) {
    actions.push(button({ label: 'Resume', icon: 'rotate', variant: 'secondary', disabled: resumeOff(d), attrs: { 'data-act': 'resume', title: resumeOff(d) ? RESUME_OFF_NOTE : undefined }, onClick: async () => {
      const ok = await confirmDialog({ title: 'Resume this run?', confirm: 'Resume', body: 'The stack continues from its last finished phase. Spend counts against the same budget.' });
      if (!ok) return;
      try {
        await api.resume(d.id);
        toast('Resumed');
        reload();
      } catch (e) {
        toast(`Could not resume: ${(e as Error).message}`, 'alertCircle');
      }
    } }));
  }
  if (st) actions.push(...steerActions(d, st));
  const merged = mergedCount(d);
  return h('div', { class: 'run-head' },
    h('div', { class: 'crumbs' }, link('/runs', 'Runs'), h('span', { class: 'faint' }, '/'), h('span', null, modelName(d.model))),
    h('div', { class: 'row between top gap-3' },
      h('div', { class: 'stack', style: 'gap:8px' },
        h('div', { class: 'row gap-2' }, h('h1', { class: 'page-title' }, modelName(d.model)), badge(status.label, status.tone, { dot: true, pulse: status.pulse }),
          stState?.live && stState.paused && isActive(d.status) ? (() => {
            const b = badge('Paused', 'warn', { dot: true });
            const pi = stState.pauseInfo;
            if (pi) b.title = [pi.by ? `Paused by ${pi.by}` : 'Paused', pi.since ? `since ${dateTime(pi.since)}` : '', pi.why ? `: ${pi.why}` : ''].join(' ').trim();
            return b;
          })() : null,
          d.dry_run ? tag('Dry run', 'tag-sim', 'A rehearsal: GPU jobs and agents are simulated. Every number is simulated and nothing is spent.') : null),
        h('div', { class: 'run-meta' },
          metaItem('cpu', hardwareLabel(d.hardware)),
          metaItem('activity', workloadLabel(d.workload)),
          metaItem('target', `Compared with ${ref}`),
          metaItem('clock', `Started ${dateTime(d.created)}`, ago(d.created)),
          (d.levers ?? []).length ? metaItem(merged ? 'checkCircle' : 'circle', merged ? `${merged} change${merged === 1 ? '' : 's'} merged` : 'No changes merged yet') : null,
          h('span', { class: 'meta-item' }, idChip(d.id, { label: 'run id', max: 32 })))),
      h('div', { class: 'stack gap-half head-actions' }, h('div', { class: 'row' }, ...actions),
        actions.some((a) => /resume$/.test(a.dataset.act ?? '')) && resumeOff(d) ? h('div', { class: 'subtle t-12 resume-off' }, `${RESUME_OFF_NOTE}.`) : null)));
}

function metaItem(iconName: string, text: string, sub?: string): HTMLElement {
  return h('span', { class: 'meta-item' }, iconEl(iconName), text, sub ? h('span', { class: 'faint' }, `(${sub})`) : null);
}


function headerSkeleton(): HTMLElement {
  return h('div', { class: 'run-head', 'aria-hidden': 'true' }, skel(120, 12, { marginBottom: '16px' }), skel(320, 28), skel(560, 14, { marginTop: '12px' }), skel('100%', 1, { marginTop: '32px' }));
}

function loading(): HTMLElement {
  return h('div', { class: 'grid main-side', role: 'status', 'aria-label': 'Loading run' },
    h('div', { class: 'card card-body' }, skel(160, 14), skel(240, 48, { marginTop: '16px' }), skel('80%', 14, { marginTop: '16px' }), skel('100%', 120, { marginTop: '24px' })),
    h('div', { class: 'card card-body' }, skel(120, 14), skel('100%', 8, { marginTop: '24px' }), skel('70%', 14, { marginTop: '16px' }), skel('100%', 8, { marginTop: '32px' })));
}
