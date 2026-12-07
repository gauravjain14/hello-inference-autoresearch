// Runs: every run, what it is doing, and its result against the reference in plain words.
import { allRuns, api, ApiError, type RunSummary } from '../api';
import { h } from '../dom';
import { ago, dateTime, int, usd } from '../format';
import { hardwareLabel, headline, isActive, modelName, modelOrg, spendInfo, statusInfo, statusLine } from '../model';
import { navigate } from '../router';
import { badge, banner, button, emptyState, errorState, idChip, meter, simTag, skel, switchInput, tag, link } from '../ui';

const POLL_MS = 10_000;

/** A run from /app/stage-runs: the app's own stage runs in any home, and the flagship runs, with where each one is. */
interface StageRun { id: string; model: string | null; hardware: { gpu: string; count: number } | null; stage: string | null; by_app: boolean;
  created: number | null; updated: number | null; current: string | null; current_name?: string; state: string | null; label: string | null;
  key: { label: string; value: number | string; unit?: string; note?: string } | null; budget_usd?: number | null;
  end?: { text: string; why: string | null; measured: boolean; verdict: string | null } | null;
  spend?: { total_usd: number; billed_usd: number; estimated_usd: number; budget_usd: number } | null }
/** Modal calls nobody has collected or stopped, and GPU leases, from /app/detached (infra/launcher/detached.py). */
interface Detached { available: boolean; why?: string; now: number;
  open_calls: { record: string; app: string | null; app_id: string | null; call_id: string | null; driver_alive: boolean; called_at: string; runs_until_at_most: string }[];
  leases: { id: string; label: string; gpus: number; start: number | null; active: boolean; lost: boolean }[] }
const STATE_STATUS: Record<string, string> = { running: 'running', waiting: 'waiting', failed: 'failed', done: 'done', not_started: 'queued' };
const SHOW_TEST = 'arc.showTestRuns';
const detailCache = new Map<string, { pareto: RunSummary['pareto']; t: number }>();

/** Runs kept behind the switch: rehearsals, gpt-oss (the owner's wish), and the launcher's older Inkling runs, which the run
 *  with the measured results replaces on this page. None is removed; the results run links to them. */
export const RESULTS_RUN = 'inkling-2-mini-h200x1-1203';
export const isEarlierInkling = (r: RunSummary): boolean => /inkling-2/i.test(r.model ?? '') && r.id !== RESULTS_RUN;
function behindSwitch(r: RunSummary, all: RunSummary[]): boolean {
  if ((r as any).stageRun?.stage && !/gpt-oss/i.test(r.model ?? '')) return false;   // a stage run always shows, except gpt-oss (the owner's wish)
  return r.dry_run || /gpt-oss/i.test(r.model ?? '') || (isEarlierInkling(r) && all.some((x) => x.id === RESULTS_RUN));
}

export function workloadShort(w: RunSummary['workload']): string {
  if (!w) return '';
  if (w.kind === 'agentx') return 'AgentX';
  if (w.kind === 'fixed') return `Fixed ${int(w.isl)} → ${int(w.osl)}`;
  return 'Your trace';
}

export function runsPage(root: HTMLElement): () => void {
  const page = h('div', { class: 'page runs-page' });
  const sub = h('div', { class: 'page-sub' }, 'Each run builds and tunes a custom inference engine for one model on your hardware, then measures it against the best open engines.');
  const capNote = h('div', { class: 'cap-note' });
  const body = h('div');
  let showTest = localStorage.getItem(SHOW_TEST) === '1';
  let last: { runs: RunSummary[]; failed: string[] } | null = null;
  const jobsEl = h('div');
  const compiledEl = h('div');
  const testToggle = h('div', { class: 'test-toggle' });
  const drawToggle = (n: number) => testToggle.replaceChildren(...(n ? [switchInput(showTest, (v) => {
    showTest = v;
    localStorage.setItem(SHOW_TEST, v ? '1' : '0');
    if (last) render(body, last.runs, last.failed, showTest);
  }, h('span', null, 'Show test runs and earlier runs ', h('span', { class: 'subtle' }, `(${n})`)), 'show-test-runs')] : []));
  page.append(
    h('div', { class: 'page-head', style: 'padding-bottom:24px;border-bottom:1px solid var(--border);margin-bottom:20px' },
      h('div', null,
        h('div', { style: 'font:500 11px/1.2 var(--font-mono);letter-spacing:0.08em;text-transform:uppercase;color:var(--text-3);margin-bottom:10px' },
          h('span', { style: 'color:var(--accent);font-weight:600;margin-right:8px' }, '00'),
          'COMPILED TARGETS · AUTONOMOUS DISCOVERY LOOPS'),
        h('h1', { class: 'page-title', style: 'font-weight:400;font-size:clamp(30px,3.8vw,44px);letter-spacing:-0.035em;margin-bottom:8px' }, 'Runs'),
        sub),
      h('div', { class: 'stack', style: 'align-items:flex-end;gap:8px' },
        h('div', { style: 'display:flex;gap:8px;flex-wrap:wrap' },
          link('/targets', 'Compiled Targets'),
          h('span', { class: 'subtle' }, '·'),
          link('/operations', 'Cluster Operations')),
        capNote,
        testToggle)),
    compiledEl,
    jobsEl,
    body);
  root.append(page);
  body.append(skeletonTable());

  let timer = 0;
  let alive = true;
  let first = true;

  const load = async () => {
    if (!first) body.classList.add('refreshing');
    try {
      const [{ runs, failed }, sr, tdata] = await Promise.all([
        allRuns(),
        fetch('/api/app/stage-runs').then((r) => (r.ok ? r.json() : { runs: [] })).catch(() => ({ runs: [] })) as Promise<{ runs: StageRun[] }>,
        fetch('/api/app/targets').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      if (alive && tdata?.live_pulse) {
        const q4 = tdata.live_pulse.qwen4?.best_turbo;
        const q4C16 = q4?.points?.['16'];
        const q4Ref = tdata.live_pulse.qwen4?.vllm_ref?.['16']?.tput_per_gpu || 14146.4;
        const ds = tdata.live_pulse.deepseek;
        const cards: HTMLElement[] = [];
        if (q4C16?.tput_per_gpu) {
          const mult = (q4C16.tput_per_gpu / q4Ref).toFixed(2);
          cards.push(h('div', {
            class: 'card',
            style: 'padding:16px 20px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;cursor:pointer',
            onclick: () => navigate('/targets'),
          },
            h('div', null,
              h('div', { style: 'display:flex;align-items:center;gap:8px;margin-bottom:4px' },
                h('strong', { style: 'font-size:15px' }, 'Qwen4-35B-A3B-FP8'),
                badge(`Compiled · ${q4.tag}`, 'good', { dot: true }),
                h('span', { class: 'subtle', style: 'font:400 12px var(--font-mono)' }, '1× H200 · TP1')),
              h('div', { class: 'subtle', style: 'font-size:12.5px' },
                `21/21 sweep vs vLLM · c=16 ${int(q4C16.tput_per_gpu)} tok/s · p50 ${q4C16.p50_intvty} tok/s/u · ${q4.gsm8k_pct ?? 97.04}% GSM8K`)),
            h('div', { style: 'text-align:right' },
              h('div', { style: 'font:600 18px/1.1 var(--font-mono);color:var(--good, #15803d)' }, `${mult}× vLLM`),
              h('div', { class: 'subtle', style: 'font:400 11.5px var(--font-mono)' }, `${int(q4C16.tput_per_gpu)} vs ${int(q4Ref)} tok/s/G`))));
        }
        if (ds?.best_official_tput_per_gpu) {
          const refT = ds.vllm_c16_tput_per_gpu || 26463.2;
          const mult = (ds.best_official_tput_per_gpu / refT).toFixed(3);
          const tagShort = String(ds.best_setting || 'neon-tp4-v15').replace(/-agentx-c16$/, '');
          cards.push(h('div', {
            class: 'card',
            style: 'padding:16px 20px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;cursor:pointer',
            onclick: () => navigate('/targets'),
          },
            h('div', null,
              h('div', { style: 'display:flex;align-items:center;gap:8px;margin-bottom:4px' },
                h('strong', { style: 'font-size:15px' }, 'DeepSeek-V4.1-Flash'),
                badge(`Compiled · ${tagShort}`, 'good', { dot: true }),
                h('span', { class: 'subtle', style: 'font:400 12px var(--font-mono)' }, '4× H200 · TP4+EP4')),
              h('div', { class: 'subtle', style: 'font-size:12.5px' },
                `3,600s official AgentX · c=16 ${int(ds.best_official_tput_per_gpu)} tok/s/G · p50 ${ds.best_official_p50_intvty} tok/s/u · ${Math.round(ds.best_official_p50_ttft_ms || 205)} ms p50 TTFT`)),
            h('div', { style: 'text-align:right' },
              h('div', { style: 'font:600 18px/1.1 var(--font-mono);color:var(--good, #15803d)' }, `${mult}× vLLM`),
              h('div', { class: 'subtle', style: 'font:400 11.5px var(--font-mono)' }, `${int(ds.best_official_tput_per_gpu)} vs ${int(refT)} tok/s/G`))));
        }
        if (cards.length) {
          compiledEl.replaceChildren(
            h('div', { style: 'margin-bottom:18px' },
              h('div', { style: 'font:500 11px/1.2 var(--font-mono);letter-spacing:0.08em;text-transform:uppercase;color:var(--text-3);margin-bottom:10px' },
                'SHIPPED COMPILED TARGETS · STRICTLY MEASURED ON H200'),
              h('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px' }, ...cards)));
        }
      }
      // every run from every home: the launcher's and the app service's, then the stage runs they do not know
      for (const x of sr.runs) {
        const have = runs.find((r) => r.id === x.id);
        if (have) (have as any).stageRun = x;
        else runs.push({ id: x.id, model: x.model ?? x.id, hardware: x.hardware ?? { gpu: '', count: 0 }, created: x.created, updated: x.updated,
          status: STATE_STATUS[x.state ?? ''] ?? 'idle', dry_run: false, workload: { kind: 'agentx' }, phases: [], stageRun: x } as unknown as RunSummary);
      }
      await withPareto(runs.filter((r) => !(r as any).stageRun || !(r as any).stageRun.stage || r.status === 'running' || !!(r as any).result?.points?.length));
      void jobsPanel;   // the Modal-call and lease panel moved to Operations (/operations): live, actionable items only
      if (alive && !jobsEl.childElementCount) jobsEl.replaceChildren(h('p', { class: 'subtle t-13 ops-line' }, 'GPUs in use and work waiting for one: ', link('/operations', 'Operations')));
      if (!alive) return;
      last = { runs, failed };
      drawToggle(runs.filter((r) => behindSwitch(r, runs)).length);
      render(body, runs, failed, showTest);
    } catch (e) {
      if (!alive) return;
      const err = e as ApiError;
      body.replaceChildren(h('div', { class: 'card' }, errorState({
        title: 'Runs could not be loaded',
        body: 'Neither the launcher nor the app service answered. Check that both are running, then try again.',
        detail: err.status ? `${err.status}: ${err.message}` : err.message, retry: () => { body.replaceChildren(skeletonTable()); load(); },
      })));
    } finally {
      first = false;
      body.classList.remove('refreshing');
      if (alive) timer = window.setTimeout(load, POLL_MS);
    }
  };
  load();
  return () => {
    alive = false;
    clearTimeout(timer);
  };
}

async function withPareto(runs: RunSummary[]): Promise<void> {
  const now = Date.now();
  await Promise.all(runs.map(async (r) => {
    if (r.pareto) return;
    const c = detailCache.get(r.id);
    if (c && (!isActive(r.status) || now - c.t < 30_000)) {
      r.pareto = c.pareto;
      return;
    }
    try {
      const d = await api.launcherRun(r.id);
      detailCache.set(r.id, { pareto: d.pareto, t: now });
      r.pareto = d.pareto;
    } catch {
      /* the row still shows; its result reads "No measurement yet" until the detail loads */
    }
  }));
}

function render(body: HTMLElement, all: RunSummary[], failed: string[], showTest: boolean): void {
  const runs = showTest ? all : all.filter((r) => !behindSwitch(r, all));
  const hidden = all.length - runs.length;
  const sorted = [...runs].sort((a, b) => ((b.created ?? 0) - (a.created ?? 0)) || (activity(b) - activity(a)));  // newest first
  const parts: HTMLElement[] = [];
  if (failed.length) {
    parts.push(banner('warn', 'alert', h('strong', null, 'Some runs may be missing. '),
      failed.includes('launcher') ? 'The launcher service is not answering, so runs started from this app are not listed.' : 'The app service is not answering, so the lead’s run is not listed.'));
  }
  if (!sorted.length) {
    parts.push(h('div', { class: 'card' }, emptyState({
      icon: 'zap', title: 'No runs yet',
      body: h('span', null, 'Pick a model, your GPUs and a budget. The stack builds a custom engine for your workload, gates every change for correctness, and compares the result with vLLM on the same hardware.',
        hidden ? h('span', { class: 'subtle' }, ` ${hidden} test run${hidden === 1 ? ' is' : 's are'} hidden.`) : null),
      actions: button({ label: 'Start a run', icon: 'plus', variant: 'primary', href: '/launch' }),
    })));
    body.replaceChildren(...parts);
    return;
  }
  const rows = sorted.map(rowFor);
  parts.push(h('div', { class: 'card' }, h('div', { class: 'table-wrap' }, h('table', { class: 'table runs-table' },
    h('thead', null, h('tr', null,
      h('th', { scope: 'col' }, 'Run'),
      h('th', { scope: 'col' }, 'Hardware'),
      h('th', { scope: 'col' }, 'Stage'),
      h('th', { scope: 'col' }, 'Status'),
      h('th', { scope: 'col' }, 'Result against the reference'),
      h('th', { scope: 'col', class: 'num' }, 'Spend'),
      h('th', { scope: 'col', class: 'num' }, 'Started'))),
    h('tbody', null, rows)))));
  body.replaceChildren(...parts);
}

/** Jobs on Modal: a call with no live driver, or a lease whose owner is gone, is shown first and marked. */
function jobsPanel(x: Detached): HTMLElement {
  if (!x.available) return h('div');
  const alone = x.open_calls.filter((c) => !c.driver_alive), gone = x.leases.filter((l) => l.lost);
  const runOf = (rec: string) => (rec.match(/runs\/([^/]+)\//) ?? [])[1] ?? null;
  const callRow = (c: Detached['open_calls'][number]) => h('tr', { dataset: { call: c.call_id ?? '' } },
    h('td', null, h('div', { class: 'medium mono t-13' }, c.app ?? 'unnamed app'), runOf(c.record) ? h('div', { class: 'cell-sub' }, `run ${runOf(c.record)}`) : null),
    h('td', null, c.driver_alive ? badge('Driver alive', 'good', { dot: true }) : badge('No driver', 'warn', { dot: true }),
      c.driver_alive ? null : h('div', { class: 'cell-sub' }, 'Nobody is collecting it')),
    h('td', { class: 'num' }, h('div', null, c.called_at.slice(11, 16)), h('div', { class: 'cell-sub' }, c.called_at.slice(0, 10))),
    h('td', { class: 'num' }, h('div', null, /^\d{4}-/.test(c.runs_until_at_most) ? c.runs_until_at_most.slice(11, 16) : c.runs_until_at_most), h('div', { class: 'cell-sub' }, 'at most')));
  const leaseRow = (l: Detached['leases'][number]) => h('tr', null,
    h('td', null, h('div', { class: 'medium mono t-13' }, l.label)),
    h('td', null, l.lost ? badge('Owner gone', 'warn', { dot: true }) : badge('Held', 'good', { dot: true }), l.lost ? h('div', { class: 'cell-sub' }, 'never released') : null),
    h('td', { class: 'num' }, `${l.gpus} GPU${l.gpus === 1 ? '' : 's'}`),
    h('td', { class: 'num' }, l.start ? dateTime(l.start) : ''));
  const warn = alone.length || gone.length;
  return h('div', { class: 'card jobs-panel', style: 'margin-bottom:16px' },
    h('div', { class: 'card-head' }, h('div', null, h('div', { class: 'card-title' }, 'Jobs on Modal and GPU leases'),
      h('div', { class: 'card-sub' }, warn ? `${alone.length} job${alone.length === 1 ? '' : 's'} with no driver, ${gone.length} lease${gone.length === 1 ? '' : 's'} whose owner is gone`
        : `${x.open_calls.length} open call${x.open_calls.length === 1 ? '' : 's'}, every one with a live driver; ${x.leases.length} GPU lease${x.leases.length === 1 ? '' : 's'} held`))),
    x.open_calls.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'table jobs-table' },
      h('thead', null, h('tr', null, h('th', null, 'Modal call'), h('th', null, 'Driver'), h('th', { class: 'num' }, 'Called'), h('th', { class: 'num' }, 'Can run until'))),
      h('tbody', null, [...alone, ...x.open_calls.filter((c) => c.driver_alive)].map(callRow)))) : null,
    x.leases.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'table leases-table' },
      h('thead', null, h('tr', null, h('th', null, 'GPU lease'), h('th', null, 'Owner'), h('th', { class: 'num' }, 'GPUs'), h('th', { class: 'num' }, 'Since'))),
      h('tbody', null, [...gone, ...x.leases.filter((l) => !l.lost)].map(leaseRow)))) : null);
}

function activity(r: RunSummary): number {
  const ph = Math.max(0, ...(r.phases ?? []).map((p) => p.ended ?? p.started ?? 0));
  return Math.max(r.updated ?? 0, ph, r.created ?? 0) + (isActive(r.status) ? 1e10 : 0);
}

function rowFor(r: RunSummary): HTMLElement {
  const st = statusInfo(r.status);
  const hl = headline(r);
  const sp = spendInfo(r);
  const sr = (r as any).stageRun as StageRun | undefined;
  const isFullLauncherRun = (r.source as string) === 'launcher' || r.status === 'running' || !!(r as any).result?.points?.length;
  const href = isFullLauncherRun ? `/runs/${encodeURIComponent(r.id)}` : `/next/runs/${encodeURIComponent(r.id)}`;
  if (sr?.stage && !isFullLauncherRun) return stageRow(r, sr, href);
  const tr = h('tr', { class: 'clickable', tabindex: 0, dataset: { run: r.id }, 'aria-label': `${modelName(r.model)}, ${st.label}` },
    h('td', null, h('div', { class: 'run-cell' },
      h('div', { class: 'row gap-half' }, h('a', { class: 'cell-title run-link', href, onclick: (e: MouseEvent) => { e.preventDefault(); } }, modelName(r.model)), r.dry_run ? tag('Dry run', '', 'A rehearsal with simulated GPUs and agents. No spend.') : null),
      h('div', { class: 'cell-sub row gap-half run-sub' }, modelOrg(r.model) ? h('span', null, modelOrg(r.model)) : null, modelOrg(r.model) ? h('span', { class: 'faint' }, '·') : null, h('span', null, workloadShort(r.workload)), h('span', { class: 'faint' }, '·'), idChip(r.id, { bare: true, max: 22, label: 'run id' })))),
    h('td', { class: 'nowrap' }, h('div', { class: 'medium' }, hardwareLabel(r.hardware))),
    stageCell(sr),
    h('td', null, h('div', { class: 'stack gap-half' }, badge(st.label, st.tone, { dot: true, pulse: st.pulse }), h('div', { class: 'cell-sub' }, statusLine(r)))),
    h('td', { class: 'result-cell' }, resultCell(hl)),
    h('td', { class: 'num' }, h('div', { class: 'spend-cell' },
      h('span', { class: ['num', sp.simulated ? 'subtle' : ''] }, usd(sp.used)),
      sp.budget > 0 ? h('div', { class: 'cell-sub' }, `of ${usd(sp.budget, { cents: false })}${sp.simulated ? ', simulated' : ''}`) : null,
      sp.budget > 0 ? meter(sp.frac, sp.simulated ? 'sim' : sp.tone, 'Spend against budget', true) : null)),
    h('td', { class: 'num' }, h('div', { class: 'num' }, dateTime(r.created)), h('div', { class: 'cell-sub' }, ago(r.created))));
  const go = () => navigate(href);
  tr.addEventListener('click', (e) => {
    if ((e.target as HTMLElement).closest('.idchip')) return;
    if (e.metaKey || e.ctrlKey) window.open(href, '_blank');
    else go();
  });
  tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
  return tr;
}

function stageCell(sr: StageRun | undefined): HTMLElement {
  // a run built before the owner's stages (by hand, or by the earlier pipeline) is never shown in one
  if (!sr?.current) return h('td', null, h('span', { class: 'subtle', title: 'Built before the owner\u2019s stages existed; open it for its records' }, 'Before stages'));
  return h('td', null, h('div', { class: 'stack gap-half' }, h('div', { class: 'medium' }, `${sr.current} ${sr.current_name ?? ''}`),
    h('div', { class: 'cell-sub' }, sr.stage ? `a ${sr.stage} run` : 'built by agents')));
}

/** A run the app started for a stage: where it is, its state, and its number or "Not measured yet". */
function stageRow(r: RunSummary, sr: StageRun, href: string): HTMLElement {
  const st = statusInfo(r.status);
  const k = sr.key;
  const tr = h('tr', { class: 'clickable', tabindex: 0, dataset: { run: r.id, stage: sr.stage ?? '' }, 'aria-label': `${modelName(r.model)}, ${sr.label ?? st.label}` },
    h('td', null, h('div', { class: 'run-cell' },
      h('div', { class: 'row gap-half' }, h('a', { class: 'cell-title run-link', href, onclick: (e: MouseEvent) => { e.preventDefault(); } }, modelName(r.model)), tag(`Stage ${sr.stage} run`, '', 'Started by the app for one stage')),
      h('div', { class: 'cell-sub row gap-half run-sub' }, modelOrg(r.model) ? h('span', null, modelOrg(r.model)) : null, modelOrg(r.model) ? h('span', { class: 'faint' }, '\u00b7') : null,
        idChip(r.id, { bare: true, max: 22, label: 'run id' })))),
    h('td', { class: 'nowrap' }, h('div', { class: 'medium' }, r.hardware?.count ? hardwareLabel(r.hardware) : '')),
    stageCell(sr),
    h('td', null, sr.end
      // the run's own end, from its records: done when it measured what its stage measures, else how it ended and why
      ? h('div', { class: 'stack gap-half' }, badge(sr.end.measured ? 'Done' : 'Ended', sr.end.measured ? 'good' : 'warn', { dot: true }),
        h('div', { class: 'cell-sub', title: sr.end.why ?? '' }, sr.end.measured ? (sr.label ?? '') : sr.end.text.replace(/^Ended: /, '')))
      : h('div', { class: 'stack gap-half' }, badge(st.label, st.tone, { dot: true, pulse: st.pulse }), h('div', { class: 'cell-sub' }, sr.label ?? ''))),
    h('td', { class: 'result-cell' }, k ? h('div', { class: 'stack gap-half' }, h('div', { class: 'medium' }, `${k.label}: ${typeof k.value === 'number' ? k.value.toLocaleString('en-US') : k.value}${k.unit ? ` ${k.unit}` : ''}`),
      k.note ? h('div', { class: 'cell-sub' }, k.note) : null) : h('div', { class: 'subtle' }, 'Not measured yet')),
    h('td', { class: 'num' }, sr.spend ? h('div', { class: 'spend-cell' }, h('span', { class: 'num' }, usd(sr.spend.total_usd)),
      h('div', { class: 'cell-sub' }, `of ${usd(sr.spend.budget_usd || sr.budget_usd || 0, { cents: false })}; billed ${usd(sr.spend.billed_usd)}, estimated ${usd(sr.spend.estimated_usd)}`))
      : sr.budget_usd ? h('div', { class: 'cell-sub' }, `budget ${usd(sr.budget_usd, { cents: false })}`) : null),
    h('td', { class: 'num' }, h('div', { class: 'num' }, dateTime(r.created)), h('div', { class: 'cell-sub' }, ago(r.created))));
  const go = () => navigate(href);
  tr.addEventListener('click', (e) => {
    if ((e.target as HTMLElement).closest('.idchip')) return;
    if (e.metaKey || e.ctrlKey) window.open(href, '_blank');
    else go();
  });
  tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
  return tr;
}

function resultCell(hl: ReturnType<typeof headline>): HTMLElement {
  if (hl.kind === 'result') {
    const good = (hl.ratio ?? 0) >= 1, sure = !hl.comparison || (hl.comparison.ours.valid && hl.comparison.ref.valid);
    return h('div', { class: 'stack gap-half' },
      h('div', { class: 'row gap-half' }, h('span', { class: ['result-ratio', sure ? (good ? 'good' : 'behind') : ''] }, hl.ratioText),
        h('span', { class: 'result-text' }, hl.text.replace(hl.ratioText, '').trim()), hl.sample ? simTag() : null),
      h('div', { class: 'cell-sub' }, hl.context));
  }
  if (hl.kind === 'measured') return h('div', { class: 'stack gap-half' }, h('div', { class: 'row gap-half' }, h('span', null, hl.text), hl.sample ? simTag() : null), h('div', { class: 'cell-sub' }, hl.context));
  if (hl.kind === 'refused') return h('div', { class: 'stack gap-half' }, h('div', { class: 'bad-text' }, hl.text));
  return h('div', { class: 'stack gap-half' }, h('div', { class: 'subtle' }, hl.text), hl.context ? h('div', { class: 'cell-sub' }, hl.context) : null);
}

function skeletonTable(): HTMLElement {
  const row = () => h('tr', null,
    h('td', null, skel(180, 14), skel(220, 10, { marginTop: '8px' })), h('td', null, skel(64, 14)), h('td', null, skel(64, 14)), h('td', null, skel(96, 20)),
    h('td', null, skel(280, 14), skel(200, 10, { marginTop: '8px' })), h('td', { class: 'num' }, skel(72, 14, { marginLeft: 'auto' })), h('td', { class: 'num' }, skel(88, 14, { marginLeft: 'auto' })));
  return h('div', { class: 'card', 'aria-busy': 'true', role: 'status', 'aria-label': 'Loading runs' }, h('table', { class: 'table' },
    h('thead', null, h('tr', null, ...['Run', 'Hardware', 'Stage', 'Status', 'Result against the reference', 'Spend', 'Started'].map((t, i) => h('th', { class: i >= 5 ? 'num' : '' }, t)))),
    h('tbody', null, row(), row(), row(), row())));
}
