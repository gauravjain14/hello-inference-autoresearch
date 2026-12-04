// Visual-regression and interaction check for the Arc app.
//
//   APP_URL=http://127.0.0.1:8440 node scripts/evaluate.mjs [filter] [--widths 1440,1920] [--docs]
//
// Every case is screenshotted at each width into app/shots/<case>-<width>.png (with --theme=dark: <case>-<width>-dark.png), and fails on:
//   - console errors or uncaught page errors (cases that simulate a failing API allow the network error they cause)
//   - horizontal overflow: the page, or any visible element, wider than the viewport
//   - text overlap: two different visible text boxes (HTML or SVG) intersecting by more than a few pixels
// Cases cover each page in its loaded, loading, empty and error states, using route interception for the latter
// three. POST /runs, /stop and /resume are always intercepted: this script never launches or stops a real run.
// --docs also copies the key screenshots to docs/img/app_*.png. The report is shots/report.json; exit 1 on failure.
import { chromium } from 'playwright';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const appDir = join(here, '..');
const shots = join(appDir, 'shots');
// whether the app under test was built with lane S's phase tests (STEER_PROOF=1 or 0 overrides; the default is this checkout)
const STEER_PROOF = process.env.STEER_PROOF ? process.env.STEER_PROOF === '1' : existsSync(join(here, '..', '..', 'arc', 'tests', 'test_steering_phases.py'));
const docsImg = join(appDir, '..', 'docs', 'img');
mkdirSync(shots, { recursive: true });

const base = (process.env.APP_URL ?? 'http://127.0.0.1:8440').replace(/\/$/, '');
const args = process.argv.slice(2);
const only = args.find((a) => !a.startsWith('--')) ?? '';
const widthArg = args.find((a) => a.startsWith('--widths'));
const widths = widthArg ? (widthArg.split('=')[1] ?? args[args.indexOf(widthArg) + 1]).split(',').map(Number) : [1440, 1920];
const toDocs = args.includes('--docs');
// --theme=dark runs every case in the dark theme; screenshots get a -dark suffix (docs: _dark)
const theme = (args.find((a) => a.startsWith('--theme=')) ?? '--theme=light').split('=')[1];
const sfx = theme === 'dark' ? '-dark' : '';

const FLAG = 'dsv41-h200';
/** the operator's GPU cap, as the launcher states it */
const opCap = async (p) => p.evaluate(async () => { const x = await (await fetch('/api/v1/hardware')).json(); return x.operator_queue_limit ?? x.cap; });
const runs = await (await fetch(`${base}/api/v1/runs`)).json().catch(() => ({ runs: [] }));
const pick = (f) => runs.runs?.filter((r) => r.created).find(f)?.id;  // folders that were never launched are not runs
const DRY = pick((r) => r.dry_run && r.status === 'done' && r.stop?.verdict === 'at_floor') ?? pick((r) => r.dry_run && r.status === 'done');
const DRY_BUDGET = pick((r) => r.dry_run && r.stop?.verdict === 'budget');
const REFUSED = pick((r) => r.status === 'refused');
const ACTIVE = pick((r) => ['running', 'waiting', 'queued'].includes(r.status));
// the zero-intervention proof run (PROOF_RUN), else the newest run whose first phase is the deployment plan
const PROOF = process.env.PROOF_RUN ?? runs.runs?.find((r) => r.phases?.[0]?.name === 'plan')?.id;

// every async block on the page has loaded (no spinner left)
const settled = (p) => p.waitForFunction(() => !document.querySelector('main .spinner'), null, { timeout: 15000 });

// lane S's steering API, as a fixture in its documented shape (docs/api.md, Steering); writes are answered, not sent
const steerLive = async (page) => {
  await page.route('**/api/openapi.json', async (r) => {
    const res = await r.fetch().catch(() => null);
    const j = res ? await res.json().catch(() => ({ paths: {} })) : { paths: {} };
    j.paths = { ...(j.paths ?? {}), '/v1/runs/{rid}/proposals': { get: {} } };
    await safe(r, { contentType: 'application/json', body: JSON.stringify(j) });
  });
  const now = Date.now() / 1000;
  const body = {
    paused: false, pause: null, window_s: 600, orchestrator_alive: true, refused: [],
    pending: [{ request: 'nudge', t: now - 20 }],
    proposals: [
      { id: 'plan-r0', type: 'plan', round: 0, status: 'proposed', rationale: 'Most tokens per GPU while meeting the service level on one H200; a host-memory KV tier holds idle sessions\u2019 prefixes.',
        content: { candidate: 'tp1-host-kv', label: 'TP1 (host KV)', gpus: 1, engine: 'vllm', conc: [1, 2, 4, 8], slo: { p90_intvty: 50, p90_ttft: 2 }, chosen_by: 'plan', locked: [] },
        options: { candidates: [{ id: 'tp1', label: 'TP1', engine: 'vllm', gpus: 1, meets_slo: false }, { id: 'tp1-host-kv', label: 'TP1 (host KV)', engine: 'vllm', gpus: 1, meets_slo: false }] },
        window: { s: 600, until: now + 420 }, history: [{ status: 'proposed', by: 'orchestrator', t: now - 600, why: 'Planned from the model and the hardware' }] },
      { id: 'levers-r1', type: 'levers', round: 1, status: 'proposed', rationale: 'Ranked by the gap each can close.',
        content: { levers: [
          { id: 'L1', lever: 'Fused decode step at low concurrency', lane: 'kernels', expected_gain_pct: 18, why: 'Decode is bound by launch overhead at 1 to 8 users.', status: 'proposed' },
          { id: 'L2', lever: 'Prefix-aware admission for agent sessions', lane: 'sched', expected_gain_pct: 9, why: 'Agents resend the same long prefix every turn.', status: 'staffed' },
          { id: 'L3', lever: 'FP8 KV cache', lane: 'engine', expected_gain_pct: 6, why: 'Doubles KV capacity on one GPU.', status: 'proposed' }],
          order: ['L1', 'L2', 'L3'], veto: [], staff: ['L2'] },
        window: { s: 600, until: now + 420 }, history: [] }],
    nudges: [{ id: 'N1', text: 'Try a host KV tier before CP', target: { proposal: 'plan-r0' }, by: 'lane-u-test', t: now - 300, redirect: false,
      routed_to: ['planner'], effect: 'Routed to the planner; it re-ranks the host-KV layout first at the next re-plan.', seen_by: [{ agent: 'planner', t: now - 280 }] }],
  };
  await page.route(/\/api\/v1\/runs\/[^/]+\/proposals$/, (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify(body) }));
  await page.route(/\/api\/v1\/runs\/[^/]+\/(nudge|redirect|pause|proposals\/[^/]+\/(edit|approve|veto))$/, (r) => r.fulfill({ contentType: 'application/json', body: '{"ok":true,"pending":true,"orchestrator_alive":true}' }));
};
// a covered Inkling run whose registry and findings still say the withdrawn capabilities passed (a fixture: no run has
// recorded them), next to one capability that is not withdrawn
const withdrawnCaps = async (page) => page.route(`**/api/v1/runs/${PROOF}`, async (r) => {
  const d = await fetchJson(r);
  const cap = (capability, claim) => ({ id: capability, capability, origin: 'ours', claim });
  d.capabilities = { enabled: [cap('attention.relative_bias.vllm_sm90', 'FIXTURE: fidelity passed on H200'), cap('moe.humming_w4a16', 'FIXTURE: fidelity passed on H200'), cap('serving.prefix_cache', 'FIXTURE: on-device prefix cache is on')],
    skipped: [], features: { model_type: 'inkling2_loop' }, engine_config: null };
  await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
});
const capMarks = async (p, n) => {
  await settled(p);
  await p.waitForFunction((k) => document.querySelectorAll('main .cap-row').length >= k, 3, { timeout: 15000 });
  const rows = await p.locator('main .cap-row').evaluateAll((els) => els.map((e) => ({ t: e.innerText, good: !!e.querySelector('.si.good') })));
  const gone = rows.filter((x) => /not (verified|qualified)/i.test(x.t));
  if (gone.length !== n || gone.some((x) => x.good)) throw new Error(`withdrawn capabilities: ${JSON.stringify(rows)}`);
  if (!rows.some((x) => x.good && !/not (verified|qualified)/i.test(x.t))) throw new Error('the capability that stands lost its mark');
  await p.locator('main .cap-list').first().scrollIntoViewIfNeeded();
};
const planKnowledge = async (page) => page.route('**/api/v1/plan', async (r) => {
  const d = await fetchJson(r);
  const k = (id, measured_by) => ({ id, kind: 'capability', confidence: 'medium', date: '2026-12-02', source: 'ours', measured_by, claim: `FIXTURE: ${id} passed on H200` });
  d.knowledge = [k('inkling2-cap-humming-moe-h200', 'lane I-b'), k('inkling2-cap-sm90-attention-vllm', 'lane I'), k('old-finding-from-that-run', 'lane I (qualification lane-i-qual-r1)'), k('resin-cap-prefix-cache', 'lane P')];
  await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
});
const STOPPED_INKLING = 'inkling-2-mini-h200x1-1202-184257';
// pretend the registry correction landed one hour after (+1) or before (-1) the run was launched
const corrected = (sign) => async (page) => {
  const run = await (await fetch(`${base}/api/v1/runs/${PROOF}`)).json();
  await page.route('**/app-flags.json', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ registry_corrected_at: run.created + sign * 3600 }) }));
};
const resumeIs = async (p, want) => {
  await settled(p); await p.waitForSelector('[data-act="resume"]');
  const off = await p.locator('[data-act="resume"]').isDisabled();
  const note = await p.getByText('Resume is off for older runs while we fix how they reuse features').count();
  if (want === 'off' && (!off || !note)) throw new Error(`Resume should be off with its note: off=${off} note=${note}`);
  if (want === 'on' && (off || note)) throw new Error(`Resume should be on: off=${off} note=${note}`);
};
const pairIs = async (p, want, gpu) => {
  await p.waitForTimeout(3500);
  const t = await p.locator('main').innerText();
  const never = t.includes('We have never tested our engine with') && t.includes(`on ${gpu}.`);
  const has = { never, failed: /failed its check with Inkling-2-Mini on H200/.test(t), resin: /Resin’s docs (report|list)/.test(t) && /It is not ours/.test(t), unstated: /model isn’t stated/.test(t),
    ran: /We have run our engine with/.test(t), result: /\d+ verdicts?: \d+ (failed|rejected|superseded|no clear gain|passed|confirmed)/.test(t) && /Newest: /.test(t), none: /No verdict\. Running it does not mean it passed/.test(t) };
  const ok = want === 'tested' ? has.ran && has.result && !has.never && !has.resin : want === 'failed' ? has.failed && !has.never && !has.ran : want === 'resin' ? has.never && has.resin && !has.unstated
    : want === 'resin-unstated' ? has.never && has.resin && has.unstated : want === 'no verdict' ? has.ran && has.none && !has.result : has.never && !has.resin && !has.failed && !has.ran;
  if (!ok) throw new Error(`${want} expected: ${JSON.stringify(has)}`);
};
const supersededFixture = async (page) => page.route('**/api/app/runs/dsv41-h200/ledger**', async (r) => {
  const d = await fetchJson(r);
  const u = new URL(r.request().url());
  if (u.searchParams.get('stream') !== 'decisions') d.records.unshift({ id: 'lane_a:fixture', stream: 'lane_a', index: 9999, t: Date.now() / 1000, kind: 'gate_verdict_superseded', summary: '', sha: 'f'.repeat(64), prev: '0'.repeat(64), ok: true,
    rec: { kind: 'gate_verdict_superseded', applies_to: ['ap-qPdOuOsx00SqN5sXw1iG9d'], status: 'replay\u2019s effect on answers is not measured' } });
  await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
});
const newTagFixture = async (page) => page.route('**/api/app/runs/dsv41-h200/ledger**', async (r) => {
  const d = await fetchJson(r); const u = new URL(r.request().url());
  if (u.searchParams.get('stream') === 'lane_a') d.records.unshift({ id: 'lane_a:f2', stream: 'lane_a', index: 9998, t: Date.now() / 1000, kind: 'gate_verdict_superseded', summary: '', sha: 'e'.repeat(64), prev: '0'.repeat(64), ok: true, rec: { kind: 'gate_verdict_superseded', applies_to_tag: 'gate-batch3', status: 'FIXTURE: batch 3 replaced' } });
  await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
});
const withAlerts = (alerts) => async (page) => page.route(`**/api/v1/runs/${PROOF}`, async (r) => { const d = await fetchJson(r); d.alerts = alerts; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); });
// what lane P's alerts() (020ac04) returns for a made-up run: every hard case at once
const REAL_ALERTS = JSON.parse(readFileSync(new URL('./fixtures/alerts-020ac04.json', import.meta.url), 'utf8'));
const A = (id) => { const a = REAL_ALERTS.find((x) => x.id === `lane-u-fixture/${id}`); if (!a) throw new Error(`no fixture alert ${id}`); return a; };
const alertRows = (p) => p.locator('.run-alert').evaluateAll((els) => els.map((e) => ({ id: e.dataset.alertId, text: e.innerText, loud: !e.classList.contains('tone-accent') })));
const need = (ok, why) => { if (!ok) throw new Error(why); };
const OLD_JOB = { t: 1796260000, scope: 'job', level: 'critical', app: 'arc-a', title: 'A stopped job is not confirmed ended', summary: 'old words' };
// the run as it would look in one phase and status, with steering unreadable: Stop must still work
const inPhase = (phase, status) => async (page) => {
  await page.route(`**/api/v1/runs/${PROOF}`, async (r) => {
    const d = await fetchJson(r); const i = d.phases.findIndex((x) => x.name === phase);
    d.status = status; d.phase = phase; d.phases = d.phases.map((x, k) => ({ ...x, state: k < i ? 'done' : k === i ? (status === 'running' ? 'running' : 'waiting') : 'pending' }));
    await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
  });
  await page.route(/\/api\/v1\/runs\/[^/]+\/proposals$/, (r) => r.fulfill({ status: 500, body: 'x' }));
};
// the steering tests check the steering controls on the flagship run, so they show it as running whatever its state now
// (flag-overview checks that the card shows only while a run can be steered)
const num2 = (v) => (Math.abs(v) >= 100 ? Math.round(v).toLocaleString('en-US') : String(Number(v.toFixed(2))));
const flagRunning = async (page) => {
  await page.route(`**/api/app/runs/${FLAG}`, async (r) => {
    const d = await fetchJson(r); d.status = 'running';
    await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
  });
};
const stopWorks = async (p) => {
  const sent = []; p.on('request', (r) => { if (r.method() === 'POST' && /\/stop$/.test(r.url())) sent.push(r.url()); });
  await p.waitForSelector('[data-act="stop"]', { timeout: 15000 });
  if (await p.locator('[data-act="stop"]').isDisabled()) throw new Error('Stop is disabled');
  await p.click('[data-act="stop"]'); await p.click('.dialog-foot .btn-danger'); await p.waitForTimeout(900);
  if (sent.length !== 1) throw new Error(`Stop sent ${sent.length} requests`);
};
async function safe(r, o) { try { await r.fulfill(o); } catch { /* the page closed */ } }
async function fetchJson(r) { try { return await (await r.fetch()).json(); } catch { return { records: [], phases: [], hardware: {}, knowledge: [] }; } }
const hang = (pattern) => async (page) => page.route(pattern, () => new Promise(() => {}));
const fail = (pattern, status = 500) => async (page) => page.route(pattern, (r) => r.fulfill({ status, contentType: 'application/json', body: JSON.stringify({ detail: 'simulated failure' }) }));
// pretend the launcher already serves POST /v1/plan, so the app calls it instead of its sample planner
const withPlanEndpoint = async (page) => page.route('**/api/openapi.json', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ paths: { '/v1/plan': {} } }) }));
const empty = async (page) => {
  await page.route('**/api/v1/runs', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ runs: [], cap: 5, in_use: 0, now: Date.now() / 1000 }) }));
  await page.route('**/api/app/runs', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ runs: [], now: Date.now() / 1000 }) }));
  await page.route('**/api/app/stage-runs', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ runs: [], now: Date.now() / 1000 }) }));
};

// the launcher's answer about the accuracy size, as lane G7's code gives it; `sent` keeps what the app asked for
const EVAL = { eval: 'gsm8k', tol: 0.005, alpha: 0.05, discord: 0.08, text: 'words the app must not parse', cost: { minutes: 4.4, usd: 0.37, per: 'measurement (the reference, the engine and each gate)' }, measured: null };
const sent = [];
const withEvals = (page) => page.route('**/api/v1/preview', async (r) => {
  const f = r.request().postDataJSON().fidelity; sent.push(f);
  const small = !!f.accuracy_accept_small, n = small ? f.accuracy_n : 1319;
  const d = await fetchJson(r);
  d.evals = [{ ...EVAL, n, asked: f.accuracy_n ?? null, wrong_fail: small ? 0.3526 : 0.2632, asked_wrong_fail: f.accuracy_n ? 0.3526 : null, too_small: true, accepted: small, min_rows: 8600 }];
  await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
});
// what the service has for DeepSeek: standard (official) points and development ones, and which build is the newest of all
const flagPoints = (p) => p.evaluate(async () => {
  const o = (await (await fetch('/api/app/runs/dsv41-h200')).json()).pareto.ours, n = (x) => Math.round(x).toLocaleString('en-US');
  const every = [...o.latest, ...o.history], newest = [...every].sort((a, b) => b.t - a.t)[0].commit, std = o.latest.filter((x) => x.mode === 'official');
  return { std: std.map((x) => n(x.tput_per_gpu)), dev: [...new Set(every.filter((x) => x.mode !== 'official').map((x) => n(x.tput_per_gpu)))], old: std.filter((x) => x.commit !== newest).map((x) => x.commit.slice(0, 7)) };
});
async function wizardTo(page, steps) {
  for (let i = 0; i < steps; i++) {
    await page.click('[data-act="continue"]');
    await page.waitForTimeout(300);
    if (await page.$('.wizard.wide')) await page.waitForSelector('.rec-card[data-cand]', { timeout: 20000 });
  }
}

const cases = [
  // runs
  { name: 'runs', path: '/runs', wait: '.runs-table tbody tr', doc: 'app_runs' },
  { name: 'runs-test-shown', path: '/runs', wait: '.runs-table tbody tr', act: async (p) => { await p.click('label.switch'); await p.waitForTimeout(200); } },
  { name: 'runs-loading', path: '/runs', prepare: hang('**/api/v1/runs'), settle: 600, allowNet: true },
  { name: 'runs-empty', path: '/runs', prepare: empty, wait: '.state', doc: 'app_runs_empty' },
  { name: 'runs-error', path: '/runs', prepare: async (p) => { await fail('**/api/v1/runs')(p); await fail('**/api/app/runs')(p); }, wait: '.state.tone-bad', allowNet: true },
  { name: 'runs-partial', path: '/runs', prepare: fail('**/api/app/runs'), wait: '.banner', allowNet: true },
  // new run
  { name: 'new-model', path: '/runs/new', wait: '#model' },
  { name: 'new-model-fits', path: '/runs/new', wait: '#model', act: async (p) => { await p.fill('#model', 'openai/gpt-oss-20b'); await p.waitForSelector('.fit-verdict', { timeout: 15000 }); }, doc: 'app_new_model' },
  { name: 'new-model-invalid', path: '/runs/new', wait: '#model', act: async (p) => { await p.fill('#model', 'not a model'); await p.click('[data-act="continue"]'); } },
  { name: 'new-refused', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H100&count=1', wait: '.fit-verdict.bad', doc: 'app_new_refused' },
  { name: 'new-hardware', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await p.waitForSelector('.fit-verdict', { timeout: 15000 }); } },
  { name: 'new-workload', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 1); } },
  { name: 'new-trace', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 1); await p.click('.option-card:nth-child(3)'); } },
  { name: 'new-hardware-fixed', path: '/runs/new?model=openai/gpt-oss-20b&count=4', wait: '.gpu-card' },
  { name: 'new-plan', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); }, doc: 'app_new_plan' },
  { name: 'new-plan-deepseek-h200', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); }, doc: 'app_new_plan_h200' },
  { name: 'new-plan-nvl72', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=GB300-NVL72', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); await p.click('.cand-table tbody tr >> nth=2'); }, doc: 'app_new_plan_nvl72' },
  { name: 'new-plan-hardware-nvl72', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=GB300-NVL72&count=72', wait: '.gpu-card', doc: 'app_new_hardware_nvl72' },
  { name: 'new-plan-sample', path: '/runs/new?model=openai/gpt-oss-20b&mock=plan', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); }, doc: 'app_new_plan_sample' },
  { name: 'new-plan-calibration-all', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); await p.click('#planner-accuracy .list-more button'); } },
  { name: 'new-plan-chart-table', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); await p.click('.plan .seg button:has-text("Table")'); } },
  { name: 'new-plan-hover', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 2); await p.locator('.chart-svg').first().scrollIntoViewIfNeeded(); await p.waitForTimeout(400); await p.locator('.plan .chart-svg .hit').last().hover({ force: true }); await p.waitForSelector('.tooltip.show'); }, overlapIgnore: '.tooltip', viewportOnly: true },
  { name: 'new-plan-loading', path: '/runs/new?model=openai/gpt-oss-20b', prepare: async (p) => { await withPlanEndpoint(p); await hang('**/api/v1/plan')(p); }, wait: '.gpu-card', act: async (p) => { await p.click('[data-act="continue"]'); await p.click('[data-act="continue"]'); await p.waitForSelector('.wizard.wide'); } },
  { name: 'new-plan-error', path: '/runs/new?model=openai/gpt-oss-20b', prepare: async (p) => { await withPlanEndpoint(p); await fail('**/api/v1/plan')(p); }, wait: '.gpu-card', allowNet: true, act: async (p) => { await p.click('[data-act="continue"]'); await p.click('[data-act="continue"]'); await p.waitForSelector('.state.tone-bad'); } },
  { name: 'new-goal', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 3); } },
  { name: 'new-budget', path: '/runs/new?model=openai/gpt-oss-20b', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 4); } },
  { name: 'new-review', path: '/runs/new?model=openai/gpt-oss-20b&count=1', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 5); await p.waitForSelector('.fit-verdict.good', { timeout: 15000 }); await p.click('.disclosure > summary'); }, doc: 'app_new_review' },
  { name: 'new-review-queued', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 5); await p.waitForSelector('.banner'); }, doc: 'app_new_review_queued' },
  { name: 'new-review-plan-only', path: '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=GB300-NVL72', wait: '.gpu-card', act: async (p) => { await wizardTo(p, 5); await p.waitForSelector('.banner'); } },
  { name: 'new-launch-error', path: '/runs/new?model=openai/gpt-oss-20b&count=1', wait: '.gpu-card', allowNet: true,
    act: async (p) => { await wizardTo(p, 5); await p.waitForSelector('[data-act="launch"]:not([disabled])', { timeout: 15000 }); await p.click('[data-act="launch"]'); await p.waitForSelector('.banner.tone-bad'); },
    launch: { status: 422, body: { detail: [{ msg: 'Value error, 6 GPUs exceeds the project’s cap of 5' }] } } },
  // the lead's run
  { name: 'flag-overview', path: `/runs/${FLAG}`, wait: '.hero, .failure-card, .now-card', act: async (p) => { await settled(p);
    // the steering card shows only while the run can be steered: running, or stopped, failed or over a limit (an idle run has nothing to steer)
    const st = await p.evaluate(async (id) => (await (await fetch(`/api/app/runs/${id}`)).json()).status, FLAG);
    if (['queued', 'running', 'waiting', 'stopped', 'failed', 'over_budget', 'timeline'].includes(st)) await p.waitForSelector('.steer-card');
    else { await p.waitForTimeout(1500); if (await p.locator('.steer-card').count()) throw new Error(`a steering card on a run that is ${st}`); } }, doc: 'app_run_overview' },
  { name: 'flag-performance', path: `/runs/${FLAG}/performance`, wait: '.chart-svg', doc: 'app_run_performance' },
  { name: 'flag-performance-hover', path: `/runs/${FLAG}/performance`, wait: '.chart-svg .hit', act: async (p) => { await p.locator('.chart-svg .hit >> nth=-1').scrollIntoViewIfNeeded(); await p.waitForTimeout(400); await p.hover('.chart-svg .hit >> nth=-1'); await p.waitForSelector('.tooltip.show'); }, overlapIgnore: '.tooltip', doc: 'app_run_performance_hover', viewportOnly: true },
  { name: 'flag-performance-table', path: `/runs/${FLAG}/performance`, wait: '.chart-svg', act: async (p) => { await p.click('.seg button:has-text("Table")'); } },
  { name: 'flag-optimizations', path: `/runs/${FLAG}/optimizations`, wait: '.lever-table', act: async (p) => { await p.click('.kernel-table tbody tr.clickable >> nth=0'); }, doc: 'app_run_optimizations' },
  { name: 'flag-correctness', path: `/runs/${FLAG}/correctness`, wait: '.fid-table', doc: 'app_run_correctness' },
  { name: 'flag-live', path: `/runs/${FLAG}/live`, wait: '.live-frame, .state', settle: 2500, frameOk: true },
  { name: 'flag-live-offline', path: `/runs/${FLAG}/live`, prepare: async (p) => p.route('**/api/app/live', (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ board: { url: 'http://127.0.0.1:18310', up: false }, collector: { url: '', up: false }, view: '' }) })), wait: '.state' },
  { name: 'flag-audit', path: `/runs/${FLAG}/audit`, wait: '.audit-table', act: async (p) => { await p.click('.audit-table tbody tr.clickable >> nth=0'); }, doc: 'app_run_audit' },
  { name: 'flag-report', path: `/runs/${FLAG}/report`, wait: '.report .chart-svg', doc: 'app_report' },
  { name: 'flag-results', path: `/results/${FLAG}`, wait: '.results .chart-svg', doc: 'app_results' },
  { name: 'flag-results-hover', path: `/results/${FLAG}`, wait: '.results .chart-svg .hit', act: async (p) => { await p.locator('.results .chart-svg').first().scrollIntoViewIfNeeded(); await p.waitForTimeout(300); await p.locator('.results .chart-svg .hit').last().hover({ force: true }); await p.waitForSelector('.tooltip.show'); }, overlapIgnore: '.tooltip', viewportOnly: true },
  { name: 'flag-results-print', path: `/results/${FLAG}`, media: 'print', wait: '.results .chart-svg' },
  // withdrawn results read "not qualified" (failed on H200), and only they do; never "failed" for H100, where it never ran
  ...(PROOF ? [{ name: 'withdrawn-h100', path: `/runs/${PROOF}`, wait: '.card', prepare: async (p) => p.route(`**/api/v1/runs/${PROOF}`, async (r) => { const d = await fetchJson(r); d.hardware.gpu = 'H100'; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }),
    act: async (p) => { await p.getByText('We have never tested our engine with Inkling-2-Mini on H100').first().waitFor(); if (await p.getByText('failed its check with').count()) throw new Error('H100 must not read as failed'); } }] : []),
  ...(PROOF ? [{ name: 'withdrawn-b300', path: `/runs/${PROOF}/plan`, wait: '.card', prepare: async (p) => p.route(`**/api/v1/runs/${PROOF}`, async (r) => { const d = await fetchJson(r); d.hardware.gpu = 'B300'; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }),
    act: async (p) => { await p.goto(`${base}/runs/${PROOF}`); await p.getByText('We have never tested our engine with Inkling-2-Mini on B300').first().waitFor({ timeout: 20000 }); if (await p.getByText('failed its check with').count()) throw new Error('B300 must not read as failed'); } }] : []),
  // "never tested" comes from the run records: real runs of ours only (a simulated run does not count)
  ...[['thinkingmachines/Inkling-2-Mini', 'H200', 'failed'], ['thinkingmachines/Inkling-2-Mini', 'H100', 'never'], ['thinkingmachines/Inkling-2-Mini', 'B300', 'resin-unstated'], ['thinkingmachines/Inkling-2-Mini', 'B200', 'never'],
    ['openai/gpt-oss-20b', 'H200', 'tested'], ['openai/gpt-oss-20b', 'H100', 'never'], ['deepseek-ai/DeepSeek-V4.1-Flash', 'H200', 'tested'], ['deepseek-ai/DeepSeek-V4.1-Flash', 'GB300-NVL72', 'never'], ['Qwen/Qwen3-8B', 'H100', 'never'], ['openai/gpt-oss-120b', 'H200', 'resin']]
    .map(([model, gpu, want]) => ({ name: `pair-${model.split('/')[1].toLowerCase()}-${gpu.toLowerCase()}`, path: `/runs/new?model=${model}&gpu=${gpu}`, wait: '.gpu-card', allowNet: true, act: async (p) => pairIs(p, want, gpu) })),
  { name: 'pair-no-verdict', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', allowNet: true, prepare: async (p) => p.route('**/gpt-oss-20b-h200x1-1202-001304/ledger**', async (r) => { const d = await fetchJson(r); d.records = []; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }), act: async (p) => pairIs(p, 'no verdict', 'H200') },
  { name: 'pair-unreadable', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', allowNet: true, prepare: async (p) => p.route('**/gpt-oss-20b-h200x1-1202-001304/ledger**', (r) => r.fulfill({ status: 500, body: 'x' })), act: async (p) => {
    await p.getByText('We could not read its verdicts').first().waitFor({ timeout: 15000 }); if (await p.getByText('Newest:').count()) throw new Error('shows a verdict it could not read'); } },
  // a replaced verdict is never a pass, anywhere it appears (a fixture: the ledger has no readable link yet)
  ...[['results', '/results/dsv41-h200'], ['overview', '/runs/dsv41-h200'], ['correctness', '/runs/dsv41-h200/correctness'], ['report', '/runs/dsv41-h200/report'], ['audit', '/runs/dsv41-h200/audit?q=gate_verdict'], ['new-run', '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200']]
    .map(([n, path]) => ({ name: `superseded-${n}`, path, wait: n === 'new-run' ? '.gpu-card' : 'main', allowNet: true, prepare: supersededFixture, act: async (p) => {
      await p.waitForFunction(() => /replay.s effect on answers is not measured/i.test(document.querySelector('main')?.textContent ?? ''), null, { timeout: 25000 }).catch(() => null);
      await p.waitForTimeout(800);
      await p.evaluate(() => document.querySelectorAll('details').forEach((d) => { d.open = true; }));
      const lines = (await p.locator('main').innerText()).split('\n');
      const bad = lines.filter((l) => /pass(ed)?\b/i.test(l) && /replay compact 140/.test(l) && !/superseded|not a pass/i.test(l) && !/^(PASS|\{|\s*")/.test(l));
      if (bad.length) throw new Error(`shown as a pass: ${bad[0].slice(0, 140)}`);
      if (!lines.some((l) => /replay.s effect on answers is not measured/i.test(l))) throw new Error('the replacement is not shown');
    } })),
  ...(PROOF ? [
    { name: 'alert-fields', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts(REAL_ALERTS), act: async (p) => {
      const rows = await alertRows(p), by = (id) => rows.find((r) => r.id === `lane-u-fixture/${id}`);
      need(rows.length === REAL_ALERTS.length && new Set(rows.map((r) => r.id)).size === REAL_ALERTS.length, `shows ${rows.length} of ${REAL_ALERTS.length} alerts`);
      need(/\$40\.00 of \$40\.00/.test(by('alerts/1').text) && by('alerts/1').loud, 'a small spend alert replaced the real one');
      need(/\$1\.00 of \$40\.00/.test(by('alerts/2').text), 'a spend alert is hidden');
      need(/Modal lists the job as stopped/.test(by('alerts/6').text) && !by('alerts/6').loud, 'a job shown as stopped must be quiet and say how');
      const claim = by('alerts/7'); need(claim.loud && /marked resolved from this computer/.test(claim.text) && /python fake\.py/.test(claim.text) && /some shell/.test(claim.text) && /may still be running/.test(claim.text), 'a claim must stay loud, with its command and parent');
      need(by('alerts/8').loud && by('alerts/9').loud && /not confirmed: marked ended from this computer/.test(by('alerts/8').text), 'an alert ended only on someone\'s word must stay loud and say so');
      need(by('control/1').loud && /Modal lists the job as stopped/.test(by('control/1').text), 'a job not confirmed ended must stay loud even after a trusted record');
      for (const id of ['alerts/10', 'alerts/11', 'control/6']) need(by(id).loud, `${id} must show`);
      for (const id of ['control/3', 'control/4']) need(/Nothing checks who did it yet/.test(by(id).text) && /Role claimed, not checked: lead/.test(by(id).text) && /not confirmed by anyone/.test(by(id).text) && !/owner confirmed|lead confirmed/i.test(by(id).text), `${id}: the limit is missing`);
      need(!/Nothing checks who/.test(by('control/5').text) && /may still be running/.test(by('control/5').text), 'a title made a job alert read as a confirmation'); } },
    { name: 'alert-old', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts([{ t: 1796260000, scope: 'run:budget', level: 'approaching', spent_usd: 34, cap_usd: 40, summary: 's' }, { t: 1796260001, scope: 'run:budget', level: 'reached', spent_usd: 40, cap_usd: 40, summary: 's' }, OLD_JOB]), act: async (p) => {
      const t = (await alertRows(p)).map((r) => r.text).join('\n'); need(/Spend cap approaching/.test(t) && /\(85%\)/.test(t) && /Spend cap reached/.test(t) && /\(100%\)/.test(t) && /old words/.test(t), 'an old alert is wrong or missing'); need(!/NaN|undefined/.test(t), 'bad text'); } },
    { name: 'alert-same-id', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts([{ ...A('alerts/6') }, { ...A('alerts/8'), id: A('alerts/6').id }]), act: async (p) => need((await alertRows(p)).length === 2, 'two alerts with one id merged') },
    { name: 'alert-fake-resolved', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts([{ ...A('alerts/8'), resolved: true, resolutions: [] }, { ...A('alerts/7'), resolved: true }, { ...A('control/3'), resolved: true, resolutions: A('alerts/6').resolutions }]), act: async (p) => {
      const rows = await alertRows(p); need(rows.length === 3 && rows.every((r) => r.loud), 'an alert with no trusted record reads as resolved'); } },
    { name: 'alert-odd', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts([null, 'words', 7, {}, { type: 'spend', level: 'reached' }, { type: 'brand-new', level: 'reached', scope: 'run', spent_usd: 1, cap_usd: 2, title: 'A new kind', summary: 'its own words', resolved: true }, { type: 'job', resolutions: 'x', title: { a: 1 } }]), act: async (p) => {
      const rows = await alertRows(p), t = rows.map((r) => r.text).join('\n'); need(rows.length === 7, `shows ${rows.length} of 7`); need(/its own words/.test(t) && !/NaN|undefined|\[object/.test(t), 'bad text'); } },
    { name: 'alert-not-a-list', path: `/runs/${PROOF}`, wait: '.run-alert', prepare: withAlerts('broken'), act: async (p) => need(/could not be read/.test((await alertRows(p)).map((r) => r.text).join()), 'a broken list must show') },
    { name: 'alert-none', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: withAlerts([]), act: async (p) => need((await alertRows(p)).length === 0, 'an alert from nothing') },
    ...['plan', 'feasibility', 'weights', 'reference', 'calibration', 'engine', 'accounting', 'winner', 'loop', 'report'].flatMap((ph) => ['running', 'waiting'].map((st) => ({ name: `stop-${ph}-${st}`, path: `/runs/${PROOF}`, wait: '.run-head', allowNet: true, prepare: inPhase(ph, st), act: stopWorks, overlapIgnore: '.toast' }))),
    { name: 'stop-queued', path: `/runs/${PROOF}`, wait: '.run-head', allowNet: true, prepare: inPhase('plan', 'queued'), act: stopWorks, overlapIgnore: '.toast' },
  ] : []),
  // a new record is picked up from the ledger with no change here, by a gate's tag as well as by app id (a fixture)
  ...[['results', '/results/dsv41-h200'], ['correctness', '/runs/dsv41-h200/correctness']].map(([n, path]) => ({ name: `superseded-new-tag-${n}`, path, wait: 'main', allowNet: true, prepare: newTagFixture, act: async (p) => {
    await p.waitForFunction(() => /FIXTURE: batch 3 replaced/i.test(document.querySelector('main')?.textContent ?? ''), null, { timeout: 25000 });
    const t = await p.locator('main').innerText(); if (/Batch 3\s+Confirmed and merged/.test(t)) throw new Error('a replaced gate still reads confirmed'); } })),
  // the real records, as written by lane A
  ...[['results', '/results/dsv41-h200'], ['correctness', '/runs/dsv41-h200/correctness'], ['report', '/runs/dsv41-h200/report'], ['new-run', '/runs/new?model=deepseek-ai/DeepSeek-V4.1-Flash&gpu=H200']].map(([n, path]) => ({ name: `real-replay-${n}`, path, wait: n === 'new-run' ? '.gpu-card' : 'main', allowNet: true, act: async (p) => {
    // two records replace the replay verdict (lane A, 20:03 and 21:16): both must show
    await p.waitForFunction((page) => { const t = document.querySelector('main')?.textContent ?? ''; return /replay.s effect on answers is not measured/i.test(t) && /Says nothing about replay/.test(t) && (page === 'new-run' || /the override was the lead.s, not the owner.s/i.test(t)); }, n, { timeout: 25000 });
    const t = (await p.locator('main').innerText()).split('\n').filter((l) => /replay compact 140|Replay140 rerun/i.test(l) && /\bpassed\b|\bConfirmed and merged\b/i.test(l) && !/superseded|not a pass/i.test(l));
    if (t.length) throw new Error(`shown as a pass: ${t[0].slice(0, 120)}`); } })),
  ...(PROOF ? [
    { name: 'layout-none', path: `/runs/${STOPPED_INKLING}/plan`, wait: '.layout-words', act: async (p) => { await p.getByText('This run has not saved a layout').first().waitFor(); } },
    { name: 'layout-kept', path: `/runs/${STOPPED_INKLING}/plan`, wait: '.layout-words', prepare: async (p) => p.route(`**/api/v1/runs/${STOPPED_INKLING}`, async (r) => { const d = await fetchJson(r); d.plan = { ...d.plan, kept_deployed: true, on_new_list: false, suggested: { label: 'FIXTURE layout' } }; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }), act: async (p) => {
      const t = await p.locator('.layout-words').first().innerText(); for (const w of ['kept its saved layout', 'no longer on the planner', 'Suggestion only, not deployed: the planner would now pick FIXTURE layout']) if (!t.includes(w)) throw new Error(`missing: ${w}`); } },
  ] : []),
  // standard results only: no development number in a headline, key figure, chart or table next to a reference
  ...[['report', '/runs/dsv41-h200/report', '.hits'], ['performance', '/runs/dsv41-h200/performance', '.hits'], ['results', '/results/dsv41-h200', '.hits'], ['overview', '/runs/dsv41-h200', '.hero']].map(([n, path, wait]) => ({ name: `standard-${n}`, path, wait, act: async (p) => {
    const d = await flagPoints(p); await p.waitForTimeout(1500);
    const got = await p.evaluate(() => { document.querySelectorAll('.dev-runs').forEach((e) => e.remove()); const q = (s) => [...document.querySelectorAll(s)].map((e) => e.innerText ?? e.textContent).join(' | ');
      return { text: q('.hero, .kpis, .compare-table, .res-table, .turn-chart, .report-kpis'), tips: [...document.querySelectorAll('.hits .hit')].map((e) => e.getAttribute('aria-label')) }; });
    const all = got.text + got.tips.join(' | ');
    for (const v of d.dev) if (!d.std.includes(v) && new RegExp(`(?<![\\d,])${v}(?![\\d,])`).test(all)) throw new Error(`a development number shows: ${v}`);
    if (d.old.length && n !== 'results' && !all.includes(`arlier build ${d.old[0]}`)) throw new Error('the older build behind the standard result is not named');
    if (d.old.length && got.tips.some((t) => /^Your engine/.test(t))) throw new Error('an older build reads as Your engine'); } })),
  { name: 'standard-form', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', act: async (p) => {
    await wizardTo(p, 1); await p.locator('.standard-measure').waitFor(); let t = await p.locator('main').innerText(); if (/Fast|fast/.test(t) || !/3,600 s a load/.test(t) || !/At least 2 hours for 1 load/.test(t)) throw new Error('the form offers more than the standard, or hides its time');
    const sent = p.waitForRequest((r) => r.url().endsWith('/api/v1/preview') && r.method() === 'POST', { timeout: 20000 }).catch(() => null);
    await wizardTo(p, 4); t = await p.locator('main').innerText(); if (!/Measuring takes/.test(t) || !/of GPU time at \$/.test(t)) throw new Error('the cost of measuring is not in the review');
    const r = await sent; if (r && r.postDataJSON().workload.mode !== 'official') throw new Error('the form does not ask for the standard'); } },
  // the run page built around the owner's stages (a mockup at /next/runs/:id until the lead approves it)
  { name: 'next-stages', path: '/next/runs/dsv41-h200', wait: '.nx-spine', act: async (p) => {
    const d = await p.evaluate(async () => (await fetch('/api/app/runs/dsv41-h200/stages')).json());
    const ids = await p.locator('.nx-stage').evaluateAll((els) => els.map((e) => e.dataset.stage));
    if (ids.join() !== 'v0,v0.5,v1,v2,v3,v4') throw new Error(`stages: ${ids.join()}`);
    for (const st of d.stages) {
      const t = await p.locator(`[data-stage="${st.id}"]`).innerText();
      if (st.records ? !t.includes(`${st.records.toLocaleString('en-US')} records`) : !/Not started/.test(t)) throw new Error(`${st.id} does not show its records`);
    }
    if (!(await p.locator('.nx-summary').innerText()).includes(d.people.count.toLocaleString('en-US'))) throw new Error('the count of steps needing a person is missing');
    if (!d.by_app && !(await p.locator('.nx-notice', { hasText: 'Not run by the app' }).count())) throw new Error('the page must say the app did not run these stages');
    if ((await p.locator('.nx-node').count()) !== 6 || (await p.locator('.nx-stage.is-current').count()) !== (d.current ? 1 : 0)) throw new Error('the pipeline needs six nodes, and a current stage only for a run that went through the stages');
    if (d.step && !(await p.locator('.nx-sol').innerText()).includes(d.step.context)) throw new Error('a step time without its context length');
    if (d.step?.projected && !(await p.locator('.nx-solbar i.projected').count())) throw new Error('the projection has no bar');
    // the label and one short line; a value from another run adds the line that names it (the owner, Dec 3)
    for (const c of await p.locator('.nx-stage-key').all()) if ((await c.locator('.small:not(.nx-from)').count()) > 2) throw new Error('a stage card carries more than one short line');
    await p.click('[data-stage="v0.5"]'); await p.locator('#nx-detail:not([hidden]) .nx-findings li').first().waitFor();
    if (/mixedcp_selftest_cpu|cp2_smoke|layout_bench/.test(await p.locator('#nx-detail').innerText())) throw new Error('raw record kinds in the stage drawer');
    const people = await p.locator('.nx-people li').count(); if (people !== Math.min(5, d.people.count)) throw new Error(`people rows: ${people}`);
    if (d.people.count) { await p.locator('.nx-person').first().click(); await p.locator('.nx-p-text').first().waitFor(); } } },
  // a run the app started (in a home the data service reads with ARC_APP_HOMES): no banner, states from its phases
  { name: 'next-app-run', path: '/next/runs/dsv41-h200', wait: '.nx-spine', act: async (p) => {
    const runs = (await p.evaluate(async () => (await fetch('/api/app/stage-runs')).json())).runs.filter((r) => r.by_app);
    if (!runs.length) return;  // this data service reads no app run: nothing to check
    await p.goto(p.url().replace(/\/next\/runs\/.*$/, `/next/runs/${runs[0].id}`)); await p.waitForSelector('.nx-spine');
    if (await p.locator('.nx-notice').count()) throw new Error('a run the app started must not say it was not run by the app');
    const d = await p.evaluate(async (id) => (await fetch(`/api/app/runs/${id}/stages`)).json(), runs[0].id);
    for (const st of d.stages) if ((await p.locator(`[data-stage="${st.id}"]`).getAttribute('data-state')) !== st.state) throw new Error(`${st.id} shows another state`); } },
  { name: 'next-v05', path: '/next/runs/dsv41-h200/v0.5', wait: '.nx-bounds, .nx-notice', act: async (p) => {
    const res = await p.evaluate(async () => { const r = await fetch('/api/app/runs/dsv41-h200/parallelism'); return r.ok ? r.json() : null; });
    if (!res) { if (!/No layout analysis yet/.test(await p.locator('main').innerText())) throw new Error('without an analysis the page must say so'); return; }
    const fits = res.analysis.rows.filter((r) => r.fit.fits).length;
    if ((await p.locator('.nx-b-row').count()) > fits) throw new Error('layouts that do not fit are shown by default');
    if ((await p.locator('.nx-b-row.chosen').count()) !== 1) throw new Error('the layout the engine runs is not marked');
    const hw = Object.values(res.analysis.hardware).filter((e) => typeof e === 'object' && e && e.value !== null);
    if ((await p.locator('.nx-table tbody tr .nx-mark.measured').count()) !== hw.filter((e) => e.label === 'measured').length) throw new Error('measured hardware is not marked measured');
    if (!/1,000-token context/.test(await p.locator('h2', { hasText: 'Lower bound' }).innerText())) throw new Error('a step time without its context length');
    await p.click('.nx-seg button:has-text("Table")'); await p.locator('.nx-table th:has-text("Network")').waitFor();
    await p.click('.nx-seg button:has-text("Prefill")'); if (!/prefill/i.test(await p.locator('h2', { hasText: 'Lower bound' }).innerText())) throw new Error('the step switch does nothing'); } },
  { name: 'next-v1', path: '/next/runs/dsv41-h200/v1', wait: '.nx-stack, .nx-notice', overlapIgnore: '.nx-pop', act: async (p) => {
    const pr = await p.evaluate(async () => { const r = await fetch('/api/app/runs/dsv41-h200/profiles'); return r.ok ? r.json() : null; });
    if (!pr) { if (!/No profile yet/.test(await p.locator('main').innerText())) throw new Error('without a profile the page must say so'); return; }
    if ((await p.locator('.nx-stack').count()) !== pr.scenarios.length) throw new Error('one bar per scenario');
    const heads = await p.locator('h2').allInnerTexts();
    for (const sc of pr.scenarios) if (!heads.some((t) => t.includes(`${sc.prompt_tokens.toLocaleString('en-US')}-token prompt`))) throw new Error(`scenario ${sc.id} without its context length`);
    const top = pr.scenarios.flatMap((sc) => sc.rows.filter((r) => r.lost_ms !== null).map((r) => r.lost_ms)).sort((x, y) => y - x)[0];
    if (top && !(await p.locator('.nx-gapkinds > li').first().innerText()).includes(num2(top))) throw new Error('the biggest gap is not first');
    const kinds = new Set(pr.scenarios.flatMap((sc) => sc.rows.filter((r) => r.lost_ms !== null).map((r) => r.row)));
    if ((await p.locator('.nx-gapkinds > li').count()) !== kinds.size) throw new Error('the gaps must be one row per kind of work');
    for (const sc of pr.scenarios) if (sc.bound_context && !(await p.locator('main').innerText()).includes(`Bound at ${sc.bound_context}`)) throw new Error(`scenario ${sc.id}: a bound without its context`);
    await p.locator('.nx-seg-part').first().click(); await p.locator('.nx-pop').waitFor(); } },
  { name: 'next-source', path: '/next/runs/dsv41-h200', wait: '.nx-summary .nx-sub .nx-num', overlapIgnore: '.nx-pop', act: async (p) => {
    await p.click('.nx-summary .nx-sub .nx-num'); const t = await p.locator('.nx-pop').innerText();
    if (!/Measured/.test(t) || !/Commit/.test(t)) throw new Error('a measured number must open its source with its commit');
    await p.keyboard.press('Escape'); if (await p.locator('.nx-pop').count()) throw new Error('Escape must close the source');
    const calc = p.locator('.nx-stage .nx-num:has(.nx-mark.calculated)').first();
    if (await calc.count()) { await calc.click(); if (!/Calculated/.test(await p.locator('.nx-pop').innerText())) throw new Error('a calculated number must say so'); } } },
  { name: 'next-standard', path: '/next/runs/dsv41-h200', wait: '.nx-wide-only .nx-table', act: async (p) => {
    const d = await flagPoints(p); await p.waitForTimeout(500);
    // development numbers may show only where they are labelled as such (the lead, Dec 3): rows and lines marked nx-dev-*
    const t = await p.evaluate(() => [...document.querySelectorAll('.nx-summary, .nx-spine, .nx-wide-only .nx-table')].map((n) => {
      const c = n.cloneNode(true); c.querySelectorAll('.nx-dev-row, .nx-dev-ev').forEach((x) => x.remove()); document.body.appendChild(c);
      const txt = c.innerText; c.remove(); return txt; }).join(' | '));
    for (const v of d.dev) if (!d.std.includes(v) && new RegExp(`(?<![\\d,.])${v}(?![\\d,])`).test(t)) throw new Error(`a development number shows: ${v}`); } },
  { name: 'next-phone', path: '/next/runs/dsv41-h200', wait: '.nx-spine', act: async (p) => {
    await p.setViewportSize({ width: 390, height: 844 }); await p.waitForTimeout(400);
    const w = await p.evaluate(() => document.documentElement.scrollWidth); if (w > 390) throw new Error(`the page is ${w} px wide on a phone`);
    await p.locator('.nx-narrow-only table').waitFor({ state: 'visible', timeout: 10000 }).catch(() => { throw new Error('a phone gets the table with one row per load'); });
    if (await p.locator('.nx-wide-only').isVisible()) throw new Error('the wide table shows on a phone'); } },
  { name: 'next-fast', path: '/runs', wait: '.runs-table', act: async (p) => {
    const t0 = Date.now(); await p.goto(`${p.url().replace(/\/runs.*$/, '')}/next/runs/dsv41-h200`); await p.waitForSelector('.nx-stage');
    const ms = Date.now() - t0; if (ms > 1000) throw new Error(`the stages took ${ms} ms to show`); } },
  { name: 'next-contrast', path: '/next/runs/dsv41-h200', wait: '.nx-wide-only .nx-table', act: async (p) => {
    await p.waitForTimeout(500);
    const bad = await p.evaluate(() => {
      const rgb = (c) => (c.match(/[\d.]+/g) ?? []).map(Number);
      const lum = ([r, g, b]) => [r, g, b].map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
      const bg = (el) => { for (let e = el; e; e = e.parentElement) { const c = rgb(getComputedStyle(e).backgroundColor); if (c.length >= 3 && (c[3] ?? 1) > 0.5) return c; } return [255, 255, 255]; };
      const out = [];
      for (const el of document.querySelectorAll('.nx *')) {
        if (![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
        const st = getComputedStyle(el); if (st.visibility === 'hidden' || st.display === 'none' || !el.getClientRects().length) continue;
        const a = lum(rgb(st.color)), b = lum(bg(el)), r = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
        if (r < 4.5) out.push(`${el.className || el.tagName}: ${r.toFixed(2)} "${el.textContent.trim().slice(0, 30)}"`);
      }
      return out;
    });
    if (bad.length) throw new Error(`text under 4.5:1: ${bad.slice(0, 4).join('; ')}`); } },
  { name: 'standard-devlist', path: '/runs/dsv41-h200/performance', wait: 'details', act: async (p) => {
    const det = p.locator('details', { hasText: 'Development runs, not standard' }).first(); if (await det.evaluate((x) => x.open)) throw new Error('the list must start closed');
    const d = await flagPoints(p); await det.evaluate((x) => { x.open = true; }); const t = await det.innerText(); for (const v of d.dev) if (!t.includes(v)) throw new Error(`a development run is missing: ${v}`);
    if (/\d\u00d7/.test(t) || !/mode/.test(t)) throw new Error('a ratio, or no settings'); } },
  ...[['overview', '/runs/inkling-2-mini-h200x1-1203', '.about-results'], ['performance', '/runs/inkling-2-mini-h200x1-1203/performance', 'details'], ['report', '/runs/inkling-2-mini-h200x1-1203/report', '.report-title'], ['results', '/results/inkling-2-mini-h200x1-1203', '.report-title'], ['runs', '/runs', '.runs-table']].map(([n, path, wait]) => ({ name: `standard-inkling-${n}`, path, wait, act: async (p) => {
    await p.waitForTimeout(1500); await p.evaluate(() => document.querySelectorAll('.dev-runs').forEach((e) => e.remove())); const t = await p.locator(n === 'runs' ? '.runs-table tr[data-run="inkling-2-mini-h200x1-1203"]' : 'main').first().innerText();
    const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203')).json()));
    const std = (l) => (l ?? []).filter((x) => String(x.mode).startsWith('official') && x.valid !== false);
    const has = std(d.pareto?.ours?.history).length > 0 && std(d.pareto?.reference?.points).length > 0;
    if (!has && !/No standard result yet/.test(t)) throw new Error('it must say that there is no standard result');
    if (has && /No standard result yet/.test(t)) throw new Error('standard results exist, but the page says none');
    if (/5,055|10,359|11,534|27,511|0\.44\u00d7|0\.90\u00d7/.test(t)) throw new Error('a 600 s number shows'); } })),
  // the Inkling run: measured results from the result files, each with its engine, sample size and validity
  // every run from every home, newest first, each opening on the stage page
  // targets: published numbers with their source; ours as a percent of each, with the 95% line (test data below, marked)
  ...(() => {
    const T = (metric, value, users, better = 'higher', unit = 'tok/s/GPU') => ({ metric, value, unit, better, users,
      benchmark: { name: 'AgentX standard', settings: { seconds: 3600 } }, hardware: { gpu: 'H200', count: 4 }, model: 'deepseek-ai/DeepSeek-V4.1-Flash',
      source: 'https://example.org/test-target', date: '2026-12-01', note: 'test data' });
    const withTargets = async (page) => page.route('**/api/app/runs/dsv41-h200/stages', async (r) => {
      const d = await fetchJson(r); d.targets = { items: [T('total_tok_s_gpu', 26696, 16), T('total_tok_s_gpu', 30000, 32), T('ttft_p90_s', 0.719, 16, 'lower', 's')], source: 'the run’s spec', who: null, at: null };
      await safe(r, { contentType: 'application/json', body: JSON.stringify(d) });
    });
    return [{ name: 'targets-run-page', path: '/next/runs/dsv41-h200', wait: '.nx-targets', prepare: withTargets, act: async (p) => {
      // ours: the latest valid standard point at 16 users, from the run's own points and the fixed benchmark runs' points
      const o = await p.evaluate(async () => { const q = (await (await fetch('/api/app/runs/dsv41-h200')).json()).pareto; const fx = ((await (await fetch('/api/app/runs/dsv41-h200/stages')).json()).fixed_points ?? []).filter((p) => p.role === 'ours');
        const x = [...q.ours.latest, ...q.ours.history, ...fx].filter((p) => String(p.mode).startsWith('official') && p.valid !== false && p.conc === 16).sort((a, b) => b.t - a.t)[0]; return x ? { y: x.tput_per_gpu, ttft: x.p90_ttft } : null; });
      await p.waitForFunction(() => !/^\s*$/.test(document.querySelector('.nx-targets tbody tr td:nth-child(3)')?.textContent ?? ''));
      const rows = await p.locator('.nx-targets tbody tr').allInnerTexts();
      if (rows.length !== 3) throw new Error(`targets rows: ${rows.length}`);
      if (o) {
        const pct = (f) => `${(Math.round(f * 1000) / 10).toFixed(1).replace(/\.0$/, '')}%`;   // rounded to 0.1, as arc/targets.py does
        const want = pct(o.y / 26696); if (!rows[0].includes(want)) throw new Error(`total tok/s/GPU should read ${want}: ${rows[0]}`);
        const want2 = pct(0.719 / o.ttft); if (!rows[2].includes(want2)) throw new Error(`TTFT (lower is better) should read ${want2}: ${rows[2]}`);
      }
      if (!/not measured yet/.test(rows[1])) throw new Error('a target with no measurement must say so');
      if ((await p.locator('.nx-tg-bar b').count()) < 1) throw new Error('the 95% line is missing');
      if (!(await p.locator('.nx-wide-only .nx-table tr', { hasText: 'Ours, % of target' }).count())) throw new Error('the fixed benchmark table has no target rows'); } },
    // with no targets of its own, the run is judged against vLLM's standard results, measured by us
    { name: 'targets-from-vllm', path: '/next/runs/dsv41-h200', wait: '.nx-spine', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200/stages')).json()).targets);
      if ((d?.items ?? []).length) return;   // the run has targets of its own: targets-run-page covers it
      // the latest valid standard point per engine at 16 users: the run's own points and the fixed benchmark runs' points
      const q = await p.evaluate(async () => { const x = (await (await fetch('/api/app/runs/dsv41-h200')).json()).pareto; const fx = (await (await fetch('/api/app/runs/dsv41-h200/stages')).json()).fixed_points ?? [];
        const std = (l) => l.filter((y) => String(y.mode).startsWith('official') && y.valid !== false && y.conc === 16).sort((a, b) => b.t - a.t);
        const ref = std([...x.reference.points, ...fx.filter((y) => y.role === 'reference')])[0], ours = std([...x.ours.latest, ...x.ours.history, ...fx.filter((y) => y.role === 'ours')])[0];
        return ref && ours ? { r: ref.tput_per_gpu, o: ours.tput_per_gpu } : null; });
      const sec = p.locator('section[aria-label="Targets"]'); await sec.locator('tbody tr').first().waitFor({ timeout: 20000 });
      const t = await sec.innerText();
      if (!/Against vLLM, measured/.test(t)) throw new Error('the section must say its targets are vLLM’s measured numbers');
      if (q) { const want = `${(Math.round((q.o / q.r) * 1000) / 10).toFixed(1).replace(/\.0$/, '')}%`; if (!t.includes(want)) throw new Error(`total tok/s/GPU should read ${want}`); }
      if (!/TTFT p90/.test(t) || !/Interactivity p90/.test(t)) throw new Error('one target per metric'); } },
    // the truth bug of Dec 3: tonight's fixed-benchmark point lives in another run (fixedbench-...) and must win over an
    // older point of the run itself; a newer point that is not valid never shows. Test data, marked: a run id no run has.
    { name: 'targets-latest-point', path: '/next/runs/dsv41-h200', wait: '.nx-spine', prepare: async (page) => page.route('**/api/app/runs/dsv41-h200/stages', async (r) => {
      const d = await (await r.fetch()).json(), now = Date.now() / 1000, fb = 'fixedbench-test-latest';
      const pt = (role, y, ttft, x, t, extra = {}) => ({ role, engine: role === 'ours' ? 'resin' : 'vllm', conc: 16, tput_per_gpu: y, p90_ttft: ttft, p90_intvty: x, valid: true, mode: 'official', duration_s: 3600,
        t, run_id: fb, commit: null, setting: role === 'ours' ? 'frozen-test' : null, settings: 'fixed benchmark', requests: 2070, errors: 0, source: `runs/${fb}/ledger/benchmark.jsonl (load_done)`, ...extra });
      d.targets = { items: [], source: null, who: null, at: null };
      d.fixed_points = [pt('reference', 26696, 0.719, 116.5, now - 60), pt('ours', 18206.4, 1.926, 42.02, now - 30), pt('ours', 99999, 0.1, 999, now - 10, { valid: false })];
      await r.fulfill({ contentType: 'application/json', body: JSON.stringify(d) }); }), act: async (p) => {
      const sec = p.locator('section[aria-label="Targets"]'); await sec.locator('tbody tr').first().waitFor({ timeout: 20000 });
      const rowOf = async (m) => sec.locator(`tr[data-metric="${m}"]`).first().innerText();
      const tput = await rowOf('total_tok_s_gpu'), ttft = await rowOf('ttft_p90_s');
      if (!tput.includes('68.2%')) throw new Error(`total tok/s/GPU: 18,206.4 against 26,696 is 68.2%, the page reads ${tput.replace(/\s+/g, ' ')}`);
      if (!ttft.includes('37.3%')) throw new Error(`TTFT p90: 1.926 s against 0.719 s is 37.3%, the page reads ${ttft.replace(/\s+/g, ' ')}`);
      if (/99,999|99999/.test(await p.locator('.nx').innerText())) throw new Error('a point that is not valid is shown');
      if (!/run fixedbench-test-latest/.test(tput) || !/setting frozen-test/.test(tput)) throw new Error('the row must say which run measured ours, with its setting');
      const hero = await p.locator('.nx-summary').innerText();
      if (!/Ours: setting frozen-test, run fixedbench-test-latest/.test(hero)) throw new Error(`the summary must say which run and when: ${hero.slice(0, 300)}`); } },
    // the time accounting: every term marked as the data service marks it; nothing inferred or missing shown as measured
    { name: 'accounting-marks', path: '/next/runs/dsv41-h200', wait: '.nx-spine', act: async (p) => {
      const list = (await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200/stages')).json()).time_accounting)) ?? [];
      if (!list.length) return;   // no load has an accounting yet: nothing to check
      const sec = p.locator('section[aria-label="Time accounting"]'); await sec.waitFor({ timeout: 20000 });
      const load = sec.locator('.nx-acct-load').first();
      for (const t of list[0].terms) {
        const row = load.locator(`tr[data-key="${t.key}"]`);
        if (!(await row.count())) throw new Error(`term ${t.key} is not shown`);
        for (const [i, side] of [[1, 'ours'], [2, 'ref']]) {
          const td = row.locator('td').nth(i), c = t[side], mark = await td.getAttribute('data-mark');
          if (c.value === null || c.mark === 'not measured') {
            if (mark !== 'not measured' || (await td.innerText()).trim() !== 'not measured') throw new Error(`${t.key} ${side}: not measured, but the page shows a value`);
            continue;
          }
          if (mark !== c.mark) throw new Error(`${t.key} ${side}: marked ${mark} on the page, ${c.mark} in the record`);
          const filled = await td.locator('.nx-mark.measured').count();
          if (c.mark !== 'measured' && filled) throw new Error(`${t.key} ${side}: ${c.mark}, shown with the measured mark`);
          if (c.mark === 'measured' && !filled) throw new Error(`${t.key} ${side}: measured, but not marked so`);
        }
      }
      if (!/Run fixedbench-|Run /.test(await load.locator('.nx-acct-head').innerText())) throw new Error('the load must say which run it is from'); } },
    // the evidence join (the owner, Dec 3: "absolutely no missing information"): every stage box shows the evidence the
    // data service found, from this run or another run of the model (then it names that run); an empty box says what is
    // in progress or "Nothing queued"; the speed of light likewise
    ...['inkling-2-mini-h200x1-1203-183522', 'dsv41-h200', 'inkling-2-mini-h200x1-1203'].map((rid) => ({ name: `no-empty-box-${rid.slice(-6)}`, path: `/next/runs/${rid}`, wait: '.nx-spine', act: async (p) => {
      const d = await p.evaluate(async (r) => { const x = await fetch(`/api/app/runs/${r}/stages`); return x.ok ? x.json() : null; }, rid);
      if (!d) return;   // the run is not in this checkout's homes
      await p.waitForFunction(() => !document.querySelector('.nx-stage-key .nx-skel, .nx-summary .nx-skel'), null, { timeout: 30000 });   // the run's points have arrived
      const ev = (k) => k && ![null, '', 'not yet', 'not measured'].includes(typeof k.value === 'string' ? k.value.trim().toLowerCase() : k.value);
      for (const s of d.stages) {
        const t = await p.locator(`.nx-stage[data-stage="${s.id}"] .nx-stage-key`).innerText();
        if (ev(s.key)) {
          if (/Not measured anywhere yet/.test(t)) throw new Error(`${s.id}: evidence exists (${s.key.label}) but the box says not measured`);
          if (s.key.from && !t.includes(`From run ${s.key.from.run.slice(0, 12)}`)) throw new Error(`${s.id}: a value from run ${s.key.from.run} must say so`);
        } else if (!/no result yet|Waiting for a GPU|Nothing queued/.test(t) && !(s.id === 'v4' && /×/.test(t))) throw new Error(`${s.id}: an empty box must say what is in progress or that nothing is queued: ${t.replace(/\s+/g, ' ')}`);
      }
      // a pair of numbers is always one test (the lead, Dec 3): ours beside the reference's from the same test, or a label
      for (const s of d.stages) for (const f of s.findings ?? []) {
        if (f.reference && f.test && f.reference.test !== f.test) throw new Error(`${s.id} ${f.title}: ours (${f.test}) paired with the reference's ${f.reference.test}`);
        if (f.fixed_pair && !/A different test/.test(f.note ?? '')) throw new Error(`${s.id} ${f.title}: another test's pair shown without saying so`);
      }
      const sol = await p.locator('.nx-summary').innerText();
      if (d.step && /Not measured anywhere yet/.test(sol)) throw new Error('a step was measured, but the speed of light says not measured');
      if (d.step?.from && !sol.includes(`From run ${d.step.from.run.slice(0, 12)}`)) throw new Error('the speed of light must name the run it comes from'); } })),
    // the v2 page: the kernel loop's ranking, each number opening its ledger line; the v3 page: overhead sites, said
    // to be worked out here when the overhead loop has not run
    { name: 'v2-page', path: '/next/runs/dsv41-h200/v2', wait: '.nx-v2-rank, .nx-notice', overlapIgnore: '.nx-pop', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200/v2')).json()));
      const prof = d.profiles?.[d.profiles.length - 1];
      if (!prof) { if (!/No kernel loop has run/.test(await p.locator('main').innerText())) throw new Error('no profile, and the page does not say so'); return; }
      const rows = await p.locator('.nx-v2-rank tbody tr').count();
      if (rows !== Math.min(15, prof.sites.length)) throw new Error(`ranking rows ${rows}, sites ${prof.sites.length}`);
      if ((await p.locator('.nx-v2-rank tbody tr').first().getAttribute('data-site')) !== prof.sites[0].site) throw new Error('the first row is not the site losing the most');
      if (d.from && !(await p.locator('.nx-notice', { hasText: 'From another run' }).count())) throw new Error('records of another run must say so');
      await p.locator('.nx-v2-rank tbody tr').first().locator('.nx-num').last().click();
      if (!/kloop\.jsonl, line \d+/.test(await p.locator('.nx-pop').innerText())) throw new Error('a number must open its ledger line'); } },
    { name: 'v3-page', path: '/next/runs/dsv41-h200/v3', wait: '.nx-v3-sites, .nx-notice', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200/v3')).json()));
      const t = await p.locator('main').innerText();
      if (d.computed_here && !/Worked out here/.test(t)) throw new Error('sites worked out here must say so');
      if (d.sites.length && (await p.locator('.nx-v3-sites tbody tr').count()) !== d.sites.length) throw new Error('every site is a row');
      if (d.weighted_by && d.computed_here && !t.includes('Weighted by')) throw new Error('the weighting must be named'); } },
    // steering a stage run in another home: test data only, every steering request answered here, none reaches a run
    { name: 'steer-stage-run', path: '/next/runs/inkling-2-mini-h200x1-1203-183522', wait: '.nx-spine', prepare: async (page) => {
      let paused = false; const sent = [];
      page.__steerSent = sent;
      await page.route('**/api/app/runs/*/steer**', async (r) => {
        const u = new URL(r.request().url());
        if (r.request().method() === 'POST') {
          sent.push({ path: u.pathname, token: r.request().headers()['x-arc-operator-token'], body: r.request().postDataJSON() });
          if (u.pathname.endsWith('/pause')) paused = true;
          return r.fulfill({ contentType: 'application/json', body: JSON.stringify({ ok: true, pending: true, orchestrator_alive: true }) });
        }
        if (u.pathname.endsWith('/steer/run')) return r.fulfill({ contentType: 'application/json', body: JSON.stringify({ status: 'running', phases: [], created: 1, orchestrator_alive: true }) });
        return r.fulfill({ contentType: 'application/json', body: JSON.stringify({ proposals: [{ id: 'p-test', type: 'plan', status: 'proposed', content: { label: 'Test plan (test data)' } }],
          paused, pending: [], window_s: 0, nudges: [], orchestrator_alive: true, pause: paused ? { since: Date.now() / 1000, by: 'tester' } : null }) });
      }); }, act: async (p) => {
      const sec = p.locator('section[aria-label="Steering"]'); await sec.waitFor({ timeout: 20000 });
      await sec.locator('text=Its orchestrator is running').waitFor({ timeout: 20000 });
      if (!(await sec.locator('[data-proposal="p-test"]').count())) throw new Error('the proposal is not listed');
      await sec.locator('button', { hasText: 'Pause' }).click();
      await p.locator('.dialog input[aria-label="Your name"]').fill('tester'); await p.locator('.dialog input[aria-label="Operator token"]').fill('test-token');
      await p.locator('.dialog button', { hasText: 'Continue' }).click();
      await sec.locator('text=Paused by tester').waitFor({ timeout: 10000 });
      const sent = p.__steerSent ?? [];
      if (!sent.length || !sent[0].path.endsWith('/api/app/runs/inkling-2-mini-h200x1-1203-183522/steer/pause')) throw new Error(`pause went to ${sent[0]?.path}`);
      if (sent[0].token !== 'test-token' || sent[0].body.by !== 'tester') throw new Error('the request must carry the operator token and the name'); } },
    // a phone (390 px): every page the runs list links to, and the older run pages, with no sideways scroll (the lead, Dec 3)
    { name: 'phone-every-route', path: '/runs', wait: '.runs-table', settle: 200, act: async (p) => {
      await p.setViewportSize({ width: 390, height: 844 });
      const base = p.url().replace(/\/runs.*$/, '');
      const stage = (await p.evaluate(async () => (await (await fetch('/api/app/stage-runs')).json()).runs ?? [])).map((r) => r.id);
      const flag = (await p.evaluate(async () => (await (await fetch('/api/app/runs')).json()).runs ?? [])).map((r) => r.id);
      const tabs = ['', '/plan', '/performance', '/optimizations', '/correctness', '/live', '/audit', '/report'];
      const paths = ['/runs', '/runs/new', ...[...new Set([...stage, ...flag])].map((id) => `/next/runs/${id}`),
        ...flag.flatMap((id) => [...tabs.map((t) => `/runs/${id}${t}`), `/results/${id}`]),
        '/models', ...(await p.evaluate(async () => (await (await fetch('/api/app/models')).json()).models ?? [])).map((m) => `/models/${m.slug}`)];
      const bad = [];
      for (const path of paths) {
        await p.goto(base + path, { waitUntil: 'domcontentloaded' }); await p.waitForTimeout(1500);
        const r = await p.evaluate(() => { const vw = innerWidth; const out = [];
          for (const el of document.querySelectorAll('body *')) {
            if (el.closest('.table-wrap, .tooltip, .toast, .sr-only, .nx-pop')) continue;
            const b = el.getBoundingClientRect(), st = getComputedStyle(el);
            if (b.width && b.right > vw + 1 && st.display !== 'none' && st.visibility !== 'hidden') out.push(`${el.tagName.toLowerCase()}.${String(el.className?.baseVal ?? el.className).split(' ')[0]}`);
          }
          return { sw: document.documentElement.scrollWidth, wide: out.slice(0, 3) }; });
        if (r.sw > 391 || r.wide.length) bad.push(`${path}: ${r.sw} px wide (${r.wide.join(', ')})`);
      }
      if (bad.length) throw new Error(`too wide at 390 px: ${bad.slice(0, 6).join('; ')}`); } },
    // a model's Results for the customer (the lead, Dec 4): every standard metric of ours and vLLM's at the same load, each
    // with its record; the cost from our own bill, never called a price; a forced acceptance said before any number;
    // live only when an endpoint record says so
    // a model, in the design of docs/design_direction.md (the owner, Dec 4 03:55): the hero answer from the data, the
    // candidates with their launch verdicts, every number's record behind a Sources disclosure and never inline
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `model-results-${slug}`, path: `/models/${slug}/results`, wait: '.fx-hero', act: async (p) => {
      const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/results`)).json()), slug);
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Models' }).count() !== 1) throw new Error('the Models nav link must mark the page');
      const c = d.comparison[0], tp = (x) => x.rows.find((r) => r.key === 'tput_per_gpu')?.ours ?? 0;
      const allPass = (x) => x.quality.some((q) => /^(\d+) of \1 pass$/.test(q.value) && /own serving config/.test(q.config ?? ''));
      const best = [...d.candidates].filter((x) => !c || x.conc === c.conc)   // the hero: launch-ready first, then quality all passing, then speed
        .sort((a, b) => Number(b.launch_rule.launchable) - Number(a.launch_rule.launchable) || Number(allPass(b)) - Number(allPass(a)) || tp(b) - tp(a))[0];
      const t = best?.rows.find((r) => r.key === 'tput_per_gpu') ?? c?.rows.find((r) => r.key === 'tput_per_gpu'), shownLoad = best?.ours ?? c?.ours;
      const hero = (await p.locator('.fx-hero').innerText()).replace(/\s+/g, ' ');
      if (t && !hero.includes(t.ours >= 1000 ? Math.round(t.ours).toLocaleString('en-US') : String(t.ours))) throw new Error('the hero number is ours on the standard test');
      if (t?.ratio != null && !hero.includes(`${t.ratio.toFixed(2)}×`)) throw new Error('the hero says the ratio to vLLM');
      for (const w of ['Speed', 'Quality', 'Cost', 'Launch']) if (!hero.includes(w)) throw new Error(`the hero answers ${w}`);
      if ((best ? best.forced_acceptance : c?.ours.forced_acceptance) != null && !/forced|acceptance fixed at/.test(hero)) throw new Error('a forced acceptance is said in the hero');
      const liveTop = d.live.live && d.live.endpoint && best && d.live.endpoint.setting === best.setting;
      const servingTop = !liveTop && d.live.serving && d.live.endpoint && best && d.live.endpoint.setting === best.setting;   // a private test
      if (best && !hero.includes(liveTop ? 'Live, private' : servingTop ? 'Serving privately' : best.launch_rule.launchable ? 'Launch-ready' : 'Not yet launch-ready')) throw new Error('the hero says live, serving privately, launch-ready or not beside the number');
      if (t?.ratio != null) { const pct = Math.round(Math.abs(t.ratio - 1) * 100), want = pct === 0 ? 'As fast as vLLM.' : `${pct}% ${t.ratio > 1 ? 'faster' : 'slower'} than vLLM.`;
        if (!hero.includes(want)) throw new Error(`the hero line says ${want}`);
        if (/Same quality\./.test(hero) !== !!(best && allPass(best))) throw new Error('"Same quality." only while every check passes'); }
      if (best && hero.includes(best.setting)) throw new Error('the setting id lives in Sources, not in the hero');
      // the claim stays scoped: the load it holds at, and the sweep's measured losses named (the lead, Dec 4: 0.81x at 1 user)
      const lost = (best?.launch_rule.loads ?? []).filter((l) => l.ok === false && l.users !== c?.conc).map((l) => l.users);
      if (c && t?.reference != null && !hero.includes(`At ${c.conc} users`)) throw new Error('the hero claim names its load');
      if (lost.length && !/slower at/.test(hero)) throw new Error(`the sweep's losses at ${lost} users are said in the hero`);
      if (!lost.length && /slower at/.test(hero)) throw new Error('no loss is said where none was measured');
      const liveHere = d.live.live && d.live.endpoint && best && d.live.endpoint.setting === best.setting;
      if (liveHere !== /Live, private/.test(hero)) throw new Error('"Live, private" exactly when the endpoint record says this setting is live');
      if (liveHere && d.live.endpoint.url && !hero.includes(d.live.endpoint.url.replace(/^https?:\/\//, ''))) throw new Error('live: the stable address from the record');
      for (const k of d.candidates.filter((x) => !c || x.conc === c.conc)) { const r = await p.locator(`.fx-cand[data-setting="${k.setting}"]`).innerText();
        if (!k.label || !r.includes(k.label)) throw new Error(`${k.setting}: its human label (the registry's label) is the name shown`);
        if (k.label !== k.setting && r.includes(k.setting)) throw new Error(`${k.setting}: the id shows in the reading text`); }
      if (!(await p.locator('.fx-hv').count()) && t?.reference != null) throw new Error('the hero has its picture: ours against vLLM');
      // the comparison is the shown load's own metrics only (a bug of Dec 4 04:40: the release's ITL beside fsl's throughput)
      const shownRows = best ? best.rows : c?.rows ?? [];
      for (const k of ['tput_per_gpu', 'p90_intvty', 'p90_ttft', 'p90_itl']) { const want = shownRows.find((r) => r.key === k), el = p.locator(`.fx-cmp[data-metric="${k}"]`);
        if (!want) { if (await el.count()) throw new Error(`${k}: shown, but the shown load did not measure it`); continue; }
        const txt = (await el.innerText()).replace(/\s+/g, ' '), v = want.unit === 'tok/s/GPU' && want.ours >= 1000 ? Math.round(want.ours).toLocaleString('en-US') : null;
        if (v && !txt.includes(v)) throw new Error(`${k}: not the shown load's ${v}`); }
      const atLoad = d.candidates.filter((x) => !c || x.conc === c.conc);   // the candidates at the compared load (the sweep shows the rest)
      if (await p.locator('.fx-cand').count() !== atLoad.length) throw new Error('every candidate at the compared load is a bar');
      if (c && c.conc !== 16 && d.comparison.some((x) => x.conc === 16)) throw new Error('the 16-user headline load leads when it is measured');
      for (const k of atLoad) { const r = (await p.locator(`.fx-cand[data-setting="${k.setting}"]`).innerText()).replace(/\s+/g, ' ');
        if (!r.includes(k.launch_rule.launchable ? 'Launch-ready' : 'Not yet')) throw new Error(`${k.setting}: its launch verdict`); }
      // sources: every section's records one tap away, and no file path in the reading text
      await p.locator('details.fx-src').first().evaluate((e) => { e.open = true; });
      const src = await p.locator('details.fx-src').first().innerText();
      if (shownLoad && !src.includes(`${shownLoad.file}, record ${shownLoad.line}`)) throw new Error('the hero\u2019s source names our load\u2019s record');
      const reading = await p.evaluate(() => { const m = document.querySelector('.fx').cloneNode(true); m.querySelectorAll('details').forEach((x) => x.remove()); return m.innerText; });
      if (/runs\/|\.jsonl|\.json\b|record \d+/.test(reading)) throw new Error('a file path or record number in the reading text');
      if (/\bgate\b|FIXED BENCHMARK|paired orders/i.test(reading)) throw new Error('jargon in the reading text (gate, fixed benchmark, paired orders): plain words only');
      // the published prices, each with its page and date, behind their disclosure
      const want = [...d.market.rows, ...d.market.similar.flatMap((x) => x.rows)];
      if (want.length) { await p.evaluate(() => document.querySelectorAll('.fx details').forEach((e) => { e.open = true; }));
        const all = await p.locator('.fx').innerText();
        for (const r of want) if (!all.includes(r.url) || !all.includes(r.date_read)) throw new Error(`a price without its page and date: ${r.provider}`); }
      if (!(await p.locator('.fx').innerText()).includes("owner's call")) throw new Error('the price must be the owner\u2019s call');
    } })),
    // Try it (the owner, Dec 4: "where is the app I can use?"): a chat with the live endpoint through the app; here the
    // app's chat route is answered by a fixture stream (thinking, then the answer, usage, the app's timing)
    { name: 'model-try-it', path: '/models/inkling-2-mini/results', wait: '.fx-hero', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/models/inkling-2-mini/results')).json()));
      if (!d.live.live && !d.live.serving) { if (await p.locator('#try').count()) throw new Error('Try it only while an endpoint serves'); return; }
      const sub = await p.locator('#try .fx-sub').innerText(), lbl = d.settings.find((x) => x.name === d.live.endpoint?.setting)?.label;
      if (lbl && !sub.includes(lbl) && !(await p.locator('.fx-pill', { hasText: /Live, private|Serving privately/ }).count())) throw new Error('Try it names the setting answering when the hero shows another');
      if (!d.live.live && !/private test endpoint/.test(sub)) throw new Error('a private test is not called live');
      let sent = null;
      await p.route('**/api/app/models/*/chat', async (r) => { sent = JSON.parse(r.request().postData() ?? '{}');
        const ev = (o) => `data: ${JSON.stringify(o)}\n\n`;
        await r.fulfill({ status: 200, headers: { 'content-type': 'text/event-stream' }, body: [ev({ choices: [{ delta: { reasoning_content: 'The user asks about lighthouses.' } }] }),
          ev({ choices: [{ delta: { content: 'A lighthouse warns ships' } }] }), ev({ choices: [{ delta: { content: ' of danger.' } }] }),
          ev({ choices: [], usage: { prompt_tokens: 12, completion_tokens: 40 } }), 'data: [DONE]\n\n', ev({ arc: { ttft_s: 0.5, total_s: 1.3 } })].join('') }); });
      await p.locator('#try').scrollIntoViewIfNeeded();
      await p.locator('.fx-chat-input').fill('What is a lighthouse for?');
      await p.locator('.fx-chat-input').press('Enter');
      await p.waitForFunction(() => /A lighthouse warns ships of danger\./.test(document.querySelector('.fx-chat-thread')?.textContent ?? ''), null, { timeout: 10000 });
      const t = await p.locator('.fx-chat').innerText();
      if (!/first token in 0\.50 s/.test(t) || !/50 tokens\/s/.test(t) || !/40 tokens/.test(t)) throw new Error(`the quiet stats: ${t.slice(-160)}`);
      if (!/Thought for/.test(t)) throw new Error('the thinking is a quiet disclosure');
      if (!sent || sent.messages?.[0]?.content !== 'What is a lighthouse for?' || JSON.stringify(sent).match(/key|authorization/i)) throw new Error('the page sends only the messages');
    } },
    // the load sweep (the owner, Dec 4 05:10): the InferenceX chart from the records only, the ratio at each load of the ladder
    // (measured on both, measuring, or not yet; never interpolated), and one load in detail (default: the largest on both)
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `model-sweep-${slug}`, path: `/models/${slug}/results`, wait: '.fx-hero', act: async (p) => {
      const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/results`)).json()), slug);
      if (!d.sweep) throw new Error('the results carry the sweep');
      const c = d.comparison[0], tp = (x) => x.rows.find((r) => r.key === 'tput_per_gpu')?.ours ?? 0;
      const allPass = (x) => x.quality.some((q) => /^(\d+) of \1 pass$/.test(q.value) && /own serving config/.test(q.config ?? ''));
      const best = [...d.candidates].filter((x) => !c || x.conc === c.conc).sort((a, b) => Number(b.launch_rule.launchable) - Number(a.launch_rule.launchable) || Number(allPass(b)) - Number(allPass(a)) || tp(b) - tp(a))[0];
      const shown = best?.setting ?? c?.ours.setting;
      const ours = d.sweep.ours[shown] ?? [], refs = d.sweep.reference;
      if (ours.length && refs.length) { if (await p.locator('.fx-sw-pt.is-ours').count() !== ours.filter((x) => x.p90_intvty != null).length) throw new Error('one point of ours per measured load');
        if (await p.locator('.fx-sw-pt.is-ref').count() !== refs.filter((x) => x.p90_intvty != null).length) throw new Error('one point of the reference per measured load'); }
      for (const k of d.sweep.loads) { const cell = (await p.locator(`.fx-ratio[data-conc="${k}"]`).innerText()).replace(/\s+/g, ' ');
        const o = ours.find((x) => x.conc === k), r = refs.find((x) => x.conc === k);
        if (o && r && !cell.includes(`${(o.tput_per_gpu / r.tput_per_gpu).toFixed(2)}×`)) throw new Error(`${k} users: the measured ratio`);
        if (!(o && r) && /×/.test(cell)) throw new Error(`${k} users: a ratio shown without both loads (never interpolated)`);
        // measuring once the load's GPU is acquired, queued while it waits for one (the sched lane's load_queued, Dec 4)
        const mine = d.sweep.measuring.filter((m) => m.conc === k && (m.side === 'reference' || m.setting === shown));
        const busy = mine.some((m) => (m.state ?? 'measuring') === 'measuring'), queued = !busy && mine.some((m) => m.state === 'queued');
        if (!(o && r) && busy !== /measuring/.test(cell)) throw new Error(`${k} users: "measuring" exactly while a load runs`);
        if (!(o && r) && queued !== /queued/.test(cell)) throw new Error(`${k} users: "queued" exactly while a load waits for its GPU`); }
    } })),
    // queued apart from measuring at a load of the sweep (the sched lane, Dec 4): the results answered with one load of the
    // reference measuring and one waiting for its GPU, at loads it has no point at
    { name: 'model-sweep-queued', path: '/models/inkling-2-mini/results', wait: '.fx-hero', act: async (p) => {
      let free = [];
      await p.route('**/api/app/models/inkling-2-mini/results', async (r) => { const res = await r.fetch(); const d = await res.json();
        free = d.sweep.loads.filter((k) => !d.sweep.reference.some((x) => x.conc === k));
        d.sweep.measuring = free.length >= 2 ? [{ side: 'reference', setting: null, conc: free[0], state: 'measuring' }, { side: 'reference', setting: null, conc: free[1], state: 'queued' }] : [];
        await r.fulfill({ response: res, json: d }); });
      await p.reload(); await p.locator('.fx-ratio').first().waitFor({ timeout: 20000 });
      if (free.length < 2) return;
      const cell = async (k) => (await p.locator(`.fx-ratio[data-conc="${k}"]`).innerText()).replace(/\s+/g, ' ');
      if (!/measuring/.test(await cell(free[0])) || /queued/.test(await cell(free[0]))) throw new Error('a load with its GPU says measuring');
      if (!/queued/.test(await cell(free[1])) || !/waiting for a GPU/.test(await cell(free[1])) || /measuring/.test(await cell(free[1]))) throw new Error('a load waiting for its GPU says queued');
    } },
    // Insights (/insights, docs/app_ia.md jobs 6 and 10): the launch endpoint's last day as the gateway metered it, the
    // hero number the request count, TTFT only from answers that carry a token time, one bar per hour; capacity said
    // plainly when this server has no lease reader
    { name: 'insights', path: '/insights', wait: '#traffic', act: async (p) => {
      let snap;   // the lease log moves by the second: the page and this check read one snapshot of it
      await p.route('**/api/app/capacity*', async (r) => { if (snap === undefined) { const res = await r.fetch(); snap = res.ok() ? await res.json() : null; }
        await r.fulfill(snap ? { status: 200, contentType: 'application/json', body: JSON.stringify(snap) } : { status: 404, body: '' }); });
      await p.reload(); await p.locator('#capacity').waitFor({ timeout: 30000 });
      const d = await p.evaluate(async () => (await (await fetch('/api/app/insights')).json()));
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Settings' }).count() !== 1) throw new Error('Insights sits under Settings: the Settings nav link marks the page');
      const hero = (await p.locator('#traffic').innerText()).replace(/\s+/g, ' ');
      if (d.traffic.error) { if (!hero.includes('could not be read')) throw new Error('an unreadable meter is said'); return; }
      const s = d.traffic.total;
      if (!hero.includes(s.requests.toLocaleString('en-US'))) throw new Error('the hero number is the request count');
      if (!s.ttft_n && !/not metered yet/.test(hero)) throw new Error('TTFT without token times is said as not metered, never the first byte');
      if (d.traffic.hours.length && await p.locator('.fx-hour').count() !== (d.traffic.window_h ?? 24)) throw new Error('one slot per hour of the window, so the axis is time');
      if (await p.locator('.fx-hour:not(.is-empty)').count() !== d.traffic.hours.filter((x) => x.requests).length) throw new Error('one bar per hour with requests');
      const cap = snap;
      if (!cap && !/Not available on this server yet/.test(await p.locator('#capacity').innerText())) throw new Error('no capacity reader is said');
      if (cap?.now) {   // the lease log as arc/capacity.py reads it: one row per held lease and per want, in the queue's order
        if (await p.locator('#capacity li[data-lease]').count() !== cap.now.held.length) throw new Error('one row per held lease');
        const order = await p.locator('#capacity li[data-want]').evaluateAll((els) => els.map((e) => e.dataset.want));
        if (JSON.stringify(order) !== JSON.stringify(cap.queue.map((x) => x.id))) throw new Error('the waiting list in the lease system\u2019s order');
        if (!(await p.locator('#capacity .fx-cap').innerText()).includes(`${cap.now.in_use} of ${cap.now.cap} GPUs in use`)) throw new Error('GPUs in use of the cap'); }
      const reading = await p.evaluate(() => { const m = document.querySelector('.fx').cloneNode(true); m.querySelectorAll('details').forEach((x) => x.remove()); return m.innerText; });
      if (/runs\/|\.jsonl|state\//.test(reading)) throw new Error('a file path in the reading text');
    } },
    // New run in the design language (/launch, docs/app_ia.md job 1): the launcher's own preview beside the form, a
    // start that says what it spends, then the run's page. The launcher's preview and create are fixtures here: no run
    // is created and nothing is spent.
    { name: 'launch-new-run', path: '/launch', wait: '.fx-form', allowNet: true, act: async (p) => {   // the fixture run has no page data: its 404 is expected
      const sent = [];
      await p.route('**/api/v1/preview', (r) => { sent.push({ kind: 'preview', b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ spec: {}, would_refuse: false, usd_per_h: 4.99, budget_hours: 20.04,
          feasibility: { fits: true, verdict: 'fits: 16 GB of weights on one 141 GB GPU', weights_gb: 16, per_gpu_weights_gb: 16, max_context: 1200000 },
          queue: { queues: true, reasons: ['8 GPUs in use'], operator_queue_limit: 8 } }) }); });
      await p.route('**/api/v1/runs', (r) => { if (r.request().method() !== 'POST') return r.fallback(); sent.push({ kind: 'create', b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify({ id: 'fixture-run-0000', status: 'running' }) }); });
      // only what the backend runs is a choice: the fixed benchmark's reference is vLLM (arc/fixed_bench_run.py), and a GPU
      // type the operator cannot provision (/v1/hardware launchable false) is shown disabled, "not available yet"
      const hw = await p.evaluate(async () => (await (await fetch('/api/v1/hardware')).json()));
      for (const g of hw.gpus) { const b = p.locator(`[aria-label="GPU type"] button[data-value="${g.type}"]`);
        if ((await b.isDisabled()) !== (g.launchable === false)) throw new Error(`${g.type}: offered exactly when the operator can run it`); }
      if (!(await p.locator('[aria-label="Reference engine"] button[data-value="sglang"]').isDisabled())) throw new Error('SGLang is not a choice until the fixed benchmark runs it');
      await p.locator('input[aria-label="Model"]').fill('org/fixture-model');
      await p.waitForFunction(() => /Fits on 1×/.test(document.querySelector('.fx-launch-side')?.textContent ?? ''), null, { timeout: 10000 });
      const side = await p.locator('.fx-launch-side').innerText();
      if (!/\$4\.99 per hour; the budget lasts 20\.04 hours/.test(side) || !/will wait: 8 GPUs in use/.test(side)) throw new Error(`the launcher's preview in words: ${side}`);
      await p.locator('.fx-stage-pick button[data-stage="v1"]').click();
      await p.locator('.fx-form-go .fx-btn', { hasText: 'Start run' }).click();
      await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
      if (!/spends up to \$100 \(\$4\.99 per hour\)/.test(await p.locator('.fx-sheet').innerText())) throw new Error('the start says what it spends');
      await p.locator('.fx-sheet .fx-btn', { hasText: 'Start run' }).click();
      await p.waitForURL('**/run/fixture-run-0000', { timeout: 10000 });
      const c = sent.find((x) => x.kind === 'create')?.b;
      if (!c || c.model !== 'org/fixture-model' || c.stage !== 'v1' || c.reference !== 'vllm' || c.dry_run !== false || c.hardware?.count !== 1) throw new Error(`the spec sent: ${JSON.stringify(c)}`);
    } },
    // Alerts (/alerts, docs/app_ia.md job 9): what fires, every rule with whether it watches and why not, where alerts go.
    // The owner's writes are answered by fixtures here: no rule or destination is changed.
    // an open correctness finding fires at the top of Alerts (the lead, Dec 4: one read "Nothing firing"); planted here
    { name: 'alerts-finding', path: '/alerts', wait: '#rules', act: async (p) => {
      await p.route('**/api/app/alerts', async (r) => { if (r.request().method() !== 'GET') return r.fallback(); const res = await r.fetch(); const a = await res.json();
        a.open_findings = [{ subject: 'launch-x:release:rel-planted', line: 'launch-x', scope: 'release:rel-planted', since: '2026-12-04T07:53:29-0800', summary: 's', value: 2,
          evidence: [{ run: 'launch-x', stream: 'alerts', record: 1, t: '2026-12-04T07:53:29-0800', title: 'first' }, { run: 'launch-x', stream: 'alerts', record: 2, t: '2026-12-04T08:11:00-0800', title: 'Planted: the decode path is off' }] }];
        a.current = a.current.filter((s) => s.state !== 'firing');
        await r.fulfill({ response: res, json: a }); });
      await p.reload(); await p.locator('#firing').waitFor({ timeout: 20000 });
      const hero = (await p.locator('#firing').innerText()).replace(/\s+/g, ' ');
      if (!/1 firing/.test(hero) || !/A served version’s replies can differ from the model’s/.test(hero) || !/Planted: the decode path is off/.test(hero) || !/open since Dec 4/.test(hero)) throw new Error(`the finding at the top: ${hero}`);
      if (/runs\//.test(hero.replace(/Sources.*$/, ''))) throw new Error('record paths stay in Sources');
    } },
    { name: 'alerts', path: '/alerts', wait: '#rules', act: async (p) => {
      const a = await p.evaluate(async () => (await (await fetch('/api/app/alerts')).json()));
      if (await p.locator('#firing li[data-finding]').count() !== (a.open_findings ?? []).length) throw new Error('one row per open finding');
      if (/built in/.test(await p.locator('#rules').innerText())) throw new Error('"built in" says nothing');
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Settings' }).count() !== 1) throw new Error('Alerts sits under Settings: the Settings nav link marks the page');
      const hero = await p.locator('#firing').innerText();
      const nFiring = a.current.filter((s) => s.state === 'firing' && !(s.alert === 'quality_open' && (a.open_findings ?? []).some((f) => f.subject === s.subject))).length + (a.open_findings ?? []).length;
      if (/Nothing firing/.test(hero) !== (nFiring === 0) || (nFiring && !hero.includes(`${nFiring} firing`))) throw new Error('the count fires exactly as recorded, open findings included');
      if (await p.locator('#rules li[data-rule]').count() !== a.rules.length) throw new Error('one row per rule');
      for (const r of a.rules.filter((x) => !x.active && x.enabled)) {
        const t = await p.locator(`#rules li[data-rule="${r.id}"]`).innerText();
        if (!t.includes(r.inactive_because ?? 'inactive')) throw new Error(`${r.id}: a waiting rule says why`); }
      // a target is offered only where a rule has a threshold; an event rule (a gate failing, a run halting) has none
      for (const r of a.rules) { const has = ['latency_p95', 'error_rate', 'cost_per_1m', 'run_stalled', 'lease_stuck'].includes(r.alert);
        if (has !== !!(await p.locator(`#rules li[data-rule="${r.id}"] .fx-btn`, { hasText: /Set target|Change/ }).count())) throw new Error(`${r.id}: a target only where the rule has a threshold`);
        if (/^[a-z]+(_[a-z]+)+$/.test((await p.locator(`#rules li[data-rule="${r.id}"] .fx-ver-n`).innerText()).split('\n')[0].replace(/ /g, '_'))) throw new Error(`${r.id}: named in words, not by its kind`); }
      const sent = [];
      await p.route('**/api/app/alerts', (r) => { if (r.request().method() !== 'POST') return r.fallback(); sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: '{"ok": true}' }); });
      await p.route('**/api/app/notifications', (r) => { if (r.request().method() !== 'POST') return r.fallback(); sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ id: 'sub-fixture', secret: 'fixture-secret-0000' }) }); });
      const lat = a.rules.find((x) => x.alert === 'latency_p95');
      if (lat) {
        const row = p.locator(`#rules li[data-rule="${lat.id}"]`);
        await row.locator('.fx-btn', { hasText: /Set target|Change/ }).first().click();
        await row.locator('input[type="number"]').fill('2.5'); await row.locator('input[aria-label="Why"]').fill('a p95 target');
        await row.locator('.fx-act-form .fx-btn', { hasText: /Set target|Change/ }).click();
        await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
        await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester'); await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token');
        await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click();
        await p.waitForFunction(() => /Set\. The next check uses it\./.test(document.querySelector('#rules')?.textContent ?? ''), null, { timeout: 5000 });
        const b = sent[0]?.b;
        if (!b || b.id !== lat.id || b.target !== 2.5 || b.by !== 'tester' || sent[0].h['x-arc-operator-token'] !== 'not-a-real-token') throw new Error(`the rule write: ${JSON.stringify(b)}`);
      }
      await p.locator('#notifications .fx-btn', { hasText: 'Add destination' }).first().click();
      await p.locator('#notifications input[aria-label="Address"]').fill('https://example.invalid/hook');
      await p.locator('#notifications input[aria-label="Why"]').last().fill('the on-call channel');
      await p.locator('#notifications .fx-act-form .fx-btn', { hasText: 'Add destination' }).click();
      if (!lat) { await p.locator('.fx-sheet').waitFor({ timeout: 5000 }); await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester');
        await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token'); await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click(); }
      await p.waitForFunction(() => /fixture-secret-0000/.test(document.querySelector('#notifications')?.textContent ?? ''), null, { timeout: 5000 });
      const n = sent[sent.length - 1].b;
      if (n.url !== 'https://example.invalid/hook' || !Array.isArray(n.events) || n.channel !== 'webhook') throw new Error(`the destination write: ${JSON.stringify(n)}`);
      if (!/Shown once/.test(await p.locator('#notifications').innerText())) throw new Error('the signing secret is shown once');
    } },
    // Compare two settings (/models/:slug/compare, docs/app_ia.md job 13): one row per load of the sweep, each side
    // against the reference, "not measured" where a side has no load (never filled in), the ratio of the two only where
    // both are measured, and one row per configuration switch that differs
    { name: 'model-compare', path: '/models/inkling-2-mini/compare?a=release-farfa-fsl&b=release-farfa-fsl-tier', wait: '#loads', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/models/inkling-2-mini/compare?a=release-farfa-fsl&b=release-farfa-fsl-tier')).json()));
      if (await p.locator('.fx-tabs a[aria-current="page"]', { hasText: 'Compare' }).count() !== 1) throw new Error('the Compare tab marks the page');
      if (await p.locator('.fx-cmp-load').count() !== d.loads.length) throw new Error('one row per load of the sweep');
      for (const l of d.loads) {
        const row = (await p.locator(`.fx-cmp-load[data-users="${l.users}"]`).innerText()).replace(/\s+/g, ' ');
        const missing = ['a', 'b', 'reference'].filter((k) => !l[k]).length;
        if ((row.match(/not measured/g) ?? []).length !== missing) throw new Error(`${l.users} users: "not measured" for each side without a load`);
        if (l.b_over_a != null && !row.includes(`${l.b_over_a.toFixed(2)}×`) && !row.includes(`${l.b_over_a}×`)) throw new Error(`${l.users} users: the ratio of the two`);
        if (l.b_over_a == null && /×$/.test(row.trim()) && !(l.ratio_a != null || l.ratio_b != null)) throw new Error(`${l.users} users: a ratio without both`); }
      if (await p.locator('#config tbody tr').count() !== d.config_diff.length) throw new Error('one row per switch that differs');
      for (const s of [d.a, d.b]) if (!(await p.locator('#sides').innerText()).includes(s.label)) throw new Error('each side by its label');
      const reading = await p.evaluate(() => { const m = document.querySelector('.fx').cloneNode(true); m.querySelectorAll('details, .fx-table').forEach((x) => x.remove()); return m.innerText; });
      if (/runs\/|\.jsonl/.test(reading)) throw new Error('a file path in the reading text');
    } },
    // the Models list says every load measured on both engines, slower and faster as measured (the owner, Dec 4: a
    // '32% faster' that held at 16 users only), and an open correctness finding
    { name: 'models-home-per-load', path: '/models', wait: '.fx-home-row', act: async (p) => {
      const ms = (await p.evaluate(async () => (await (await fetch('/api/app/models')).json()).models));
      for (const m of ms) {
        const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/results`)).json()), m.slug);
        const t = (await p.locator(`.fx-home-row[data-slug="${m.slug}"] .fx-home-s`).innerText()).replace(/\s+/g, ' ');
        const c = d.comparison[0];
        const best = [...d.candidates].filter((x) => !c || x.conc === c.conc).sort((a, b) => Number(b.launch_rule.launchable) - Number(a.launch_rule.launchable)
          || Number(b.quality.some((q) => /^(\d+) of \1 pass$/.test(q.value) && /own serving config/.test(q.config ?? ''))) - Number(a.quality.some((q) => /^(\d+) of \1 pass$/.test(q.value) && /own serving config/.test(q.config ?? '')))
          || (b.rows.find((r) => r.key === 'tput_per_gpu')?.ours ?? 0) - (a.rows.find((r) => r.key === 'tput_per_gpu')?.ours ?? 0))[0];
        const loads = (best?.launch_rule.loads ?? []).filter((l) => l.ok != null);
        if (loads.some((l) => !l.ok) && !/Slower than vLLM at/.test(t)) throw new Error(`${m.slug}: the measured losses are said: ${t}`);
        if (loads.some((l) => l.ok) && loads.some((l) => !l.ok) && !/faster at/.test(t)) throw new Error(`${m.slug}: the wins are said with their loads: ${t}`);
        if (/% faster than vLLM\.?$/.test(t)) throw new Error(`${m.slug}: one load's ratio stands for all`);
        if ((d.findings ?? []).length && !/correctness finding is open/.test(t)) throw new Error(`${m.slug}: an open finding is said`); }
    } },
    // the research view (/models/:slug, and the landing page): the goal, ours against vLLM at each load from the records
    // (the ratio where both are measured, measuring or not measured otherwise, never filled in), what is being tested,
    // the experiment log with sources behind Details, and exactly what blocks shipping; no cost card or provider prices
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `research-${slug}`, path: `/models/${slug}/research/v1`, wait: '#goal', act: async (p) => {
      const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/research`)).json()), slug);
      if (!(await p.locator('#goal h1').innerText()).includes(d.goal.sentence.replace(/\.$/, ''))) throw new Error('the goal in one sentence');
      for (const r of d.loads.rows) {
        const t = await p.locator(`.fx-standc-col[data-users="${r.users}"] .fx-standc-r`).innerText();
        if (r.ratio != null ? !t.includes(`${r.ratio.toFixed(2)}×`) : /×/.test(t)) throw new Error(`${r.users} users: the measured ratio, never filled in: ${t}`); }
      if (await p.locator('.fx-log-i').count() !== Math.min(30, d.experiments.items.length)) throw new Error('one entry per experiment, newest first');
      const ship = await p.locator('#ship').innerText();
      if (d.ship.launchable !== /Ready to deploy/.test(ship)) throw new Error('ship says ready exactly when the launch rule and quality allow');
      for (const b of d.ship.blockers) if (!ship.includes(b.what)) throw new Error(`a blocker is said: ${b.what}`);
      // the speed of light: one row per bound of our layout, measured against it where measured, never a gap without both
      const sl = d.speed_of_light;
      if (sl?.rows.length) { const mine = sl.rows.filter((r) => r.ours);
        if (await p.locator('[id="v0.5"] > .fx-sol-l .fx-sol li').count() !== mine.length) throw new Error('one row per bound of our layout');
        for (const r of mine.filter((x) => x.measured_ms != null && x.gap_x != null)) {
          // rows of the same phase, load and prompt size (prompt chunks) share their attributes: one of them is this bound
          const ts = await p.locator(`[id="v0.5"] > .fx-sol-l .fx-sol li[data-phase="${r.phase}"][data-users="${r.users ?? ''}"][data-tokens="${r.prompt_tokens ?? ''}"]`).allInnerTexts();
          if (!ts.some((t) => /from the hardware's limit/.test(t) && t.includes(r.binds))) throw new Error(`a measured bound says its limit and gap: ${ts.join(' | ')}`); } }
      const reading = await p.evaluate(() => { const m = document.querySelector('.fx').cloneNode(true); m.querySelectorAll('details').forEach((x) => x.remove()); return m.innerText; });
      if (/not a price|What others charge|settings measured|runs\/|\.jsonl/.test(reading)) throw new Error('no cost card, provider prices, counts or paths in the reading text');
    } })),
    // the landing page is your workspace: what only you can do, one card per model (a plain status, the one next action),
    // what runs now; every card's numbers are the research view's
    { name: 'home-workspace', path: '/home/v1', wait: '#models .fx-card', act: async (p) => {
      const ms = (await p.evaluate(async () => (await (await fetch('/api/app/models')).json()).models));
      if (await p.locator('#models .fx-card').count() !== ms.length) throw new Error('one card per model');
      for (const m of ms) {
        const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/research`)).json()), m.slug);
        const t = (await p.locator(`.fx-card[data-slug="${m.slug}"]`).innerText()).replace(/\s+/g, ' ');
        if (d.loads.worst && d.loads.worst.ratio < 1 && !t.includes(`${d.loads.worst.ratio.toFixed(2)}×`)) throw new Error(`${m.slug}: the furthest-behind load is said`);
        if (await p.locator(`.fx-card[data-slug="${m.slug}"] .fx-card-a a`).count() < 2) throw new Error(`${m.slug}: the next action and the research`); }
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Home' }).count() !== 1) throw new Error('the Home nav link marks the page');
      if (await p.locator('#home a[href="/launch"]').count() !== 1) throw new Error('Launch a model is the primary action');
      const reading = await p.evaluate(() => document.querySelector('.fx').innerText);
      if (/no driver|\blease\b|Modal call|runs\/|\.jsonl|rel-[0-9a-f]{6}/.test(reading)) throw new Error('no internal words on Home');   // "release" is a word, "lease" is not
    } },
    // each load's time breakdown is the setting the page's per-load numbers use (the owner, Dec 4: an old losing setting's
    // breakdown under a winning headline); other settings only behind 'Other settings'
    { name: 'accounting-matches-headline', path: '/next/runs/inkling-2-mini-h200x1-1203', wait: '.nx-stage', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203/stages')).json()));
      await p.waitForTimeout(2000);
      const want = new Map();
      for (const x of (d.fixed_points ?? []).filter((x) => x.role === 'ours')) for (const pt of x.points ?? [x]) {
        const c = pt.conc ?? x.conc, t = x.t ?? 0; if (c != null && (!want.has(c) || t >= want.get(c).t)) want.set(c, { s: x.setting ?? (x.source ?? {}).setting, t }); }
      for (const el of await p.locator('.nx-acct > .nx-acct-load').all()) {
        const ld = Number(await el.getAttribute('data-load')); const w = want.get(ld)?.s; if (!w) continue;
        const t = await el.innerText();
        if (!t.includes(`setting ${w}`)) throw new Error(`${ld} users: the breakdown is setting ${w}'s, the one the page's numbers use: ${t.slice(0, 120)}`); }
    } },
    // a run in the design language (/run/:id): its state in one sentence, its stages with each one's answer, communication on
    // a multi-GPU run (from the comm accounting's records, or saying it is not recorded), sources one tap away
    ...['inkling-2-mini-h200x1-1204-013634', 'deepseek-v4-1-flash-h200x4-1203-143750'].map((rid) => ({ name: `run-page-${rid.split('-')[0]}`, path: `/run/${rid}/v1`, wait: '.fx-hero', act: async (p) => {
      const d = await p.evaluate(async (r) => { const x = await fetch(`/api/app/runs/${r}/stages`); return x.ok ? x.json() : null; }, rid);
      if (!d) return;
      if (await p.locator('.fx-stage').count() !== d.stages.length) throw new Error('every stage is shown');
      const multi = d.meta.hardware.count > 1;
      if (multi !== !!(await p.locator('#comm').count())) throw new Error('communication only on a multi-GPU run');
      if (multi) { const cm = await p.evaluate(async (r) => (await (await fetch(`/api/app/runs/${r}/comm`)).json()), rid);
        if (!cm.windows.length && !(await p.locator('#comm').innerText()).includes(cm.why ?? 'Not recorded')) throw new Error('no accounting must say so');
        if (cm.windows.length && await p.locator('#comm .fx-comm').count() !== cm.windows.length) throw new Error('one block per recorded window'); }
      const ag = await p.evaluate(async (r) => { const x = await fetch(`/api/app/runs/${r}/agents`); return x.ok ? x.json() : null; }, rid);
      if (ag && await p.locator('#agents .fx-agent').count() !== ag.agents.length) throw new Error('one row per agent');
      if (ag?.agents.length && (await p.locator('#agents .fx-agent').first().getAttribute('data-agent')) !== ag.agents[0].id) throw new Error('running agents first, as the records order them');
      await p.locator('#intercept .fx-btn, #intercept .fx-small, #intercept .fx-sub').first().waitFor({ timeout: 15000 });
      if (d.end?.text) { await p.waitForFunction(() => /has ended/.test(document.querySelector('#intercept')?.textContent ?? ''), null, { timeout: 15000 });
        if (await p.locator('#intercept .fx-btn', { hasText: /^(Pause|Resume)$/ }).count()) throw new Error('an ended run offers no pause'); }
      if (ag && await p.locator('#agents .fx-agent:not(.is-running) .fx-agent-l').count() !== ag.agents.filter((a) => a.state !== 'running' && (a.ended || a.last)).length) throw new Error('a finished agent shows when it ended, its report one tap away');
      // a working agent's last action is quoted as it ran (a command, a file it edited): a live line, not reading text
      const reading = await p.evaluate(() => { const m = document.querySelector('.fx').cloneNode(true); m.querySelectorAll('details, .fx-agent.is-running .fx-agent-l').forEach((x) => x.remove()); return m.innerText; });
      if (/runs\/|\.jsonl|\.json\b/.test(reading)) throw new Error('a file path in the reading text');
    } })),
    // the run's controls (docs/app_ia.md job 3): pause, a note, a proposal to approve or veto, each through the operator
    // sign-in; the run's steering route is answered by fixtures here, so nothing reaches a real run
    { name: 'run-page-steer', path: '/run/inkling-2-mini-h200x1-1204-013634/v1', wait: '.fx-hero', act: async (p) => {
      const sent = [];
      const state = { proposals: [{ id: 'p-1', type: 'plan', status: 'proposed', content: { label: 'Serve on one H200 with the fused kernel' }, rationale: 'the fastest config at the SLO',
        window: { until: Date.now() / 1000 + 3600 } }], paused: false, pending: [], orchestrator_alive: true, refused: [] };
      await p.route('**/api/app/runs/*/stages', async (r) => { const res = await r.fetch(); const d = await res.json(); d.end = null; await r.fulfill({ response: res, json: d }); });   // as if still running
      await p.route('**/api/app/runs/*/steer', (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(state) }));
      await p.route('**/api/app/runs/*/steer/run', (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ status: 'running', phases: [], created: Date.now() / 1000 }) }));
      await p.route('**/api/app/runs/*/steer/*', (r) => { if (r.request().method() !== 'POST') return r.fallback();
        sent.push({ url: r.request().url(), h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, pending: true }) }); });
      await p.route('**/api/app/runs/*/steer/proposals/*/*', (r) => { sent.push({ url: r.request().url(), h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, pending: true }) }); });
      await p.reload(); await p.locator('#intercept .fx-prop').waitFor({ timeout: 15000 });
      if (!/Serve on one H200 with the fused kernel/.test(await p.locator('#intercept').innerText())) throw new Error('a proposal waiting for review is shown');
      await p.locator('#intercept .fx-btn', { hasText: 'Pause' }).click();
      await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
      await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester');
      await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token');
      await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click();
      await p.waitForFunction(() => /Pause sent/.test(document.querySelector('#intercept')?.textContent ?? ''), null, { timeout: 5000 });
      await p.locator('#intercept textarea').fill('try the fused kernel first');
      await p.locator('#intercept .fx-btn', { hasText: 'Send note' }).click();
      await p.waitForFunction(() => /Note sent/.test(document.querySelector('#intercept')?.textContent ?? ''), null, { timeout: 5000 });
      await p.locator('#intercept .fx-prop .fx-btn', { hasText: 'Veto' }).click();
      await p.waitForFunction(() => /Vetoed/.test(document.querySelector('#intercept')?.textContent ?? ''), null, { timeout: 5000 });
      const paths = sent.map((x) => new URL(x.url).pathname.split('/steer/')[1]);
      if (JSON.stringify(paths) !== JSON.stringify(['pause', 'nudge', 'proposals/p-1/veto'])) throw new Error(`the requests: ${paths}`);
      if (sent.some((x) => x.h['x-arc-operator-token'] !== 'not-a-real-token' || x.b.by !== 'tester')) throw new Error('every request carries the sign-in');
      if (sent[1].b.text !== 'try the fused kernel first') throw new Error('the note is sent as written');
    } },
    // ---- the approved v2 app (docs/mockups/app-v2-mockup.html): every number from the records, internal words only behind Details
    // Screen 1, Home: the landing page; one card per model with one status sentence that names the worst load's measured
    // ratio; jobs in plain words (never a run label), each with its own why; the owner's command said once
    { name: 'v2-home', path: '/', wait: '.v2 h1', act: async (p) => {
      if (new URL(p.url()).pathname !== '/home') throw new Error(`the landing page is Home: ${p.url()}`);
      const ms = (await p.evaluate(async () => (await (await fetch('/api/app/models')).json()).models));
      await p.locator('.v2 .card[data-slug]').first().waitFor({ timeout: 20000 });
      if (await p.locator('.v2 .card[data-slug]').count() !== ms.length) throw new Error('one card per model');
      for (const m of ms) {
        const d = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/research`)).json()), m.slug);
        const t = (await p.locator(`.v2 .card[data-slug="${m.slug}"] .sub`).innerText()).replace(/\s+/g, ' ');
        if ((t.match(/\./g) ?? []).length > 6) throw new Error(`${m.slug}: one status sentence, not a run-on: ${t}`);
        const w = d.loads.worst;
        if (w && w.ratio < 1 && !t.includes(w.ratio.toFixed(2))) throw new Error(`${m.slug}: the furthest-behind load's ratio is said: ${t}`); }
      const jobs = await p.locator('.v2 section table tbody tr td:first-child').allInnerTexts();
      for (const j of jobs) if (/[a-z0-9]+-[a-z0-9]+-[a-z0-9]+-\d{4}|_|\b[0-9a-f]{8,}\b/.test(j)) throw new Error(`a job named by its raw label: ${j}`);
      const whys = await p.locator('.v2 section table tbody tr td:nth-child(3)').allInnerTexts();
      if (whys.length > 2 && new Set(whys).size === 1 && jobs.some((x) => /^Benchmark/.test(x)) && jobs.some((x) => !/^Benchmark/.test(x))) throw new Error('each kind of job says its own why');
      const cmds = await p.locator('.v2 code, .v2 pre').allInnerTexts();
      for (const c of new Set(cmds)) if (cmds.filter((x) => x === c).length > 1) throw new Error(`a command is said once: ${c}`);
      const reading = await p.evaluate(() => { const m = document.querySelector('.v2').cloneNode(true); m.querySelectorAll('details, code, pre').forEach((x) => x.remove()); return m.innerText; });
      if (/\blease\b|Modal call|runs\/|\.jsonl|rel-[0-9a-f]{6}|\bdriver\b/.test(reading)) throw new Error('no internal words on Home');
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Home' }).count() !== 1) throw new Error('the Home nav link marks the page');
    } },
    // Screens 2 and 3, a model's research by stages: the goal loads' bars and table from the records (the ratio where both
    // are measured, "not measured" otherwise), quality in one line, correctness from its record's before and after, the
    // lanes' ranked levers, and the ship verdict with its blockers
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `v2-research-${slug}`, path: `/models/${slug}`, wait: '#s-v0', act: async (p) => {
      const m = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/research`)).json()), slug);
      const rows = m.loads.rows;
      const tr = p.locator('#s-v0 > table > tbody > tr');
      if (await tr.count() !== rows.length) throw new Error('one row per goal load');
      for (const [i, r] of rows.entries()) {
        const t = (await tr.nth(i).innerText()).replace(/\s+/g, ' ');
        if (!t.startsWith(String(r.users))) throw new Error(`row ${i}: the load first: ${t}`);
        if (r.ratio != null ? !t.includes(`${r.ratio.toFixed(2)}×`) : /\d×/.test(t)) throw new Error(`${r.users} users: the measured ratio, never filled in: ${t}`);
        if (r.ours?.tok_s_per_gpu == null && !(r.measuring ? /measuring/ : /not measured/).test(t)) throw new Error(`${r.users} users: no load of this setting reads "${r.measuring ? 'measuring' : 'not measured'}": ${t}`); }
      // one setting at every load, and every column of a row from that one load record (the lead, Dec 4: a row mixed the
      // pre-fix loads' throughput with the fixed engine's latency)
      const res = await p.evaluate(async (s) => (await (await fetch(`/api/app/models/${s}/results`)).json()), slug);
      const settings = new Set(rows.filter((r) => r.ours).map((r) => r.ours.setting));
      if (settings.size > 1) throw new Error(`one setting at every load: ${[...settings]}`);
      for (const [i, r] of rows.entries()) {
        if (!r.ours) continue;
        const c = res.candidates.find((x) => x.setting === r.ours.setting && x.conc === r.users);
        const cm = Object.fromEntries((c?.rows ?? []).map((x) => [x.key, x]));
        if (!c || cm.tput_per_gpu?.ours !== r.ours.tok_s_per_gpu) throw new Error(`${r.users} users: the throughput is the setting's own load record`);
        for (const k of ['p50_ttft', 'p50_itl', 'acceptance_length']) { const v = cm[k]?.ours;
          if (r.metrics?.[k]?.ours !== v) throw new Error(`${r.users} users: ${k} is the same record's`);
          if ((await tr.nth(i).locator(`td[data-k="${k}"]`).getAttribute('data-ours')) !== String(v ?? '')) throw new Error(`${r.users} users: the ${k} cell shows the row's record`); } }
      if ((m.loads.other_settings ?? []).length && await p.locator('#other-settings tbody tr').count() !== m.loads.other_settings.length) throw new Error('every other setting behind Other settings');
      const cards = await p.locator('#s-v1 .card h3', { hasText: 'reply step' }).count();
      if (cards !== (m.scenarios ?? []).length) throw new Error(`one profile card per recorded scenario: ${cards} of ${(m.scenarios ?? []).length}`);
      const c = m.correctness;
      if (c?.before_after?.length) { const t = await p.locator('section', { hasText: 'Correctness' }).last().innerText();
        for (const x of c.before_after) if (!t.includes(String(x.before)) || !t.includes(String(x.after))) throw new Error(`correctness: ${x.measure} before and after as recorded`); }
      const plan = m.plan?.levers ?? [];
      if (plan.length) { const names = await p.locator('#s-v1 table').last().locator('tbody tr td:nth-child(2) b').allInnerTexts();
        if (JSON.stringify(names) !== JSON.stringify(plan.map((l) => l.lever.split(': ')[0]))) throw new Error(`the levers in the records' rank order: ${names}`); }
      const ship = await p.locator('#s-ship').innerText();
      if (!!m.ship.launchable !== /Ready to deploy/.test(ship)) throw new Error('ship says ready exactly when the launch rule and quality allow');
      const reading = await p.evaluate(() => { const x = document.querySelector('.v2').cloneNode(true); x.querySelectorAll('details').forEach((d) => d.remove()); return x.innerText; });
      if (/not a price|What others charge|settings measured|runs\/|\.jsonl|\blease\b/.test(reading)) throw new Error('no cost card, prices, counts, paths or plumbing in the reading text');
    } })),
    // Screen 2b, the roofline: one dot per operation of the chosen step that has measured time, calculated math and bytes,
    // and is not above its roof; every operation in the table, the ones above the roof flagged; another step redraws both
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `v2-roofline-${slug}`, path: `/models/${slug}/roofline`, wait: '#ops-table', act: async (p) => {
      const r = await p.evaluate(async (s) => (await (await fetch(`/api/app/research/${s}`)).json()), slug);
      const steps = (r.roofline?.ops?.steps ?? []).filter((x) => x.flops && x.bytes && (x.ops ?? []).length);
      const check = async (st) => {
        const ops = st.ops;
        if (await p.locator('#ops-table tbody tr').count() !== ops.length) throw new Error(`${st.id}: one row per operation`);
        const dots = ops.filter((o) => o.ms != null && o.bytes && o.flops && !o.above_roof && o.achieved_tflops).length;
        if (await p.locator('#roofline-chart circle[data-op]').count() !== dots) throw new Error(`${st.id}: one dot per plotted operation`);
        for (const o of ops.filter((x) => x.above_roof)) if (!/above the roof/.test(await p.locator(`#ops-table tr[data-op="${o.op}"]`).innerText())) throw new Error(`${o.op}: above its roof is flagged`); };
      if (!steps.length) return;
      const first = await p.locator('#step-picker .btn.primary').getAttribute('data-step');
      await check(steps.find((x) => x.id === first));
      const other = steps.find((x) => x.id !== first);
      if (other) { await p.locator(`#step-picker .btn[data-step="${other.id}"]`).click(); await p.waitForTimeout(200); await check(other); }
      for (const t of ['memory', 'BF16', 'ridge']) if (!(await p.locator('#roofline-chart').innerHTML()).includes(t)) throw new Error(`the chart names the ${t} roof`);
    } })),
    // Screen 4, a run: its state as the timeline says it, the timeline's newest lines, and Add a measurement through the
    // operator sign-in; the jobs route is answered here, so nothing reaches the run
    { name: 'v2-run', path: '/run/deepseek-v4-1-flash-h200x4-1204-060603', wait: '#timeline', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/deepseek-v4-1-flash-h200x4-1204-060603/timeline')).json()));
      if ((await p.locator('#run-state').innerText()) !== d.state) throw new Error('the state is the timeline’s');
      if (await p.locator('#timeline > li').count() !== Math.min(14, d.entries.length)) throw new Error('the newest lines, the earlier ones behind a toggle');
      const lines = await p.locator('#timeline > li > div > b').allInnerTexts();
      if (JSON.stringify(lines) !== JSON.stringify(d.entries.slice(-14).map((e) => e.title))) throw new Error('the lines in the records’ order');
      const sent = [];
      await p.route('**/api/v1/runs/*/jobs', (r) => { sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, tag: 'op9-profile', orchestrator_alive: true }) }); });
      if (!await p.locator('#add-measurement select').count()) return;   // a run with no earlier request offers none
      await p.locator('#add-measurement input[aria-label="Why"]').fill('does the layout gain hold at 16 users');
      await p.locator('#add-measurement .btn', { hasText: 'Add measurement' }).click();
      await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
      await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester');
      await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token');
      await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click();
      await p.waitForFunction(() => /^Added\./.test(document.querySelector('#run-msg')?.textContent ?? ''), null, { timeout: 5000 });
      if (sent.length !== 1) throw new Error(`one request: ${sent.length}`);
      const b = sent[0].b;
      if (sent[0].h['x-arc-operator-token'] !== 'not-a-real-token' || b.by !== 'tester' || b.why !== 'does the layout gain hold at 16 users' || b.job !== 'profile' || !b.params) throw new Error(`the request carries the sign-in, the job and why: ${JSON.stringify(b).slice(0, 200)}`);
      if (b.prediction && !(b.prediction.metric === 'step_ms_p50' && b.prediction.band[0] <= b.prediction.band[1])) throw new Error('a prediction with its band, low first');
    } },
    // Screen 5 and the rest: the deployment's playground and API, Deployments and Settings, each marking its nav link
    { name: 'v2-deployment', path: '/models/inkling-2-mini/deployment', wait: '.v2 h1', act: async (p) => {
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Deployments' }).count() !== 1) throw new Error('the Deployments nav link marks the page');
      const t = await p.locator('.v2').innerText();
      if (/sk-[A-Za-z0-9]{16,}|arc_[A-Za-z0-9]{20,}/.test(t)) throw new Error('no key on the page');
    } },
    { name: 'v2-deployments', path: '/deployments', wait: '.v2 h1' },
    { name: 'v2-settings', path: '/settings', wait: '.v2 h1', act: async (p) => {
      if (await p.locator('.nav a[aria-current="page"]', { hasText: 'Settings' }).count() !== 1) throw new Error('the Settings nav link marks the page');
    } },
    // Deployments (/models/:slug/deployments, docs/app_ia.md job 5): what serves now from the launch records, every
    // version with where it is, keys by name and id only (never a key), usage per key and day from the meter, the price;
    // no file path or record number in the reading text
    ...['inkling-2-mini', 'deepseek-v4.1-flash'].map((slug) => ({ name: `model-deployments-${slug}`, path: `/models/${slug}/deployments`, wait: '.fx-dep-hero', act: async (p) => {
      const [d, res] = await p.evaluate(async (s) => Promise.all([(await fetch(`/api/app/models/${s}/deployments`)).json(), (await fetch(`/api/app/models/${s}/results`)).json()]), slug);
      const label = (s) => res.settings.find((x) => x.name === s)?.label;
      if (await p.locator('.fx-tabs a[aria-current="page"]', { hasText: 'Deployments' }).count() !== 1) throw new Error('the Deployments tab marks the page');
      const hero = (await p.locator('.fx-dep-hero').innerText()).replace(/\s+/g, ' ');
      const cur = d.versions.find((v) => v.version === d.current);
      if (cur && !hero.includes(label(cur.setting) ?? '\u0000')) throw new Error('the hero names the serving setting by its label');
      if (!cur && !/Not deployed yet/.test(hero)) throw new Error('no endpoint is said');
      if (/Live, private/.test(hero) !== (cur?.status === 'live')) throw new Error('"Live, private" exactly when the serving version\u2019s endpoint record says live');
      // the Launch rule tile is launch.verdict now (the owner's v4 sweep rule), never the build's own record
      const tile = (await p.locator('.fx-fact', { hasText: 'Launch rule' }).innerText()).replace(/\s+/g, ' ');
      const v = cur?.verdict;
      if (v && v.launchable === true && !/Passes/.test(tile)) throw new Error('a launch candidate passes');
      if (v && v.launchable === false && (/Passes/.test(tile) || !(v.swappable ? /Not yet.*Measured at.*Serves privately/ : /Does not pass/).test(tile))) throw new Error(`the tile against launch.verdict: ${tile}`);
      const smoke = await p.locator('.fx-fact', { hasText: 'Smoke test' }).innerText();
      if (cur && (cur.smoke_t ? !/Checked from outside/.test(smoke) : !/No smoke record for this version/.test(smoke))) throw new Error(`the smoke test from this version's records: ${smoke}`);
      // an open correctness finding on the serving version is said under its status, linking to Alerts
      const open = (d.findings ?? []).filter((f) => cur && f.version === cur.version);
      if (await p.locator('.fx-finding').count() !== open.length) throw new Error('one line per open finding on the serving version');
      // the cost names its load, throughput and billed rate (the owner objected to an unclear cost figure)
      const priceText = await p.locator('#price .fx-sub').innerText();
      if (!d.price && /Serving .* costs/.test(priceText) && !/at \d+ users \([\d,]+ tok\/s\/GPU on .* per GPU-hour/.test(priceText)) throw new Error(`the cost names its load and rate: ${priceText}`);
      const rows = await p.locator('.fx-ver').count();
      if (rows !== d.versions.length) throw new Error(`one row per version: ${rows} of ${d.versions.length}`);
      for (const v of d.versions.slice(0, 4)) {
        const t = (await p.locator(`.fx-ver[data-version="${v.version}"] .fx-ver-s`).innerText()).trim();
        const want = { serving: /^Serving since/, stopped: /^Served/, 'swap failed': /^Swap failed/, 'deploy failed': /^Deploy failed/, ready: /^Deployed/, deploying: /^Deploying/, built: /^Built/ }[v.state];
        if (!want.test(t)) throw new Error(`${v.version}: "${t}" for state ${v.state}`);
      }
      if (await p.locator('.fx-key').count() !== d.keys.length) throw new Error('one row per key');
      const all = await p.locator('main').innerText();
      if (/sk-arc-/.test(all)) throw new Error('a key reached the page');
      if (!d.usage.error && await p.locator('#usage tbody tr').count() !== d.usage.rows.length) throw new Error('one usage row per key and day');
      const reading = await p.evaluate(() => { const m = document.querySelector('main').cloneNode(true); m.querySelectorAll('.fx-src').forEach((x) => x.remove()); return m.textContent; });
      if (/runs\/|\.jsonl|record \d+|rel-[0-9a-f]{6}/.test(reading)) throw new Error('file paths, record numbers and version ids stay in Sources');
    } })),
    // a serving release with a partial sweep (the lead, Dec 4): built when one load was the rule, it is not a launch
    // candidate until every load holds; the tile says what is measured, what is measuring or waiting, and that it
    // serves privately meanwhile. Answered by fixtures: launch.verdict's fields on the serving version, two loads in flight.
    { name: 'model-deployments-partial-sweep', path: '/models/inkling-2-mini/deployments', wait: '.fx-dep-hero', act: async (p) => {
      let cur = null;
      await p.route('**/api/app/models/inkling-2-mini/deployments', async (r) => { const res = await r.fetch(); const d = await res.json();
        cur = d.versions.find((x) => x.version === d.current);
        if (cur) cur.verdict = { launchable: false, swappable: true, status: 'measured at 16 users only; sweep running', why: '', measured: [16], missing: [1, 2, 4, 8, 32],
          required: [1, 2, 4, 8, 16, 32], loads: [{ users: 16, ratio: 1.19, ok: true }] };
        await r.fulfill({ response: res, json: d }); });
      await p.route('**/api/app/models/inkling-2-mini/results', async (r) => { const res = await r.fetch(); const d = await res.json();
        d.sweep.measuring = [{ side: 'reference', setting: null, conc: 1, state: 'measuring' }, { side: 'reference', setting: null, conc: 2, state: 'queued' }];
        await r.fulfill({ response: res, json: d }); });
      await p.reload(); await p.locator('.fx-dep-hero').waitFor({ timeout: 20000 });
      if (!cur) return;
      const tile = (await p.locator('.fx-fact', { hasText: 'Launch rule' }).innerText()).replace(/\s+/g, ' ');
      for (const w of ['Not yet', 'Measured at 16 users', '1 user measuring', '2 users waiting for a GPU', '4, 8 and 32 users not started', 'Serves privately'])
        if (!tile.includes(w)) throw new Error(`the tile says "${w}": ${tile}`);
      if (/Passes/.test(tile)) throw new Error('a partial sweep never passes');
      if (!/Serves privately; sweep incomplete/.test(await p.locator(`.fx-ver[data-version="${cur.version}"]`).innerText())) throw new Error('the serving version\u2019s row says the same');
    } },
    // per-key limits on the Keys panel (launch.keys_limits): each key's limits and today's counts in words, set by the
    // owner through the sign-in, a blank removing one. Fixtures: the key's limits and the write; nothing is changed.
    { name: 'model-deployments-key-limits', path: '/models/inkling-2-mini/deployments', wait: '.fx-dep-hero', act: async (p) => {
      let kid = null; const sent = [];
      await p.route('**/api/app/models/inkling-2-mini/deployments', async (r) => { const res = await r.fetch(); const d = await res.json();
        const k = d.keys.find((x) => !x.revoked); if (k) { kid = k.id; k.limits = { limits: { requests_per_minute: 60, usd_per_day: 5 }, counts: { day: { tokens: 1234, usd: 0.5 } }, error: null }; }
        await r.fulfill({ response: res, json: d }); });
      await p.route('**/api/app/models/*/deployments/keys/*/limits', (r) => { sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        return r.fulfill({ status: 200, contentType: 'application/json', body: '{"limits": {}}' }); });
      await p.reload(); await p.locator('.fx-dep-hero').waitFor({ timeout: 30000 });
      if (!kid) return;
      const row = p.locator(`.fx-key[data-key="${kid}"]`);
      const t = (await row.innerText()).replace(/\s+/g, ' ');
      if (!/Limits: 60 requests a minute, \$5 a day\. Today: 1,234 tokens, \$0\.50\./.test(t)) throw new Error(`the limits in words: ${t}`);
      await row.locator('.fx-btn', { hasText: 'Limits' }).first().click();
      await row.locator('input[aria-label="Requests per minute"]').fill('');
      await row.locator('input[aria-label="At once"]').fill('4');
      await row.locator('input[aria-label="Why"]').first().fill('a client cap');
      await row.locator('.fx-act-form .fx-btn', { hasText: 'Limits' }).click();
      await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
      await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester'); await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token');
      await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click();
      await p.waitForFunction(() => /applies it within 30 seconds/.test(document.querySelector('#keys')?.textContent ?? ''), null, { timeout: 5000 });
      const b = sent[0]?.b?.limits;
      if (!b || b.requests_per_minute !== null || b.concurrent_requests !== 4 || b.usd_per_day !== 5 || sent[0].b.by !== 'tester') throw new Error(`the limits sent: ${JSON.stringify(sent[0]?.b)}`);
    } },
    // a planted open correctness finding on the serving version (fixture): said at once under the status, with Alerts one tap away
    { name: 'model-deployments-finding', path: '/models/inkling-2-mini/deployments', wait: '.fx-dep-hero', act: async (p) => {
      let cur = null;
      await p.route('**/api/app/models/inkling-2-mini/deployments', async (r) => { const res = await r.fetch(); const d = await res.json();
        cur = d.current; d.findings = cur ? [{ scope: `release:${cur}`, version: cur, title: 'Planted: decode disagrees with prefill', first_title: 'x', since: Date.now() / 1000 - 3600, records: 2,
          source: { file: 'runs/launch-x/ledger/alerts.jsonl', records: [1, 2] } }] : [];
        await r.fulfill({ response: res, json: d }); });
      await p.reload(); await p.locator('.fx-dep-hero').waitFor({ timeout: 30000 });
      if (!cur) return;
      const t = await p.locator('.fx-dep-hero .fx-finding').innerText();
      if (!/The serving version’s replies can differ from the model’s\. Planted: decode disagrees with prefill\. Open since/.test(t)) throw new Error(`the finding in words: ${t}`);
      if (await p.locator('.fx-dep-hero .fx-finding a[href="/alerts"]').count() !== 1) throw new Error('the finding links to Alerts');
    } },
    // the owner's writes on Deployments: sign in once (name and token, kept in memory), say why, the route's own words on a
    // refusal; a new key is shown once. The routes are answered by fixtures here: nothing is created, priced or swapped.
    { name: 'model-deployments-writes', path: '/models/inkling-2-mini/deployments', wait: '.fx-dep-hero', allowNet: true, act: async (p) => {   // the refusal is a 403
      const sent = [];
      await p.route('**/api/app/models/*/deployments/keys', async (r) => { sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        await r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ id: 'k-test', name: 'acme', created: 'now', key: 'sk-arc-FIXTURE', note: 'Shown once.' }) }); });
      await p.route('**/api/app/models/*/deployments/price', async (r) => { sent.push({ h: r.request().headers(), b: JSON.parse(r.request().postData() ?? '{}') });
        await r.fulfill({ status: 403, contentType: 'application/json', body: JSON.stringify({ detail: 'nobody is not on the owners list' }) }); });
      await p.locator('#keys .fx-btn', { hasText: 'Create key' }).first().click();
      await p.locator('#keys input[aria-label="Key name"]').fill('acme');
      await p.locator('#keys input[aria-label="Why"]').last().fill('a client');
      await p.locator('#keys .fx-act-form .fx-btn', { hasText: 'Create key' }).last().click();
      await p.locator('.fx-sheet').waitFor({ timeout: 5000 });
      await p.locator('.fx-sheet input[aria-label="Your name"]').fill('tester');
      await p.locator('.fx-sheet input[aria-label="Operator token"]').fill('not-a-real-token');
      await p.locator('.fx-sheet .fx-btn', { hasText: 'Continue' }).click();
      await p.waitForFunction(() => /sk-arc-FIXTURE/.test(document.querySelector('#keys')?.textContent ?? ''), null, { timeout: 5000 });
      if (!/Shown once/.test(await p.locator('#keys').innerText())) throw new Error('a new key says it is shown once');
      const k = sent[0];
      if (!k || k.h['x-arc-operator-token'] !== 'not-a-real-token' || k.b.by !== 'tester' || k.b.why !== 'a client' || k.b.name !== 'acme') throw new Error(`the key request: ${JSON.stringify(k?.b)}`);
      await p.locator('#price .fx-btn', { hasText: /Set price|Change price/ }).first().click();
      const nums = p.locator('#price input[type="number"]');
      for (let i = 0; i < 3; i++) await nums.nth(i).fill(String(0.1 * (i + 1)));
      await p.locator('#price input[aria-label="Why"]').fill('launch');
      await p.locator('#price .fx-act-form .fx-btn', { hasText: /Set price|Change price/ }).click();
      await p.waitForFunction(() => /not on the owners list/.test(document.querySelector('#price')?.textContent ?? ''), null, { timeout: 5000 });
      if (sent.length !== 2 || sent[1].h['x-arc-operator-token'] !== 'not-a-real-token') throw new Error('the second write reuses the sign-in (memory only)');
    } },

    // the Inkling results page on the same evidence as the stage pages (the lead, Dec 3): the newest standard result of each engine,
    // the registry's release, the release's own-config gate first and every other setting by its config
    { name: 'inkling-results-truth', path: '/runs/inkling-2-mini-h200x1-1203', wait: 'main', act: async (p) => {
      const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203')).json()));
      const std = (l) => (l ?? []).filter((x) => String(x.mode).startsWith('official') && x.valid !== false);
      await p.waitForTimeout(2500);
      const t = await p.locator('main').innerText();
      if (std(d.pareto?.ours?.history).length && std(d.pareto?.reference?.points).length && /No standard result yet/.test(t)) throw new Error('standard results exist, but the page says none');
      const rel = d.extras?.release;
      if (rel?.commit && !t.includes(`${rel.commit}, ${rel.version}`)) throw new Error(`the released engine must be the registry's (${rel.commit}, ${rel.version})`);
      const g = (d.extras?.quality_by_setting ?? []).find((x) => x.setting === rel?.setting && x.config.some((c) => /own serving config/.test(c)));
      if (g) await p.waitForFunction((w) => document.querySelector('.release-now')?.innerText.includes(w), `Current release: engine ${rel.commit}, setting ${rel.setting}. Quality gate on its own serving config: ${g.value}`, { timeout: 20000 })
        .catch(() => { throw new Error('the top of the page must lead with the current release\u2019s own-config gate'); });
      if (g && await p.locator('.release-now ~ .release-history, .release-history').count() && !/^History/.test((await p.locator('.release-history').innerText()).trim())) throw new Error('an older verdict must be labelled as history');
      // every tile of ours with the reference's number from the same test beside it (the lead, Dec 3: never ours alone)
      if (std(d.pareto?.ours?.history).length && std(d.pareto?.reference?.points).length)
        for (const tile of await p.locator('.kpis .stat').all()) {
          const tt = await tile.innerText(); if (/Loads measured|Not measured/.test(tt)) continue;
          if (!/vLLM: .* at the same load and test|vLLM: none from the same test/.test(tt)) throw new Error(`a tile shows ours alone: ${tt.replace(/\s+/g, ' ')}`);
        }
      await p.goto(p.url().replace(/\/?$/, '/correctness')); await p.waitForTimeout(1500);
      const n = await p.locator('.q-setting').count();
      if (n !== (d.extras?.quality_by_setting ?? []).length) throw new Error(`quality by setting: ${n} blocks, ${(d.extras?.quality_by_setting ?? []).length} groups`);
      const first = await p.locator('.q-setting').first().getAttribute('data-setting');
      if (g && first !== rel.setting) throw new Error('the release\u2019s own-config block must come first'); } },
    { name: 'targets-new-run', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', act: async (p) => {
      await wizardTo(p, 3); await p.locator('#targets').waitFor();   // hardware, workload, plan, then the goal step
      await p.fill('#targets', '[{"metric": "speed", "value": -1}]');
      let errs = await p.locator('.target-errors').innerText(); if (!/metric must be one of/.test(errs) || !/value must be a number above 0/.test(errs) || !/and \d+ more/.test(errs)) throw new Error(`no field errors: ${errs}`);
      await p.fill('#targets', JSON.stringify([{ ...T('total_tok_s_gpu', 26696, 16), unit: 'tok/s', benchmark: { name: 'AgentX fast', settings: {} } }]));
      errs = await p.locator('.target-errors').innerText(); if (!/the unit of total_tok_s_gpu is tok\/s\/GPU/.test(errs) || !/must be "AgentX standard"/.test(errs)) throw new Error(`unit and benchmark are not checked: ${errs}`);
      await p.fill('#targets', JSON.stringify([T('total_tok_s_gpu', 26696, 16)]));
      if (!/1 target checked/.test(await p.locator('.target-errors').innerText())) throw new Error('a valid target is not accepted'); } }];
  })(),
  // a Modal job running without its driver, or a lease whose owner is gone, shows on the runs page (test data, marked)
  // the Runs page carries no Modal-call or lease plumbing (the owner, Dec 4: 'no driver no driver ... garbage'); Operations
  // lists only what costs GPUs or blocks work now: a call nobody collects that can still run, never one whose time ran out
  // or a lease whose owner died (fixtures for the calls)
  { name: 'runs-no-plumbing', path: '/runs', wait: '.runs-table tbody tr', act: async (p) => {
    await p.waitForTimeout(1500);
    const t = await p.locator('main').innerText();
    if (await p.locator('.jobs-panel').count() || /no driver|whose owner is gone|Modal call|GPU lease/i.test(t)) throw new Error('internal plumbing on Runs');
    if (await p.locator('main a[href="/operations"]').count() !== 1) throw new Error('one quiet way to Operations'); } },
  { name: 'operations-live-only', path: '/operations', wait: '#ops', prepare: async (page) => page.route('**/api/app/detached', (r) => r.fulfill({ contentType: 'application/json',
      body: JSON.stringify({ available: true, now: Date.now() / 1000, open_calls: [
        { record: 'runs/test-run/jobs/engine/x.apps.jsonl', app: 'arc-run-live-loose', call_id: 'fc-live', driver_alive: false, called_at: new Date(Date.now() - 3600e3).toISOString(), runs_until_at_most: new Date(Date.now() + 3600e3).toISOString() },
        { record: 'runs/old/jobs/engine/y.apps.jsonl', app: 'arc-run-expired', call_id: 'fc-old', driver_alive: false, called_at: '2026-12-02T16:40:00Z', runs_until_at_most: '2026-12-02T18:55:00Z' },
        { record: 'runs/other/jobs/engine/z.apps.jsonl', app: 'arc-run-collected', call_id: 'fc-ok', driver_alive: true, called_at: new Date().toISOString(), runs_until_at_most: new Date(Date.now() + 3600e3).toISOString() }],
        leases: [{ id: 'l1', label: 'lane-bench-test', gpus: 1, start: Date.now() / 1000 - 3600, active: false, lost: true }] }) })), act: async (p) => {
    await p.locator('#capacity').waitFor({ timeout: 20000 });
    if (!/1 call on Modal with nobody collecting/.test(await p.locator('#ops').innerText())) throw new Error('the live loose call is the headline');
    const ids = await p.locator('#loose li[data-call]').evaluateAll((els) => els.map((e) => e.dataset.call));
    if (JSON.stringify(ids) !== '["fc-live"]') throw new Error(`only what can still run: ${ids}`);
    if (/lane-bench-test|Owner gone/.test(await p.locator('main').innerText())) throw new Error('a dead lease is a leftover, not an item'); } },
  { name: 'runs-all-homes', path: '/next/runs', wait: '.runs-table tbody tr', act: async (p) => {
    const sr = (await p.evaluate(async () => (await (await fetch('/api/app/stage-runs')).json()).runs));
    for (const r of sr.filter((x) => /gpt-oss/i.test(x.model ?? ''))) if (await p.locator(`.runs-table tr[data-run="${r.id}"]`).count()) throw new Error('a gpt-oss run shows without the switch');
    if (await p.locator('label.switch').count()) { await p.locator('label.switch').click(); await p.waitForTimeout(400); }   // every run, test runs too
    for (const r of sr) {
      const row = p.locator(`.runs-table tr[data-run="${r.id}"]`);
      if (!(await row.count())) throw new Error(`run ${r.id} is not listed`);
      if ((await row.locator('a.run-link').getAttribute('href')) !== `/next/runs/${r.id}`) throw new Error(`run ${r.id} does not open on the stage page`);
      if (r.stage && !(await row.innerText()).includes(r.key ? String(r.key.label) : 'Not measured yet')) throw new Error(`run ${r.id}: no number and no "Not measured yet"`);
      const text = await row.innerText();
      if (!r.stage && !/Before stages/.test(text)) throw new Error(`run ${r.id} was built before the stages and must say so`);
      const stageCellText = await row.locator('td').nth(2).innerText();
      if (r.stage && /\bv4\b/.test(stageCellText) && r.stage !== 'v4') throw new Error(`run ${r.id} shows a stage it is not in`);
      if (r.end && !r.end.measured && !text.includes('Ended')) throw new Error(`run ${r.id} ended with nothing measured but does not say so`);
      if (r.spend && !text.includes('billed')) throw new Error(`run ${r.id}: its spend is missing`);
    }
    if (!(await p.locator('.shell-header a', { hasText: 'Runs' }).first().getAttribute('href'))?.endsWith('/runs')) throw new Error('the header does not link to the run list');
    await p.locator(`.runs-table tr[data-run="${sr.find((r) => r.stage)?.id ?? sr[0].id}"]`).click(); await p.waitForSelector('.nx-spine'); } },
  { name: 'inkling-runs', path: '/runs', wait: '.runs-table', act: async (p) => {
    const staged = (await p.evaluate(async () => (await (await fetch('/api/app/stage-runs')).json()).runs)).filter((r) => r.stage && /inkling-2/i.test(r.model ?? '')).length;  // stage runs always show
    const t = await p.locator('.runs-table').innerText(); if ((t.match(/Inkling-2-Mini/g) ?? []).length !== 1 + staged || /gpt-oss/.test(t)) throw new Error('not one Inkling results run plus its stage runs, or a gpt-oss run shows');
    await p.locator('label.switch', { hasText: 'Show test runs' }).click(); await p.waitForFunction(() => /gpt-oss/.test(document.querySelector('.runs-table')?.innerText ?? '') && (document.querySelector('.runs-table').innerText.match(/Inkling-2-Mini/g) ?? []).length > 2); } },
  { name: 'inkling-overview', path: '/runs/inkling-2-mini-h200x1-1203', wait: '.about-results', act: async (p) => {
    await p.waitForFunction(() => document.querySelectorAll('.about-results a').length >= 3, null, { timeout: 20000 });
    const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203')).json())), rel = d.extras?.release;
    const t = await p.locator('main').innerText(); for (const w of ['Standard result', 'off by default', 'Crashed starts', rel?.commit ?? '0638c97']) if (!t.includes(w)) throw new Error(`missing: ${w}`);
    if (rel?.live && !t.includes(`What the live system last promoted, by its own records: ${rel.live.commit}`)) throw new Error('the live system\u2019s own promotion must stay beside the registry\u2019s release'); } },
  { name: 'inkling-state', path: '/runs', wait: '.runs-table', act: async (p) => {
    const d = await p.evaluate(async () => (await (await fetch('/api/app/runs')).json()).runs.find((r) => r.id === 'inkling-2-mini-h200x1-1203'));
    await p.waitForFunction((w) => document.querySelector('.runs-table')?.innerText.includes(w), d.activity ? `Running ${d.activity}` : 'No job is running', { timeout: 20000 }); } },
  { name: 'inkling-performance', path: '/runs/inkling-2-mini-h200x1-1203/performance', wait: 'details', act: async (p) => {
    const det = p.locator('details', { hasText: 'Development runs, not standard' }).first(); await det.evaluate((x) => { x.open = true; }); const t = await det.innerText();
    for (const w of ['0638c97', '7ffb099', '5,055', '10,359', '67.7', '600 s a load', 'not valid', 'Output tok/s/GPU', 'TTFT, p90']) if (!t.includes(w)) throw new Error(`missing: ${w}`); if (/0\.44\u00d7|0\.90\u00d7/.test(t)) throw new Error('a ratio to the reference'); } },
  // the benchmark scores: the counts, the rule, every fail, and the words about what changed after a first result
  { name: 'quality-inkling', path: '/runs/inkling-2-mini-h200x1-1203/correctness', wait: '.quality-table', act: async (p) => {
    const q = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203')).json()).extras.quality);
    const rows = await p.locator('.quality-table tbody tr').evaluateAll((t) => t.map((r) => r.innerText)); if (rows.length !== q.rows.length) throw new Error(`${rows.length} rows of ${q.rows.length}`);
    q.rows.forEach((r, i) => { const t = rows[i], n = (x) => x.toLocaleString('en-US'), want = { pass: 'Pass', fail: 'Fail', score_only: 'Score only', not_finished: 'Not finished', stopped: 'Stopped early', no_verdict: 'No verdict yet' }[r.result];
      if (!t.includes(want) || (r.ours && !t.includes(n(r.ours.right))) || (r.ref && !t.includes(n(r.ref.right))) || (r.diff !== null && !r.order_gate && (r.result === 'pass' || r.result === 'fail') && (r.diff >= -q.limit_points - 1e-9) !== (r.result === 'pass'))) throw new Error(`row ${i}: ${t}`); });
    if (rows.filter((t) => /Diagnostic/.test(t)).length !== 2) throw new Error('two runs are diagnostic');
    if (!rows.some((t) => /Stopped early/.test(t) && /59 right, 5 unfinished/.test(t)) || !rows.some((t) => /58/.test(t) && /Fail/.test(t) && /Diagnostic/.test(t))) throw new Error('the stopped run or the diagnostic run is wrong');
    if (!rows.some((t) => /157/.test(t) && /Second test/.test(t))) throw new Error('the second test is missing');
    // an order-judged row: its verdict's newest session, every session it pairs, and the one-run result as history (the lead, Dec 4)
    q.rows.forEach((r, i) => { if (!r.order_gate?.sessions) return; const t = rows[i];
      if (!t.includes('paired orders') || !r.order_gate.sessions.ours.every((x) => t.includes(x.tag))) throw new Error(`row ${i}: the paired sessions are not shown`);
      if (r.one_run?.points != null && !/history, one run/.test(t)) throw new Error(`row ${i}: the one-run result is not kept as history`); });   // 152 of 164 is a pass under the 1.0-point line (the owner, Dec 4 01:54)
    const t = await p.locator('main').innerText(); for (const w of ['Our own test, not a standard benchmark', 'Standard benchmarks:', q.limit_points === 0.5 ? 'at most half a point below' : `at most ${q.limit_points} point`, 'judged by paired question orders', 'the answer limit changed after a first result', 'Both results are shown']) if (!t.includes(w)) throw new Error(`missing: ${w}`); } },
  { name: 'quality-dsv41', path: '/runs/dsv41-h200/correctness', wait: '.quality-table', act: async (p) => {
    const t = await p.locator('.quality-table').innerText(), q = (await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200')).json())))?.extras?.quality;
    // a close call is within close_points of the line in force: the data says which rows are (the line moved to 1.0 point, Dec 4 01:54)
    for (const w of ['1,274', '1,275', '1,271', 'Score only', 'vLLM has no score', ...((q?.rows ?? []).some((r) => r.close) ? ['close call'] : [])]) if (!t.includes(w)) throw new Error(`missing: ${w}`);
    if (!(q?.rows ?? []).some((r) => r.close) && /close call/.test(t)) throw new Error('a close call shown that the data does not have'); } },
  { name: 'inkling-banner', path: '/runs/inkling-2-mini-h200x1-1203', wait: '.release-now .banner', act: async (p) => {
    const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203')).json())), rel = d.extras?.release;
    const now = await p.locator('.release-now').innerText(), t = `${now}\n${await p.locator('.release-history').innerText()}`;
    if (!now.startsWith(`Current release: engine ${rel.commit}`)) throw new Error('the current release must lead');
    for (const w of ['History, an engine not served now: Engine f372369', 'Dec 2, 18:59', 'The rule of that check']) if (!t.includes(w)) throw new Error(`missing: ${w}`);
    // every setting measured is named with its config, and none of an older config is shown as the release's
    for (const g of (d.extras?.quality_by_setting ?? []).filter((x) => x.setting && !String(x.setting).startsWith('engine ') && x.setting !== rel.setting))
      if (!t.includes(g.title.replace(/^Quality, setting /, ''))) throw new Error(`setting ${g.setting} is not named`); } },
  // the live system: the real timeline, void records as void, the limits, and no live speed numbers
  { name: 'live-timeline', path: '/runs/inkling-2-mini-h200x1-1203/live', wait: '.live-events', act: async (p) => {
    const d = await p.evaluate(async () => (await fetch('/api/app/runs/inkling-2-mini-h200x1-1203/live')).json());
    const rows = await p.locator('.live-events li').evaluateAll((t) => t.map((r) => r.innerText)); if (rows.length !== d.events.length) throw new Error(`${rows.length} of ${d.events.length} events`);
    if (rows.filter((t) => /Void/.test(t)).length < 2 || (await p.locator('.live-events .is-void').count()) !== d.events.filter((e) => e.void).length) throw new Error('void records are not shown as void');
    const t = await p.locator('.live2').innerText(); for (const w of ['Test traffic, not real users', '3rd try', '55%', 'Not worse, by the stated limits. It does not mean better', 'not to be quoted', 'One canary, one candidate', 'Nothing was edited or removed']) if (!t.includes(w)) throw new Error(`missing: ${w}`);
    if (/\+4\d\d|x0\.16|x0\.13|times as high|modal\.direct|https?:/.test(t)) throw new Error('a live speed or an address shows'); } },
  { name: 'live-unreadable', path: '/runs/inkling-2-mini-h200x1-1203/live', wait: 'main', allowNet: true, prepare: async (p) => p.route('**/api/app/runs/*/live', (r) => r.fulfill({ status: 503, contentType: 'application/json', body: '{"detail":"x"}' })), act: async (p) => { await p.getByText('could not be read').first().waitFor(); if (await p.getByText('promoted').count()) throw new Error('claims without records'); } },
  ...['plan', 'optimizations', 'correctness', 'live', 'audit', 'report'].map((x) => ({ name: `inkling-${x}`, path: `/runs/inkling-2-mini-h200x1-1203/${x}`, wait: 'main', allowNet: true, act: async (p) => { await p.waitForTimeout(2500); if (/undefined|NaN|\[object/.test(await p.locator('main').innerText())) throw new Error('broken text'); } })),
  // the DeepSeek run's true state, what its spend covers, its one-user test, and a chart that compares like with like
  ...[['idle', false], ['running', true]].map(([n, on]) => ({ name: `dsv41-${n}`, path: '/runs/dsv41-h200', wait: '.run-head', prepare: async (p) => p.route('**/api/app/runs/dsv41-h200', async (r) => { const d = await fetchJson(r); d.status = on ? 'running' : 'idle'; d.activity = on ? 'FIXTURE on 4 GPUs' : null; d.phases.forEach((x) => { if (x.name === 'loop') x.state = on ? 'running' : 'idle'; }); await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }), act: async (p) => {
    await p.waitForFunction((w) => document.querySelector('main')?.innerText.includes(w), on ? 'Nothing is waiting' : 'No job running', { timeout: 30000 }).catch(() => {});
    const t = await p.locator('main').innerText();
    if (on ? !/Nothing is waiting\. The list of ideas was last changed/.test(t) : (/Optimizing now|Up next in the queue|Waiting for GPUs/.test(t) || !/Idle/.test(t) || !/No job running/.test(t))) throw new Error('the state is wrong');
    if (/K2 FP4|K4 FP4/.test(await p.locator('.steer-card').innerText().catch(() => ''))) throw new Error('old ideas show as up next'); } })),
  { name: 'dsv41-spend', path: '/runs/dsv41-h200', wait: '.spend-covers', act: async (p) => {
    const d = await p.evaluate(async () => (await (await fetch('/api/app/runs/dsv41-h200')).json()).spend), t = await p.locator('main').innerText(), usd = (x) => x.toLocaleString('en-US', Math.abs(x) < 1000 ? { minimumFractionDigits: 2, maximumFractionDigits: 2 } : { maximumFractionDigits: 0 });   // the app's usd(): cents under $1,000
    for (const w of ['for every model', 'arc- or lane-', 'product-run apps', usd(d.left_out.usd), usd(d.all_usd)]) if (!t.includes(w)) throw new Error(`missing: ${w}`); } },
  { name: 'dsv41-oneuser', path: '/runs/dsv41-h200', wait: '.one-user', act: async (p) => {
    const t = await p.locator('.one-user').innerText(); for (const w of ['Tetris prompt test', 'A separate test with one user', 'Acceptance length', 'Step time', '384', '13.8 ms', '5.25 to 5.35', '1,000,319 tokens in 46.1 s', '1,740', '3.30 ms', 'their own number, not run by us, on 4x GB300', 'not a like-for-like test', 'overlap off crashed']) if (!t.includes(w)) throw new Error(`missing: ${w}`);
    if (/\*\*|2,060|not given/.test(t)) throw new Error('a wrong column or stray marks'); } },
  { name: 'dsv41-gsm8k', path: '/runs/dsv41-h200/correctness', wait: '.quality-table', act: async (p) => { const t = await p.locator('main').innerText(); if (!/GSM8K accuracy, engine 0a1d6f6/.test(t) || !/96\.8% on engine 29e7fa5/.test(t)) throw new Error('the GSM8K card does not name its engines'); } },
  // the turning-points chart: standard measurements only
  { name: 'turning-standard', path: '/runs/dsv41-h200', wait: '.card', act: async (p) => {
    const c = p.locator('.card', { hasText: 'Turning points' }).first(); await c.locator('.turn-line').first().waitFor({ state: 'attached', timeout: 25000 });
    const kinds = await c.locator('.turn-line, .turn-bar').evaluateAll((els) => els.map((e) => e.dataset.kind)); if (kinds.some((k) => k !== 'official')) throw new Error(`lines: ${kinds.join(', ')}`); } },
  { name: 'turning-no-decisions', path: '/runs/dsv41-h200', wait: '.card', act: async (p) => {
    const d = await p.evaluate(async () => (await fetch('/api/app/runs/dsv41-h200/inflections')).json()); if (d.events.length || (d.decisions ?? []).length) return;  // it has decisions now: nothing to say
    const c = p.locator('.card', { hasText: 'Turning points' }).first(); await c.getByText('These are measurements of the engine. No decision has been recorded for this run yet').waitFor({ timeout: 25000 });
    if (/Every decision|No turning points yet|Tried and refused|Numbered circle/.test(await c.innerText())) throw new Error('the card claims decisions it does not have'); } },
  { name: 'turning-none', path: '/runs/gpt-oss-20b-h200x1-1202-034144-dry', wait: '.card', act: async (p) => { await p.locator('.no-standard').first().waitFor({ timeout: 25000 }); if (await p.locator('.turn-line').count()) throw new Error('a line of development runs'); } },
  { name: 'cap-suggestion', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', act: async (p) => {
    await wizardTo(p, 2); await p.getByText('Limited by the operator').waitFor({ timeout: 25000 });
    const n = [...(await p.locator('main').innerText()).matchAll(/(\d+)\s*(?:\u00d7 H200|GPUs\b)/g)].map((m) => +m[1]).filter((x) => x > 6 && x !== 64 && x !== 8);
    if (n.length) throw new Error(`suggests ${n.join(', ')} GPUs`);
    await wizardTo(p, 3); if (await p.getByText('can\u2019t start').count()) throw new Error('a suggested layout is refused');
    if (await p.locator('[data-act="launch"]').isDisabled()) throw new Error('a suggested layout cannot be launched'); } },
  { name: 'cap-none-fits', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', prepare: async (p) => p.route('**/api/v1/plan', async (r) => { const d = await fetchJson(r); if (r.request().postDataJSON().hardware.count !== null) { d.candidates = []; d.picks = { latency: null, throughput: null, cost: null, slo: null }; } await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); }), act: async (p) => {
    const cap = await opCap(p);   // the operator's cap as the launcher states it (6, then 8 since Dec 3 14:00)
    await wizardTo(p, 2); await p.getByText('No layout can run').waitFor({ timeout: 25000 }); if (!new RegExp(`fit on ${cap} GPUs`).test(await p.locator('main').innerText())) throw new Error('no reason is given'); } },
  { name: 'cap-launch-refused', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', act: async (p) => {
    const cap = await opCap(p), over = cap + 4;
    await p.getByText('A fixed number', { exact: true }).click();
    if (Number(await p.inputValue('#count')) > cap) throw new Error('the form starts above the operator\u2019s cap');
    await p.fill('#count', String(over)); await p.locator('#count').blur();
    await wizardTo(p, 5); const t = await p.locator('main').innerText();
    if (!new RegExp(`This run can\u2019t start\\. It needs ${over} GPUs, and the operator runs at most ${cap} at a time`).test(t)) throw new Error(`${over} GPUs are not refused with a reason`);
    if (!(await p.locator('[data-act="launch"]').isDisabled())) throw new Error(`${over} GPUs can be launched`); if (/This run will queue/.test(t)) throw new Error('still says it will queue'); } },
  { name: 'accuracy-size', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H200', wait: '.gpu-card', allowNet: true, prepare: withEvals, act: async (p) => {
    sent.length = 0;
    const check = async (re, why) => { await p.waitForFunction((x) => new RegExp(x).test(document.querySelector('main')?.innerText ?? ''), re, { timeout: 15000 }).catch(() => { throw new Error(why); }); };
    await wizardTo(p, 5);
    await check('1,319 questions', 'the size is not shown'); await check('up to 26.3?2?% of the time', 'the wrong-fail rate is not shown'); await check('about 8,600 questions', 'the size needed is not shown');
    await p.evaluate(() => document.querySelectorAll('details').forEach((x) => { x.open = true; })); await check('With 1,319 questions, a harmless change would wrongly fail up to 26.3', 'the rate is not next to the pass rule');
    if (sent.some((f) => 'accuracy_n' in f || 'accuracy_accept_small' in f)) throw new Error('a size was sent that nobody set');
    const open = () => p.evaluate(() => document.querySelectorAll('details').forEach((x) => { x.open = true; }));
    await open(); await p.fill('#accn', '200'); await p.locator('#accn').blur();
    await check('raised from your 200', 'the raise is not shown');
    if (sent.at(-1).accuracy_n !== 200 || 'accuracy_accept_small' in sent.at(-1)) throw new Error('200 must be sent, and not as accepted');
    if (!(await p.locator('label.switch', { hasText: 'Accept the smaller size: 200' }).isVisible())) throw new Error('the redraw closed the section with the choice');
    await p.locator('label.switch', { hasText: 'Accept the smaller size: 200' }).click();
    await check('200 questions, the smaller size you accepted', 'the accepted size is not shown');
    if (sent.at(-1).accuracy_accept_small !== true) throw new Error('the choice was not sent'); } },
  { name: 'pair-unknown', path: '/runs/new?model=openai/gpt-oss-20b&gpu=H100', wait: '.gpu-card', allowNet: true, prepare: async (p) => p.route('**/api/app/runs', (r) => r.fulfill({ status: 500, body: 'x' })), act: async (p) => {
    await p.getByText('We could not check our records').first().waitFor({ timeout: 15000 }); if (await p.getByText('We have never tested').count()) throw new Error('claims never tested without the records'); } },
  // when the records cannot be read: no claim about any part, and no "failed" or "never tested" either
  ...(PROOF ? [{ name: 'withdrawn-unreadable', path: `/runs/${PROOF}/plan`, wait: '.card', allowNet: true, prepare: async (p) => { await withdrawnCaps(p); await p.route(/lane-i-qual-[^/]+\/ledger/, (r) => safe(r, { status: 500, body: 'x' })); },
    act: async (p) => { await p.waitForFunction(() => document.querySelectorAll('main .cap-row').length >= 3, null, { timeout: 20000 });
      const t = await p.locator('main').innerText(); if ((t.match(/\(could not check our records\)/g) ?? []).length !== 3) throw new Error('every part must say the records could not be checked'); if (/not qualified|We have never tested|failed its check/.test(t)) throw new Error('a claim without the records'); } }] : []),
  // and they read so on every page
  ...(PROOF ? [
    { name: 'withdrawn-overview', path: `/runs/${PROOF}`, wait: '.card', prepare: withdrawnCaps, act: async (p) => capMarks(p, 2) },
    { name: 'withdrawn-plan', path: `/runs/${PROOF}/plan`, wait: '.card', prepare: withdrawnCaps, act: async (p) => capMarks(p, 2) },
    { name: 'withdrawn-report', path: `/runs/${PROOF}/report`, wait: '.report', prepare: withdrawnCaps, act: async (p) => capMarks(p, 2) },
  ] : []),
  { name: 'withdrawn-new-run', path: '/runs/new?model=thinkingmachines/Inkling-2-Mini&gpu=H200', wait: '.gpu-card', allowNet: true, act: async (p) => {
    await wizardTo(p, 2); const d = p.locator('details', { hasText: 'What earlier runs found' }); await d.locator('summary').first().click();
    const t = await d.innerText(); if (!/FAILED its long-row fidelity/.test(t)) throw new Error('the findings no longer say that the engine failed'); } },
  // Resume is off for runs launched before the registry correction, and only for those
  ...(PROOF ? [
    { name: 'resume-off-failed', path: `/runs/${PROOF}`, wait: '.steer-card', act: async (p) => resumeIs(p, 'off') },
    { name: 'resume-off-stopped', path: `/runs/${STOPPED_INKLING}`, wait: '.steer-card', act: async (p) => { await resumeIs(p, 'off'); await p.getByText('No bar was measured').first().waitFor(); } },
    { name: 'resume-off-no-file', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: async (p) => p.route('**/app-flags.json', (r) => r.fulfill({ status: 404, body: 'none' })), allowNet: true, act: async (p) => resumeIs(p, 'off') },
    { name: 'resume-off-before-fix', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: corrected(+1), act: async (p) => resumeIs(p, 'off') },
    { name: 'resume-on-after-fix', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: corrected(-1), act: async (p) => resumeIs(p, 'on') },
    { name: 'resume-off-paused', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: async (p) => {
      await steerLive(p);
      await p.route(/\/api\/v1\/runs\/[^/]+\/proposals$/, (r) => r.fulfill({ contentType: 'application/json', body: JSON.stringify({ paused: true, pause: { since: Date.now() / 1000, by: 'lane-u-test', why: 'test' }, proposals: [], nudges: [], pending: [], refused: [], orchestrator_alive: true, window_s: 0 }) }));
      await p.route(`**/api/v1/runs/${PROOF}`, async (r) => { const d = await fetchJson(r); d.status = 'running'; await safe(r, { contentType: 'application/json', body: JSON.stringify(d) }); });
    }, act: async (p) => {
      await p.waitForSelector('[data-act="steer-resume"]');
      if (!(await p.locator('[data-act="steer-resume"]').isDisabled())) throw new Error('Resume on a paused old run is not off');
      await p.getByText('Resume is off for older runs').first().waitFor(); } },
    { name: 'resume-off-forced', path: `/runs/${PROOF}`, wait: '.steer-card', act: async (p) => {
      const sent = []; p.on('request', (r) => { if (r.method() === 'POST' && /\/resume$/.test(r.url())) sent.push(r.url()); });
      await p.waitForSelector('[data-act="resume"]');
      await p.evaluate(() => { document.querySelector('[data-act="resume"]').disabled = false; });  // as if the button were wrongly on
      await p.click('[data-act="resume"]'); await p.click('.dialog-foot .btn-primary');
      await p.getByText('Could not resume: Resume is off for older runs').first().waitFor();
      if (sent.length) throw new Error('a resume was sent'); }, overlapIgnore: '.toast' },
  ] : []),
  // steering (preview until lane S's API is live): nothing here is sent to a run
  { name: 'steer-queue', path: `/runs/${FLAG}/optimizations`, wait: '.queue', act: async (p) => {
    await p.locator('.queue-item [data-act="lever-veto"]').nth(2).click(); await p.waitForTimeout(200);
    await p.locator('.queue-item button[aria-label^="Move"][aria-label$="up"]').nth(3).click(); await p.waitForTimeout(200);
    await p.locator('.queue-item [data-act="lever-nudge"]').first().click(); await p.locator('.queue-nudge textarea').fill('Run this after the decode fusions land');
    await p.locator('.queue-nudge [data-act="nudge-send"]').click(); await p.waitForSelector('.queue-nudge .st-item');
    await p.locator('#queue').scrollIntoViewIfNeeded(); }, overlapIgnore: '.toast', doc: 'app_steer_queue' },
  { name: 'steer-overview', path: `/runs/${FLAG}`, wait: '.steer-card', prepare: flagRunning, act: async (p) => {
    await p.locator('.steer-card textarea').fill('Focus on decode at 16 users; leave prefill alone tonight');
    await p.locator('.steer-card [data-act="nudge-send"]').click(); await p.waitForSelector('.steer-card .st-item');
    await p.locator('[data-act="steer-pause"]').click(); await p.waitForSelector('[data-act="steer-resume"]'); }, overlapIgnore: '.toast', doc: 'app_steer_overview' },
  { name: 'steer-command-bar', path: `/runs/${FLAG}`, wait: '.steer-card', prepare: flagRunning, act: async (p) => {
    await p.keyboard.press('Control+k'); await p.waitForSelector('.cmd'); await p.locator('.cmd textarea').fill('Try a host KV tier before CP'); }, viewportOnly: true, overlapIgnore: '.cmd-backdrop', doc: 'app_steer_command' },
  ...(PROOF ? [{ name: 'steer-plan', path: `/runs/${PROOF}/plan?mock=steer`, wait: '.plan-editor', prepare: inPhase('weights', 'running'), act: async (p) => {
    if (!(await p.locator('.plan-opt input').first().isDisabled())) throw new Error('the deployment choice looks editable'); if ((await p.locator('.plan-num input').first().isDisabled()) !== !STEER_PROOF) throw new Error(STEER_PROOF ? 'speed targets must be editable before the engine phase' : 'speed targets look editable');
    await p.locator('.plan-num input[type="text"]').fill('1, 4');
    await p.locator('[data-act="plan-apply"]').click(); await p.waitForTimeout(300);
    await p.locator('.plan-editor textarea').fill('Try a host-memory KV tier first'); await p.locator('.plan-editor [data-act="nudge-send"]').click();
    await p.waitForSelector('.plan-editor .st-item'); await p.locator('#change-plan').scrollIntoViewIfNeeded(); }, overlapIgnore: '.toast', doc: 'app_steer_plan' }] : []),
  // lane S's live steering API, served from a fixture in its documented shape (no request reaches a run)
  ...(PROOF ? [
    { name: 'steer-live-overview', path: `/runs/${PROOF}`, wait: '.steer-card', prepare: steerLive, act: async (p) => {
      await p.locator('.steer-card textarea').fill('Measure 1 and 8 users first');
      await p.locator('.steer-card [data-act="nudge-send"]').click(); await p.waitForSelector('#op-title');
      await p.fill('input[aria-label="Your name"]', 'lane-u-test'); await p.fill('input[aria-label="Operator token"]', 'test-token');
      await p.click('.dialog-foot .btn-primary'); await p.waitForSelector('.toast'); }, overlapIgnore: '.toast', doc: 'app_steer_live' },
    // each control by phase: lane S's table (needs a build made with lane S's tests: ARC_STEER_TESTS_DIR)
    ...(!STEER_PROOF ? [] : [['plan', true, true], ['calibration', true, true], ['engine', false, true], ['winner', false, true], ['loop', false, true], ['report', false, false]]).map(([ph, speed, redirect]) => ({ name: `control-${ph}`, path: `/runs/${PROOF}/plan?mock=steer`, wait: '.plan-editor', allowNet: true, overlapIgnore: '.cmd-backdrop', viewportOnly: true, prepare: inPhase(ph, 'running'), act: async (p) => {
      await p.waitForSelector('[data-act="steer-redirect"]');
      const off = (q) => p.locator(q).evaluateAll((els) => els.length > 0 && els.every((e) => e.disabled || e.closest('fieldset')?.disabled));
      if ((await off('.plan-num input[type="number"]')) === speed) throw new Error(`speed targets in ${ph}: want ${speed ? 'on' : 'off'}`);
      if ((await off('[data-act="steer-redirect"]')) === redirect) throw new Error(`Redirect in ${ph}: want ${redirect ? 'on' : 'off'}`);
      if (!(await off('.plan-opt input'))) throw new Error('deployment looks editable');
      if (await off('.plan-editor textarea')) throw new Error('nudge is off');
      if (speed) await p.getByText('Changes the plan, and so the layout saved when the engine phase starts, which the engine runs. Agents aren’t told.').first().waitFor();
      if (redirect) { await p.click('[data-act="steer-redirect"]'); await p.getByText('the re-plan happens in the loop').first().waitFor(); }
    } })),
    ...(STEER_PROOF ? [] : [{ name: 'control-not-proven', path: `/runs/${PROOF}/plan?mock=steer`, wait: '.plan-editor', allowNet: true, prepare: inPhase('plan', 'running'), act: async (p) => {
      const t = await p.locator('main').innerText(); if (!/the test that shows what this changes is not in this version/.test(t)) throw new Error('an unproven control must say so'); } }]),
    { name: 'steer-live-plan', path: `/runs/${PROOF}/plan`, wait: '.plan-editor', prepare: steerLive, act: async (p) => { await p.locator('#change-plan').scrollIntoViewIfNeeded(); } },
  ] : []),
  { name: 'flag-results-table', path: `/results/${FLAG}`, wait: '.results .chart-svg', act: async (p) => { await p.click('.results .seg button:nth-child(2)'); await p.waitForSelector('.results table[aria-label="Every point on the chart"]'); } },
  { name: 'flag-report-print', path: `/runs/${FLAG}/report`, media: 'print', wait: '.report .chart-svg', doc: 'app_report_print' },
  // a finished dry run
  ...(DRY ? [
    { name: 'dry-overview', path: `/runs/${DRY}`, wait: '.hero, .failure-card, .now-card' },
    // a dry run's points are short-mode simulations, not standard results: the page says so and lists them apart
    { name: 'dry-performance', path: `/runs/${DRY}/performance`, wait: '.chart-svg, .card', act: async (p) => {
      // wait for the tab's own settled state (its chart, or its empty state), not the first card on the page: the run's
      // header cards come first, and asserting then raced the tab (light failed, dark passed, r1204o, Dec 4)
      await p.waitForFunction(() => !!document.querySelector('main .chart-svg') || /No standard result yet|No measurements yet/.test(document.querySelector('main')?.textContent ?? ''), null, { timeout: 20000 });
      const std = await p.evaluate(async (id) => ((await (await fetch(`/api/v1/runs/${id}`)).json()).pareto?.ours?.latest ?? []).some((x) => String(x.mode).startsWith('official')), DRY);
      if (!std && !(/No standard result yet/.test(await p.locator('main').innerText()) && await p.locator('.dev-runs').count())) throw new Error('without a standard result the page must say so and list the development runs'); } },
    { name: 'dry-optimizations', path: `/runs/${DRY}/optimizations`, wait: '.lever-table', act: async (p) => { await p.click('.lever-table tbody tr.clickable >> nth=0'); } },
    { name: 'dry-optimizations-filter', path: `/runs/${DRY}/optimizations`, wait: '.lever-table', act: async (p) => { await p.click('.chip:has-text("Rejected")'); } },
    { name: 'dry-correctness', path: `/runs/${DRY}/correctness`, wait: '.gate-table' },
    { name: 'dry-audit', path: `/runs/${DRY}/audit`, wait: '.audit-table' },
    { name: 'dry-report', path: `/runs/${DRY}/report`, wait: '.report', act: async (p) => {
      const std = await p.evaluate(async (id) => ((await (await fetch(`/api/v1/runs/${id}`)).json()).pareto?.ours?.latest ?? []).some((x) => String(x.mode).startsWith('official')), DRY);
      if (std) await p.waitForSelector('.report .chart-svg');
      else if (!/No standard result yet/.test(await p.locator('.report').innerText())) throw new Error('without a standard result the report must say so'); } },
  ] : []),
  ...(DRY_BUDGET ? [{ name: 'dry-budget-overview', path: `/runs/${DRY_BUDGET}`, wait: '.hero, .failure-card, .now-card' }] : []),
  ...(REFUSED ? [{ name: 'refused-overview', path: `/runs/${REFUSED}`, wait: '.hero, .failure-card, .now-card', doc: 'app_refused' }, { name: 'refused-performance', path: `/runs/${REFUSED}/performance`, wait: '.state' }] : []),
  ...(ACTIVE ? [{ name: 'active-overview', path: `/runs/${ACTIVE}`, wait: '.hero, .failure-card, .now-card' }] : []),
  ...(PROOF ? [
    { name: 'proof-overview', path: `/runs/${PROOF}`, wait: '.hero, .failure-card, .now-card', act: async (p) => { await settled(p); }, doc: 'app_proof_overview' },
    { name: 'proof-plan', path: `/runs/${PROOF}/plan`, wait: '.plan-figs, .state', act: async (p) => { await settled(p); }, doc: 'app_proof_plan' },
    { name: 'proof-performance', path: `/runs/${PROOF}/performance`, wait: '.chart-svg, .state', doc: 'app_proof_performance' },
    { name: 'proof-optimizations', path: `/runs/${PROOF}/optimizations`, wait: '.lever-table, .state', doc: 'app_proof_optimizations' },
    { name: 'proof-correctness', path: `/runs/${PROOF}/correctness`, wait: '.gate-table, .state', act: async (p) => { await p.waitForTimeout(800); }, doc: 'app_proof_correctness' },
    { name: 'proof-report', path: `/runs/${PROOF}/report`, wait: '.report', doc: 'app_proof_report' },
    // a plan erratum as lane P would set it (plan.errata), injected into the detail response
    { name: 'proof-plan-errata', path: `/runs/${PROOF}/plan`, wait: '.banner', prepare: async (p) => p.route(`**/api/v1/runs/${PROOF}`, async (r) => {
      const res = await r.fetch();
      const d = await res.json();
      if (d.plan) d.plan.errata = ['Computed with a weight-size error (48.9 GB assumed, 20.2 GB actual); predictions understate KV capacity. Fixed for later runs.'];
      await safe(r, { response: res, json: d });
    }) },
  ] : []),
  // states of the run page
  { name: 'run-loading', path: `/runs/${FLAG}`, prepare: hang(`**/api/app/runs/${FLAG}`), settle: 600 },
  { name: 'run-error', path: `/runs/${FLAG}`, prepare: fail(`**/api/app/runs/${FLAG}`), wait: '.state.tone-bad', allowNet: true },
  { name: 'run-notfound', path: '/runs/no-such-run', wait: '.state', allowNet: true },
  { name: 'page-notfound', path: '/nowhere', wait: '.state' },
  // keyboard
  { name: 'keyboard-focus', path: '/runs', wait: '.runs-table tbody tr', act: async (p) => { for (let i = 0; i < 4; i++) await p.keyboard.press('Tab'); }, viewportOnly: true },
].filter((c) => c.name.includes(only));

async function launchBrowser() {
  try {
    return await chromium.launch({ headless: true });
  } catch {
    return chromium.launch({ channel: 'chrome', headless: true });
  }
}

const browser = await launchBrowser();
const report = [];
let failures = 0;

for (const c of cases) for (const w of widths) {
  const ctx = await browser.newContext({ viewport: { width: w, height: Math.round(w * 0.5625) }, deviceScaleFactor: 1, colorScheme: 'light' });
  const page = await ctx.newPage();
  if (theme === 'dark') await page.addInitScript(() => { try { localStorage.setItem('arc.theme', 'dark'); } catch {} });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  // never launch, stop or resume a real run
  await page.route('**/api/v1/runs', (r) => (r.request().method() === 'POST'
    ? r.fulfill({ status: c.launch?.status ?? 201, contentType: 'application/json', body: JSON.stringify(c.launch?.body ?? { id: DRY ?? FLAG, status: 'running' }) })
    : r.fallback()));
  await page.route(/\/api\/v1\/runs\/[^/]+\/(stop|resume)$/, (r) => r.fulfill({ contentType: 'application/json', body: '{"ok":true}' }));
  // never steer a real run: every steering write is answered here (a case's own fixture may answer first)
  await page.route(/\/api\/v1\/runs\/[^/]+\/(nudge|redirect|pause|review-window|proposals\/[^/]+\/(edit|approve|veto)|proposals\/reorder)$/,
    (r) => (r.request().method() === 'GET' ? r.fallback() : r.fulfill({ contentType: 'application/json', body: '{"ok":true,"pending":true,"orchestrator_alive":false}' })));
  // no test ever steers a real run through the data service either: every steering write is answered here
  await page.route(/\/api\/app\/runs\/[^/]+\/steer\/.+$/, (r) => (r.request().method() === 'GET' ? r.fallback()
    : r.fulfill({ contentType: 'application/json', body: '{"ok":true,"pending":true,"orchestrator_alive":false,"note":"answered by the test harness"}' })));
  if (!c.frameOk) await page.route('http://127.0.0.1:18310/**', (r) => r.fulfill({ contentType: 'text/html', body: '<html><body></body></html>' }));
  if (c.prepare) await c.prepare(page);
  if (c.media) await page.emulateMedia({ media: c.media });
  const t0 = Date.now();
  let error = null;
  try {
    await page.goto(base + c.path, { waitUntil: 'domcontentloaded' });
    if (c.wait) await page.waitForSelector(c.wait, { timeout: 15000 });
    await page.evaluate(() => document.fonts.ready);
    if (c.act) await c.act(page);
    await page.waitForTimeout(c.settle ?? 500);
  } catch (e) {
    error = String(e).split('\n')[0];
  }
  if (!c.viewportOnly) await page.evaluate(() => window.scrollTo(0, 0));
  const file = join(shots, `${c.name}-${w}${sfx}.png`);
  await page.screenshot({ path: file, fullPage: !c.viewportOnly });
  const checks = await page.evaluate(({ ignore }) => {
    const vw = document.documentElement.clientWidth;
    const overflow = [];
    if (document.documentElement.scrollWidth > vw + 1) overflow.push(`page scrollWidth ${document.documentElement.scrollWidth} > ${vw}`);
    for (const el of document.querySelectorAll('body *')) {
      if (el.closest('.tooltip, .toast, iframe, .table-wrap, .sr-only') || el.matches('.tooltip, .toast, .sr-only')) continue;
      const r = el.getBoundingClientRect();
      if (r.width && r.right > vw + 1) {
        const st = getComputedStyle(el);
        if (st.visibility !== 'hidden' && st.display !== 'none') overflow.push(`${el.tagName.toLowerCase()}.${String(el.className?.baseVal ?? el.className).split(' ')[0]} right=${Math.round(r.right)}`);
      }
    }
    for (const tw of document.querySelectorAll('.table-wrap')) if (tw.scrollWidth > tw.clientWidth + 1) overflow.push(`table scrolls: ${tw.scrollWidth} > ${tw.clientWidth}`);
    const visible = (el) => {
      const closed = el.closest('details:not([open])');
      if (closed && !el.closest('summary')) return false;
      for (let e = el; e && e !== document.body; e = e.parentElement) {
        const st = getComputedStyle(e);
        if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return false;
        if (e.hidden) return false;
      }
      return true;
    };
    const boxes = [];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (!n.textContent.trim()) continue;
      const el = n.parentElement;
      if (!el || el.closest('script, style, .tooltip, .toast, .sr-only, option, select' + (ignore ? `, ${ignore}` : '') + (window.scrollY > 0 ? ', .shell-header' : ''))) continue;
      if (!visible(el)) continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      for (const r0 of range.getClientRects()) {
        let r = { left: r0.left, right: r0.right, top: r0.top, bottom: r0.bottom };
        for (let e = el; e && e !== document.body; e = e.parentElement) {
          const st = getComputedStyle(e);
          if (st.overflow === 'visible' && st.overflowX === 'visible' && st.overflowY === 'visible') continue;
          const c = e.getBoundingClientRect();
          r = { left: Math.max(r.left, c.left), right: Math.min(r.right, c.right), top: Math.max(r.top, c.top), bottom: Math.min(r.bottom, c.bottom) };
        }
        if (r.right - r.left > 1 && r.bottom - r.top > 1) boxes.push({ el, r, t: n.textContent.trim().slice(0, 40) });
      }
    }
    const overlaps = [];
    for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i];
      const b = boxes[j];
      if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const x = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left);
      const y = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
      if (x > 2 && y > 3) overlaps.push(`"${a.t}" x "${b.t}" (${Math.round(x)}x${Math.round(y)} at ${Math.round(a.r.left)},${Math.round(a.r.top)})`);
      if (overlaps.length > 20) break;
    }
    const bad = [];
    const parts = [];
    const tw2 = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = tw2.nextNode(); n; n = tw2.nextNode()) if (n.parentElement && !n.parentElement.closest('.code, script, style') && visible(n.parentElement)) parts.push(n.textContent);
    const txt = parts.join(' ');
    for (const word of ['undefined', 'NaN', 'null', '[object Object]', 'TODO', 'lorem ipsum', 'Infinity']) {
      const re = new RegExp(`(^|[^A-Za-z])${word.replace(/[[\]]/g, '\\$&')}(?! Fabric)([^A-Za-z]|$)`, 'i');
      if (re.test(txt)) bad.push(word);
    }
    return { overflow: overflow.slice(0, 10), overlaps, bad };
  }, { ignore: c.overlapIgnore ?? '' });
  const errs = errors.filter((e) => !(c.allowNet && /Failed to load resource|status of (4|5)\d\d/.test(e)));
  const ok = !error && !errs.length && !checks.overflow.length && !checks.overlaps.length && !checks.bad.length;
  if (!ok) failures++;
  report.push({ case: c.name, width: w, theme, ok, ms: Date.now() - t0, error, consoleErrors: errs, ...checks, file });
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${c.name}-${w}${sfx}${error ? `  ${error}` : ''}${errs.length ? `  console: ${errs.slice(0, 2).join(' | ')}` : ''}${checks.overflow.length ? `  overflow: ${checks.overflow.slice(0, 3).join('; ')}` : ''}${checks.overlaps.length ? `  overlap: ${checks.overlaps.slice(0, 3).join('; ')}` : ''}${checks.bad.length ? `  text: ${checks.bad.join(', ')}` : ''}`);
  if (toDocs && c.doc && ok) copyFileSync(file, join(docsImg, `${c.doc}_${w}${theme === 'dark' ? '_dark' : ''}.png`));
  await ctx.close();
}
await browser.close();
writeFileSync(join(shots, `report${sfx}.json`), JSON.stringify({ base, widths, cases: report.length, failures, report }, null, 1));
console.log(`\n${report.length - failures}/${report.length} passed`);
process.exit(failures ? 1 : 0);
