// Every page of the app against a live data service, read-only: fails on any client-side error and on any page that
// says it could not read something (the lead, Dec 4: a run folder with no model broke the records check on every page
// for an hour and no test saw it, because the page tests run against fixed data).
//
//   node app/scripts/live_routes.mjs --base http://127.0.0.1:8449 [--out logs/routes] [--width 1440] [--limit N] [--only REGEX]
//
// It lists every run the app lists (/api/app/stage-runs, /api/app/runs, /api/v1/runs) and opens, one at a time in one
// browser: the run lists, a new run, each model's Results, each run's stage page and its v0.5, v1, v2 and v3 pages, and each results run's
// older pages (every tab, its report, its results). Any request other than GET is refused before it leaves the
// browser, so nothing is written to any run. Exit 1 when a page fails; the report names each page and why.
import { chromium } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const base = opt('base', process.env.APP_URL ?? 'http://127.0.0.1:8449').replace(/\/$/, '');
const out = opt('out', null);
const width = Number(opt('width', 1440));
const limit = Number(opt('limit', 0)) || Infinity;
const only = opt('only', null) ? new RegExp(opt('only', '')) : null;   // just the pages whose path matches
// what a page says when it could not read its data (banners, notices, error states)
const COULD_NOT = /could not (check|read|load|be read|be shown)|couldn.t (load|read)|not readable|something went wrong|failed to load|unreadable/i;

const getJson = async (path) => { const r = await fetch(base + path); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); };
const ids = { stage: [], app: [], launcher: [] };
const listErrors = [];
for (const [k, path] of [['stage', '/api/app/stage-runs'], ['app', '/api/app/runs'], ['launcher', '/api/v1/runs']]) {
  try { ids[k] = ((await getJson(path)).runs ?? []).map((r) => r.id).filter(Boolean); } catch (e) { listErrors.push(String(e.message ?? e)); }
}
// the app's screens (the approved v2, Dec 4, and the pages it kept), each model's pages, and each run's live page
const pages = new Set(['/runs', '/next/runs', '/runs/new', '/models', '/home', '/home/v1', '/deployments', '/settings', '/launch', '/alerts', '/insights', '/operations']);
try { for (const m of (await getJson('/api/app/models')).models ?? []) for (const t of ['', '/roofline', '/deployment', '/deployments', '/research/v1', '/results', '/compare']) pages.add(`/models/${encodeURIComponent(m.slug)}${t}`); } catch (e) { listErrors.push(String(e.message ?? e)); }
for (const id of ids.stage.slice(0, limit)) for (const t of ['', '/v1']) pages.add(`/run/${encodeURIComponent(id)}${t}`);
for (const id of [...new Set([...ids.stage, ...ids.app])].slice(0, limit)) {
  const e = encodeURIComponent(id);
  for (const p of [`/next/runs/${e}`, `/next/runs/${e}/v0.5`, `/next/runs/${e}/v1`, `/next/runs/${e}/v2`, `/next/runs/${e}/v3`]) pages.add(p);
}
for (const id of ids.app) {
  const e = encodeURIComponent(id);
  for (const t of ['', '/plan', '/performance', '/optimizations', '/correctness', '/live', '/audit', '/report']) pages.add(`/runs/${e}${t}`);
  pages.add(`/results/${e}`);
}
for (const id of ids.launcher.slice(0, limit)) pages.add(`/runs/${encodeURIComponent(id)}`);

const results = [];
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const ctx = await browser.newContext({ viewport: { width, height: 900 } });
  // read-only: nothing but GET leaves the browser
  await ctx.route('**/*', (r) => (r.request().method() === 'GET' ? r.continue() : r.abort('blockedbyclient')));
  for (const path of [...pages].filter((p) => !only || only.test(p))) {
    const page = await ctx.newPage();
    const errs = [];
    page.on('pageerror', (e) => errs.push(`page error: ${String(e.message ?? e).slice(0, 300)}`));
    // a failed request is named by its URL (the browser's own "Failed to load resource" line names none)
    page.on('console', (m) => { if (m.type() === 'error' && !/blockedbyclient|ERR_BLOCKED_BY_CLIENT|^Failed to load resource/.test(m.text())) errs.push(`console: ${m.text().slice(0, 300)}`); });
    // a 404 whose answer says the thing is not there yet ("no profile of this model on this machine yet") is the page's
    // own "not measured" state, shown as such: not a failure. Every other 4xx and 5xx is.
    const pending = [];
    page.on('response', (r) => {
      if (r.status() < 400 || !r.url().startsWith(base)) return;
      const what = `${r.status()} from ${r.url().replace(base, '')}`;
      pending.push(r.status() === 404 ? r.text().then((t) => { if (!/\byet\b/.test(t)) errs.push(what); }).catch(() => errs.push(what)) : Promise.resolve(errs.push(what)));
    });
    const t0 = Date.now();
    try {
      await page.goto(base + path, { waitUntil: 'domcontentloaded', timeout: 30000 });
      await page.waitForLoadState('networkidle', { timeout: 20000 }).catch(() => {});   // pages that poll never go idle
      await page.waitForTimeout(1500);
      await Promise.all(pending);
      const said = await page.evaluate((re) => {
        const rx = new RegExp(re.source, re.flags);
        return [...document.querySelectorAll('.banner, .state, .nx-notice, [role="alert"], .empty-state')]
          .map((n) => n.innerText.trim()).filter((t) => rx.test(t)).map((t) => t.slice(0, 240));
      }, { source: COULD_NOT.source, flags: COULD_NOT.flags });
      for (const s of said) errs.push(`says: ${s}`);
    } catch (e) {
      errs.push(`did not load: ${String(e.message ?? e).slice(0, 200)}`);
    }
    results.push({ path, ok: errs.length === 0, ms: Date.now() - t0, errors: errs });
    await page.close();
  }
} finally { await browser.close(); }

const failed = results.filter((r) => !r.ok);
const report = { t: new Date().toISOString(), base, pages: results.length, failed: failed.length, list_errors: listErrors, results };
if (out) { mkdirSync(out, { recursive: true }); const f = `${out}/${report.t.replace(/[:.]/g, '-')}.json`; writeFileSync(f, JSON.stringify(report, null, 1)); writeFileSync(`${out}/latest.json`, JSON.stringify(report, null, 1)); console.log(`report: ${f}`); }
for (const r of failed) console.log(`FAIL ${r.path}\n  ${r.errors.join('\n  ')}`);
for (const e of listErrors) console.log(`FAIL list: ${e}`);
console.log(`${results.length - failed.length}/${results.length} pages read without an error${listErrors.length ? `; ${listErrors.length} run lists unreadable` : ''}`);
process.exit(failed.length || listErrors.length ? 1 : 0);
