// Exercises every steering control against a STAGED launcher (lane S's API on a scratch ARC_HOME, dry runs only).
// It writes: nudges, plan edits, queue vetoes and reorders, pause and resume. Never point it at the real launcher.
//   APP_URL=http://127.0.0.1:8447 RUN=<a scratch dry run> OP_TOKEN=<the scratch operator token> node scripts/steer-staged.mjs
// Screenshots go to app/shots/staged/; each step prints what the steering API holds afterwards.
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const base = process.env.APP_URL;
const rid = process.env.RUN;
const token = process.env.OP_TOKEN;
if (!base || !rid || !token || /:8440|:8442|:8443/.test(base)) {
  console.error('needs APP_URL (a dev server on the staged launcher), RUN and OP_TOKEN; refuses the real servers');
  process.exit(2);
}
const out = join(dirname(fileURLToPath(import.meta.url)), '..', 'shots', 'staged');
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ headless: true }).catch(() => chromium.launch({ channel: 'chrome', headless: true }));
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
const api = async () => (await page.request.get(`${base}/api/v1/runs/${rid}/proposals`)).json();
const shot = (n) => page.screenshot({ path: join(out, `${n}.png`), fullPage: true });
const signIn = async () => {
  if (await page.locator('#op-title').count()) {
    await page.fill('input[aria-label="Your name"]', 'lane-u-test');  // never the owner's name; add lane-u-test to the scratch home's owners list
    await page.fill('input[aria-label="Operator token"]', token);
    await page.click('.dialog-foot .btn-primary');
  }
};
const only = process.env.ONLY ?? '';  // a substring of the step names to run (default: all)
const step = async (name, f) => {
  if (only && !name.includes(only)) return;
  try { await f(); await page.waitForTimeout(1500); const s = await api(); console.log(`ok   ${name}: paused=${s.paused} pending=${(s.pending ?? []).length} refused=${(s.refused ?? []).length} nudges=${(s.nudges ?? []).length} proposals=${(s.proposals ?? []).map((p) => `${p.id}:${p.status}`).join(',')}`); }
  catch (e) { console.log(`FAIL ${name}: ${String(e).split('\n')[0]}`); }
  await shot(name);
};

await page.goto(`${base}/runs/${rid}`);
await page.waitForSelector('.steer-card', { timeout: 20000 });
await step('01-overview-live', async () => {
  if (await page.locator('.steer-card').getByText('Steering preview').count()) throw new Error('still the preview');
});
await step('02-nudge-run', async () => {
  await page.locator('.steer-card textarea').fill('Measure 1 and 8 users first; skip CP for this model');
  await page.locator('.steer-card [data-act="nudge-send"]').click();
  await page.waitForTimeout(300);
  await signIn();
  await page.waitForSelector('.steer-card .st-item');
});
await step('03-pause', async () => { await page.click('[data-act="steer-pause"]'); await page.waitForSelector('[data-act="steer-resume"]', { timeout: 20000 }); });
await step('04-resume', async () => { await page.click('[data-act="steer-resume"]'); await page.waitForSelector('[data-act="steer-pause"]', { timeout: 20000 }); });
await page.goto(`${base}/runs/${rid}/plan`);
await page.waitForSelector('.plan-editor', { timeout: 20000 });
await step('05-plan-edit', async () => {
  const opts = page.locator('.plan-opt input');
  if (await opts.count() > 1) await opts.last().check();
  await page.locator('.plan-num input').first().fill('80');
  await page.click('[data-act="plan-apply"]');
  await page.waitForTimeout(500);
  await signIn();
});
await step('06-plan-nudge', async () => {
  await page.locator('.plan-editor textarea').fill('Try a host-memory KV tier first');
  await page.locator('.plan-editor [data-act="nudge-send"]').click();
});
await step('07-redirect', async () => {
  await page.click('[data-act="steer-redirect"]');
  await page.waitForSelector('.cmd');
  await page.locator('.cmd textarea').fill('Focus on decode at 8 users');
  await page.click('.cmd .btn-primary');
});
await page.goto(`${base}/runs/${rid}/optimizations`);
await page.waitForSelector('#queue', { timeout: 20000 });
await step('08-queue', async () => {
  if (!(await page.waitForSelector('.queue-item', { timeout: 15000 }).catch(() => null))) { console.log('     (no optimization queue yet)'); return; }
  await page.locator('.queue-item button[aria-label$="down"]').first().click();
  await page.waitForTimeout(800);
  await signIn();
  await page.waitForTimeout(800);
  await page.locator('.queue-item [data-act="lever-veto"]').last().click();
});
console.log(errors.length ? `console errors: ${errors.slice(0, 3).join(' | ')}` : 'no console errors');
await browser.close();
