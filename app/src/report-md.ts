// The run report as Markdown: the same facts as the report page, for download.
import type { LedgerPage, RunDetail } from './api';
import { PRODUCT } from './config';
import { dateFull, dateTime, int, isNum, micros, num, pct, ratio, sci, seconds, usd } from './format';
import {
  cleanLeverTitle, compareSameLoad, correctness, hardwareLabel, headline, kernelRows, LEVER_STATE_INFO, LEVER_STATES, leverGain, mergedLevers, stateOf,
  modelName, modeShort, phaseLabel, std, refEngine, refLabel, spendInfo, statusInfo, usersLabel, verdictLabel, workloadLabel,
} from './model';
import { targets } from './pages/parts';

export function reportMarkdown(run: RunDetail, ledger: LedgerPage | null): string {
  const ref = refLabel(refEngine(run));
  const hl = headline(run);
  const sp = spendInfo(run);
  const L: string[] = [];
  L.push(`# ${modelName(run.model)} on ${hardwareLabel(run.hardware)}`, '');
  L.push(`Inference optimization report. ${workloadLabel(run.workload)}, compared with ${ref} on the same GPUs.`, '');
  if (run.dry_run) L.push('> **Dry run.** GPU jobs and agents were simulated. Every number in this report is simulated; nothing was spent.', '');
  L.push('| | |', '|---|---|');
  L.push(`| Run | \`${run.id}\` |`, `| Model | ${run.model} |`, `| Hardware | ${hardwareLabel(run.hardware)} |`, `| Status | ${statusInfo(run.status).label} |`,
    `| Started | ${dateFull(run.created)} |`, `| Spend | ${usd(sp.used)} of ${usd(sp.budget)}${sp.simulated ? ' (simulated)' : ''} |`, '');
  L.push('## Result', '');
  L.push(hl.kind === 'result' ? `**${hl.text}.** ${hl.context}.` : `${hl.text}. ${hl.context}`, '');
  if (run.stop) L.push(`Stopping rule: **${verdictLabel(run.stop.verdict)}**. ${run.stop.reason ?? ''}`, '');
  const same = compareSameLoad(std(run.pareto?.ours?.latest), std(run.pareto?.reference?.points));
  if (same.length) {
    L.push(`| Load | Mode | Yours, total tok/s/GPU | ${ref} | Ratio | Yours, interactivity (tok/s/user) | ${ref} | TTFT, yours | ${ref} |`, '|---|---|--:|--:|--:|--:|--:|--:|--:|');
    for (const c of same) L.push(`| ${usersLabel(c.conc)} | ${modeShort(c.mode)} | ${int(c.ours.y)} | ${int(c.ref.y)} | ${ratio(c.tput)} | ${num(c.ours.x)} | ${num(c.ref.x)} | ${seconds(c.ours.ttft)} | ${seconds(c.ref.ttft)} |`);
    L.push('');
  }
  const ts = targets(run);
  if (ts.length) {
    L.push('### Targets', '');
    for (const t of ts) L.push(`- ${t.state === 'met' ? 'Met' : t.state === 'not_met' ? 'Not met yet' : 'Not measured yet'}: ${t.text}. ${t.detail}.`);
    L.push('');
  }
  L.push('## Progress', '');
  for (const p of run.phases ?? []) L.push(`- **${phaseLabel(p.name)}**: ${p.state}${p.ended ? ` (${dateTime(p.ended)})` : ''}${p.summary ? `. ${p.summary}` : ''}`);
  L.push('');
  const levers = run.levers ?? [];
  if (levers.length) {
    L.push('## Optimizations', '');
    const ml = mergedLevers(run);
    L.push(LEVER_STATES.map((s) => `${LEVER_STATE_INFO[s].label} ${levers.filter((l) => stateOf(l, run, ml) === s).length}`).join(' · '), '');
    L.push('| Optimization | Status | Measured gain | Evidence |', '|---|---|---|---|');
    for (const l of levers) {
      const g = leverGain(l, run.gates ?? []);
      L.push(`| ${cleanLeverTitle(l.lever).replace(/\|/g, '/')} | ${LEVER_STATE_INFO[stateOf(l, run, ml)].label} | ${g?.text ?? ''} | ${String(l.evidence ?? '').replace(/\|/g, '/').slice(0, 240)} |`);
    }
    L.push('');
  }
  const ks = kernelRows(run.kernels ?? []);
  if (ks.length) {
    L.push('### Kernel rewrites', '', '| Kernel | Status | Before | After | Speedup | Floor | Correctness |', '|---|---|--:|--:|--:|--:|---|');
    for (const k of ks) {
      const sp2 = k.speedup !== null ? ratio(k.speedup) : k.speedupRange ? `${ratio(k.speedupRange[0])} to ${ratio(k.speedupRange[1])}` : '';
      L.push(`| ${k.id} ${k.title} | ${k.status.label} | ${micros(k.before)} | ${micros(k.after)} | ${sp2} | ${micros(k.floor)} | ${k.correctness.label} |`);
    }
    L.push('');
  }
  const vm = correctness(run);
  L.push('## Correctness', '');
  for (const a of vm.accuracy) L.push(`- ${a.label}: ${a.evalName} ${isNum(a.ours) ? pct(a.ours) : 'not measured'}${isNum(a.oursErr) ? ` ± ${num(a.oursErr * 100)}` : ''}${isNum(a.ref) ? `; ${ref} ${pct(a.ref)}` : ''}${isNum(a.floor) ? `; must stay above ${pct(a.floor)}` : ''}.`);
  for (const f of vm.fidelity) {
    const v = (x: number | null) => (isNum(x) ? (f.unit === 'pct' ? pct(x) : f.unit === 'sci' ? sci(x) : num(x)) : '');
    L.push(`- ${f.label}: ${v(f.ours)}${isNum(f.band) ? ` (${f.bandLabel}: ${v(f.band)}; ${f.within ? 'inside' : 'outside'})` : ''}.`);
  }
  L.push(`- Gated changes: ${vm.counts.total} (${vm.counts.passed} passed, ${vm.counts.rejected} rejected, ${vm.counts.parked} no clear gain).`, '');
  if (ledger) {
    L.push('## Verification', '');
    L.push(`Every number above comes from the run's append-only ledger, hash-chained per stream. Chain check: **${ledger.ok ? 'intact' : 'BROKEN'}**, ${int(ledger.total)} records.`, '');
    L.push('| Stream | Records | Latest hash |', '|---|--:|---|');
    for (const s of ledger.streams) L.push(`| ${s.name} | ${s.records} | \`${s.head ?? ''}\` |`);
    L.push('');
  }
  L.push(`_Generated by ${PRODUCT.name} on ${dateFull(Date.now() / 1000)} from run \`${run.id}\`._`, '');
  return L.join('\n');
}
