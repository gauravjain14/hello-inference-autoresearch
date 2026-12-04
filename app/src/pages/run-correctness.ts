// Correctness: every change is gated. Accuracy against the reference, output fidelity against the reference's own
// band, every gate's verdict, and the operator tests.
import type { Gate, RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, int, isNum, num, pct, sci } from '../format';
import { bandBullet, klStrip } from '../charts/dots';
import { cleanLeverTitle, correctness, gateGain, isActive, refEngine, refLabel, type AccuracyRow, type FidelityRow } from '../model';
import { loadExtras, type RunExtras } from '../run-extras';
import { badge, card, emptyState, simTag, stat, statusIcon, tip } from '../ui';
import { icon } from '../icons';
import { fidelitySection } from './results';
import { countVerdicts } from '../model';
import { qualityCard, qualityOf, settingsQualityCard, type SettingGroup } from '../quality';

export function correctnessTab(el: HTMLElement, run: RunDetail): void {
  const vm = correctness(run);
  const ref = refLabel(refEngine(run));
  const sim = run.dry_run;

  const acc = vm.accuracy[vm.accuracy.length - 1];
  const fidWithin = vm.fidelity.filter((f) => f.within !== null);
  const verdicts: { word: string }[] = (run as any).extras?.verdicts ?? [];
  const newest = [...(qualityOf(run)?.rows ?? [])].filter((r) => r.bench === 'gsm8k' && r.engine_commit && r.ours && r.ours.n === r.ours.of).sort((a, b) => (b.ours!.measured_at ?? '').localeCompare(a.ours!.measured_at ?? ''))[0];
  const summary = h('div', { class: 'grid cols-3' },
    card({ body: stat({ label: 'Changes gated', value: int(vm.counts.total), sub: vm.counts.total
      ? `${vm.counts.passed} confirmed, ${vm.counts.superseded ? `${vm.counts.superseded} superseded, ` : ''}${vm.counts.rejected} rejected, ${vm.counts.parked} no clear gain${vm.counts.running ? `, ${vm.counts.running} in progress` : ''}`
      : 'No change has reached the gate yet' }) }),
    newest ? card({ body: stat({ label: `GSM8K accuracy, engine ${newest.engine_commit}`, value: pct(newest.ours!.right / newest.ours!.n),
      sub: `${int(newest.ours!.right)} of ${int(newest.ours!.n)} right, the newest engine measured.${acc && isNum(acc.ours) ? ` Before it: ${pct(acc.ours)} on engine ${String((run.extras as any)?.correctness?.accuracy?.[0]?.commit ?? 'not recorded').split(' ')[0]}.` : ''}` }) })
      : card({ body: stat({ label: acc ? `${acc.evalName.split(' (')[0]} accuracy` : 'Accuracy', value: acc && isNum(acc.ours) ? pct(acc.ours) : 'Not measured',
      sub: acc ? accuracySub(acc, ref) : 'Runs with the reference outputs' }) }),
    // pass or fail only from explicit verdicts (lane A's gate_verdict records); otherwise a count of measurements
    verdicts.length
      ? card({ body: stat({ label: 'Fidelity verdicts', value: String(verdicts.length), sub: countVerdicts(verdicts.map((v) => v.word)).replace(/^\d+ verdicts?: /, '') }) })
      : card({ body: stat({ label: 'Output fidelity', value: fidWithin.length ? `${fidWithin.length} measured` : 'Not measured',
        sub: fidWithin.length ? `compared with ${vm.threshold !== null ? 'the gate threshold' : `${ref}'s own variation`}; pass or fail comes from a gate verdict` : 'Measured when the engine is built' }) }));

  const parts: HTMLElement[] = [];
  if (sim) parts.push(h('div', { class: 'row gap-half subtle' }, simTag(), 'Dry run: these checks ran against simulated engines.'));
  const q = qualityOf(run);
  const bySetting = (run.extras as any)?.quality_by_setting as SettingGroup[] | undefined;
  if (bySetting?.length) parts.push(settingsQualityCard(bySetting, (run.extras as any)?.release?.setting ?? null));
  if (q) parts.push(qualityCard(q, (run.extras as any)?.release?.commit ?? null));
  if (!(run.extras as any)?.release) parts.push(summary);
  if (verdicts.length) parts.push(card({ title: 'Fidelity and accuracy verdicts', sub: 'Each one judged by the gate against its baseline. A fidelity run that finished is a measurement, not a pass.', body: fidelitySection(run, vm) }));

  if ((run.extras as any)?.release) { el.append(h('div', { class: 'stack gap-3' }, ...parts)); return; }
  parts.push(card({ title: 'Output fidelity', sub: vm.fidelityIntro || `Outputs compared token by token with ${ref}`,
    body: vm.fidelity.length ? fidelityBlock(vm.fidelity, vm.gates, vm.threshold) : emptyState({ compact: true, icon: 'shield', title: 'Not measured yet' }),
    bodyCls: vm.fidelity.length ? 'flush-table' : undefined, foot: vm.refFloor ? refFloorNote(vm.refFloor, ref) : vm.note ?? undefined }));
  parts.push(card({ title: 'Accuracy', sub: 'Task accuracy on the same questions for the reference and every candidate',
    body: vm.accuracy.length ? accuracyTable(vm.accuracy, ref) : emptyState({ compact: true, icon: 'flask', title: 'Not measured yet' }), bodyCls: vm.accuracy.length ? 'flush' : undefined }));

  const act = isActive(run.status);
  const gatesHost = h('div', null, vm.gates.length ? gateTable(vm.gates, ref, null, act) : emptyState({ compact: true, icon: 'shield', title: 'No gated changes yet', body: 'Changes reach the gate during optimization.' }));
  if (vm.gates.length) loadExtras(run).then((x) => gatesHost.replaceChildren(gateTable(vm.gates, ref, x, act))).catch(() => {});
  parts.push(card({ title: 'Every gated change', sub: 'A change passes only if its outputs stay within the fidelity gate, accuracy holds, it is measurably faster, and its test fails when the bug it guards against is planted (the negative control). The orchestrator signs every verdict.',
    body: gatesHost, bodyCls: vm.gates.length ? 'flush' : undefined }));

  if (vm.tests.length) {
    const latest = vm.tests.slice(-8).reverse();
    const last = vm.tests[vm.tests.length - 1];
    parts.push(card({ title: 'Operator tests', sub: `Latest run ${last.passed ? 'passed' : 'failed'}, ${int(last.checks)} checks. ${vm.tests.filter((t) => t.passed).length} of ${vm.tests.length} runs passed in all; latest first.`, bodyCls: 'flush',
      body: h('table', { class: 'table compact' }, h('thead', null, h('tr', null, h('th', null, 'Result'), h('th', null, 'Scope'), h('th', { class: 'num' }, 'Checks'), h('th', null, 'Code'), h('th', { class: 'num' }, 'When'))),
        h('tbody', null, latest.map((t) => h('tr', null,
          h('td', null, statusIcon(t.passed ? 'checkCircle' : 'xCircle', t.passed ? 'good' : 'bad', t.passed ? 'Passed' : 'Failed')),
          h('td', { class: 'mono t-13 clamp-cell' }, t.selector === 'all' ? 'all tests' : t.selector),
          h('td', { class: 'num' }, int(t.checks)), h('td', { class: 'mono t-13' }, String(t.commit ?? '').split(' ')[0]),
          h('td', { class: 'num' }, dateTime(t.t)))))) }));
  }
  el.append(h('div', { class: 'stack gap-3' }, ...parts));
}

function accuracySub(a: AccuracyRow, ref: string): string {
  const bits: string[] = [];
  if (isNum(a.oursErr)) bits.push(`± ${num(a.oursErr * 100)} points`);
  if (isNum(a.n)) bits.push(`${int(a.n)} questions`);
  if (isNum(a.ref)) bits.push(`${ref} ${pct(a.ref)}`);
  else if (isNum(a.floor)) bits.push(`floor ${pct(a.floor, 0)}`);
  return bits.join(' · ');
}

function accuracyTable(rows: AccuracyRow[], ref: string): HTMLElement {
  return h('table', { class: 'table' },
    h('thead', null, h('tr', null, h('th', null, 'Measured'), h('th', { class: 'num' }, 'Yours'), h('th', { class: 'num' }, ref), h('th', { class: 'num' }, 'Must stay above'), h('th', null, 'Result'))),
    h('tbody', null, rows.map((a) => h('tr', null,
      h('td', null, h('div', { class: 'medium' }, a.label), h('div', { class: 'cell-sub' }, `${a.evalName}, ${a.metric}${isNum(a.n) ? `, ${int(a.n)} questions` : ''}`)),
      h('td', { class: 'num' }, isNum(a.ours) ? pct(a.ours) : '', isNum(a.oursErr) ? h('div', { class: 'cell-sub' }, `± ${num(a.oursErr * 100)}`) : null),
      h('td', { class: 'num' }, isNum(a.ref) ? pct(a.ref) : h('span', { class: 'faint' }, 'Not recorded')),
      h('td', { class: 'num' }, isNum(a.floor) ? pct(a.floor) : h('span', { class: 'faint' }, 'n/a'), a.floorLabel ? h('div', { class: 'cell-sub' }, a.floorLabel) : null),
      h('td', null, a.pass === null ? h('span', { class: 'faint' }, 'n/a') : h('span', { class: 'subtle t-13' }, a.pass ? 'Above the floor' : 'Below the floor'))))));
}

function fmt(f: FidelityRow, v: number | null): string {
  if (!isNum(v)) return '';
  return f.unit === 'pct' ? pct(v) : f.unit === 'sci' ? sci(v) : num(v);
}

function fidelityBlock(rows: FidelityRow[], gates: Gate[], threshold: number | null): HTMLElement {
  const kl = gates.filter((g) => isNum(g.fidelity?.kl_k3_mean) && g.fidelity!.kl_k3_mean! > 0)
    .filter((g) => typeof g.fidelity!.pass === 'boolean')  // drawn as passed or failed only from the gate's own verdict
    .map((g) => ({ label: cleanLeverTitle(g.lever), kl: g.fidelity!.kl_k3_mean!, pass: g.fidelity!.pass === true }));
  return h('div', { class: 'stack gap-3' },
    kl.length && threshold ? h('div', { class: 'stack gap-half kl-block' }, h('div', { class: 'stat-label' }, `Each gated change (${kl.length}); left of the line passes`), klStrip(kl, threshold),
      h('div', { class: 'legend' }, h('span', { class: 'legend-item' }, h('span', { class: 'legend-dot', style: { background: 'var(--good)' } }), 'Passed'),
        h('span', { class: 'legend-item' }, h('span', { class: 'x-key' }, '×'), 'Failed'))) : null,
    h('table', { class: 'table compact fid-table' },
      h('thead', null, h('tr', null, h('th', null, 'Measure'), h('th', { class: 'num' }, 'Yours'), h('th', { class: 'num' }, 'Compared with'), h('th', null, 'Where it sits'))),
      h('tbody', null, rows.map((f) => h('tr', null,
        h('td', null, h('div', { class: 'medium' }, f.label), h('div', { class: 'cell-sub' }, f.detail)),
        h('td', { class: 'num' }, fmt(f, f.ours)),
        h('td', { class: 'num' }, isNum(f.band) ? h('span', null, `${f.better === 'lower' ? '≤' : '≥'} ${fmt(f, f.band)}`, h('div', { class: 'cell-sub' }, f.bandLabel ?? '')) : h('span', { class: 'faint' }, 'No band')),
        h('td', null, isNum(f.ours) && isNum(f.band) ? h('div', { class: 'row gap-2' }, bandBullet({ ours: f.ours, band: f.band, better: f.better, unit: f.unit, width: 200 }),
          f.within === null ? null : h('span', { class: 'subtle t-13' }, f.within ? 'Inside' : 'Outside')) : null))))));
}

function refFloorNote(r: NonNullable<ReturnType<typeof correctness>['refFloor']>, ref: string): HTMLElement {
  return h('div', null, `For scale, ${ref} against itself on the same prompts: KL ${sci(r.prompt_kl_mean)} on prompts and ${sci(r.decode_kl_mean)} while generating; `,
    `${pct(r.top1_agreement)} same top-1 token. `, r.identical ? `${r.identical}.` : '');
}

function signedCell(x: RunExtras | null, g: Gate): HTMLElement {
  const s = x?.signatures.get(g.request);
  if (!x) return h('span', { class: 'faint' }, '');
  if (!s) return h('span', { class: 'faint' }, g.verdict ? 'Unsigned' : 'n/a');
  if (s.ok === true) {
    const el = statusIcon('shield', 'good', 'Signed, verified');
    tip(el, `The orchestrator signed this verdict (${s.scheme ?? 'HMAC-SHA256'}) and the launcher verified the signature.`);
    return el;
  }
  if (s.ok === false) return statusIcon('xCircle', 'bad', 'Signature invalid');
  const el = statusIcon('shield', 'neutral', 'Signed');
  tip(el, 'The orchestrator signed this verdict (HMAC-SHA256). The launcher checks signatures; this page shows its result once it reports it.');
  return el;
}

function negctlCell(x: RunExtras | null, g: Gate): HTMLElement {
  const n = x?.negctl.get(g.request);
  if (!x) return h('span', { class: 'faint' }, '');
  if (!n) return h('span', { class: 'faint' }, 'None');
  const el = n.passed === true ? statusIcon('checkCircle', 'good', 'Passed') : n.passed === false ? statusIcon('xCircle', 'bad', 'Failed') : statusIcon('circle', 'neutral', 'Pending');
  tip(el, () => h('div', null, h('div', null, 'The change\u2019s test must pass on the change and fail when the bug it guards against is planted. Passing both proves the test can catch the bug.'),
    n.test ? h('div', { class: 'mono', style: 'margin-top:4px' }, n.test) : null, n.why ? h('div', { style: 'margin-top:4px;color:var(--pop-text);opacity:.85' }, n.why) : null));
  return el;
}

function gateTable(gates: Gate[], ref: string, x: RunExtras | null, active = true): HTMLElement {
  const v = (g: Gate) => {
    if (!g.verdict) return active ? badge('In progress', 'accent', { dot: true, pulse: true }) : badge('Not judged', 'neutral', { title: 'The run ended before this gate reached a verdict.' });
    if ((g as any).mark?.superseded) return badge('Superseded, not a pass', 'warn', { icon: 'alert' });
    if (g.verdict === 'confirmed') return badge('Confirmed', 'good', { icon: 'checkCircle' });
    if (g.verdict === 'neutral') return badge('No clear gain', 'neutral', { icon: 'pause' });
    return badge('Rejected', 'bad', { icon: 'xCircle' });
  };
  const sorted = [...gates].sort((a, b) => (b.judged ?? b.requested ?? 0) - (a.judged ?? a.requested ?? 0));
  const rows = sorted.flatMap((g, i) => {
    const notes = (g as any).notes as { t: number; text: string }[] | undefined;
    const hasDetail = !!(notes?.length || g.steps?.length || g.reason);
    const id = `gate-${i}`;
    const tr = h('tr', { class: hasDetail ? 'clickable' : '', tabindex: hasDetail ? 0 : undefined, 'aria-expanded': hasDetail ? 'false' : undefined, 'aria-controls': hasDetail ? id : undefined },
      h('td', null, h('div', { class: 'row gap-1 top' }, hasDetail ? icon('chevronRight', 'row-chev') : h('span', { class: 'row-chev-space' }),
        h('div', { class: 'grow' }, h('div', { class: 'cell-title clamp-2' }, cleanLeverTitle(g.lever)),
          (g as any).mark?.superseded ? h('div', { class: 'cell-sub warn-text' }, (g as any).mark.superseded.status) : null,
          ((g as any).mark?.beside ?? []).map((x: string) => h('div', { class: 'cell-sub warn-text' }, x))))),
      h('td', null, v(g)),
      h('td', { class: 'num' }, isNum(g.fidelity?.kl_k3_mean) ? h('span', { class: g.fidelity!.pass === false ? 'bad-text' : '' }, sci(g.fidelity!.kl_k3_mean)) : steps(g)),
      h('td', { class: 'num' }, isNum(g.accuracy?.acc) ? h('span', { class: g.accuracy!.pass === false ? 'bad-text' : '' }, pct(g.accuracy!.acc)) : h('span', { class: 'faint' }, 'n/a')),
      h('td', { class: 'right' }, speedCell(g)),
      h('td', { class: 'nowrap' }, negctlCell(x, g)),
      h('td', { class: 'nowrap' }, signedCell(x, g)),
      h('td', { class: 'num' }, dateTime(g.judged ?? g.requested)));
    if (!hasDetail) return [tr];
    const detail = h('tr', { class: 'detail-row', hidden: true }, h('td', { colspan: 8, id }, h('div', { class: 'detail-grid' },
      gateReason(g) ? h('div', null, gateReason(g)) : null,
      g.steps?.length ? h('div', { class: 'stack gap-half' }, h('div', { class: 'stat-label' }, 'Steps recorded'),
        h('ul', { class: 'plain-list t-13' }, g.steps.map((st) => h('li', null, statusIcon(st.ok ? 'checkCircle' : 'xCircle', st.ok ? 'good' : 'bad', `${STEP_NAME[st.kind] ?? st.kind}, ${dateTime(st.t)}`)))),
        g.steps_planned?.length ? h('div', { class: 'subtle t-13' }, `Planned: ${g.steps_planned.join('; ')}`) : null) : null,
      notes?.length ? h('div', { class: 'stack gap-half' }, h('div', { class: 'stat-label' }, 'Notes'),
        h('ul', { class: 'plain-list t-13' }, notes.map((n) => h('li', null, h('span', { class: 'num subtle' }, dateTime(n.t)), ' ', n.text)))) : null)));
    const toggle = () => {
      const open = !!detail.hidden;
      detail.hidden = !open;
      tr.classList.toggle('expanded', open);
      tr.setAttribute('aria-expanded', String(open));
    };
    tr.addEventListener('click', toggle);
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    return [tr, detail];
  });
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table gate-table' },
    h('thead', null, h('tr', null, h('th', null, 'Change'), h('th', null, 'Verdict'), h('th', { class: 'num' }, `Divergence from ${ref}`), h('th', { class: 'num' }, 'Accuracy'), h('th', { class: 'right' }, 'Speed'), h('th', null, 'Negative control'), h('th', null, 'Verdict signature'), h('th', { class: 'num' }, 'When'))),
    h('tbody', null, rows)));
}

/** A gate's reason as written, except the tool's one-line list of checks ("c_agentx_c16: pass, ..."): there a pass can mean
 *  only that a measurement exists. Those gates show what was measured; verdicts are in the verdicts card. */
function gateReason(g: Gate): string | null {
  if (!g.reason || !/c_agentx_c16|op_tests:/.test(g.reason)) return g.reason ?? null;
  const p = (g as any).point;
  return isNum(p?.tput_per_gpu) ? `Measured with AgentX at 16 users: ${int(p.tput_per_gpu)} total tok/s/GPU, ${num(p.p90_intvty)} tok/s/user.` : null;
}

function speedCell(g: Gate): HTMLElement {
  const gn = gateGain(g);
  if (!gn) return h('span', { class: 'faint' }, 'n/a');
  return h('span', { class: ['gain', 'nowrap', gn.tone === 'good' ? 'good-text' : gn.tone === 'bad' ? 'bad-text' : 'subtle'] }, gn.text);
}

const STEP_NAME: Record<string, string> = { image_build_check: 'Engine image built', op_tests: 'Operator tests', full_model_4xH200: 'Full model on 4× H200' };

function steps(g: Gate): HTMLElement {
  if (!g.steps?.length) return h('span', { class: 'faint' }, 'n/a');
  const ok = g.steps.filter((s) => s.ok).length;
  return h('span', { class: 'subtle' }, `${ok} of ${g.steps_planned?.length ?? g.steps.length} steps finished`);
}
