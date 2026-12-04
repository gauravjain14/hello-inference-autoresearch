// Run: Plan. The deployment the run planned (phase 0) and ran with, the capabilities it turned on and off from the
// template engine's registry, and what it learned. Read from the run's detail, or its ledger until the detail has them.
import { slot } from '../palette';
import type { RunDetail, PlanPoint } from '../api';
import { h } from '../dom';
import { dateTime, int, num, seconds, usd } from '../format';
import { banner, button, card, emptyState, loadingBlock, statusIcon, tag, tip } from '../ui';
import { capabilityName, loadExtras, type Capability, type PlanResult, type RunExtras } from '../run-extras';
import { engineName } from './plan-step';
import { legend, paretoChart } from '../charts/pareto';
import type { Series } from '../charts/series';
import { onSteer, publishSteer, refreshSteer, steerClient } from '../steer';
import { planEditor, previewNote } from './steer-ui';
import { partMark } from '../errata';
import { accuracyWords, gsm8kSize } from '../accuracy';

const POOL: Record<string, string> = { serve: 'Serving', prefill: 'Prefill', decode: 'Decode', attention: 'Attention', ffn: 'Experts (FFN)' };

export function poolLine(pl: NonNullable<PlanResult['pools']>[number]): string {
  const bits = [pl.tp > 1 ? `TP${pl.tp}` : '', pl.pp > 1 ? `PP${pl.pp}` : '', pl.ep > 1 ? `EP${pl.ep}` : '', pl.dp_attention > 1 ? `DP-attention ${pl.dp_attention}` : '', pl.cp > 1 ? `CP${pl.cp}` : ''].filter(Boolean);
  const core = bits.join(' · ') || 'one GPU per copy';
  return `${POOL[pl.role] ?? pl.role}: ${pl.gpus} GPU${pl.gpus === 1 ? '' : 's'}, ${core}${pl.engines && pl.engines > 1 ? `, ${pl.engines} copies` : ''}`;
}

export function planLayoutName(p: PlanResult): string {
  const base = layoutCore(p);
  const hostKv = /host[ -]kv/i.test(`${p.label ?? ''} ${p.chosen ?? ''}`) || !!(p.deployment as any)?.host_kv;
  return hostKv ? `${base}, with a host-memory KV tier` : base;
}

function layoutCore(p: PlanResult): string {
  const d = p.deployment;
  if (d?.pd_ratio) return `Prefill/decode split, ${d.pd_ratio[0]} + ${d.pd_ratio[1]} GPUs`;
  if (d?.af_ratio) return `Attention/FFN split, ${d.af_ratio[0]} + ${d.af_ratio[1]} GPUs`;
  const s = p.pools?.[0];
  if (!s) return p.label ?? '';
  const copies = s.engines ?? 1;
  const core = s.dp_attention > 1 ? `Data-parallel attention with expert parallel ${s.ep}` : s.tp > 1 ? `Tensor parallel ${s.tp}` : 'One GPU per copy';
  return copies > 1 ? `${core}, ${copies} copies` : core;
}

/** The deployment, compact: for the Overview. */
export function deploymentBlock(run: RunDetail, x: RunExtras, compact = true): HTMLElement {
  const p = x.plan?.result;
  if (!p) return emptyState({ compact: true, icon: 'cpu', title: 'No plan yet', body: 'The run plans its deployment first, from the model and the hardware.' });
  const at = p.at_slo;
  const cal = p.calibration;
  // when nothing meets the service level, the plan's most interactive predicted point for its pick, labelled as such
  const curve = (p.curves?.[p.chosen ?? ''] ?? []).filter((q) => q.healthy !== false);
  const near = !at && curve.length ? curve.reduce((a, b) => (b.p90_intvty > a.p90_intvty ? b : a)) : null;
  const shown = at ?? near;
  const errata = (p.errata ?? []).map((e) => (typeof e === 'string' ? e : e?.text)).filter((e): e is string => !!e);
  return h('div', { class: 'stack gap-2' },
    errata.length ? banner('warn', 'alert', h('strong', null, `Known error${errata.length === 1 ? '' : 's'} in this plan. `),
      errata.length === 1 ? errata[0] : h('ul', { class: 'plain-list', style: 'margin-top:4px' }, errata.map((e) => h('li', null, e)))) : null,
    h('div', { class: 'row base gap-1 wrap' }, h('span', { class: 'big-num' }, `${int(p.gpus ?? run.hardware.count)}× ${run.hardware.gpu}`),
      h('span', { class: 'medium' }, planLayoutName(p)),
      p.chosen_by ? tag(p.chosen_by === 'user' ? 'Chosen by you' : p.chosen_by === 'operator' ? 'Chosen by the operator' : 'Chosen by the plan', '', p.chosen_by === 'user' ? 'You picked this deployment on the Plan step.' : p.chosen_by === 'operator' ? 'An operator changed the plan after launch.' : 'The run used the plan’s recommendation for your service level.') : null,
      p.extrapolated ? tag('Extrapolated', 'tag-sim', `Outside the measured data: ${p.extrapolated}`) : null),
    compact ? null : layoutWords(p),
    compact || !gsm8kSize((p as any).evals) ? null : h('div', { class: 't-13' }, h('div', { class: 'medium' }, 'Accuracy check (GSM8K)'), accuracyWords(gsm8kSize((p as any).evals)!)),
    compact ? null : h('ul', { class: 'plain-list t-13 muted' }, (p.pools ?? []).map((pl) => h('li', null, poolLine(pl)))),
    shown ? h('dl', { class: 'rec-figs plan-figs' },
      fig('Per GPU', int(shown.tput_per_gpu), 'tok/s'), fig('Per user', num(shown.p90_intvty), 'tok/s'),
      fig('TTFT', seconds(shown.p90_ttft), ''), fig('Cost', usd(shown.usd_per_mtok), 'per M tokens')) : null,
    h('div', { class: 'cell-sub' }, at ? `Predicted at ${at.conc} users${p.engine ? `, with ${engineName(p.engine)}’s measured efficiency` : ''}. Predictions, not measurements.`
      : near ? `Nothing in the plan meets your service level${slo(run)}. The figures above are its closest prediction, at ${near.conc} user${near.conc === 1 ? '' : 's'}. Predictions, not measurements.`
        : 'Nothing in the plan meets your service level.'),
    // how far off the planner has been: Plan tab only, in plain words
    !compact && cal && cal.mape_tput_pct !== undefined ? h('div', { class: 'cell-sub' }, `How far off the planner’s predictions have been on this hardware, on average: ${num(cal.mape_tput_pct)}% on throughput, ${num(cal.mape_intvty_pct)}% on speed per user${cal.mape_ttft_pct !== undefined ? ` and ${num(cal.mape_ttft_pct)}% on TTFT` : ''}, over ${int((cal.points ?? 0) - (cal.collapsed ?? 0))} measured points.`) : null);
}

/** Whether this run saved its layout, and what the planner would pick now: in words, with nothing left blank. */
function layoutWords(p: PlanResult): HTMLElement {
  const x = p as any;
  const name = (o: any) => String(o?.label ?? o?.chosen ?? o?.candidate ?? '');
  const out: string[] = [];
  if (x.kept_deployed === true) out.push('The run kept its saved layout, although the planner now picks another.');
  else if (x.kept_deployed === false) out.push('The planner still picks this run\u2019s layout.');
  else out.push('This run has not saved a layout, so nothing shows which one its engine used.');
  if (x.on_new_list === true) out.push('Its layout is still on the planner\u2019s list.');
  else if (x.on_new_list === false) out.push('Its layout is no longer on the planner\u2019s list.');
  else if (x.kept_deployed === true || x.kept_deployed === false) out.push('We do not know whether its layout is still on the planner\u2019s list.');
  if (x.suggested && name(x.suggested)) out.push(`Suggestion only, not deployed: the planner would now pick ${name(x.suggested)}.`);
  return h('p', { class: 'subtle t-13 layout-words' }, out.join(' '));
}

function slo(run: RunDetail): string {
  const s = (run.spec as any)?.slo;
  const bits = [s?.p90_intvty ? `at least ${num(s.p90_intvty)} tok/s/user` : '', s?.p90_ttft ? `TTFT within ${num(s.p90_ttft)} s` : ''].filter(Boolean);
  return bits.length ? ` (${bits.join(', ')})` : '';
}

function fig(label: string, value: string, unit: string): HTMLElement {
  return h('div', { class: 'rec-fig' }, h('dt', null, label), h('dd', null, h('span', { class: 'num strong' }, value), unit ? h('span', { class: 'subtle' }, ` ${unit}`) : null));
}

/** Capabilities on and off: for the Overview (compact) and the Plan tab (full). */
export function capabilitiesBlock(x: RunExtras, compact = true): HTMLElement {
  const c = x.capabilities;
  if (!c) return h('p', { class: 'subtle' }, 'No capabilities recorded for this run.');
  const row = (cap: Capability, on: boolean) => {
    const name = h('span', null, capabilityName(cap.capability));
    tip(name, () => h('div', null, h('div', { class: 'mono' }, cap.capability), h('div', { style: 'margin-top:4px;color:var(--pop-text);opacity:.85' }, on ? (cap.claim ?? '') : (cap.why ?? '')),
      h('div', { style: 'margin-top:4px;color:var(--pop-key)' }, `Source: ${cap.origin === 'ours' ? 'this stack' : cap.origin}`)));
    const mark = partMark(cap.capability, x.pair);
    if (mark) return h('li', { class: 'cap-row' }, statusIcon('alert', 'warn', h('span', null, name, ` (${mark.word})`)), compact ? null : h('span', { class: 'cell-sub cap-why' }, mark.line));
    return h('li', { class: 'cap-row' }, statusIcon(on ? 'checkCircle' : 'circle', on ? 'good' : 'neutral', name),
      compact ? null : h('span', { class: 'cell-sub cap-why' }, on ? (cap.claim ?? '') : (cap.why ? `Off: ${cap.why}` : 'Off')));
  };
  return h('div', { class: 'stack gap-2' },
    h('div', { class: 'subtle t-13' }, `${c.enabled.length} on, ${c.skipped.length} off, from the template engine’s capability registry.`),
    h('div', { class: 'grid cols-2', style: 'gap:8px 32px' },
      h('div', { class: 'stack gap-half' }, h('div', { class: 'stat-label' }, 'On'), h('ul', { class: 'plain-list cap-list' }, c.enabled.map((e) => row(e, true)))),
      h('div', { class: 'stack gap-half' }, h('div', { class: 'stat-label' }, 'Off'), h('ul', { class: 'plain-list cap-list' }, (compact ? c.skipped.slice(0, 6) : c.skipped).map((e) => row(e, false))),
        compact && c.skipped.length > 6 ? h('div', { class: 'cell-sub' }, `and ${c.skipped.length - 6} more`) : null)));
}


function consideredCard(p: PlanResult, run: RunDetail): HTMLElement {
  const cands = p.candidates ?? [];
  const sloI = p.slo?.p90_intvty ?? (run.spec as any)?.slo?.p90_intvty ?? null;
  const sloT = p.slo?.p90_ttft ?? (run.spec as any)?.slo?.p90_ttft ?? null;
  // the chosen deployment first, then the rest, three identity colours at most (the palette's all-pairs cap)
  const shown = [...cands].sort((a, b) => Number(b.id === p.chosen) - Number(a.id === p.chosen)).slice(0, 3)
    .filter((c) => (p.curves?.[c.id] ?? []).some((q) => q.healthy !== false));
  // the chosen one draws first, solid; the others draw on top, dashed with open markers, so a curve that runs on the
  // same predictions (as two layouts do at loads where neither fills memory) stays visible
  const series: Series[] = shown.map((c, i) => {
    const pts = (p.curves![c.id] ?? []).filter((q) => q.healthy !== false).map((q) => ({ conc: q.conc, x: q.p90_intvty, y: q.tput_per_gpu, ttft: q.p90_ttft, mode: 'predicted',
      sample: false, t: null, tag: null, engine: c.engine ?? null, round: null, requests: null, valid: true, runId: null, appId: null, commit: null }));
    const chosen = c.id === p.chosen;
    return { id: c.id, label: `${c.label}${chosen ? ' (chosen)' : ''}`, color: slot(i), role: 'reference' as const, marker: chosen ? 'dot' as const : 'ring' as const,
      dashed: !chosen, line: pts.length > 1, points: pts, about: c.why ?? '' };
  });
  const same = shown.length > 1 && shown.slice(1).some((c) => (p.curves?.[c.id] ?? []).filter((q) => q.healthy !== false)
    .some((q) => (p.curves?.[shown[0].id] ?? []).some((r) => r.conc === q.conc && r.tput_per_gpu === q.tput_per_gpu && r.p90_intvty === q.p90_intvty)));
  // each deployment at its best predicted point under the service level, or else its closest one, labelled
  const pick = (c: { id: string; at_slo?: unknown }): { q: PlanPoint; meets: boolean } | null => {
    if (c.at_slo) return { q: c.at_slo as PlanPoint, meets: true };
    const pts = (p.curves?.[c.id] ?? []).filter((q) => q.healthy !== false);
    if (!pts.length) return null;
    const ok = pts.filter((q) => (sloI === null || q.p90_intvty >= sloI) && (sloT === null || q.p90_ttft <= sloT));
    if (ok.length) return { q: ok.reduce((a, b) => (b.tput_per_gpu > a.tput_per_gpu ? b : a)), meets: true };
    const short = (q: PlanPoint) => Math.max(0, sloI ? (sloI - q.p90_intvty) / sloI : 0) + Math.max(0, sloT ? (q.p90_ttft - sloT) / sloT : 0);
    return { q: pts.reduce((a, b) => (short(b) < short(a) ? b : a)), meets: false };
  };
  return card({
    title: `Deployments considered (${cands.length})`, sub: 'The plan\u2019s shortlist with its predicted curves; the chosen one is solid',
    body: h('div', { class: 'stack gap-2' },
      series.length ? [legend(series), paretoChart(series, { height: 320, labelLoads: false, vline: sloI ? { x: sloI, label: `Service level, ${num(sloI)} tok/s/user` } : undefined })] : null,
      same ? h('p', { class: 'chart-note' }, `Where the curves share points, the deployments predict the same at those loads; they part where one runs out of GPU memory.`) : null,
      h('table', { class: 'table compact' },
        h('thead', null, h('tr', null, h('th', null, 'Deployment'), h('th', { class: 'num' }, 'GPUs'), h('th', null, 'Engine efficiency'), h('th', { class: 'num' }, 'Users'),
          h('th', { class: 'num' }, 'Total tok/s/GPU'), h('th', { class: 'num' }, 'Interactivity, tok/s/user'), h('th', { class: 'num' }, 'TTFT'), h('th', null, 'Service level'))),
        h('tbody', null, cands.map((c) => {
          const b = pick(c);
          return h('tr', { class: c.id === p.chosen ? 'selected-row' : '' },
            h('td', null, h('span', { class: 'row gap-half' }, h('span', { class: 'cell-title' }, c.label), c.id === p.chosen ? tag('Chosen', '') : null)),
            h('td', { class: 'num' }, int(c.gpus)), h('td', null, engineName(c.engine ?? undefined)),
            h('td', { class: 'num' }, b ? int(b.q.conc) : h('span', { class: 'faint' }, '–')),
            h('td', { class: 'num' }, b ? int(b.q.tput_per_gpu) : h('span', { class: 'faint' }, '–')),
            h('td', { class: 'num' }, b ? num(b.q.p90_intvty) : h('span', { class: 'faint' }, '–')),
            h('td', { class: 'num' }, b ? seconds(b.q.p90_ttft) : h('span', { class: 'faint' }, '–')),
            h('td', null, c.meets_slo || b?.meets ? statusIcon('checkCircle', 'good', 'Meets') : b ? statusIcon('xCircle', 'bad', 'Misses; closest point shown') : statusIcon('xCircle', 'bad', 'Misses')));
        }))),
      h('p', { class: 'chart-note' }, 'Each row is the deployment at its busiest predicted load that meets your service level, or, when none does, at its closest predicted point. Predictions, not measurements.')),
  });
}

export function planTab(el: HTMLElement, run: RunDetail): () => void {
  const host = h('div', null, loadingBlock('Loading the plan'));
  const steerSlot = h('div', { class: 'collapse-empty' });  // the live proposal, shown as soon as the run proposes a plan
  el.append(h('div', { class: 'stack gap-3' }, steerSlot, host));
  let alive = true;
  // the plan as a live proposal: pick another deployment, change the service level or the load, or nudge
  const changeHost = h('div', null, loadingBlock('Loading'));
  const changeCard = card({ id: 'change-plan', title: 'Change the plan', sub: 'See what each control changes before you use it. You can also tell the agents what to try.', body: changeHost });
  let unsub = () => {};
  steerClient(run).then((steer) => {
    unsub = onSteer(run.id, (st) => {
      const ed = planEditor(st, steer, (x) => publishSteer(run.id, x), run);
      if (!ed || run.status === 'done') { steerSlot.replaceChildren(); return; }
      changeHost.replaceChildren(h('div', { class: 'stack gap-2' }, previewNote(st), ed));
      if (changeCard.parentElement !== steerSlot) steerSlot.replaceChildren(changeCard);
      if (location.hash === '#change-plan') changeCard.scrollIntoView();
    });
    return refreshSteer(run);
  }).catch(() => changeHost.replaceChildren(h('p', { class: 'subtle' }, 'Steering could not be loaded.')));
  loadExtras(run).then((x) => {
    if (!alive) return;
    const p = x.plan?.result;
    const c = x.capabilities;
    const kv = (o: Record<string, unknown> | null) => (o ? h('dl', { class: 'kv' }, Object.entries(o).flatMap(([k, v]) => [h('dt', null, k.replace(/_/g, ' ')), h('dd', { class: 'mono t-13' }, typeof v === 'object' ? JSON.stringify(v) : String(v))])) : null);
    host.replaceChildren(h('div', { class: 'stack gap-3' },
      card({ title: 'Deployment', sub: x.plan?.t ? `Planned ${dateTime(x.plan.t)}${p?.searched ? `, ${int(p.searched)} layouts searched` : ''}` : 'Phase 0: the first-principles plan',
        actions: button({ label: 'Plan a new run like this', size: 'sm', variant: 'ghost', iconRight: 'arrowRight', href: `/runs/new?model=${encodeURIComponent(run.model)}&gpu=${encodeURIComponent(run.hardware.gpu)}` }),
        body: deploymentBlock(run, x, false) }),
      p?.candidates?.length ? consideredCard(p, run) : null,
      card({ title: 'Capabilities', sub: 'What the template engine already does for this model and hardware, turned on before any lane starts. Lanes work only on the gaps.',
        body: capabilitiesBlock(x, false) }),
      c && (c.features || c.engineConfig) ? h('div', { class: 'grid cols-2' },
        card({ title: 'Model features the registry matched', body: kv(c.features) ?? h('span', { class: 'faint' }, 'None recorded') }),
        card({ title: 'Engine settings applied', body: kv(c.engineConfig) ?? h('span', { class: 'faint' }, 'None recorded') })) : null,
      x.findings.length ? card({ title: `Findings recorded (${x.findings.length})`, sub: 'Added to the knowledge base for the next run of this model or hardware',
        body: h('ul', { class: 'kb-list' }, x.findings.map((f) => h('li', null, h('div', null, f.claim), h('div', { class: 'cell-sub' }, [f.kind?.replace(/_/g, ' '), f.confidence ? `${f.confidence} confidence` : ''].filter(Boolean).join(' · '))))) }) : null));
  }).catch((e) => {
    if (alive) host.replaceChildren(card({ body: emptyState({ compact: true, icon: 'alert', title: 'The plan could not be read', body: String((e as Error).message) }) }));
  });
  return () => { alive = false; unsub(); };
}
