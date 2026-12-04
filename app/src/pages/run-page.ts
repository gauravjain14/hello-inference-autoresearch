// A run, in the design of docs/design_direction.md (/run/:id): what the app is doing now in one sentence, the run's
// distance to the hardware's limit as one number, the stages as a quiet progression with each stage's answer, what is
// in flight, and every stage's findings in disclosures with their records. Data: GET /api/app/runs/<id>/stages.
import { PRODUCT } from '../config';
import { h, type Child } from '../dom';
import { int, num } from '../format';
import type { Params } from '../router';
import { homeSteer, setOperatorPrompt, type Steer, type SteerState } from '../steer';
import { signIn } from '../operator';

interface Finding { title: string; value: unknown; unit: string | null; kind?: string; note?: string | null; source?: Record<string, unknown> | null }
interface Stage { id: string; name: string; question: string; state: string | null; label?: string | null;
  key: { label: string; value: unknown; unit: string | null; note?: string | null; source?: Record<string, unknown> | null } | null; findings: Finding[] }
interface CommKind { kind: string; names: string[]; transfer_ms: number; skew_ms: number; exposed_transfer_ms: number; wait_ms: Record<string, number>;
  exposed_ms: Record<string, number>; hidden_ms: Record<string, number>; bus_gbs: number | null; peak_gbs: number | null; under_bandwidth_ms: number | null }
interface CommWindow { regime: string; source: string; world: number | null; steps: number | null; lost_s_per_h: Record<string, number> | null;
  under_bandwidth: string | null; kinds: CommKind[] }
interface Agent { id: string; lane: string | null; lever: string | null; state: 'running' | 'lost' | 'failed' | 'done'; started: number | null; ended: number | null;
  turns: number | null; cost_usd: number | null; budget_usd: number | null; report: string | null; attempt: number; last: { what: string | null; t: number } | null;
  stream: string | null; brief: string | null }
interface Agents { agents: Agent[]; running: number; source: string; now: number }
interface Stages { run: string; meta: { model: string; hardware: { gpu: string; count: number }; created?: number; budget_usd?: number };
  end: { text?: string; verdict?: string; t?: string } | null; current: string | null; stages: Stage[];
  step: { label: string; measured: number | null; bound: number | null; context?: string; source?: { file?: string }; bound_source?: { file?: string } } | null;
  people: { count: number; owner: number; lead: number; items: { t: string; by: string; title: string }[] } | null;
  evidence?: { pending?: { stage: string; what: string; since: number; run_id: string; state?: 'measuring' | 'queued' }[] } }

const clock = (t: number | string | null | undefined): string => {
  if (t == null) return '';
  const d = typeof t === 'number' ? new Date(t * 1000) : new Date(t);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}, ${d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' }).toLowerCase()}`;
};
const val = (v: unknown, unit: string | null) => (v == null ? '—' : `${typeof v === 'number' ? (Math.abs(v) >= 1000 ? int(v) : num(v)) : String(v)}${unit ? ` ${unit}` : ''}`);
const src = (s: Record<string, unknown> | null | undefined) => (s ? Object.entries(s).filter(([, v]) => v != null && typeof v !== 'object').map(([k, v]) => `${k}: ${v}`).join(', ') : '');

function sources(items: [string, string][]): HTMLElement {
  return h('details', { class: 'fx-src' }, h('summary', null, 'Sources'), h('dl', null, ...items.filter(([, v]) => v).flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])));
}
function more(title: string, sub: string, ...body: Child[]): HTMLElement {
  return h('details', { class: 'fx-more' }, h('summary', null, h('span', { class: 'fx-more-t' }, title), h('span', { class: 'fx-more-s' }, sub)), h('div', { class: 'fx-more-b' }, ...body));
}

export function runPage(root: HTMLElement, params: Params): () => void {
  const page = h('div', { class: 'fx' }, h('div', { class: 'fx-wrap' }, h('div', { class: 'fx-skel' })));
  root.append(page);
  let alive = true, timer = 0, sig = '';
  setOperatorPrompt(signIn);   // steering asks for the operator through the design's sheet, shared with Deployments
  const ctl = intercept(params.id);   // the controls keep their own state and poll between the page's refreshes
  const load = () => fetch(`/api/app/runs/${encodeURIComponent(params.id)}/stages`).then(async (r) => {
    if (!r.ok) throw Object.assign(new Error(`status ${r.status}`), { status: r.status });
    const d = (await r.json()) as Stages;
    const cm = await fetch(`/api/app/runs/${encodeURIComponent(params.id)}/comm`).then((x) => (x.ok ? x.json() : null)).catch(() => null) as { windows: CommWindow[]; why: string | null } | null;
    const ag = await fetch(`/api/app/runs/${encodeURIComponent(params.id)}/agents`).then((x) => (x.ok ? x.json() : null)).catch(() => null) as Agents | null;
    if (!alive) return;
    const now = JSON.stringify([d.current, d.end, d.stages.map((s) => [s.state, s.key?.value]), d.evidence?.pending, d.people?.count, cm?.windows?.map((w) => w.source), ag?.agents.map((a) => [a.state, a.last?.t])]);
    ctl.ended(!!d.end?.text);
    if (now !== sig) { sig = now; document.title = `${d.meta.model.split('/').pop()} run \u00b7 ${PRODUCT.name}`; page.replaceChildren(h('div', { class: 'fx-wrap' }, ...view(d, cm, ag, ctl.el))); }
    timer = window.setTimeout(load, 30_000);
  }).catch((e) => {
    if (!alive) return;
    page.replaceChildren(h('div', { class: 'fx-wrap' }, h('p', { class: 'fx-lede' }, (e as { status?: number }).status === 404 ? `No run called ${params.id}.` : 'This run could not be loaded. It will be retried in half a minute.')));
    timer = window.setTimeout(load, 30_000);
  });
  load();
  return () => { alive = false; clearTimeout(timer); ctl.stop(); document.title = PRODUCT.name; };
}

/** The run's state as one plain sentence. */
function sentence(d: Stages): string {
  const cur = d.stages.find((s) => s.id === d.current);
  const name = (cur?.name ?? 'the run').toLowerCase();
  if (d.end?.text) return d.end.verdict === 'gaps_remain' ? `Finished ${name}. Gaps remain.` : /fail/i.test(d.end.verdict ?? d.end.text) ? `Stopped at ${name}.` : `Finished ${name}.`;
  if (cur?.state === 'running') return `Working on ${name}.`;
  if (cur?.state === 'waiting') return `Waiting, at ${name}.`;
  if (cur?.state === 'failed') return `Stopped at ${name}.`;
  return cur ? `At ${name}.` : 'Not started.';
}

function view(d: Stages, cm: { windows: CommWindow[]; why: string | null } | null, ag: Agents | null, ctl: HTMLElement): HTMLElement[] {
  const model = d.meta.model.split('/').pop() ?? d.meta.model, hw = `${d.meta.hardware.count}× ${d.meta.hardware.gpu}`;
  const st = d.step;
  const away = st?.measured && st?.bound ? st.measured / st.bound : null;
  const out: HTMLElement[] = [];
  out.push(h('section', { class: 'fx-hero fx-in' },
    h('div', { class: 'fx-eyebrow' }, [model, hw, d.meta.created ? `started ${clock(d.meta.created)}` : null].filter(Boolean).join(' · ')),
    h('h1', { class: 'fx-title' }, sentence(d)),
    st?.measured != null ? h('div', { class: 'fx-run-num' }, h('div', { class: 'fx-num fx-num-m' }, num(st.measured), h('span', { class: 'fx-num-u' }, `ms per decode step, ${st.label.replace(/^Decode step, /, '')}`)),
      st.bound != null ? h('p', { class: 'fx-lede' }, h('span', { class: 'fx-lede-1' }, away && away > 1.02 ? `${away.toFixed(1)}× from the hardware’s limit.` : 'At the hardware’s limit.'),
        h('span', { class: 'fx-lede-2' }, `The GPU allows ${num(st.bound)} ms for this step.`)) : null) : null,
    sources([['Step', `${st?.source?.file ?? ''}${st?.context ? ` (${st.context})` : ''}`], ['Limit', st?.bound_source?.file ?? ''], ['Ended', d.end?.text ? `${d.end.text}${d.end.t ? `, ${d.end.t}` : ''}` : '']])));

  out.push(ctl);

  // the stages, in order, each with its answer
  out.push(h('section', { class: 'fx-sec fx-in' }, h('h2', null, 'Stages'),
    h('p', { class: 'fx-sub' }, 'From whether the engine runs at all to live traffic. Each stage answers one question.'),
    h('ol', { class: 'fx-stages' }, ...d.stages.map((s) => h('li', { class: `fx-stage is-${s.state ?? 'none'}${s.id === d.current ? ' is-current' : ''}`, dataset: { stage: s.id } },
      h('i', null), h('div', { class: 'fx-stage-n' }, s.name), h('div', { class: 'fx-stage-q' }, s.question),
      h('div', { class: 'fx-stage-k' }, s.key ? [h('b', null, val(s.key.value, s.key.unit)), h('span', null, s.key.label)] : h('span', null, s.state === 'skipped' ? 'not in this run' : 'not measured yet')))))));

  // what is in flight, and who stepped in
  const pend = d.evidence?.pending ?? [];
  out.push(h('section', { class: 'fx-sec fx-in' }, h('h2', null, 'Now'),
    // a load is measuring once its GPU is acquired, queued while it waits for one (load_queued, then load_start)
    pend.length ? h('div', { class: 'fx-list' }, ...pend.map((p) => h('div', { class: 'fx-li fx-li-s', dataset: { state: p.state ?? 'measuring' } }, h('span', null, p.what),
      h('span', null, p.state === 'queued' ? `waiting for a GPU since ${clock(p.since)}` : `running since ${clock(p.since)}`), h('span', null, p.stage))))
      : h('p', { class: 'fx-sub' }, 'Nothing in flight for this model on this machine.'),
    d.people ? h('p', { class: 'fx-small' }, d.people.count ? `A person stepped in ${d.people.count} time${d.people.count === 1 ? '' : 's'}${d.people.owner ? `, the owner ${d.people.owner}` : ', never the owner'}.` : 'Nobody stepped in.') : null,
    d.people?.items.length ? more('Every intervention', `${d.people.items.length} recorded`, h('div', { class: 'fx-list' }, ...d.people.items.map((x) => h('div', { class: 'fx-li fx-li-s' }, h('span', null, x.title), h('span', null, clock(x.t)), h('span', null, x.by))))) : null));

  // the agents at work, each with its last action
  out.push(agentsSection(ag));

  // collective communication: per kind, bandwidth against the link's probed peak, each GPU's waiting, exposed against hidden
  if (d.meta.hardware.count > 1) out.push(communication(cm));

  // every stage's findings, quietly
  out.push(h('section', { class: 'fx-sec fx-quiet fx-in' }, ...d.stages.filter((s) => s.findings.length).map((s) => more(s.name, `${s.findings.length} finding${s.findings.length === 1 ? '' : 's'}`,
    h('div', { class: 'fx-list' }, ...s.findings.map((f) => h('div', { class: 'fx-li fx-li-f' }, h('span', null, f.title), h('span', null, val(f.value, f.unit)), h('span', null, f.note ? String(f.note).slice(0, 160) : '')))),
    sources(s.findings.map((f) => [f.title, src(f.source)] as [string, string])))),
    h('p', { class: 'fx-small' }, h('a', { href: `/next/runs/${encodeURIComponent(d.run)}` }, 'The full research record, stage by stage →'))));
  return out;
}

/** Collective communication on a multi-GPU run, per recorded window: per kind, the bus bandwidth achieved against the
 *  probed link peak (a bar against the peak), each GPU's waiting before the kind's collectives (one small bar per GPU),
 *  exposed against hidden time, and the seconds per hour lost; with the record. */
function communication(cm: { windows: CommWindow[]; why: string | null } | null): HTMLElement {
  const sec = h('section', { class: 'fx-sec fx-in', id: 'comm' }, h('h2', null, 'Communication'),
    h('p', { class: 'fx-sub' }, 'Collectives between the GPUs: how fast each kind moves data against the link’s measured peak, how long each GPU waits for the others, and how much of it the GPUs could not hide behind other work.'));
  if (!cm || !cm.windows.length) { sec.append(h('p', { class: 'fx-small' }, cm?.why ?? 'Not recorded yet.')); return sec; }
  for (const w of cm.windows) {
    const lost = w.lost_s_per_h;
    sec.append(h('div', { class: 'fx-comm' },
      h('div', { class: 'fx-comm-h' }, h('span', { class: 'fx-comm-r' }, w.regime), w.world ? h('span', { class: 'fx-small' }, `${w.world} GPUs, ${w.steps ?? '?'} steps`) : null),
      lost ? h('div', { class: 'fx-comm-lost' }, ...[['skew', 'Waiting for the slowest GPU'], ['exposed_transfer', 'Transfer not hidden'], ['under_bandwidth', 'Below the link’s peak']]
        .filter(([k]) => lost[k] != null).map(([k, label]) => h('div', null, h('b', null, `${num(lost[k])} s`), h('span', null, `${label}, per hour`)))) : null,
      h('div', { class: 'fx-comm-kinds' }, ...w.kinds.map((k) => {
        const ranks = Object.keys(k.wait_ms).sort((a, b) => Number(a) - Number(b));
        const wmax = Math.max(0.001, ...Object.values(k.wait_ms));
        const ex = ranks.reduce((a, r) => a + (k.exposed_ms[r] ?? 0), 0), hid = ranks.reduce((a, r) => a + (k.hidden_ms[r] ?? 0), 0);
        return h('div', { class: 'fx-comm-k', dataset: { kind: k.kind } },
          h('div', { class: 'fx-comm-kn' }, k.kind.replace(/_/g, ' '), h('span', null, `${num(k.transfer_ms)} ms transfer per step`)),
          h('div', { class: 'fx-comm-bw' }, k.bus_gbs != null && k.peak_gbs ? [h('div', { class: 'fx-bar' }, h('i', { class: 'is-ours', style: `--w:${Math.min(100, (100 * k.bus_gbs) / k.peak_gbs)}%` })),
            h('span', null, `${num(k.bus_gbs)} of ${num(k.peak_gbs)} GB/s peak`)] : h('span', null, 'bandwidth not measured (message size or peak missing)')),
          h('div', { class: 'fx-comm-skew', 'aria-label': 'Each GPU’s waiting before these collectives' }, ...ranks.map((r) => h('div', { class: 'fx-comm-g' },
            h('i', { style: `--h:${(100 * k.wait_ms[r]) / wmax}%` }), h('span', null, `GPU ${r}`)))),
          h('div', { class: 'fx-comm-eh' }, ex + hid > 0 ? [h('div', { class: 'fx-bar fx-split' }, h('i', { class: 'is-ours', style: `--w:${(100 * ex) / (ex + hid)}%` })),
            h('span', null, `${Math.round((100 * ex) / (ex + hid))}% exposed, ${Math.round((100 * hid) / (ex + hid))}% hidden`)] : null));
      })),
      sources([['Accounting', w.source], ['Under bandwidth', w.under_bandwidth ?? '']])));
  }
  return sec;
}

/** The run's controls (docs/app_ia.md job 3), from its own steering code: pause and resume, a note to the run's agents,
 *  and each proposal waiting for review with approve and veto. Every request needs the operator sign-in, is checked and
 *  signed by the run's home, and is applied by the run at its next checkpoint; the run's own state says what is open. */
function intercept(rid: string): { el: HTMLElement; stop: () => void; ended: (v: boolean) => void } {
  const el = h('section', { class: 'fx-sec fx-in fx-ctl', id: 'intercept' }, h('h2', null, 'Steer'), h('p', { class: 'fx-small' }, 'Reading the run\u2019s controls\u2026'));
  let steer: Steer | null = null, alive = true, timer = 0, ended = false, last: SteerState | null = null;
  const msg = h('div', { class: 'fx-act-msg', role: 'status' });
  const act = async (f: () => Promise<SteerState>, done: string) => {
    msg.textContent = '';
    try { draw(await f()); msg.textContent = done; } catch (e) { msg.textContent = (e as Error).message; }
  };
  const note = h('textarea', { class: 'fx-field fx-note-in', rows: 2, placeholder: 'A note to the run\u2019s agents, e.g. try the fused kernel first', 'aria-label': 'Note to the run' }) as HTMLTextAreaElement;
  const draw = (st: SteerState) => {
    last = st;
    const live = st.orchestratorAlive !== false && !ended;   // a run with an end record has ended, whatever its process does
    const open = st.proposals.filter((p) => p.status === 'proposed');
    el.replaceChildren(h('h2', null, 'Steer'),
      h('p', { class: 'fx-sub' }, ended ? 'The run has ended. A note or a decision reaches it only if it is resumed.' : !live ? 'The run is not running. Notes and decisions are applied when it resumes.'
        : st.paused ? `Paused${st.pauseInfo?.by ? ` by ${st.pauseInfo.by}` : ''}${st.pauseInfo?.since ? ` at ${clock(st.pauseInfo.since)}` : ''}. Nothing new starts until it resumes.`
          : 'Running. A pause lets the work in flight finish and starts nothing new.'),
      ended ? h('span') : h('div', { class: 'fx-ctl-row' },
        st.paused ? h('button', { class: 'fx-btn', type: 'button', onclick: () => act(() => steer!.resume(), 'Resume sent. The run applies it at its next checkpoint.') }, 'Resume')
          : h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: () => act(() => steer!.pause(), 'Pause sent. The run applies it at its next checkpoint.') }, 'Pause'),
        st.pending ? h('span', { class: 'fx-small' }, `${st.pending} request${st.pending === 1 ? '' : 's'} not applied yet`) : null),
      h('div', { class: 'fx-ctl-note' }, note, h('button', { class: 'fx-btn', type: 'button', onclick: () => {
        const t = note.value.trim();
        if (!t) { msg.textContent = 'Write the note first.'; return; }
        act(() => steer!.nudge(t, null), 'Note sent. The agents read it at their next turn.').then(() => { note.value = ''; });
      } }, 'Send note')),
      open.length ? h('div', { class: 'fx-ctl-props' }, h('h3', null, `Waiting for your review (${open.length})`),
        ...open.map((p) => h('div', { class: 'fx-prop', dataset: { proposal: p.id } },
          h('div', { class: 'fx-prop-t' }, p.type === 'plan' ? p.title : `Levers to try next: ${p.items.filter((i) => !i.vetoed).slice(0, 3).map((i) => i.title).join(', ')}${p.items.length > 3 ? '\u2026' : ''}`,
            p.until ? h('span', null, `applies by default at ${clock(p.until)}`) : null),
          p.rationale ? h('p', { class: 'fx-small' }, p.rationale.slice(0, 400)) : null,
          h('div', { class: 'fx-ctl-row' }, h('button', { class: 'fx-btn', type: 'button', onclick: () => act(() => steer!.approve(p.id), 'Approved.') }, 'Approve'),
            h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: () => act(() => steer!.veto(p.id), 'Vetoed.') }, 'Veto'))))) : h('span'),
      st.refused.length ? h('p', { class: 'fx-small' }, `The run turned down your last request: ${st.refused[st.refused.length - 1].why}`) : h('span'),
      msg);
  };
  const poll = async () => {
    // a results folder (no run the app launched) has nothing to steer: say so once, ask nothing
    if (!steer) { const tl = await fetch(`/api/app/runs/${encodeURIComponent(rid)}/timeline`).then((x) => (x.ok ? x.json() : null)).catch(() => null) as { steerable?: boolean } | null;
      if (tl && tl.steerable === false) { if (alive) el.replaceChildren(h('h2', null, 'Steer'), h('p', { class: 'fx-small' }, 'A results record, not a run the app launched: there is nothing to steer.')); return; } }
    try { steer ??= await homeSteer(rid); const st = await steer.state(); if (alive && !el.contains(document.activeElement)) draw(st); }
    catch { if (alive && !steer) el.replaceChildren(h('h2', null, 'Steer'), h('p', { class: 'fx-small' }, 'This run\u2019s controls could not be read. They will be retried.')); }
    if (alive) timer = window.setTimeout(poll, 15_000);
  };
  poll();
  return { el, stop: () => { alive = false; clearTimeout(timer); }, ended: (v: boolean) => { if (v !== ended) { ended = v; if (last) draw(last); } } };
}

/** The agents at work on the run: running first, each with its lane and lever, its last action and when, its spend
 *  against its budget, and its report one tap away. */
function agentsSection(ag: Agents | null): HTMLElement {
  const sec = h('section', { class: 'fx-sec fx-in', id: 'agents' }, h('h2', null, 'Agents'));
  if (!ag) { sec.append(h('p', { class: 'fx-small' }, 'The run\u2019s agent records could not be read.')); return sec; }
  if (!ag.agents.length) { sec.append(h('p', { class: 'fx-sub' }, 'No agents have worked on this run yet.')); return sec; }
  const word = { running: 'Working', lost: 'Stopped without a report', failed: 'Failed', done: 'Done' };
  const ago = (t: number) => { const m = Math.max(0, Math.round((ag.now - t) / 60)); return m < 1 ? 'just now' : m < 60 ? `${m} min ago` : `${Math.round(m / 60)} h ago`; };
  sec.append(h('p', { class: 'fx-sub' }, ag.running ? `${ag.running} at work now, ${ag.agents.length} in all.` : `None at work now; ${ag.agents.length} worked on this run.`),
    h('ol', { class: 'fx-agents' }, ...ag.agents.map((a) => h('li', { class: `fx-agent is-${a.state}`, dataset: { agent: a.id } },
      h('div', { class: 'fx-agent-n' }, (a.lever ?? a.id).replace(/[-_]+/g, ' '), h('span', null, `${a.lane ?? ''}${a.attempt > 1 ? `, attempt ${a.attempt}` : ''}`)),
      h('div', { class: 'fx-agent-s' }, h('span', { class: 'fx-ver-dot', 'aria-hidden': 'true' }), word[a.state],
        // a working agent: its last action as it ran, and when; a finished one: when it ended (its report is one tap away)
        a.state === 'running' && a.last?.what ? h('span', { class: 'fx-agent-l is-live' }, `${a.last.what.replace(/^./, (c) => c.toUpperCase())}, ${ago(a.last.t)}`)
          : a.ended ? h('span', { class: 'fx-agent-l' }, `ended ${clock(a.ended)}`) : a.last ? h('span', { class: 'fx-agent-l' }, `last active ${ago(a.last.t)}`) : null),
      h('div', { class: 'fx-agent-c' }, a.cost_usd != null ? `$${a.cost_usd.toFixed(2)}${a.budget_usd ? ` of $${a.budget_usd.toFixed(0)}` : ''}` : a.budget_usd ? `budget $${a.budget_usd.toFixed(0)}` : ''),
      a.report ? h('details', { class: 'fx-src' }, h('summary', null, 'Report'), h('p', { class: 'fx-small' }, a.report)) : h('span')))),
    sources([['Agents', ag.source], ...ag.agents.filter((a) => a.stream).slice(0, 8).map((a) => [a.id, `${a.stream}${a.brief ? `; brief ${a.brief}` : ''}`] as [string, string])]));
  return sec;
}
