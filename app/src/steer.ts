// Steering: what the agent proposes, and what you do about it. The deployment plan and the optimization queue are
// live proposals you can approve, veto or edit (pick another deployment, change the service level or the loads,
// reorder or veto optimizations); you can nudge the run or one proposal in free text, pause, resume and redirect it.
//
// The API is lane S's (docs/api.md, "Steering"):
//   GET  /v1/runs/{rid}/proposals          {proposals, paused, window_s, pending, nudges, orchestrator_alive}
//   POST /v1/runs/{rid}/proposals/{pid}/edit|approve|veto   {edit?, by, why?}
//   POST /v1/runs/{rid}/nudge | redirect   {text, target?, by, why?}
//   POST /v1/runs/{rid}/pause | resume     {by}
// Every write carries X-Arc-Operator-Token (kept in memory for this page, never stored) and returns {pending: true};
// the orchestrator applies it at its next checkpoint and the result shows in the next GET.
// Until the launcher's OpenAPI schema lists these routes, the app runs a labelled preview (mock/steer.ts): nothing is
// sent to the run, and no agent reply is made up.
import { signOut } from './operator';
import type { RunDetail } from './api';
import { mockSteer } from './mock/steer';
import { RESUME_OFF_NOTE, resumeOff } from './flags';
import { controlOff, type Control } from './controls';

// ---- the app's view of steering ---------------------------------------------------------------------------------
export type ProposalStatus = 'proposed' | 'accepted' | 'edited' | 'vetoed' | 'superseded';

export interface PlanOption { id: string; label: string; sub?: string; meetsSlo?: boolean | null }
export interface PlanProposal {
  id: string;
  type: 'plan';
  status: ProposalStatus;
  title: string;
  rationale: string | null;
  candidate: string | null;
  options: PlanOption[];
  conc: number[];
  slo: { p90_intvty?: number | null; p90_ttft?: number | null };
  locked: string[];              // fields the run no longer accepts edits to: conc once calibration starts, candidate once the engine phase starts
  auto?: boolean;                // accepted by the run itself, not by a person
  until: number | null;          // auto-accepts at this time unless you act (review window)
}
export interface LeverItem { id: string; title: string; lane: string | null; why: string | null; testing: boolean; vetoed: boolean; picked?: boolean }
export interface LeversProposal {
  id: string;
  type: 'levers';
  status: ProposalStatus;
  rationale: string | null;
  items: LeverItem[];            // in queue order; vetoed ones included, flagged
  until: number | null;
}
export type Proposal = PlanProposal | LeversProposal;

export type NudgeTarget = { proposal: string } | { lever: string } | { lane: string } | null;
export interface SteerEvent {
  id: string;
  t: number;
  actor: 'you' | 'agent';
  by: string | null;
  action: string;                // nudge, redirect, edit, approve, veto, pause, resume, accepted, ...
  target: string | null;         // a proposal or lever id, or null for the whole run
  text: string;
  effect?: string | null;        // what the run changed in response
  seen?: string[];               // agents that received it (proof of delivery)
}

export interface SteerState {
  live: boolean;                 // false: the preview, nothing reaches the run
  paused: boolean;
  pending: number;               // your requests the run has not applied yet
  orchestratorAlive: boolean | null;
  windowS: number | null;
  pauseInfo: { since: number | null; by: string | null; why: string | null } | null;
  refused: { request: string; t: number; why: string }[];   // requests the run turned down
  proposals: Proposal[];
  events: SteerEvent[];
}

export interface Steer {
  state(): Promise<SteerState>;
  editPlan(pid: string, edit: { candidate?: string; conc?: number[]; slo?: { p90_intvty?: number; p90_ttft?: number } }, why?: string): Promise<SteerState>;
  approve(pid: string, why?: string): Promise<SteerState>;
  veto(pid: string, why?: string): Promise<SteerState>;
  reorderLevers(pid: string, order: string[]): Promise<SteerState>;
  vetoLevers(pid: string, veto: string[]): Promise<SteerState>;   // the whole vetoed set
  nudge(text: string, target: NudgeTarget): Promise<SteerState>;
  redirect(text: string, target: NudgeTarget): Promise<SteerState>;
  pause(): Promise<SteerState>;
  resume(): Promise<SteerState>;
}

export const targetKey = (t: NudgeTarget): string | null => (!t ? null : 'proposal' in t ? t.proposal : 'lever' in t ? t.lever : `lane:${t.lane}`);

// ---- the operator: who acts, with what token (memory only) -------------------------------------------------------
let operator: { by: string; token: string } | null = null;
let ask: (() => Promise<{ by: string; token: string } | null>) | null = null;
/** The sign-in dialog the live client calls before its first write (registered by the UI). */
export function setOperatorPrompt(f: () => Promise<{ by: string; token: string } | null>): void { ask = f; }
async function who(): Promise<{ by: string; token: string }> {
  if (operator) return operator;
  const o = ask ? await ask() : null;
  if (!o) throw new Error('Not signed in as an operator');
  operator = o;
  return o;
}

// ---- lane S's wire shape, and the adapter to the view ------------------------------------------------------------
interface WireProposal {
  id: string; type: string; round?: number; status: ProposalStatus; content?: any; options?: any; rationale?: string | null;
  edit_schema?: any; window?: { s?: number; until?: number } | null; decided?: { by?: string; t?: number; why?: string; auto?: boolean } | null;
  history?: { status: string; by?: string; t: number; why?: string; effect?: string }[];
}
interface WireState { proposals: WireProposal[]; paused: boolean; pause?: { since?: number; by?: string; why?: string } | null; window_s?: number; pending?: unknown[];
  nudges?: any[]; refused?: { request: string; t: number; why: string }[]; orchestrator_alive?: boolean }

function fromWire(w: WireState): SteerState {
  const proposals: Proposal[] = [];
  const events: SteerEvent[] = [];
  for (const p of w.proposals ?? []) {
    const until = p.window?.until ?? null;
    if (p.type === 'plan') {
      const c = p.content ?? {};
      const opts = Array.isArray(p.options?.candidates) ? p.options.candidates : Array.isArray(p.options) ? p.options : Array.isArray(c.candidates) ? c.candidates : [];
      proposals.push({ id: p.id, type: 'plan', status: p.status, title: c.label ?? c.candidate ?? 'Deployment plan', rationale: p.rationale ?? null,
        candidate: c.candidate ?? c.chosen ?? null, options: opts.map((o: any) => ({ id: String(o.id), label: String(o.label ?? o.id), meetsSlo: o.meets_slo ?? null,
          sub: o.gpus ? `${o.gpus} GPU${o.gpus === 1 ? '' : 's'}${o.engine ? `, ${o.engine}` : ''}` : undefined })),
        conc: Array.isArray(c.conc) ? c.conc : [], slo: c.slo ?? {}, locked: Array.isArray(c.locked) ? c.locked : [], auto: p.decided?.auto === true, until });
    } else if (p.type === 'levers') {
      const c = p.content ?? {};
      // the queue: proposed, staffed and vetoed levers (merged and rejected ones have left it)
      const list: any[] = (Array.isArray(c.levers) ? c.levers : Array.isArray(c.items) ? c.items : [])
        .filter((l: any) => !l.status || /proposed|staffed|testing|vetoed/i.test(String(l.status)));
      const veto = new Set<string>(Array.isArray(c.veto) ? c.veto : []);
      const staff = new Set<string>(Array.isArray(c.staff) ? c.staff : []);  // picked to be worked this round
      const order: string[] = Array.isArray(c.order) ? c.order : list.map((l) => l.id);
      const byId = new Map(list.map((l) => [String(l.id), l]));
      const ids = [...order.filter((id) => byId.has(id)), ...list.map((l) => String(l.id)).filter((id) => !order.includes(id))];
      proposals.push({ id: p.id, type: 'levers', status: p.status, rationale: p.rationale ?? null, until,
        items: ids.map((id) => { const l = byId.get(id); return { id, title: String(l.lever ?? l.title ?? id), lane: l.lane ?? null,
          // `why` is sometimes only the pass that proposed it (a tag such as "winner-r0"): not reasoning, so left out
          why: [l.why && !/^[\w.-]+$/.test(String(l.why)) ? l.why : l.rationale ?? null, typeof l.expected_gain_pct === 'number' ? `Predicted gain: about ${Math.round(l.expected_gain_pct)}%.` : null,
            l.regime ? `Where: ${l.regime}.` : null].filter(Boolean).join(' ') || null,
          testing: /staffed|testing/i.test(String(l.status ?? '')), vetoed: veto.has(id) || l.status === 'vetoed', picked: staff.has(id) }; }) });
    }
    for (const e of p.history ?? []) {
      const agent = !e.by || e.by === 'agent' || e.by === 'orchestrator';
      events.push({ id: `${p.id}:${e.t}:${e.status}`, t: e.t, actor: agent ? 'agent' : 'you', by: e.by ?? null, action: e.status, target: p.id,
        // the reason when one was given, else what happened (the effect), never the bare status word twice
        text: e.why || e.effect || String(e.status), effect: e.why ? e.effect ?? null : null });
    }
  }
  for (const n of w.nudges ?? []) {
    events.push({ id: `n:${n.t}:${n.text}`, t: n.t, actor: 'you', by: n.by ?? null, action: n.redirect ? 'redirect' : 'nudge',
      target: n.target ? targetKey(n.target) : null, text: n.why ? `${n.text} (${n.why})` : n.text, effect: n.effect ?? n.ack ?? null,
      seen: Array.isArray(n.seen_by) ? n.seen_by.map((x: any) => String(x.agent ?? x)) : undefined });
  }
  events.sort((a, b) => a.t - b.t);
  return { live: true, paused: !!w.paused, pending: (w.pending ?? []).length, orchestratorAlive: w.orchestrator_alive ?? null, windowS: w.window_s ?? null,
    pauseInfo: w.pause ? { since: w.pause.since ?? null, by: w.pause.by ?? null, why: w.pause.why ?? null } : null, refused: w.refused ?? [], proposals, events };
}

let probe: Promise<boolean> | null = null;
/** Whether the launcher serves lane S's steering API (read from its OpenAPI schema, once per page load). */
export function steeringLive(): Promise<boolean> {
  if (new URLSearchParams(location.search).get('mock') === 'steer') return Promise.resolve(false);
  probe ??= fetch('/api/openapi.json').then((r) => (r.ok ? r.json() : null)).then((s) => !!s?.paths?.['/v1/runs/{rid}/proposals']).catch(() => false);
  return probe;
}

async function liveSteer(run: RunDetail): Promise<Steer> {
  const rid = encodeURIComponent(run.id);
  return steerAt(`/api/v1/runs/${rid}/proposals`, `/api/v1/runs/${rid}`, `/api/v1/runs/${rid}`);
}

/** Steering for a run in any home, through the data service (arc/steer_proxy.py): the run's own home checks and signs
 *  each request with its own steering code, exactly as the launcher's API does for its checkout's runs. */
export function homeSteer(id: string): Promise<Steer> {
  const base = `/api/app/runs/${encodeURIComponent(id)}/steer`;
  return steerAt(base, base, `${base}/run`);
}

/** A live steering client: its state at `stateUrl`, writes under `postBase`, the run's state for the guards at `runUrl`. */
async function steerAt(stateUrl: string, postBase: string, runUrl: string): Promise<Steer> {
  const state = async () => {
    const r = await fetch(stateUrl);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return fromWire(await r.json());
  };
  const post = async (path: string, body: Record<string, unknown>) => {
    const o = await who();
    const r = await fetch(`${postBase}/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Arc-Operator-Token': o.token }, body: JSON.stringify({ ...body, by: o.by }) });
    if (r.status === 403) { operator = null; signOut(); }  // a wrong token or name: ask again next time
    if (!r.ok) {
      const j = await r.json().catch(() => null);
      throw new Error(typeof j?.detail === 'string' ? j.detail : Array.isArray(j?.detail) ? j.detail.map((d: any) => d.msg ?? String(d)).join('; ') : `${r.status} ${r.statusText}`);
    }
    return state();
  };
  // asked again of the run itself: what is off cannot be sent, whatever this page shows
  const guard = async (...cs: Control[]) => {
    const r = await fetch(runUrl);
    if (!r.ok) throw new Error('The run\u2019s state could not be read, so nothing was sent');
    const d = await r.json();
    for (const c of cs) { const why = controlOff(c, d); if (why) throw new Error(why); }
  };
  const pp = (pid: string, verb: string) => `proposals/${encodeURIComponent(pid)}/${verb}`;
  return {
    state,
    editPlan: async (pid, edit, why) => { await guard(...([edit.conc && 'loads', edit.slo && 'speed', edit.candidate && 'deployment'].filter(Boolean) as Control[])); return post(pp(pid, 'edit'), { edit, why }); },
    approve: (pid, why) => post(pp(pid, 'approve'), { why }),
    veto: (pid, why) => post(pp(pid, 'veto'), { why }),
    reorderLevers: (pid, order) => post(pp(pid, 'edit'), { edit: { order } }),
    vetoLevers: (pid, veto) => post(pp(pid, 'edit'), { edit: { veto } }),
    nudge: (text, target) => post('nudge', target ? { text, target } : { text }),
    redirect: async (text, target) => { await guard('redirect'); return post('redirect', target ? { text, target } : { text }); },
    pause: () => post('pause', {}),
    resume: async () => {
      const r = await fetch(runUrl);
      if (!r.ok) throw new Error('The run\u2019s state could not be read, so nothing was sent');
      if (resumeOff(await r.json())) throw new Error(RESUME_OFF_NOTE);
      return post('resume', {});
    },
  };
}

/** The steering client for one run: lane S's API when it is live, else the preview. */
export async function steerFor(run: RunDetail): Promise<Steer> {
  return run.source !== 'app_api' && await steeringLive() ? liveSteer(run) : mockSteer(run);
}

// One client per run for the page's lifetime, and a channel so the header, the tabs and the command bar redraw from the
// same state after any of them acts.
const clients = new Map<string, Promise<Steer>>();
export function steerClient(run: RunDetail): Promise<Steer> {
  let c = clients.get(run.id);
  if (!c) { c = steerFor(run); clients.set(run.id, c); }
  return c;
}
const subs = new Map<string, Set<(s: SteerState) => void>>();
const last = new Map<string, SteerState>();
export function onSteer(rid: string, fn: (s: SteerState) => void): () => void {
  const set = subs.get(rid) ?? new Set();
  set.add(fn);
  subs.set(rid, set);
  const cur = last.get(rid);
  if (cur) fn(cur);
  return () => set.delete(fn);
}
export function publishSteer(rid: string, s: SteerState): void {
  last.set(rid, s);
  subs.get(rid)?.forEach((fn) => fn(s));
}
/** Load (or reload) a run's steering state and tell every subscriber. */
export async function refreshSteer(run: RunDetail): Promise<SteerState> {
  const s = await (await steerClient(run)).state();
  publishSteer(run.id, s);
  return s;
}
