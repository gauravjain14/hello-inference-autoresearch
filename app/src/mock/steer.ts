// PREVIEW of steering, until lane S's API is live. The proposals are the run's real ones (its deployment plan and its
// optimization queue, read from the run); what you do to them is kept in this browser (localStorage) and is NOT sent
// to the run. No agent reply is made up: your actions show as sent, with a note that no agent answers in the preview.
import type { RunDetail } from '../api';
import { cleanLeverTitle, stateOf } from '../model';
import { loadExtras } from '../run-extras';
import { targetKey, type LeversProposal, type PlanProposal, type Proposal, type Steer, type SteerEvent, type SteerState } from '../steer';

interface Saved {
  status: Record<string, Proposal['status']>;
  plan: { candidate?: string; conc?: number[]; slo?: { p90_intvty?: number; p90_ttft?: number } } | null;
  order: string[] | null;
  veto: string[];
  events: SteerEvent[];
  paused: boolean;
}
const empty = (): Saved => ({ status: {}, plan: null, order: null, veto: [], events: [], paused: false });
const key = (rid: string) => `arc.steer.${rid}`;
const load = (rid: string): Saved => {
  try {
    const s = JSON.parse(localStorage.getItem(key(rid)) ?? 'null');
    if (s && typeof s === 'object') return { ...empty(), ...s };
  } catch { /* a broken entry starts over */ }
  return empty();
};
const save = (rid: string, s: Saved) => { try { localStorage.setItem(key(rid), JSON.stringify(s)); } catch { /* private mode */ } };
let seq = 0;
const ev = (e: Omit<SteerEvent, 'id' | 't' | 'actor' | 'by'>): SteerEvent => ({ id: `p${Date.now()}-${seq++}`, t: Date.now() / 1000, actor: 'you', by: null, ...e });

/** The run's own proposals: its deployment plan, and its optimization queue (proposed and testing levers). */
async function baseProposals(run: RunDetail): Promise<Proposal[]> {
  const out: Proposal[] = [];
  const x = await loadExtras(run).catch(() => null);
  const p = x?.plan?.result;
  if (p) {
    const chosen = (p.candidates ?? []).find((c) => c.id === p.chosen);
    const slo = (p as any).slo ?? (run.spec as any)?.slo ?? {};
    const started = (name: string) => run.phases.some((ph) => ph.name === name && ph.state !== 'pending');
    out.push({ id: 'plan', type: 'plan', status: 'proposed', title: p.label ?? chosen?.label ?? 'Deployment plan', rationale: chosen?.why ?? null,
      candidate: p.chosen ?? null, until: null, locked: [...(started('calibration') ? ['conc'] : []), ...(started('engine') ? ['candidate'] : [])],
      options: (p.candidates ?? []).slice(0, 6).map((c) => ({ id: c.id, label: c.label, sub: `${c.gpus} GPU${c.gpus === 1 ? '' : 's'}${c.engine ? `, ${c.engine}` : ''}` })),
      conc: Array.isArray((run.spec as any)?.conc) ? (run.spec as any).conc : (p as any).at_slo?.conc ? [(p as any).at_slo.conc] : [],
      slo: { p90_intvty: slo.p90_intvty ?? null, p90_ttft: slo.p90_ttft ?? null } } satisfies PlanProposal);
  }
  const queue = (run.levers ?? []).filter((l) => ['proposed', 'testing'].includes(stateOf(l, run)));
  if (queue.length) {
    out.push({ id: 'levers', type: 'levers', status: 'proposed', rationale: 'Ranked by the gap each can close, from profiling.', until: null,
      items: queue.map((l) => ({ id: `lever:${l.lever}`, title: cleanLeverTitle(l.lever), lane: l.lane ?? null, why: l.evidence ?? null,
        testing: stateOf(l, run) === 'testing', vetoed: false })) } satisfies LeversProposal);
  }
  return out;
}

export function mockSteer(run: RunDetail): Steer {
  const rid = run.id;
  let base: Promise<Proposal[]> | null = null;
  const state = async (): Promise<SteerState> => {
    base ??= baseProposals(run);
    const s = load(rid);
    const proposals = (await base).map((p): Proposal => {
      if (p.type === 'plan') {
        const e = s.plan;
        return { ...p, status: s.status[p.id] ?? (e ? 'edited' : p.status), candidate: e?.candidate ?? p.candidate, conc: e?.conc ?? p.conc, slo: { ...p.slo, ...(e?.slo ?? {}) } };
      }
      const veto = new Set(s.veto);
      const pos = new Map((s.order ?? []).map((id, i) => [id, i]));
      const items = [...p.items].sort((a, b) => (pos.get(a.id) ?? 1e9) - (pos.get(b.id) ?? 1e9)).map((i) => ({ ...i, vetoed: veto.has(i.id) }));
      return { ...p, items, status: s.status[p.id] ?? (s.order || s.veto.length ? 'edited' : p.status) };
    });
    return { live: false, paused: s.paused, pending: 0, orchestratorAlive: null, windowS: null, pauseInfo: null, refused: [], proposals, events: s.events };
  };
  const act = async (f: (s: Saved) => void) => { const s = load(rid); f(s); save(rid, s); return state(); };
  const titleOf = async (id: string) => {
    for (const p of (await state()).proposals) {
      if (p.id === id) return p.type === 'plan' ? `the plan (${p.title})` : 'the optimization queue';
      if (p.type === 'levers') { const i = p.items.find((x) => x.id === id); if (i) return i.title; }
    }
    return id;
  };
  return {
    state,
    editPlan: async (pid, edit, why) => act((s) => {
      s.plan = { ...(s.plan ?? {}), ...edit, slo: { ...(s.plan?.slo ?? {}), ...(edit.slo ?? {}) } };
      delete s.status[pid];
      const parts = [edit.candidate ? `deployment ${edit.candidate}` : '', edit.slo?.p90_intvty ? `at least ${edit.slo.p90_intvty} tok/s per user` : '',
        edit.slo?.p90_ttft ? `first token within ${edit.slo.p90_ttft} s` : '', edit.conc ? `loads ${edit.conc.join(', ')}` : ''].filter(Boolean);
      s.events.push(ev({ action: 'edit', target: pid, text: `Changed the plan: ${parts.join('; ')}${why ? `. ${why}` : ''}` }));
    }),
    approve: async (pid, why) => { const t = await titleOf(pid); return act((s) => { s.status[pid] = 'accepted'; s.events.push(ev({ action: 'approve', target: pid, text: `Accepted ${t}${why ? `: ${why}` : ''}` })); }); },
    veto: async (pid, why) => { const t = await titleOf(pid); return act((s) => { s.status[pid] = 'vetoed'; s.events.push(ev({ action: 'veto', target: pid, text: `Vetoed ${t}${why ? `: ${why}` : ''}` })); }); },
    reorderLevers: async (pid, order) => act((s) => { s.order = order; delete s.status[pid]; s.events.push(ev({ action: 'edit', target: pid, text: 'Reordered the optimization queue' })); }),
    vetoLevers: async (pid, veto) => {
      const before = new Set(load(rid).veto);
      const added = veto.filter((v) => !before.has(v));
      const removed = [...before].filter((v) => !veto.includes(v));
      const names = await Promise.all([...added, ...removed].map(titleOf));
      return act((s) => {
        s.veto = veto;
        delete s.status[pid];
        s.events.push(ev({ action: added.length ? 'veto' : 'edit', target: added[0] ?? removed[0] ?? pid,
          text: added.length ? `Vetoed ${names.slice(0, added.length).join(', ')}` : `Put ${names.join(', ')} back in the queue` }));
      });
    },
    nudge: async (text, target) => act((s) => { s.events.push(ev({ action: 'nudge', target: targetKey(target), text })); }),
    redirect: async (text, target) => act((s) => { s.events.push(ev({ action: 'redirect', target: targetKey(target), text })); }),
    pause: async () => act((s) => { s.paused = true; s.events.push(ev({ action: 'pause', target: null, text: 'Paused the run' })); }),
    resume: async () => act((s) => { s.paused = false; s.events.push(ev({ action: 'resume', target: null, text: 'Resumed the run' })); }),
  };
}
