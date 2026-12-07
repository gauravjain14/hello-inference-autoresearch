// Steering controls: the nudge composer, the steering thread, the optimization queue (accept, veto, reorder, nudge
// one) and the plan editor (another deployment, the service level, the loads). Each acts through a Steer client (lane
// S's API, or the labelled preview) and redraws from the state that client returns, so what you see is what the
// steering service holds.
import type { RunDetail } from '../api';
import { h } from '../dom';
import { ago, int, stamp } from '../format';
import { icon } from '../icons';
import { setOperatorPrompt, targetKey, type LeversProposal, type NudgeTarget, type PlanProposal, type Steer, type SteerEvent, type SteerState } from '../steer';
import { badge, banner, button, tag, toast } from '../ui';
import { control, controlOff } from '../controls';

export type OnState = (s: SteerState) => void;

/** Says plainly when steering is a preview, and when the run has not applied your requests yet. */
export function previewNote(s: SteerState): HTMLElement | null {
  const refused = s.refused.slice(-1)[0];
  if (s.live && refused && Date.now() / 1000 - refused.t < 3600) {
    return banner('bad', 'alertCircle', h('strong', null, 'The run turned down a request. '), refused.why);
  }
  if (!s.live) {
    return banner('accent', 'info', h('strong', null, 'Steering preview. '),
      'Steering is not connected to this run, so what you do here stays in this browser: it is not sent to the run, and no agent replies.');
  }
  if (s.pending) {
    return banner('accent', 'clock', h('strong', null, `${s.pending} request${s.pending === 1 ? '' : 's'} pending. `),
      s.orchestratorAlive === false ? `The run is not running, so it applies ${s.pending === 1 ? 'it' : 'them'} when it resumes.` : `The run applies ${s.pending === 1 ? 'it' : 'them'} at its next checkpoint, usually within seconds.`);
  }
  return null;
}

/** Auto-accept countdown for a proposal with a review window. */
export function windowNote(until: number | null): HTMLElement | null {
  if (!until) return null;
  const left = Math.max(0, until - Date.now() / 1000);
  if (!left) return null;
  return h('span', { class: 'window-note' }, icon('clock'), `Goes ahead in ${left >= 60 ? `${Math.floor(left / 60)} min` : `${Math.ceil(left)} s`} unless you act`);
}

/** A free-text nudge to the whole run (target null), a proposal or one lever, with suggestions to start from. */
export function nudgeComposer(o: { steer: Steer; target: NudgeTarget; placeholder: string; suggestions?: string[]; onState: OnState; compact?: boolean; autofocus?: boolean; live: boolean }): HTMLElement {
  const ta = h('textarea', { class: 'input nudge-input', rows: o.compact ? 1 : 2, placeholder: o.placeholder, 'aria-label': o.placeholder }) as HTMLTextAreaElement;
  const send = button({ label: 'Send', icon: 'send', variant: 'primary', size: 'sm', attrs: { 'data-act': 'nudge-send' }, onClick: () => submit() });
  const grow = () => { ta.style.height = 'auto'; ta.style.height = `${Math.min(160, ta.scrollHeight)}px`; };
  const setBusy = (b: boolean) => { (send as HTMLButtonElement).disabled = b || !ta.value.trim(); };
  const submit = async () => {
    const text = ta.value.trim();
    if (!text) return;
    setBusy(true);
    try {
      o.onState(await o.steer.nudge(text, o.target));
      ta.value = '';
      grow();
      toast(o.live ? 'Sent. The run picks it up at its next checkpoint.' : 'Saved in this browser (preview, not sent)');
    } catch (e) {
      toast(`Not sent: ${(e as Error).message}`, 'alertCircle');
    } finally {
      setBusy(false);
    }
  };
  ta.addEventListener('input', () => { grow(); setBusy(false); });
  ta.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); submit(); } });
  setBusy(false);
  if (o.autofocus) setTimeout(() => ta.focus(), 0);
  return h('div', { class: 'nudge' },
    h('div', { class: 'nudge-row' }, ta, send),
    o.suggestions?.length ? h('div', { class: 'nudge-suggest' }, o.suggestions.map((s) => h('button', { class: 'chip sm', type: 'button', onclick: () => { ta.value = s; grow(); setBusy(false); ta.focus(); } }, s))) : null);
}

const ACTION_LABEL: Record<string, string> = {
  nudge: 'Nudge', redirect: 'Redirect', edit: 'Edit', edited: 'Edited', veto: 'Veto', vetoed: 'Vetoed', approve: 'Accept', accepted: 'Accepted',
  pause: 'Pause', resume: 'Resume', proposed: 'Proposed', superseded: 'Replaced',
};

/** The steering history for one target (a proposal or lever id), the whole run (null) or everything ('all'): your
 *  actions, and the run's responses with what each changed. */
export function steerThread(s: SteerState, target: string | null | 'all', limit = 6): HTMLElement | null {
  const evs = s.events.filter((e) => target === 'all' || e.target === target).slice(-limit).reverse();
  if (!evs.length) return null;
  const lastYours = evs.find((e) => e.actor === 'you');
  const answered = lastYours ? evs.some((e) => e.actor === 'agent' && e.t >= lastYours.t) || !!lastYours.effect : true;
  return h('ol', { class: 'steer-thread' },
    lastYours && !answered ? h('li', { class: 'st-pending' }, icon('clock'), s.live ? 'Waiting for the run to respond.' : 'Preview: no agent replies here.') : null,
    evs.map((e: SteerEvent) => h('li', { class: ['st-item', e.actor === 'agent' ? 'st-agent' : 'st-you'] },
      h('div', { class: 'st-meta' }, h('span', { class: 'st-who' }, e.actor === 'agent' ? 'Agent' : e.by ?? 'You'), h('span', { class: 'st-act' }, ACTION_LABEL[e.action] ?? e.action),
        h('span', { class: 'st-time', title: ago(e.t) }, stamp(e.t))),
      h('div', { class: 'st-text' }, e.text),
      e.effect ? h('div', { class: 'st-changed' }, icon('check'), e.effect) : null,
      e.seen?.length ? h('div', { class: 'st-seen' }, `Seen by ${e.seen.join(', ')}`) : null)));
}

// ---- optimization queue ------------------------------------------------------------------------------------------
const openNudges = new Set<string>();  // composers you opened stay open when the queue redraws

/** The optimization queue: what the agent tries next, in order. Veto one, reorder (drag or the arrows), nudge one, or
 *  accept the whole queue. Vetoed items sit below with Undo. */
export function leverQueue(_run: RunDetail, s: SteerState, steer: Steer, onState: OnState): HTMLElement {
  const qs = s.proposals.filter((p): p is LeversProposal => p.type === 'levers');
  const q = qs[qs.length - 1];
  if (!q) return h('p', { class: 'subtle' }, 'Nothing queued yet. The agent proposes optimizations after profiling, ranked by the gap each can close.');
  const live = q.items.filter((i) => !i.vetoed);
  const vetoed = q.items.filter((i) => i.vetoed);
  const list = h('ol', { class: 'queue', 'aria-label': 'Optimization queue, in order' });
  const doAct = async (f: () => Promise<SteerState>, done?: string) => {
    try { onState(await f()); if (done) toast(s.live ? `${done}. The run applies it at its next checkpoint.` : `${done} (preview, not sent)`); } catch (e) { toast(`Not done: ${(e as Error).message}`, 'alertCircle'); }
  };
  const ids = q.items.map((i) => i.id);
  const vetoSet = (add: string | null, remove: string | null) => [...q.items.filter((i) => i.vetoed && i.id !== remove).map((i) => i.id), ...(add ? [add] : [])];
  const move = (from: number, to: number) => {
    if (to < 0 || to >= live.length || from === to) return;
    const order = live.map((i) => i.id);
    const [m] = order.splice(from, 1);
    order.splice(to, 0, m);
    doAct(() => steer.reorderLevers(q.id, [...order, ...ids.filter((id) => !order.includes(id))]), 'Queue reordered');
  };
  let dragFrom = -1;
  live.forEach((item, i) => {
    const composerHost = h('div', { class: 'queue-nudge' });
    const showNudge = (focus: boolean) => composerHost.replaceChildren(nudgeComposer({ steer, target: { lever: item.id }, compact: true, autofocus: focus, onState, live: s.live,
      placeholder: `Nudge “${item.title}”: when to run it, what to try, what to skip`,
      suggestions: ['Do this before the rest', 'Hold until the next gate', 'Try the smaller variant first'] }),
    steerThread(s, item.id, 3) ?? h('span'));
    const toggleNudge = () => {
      if (openNudges.has(item.id)) { openNudges.delete(item.id); composerHost.replaceChildren(); return; }
      openNudges.add(item.id);
      showNudge(true);
    };
    if (openNudges.has(item.id) || s.events.some((e) => e.target === item.id && e.action === 'nudge')) { openNudges.add(item.id); showNudge(false); }
    const li = h('li', { class: ['queue-item', item.testing ? 'in-flight' : ''], draggable: 'true', dataset: { id: item.id } },
      h('div', { class: 'queue-grip', title: 'Drag to reorder', 'aria-hidden': 'true' }, icon('grip')),
      h('div', { class: 'queue-rank num' }, String(i + 1)),
      h('div', { class: 'queue-main' },
        h('div', { class: 'row gap-1 wrap base' }, h('span', { class: 'queue-title' }, item.title),
          item.lane ? tag(`Lane ${item.lane}`) : null,
          item.testing ? badge('Testing now', 'accent', { dot: true }) : item.picked ? badge('Picked this round', 'neutral') : null),
        item.why ? h('details', { class: 'queue-why' }, h('summary', null, 'Why the agent proposes it'), h('p', null, item.why)) : null,
        composerHost),
      h('div', { class: 'queue-side' },
        button({ icon: 'arrowUp', variant: 'ghost', size: 'sm', ariaLabel: `Move ${item.title} up`, disabled: i === 0, onClick: () => move(i, i - 1) }),
        button({ icon: 'arrowDown', variant: 'ghost', size: 'sm', ariaLabel: `Move ${item.title} down`, disabled: i === live.length - 1, onClick: () => move(i, i + 1) }),
        button({ label: 'Nudge', icon: 'message', variant: 'ghost', size: 'sm', attrs: { 'data-act': 'lever-nudge' }, onClick: toggleNudge }),
        button({ label: item.testing ? 'Stop' : 'Veto', icon: 'x', variant: 'ghost', size: 'sm', attrs: { 'data-act': 'lever-veto' },
          onClick: () => doAct(() => steer.vetoLevers(q.id, vetoSet(item.id, null)), `Vetoed: ${item.title}`) })));
    li.addEventListener('dragstart', (e) => { dragFrom = i; li.classList.add('dragging'); e.dataTransfer?.setData('text/plain', item.id); });
    li.addEventListener('dragend', () => { li.classList.remove('dragging'); list.querySelectorAll('.drop-before, .drop-after').forEach((x) => x.classList.remove('drop-before', 'drop-after')); });
    li.addEventListener('dragover', (e) => {
      e.preventDefault();
      const r = li.getBoundingClientRect();
      const after = e.clientY > r.top + r.height / 2;
      li.classList.toggle('drop-after', after);
      li.classList.toggle('drop-before', !after);
    });
    li.addEventListener('dragleave', () => li.classList.remove('drop-before', 'drop-after'));
    li.addEventListener('drop', (e) => {
      e.preventDefault();
      const after = li.classList.contains('drop-after');
      li.classList.remove('drop-before', 'drop-after');
      if (dragFrom < 0) return;
      let to = after ? i + 1 : i;
      if (dragFrom < to) to -= 1;
      move(dragFrom, to);
      dragFrom = -1;
    });
    list.append(li);
  });
  const stateLine = q.status === 'accepted' ? badge('Accepted', 'good') : q.status === 'edited' ? badge('Changed by you', 'neutral') : q.status === 'vetoed' ? badge('Vetoed', 'bad') : null;
  return h('div', { class: 'stack gap-2' },
    h('div', { class: 'row between base gap-2 wrap' },
      h('div', { class: 'row gap-1 base wrap' }, h('span', { class: 'subtle t-13' }, `${int(live.length)} queued${q.rationale ? `. ${q.rationale}` : ''}`), stateLine, windowNote(q.until)),
      q.status !== 'accepted' ? button({ label: 'Accept this order', icon: 'check', variant: 'secondary', size: 'sm', attrs: { 'data-act': 'queue-accept' },
        onClick: () => doAct(() => steer.approve(q.id), 'Queue accepted') }) : null),
    live.length ? list : h('p', { class: 'subtle' }, vetoed.length ? 'Everything in the queue is vetoed.' : 'All proposed levers for this round are already staffed or completed — see the Optimizations table below.'),
    vetoed.length ? h('details', { class: 'disclosure' }, h('summary', null, `Vetoed (${int(vetoed.length)})`),
      h('ul', { class: 'plain-list vetoed-list' }, vetoed.map((i) => h('li', { class: 'row between gap-2' }, h('span', { class: 'strike' }, i.title),
        button({ label: 'Undo', icon: 'rotate', variant: 'ghost', size: 'sm', onClick: () => doAct(() => steer.vetoLevers(q.id, vetoSet(null, i.id)), `Back in the queue: ${i.title}`) }))))) : null);
}

// ---- plan editor -------------------------------------------------------------------------------------------------

const parseConc = (v: string): number[] | null => {
  const xs = v.split(/[\s,]+/).filter(Boolean).map(Number);
  return xs.length && xs.every((x) => Number.isInteger(x) && x > 0) ? [...new Set(xs)].sort((a, b) => a - b) : null;
};

/** The deployment plan as a live proposal: pick another deployment, change the service level or the loads, or nudge. */
export function planEditor(s: SteerState, steer: Steer, onState: OnState, run: RunDetail): HTMLElement | null {
  const p = s.proposals.find((x): x is PlanProposal => x.type === 'plan');
  if (!p) return null;
  const draft: { candidate?: string; conc?: number[]; slo?: { p90_intvty?: number; p90_ttft?: number } } = {};
  const err = h('div', { class: 'field-error', role: 'alert' });
  const apply = button({ label: 'Propose this change', variant: 'primary', size: 'sm', disabled: true, attrs: { 'data-act': 'plan-apply' }, onClick: async () => {
    try {
      onState(await steer.editPlan(p.id, { ...draft }));
      toast(s.live ? 'Sent. The run re-plans at its next checkpoint.' : 'Saved in this browser (preview, not sent)');
    } catch (e) { err.textContent = (e as Error).message; }
  } });
  const dirty = () => { (apply as HTMLButtonElement).disabled = !Object.keys(draft).length; err.textContent = ''; };
  const candWhy = controlOff('deployment', run);
  const speed = control('speed', run);
  const speedWhy = speed.off;
  const candLocked = !!candWhy;
  const choice = p.options.length > 1 ? h('fieldset', { class: 'plan-choice', disabled: candLocked ? true : undefined }, h('legend', { class: 'stat-label' }, 'Deployment',
    candLocked ? h('span', { class: 'subtle t-12' }, `  ${candWhy}`) : null),
    p.options.map((o) => {
      const r = h('input', { type: 'radio', name: 'pf-candidate', value: o.id, checked: o.id === p.candidate ? true : undefined }) as HTMLInputElement;
      r.addEventListener('change', () => { if (o.id === p.candidate) delete draft.candidate; else draft.candidate = o.id; dirty(); });
      return h('label', { class: 'plan-opt' }, r, h('span', { class: 'stack', style: 'gap:2px' }, h('span', { class: 'medium' }, o.label, o.id === p.candidate ? h('span', { class: 'subtle' }, ' (current)') : null),
        o.sub || o.meetsSlo !== undefined ? h('span', { class: 'subtle t-12' }, [o.sub, o.meetsSlo === true ? 'meets your service level' : o.meetsSlo === false ? 'misses your service level' : null].filter(Boolean).join(' · ')) : null));
    })) : null;
  const num = (label: string, value: number | null | undefined, unit: string, set: (v: number | null) => void) => {
    const inp = h('input', { class: 'input input-sm num', type: 'number', min: 0, step: 'any', value: value ?? undefined, placeholder: 'Not set', disabled: speedWhy ? true : undefined, 'aria-label': label }) as HTMLInputElement;
    inp.addEventListener('input', () => { set(inp.value === '' ? null : Number(inp.value)); dirty(); });
    return h('label', { class: 'plan-num' }, h('span', { class: 'stat-label' }, label), h('span', { class: 'row gap-1 base' }, inp, h('span', { class: 'subtle t-13' }, unit)));
  };
  const setSlo = (k: 'p90_intvty' | 'p90_ttft', v: number | null, orig: number | null | undefined) => {
    draft.slo = { ...(draft.slo ?? {}) };
    if (v === null || v === orig) delete draft.slo[k]; else draft.slo[k] = v;
    if (!Object.keys(draft.slo).length) delete draft.slo;
  };
  const concLocked = p.locked.includes('conc') || !!controlOff('loads', run);
  const concIn = h('input', { class: 'input input-sm num', type: 'text', value: p.conc.join(', ') || undefined, placeholder: '1, 16, 64', disabled: concLocked ? true : undefined, 'aria-label': 'Loads to measure, concurrent users' }) as HTMLInputElement;
  concIn.addEventListener('input', () => {
    const v = parseConc(concIn.value);
    if (v && v.join() !== p.conc.join()) draft.conc = v; else delete draft.conc;
    dirty();
    if (concIn.value.trim() && !v) err.textContent = 'Loads are whole numbers of users, separated by commas.';
  });
  return h('div', { class: 'plan-editor' },
    h('div', { class: 'plan-editor-grid' },
      h('div', { class: 'stack gap-2' },
        h('div', { class: 'row gap-1 base wrap' }, h('span', { class: 'medium' }, p.title),
          p.status === 'edited' ? badge('Changed by you', 'neutral') : p.status === 'accepted' ? badge(p.auto ? 'Accepted by the run' : 'Accepted', p.auto ? 'neutral' : 'good') : p.status === 'vetoed' ? badge('Vetoed', 'bad') : null, windowNote(p.until)),
        choice,
        h('div', { class: 'plan-nums' },
          num('Speed per user, at least', p.slo.p90_intvty, 'tok/s', (v) => setSlo('p90_intvty', v, p.slo.p90_intvty)),
          num('TTFT, within', p.slo.p90_ttft, 's', (v) => setSlo('p90_ttft', v, p.slo.p90_ttft)),
          h('label', { class: 'plan-num' }, h('span', { class: 'stat-label' }, 'Loads, users'), concIn,
            concLocked ? h('span', { class: 'subtle t-12' }, 'Locked: measuring has started') : null)),
        h('p', { class: 'subtle t-13' }, `Speed targets. ${speedWhy ?? speed.note}`),
        err,
        h('div', { class: 'row gap-1 base' }, apply,
          p.status === 'proposed' ? button({ label: 'Accept as proposed', icon: 'check', variant: 'secondary', size: 'sm', attrs: { 'data-act': 'plan-accept' }, onClick: async () => {
            try { onState(await steer.approve(p.id)); toast(s.live ? 'Accepted. The run goes ahead with this plan.' : 'Accepted (preview, not sent)'); } catch (e) { err.textContent = (e as Error).message; }
          } }) : null)),
      h('div', { class: 'stack gap-2' },
        p.rationale ? agentWhy('Why the agent chose it', p.rationale) : null,
        nudgeComposer({ steer, target: { proposal: p.id }, onState, live: s.live, placeholder: 'Nudge the plan: “try a host KV tier before CP”, “fewer GPUs”',
          suggestions: ['Try a host-memory KV tier first', 'Use fewer GPUs', 'Plan for 100 tok/s/user'] }),
        steerThread(s, p.id, 4))));
}

/** The agent's reasoning, next to what it proposes; long reasoning opens on request. */
function agentWhy(label: string, text: string): HTMLElement {
  const long = text.length > 320;
  const p = h('p', { class: long ? 'clamp-4' : '' }, text);
  const more = long ? h('button', { class: 'link-btn', type: 'button', onclick: () => { const open = p.classList.toggle('clamp-4'); more!.textContent = open ? 'Show all' : 'Show less'; } }, 'Show all') : null;
  return h('div', { class: 'agent-why' }, h('div', { class: 'stat-label' }, label), p, more);
}

// ---- operator sign-in (live steering only) -----------------------------------------------------------------------

/** Who is steering, and the operator token: asked once per page, kept in memory only. */
setOperatorPrompt(() => new Promise((resolve) => {
  const prev = document.activeElement as HTMLElement | null;
  const name = h('input', { class: 'input', type: 'text', autocomplete: 'name', placeholder: 'Your name', 'aria-label': 'Your name' }) as HTMLInputElement;
  const token = h('input', { class: 'input', type: 'password', autocomplete: 'off', placeholder: 'Operator token', 'aria-label': 'Operator token' }) as HTMLInputElement;
  const close = (v: { by: string; token: string } | null) => { back.remove(); document.removeEventListener('keydown', onKey); prev?.focus(); resolve(v); };
  const ok = () => { if (name.value.trim() && token.value.trim()) close({ by: name.value.trim(), token: token.value.trim() }); };
  const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') close(null); if (e.key === 'Enter') ok(); };
  const back = h('div', { class: 'dialog-backdrop' }, h('div', { class: 'dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'op-title' },
    h('div', { class: 'dialog-body stack gap-2' }, h('h2', { class: 'dialog-title', id: 'op-title' }, 'Steer as an operator'),
      h('p', { class: 'muted' }, 'Steering changes what the run does, so it is recorded under your name. The token is kept for this page only and never stored.'),
      name, token),
    h('div', { class: 'dialog-foot' }, button({ label: 'Cancel', variant: 'ghost', onClick: () => close(null) }), button({ label: 'Continue', variant: 'primary', onClick: ok }))));
  document.body.appendChild(back);
  document.addEventListener('keydown', onKey);
  name.focus();
}));

export { targetKey };
