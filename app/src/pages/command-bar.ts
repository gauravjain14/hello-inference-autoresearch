// The run's command bar (⌘K, or Redirect in the header): tell the run what to do in free text, aimed at the whole run
// or at one proposal, or pick a quick action. It sends through the same Steer client as the inline controls.
import type { RunDetail } from '../api';
import { h } from '../dom';
import { icon } from '../icons';
import { navigate } from '../router';
import type { NudgeTarget, Steer, SteerState } from '../steer';
import { toast } from '../ui';
import { resumeOff } from '../flags';
import { confirmPause } from './run';
import { control } from '../controls';

let openBar: (() => void) | null = null;

export function openCommandBar(o: { run: RunDetail; steer: Steer; state: SteerState; redirect?: boolean; onState: (s: SteerState) => void }): void {
  openBar?.();
  const prev = document.activeElement as HTMLElement | null;
  const base = `/runs/${encodeURIComponent(o.run.id)}`;
  const targets: { key: string; label: string; target: NudgeTarget }[] = [{ key: '', label: 'Whole run', target: null }];
  for (const p of o.state.proposals) {
    if (p.type === 'plan') targets.push({ key: p.id, label: `The plan: ${p.title}`, target: { proposal: p.id } });
    else {
      targets.push({ key: p.id, label: 'The optimization queue', target: { proposal: p.id } });
      for (const i of p.items.filter((x) => !x.vetoed).slice(0, 6)) targets.push({ key: i.id, label: `  ${i.title}`, target: { lever: i.id } });
    }
  }
  const sel = h('select', { class: 'select select-sm', 'aria-label': 'Aim at' }, targets.map((t) => h('option', { value: t.key }, t.label))) as HTMLSelectElement;
  const target = () => targets.find((t) => t.key === sel.value)?.target ?? null;
  const ta = h('textarea', { class: 'cmd-input', rows: 3, placeholder: o.redirect ? 'Where should the run go instead? “Stop tuning prefill; focus on decode at 16 users.”' : 'Tell the run what to do. “Try a host KV tier before CP.”', 'aria-label': 'Instruction' }) as HTMLTextAreaElement;
  const quick: { label: string; icon: string; run: () => void | Promise<void> }[] = [
    ...(o.state.live && o.state.paused && resumeOff(o.run) ? [] : [o.state.paused
      ? { label: 'Resume the run', icon: 'play', run: async () => { o.onState(await o.steer.resume()); toast(o.state.live ? 'Resume sent' : 'Resumed (preview, not sent)'); } }
      : { label: 'Pause the run', icon: 'pauseBars', run: async () => { if (o.state.live && !(await confirmPause(o.run))) return; o.onState(await o.steer.pause()); toast(o.state.live ? 'Pause sent' : 'Paused (preview, not sent)'); } }]),
    { label: 'Change the plan', icon: 'compass', run: () => navigate(`${base}/plan#change-plan`) },
    { label: 'Reorder the optimization queue', icon: 'layers', run: () => navigate(`${base}/optimizations#queue`) },
  ];
  const send = async () => {
    const text = ta.value.trim();
    if (!text) return;
    try {
      o.onState(o.redirect ? await o.steer.redirect(text, target()) : await o.steer.nudge(text, target()));
      toast(o.state.live ? 'Sent to the agent' : 'Saved in this browser (preview, not sent)');
      close();
    } catch (e) {
      toast(`Not sent: ${(e as Error).message}`, 'alertCircle');
    }
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape') close();
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); send(); }
  };
  const close = () => { back.remove(); document.removeEventListener('keydown', onKey); openBar = null; prev?.focus(); };
  const back = h('div', { class: 'dialog-backdrop cmd-backdrop', onclick: (e: MouseEvent) => { if (e.target === back) close(); } },
    h('div', { class: 'dialog cmd', role: 'dialog', 'aria-modal': 'true', 'aria-label': o.redirect ? 'Redirect the run' : 'Steer the run' },
      h('div', { class: 'cmd-head' }, icon(o.redirect ? 'compass' : 'message'), h('span', { class: 'medium' }, o.redirect ? 'Redirect the run' : 'Steer the run'),
        h('span', { class: 'spacer' }), h('span', { class: 'subtle t-12' }, 'Aim at'), sel),
      o.redirect ? h('div', { class: 'cmd-note' }, control('redirect', o.run).off ?? control('redirect', o.run).note ?? '') : null,
      ta,
      h('div', { class: 'cmd-foot' },
        h('div', { class: 'cmd-quick' }, quick.map((q) => h('button', { class: 'chip', type: 'button', onclick: async () => { await q.run(); close(); } }, icon(q.icon), q.label))),
        h('button', { class: 'btn btn-primary btn-sm', type: 'button', onclick: send }, icon('send'), 'Send')),
      o.state.live ? null : h('div', { class: 'cmd-note' }, 'Preview: steering is not connected to this run. This stays in this browser and is not sent.')));
  document.body.appendChild(back);
  document.addEventListener('keydown', onKey);
  openBar = close;
  ta.focus();
}
