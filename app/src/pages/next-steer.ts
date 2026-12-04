// Steering on a stage run's page: the run in its own home, through the data service (arc/steer_proxy.py). What it
// proposed, with approve and veto; a note to the run (or redirect it); pause and resume. Every write asks for the
// operator token (kept in memory only), is checked and signed by the run's own steering code, and is applied by its
// orchestrator at its next checkpoint: the panel shows it as waiting until then.
import { h, mount } from '../dom';
import { dateTime } from '../format';
import { icon } from '../icons';
import { homeSteer, type Proposal, type Steer, type SteerState } from '../steer';
import { nudgeComposer, previewNote, steerThread } from './steer-ui';
import { info } from './next-run';

export function steerSection(id: string, byApp: boolean): HTMLElement | null {
  if (!byApp) return null;   // a run built by hand has no orchestrator to steer
  const box = h('div', { class: 'nx-panel nx-steer', style: 'padding:16px 24px' }, h('div', { class: 'nx-skel', style: 'height:48px' }));
  let steer: Steer | null = null, st: SteerState | null = null, err: string | null = null, busy = false;
  const act = async (f: () => Promise<SteerState>) => {
    if (busy) return;
    busy = true; err = null; draw();
    try { st = await f(); } catch (e) { err = (e as Error).message; }
    busy = false; draw();
  };
  const prop = (p: Proposal) => h('li', { dataset: { proposal: p.id } },
    h('span', { class: 'nx-f-title' }, p.type === 'plan' ? p.title : `Lever queue: ${p.items.length} lever${p.items.length === 1 ? '' : 's'}`,
      h('span', { class: 'row-sub' }, `${p.type}, ${p.status}${p.rationale ? `: ${p.rationale}` : ''}`)),
    p.status === 'proposed' ? h('span', { class: 'nx-f-value' },
      (() => { const b = h('button', { class: 'nx-more', type: 'button', disabled: busy }, 'Approve'); b.addEventListener('click', () => act(() => steer!.approve(p.id))); return b; })(),
      (() => { const b = h('button', { class: 'nx-more', type: 'button', disabled: busy }, 'Veto'); b.addEventListener('click', () => act(() => steer!.veto(p.id))); return b; })())
      : h('span', { class: 'nx-f-value faint small' }, p.status));
  const draw = () => {
    if (!st) { mount(box, err ? h('p', { class: 'muted' }, `Steering is not available for this run: ${err}`) : h('div', { class: 'nx-skel', style: 'height:48px' })); return; }
    const s = st;
    const pr = h('button', { class: 'nx-more', type: 'button', disabled: busy || !s.orchestratorAlive }, s.paused ? 'Resume' : 'Pause');
    pr.addEventListener('click', () => act(() => (s.paused ? steer!.resume() : steer!.pause())));
    mount(box,
      h('div', { class: 'small', style: 'display:flex;gap:16px;align-items:center;flex-wrap:wrap' },
        h('span', { class: `nx-state ${s.orchestratorAlive ? 'run' : 'idle'}` }, s.orchestratorAlive ? 'Its orchestrator is running' : 'Its orchestrator is not running: requests wait until the run is resumed'),
        s.paused ? h('span', { class: 'nx-state warn' }, icon('alert'), `Paused${s.pauseInfo?.by ? ` by ${s.pauseInfo.by}` : ''}${s.pauseInfo?.since ? `, ${dateTime(s.pauseInfo.since)}` : ''}`) : null,
        s.pending ? h('span', { class: 'nx-state warn' }, `${s.pending} request${s.pending === 1 ? '' : 's'} not applied yet`) : null, pr),
      previewNote(s),
      err ? h('p', { class: 'small bad-text', role: 'alert' }, err) : null,
      s.proposals.length ? h('ul', { class: 'nx-findings' }, s.proposals.map(prop)) : h('p', { class: 'small muted' }, 'The run has proposed nothing yet.'),
      nudgeComposer({ steer: steer!, target: null, placeholder: 'A note to the run: its agents get it at their next step', onState: (x) => { st = x; draw(); }, compact: true, live: s.live }),
      steerThread(s, 'all', 6));
  };
  homeSteer(id).then(async (c) => { steer = c; try { st = await c.state(); } catch (e) { err = (e as Error).message; } draw(); });
  return h('section', { class: 'nx-section', 'aria-label': 'Steering' },
    h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Steer this run'),
      info('steering', 'What the run proposed, with approve and veto; a note to its agents; pause and resume. Each request needs the operator token, is checked and signed by the run’s own steering code in its home, and is applied by its orchestrator at its next checkpoint. Every request is recorded as an intervention.'))), box);
}
