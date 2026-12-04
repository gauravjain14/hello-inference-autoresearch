// Live: the inference-observe board, embedded as is.
import { api, type RunDetail } from '../api';
import { h } from '../dom';
import { button, card, emptyState, loadingBlock, segmented } from '../ui';
import { live2Tab } from './run-live2';

export function liveTab(el: HTMLElement, run: RunDetail): () => void {
  if ((run.extras as any)?.release) return live2Tab(el, run);  // a run whose engine the live system served: its own timeline
  const host = h('div', null, loadingBlock('Checking the live view'));
  el.append(host);
  let alive = true;
  api.live().then((s) => {
    if (!alive) return;
    if (!s.board.up) {
      host.replaceChildren(card({ body: emptyState({ icon: 'wifiOff', title: 'The live view is not running',
        body: 'The live engine view (inference-observe) shows steps, KV cache and requests as the engine serves. Start its board to see it here.',
        actions: button({ label: 'Open the board', icon: 'external', href: s.board.url, external: true, variant: 'secondary' }) }) }));
      return;
    }
    const engineUrl = s.collector.up ? s.view : `${s.board.url}/`;
    const runUrl = run.links?.board ?? `${s.board.url}/?plate=2`;
    const frame = h('iframe', { class: 'live-frame', src: engineUrl, title: 'Live engine view', loading: 'lazy' });
    const open = button({ label: 'Open in a new tab', icon: 'external', size: 'sm', variant: 'ghost', href: engineUrl, external: true });
    const setView = (v: 'engine' | 'run') => {
      const url = v === 'engine' ? engineUrl : runUrl;
      frame.src = url;
      (open as HTMLAnchorElement).href = url;
    };
    host.replaceChildren(card({
      title: 'Live engine view', sub: s.collector.up ? 'Steps, KV cache, requests and expert routing of the engine streaming to the collector right now'
        : 'The collector is not answering, so the board shows its own sample feed',
      actions: h('div', { class: 'row' }, segmented([{ value: 'engine', label: 'Engine' }, { value: 'run', label: 'Run figures' }], 'engine', setView, 'View'), open),
      body: frame, bodyCls: 'flush',
    }));
  }).catch(() => {
    if (!alive) return;
    host.replaceChildren(card({ body: emptyState({ icon: 'wifiOff', title: 'Live status unavailable', body: 'The app service did not answer, so the live view cannot be located.' }) }));
  });
  return () => { alive = false; };
}
