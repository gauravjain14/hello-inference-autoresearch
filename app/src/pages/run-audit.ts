// Audit: the run's ledger, re-verified on every read, with downloads.
import { api, type LedgerPage, type LedgerRecord, type RunDetail } from '../api';
import { h } from '../dom';
import { dateTime, int, shortSha } from '../format';
import { icon } from '../icons';
import { eventText, eventTone, correctionsOf, noteVerdicts } from '../model';
import { reportMarkdown } from '../report-md';
import { button, card, download, emptyState, errorState, idChip, loadingBlock, statusIcon, toast } from '../ui';

const PAGE = 50;

export function auditTab(el: HTMLElement, run: RunDetail): () => void {
  let alive = true;
  let stream = '';
  let q = new URLSearchParams(location.search).get('q')?.trim() ?? '';  // evidence links open the log filtered
  let page: LedgerPage | null = null;
  let records: LedgerRecord[] = [];
  const integrity = h('div', null, card({ body: loadingBlock('Verifying the ledger') }));
  const list = h('div');
  const more = h('div', { class: 'list-more' });
  const streamSel = h('select', { class: 'select', 'aria-label': 'Stream', style: 'width:200px' }, h('option', { value: '' }, 'All streams'));
  const search = h('input', { class: 'input', type: 'search', placeholder: 'Search records', 'aria-label': 'Search records', style: 'width:260px', value: q || undefined });
  let debounce = 0;
  search.addEventListener('input', () => {
    clearTimeout(debounce);
    debounce = window.setTimeout(() => { q = search.value.trim(); load(true); }, 250);
  });
  streamSel.addEventListener('change', () => { stream = streamSel.value; load(true); });

  const downloads = h('div', { class: 'row' },
    button({ label: 'Download report', icon: 'download', size: 'sm', attrs: { 'data-act': 'dl-report' }, onClick: async () => {
      try {
        const full = await api.ledger(run.id, { limit: 1 });
        download(`${run.id}-report.md`, reportMarkdown(run, full), 'text/markdown');
      } catch {
        download(`${run.id}-report.md`, reportMarkdown(run, null), 'text/markdown');
      }
    } }),
    button({ label: 'Download ledger', icon: 'download', size: 'sm', attrs: { 'data-act': 'dl-ledger' }, onClick: async () => {
      try {
        const all = await api.ledger(run.id, { limit: 2000 });
        const lines = all.records.slice().reverse().map((r) => JSON.stringify({ stream: r.stream, index: r.index, sha: r.sha, prev: r.prev, rec: r.rec }));
        download(`${run.id}-ledger.jsonl`, lines.join('\n') + '\n', 'application/x-ndjson');
      } catch (e) {
        toast(`Download failed: ${(e as Error).message}`, 'alertCircle');
      }
    } }));

  el.append(h('div', { class: 'stack gap-3' }, integrity,
    card({ title: 'Records', sub: 'Every measurement, decision and change, newest first', actions: downloads,
      body: h('div', null, h('div', { class: 'row gap-1 toolbar' }, streamSel, search), list, more), bodyCls: 'flush' })));

  const load = async (reset: boolean) => {
    if (reset) {
      records = [];
      list.classList.add('refreshing');
    }
    try {
      const p = await api.ledger(run.id, { stream: stream || undefined, q: q || undefined, offset: records.length, limit: PAGE });
      noteVerdicts(p.records as any);
      if (!alive) return;
      page = p;
      records = records.concat(p.records);
      if (streamSel.options.length === 1) for (const s of p.streams) streamSel.append(h('option', { value: s.name }, `${s.name} (${s.records})`));
      integrity.replaceChildren(integrityCard(p));
      list.replaceChildren(records.length ? recordTable(records) : emptyState({ compact: true, icon: 'search', title: q || stream ? 'No records match' : 'No records yet' }));
      more.replaceChildren(records.length < p.total ? button({ label: `Show more (${int(p.total - records.length)} left)`, size: 'sm', variant: 'ghost', onClick: () => load(false) }) : h('span'));
    } catch (e) {
      if (!alive) return;
      list.replaceChildren(errorState({ compact: true, title: 'The ledger could not be read', detail: (e as Error).message, retry: () => load(true) }));
      if (!page) integrity.replaceChildren();
    } finally {
      list.classList.remove('refreshing');
    }
  };
  load(true);
  return () => { alive = false; clearTimeout(debounce); };
}

function integrityCard(p: LedgerPage): HTMLElement {
  const ok = p.ok === true;
  const totalRecs = p.streams.reduce((a, s) => a + s.records, 0);
  return card({
    body: h('div', { class: 'grid side-main' },
      h('div', { class: 'stack gap-2' },
        h('div', { class: ['integrity', ok ? 'good' : 'bad'] }, icon(ok ? 'shield' : 'alert'), h('div', null,
          h('div', { class: 'integrity-title' }, ok ? 'Ledger verified' : 'Ledger check failed'),
          h('div', { class: 'subtle' }, ok ? `${int(totalRecs)} records in ${p.streams.length} streams. Every hash chain is intact.` : 'A record was changed or removed after it was written.'))),
        h('div', { class: 'subtle t-13' }, 'Each record stores the hash of the one before it. Changing or dropping any earlier record breaks the chain, so the history can only be appended to. The check re-runs every time this page loads.')),
      h('table', { class: 'table compact' },
        h('thead', null, h('tr', null, h('th', null, 'Stream'), h('th', { class: 'num' }, 'Records'), h('th', null, 'Latest hash'), h('th', null, 'Chain'))),
        h('tbody', null, p.streams.map((s) => h('tr', null, h('td', { class: 'mono t-13' }, s.name), h('td', { class: 'num' }, int(s.records)),
          h('td', null, s.head ? idChip(s.head, { max: 16, label: 'hash', bare: true }) : null),
          h('td', null, statusIcon(s.ok ? 'checkCircle' : 'xCircle', s.ok ? 'good' : 'bad', s.ok ? 'Intact' : 'Broken'))))))),
  });
}

function recordTable(recs: LedgerRecord[]): HTMLElement {
  const rows = recs.flatMap((r) => {
    const detail = h('tr', { class: 'detail-row', hidden: true }, h('td', { colspan: 5 }, (r.kind === 'gate_verdict' ? correctionsOf((r.rec as any).after_app) : []).map((c) => h('p', { class: 'warn-text t-13', style: 'margin:8px 0' }, `Corrected${c.t ? ` ${dateTime(c.t)}` : ''}: ${c.summary ?? ''}`)), h('pre', { class: 'code' }, JSON.stringify(r.rec, null, 2)),
      h('div', { class: 'row gap-2 t-12 subtle', style: 'margin-top:8px' }, h('span', null, 'Hash ', h('span', { class: 'mono' }, r.sha)), h('span', null, 'Previous ', h('span', { class: 'mono' }, shortSha(r.prev, 16))))));
    const tone = eventTone(r.kind, r.rec as any);
    const tr = h('tr', { class: 'clickable', tabindex: 0, 'aria-expanded': 'false' },
      h('td', { class: 'num nowrap' }, dateTime(r.t)),
      h('td', null, h('span', { class: 'tag mono' }, r.stream)),
      h('td', null, h('div', { class: 'row gap-1' }, h('span', { class: ['activity-dot', `tone-${tone}`] }), h('span', { class: 'cell-title clamp-1' }, `${eventText(r.kind, r.rec as any)}${r.kind === 'gate_verdict' && correctionsOf((r.rec as any).after_app).length ? ' (corrected later)' : ''}`)),
        h('div', { class: 'cell-sub mono' }, r.kind ?? '')),
      h('td', null, idChip(r.sha, { max: 12, bare: true, label: 'hash' })),
      h('td', null, r.ok ? statusIcon('check', 'good', 'Linked') : statusIcon('xCircle', 'bad', 'Broken')));
    const toggle = () => {
      const open = !!detail.hidden;
      detail.hidden = !open;
      tr.classList.toggle('expanded', open);
      tr.setAttribute('aria-expanded', String(open));
    };
    tr.addEventListener('click', (e) => { if (!(e.target as HTMLElement).closest('.idchip')) toggle(); });
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    return [tr, detail];
  });
  return h('div', { class: 'table-wrap' }, h('table', { class: 'table audit-table' },
    h('thead', null, h('tr', null, h('th', { class: 'num' }, 'When'), h('th', null, 'Stream'), h('th', null, 'Record'), h('th', null, 'Hash'), h('th', null, 'Chain'))),
    h('tbody', null, rows)));
}
