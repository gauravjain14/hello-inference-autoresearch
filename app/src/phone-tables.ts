// On a phone, the older pages' tables read as one block per row, each value under its column's name (the same standard
// as the /next pages, the lead, Dec 3): every cell of a table with a header row gets its column's name as data-label,
// and the phone CSS (styles/next.css) lays the rows out as blocks. Run once per change of the page.
const ROUTES = new Set(['run', 'report', 'results', 'new', 'models']);

function label(table: HTMLTableElement): void {
  const head = table.tHead?.rows[0];
  if (!head) return;
  const names = [...head.cells].map((c) => (c.textContent ?? '').trim());
  for (const body of table.tBodies) {
    for (const row of body.rows) {
      let col = 0;
      for (const cell of row.cells) {
        const name = names[col] ?? '';
        if (name && cell.dataset.label !== name) cell.dataset.label = name;
        col += cell.colSpan || 1;
      }
    }
  }
  table.classList.add('phone-blocks');
}

/** Watch the page: label every table as it is drawn, on the older pages only. */
export function phoneTables(root: HTMLElement): void {
  let queued = false;
  const run = () => {
    queued = false;
    if (!ROUTES.has(document.body.dataset.route ?? '')) return;
    root.querySelectorAll<HTMLTableElement>('table.table').forEach(label);
  };
  new MutationObserver(() => { if (!queued) { queued = true; requestAnimationFrame(run); } }).observe(root, { childList: true, subtree: true });
}
