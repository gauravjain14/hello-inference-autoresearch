// Shared components. Every screen builds from these, so buttons, badges, tables and states look the same everywhere.
import { h, type Child } from './dom';
import { icon } from './icons';
import { shortId } from './format';
import type { Tone } from './model';
import { navigate } from './router';

// ---- buttons -------------------------------------------------------------------------------------------------------
interface BtnOpts {
  label?: Child;
  icon?: string;
  iconRight?: string;
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
  href?: string;
  onClick?: (ev: MouseEvent) => void;
  disabled?: boolean;
  title?: string;
  ariaLabel?: string;
  type?: 'button' | 'submit';
  external?: boolean;
  download?: string;
  attrs?: Record<string, unknown>;
}

export function button(o: BtnOpts): HTMLElement {
  const cls = ['btn', `btn-${o.variant ?? 'secondary'}`, o.size === 'sm' ? 'btn-sm' : o.size === 'lg' ? 'btn-lg' : '', !o.label ? 'btn-icon' : ''];
  const kids = [o.icon ? icon(o.icon) : null, o.label ?? null, o.iconRight ? icon(o.iconRight) : null];
  if (o.href) {
    const a = h('a', { class: cls, href: o.href, 'aria-label': o.ariaLabel, 'aria-disabled': o.disabled ? 'true' : undefined,
      target: o.external ? '_blank' : undefined, rel: o.external ? 'noopener' : undefined, download: o.download, ...(o.attrs ?? {}) }, ...kids);
    if (!o.external && !o.download) a.addEventListener('click', (ev) => {
      if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button !== 0) return;
      ev.preventDefault();
      navigate(o.href!);
    });
    if (o.title) tip(a, o.title);
    return a;
  }
  const b = h('button', { class: cls, type: o.type ?? 'button', disabled: o.disabled, 'aria-label': o.ariaLabel, onclick: o.onClick, ...(o.attrs ?? {}) }, ...kids);
  if (o.title) tip(b, o.title);
  return b;
}

/** An in-app link that routes without a page load. */
export function link(href: string, ...children: Child[]): HTMLAnchorElement {
  const a = h('a', { href }, ...children);
  a.addEventListener('click', (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button !== 0) return;
    ev.preventDefault();
    navigate(href);
  });
  return a;
}

// ---- badges and tags ---------------------------------------------------------------------------------------------------
export function badge(text: Child, tone: Tone = 'neutral', o: { icon?: string; dot?: boolean; pulse?: boolean; outline?: boolean; title?: string } = {}): HTMLElement {
  const el = h('span', { class: ['badge', `tone-${tone}`, o.pulse ? 'pulse' : '', o.outline ? 'tone-outline' : ''] },
    o.icon ? icon(o.icon) : o.dot ? h('span', { class: 'badge-dot' }) : null, text);
  if (o.title) tip(el, o.title);
  return el;
}

export function tag(text: string, cls = '', title?: string): HTMLElement {
  const el = h('span', { class: ['tag', cls] }, text);
  if (title) tip(el, title);
  return el;
}

export function simTag(): HTMLElement {
  return tag('Simulated', 'tag-sim', 'Dry run: this number comes from a simulation. Nothing ran on a GPU.');
}

export function statusIcon(name: string, tone: Tone | 'neutral', text: Child): HTMLElement {
  return h('span', { class: ['si', tone === 'neutral' ? 'neutral' : tone] }, icon(name), text);
}

// ---- cards ------------------------------------------------------------------------------------------------------------
export function card(o: { title?: Child; sub?: Child; actions?: Child; body?: Child; foot?: Child; cls?: string; bodyCls?: string; flushHead?: boolean; id?: string }): HTMLElement {
  return h('section', { class: ['card', o.cls], id: o.id },
    o.title || o.actions ? h('div', { class: ['card-head', o.flushHead ? 'flush' : ''] },
      h('div', { class: 'stack gap-half', style: 'gap:2px' }, o.title ? h('h2', { class: 'card-title' }, o.title) : null, o.sub ? h('div', { class: 'card-sub' }, o.sub) : null),
      o.actions ? h('div', { class: 'row' }, o.actions) : null) : null,
    o.body !== undefined ? h('div', { class: ['card-body', o.bodyCls] }, o.body) : null,
    o.foot ? h('div', { class: 'card-foot' }, o.foot) : null);
}

export function stat(o: { label: Child; value: Child; unit?: string; sub?: Child; title?: string }): HTMLElement {
  const el = h('div', { class: 'stat' },
    h('div', { class: 'stat-label' }, o.label),
    h('div', { class: 'stat-value' }, o.value, o.unit ? h('span', { class: 'unit' }, o.unit) : null),
    o.sub ? h('div', { class: 'stat-sub' }, o.sub) : null);
  if (o.title) tip(el, o.title);
  return el;
}

export function meter(frac: number, tone: Tone | 'sim' = 'accent', label?: string, thin = false): HTMLElement {
  const f = Math.max(0, Math.min(1, frac));
  return h('div', { class: ['meter', `tone-${tone}`, thin ? 'thin' : ''], role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100,
    'aria-valuenow': Math.round(f * 100), 'aria-label': label },
  h('div', { class: 'meter-fill', style: { width: `${(f * 100).toFixed(1)}%`, minWidth: f > 0 ? '4px' : '0' } }));
}

// ---- ids ----------------------------------------------------------------------------------------------------------------
export function idChip(id: string, o: { max?: number; bare?: boolean; label?: string } = {}): HTMLElement {
  const el = h('button', { class: ['idchip', o.bare ? 'bare' : ''], type: 'button', 'aria-label': `Copy ${o.label ?? 'id'} ${id}` },
    shortId(id, o.max ?? 28), o.bare ? null : icon('copy'));
  tip(el, () => h('div', null, h('div', { class: 'mono' }, id), h('div', { style: 'color:var(--pop-key);margin-top:4px' }, 'Click to copy')));
  el.addEventListener('click', (ev) => {
    ev.stopPropagation();
    copyText(id, `Copied ${o.label ?? 'id'}`);
  });
  return el;
}

export async function copyText(text: string, msg = 'Copied'): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    toast(msg, 'check');
  } catch {
    const ta = h('textarea', { style: 'position:fixed;opacity:0' }, text);
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
      toast(msg, 'check');
    } catch {
      toast('Copy is not available here', 'alertCircle');
    }
    ta.remove();
  }
}

// ---- tooltip ---------------------------------------------------------------------------------------------------------
type TipContent = string | (() => Node);
const tips = new WeakMap<Element, TipContent>();
let tipEl: HTMLDivElement | null = null;
let tipOwner: Element | null = null;

function tipNode(): HTMLDivElement {
  if (!tipEl) {
    tipEl = h('div', { class: 'tooltip', role: 'tooltip', id: 'app-tooltip' });
    document.body.appendChild(tipEl);
  }
  return tipEl;
}

export function tip(el: Element, content: TipContent): void {
  tips.set(el, content);
  el.addEventListener('pointerenter', () => showTipFor(el));
  el.addEventListener('pointerleave', hideTip);
  el.addEventListener('focus', () => showTipFor(el));
  el.addEventListener('blur', hideTip);
  if (!el.hasAttribute('tabindex') && !/^(A|BUTTON|INPUT|SELECT|TEXTAREA)$/.test(el.tagName)) el.setAttribute('tabindex', '0');
  el.setAttribute('aria-describedby', 'app-tooltip');
}

function fill(node: HTMLDivElement, c: TipContent | Node): void {
  node.replaceChildren(typeof c === 'string' ? document.createTextNode(c) : c instanceof Node ? c : c());
}

function showTipFor(el: Element): void {
  const c = tips.get(el);
  if (!c) return;
  tipOwner = el;
  const t = tipNode();
  fill(t, c);
  const r = el.getBoundingClientRect();
  place(t, r.left + r.width / 2, r.top, r.bottom, true);
}

/** Charts place the tooltip at a data point. */
export function showTipAt(x: number, y: number, content: Node): void {
  tipOwner = null;
  const t = tipNode();
  fill(t, content);
  place(t, x, y - 8, y + 8, true);
}

function place(t: HTMLDivElement, cx: number, top: number, bottom: number, above: boolean): void {
  t.style.left = '0px';
  t.style.top = '0px';
  t.classList.add('show');
  const w = t.offsetWidth;
  const hgt = t.offsetHeight;
  let x = cx - w / 2;
  x = Math.max(8, Math.min(window.innerWidth - w - 8, x));
  let y = above ? top - hgt - 8 : bottom + 8;
  if (y < 8) y = bottom + 8;
  if (y + hgt > window.innerHeight - 8) y = Math.max(8, top - hgt - 8);
  t.style.left = `${Math.round(x)}px`;
  t.style.top = `${Math.round(y)}px`;
}

export function hideTip(): void {
  tipOwner = null;
  tipEl?.classList.remove('show');
}

window.addEventListener('scroll', () => { if (tipOwner || tipEl?.classList.contains('show')) hideTip(); }, { passive: true, capture: true });

// ---- states ----------------------------------------------------------------------------------------------------------
export function emptyState(o: { icon?: string; title: string; body?: Child; actions?: Child; compact?: boolean }): HTMLElement {
  return h('div', { class: ['state', o.compact ? 'compact' : ''] },
    h('div', { class: 'state-icon' }, icon(o.icon ?? 'box')),
    h('div', { class: 'state-title' }, o.title),
    o.body ? h('div', { class: 'state-body' }, o.body) : null,
    o.actions ? h('div', { class: 'state-actions' }, o.actions) : null);
}

export function errorState(o: { title?: string; body?: Child; detail?: string; retry?: () => void; compact?: boolean }): HTMLElement {
  return h('div', { class: ['state', 'tone-bad', o.compact ? 'compact' : ''], role: 'alert' },
    h('div', { class: 'state-icon' }, icon('alert')),
    h('div', { class: 'state-title' }, o.title ?? 'Something went wrong'),
    h('div', { class: 'state-body' }, o.body ?? 'The data could not be loaded.'),
    o.detail ? h('div', { class: 'state-detail' }, o.detail) : null,
    o.retry ? h('div', { class: 'state-actions' }, button({ label: 'Try again', icon: 'rotate', onClick: o.retry })) : null);
}

export function skel(w: string | number, hgt: number, extra: Record<string, string | number> = {}): HTMLElement {
  return h('div', { class: 'skeleton', style: { width: typeof w === 'number' ? `${w}px` : w, height: `${hgt}px`, ...extra }, 'aria-hidden': 'true' });
}

export function loadingBlock(label = 'Loading'): HTMLElement {
  return h('div', { class: 'row', role: 'status', 'aria-live': 'polite', style: 'padding:24px;color:var(--text-3)' }, h('div', { class: 'spinner' }), label);
}

export function banner(tone: Tone, iconName: string, ...children: Child[]): HTMLElement {
  return h('div', { class: ['banner', `tone-${tone}`], role: tone === 'bad' ? 'alert' : undefined }, icon(iconName), h('div', { class: 'grow' }, ...children));
}

// ---- tabs, segmented, switch, field ------------------------------------------------------------------------------------
export function tabs(items: { id: string; label: string; href: string; count?: number | null }[], active: string): HTMLElement {
  return h('nav', { class: 'tabs', role: 'tablist', 'aria-label': 'Run sections' },
    items.map((t) => {
      const a = link(t.href, t.label, t.count !== undefined && t.count !== null ? h('span', { class: 'tab-count' }, String(t.count)) : null);
      a.setAttribute('role', 'tab');
      a.setAttribute('aria-selected', String(t.id === active));
      a.dataset.tab = t.id;
      return a;
    }));
}

export function segmented<T extends string>(options: { value: T; label: string; disabled?: boolean; title?: string }[], value: T, onChange: (v: T) => void, label: string): HTMLElement {
  const el = h('div', { class: 'seg', role: 'group', 'aria-label': label });
  const render = (v: T) => {
    el.replaceChildren(...options.map((o) => {
      const b = h('button', { type: 'button', 'aria-pressed': String(o.value === v), disabled: o.disabled,
        onclick: () => { if (o.value !== v) { render(o.value); onChange(o.value); } } }, o.label);
      if (o.title) tip(b, o.title);
      return b;
    }));
  };
  render(value);
  return el;
}

export function switchInput(checked: boolean, onChange: (v: boolean) => void, label: Child, id?: string): HTMLElement {
  const input = h('input', { type: 'checkbox', id, checked: checked || undefined, onchange: (e: Event) => onChange((e.target as HTMLInputElement).checked) });
  return h('label', { class: 'switch' }, input, h('span', { class: 'switch-track' }), h('span', null, label));
}

export function field(o: { label: Child; control: Child; hint?: Child; error?: string | null; id?: string }): HTMLElement {
  return h('div', { class: 'field' },
    h('label', { class: 'field-label', for: o.id }, o.label),
    o.control,
    o.error ? h('div', { class: 'field-error', role: 'alert' }, icon('alertCircle'), o.error) : o.hint ? h('div', { class: 'field-hint' }, o.hint) : null);
}

export function disclosure(summary: Child, body: Child, open = false): HTMLDetailsElement {
  const d = h('details', { class: 'disclosure', open: open || undefined },
    h('summary', null, icon('chevronRight', 'chev'), summary),
    h('div', { class: 'disclosure-body' }, body));
  return d;
}

// ---- toast and dialog -------------------------------------------------------------------------------------------------
let toastTimer = 0;
export function toast(msg: string, iconName = 'check'): void {
  let t = document.querySelector<HTMLDivElement>('.toast');
  if (!t) {
    t = h('div', { class: 'toast', role: 'status', 'aria-live': 'polite' });
    document.body.appendChild(t);
  }
  t.replaceChildren(icon(iconName), msg);
  requestAnimationFrame(() => t!.classList.add('show'));
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t!.classList.remove('show'), 2200);
}

export function confirmDialog(o: { title: string; body: Child; confirm: string; danger?: boolean }): Promise<boolean> {
  return new Promise((resolve) => {
    const prev = document.activeElement as HTMLElement | null;
    const close = (v: boolean) => {
      back.remove();
      document.removeEventListener('keydown', onKey);
      prev?.focus();
      resolve(v);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') close(false); };
    const ok = button({ label: o.confirm, variant: o.danger ? 'danger' : 'primary', onClick: () => close(true) });
    const cancel = button({ label: 'Cancel', variant: 'ghost', onClick: () => close(false) });
    const back = h('div', { class: 'dialog-backdrop', onclick: (e: MouseEvent) => { if (e.target === back) close(false); } },
      h('div', { class: 'dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'dlg-title' },
        h('div', { class: 'dialog-body' }, h('h2', { class: 'dialog-title', id: 'dlg-title' }, o.title), h('div', { class: 'muted' }, o.body)),
        h('div', { class: 'dialog-foot' }, cancel, ok)));
    document.body.appendChild(back);
    document.addEventListener('keydown', onKey);
    cancel.focus();
  });
}

export function download(name: string, text: string, type = 'text/plain'): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h('a', { href: url, download: name, style: 'display:none' });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
