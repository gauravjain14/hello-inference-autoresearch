// Tiny DOM helpers. Text always goes in through text nodes, never innerHTML, so run data can't inject markup.
// The only innerHTML use is for the app's own static SVG icons (icons.ts).

export type Child = Node | string | number | null | undefined | false | Child[];
type Handler = (ev: any) => void;
export interface Attrs {
  class?: string | (string | false | null | undefined)[];
  style?: string | Partial<Record<string, string | number>>;
  dataset?: Record<string, string>;
  [key: string]: unknown;
}

const SVGNS = 'http://www.w3.org/2000/svg';

function applyAttrs(el: Element, attrs: Attrs | null | undefined): void {
  if (!attrs) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') {
      const c = Array.isArray(v) ? v.filter(Boolean).join(' ') : String(v);
      if (c) el.setAttribute('class', c);
    } else if (k === 'style') {
      if (typeof v === 'string') el.setAttribute('style', v);
      else for (const [sk, sv] of Object.entries(v as Record<string, string | number>)) {
        if (sv === undefined || sv === null) continue;
        if (sk.startsWith('--')) (el as HTMLElement).style.setProperty(sk, String(sv));
        else ((el as HTMLElement).style as any)[sk] = typeof sv === 'number' && !/opacity|zIndex|flex/i.test(sk) ? `${sv}px` : String(sv);
      }
    } else if (k === 'dataset') {
      for (const [dk, dv] of Object.entries(v as Record<string, string>)) (el as HTMLElement).dataset[dk] = dv;
    } else if (k.startsWith('on') && typeof v === 'function') {
      el.addEventListener(k.slice(2).toLowerCase(), v as Handler);
    } else if (typeof v === 'string' && v.includes('var(') && el.namespaceURI === SVGNS) {
      (el as SVGElement).style.setProperty(k, v);  // SVG presentation attributes don't resolve CSS custom properties
    } else if (v === true) {
      el.setAttribute(k, '');
    } else {
      el.setAttribute(k, String(v));
    }
  }
}

function append(el: Node, children: Child[]): void {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else if (c instanceof Node) el.appendChild(c);
    else el.appendChild(document.createTextNode(String(c)));
  }
}

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs?: Attrs | null, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  applyAttrs(el, attrs);
  append(el, children);
  return el;
}

export function s<K extends keyof SVGElementTagNameMap>(tag: K, attrs?: Attrs | null, ...children: Child[]): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVGNS, tag);
  applyAttrs(el, attrs);
  append(el, children);
  return el;
}

export function clear(el: Element): void {
  while (el.firstChild) el.removeChild(el.firstChild);
}

export function mount(el: Element, ...children: Child[]): void {
  clear(el);
  append(el, children);
}

export function frag(...children: Child[]): DocumentFragment {
  const f = document.createDocumentFragment();
  append(f, children);
  return f;
}
