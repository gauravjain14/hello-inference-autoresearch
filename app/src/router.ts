// History-API router. A page renders into the outlet and may return a cleanup (timers, observers).
export type Params = Record<string, string>;
export type Page = (outlet: HTMLElement, params: Params, query: URLSearchParams) => void | (() => void);

interface Route {
  pattern: RegExp;
  keys: string[];
  page: Page;
  name: string;
}

const routes: Route[] = [];
let outlet: HTMLElement | null = null;
let cleanup: (() => void) | null = null;
let onChange: ((name: string, params: Params) => void) | null = null;

export function route(path: string, name: string, page: Page): void {
  const keys: string[] = [];
  const re = path.replace(/:[a-zA-Z]+/g, (m) => {
    keys.push(m.slice(1));
    return '([^/]+)';
  });
  routes.push({ pattern: new RegExp(`^${re}/?$`), keys, page, name });
}

export function start(el: HTMLElement, changed: (name: string, params: Params) => void): void {
  outlet = el;
  onChange = changed;
  window.addEventListener('popstate', () => render());
  render();
}

export function navigate(href: string, replace = false): void {
  const url = new URL(href, location.href);
  if (url.origin !== location.origin) {
    location.href = href;
    return;
  }
  const same = url.pathname === location.pathname && url.search === location.search;
  if (replace) history.replaceState(null, '', url.pathname + url.search + url.hash);
  else if (!same) history.pushState(null, '', url.pathname + url.search + url.hash);
  render(!same);
}

/** Change the query string without re-rendering (filters, toggles). */
export function setQuery(q: URLSearchParams): void {
  const s = q.toString();
  history.replaceState(null, '', location.pathname + (s ? `?${s}` : ''));
}

function render(scrollTop = true): void {
  if (!outlet) return;
  cleanup?.();
  cleanup = null;
  const path = location.pathname === '/' ? '/home' : location.pathname;   // the landing page: your workspace
  if (location.pathname === '/') history.replaceState(null, '', '/home');
  for (const r of routes) {
    const m = path.match(r.pattern);
    if (!m) continue;
    const params: Params = {};
    r.keys.forEach((k, i) => (params[k] = decodeURIComponent(m[i + 1])));
    onChange?.(r.name, params);
    outlet.replaceChildren();
    const c = r.page(outlet, params, new URLSearchParams(location.search));
    cleanup = typeof c === 'function' ? c : null;
    if (scrollTop) window.scrollTo(0, 0);
    return;
  }
  onChange?.('notfound', {});
  const nf = routes.find((r) => r.name === 'notfound');
  outlet.replaceChildren();
  nf?.page(outlet, {}, new URLSearchParams());
}
