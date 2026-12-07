// Arc · Neon — Architectural Command Palette (⌘K / Ctrl+K)
// Fast keyboard-first navigation & live verification actions across every screen.
import { h } from '../dom';
import { navigate } from '../router';

interface CmdItem {
  id: string;
  group: string;
  label: string;
  hint: string;
  shortcut?: string;
  run: () => void | Promise<void>;
}

let overlay: HTMLElement | null = null;
let installed = false;

function toggleTheme(): void {
  const dark = document.documentElement.dataset.theme !== 'dark';
  if (dark) document.documentElement.dataset.theme = 'dark';
  else delete document.documentElement.dataset.theme;
  try { localStorage.setItem('arc.theme', dark ? 'dark' : 'light'); } catch { /* noop */ }
  const btn = document.querySelector<HTMLElement>('[data-act="theme"]');
  if (btn) btn.click(); // keep header icon in sync — wait, avoid double toggle!
}

function safeToggleTheme(): void {
  const btn = document.querySelector<HTMLButtonElement>('[data-act="theme"]');
  if (btn) { btn.click(); return; }
  toggleTheme();
}

const COMMANDS: CmdItem[] = [
  { id: 'home', group: 'Navigate', label: 'Home · Live Benchmarks & Control Workbench', hint: '/home', shortcut: 'G H', run: () => navigate('/home') },
  { id: 'targets', group: 'Navigate', label: 'Compiled Targets · Per-(Model, HW, Regime) Matrix', hint: '/targets', shortcut: 'G T', run: () => navigate('/targets') },
  { id: 'models', group: 'Navigate', label: 'Models · DeepSeek-V4.1 & Qwen4 Benchmark Suites', hint: '/models', shortcut: 'G M', run: () => navigate('/models') },
  { id: 'ds', group: 'Models', label: 'DeepSeek-V4.1-Flash · 4× H200 TP4+EP4 Research', hint: '/models/deepseek-v4.1-flash', run: () => navigate('/models/deepseek-v4.1-flash') },
  { id: 'forge', group: 'Navigate', label: 'Forge · Hardware Speed-of-Light Roofline & Cycles', hint: '/forge', shortcut: 'G F', run: () => navigate('/forge') },
  { id: 'runs', group: 'Navigate', label: 'Runs · Live Autonomous Loops & Gate History', hint: '/runs', shortcut: 'G R', run: () => navigate('/runs') },
  { id: 'deploy', group: 'Navigate', label: 'Deploy · Z3 Cache Governor & PTX Determinism Scanner', hint: '/deployments', shortcut: 'G D', run: () => navigate('/deployments') },
  { id: 'roadmap', group: 'Navigate', label: 'Roadmap · v1.0 Release Checklist & P0/P1/P2 Queue', hint: '/roadmap', run: () => navigate('/roadmap') },
  { id: 'launch', group: 'Actions', label: 'Launch New Model Target', hint: '/launch', run: () => navigate('/launch') },
  { id: 'theme', group: 'Actions', label: 'Toggle Light Stone / Dark Obsidian Theme', hint: 'Theme', run: () => safeToggleTheme() },
  {
    id: 'z3',
    group: 'Actions',
    label: 'Run Tier 0.5 Z3 Formal Verification Suite (12 UNSAT)',
    hint: 'POST /app/formal/verify',
    run: async () => {
      await fetch('/api/app/formal/verify', { method: 'POST' }).catch(() => null);
      navigate('/deployments');
    },
  },
];

export function closeCommandPalette(): void {
  overlay?.remove();
  overlay = null;
}

export function openCommandPalette(): void {
  if (overlay) { closeCommandPalette(); return; }
  let query = '';
  let activeIdx = 0;
  let filtered = COMMANDS.slice();

  const listEl = h('div', { class: 'cmdk-list' });
  const input = h('input', {
    type: 'text',
    class: 'cmdk-input',
    placeholder: 'Jump to target, benchmark, formal gate, or action…',
    'aria-label': 'Command palette search',
  }) as HTMLInputElement;

  const renderList = () => {
    const q = query.trim().toLowerCase();
    filtered = q
      ? COMMANDS.filter((c) => `${c.group} ${c.label} ${c.hint}`.toLowerCase().includes(q))
      : COMMANDS.slice();
    if (activeIdx >= filtered.length) activeIdx = Math.max(0, filtered.length - 1);
    if (!filtered.length) {
      listEl.replaceChildren(h('div', { class: 'cmdk-empty' }, 'No matching screen or action.'));
      return;
    }
    listEl.replaceChildren(...filtered.map((item, idx) =>
      h('button', {
        type: 'button',
        class: `cmdk-row${idx === activeIdx ? ' active' : ''}`,
        onmouseenter: () => { activeIdx = idx; renderList(); },
        onclick: () => { closeCommandPalette(); void item.run(); },
      },
      h('span', { class: 'cmdk-group' }, item.group),
      h('span', { class: 'cmdk-label' }, item.label),
      h('span', { class: 'cmdk-hint' }, item.hint))));
  };

  input.addEventListener('input', () => { query = input.value; activeIdx = 0; renderList(); });
  input.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'Escape') { e.preventDefault(); closeCommandPalette(); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); activeIdx = (activeIdx + 1) % Math.max(1, filtered.length); renderList(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); activeIdx = (activeIdx - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length); renderList(); }
    else if (e.key === 'Enter' && filtered[activeIdx]) { e.preventDefault(); const it = filtered[activeIdx]; closeCommandPalette(); void it.run(); }
  });

  renderList();
  overlay = h('div', {
    class: 'cmdk-backdrop',
    onclick: (e: MouseEvent) => { if (e.target === overlay) closeCommandPalette(); },
  },
  h('div', { class: 'cmdk-dialog', role: 'dialog', 'aria-label': 'Command palette' },
    h('div', { class: 'cmdk-head' },
      input,
      h('kbd', { class: 'cmdk-kbd' }, 'ESC')),
    listEl,
    h('div', { class: 'cmdk-foot' },
      h('span', null, '↑↓ navigate · ↵ open'),
      h('span', null, 'Arc · Neon v1.0'))));

  document.body.append(overlay);
  requestAnimationFrame(() => input.focus());
}

export function installCommandPalette(): void {
  if (installed) return;
  installed = true;
  window.addEventListener('keydown', (e: KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openCommandPalette();
    }
  });
}
