// The operator: name and token for the owner's writes (deployments, steering), asked once per page in a sheet and kept
// in memory only; never stored. Steering (src/steer.ts) asks through the same sheet once a page registers it.
import { h } from './dom';

let operator: { by: string; token: string } | null = null;

export function signIn(): Promise<{ by: string; token: string } | null> {
  if (operator) return Promise.resolve(operator);
  return new Promise((resolve) => {
    const prev = document.activeElement as HTMLElement | null;
    const name = h('input', { class: 'fx-field', type: 'text', autocomplete: 'name', placeholder: 'Your name', 'aria-label': 'Your name' }) as HTMLInputElement;
    const token = h('input', { class: 'fx-field', type: 'password', autocomplete: 'off', placeholder: 'Operator token', 'aria-label': 'Operator token' }) as HTMLInputElement;
    const close = (v: { by: string; token: string } | null) => { back.remove(); document.removeEventListener('keydown', onKey); prev?.focus(); resolve(v); };
    const ok = () => { if (name.value.trim() && token.value.trim()) { operator = { by: name.value.trim(), token: token.value.trim() }; close(operator); } };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') close(null); if (e.key === 'Enter') ok(); };
    const back = h('div', { class: 'fx-sheet-back' }, h('div', { class: 'fx-sheet', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'fx-op-t' },
      h('h2', { id: 'fx-op-t' }, 'Sign in as an operator'),
      h('p', { class: 'fx-small' }, 'Changes are recorded under your name. The token stays on this page and is never stored.'),
      name, token,
      h('div', { class: 'fx-sheet-foot' }, h('button', { class: 'fx-btn is-quiet', type: 'button', onclick: () => close(null) }, 'Cancel'),
        h('button', { class: 'fx-btn', type: 'button', onclick: ok }, 'Continue'))));
    document.body.append(back);
    document.addEventListener('keydown', onKey);
    name.focus();
  });
}

/** Forget the sign-in (a write was refused for the token or the name): the next write asks again. */
export function signOut(): void { operator = null; }
