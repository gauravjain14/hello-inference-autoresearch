// What the launcher says about the size of a run's accuracy check (docs/evals.md). Numbers come from its fields; its
// own words (`text`) are never searched.
import { h } from './dom';
import { int, isNum, num, usd } from './format';

export interface EvalSize {
  eval: string; n: number; tol: number; alpha: number; wrong_fail: number; min_rows: number | null; too_small: boolean; accepted: boolean;
  asked?: number | null; asked_wrong_fail?: number | null; measured?: number | null;
  cost?: { minutes: number; usd: number; per: string } | null;
}
export const gsm8kSize = (evals: unknown): EvalSize | null => {
  const e = Array.isArray(evals) ? evals.find((x) => x && x.eval === 'gsm8k') : null;
  return e && isNum(e.n) && isNum(e.wrong_fail) ? e as EvalSize : null;
};
const pct = (x: number) => `${num(x * 100)}%`;

export function accuracyWords(e: EvalSize): HTMLElement {
  const asked = isNum(e.asked) ? e.asked : null;
  const lines: string[] = [];
  if (isNum(e.measured)) lines.push(`${int(e.measured)} questions. The reference already answered them, so the size is fixed.`);
  else if (asked !== null && asked < e.n) lines.push(`${int(e.n)} questions: raised from your ${int(asked)}, which is too small.`);
  else lines.push(`${int(e.n)} questions${e.accepted ? ', the smaller size you accepted' : ''}.`);
  const risk = `A harmless change would wrongly fail up to ${pct(e.wrong_fail)} of the time. The plan\u2019s limit is ${pct(e.alpha)}.`;
  const need = e.too_small && isNum(e.min_rows) ? ` Meeting it would take about ${int(e.min_rows)} questions.` : '';
  return h('div', { class: 'accuracy-words' },
    h('div', null, lines.join(' ')),
    h('div', { class: e.too_small ? 'warn-text' : 'subtle' }, risk + need),
    asked !== null && asked < e.n && isNum(e.asked_wrong_fail) ? h('div', { class: 'subtle' }, `At ${int(asked)} questions: up to ${pct(e.asked_wrong_fail)}.`) : null,
    e.cost ? h('div', { class: 'subtle' }, `About ${num(e.cost.minutes)} min and ${usd(e.cost.usd)} per ${e.cost.per}.`) : null);
}
