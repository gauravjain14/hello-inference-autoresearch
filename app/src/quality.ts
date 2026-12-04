// Benchmark scores against vLLM, as arc/quality_app.py counts them from the graded answers.
import { h } from './dom';
import { dateTime, int, num } from './format';
import { badge, card, disclosure } from './ui';

export interface Side { tag: string; engine: string; right: number; n: number; of: number; cut_off: number | null; limit: number | null; measured_at: string | null; file: string | null }
export interface Score {
  bench: string; name: string; engine_commit: string | null; ours: Side | null; ref: Side | null; result: 'pass' | 'fail' | 'score_only' | 'not_finished' | 'stopped' | 'no_verdict';
  diff: number | null; noise: number | null; close: boolean; second_of: string | null; env: Record<string, string> | null; mark?: { mark: string; by: string; why: string } | null; unfinished?: number | null;
  /** The result under an earlier line of the owner's rule, where it differs (kept as history). */
  results_before?: { points: number; from: string; until: string; result: 'pass' | 'fail' }[];
  /** Judged by paired question orders: the verdict, its orders, mean and bounds, and the sessions it pairs. */
  order_gate?: OrderGate & { sessions?: { ours: { tag: string }[]; ref: { tag: string }[] } } | null;
  /** The one-run comparison of an order-judged benchmark, kept as history. */
  one_run?: { points: number | null; result: string | null; ours: string; reference: string } | null;
}
export interface Quality { rows: Score[]; notes: Record<string, { text: string; source: string | null }>; limit_points: number; close_points: number }

export const qualityOf = (run: { extras?: unknown }): Quality | null => {
  const q = (run.extras as any)?.quality;
  return q && Array.isArray(q.rows) && q.rows.length ? q as Quality : null;
};
/** Made here, so not a standard benchmark: the long-prompt tests. */
const own = (r: Score): boolean => /^(long|trace)/.test(r.bench);
const signed = (x: number) => `${x > 0 ? '+' : ''}${num(Math.round(x * 100) / 100)}`;
const word = (r: Score): HTMLElement => (r.result === 'pass' ? badge('Pass', 'good', { icon: 'checkCircle' }) : r.result === 'fail' ? badge('Fail', 'bad', { icon: 'xCircle' })
  : r.result === 'stopped' ? badge('Stopped early', 'warn') : r.result === 'score_only' ? badge('Score only', 'neutral')
  : r.result === 'no_verdict' ? badge('No verdict yet', 'warn', { title: 'judged by paired question orders: fewer than the minimum orders on each side' }) : badge('Not finished', 'warn'));
const of = (s: Side | null) => (s ? h('div', null, h('span', { class: 'num strong' }, int(s.right)), h('span', { class: 'subtle' }, ` of ${int(s.n)}`), s.n !== s.of ? h('div', { class: 'cell-sub warn-text' }, `only ${int(s.n)} of ${int(s.of)} questions`) : null) : h('span', { class: 'faint' }, 'none'));
const env = (e: Record<string, string> | null) => (e && Object.keys(e).length ? Object.entries(e).map(([k, v]) => `${k}=${v}`).join(', ') : null);

/** The results of one engine, in words: "GSM8K 1,271 against 1,270, pass". */
export const engineWords = (q: Quality, commit: string): string[] => q.rows.filter((r) => !own(r) && r.engine_commit?.startsWith(commit) && r.ours && r.ref && (r.result === 'pass' || r.result === 'fail'))
  .map((r) => `${r.name}${r.ours!.limit ? ` (limit ${int(r.ours!.limit)}${r.second_of ? ', second test' : ''})` : ''} ${int(r.ours!.right)} against ${int(r.ref!.right)} of ${int(r.ours!.n)}, ${r.result}`);

export function qualityCard(q: Quality, released: string | null): HTMLElement {
  const rows = q.rows.map((r) => h('tr', { class: r.result === 'fail' ? 'row-fail' : '' },
    h('td', null, h('div', { class: 'medium' }, r.name),
      r.ours?.limit ?? r.ref?.limit ? h('div', { class: 'cell-sub' }, `Answers up to ${int((r.ours?.limit ?? r.ref?.limit)!)} tokens`) : null,
      own(r) ? h('div', { class: 'cell-sub warn-text' }, 'Our own test, not a standard benchmark') : null,
      r.second_of ? h('div', { class: 'cell-sub warn-text' }, 'Second test: the answer limit was changed after the first result') : null),
    h('td', null, r.engine_commit ? h('div', { class: 'medium mono t-13' }, r.engine_commit) : h('span', { class: 'faint' }, 'not run on ours'),
      r.engine_commit && released ? h('div', { class: 'cell-sub' }, r.engine_commit.startsWith(released) ? 'released' : 'not released') : null,
      env(r.env) ? h('div', { class: 'cell-sub' }, env(r.env)) : null),
    h('td', { class: 'num' }, of(r.ours), r.order_gate ? h('div', { class: 'cell-sub' }, `newest of ${r.order_gate.sessions?.ours.length ?? 0} paired orders`) : null),
    h('td', { class: 'num' }, of(r.ref), r.order_gate ? h('div', { class: 'cell-sub' }, `newest of ${r.order_gate.sessions?.ref.length ?? 0} paired orders`) : null),
    h('td', { class: 'num' }, r.order_gate ? (r.order_gate.mean_points != null ? `mean ${signed(r.order_gate.mean_points)} points` : '')
      : r.diff === null ? '' : `${signed(r.diff)} points`, r.noise !== null ? h('div', { class: 'cell-sub' }, `luck alone: up to ${num(Math.round(r.noise * 100) / 100)}`) : null),
    h('td', null, word(r),
      r.order_gate ? h('div', { class: 'cell-sub' }, r.order_gate.mean_points != null
        ? `paired orders: ${r.order_gate.n} orders, 90% bounds ${signed(r.order_gate.lower90 ?? 0)} to ${signed(r.order_gate.upper90 ?? 0)}${r.order_gate.settled ? '' : ', not settled'}`
        : `paired orders: ${r.order_gate.n} of ${r.order_gate.min_orders ?? 4} orders`) : null,
      r.order_gate ? h('div', { class: 'cell-sub', title: (r.order_gate.sessions?.ours ?? []).map((x) => x.tag).join(', ') }, `sessions: ${(r.order_gate.sessions?.ours ?? []).map((x) => x.tag).join(', ')}`) : null,
      r.one_run && r.one_run.points != null ? h('div', { class: 'cell-sub' }, `history, one run: ${signed(r.one_run.points)} points (${r.one_run.result ?? 'not judged'})`) : null, r.close ? h('div', { class: 'cell-sub' }, 'close call') : null, r.result === 'score_only' ? h('div', { class: 'cell-sub' }, 'vLLM has no score') : null,
      r.result === 'stopped' ? h('div', { class: 'cell-sub' }, `Doesn\u2019t count: ${int(r.ours!.right)} right, ${int(r.unfinished ?? 0)} unfinished`) : null,
      ...(r.results_before ?? []).map((b) => h('div', { class: 'cell-sub' }, `${b.result === 'pass' ? 'Passed' : 'Failed'} under the ${b.points === 0.5 ? 'half-point' : `${num(b.points)}-point`} rule (until ${b.until.slice(0, 16).replace('T', ' ')})`)),
      r.mark ? h('div', { class: 'cell-sub', title: r.mark.why }, `${r.mark.mark.charAt(0).toUpperCase()}${r.mark.mark.slice(1)}: ${r.mark.why}. Marked by ${r.mark.by}.`) : null)));
  const count = (f: (r: Score) => boolean) => { const l = q.rows.filter(f), k = (x: Score['result']) => l.filter((r) => r.result === x).length; const marked = l.filter((r) => r.result === 'fail' && r.mark).length;
    return `${k('fail')} failed${marked ? ` (${marked} of them diagnostic)` : ''}, ${k('pass')} passed${k('stopped') ? `, ${k('stopped')} stopped early and not counted` : ''}`; };
  return card({ title: 'Benchmark scores against vLLM',
    sub: `The rule: a score passes if it is at most ${q.limit_points === 0.5 ? 'half a point' : `${num(q.limit_points)} point${q.limit_points === 1 ? '' : 's'}`} below vLLM\u2019s on the same questions. A higher score always passes. One point is 1 question in 100. HumanEval at 32k and the 68 long prompts are judged by paired question orders (Quality by setting and serving config); their one-run results here are history.`,
    bodyCls: 'flush', body: h('div', { class: 'quality' }, h('div', { class: 'table-wrap' }, h('table', { class: 'table compact quality-table' },
      h('thead', null, h('tr', null, h('th', null, 'Benchmark'), h('th', null, 'Our engine'), h('th', { class: 'num' }, 'Ours, right'), h('th', { class: 'num' }, 'vLLM, right'), h('th', { class: 'num' }, 'Difference'), h('th', null, 'Result'))),
      h('tbody', null, rows))),
      h('div', { class: 'quality-foot' }, h('div', null, `Standard benchmarks: ${count((r) => !own(r))}.`), q.rows.some(own) ? h('div', null, `Our own long-prompt tests: ${count(own)}.`) : null, h('div', { class: 'subtle' }, `The results are worked out from the counts and the rule. A close call is within ${num(q.close_points)} points of the line.`),
        Object.entries(q.notes).map(([k, n]) => disclosure(k === 'rule' ? 'The pass rule changed after the first score' : k === 'humaneval' ? 'HumanEval: the answer limit changed after a first result' : 'Long prompts: the answer limit changed after a first result',
          h('div', { class: 'stack gap-half' }, h('div', { class: 'note-text' }, n.text.replace(/\*\*/g, '').replace(/^#+ /, '')), n.source ? h('div', { class: 'subtle t-13' }, `From ${n.source}`) : null), k !== 'rule')))) });
}
export const measured = (s: Side | null): string => (s?.measured_at ? dateTime(Date.parse(s.measured_at.replace(' ', 'T')) / 1000) : '');

/** Each setting's quality against vLLM on the same questions, one block per setting and serving config (the data service's
 *  quality_by_setting: graded sessions joined to the settings registry). A verdict of one config is never shown as another's. */
export interface SettingGroup { title: string; value: string; note: string; setting: string | null; config: string[];
  registry_gate: { gate: string; source: { file?: string } } | null;
  sessions: { bench: string; in_gate?: boolean; about?: string | null; points: number | null; result: string | null;
    ours: { right: number; n: number; tag: string; file: string; commit?: string | null }; reference: { right: number; n: number; tag: string } | null;
    order_gate?: OrderGate | null; single_run?: { points: number | null; result: string | null; ours: string; reference: string; results_before?: Before[] } | null;
    results_before?: Before[] }[] }
/** A result under an earlier line of the owner's rule, where it differs from today's (quality_app.RULES). */
export interface Before { points: number; from: string; until: string | null; result: string }
const beforeText = (b: Before[] | undefined) => (b ?? []).map((x) => `under the earlier line (${x.points} point${x.points === 1 ? '' : 's'}, ${x.from} to ${String(x.until).replace('T', ' ').replace(/-0800$/, '')}): ${x.result}`).join('; ');
/** The paired-orders verdict of a benchmark judged by question orders (infra/bench/order_gate.py). */
export interface OrderGate { verdict: string; settled: boolean; why: string; n: number; min_orders?: number; mean_points?: number | null;
  lower90?: number | null; upper90?: number | null; loss_points?: number | null; pairs: { order: number; ours: number; ref: number; d_points: number }[] }
const QN: Record<string, string> = { gsm8k: 'GSM8K', gsm8k_http: 'GSM8K over our HTTP server', math500: 'MATH-500', humaneval32k: 'HumanEval at 32k', trace32k: '68 long prompts',
  humaneval: 'HumanEval', long: 'Long prompts', mmlu_pro: 'MMLU-Pro' };
const sign = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}`;
/** A paired-orders verdict: pass or loss (or no verdict under the minimum orders), its orders, mean and 90% bounds; the
 *  one-run comparison beside it as history (the rule before paired orders). */
function orderVerdict(g: OrderGate, one: { points: number | null; result: string | null; results_before?: Before[] } | null): HTMLElement {
  const head = g.verdict === 'no verdict' ? `no verdict: ${g.n} of ${g.min_orders ?? 4} orders` : `${g.verdict === 'loss' ? 'fail (loss)' : g.verdict}${g.settled ? '' : ', not settled'}`;
  return h('div', { class: 'q-order' }, h('div', null, head),
    h('div', { class: 'cell-sub' }, `paired orders${g.mean_points != null ? `, ${g.n} orders, 90% bounds ${sign(g.lower90 ?? 0)} to ${sign(g.upper90 ?? 0)}` : ''}`),
    one && one.points !== null ? h('div', { class: 'cell-sub' }, `history, one run: ${sign(one.points)} (${one.result ?? 'not judged'}${one.results_before?.length ? `; ${beforeText(one.results_before)}` : ''})`) : null);
}
export function settingsQualityCard(groups: SettingGroup[], release: string | null): HTMLElement {
  const order = [...groups].sort((a, b) => Number(b.setting === release && b.config.some((c) => /own serving config/.test(c))) - Number(a.setting === release && a.config.some((c) => /own serving config/.test(c))));
  return card({ title: 'Quality by setting and serving config',
    sub: 'Each setting against vLLM on the same questions, from the graded sessions. A gate holds only for the config it ran, so each block names its config.',
    bodyCls: 'flush', body: h('div', { class: 'quality-settings' }, order.map((g) => h('section', { class: 'q-setting', dataset: { setting: g.setting ?? '' } },
      h('div', { class: 'q-setting-head' }, h('span', { class: 'medium' }, g.title.replace(/^Quality, /, '')), ' ', badge(g.value, /^(\d+) of \1 pass$/.test(g.value) ? 'good' : 'warn'),
        g.registry_gate ? h('span', { class: 'subtle t-13' }, ` History: the registry's gate, decided under the rule of its day: ${g.registry_gate.gate} (${g.registry_gate.source.file ?? 'the settings registry'}).`) : null),
      h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
        h('thead', null, h('tr', null, h('th', null, 'Benchmark'), h('th', { class: 'num' }, 'Ours, right'), h('th', { class: 'num' }, 'vLLM, right'), h('th', { class: 'num' }, 'Points'), h('th', null, 'Verdict'), h('th', null, 'Session'))),
        h('tbody', null, g.sessions.map((x) => h('tr', { class: x.result === 'fail' && x.in_gate !== false ? 'row-fail' : '' },
          h('td', null, QN[x.bench] ?? x.bench, x.in_gate === false && x.about ? h('div', { class: 'cell-sub' }, x.about) : null,
            x.order_gate ? h('div', { class: 'cell-sub' }, 'judged by paired question orders') : null),
          h('td', { class: 'num' }, `${int(x.ours.right)} of ${int(x.ours.n)}`), h('td', { class: 'num' }, x.reference ? int(x.reference.right) : 'none'),
          h('td', { class: 'num' }, x.order_gate ? (x.order_gate.mean_points != null ? `mean ${sign(x.order_gate.mean_points)}` : '')
            : x.points === null ? '' : sign(x.points)),
          h('td', null, x.in_gate === false ? 'not in the gate' : x.order_gate ? orderVerdict(x.order_gate, x.single_run ?? null) : x.result ?? 'not judged',
            !x.order_gate && x.results_before?.length ? h('div', { class: 'cell-sub' }, `history: ${beforeText(x.results_before)}`) : null),
          h('td', null, h('span', { class: 'mono t-13' }, x.ours.tag), x.ours.commit ? h('div', { class: 'cell-sub mono' }, `engine ${String(x.ours.commit).slice(0, 8)}`) : null))))))))) });
}
