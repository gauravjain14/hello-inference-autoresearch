// One user: our DeepSeek engine's own test, next to another project's own numbers (arc/oneuser_app.py).
import type { RunDetail } from '../api';
import { h } from '../dom';
import { int, num } from '../format';
import { card, link } from '../ui';

interface Range { min: number; median: number; max: number }
interface Ours { tag: string; engine_commit: string | null; commit: string; runs: number; same_text: boolean | null; decode_tok_s: Range | null; step_ms_gpu: Range | null; tokens_per_step: Range | null; first_s: Range | null;
  long: { prompt_tokens: number; first_s: number }[]; overlap_off: { ok: boolean; errors: Record<string, string> | null } | null; source: { file: string } }
interface External { tag: string; url: string; read_at: string; hardware: string; rows: Record<string, string>; words: string }
const fix = (x: number, d = 1) => x.toFixed(d);

export function oneUserCard(run: RunDetail): HTMLElement | null {
  const d = (run.extras as any)?.oneuser as { ours: Ours; external: External | null } | null | undefined;
  if (!d?.ours?.decode_tok_s) return null;
  const o = d.ours, e = d.external, row = (k: string) => (e ? (e.rows[k] ?? 'not given').replace(/\*\*/g, '') : '');
  const tr = (k: string, ours: string, theirs: string) => h('tr', null, h('td', null, k), h('td', { class: 'num strong' }, ours), e ? h('td', { class: 'num' }, theirs) : null);
  const long = o.long[0], hw = `${run.hardware.count}\u00d7 ${run.hardware.gpu}`;
  return card({ title: 'Tetris prompt test', sub: `A separate test with one user, using the prompt of ${e ? e.tag : 'another project'}: a Tetris page, ${int(o.runs)} times${o.same_text ? ', and gets the same text every time' : ''}. Our engine ${o.engine_commit ?? o.commit} on ${hw}.`, bodyCls: 'flush', cls: 'one-user',
    body: h('div', null, h('div', { class: 'table-wrap' }, h('table', { class: 'table compact' },
      h('thead', null, h('tr', null, h('th', null, ''), h('th', { class: 'num' }, `Ours, ${hw}`), e ? h('th', { class: 'num' }, `${e.tag}: ${e.words}`) : null)),
      h('tbody', null,
        tr('Interactivity (decode tok/s/user)', int(Math.round(o.decode_tok_s!.median)), row('decode (coding)').replace(' tokens/s', '')),
        tr('Step time', o.step_ms_gpu ? `${fix(o.step_ms_gpu.median)} ms` : 'not recorded', row('step time')),
        tr('Acceptance length (tokens/step)', o.tokens_per_step ? `${fix(o.tokens_per_step.min, 2)} to ${fix(o.tokens_per_step.max, 2)}` : 'not recorded', row('acceptance length').replace(' tokens/step', '')),
        long ? tr('Prefill', `${int(long.prompt_tokens)} tokens in ${fix(long.first_s)} s`, row('prefill')) : null))),
      h('div', { class: 'card-body stack gap-half t-13' },
        e ? h('div', null, 'Different hardware, and we did not run theirs, so this is not a like-for-like test. The Tetris prompt is the same. ', link(e.url, 'Their README'), h('span', { class: 'subtle' }, `, read ${e.read_at}.`)) : null,
        o.overlap_off && o.overlap_off.ok === false ? h('div', { class: 'warn-text' }, `The same test with overlap off crashed at start on ${int(Object.keys(o.overlap_off.errors ?? {}).length)} GPUs, so there is nothing to compare it with.`) : null,
        h('div', { class: 'subtle' }, `From ${o.source.file}.${o.first_s ? ` TTFT of the Tetris runs: ${num(Math.round(o.first_s.median * 1000) / 1000)} s.` : ''}`))) });
}
