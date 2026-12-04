// A stage's own page, at /next/runs/:id/:stage. v0.5: the hardware (measured or datasheet), the lower bound of each
// layout for each step (split into memory, compute and network, with the projection that adds measured message times),
// and the layout choices with their reasons. Read from the layout analysis file (arc.parallelism/1); nothing typed in.
import { h, mount, type Child } from '../dom';
import { icon } from '../icons';
import { dateTime, int, num } from '../format';
import { modelName } from '../model';
import type { Params } from '../router';
import { link } from '../ui';
import { closePop, info, numBtn, pop, type Src } from './next-run';
import { v2View, v3View, type V2, type V3 } from './next-loops';

interface Entry { bounds_ms: { memory: number; compute: number; network: number }; bound_ms: number; binds: string; projected_ms: number | null;
  messages_ms: number | null; messages_measured: boolean | null; read_gb_per_gpu: number | null; cache_read_gb_per_gpu: number | null;
  tflop_per_gpu: number | null; message_count: number }
interface Row { id: string; name: string; split: Record<string, number | boolean>; reason: string;
  fit: { weights_gb: number; cache_room_gb: number; fits: boolean; users_at_context: number };
  runs_today: { can: boolean; why: string; where?: string } | null;
  decode: Record<string, Entry>; decode_short: Record<string, Entry>; prefill: Record<string, Entry> }
interface HwEntry { value: number | null; label: 'measured' | 'datasheet' | 'unknown'; finding_id: string | null; source: string }
interface Analysis { file: string; run: string; own: boolean; generated: string | null; commit: string | null;
  nccl_check: { layout?: string; measured?: { source?: string } };
  analysis: { machine: { label: string }; model: string; hardware: Record<string, HwEntry | string>;
    best: Record<string, { by_bound: string[]; by_projection: string[]; engine_best: string | null }>; rows: Row[] } }
interface StageInfo { meta: { model: string | null }; step: { measured: number; context: string; layout: string } | null;
  stages: { id: string; name: string; question: string; label: string }[] }

interface PRow { row: string; name: string; measured_ms: number; limit_ms: number | null; lost_ms: number | null; basis: string; groups: { name: string; ms: number }[] }
interface Scenario { id: string; kind: string; batch: number; prompt_tokens: number; file: string; steps: number; step_ms_median: number | null; rank: number;
  kernels_per_step: number | null; roofline_row: string | null; bound_context: string | null; bound_file: string | null; no_bound: string | null; rows: PRow[] }
interface Profiles { folder: string; run: string; made: string; app: string | null; minutes: number | null; setting: { name: string; gate: string } | null;
  layout: string | null; scenarios: Scenario[] }

type Sect = 'decode_short' | 'decode' | 'prefill';
const STEPS: { v: Sect; label: string; sizes: string[]; unit: (s: string) => string; ctx: (s: string) => string }[] = [
  { v: 'decode_short', label: 'Decode, 1,000-token context', sizes: ['1', '16', '64'], unit: (s) => `${s} user${s === '1' ? '' : 's'}`, ctx: () => '1,000 tokens of context' },
  { v: 'decode', label: 'Decode, 100,000-token context', sizes: ['1', '16', '64'], unit: (s) => `${s} user${s === '1' ? '' : 's'}`, ctx: () => '100,000 tokens of context' },
  { v: 'prefill', label: 'Prefill', sizes: ['8192', '100000', '1000000'], unit: (s) => `${int(Number(s))} tokens`, ctx: (s) => `a ${int(Number(s))}-token prompt` },
];
const HW_NAMES: Record<string, [string, string]> = {
  hbm_read_tbs: ['Memory read speed (HBM)', 'TB/s'], hbm_tbs: ['Memory speed (HBM)', 'TB/s'], bf16_tflops: ['BF16 matmul speed', 'TFLOP/s'],
  fp8_tflops: ['FP8 matmul speed', 'TFLOP/s'], fp4_tflops: ['FP4 matmul speed', 'TFLOP/s'], hbm_gb: ['Memory size', 'GB'],
  link_in_gbs: ['Link speed inside the machine', 'GB/s'], link_out_gbs: ['Link speed between machines', 'GB/s'],
};
const iso = (t: string | null | undefined) => (t ? Date.parse(t) / 1000 : null);

export function nextStagePage(root: HTMLElement, params: Params): () => void {
  const id = params.id, stage = params.stage;
  const page = h('div', { class: 'nx' });
  root.append(page);
  let a: Analysis | null = null, pr: Profiles | null = null, st: StageInfo | null = null, err: string | null = null, loop: V2 | V3 | null = null;
  let sect: Sect = 'decode_short', size = '1', all = false, asTable = false;
  const draw = () => mount(page, ...view());

  const view = (): Child[] => {
    const name = st?.meta.model ? modelName(st.meta.model) : id;
    const s = st?.stages.find((x) => x.id === stage);
    const head = h('div', null,
      h('nav', { class: 'nx-crumbs', 'aria-label': 'Breadcrumb' }, link('/runs', 'Runs'), h('span', null, '/'), link(`/next/runs/${encodeURIComponent(id)}`, name),
        h('span', null, '/'), h('span', null, `${stage} ${s?.name ?? ''}`)),
      h('div', { class: 'nx-head' }, h('div', null, h('h1', null, `${stage} ${s?.name ?? ''}`), s ? h('div', { class: 'nx-meta' }, h('span', null, s.question)) : null),
        h('div', { class: 'nx-legend', 'aria-label': 'Legend' }, h('span', null, h('span', { class: 'nx-mark measured' }), 'Measured'),
          h('span', null, h('span', { class: 'nx-mark calculated' }), 'Calculated'), h('span', null, 'Click a number for its source'))));
    if (stage === 'v1') {
      if (err) return [head, h('div', { class: 'nx-notice', role: 'note' }, icon('info'), h('div', null, h('strong', null, 'No profile yet. '), err))];
      if (!pr) return [head, h('div', { class: 'nx-skel', style: 'margin-top:24px;height:240px' })];
      return [head, profSource(), gapList(), ...pr.scenarios.map(scenario)];
    }
    if (stage === 'v2' || stage === 'v3') {
      if (err) return [head, h('div', { class: 'nx-notice', role: 'note' }, icon('info'), h('div', null, h('strong', null, 'Not readable. '), err))];
      if (!loop) return [head, h('div', { class: 'nx-skel', style: 'margin-top:24px;height:240px' })];
      return [head, ...(stage === 'v2' ? v2View(loop as V2) : v3View(loop as V3))];
    }
    if (stage !== 'v0.5') return [head, h('p', { class: 'nx-notice' }, 'This stage’s page is not built yet. The run page shows its findings: open the stage there.')];
    if (err) return [head, h('div', { class: 'nx-notice', role: 'note' }, icon('info'), h('div', null, h('strong', null, 'No layout analysis yet. '), err))];
    if (!a) return [head, h('div', { class: 'nx-skel', style: 'margin-top:24px;height:240px' })];
    return [head, source(), hardware(), bounds(), choices()];
  };

  const source = () => h('div', { class: 'nx-notice', role: 'note' }, icon('file'), h('div', null,
    h('strong', null, a!.own ? 'This run’s layout analysis. ' : 'The newest layout analysis for this model on this machine. '),
    `From `, h('span', { class: 'mono' }, a!.file), `, made ${dateTime(iso(a!.generated))}${a!.own ? '' : ` by run ${a!.run}`}. ${a!.analysis.rows.length} layouts on ${a!.analysis.machine.label}.`));

  const hardware = () => {
    const rows = Object.entries(a!.analysis.hardware).filter((e): e is [string, HwEntry] => typeof e[1] === 'object' && e[1] !== null);
    return h('section', { class: 'nx-section', 'aria-label': 'Hardware' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Hardware'),
        info('the hardware', 'The values every bound below is worked out from. Measured ones come from the probe runs on these GPUs (the knowledge base); the others are the datasheet’s, which is faster than the GPU really is.'))),
      h('div', { class: 'nx-panel nx-table-wrap' }, h('table', { class: 'nx-table' },
        h('thead', null, h('tr', null, h('th', null, 'What'), h('th', null, 'Value'), h('th', null, 'Where it comes from'))),
        h('tbody', null, rows.map(([k, e]) => {
          const [label, unit] = HW_NAMES[k] ?? [k.replace(/_/g, ' '), ''];
          return h('tr', null, h('td', null, label),
            h('td', null, e.value === null ? h('span', { class: 'faint' }, 'not known') : e.label === 'measured'
              ? numBtn(num(e.value), unit, 'measured', [['What', label], ['Finding', e.finding_id ? h('span', { class: 'mono' }, e.finding_id) : null], ['Source', e.source]])
              : h('span', { class: 'nx-num-static' }, h('span', { class: 'nx-mark calculated' }), num(e.value), h('span', { class: 'nx-unit' }, unit))),
            h('td', { class: 'nx-src' }, e.label === 'measured' ? 'measured on these GPUs' : e.label === 'datasheet' ? 'datasheet (not measured)' : 'not known',
              h('span', { class: 'row-sub' }, e.source)));
        })))));
  };

  const step = () => STEPS.find((x) => x.v === sect)!;
  const shown = () => {
    const rows = a!.analysis.rows.filter((r) => all || r.fit.fits).filter((r) => r[sect]?.[size]);
    return rows.sort((x, y) => (x[sect][size].projected_ms ?? x[sect][size].bound_ms) - (y[sect][size].projected_ms ?? y[sect][size].bound_ms));
  };
  const entrySrc = (r: Row, e: Entry): Src => [['Layout', r.name], ['Step', `${step().label}, ${step().unit(size)}`],
    ['Memory', `${num(e.bounds_ms.memory)} ms${e.read_gb_per_gpu ? `: ${num(e.read_gb_per_gpu)} GB read per GPU` : ''}`],
    ['Compute', `${num(e.bounds_ms.compute)} ms${e.tflop_per_gpu ? `: ${num(e.tflop_per_gpu)} TFLOP per GPU` : ''}`],
    ['Network', `${num(e.bounds_ms.network)} ms`], ['Binds', e.binds],
    ['Messages', `${int(e.message_count)} per step, ${num(e.messages_ms ?? 0)} ms${e.messages_measured ? ' (measured times)' : ' (datasheet times)'}`],
    ['File', h('span', { class: 'mono' }, a!.file)]];

  const bounds = () => {
    const seg = <T extends string>(opts: [T, string][], cur: T, set: (v: T) => void, label: string) =>
      h('div', { class: 'nx-seg', role: 'group', 'aria-label': label }, opts.map(([v, l]) => {
        const b = h('button', { type: 'button', 'aria-pressed': String(cur === v) }, l);
        b.addEventListener('click', () => { set(v); draw(); });
        return b;
      }));
    const s = step(), rows = shown(), best = a!.analysis.best[`${sect}/${size}`];
    const engineName = best?.engine_best ? a!.analysis.rows.find((r) => r.id === best.engine_best)?.name : null;
    const meas = sect === 'decode_short' && size === '1' && st?.step ? st.step : null;  // the newest 1-user step the engine ran
    const max = Math.max(...rows.map((r) => Math.max(r[sect][size].projected_ms ?? 0, r[sect][size].bound_ms)), meas?.measured ?? 0) * 1.04;
    const ticks = niceTicks(max);
    const controls = h('div', { class: 'nx-controls' },
      seg(STEPS.map((x) => [x.v, x.label] as [Sect, string]), sect, (v) => { sect = v; size = STEPS.find((x) => x.v === v)!.sizes[0]; }, 'Step'),
      seg(s.sizes.map((x) => [x, s.unit(x)] as [string, string]), size, (v) => { size = v; }, 'Size'),
      seg([['fit', `Fit in memory (${a!.analysis.rows.filter((r) => r.fit.fits).length})`], ['all', `All (${a!.analysis.rows.length})`]] as [string, string][], all ? 'all' : 'fit', (v) => { all = v === 'all'; }, 'Layouts'),
      seg([['chart', 'Chart'], ['table', 'Table']] as [string, string][], asTable ? 'table' : 'chart', (v) => { asTable = v === 'table'; }, 'Show as'));
    const chart = h('div', { class: 'nx-bounds', role: 'list', 'aria-label': `Lower bound by layout, ${s.label}, ${s.unit(size)}` },
      h('div', { class: 'nx-b-axis', 'aria-hidden': 'true' }, h('span'), h('div', { class: 'nx-b-ticks' }, ticks.map((t) => h('span', { style: `left:${(100 * t) / max}%` }, `${num(t)} ms`))), h('span')),
      rows.map((r) => {
        const e = r[sect][size], chosen = r.name === engineName, can = r.runs_today?.can;
        const lab = h('button', { class: 'nx-b-label', type: 'button', 'aria-expanded': 'false' }, h('span', { class: chosen ? 'strong' : '' }, r.name),
          h('span', { class: `small ${can ? 'nx-ok' : 'faint'}` }, chosen ? 'the engine runs this' : can ? 'the engine can run it' : 'not in the engine'));
        lab.addEventListener('click', () => pop(lab, h('div', { class: 'pop-title' }, r.name), h('dl', null, entrySrc(r, e).flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)])),
          h('p', { class: 'muted', style: 'margin-top:8px' }, r.reason), r.runs_today && !r.runs_today.can ? h('p', { class: 'muted', style: 'margin-top:8px' }, `Not in the engine: ${r.runs_today.why}`) : null));
        const pct = (v: number) => `${(100 * v) / max}%`;
        return h('div', { class: `nx-b-row${chosen ? ' chosen' : ''}`, role: 'listitem' }, lab,
          h('div', { class: 'nx-b-track' }, ticks.map((t) => h('i', { class: 'nx-b-grid', style: `left:${pct(t)}` })),
            e.projected_ms ? h('span', { class: 'nx-b-proj', style: `width:${pct(e.projected_ms)}` }) : null,
            h('span', { class: 'nx-b-bound', style: `width:${pct(e.bound_ms)}` }),
            chosen && meas ? h('span', { class: 'nx-b-meas', style: `left:${pct(meas.measured)}`, title: `measured ${num(meas.measured)} ms, ${meas.context}` }) : null),
          h('div', { class: 'nx-b-vals' },
            numBtn(num(e.bound_ms), null, 'calculated', entrySrc(r, e)),
            e.projected_ms && e.projected_ms > e.bound_ms ? h('span', { class: 'nx-b-pv' }, h('span', { class: 'nx-mark hatched' }), num(e.projected_ms)) : null,
            chosen && meas ? numBtn(num(meas.measured), 'ms', 'measured', [['What', `The engine’s decode step, 1 user, as it runs now`], ['Context', meas.context], ['Note', 'its context differs from this row’s 1,000 tokens']]) : h('span', { class: 'nx-unit' }, 'ms'),
            chosen && meas ? h('span', { class: 'small muted nx-b-ctx' }, (meas.context.match(/about [\d,]+ tokens/) ?? ['context not recorded'])[0]) : null));
      }));
    const table = h('div', { class: 'nx-table-wrap' }, h('table', { class: 'nx-table' },
      h('thead', null, h('tr', null, ['Layout', 'Engine', 'Memory', 'Compute', 'Network', 'Bound', 'Binds', 'Projected', 'Messages'].map((x) => h('th', null, x)))),
      h('tbody', null, rows.map((r) => {
        const e = r[sect][size];
        const c = (k: 'memory' | 'compute' | 'network') => h('td', { class: e.binds === k ? 'strong' : 'muted' }, num(e.bounds_ms[k]));
        return h('tr', null, h('td', null, r.name), h('td', { class: 'small' }, r.name === engineName ? 'runs this' : r.runs_today?.can ? 'can run' : 'no'),
          c('memory'), c('compute'), c('network'), h('td', { class: 'strong' }, num(e.bound_ms)), h('td', null, e.binds),
          h('td', null, e.projected_ms === null ? '' : num(e.projected_ms)), h('td', null, `${int(e.message_count)}, ${num(e.messages_ms ?? 0)} ms`));
      }))));
    return h('section', { class: 'nx-section', 'aria-label': 'Lower bound by layout' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, `Lower bound by layout: ${s.label.toLowerCase()}, ${s.unit(size)}`),
        info('this chart', 'The hollow bar is the lower bound: the most of three times, reading the bytes from memory, doing the math, and sending the messages between GPUs. It is calculated, not measured.',
          'The hatched bar is the projection: the bound plus the time of the messages as measured on these GPUs. Click a layout for its split and its reason.'))),
      controls,
      h('div', { class: 'nx-panel', style: 'padding:16px 24px' }, asTable ? table : chart,
        h('div', { class: 'nx-b-legend small muted' }, h('span', null, h('span', { class: 'nx-mark calculated' }), 'Bound'), h('span', null, h('span', { class: 'nx-mark hatched' }), 'Projected, with measured message times'),
          meas ? h('span', null, h('span', { class: 'nx-mark measured' }), `Measured (${meas.context})`) : null, h('span', null, `All at ${s.ctx(size)}.`))));
  };

  const choices = () => {
    const key = `${sect}/${size}`, best = a!.analysis.best[key];
    if (!best) return null;
    const byId = (x: string | null | undefined) => a!.analysis.rows.find((r) => r.id === x);
    const lowB = byId(best.by_bound[0]), lowP = byId(best.by_projection[0]), eng = byId(best.engine_best);
    const e = (r: Row | undefined) => r?.[sect]?.[size];
    const line = (title: string, r: Row | undefined, v: number | null | undefined, note: Child) => h('li', null, h('span', { class: 'nx-f-title' }, title),
      h('span', { class: 'strong' }, r?.name ?? 'none'), h('span', { class: 'small muted' }, v ? `${num(v)} ms` : ''), h('span', { class: 'small muted nx-why' }, note));
    return h('section', { class: 'nx-section', 'aria-label': 'Layout choices' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, `Choices for ${STEPS.find((x) => x.v === sect)!.label.toLowerCase()}, ${STEPS.find((x) => x.v === sect)!.unit(size)}`),
        info('the choices', 'The lowest bound is the best layout in principle. The projection adds measured message times. The engine can run only some layouts today; the reason is given for each that it cannot.'))),
      h('div', { class: 'nx-panel', style: 'padding:8px 24px' }, h('ul', { class: 'nx-choices' },
        line('Lowest bound', lowB, e(lowB)?.bound_ms, lowB?.runs_today?.can ? 'the engine can run it' : `not in the engine: ${lowB?.runs_today?.why ?? 'no reason recorded'}`),
        line('Lowest projection', lowP, e(lowP)?.projected_ms, lowP?.runs_today?.can ? 'the engine can run it' : `not in the engine: ${lowP?.runs_today?.why ?? 'no reason recorded'}`),
        line('The engine’s best', eng, e(eng)?.projected_ms ?? e(eng)?.bound_ms, eng?.reason ?? ''))));
  };

  // ---------- v1: where each scenario's step time goes, and the biggest gaps ----------
  const ctxOf = (sc: Scenario) => `${sc.kind === 'decode' ? 'Decode' : 'Prefill'}, ${int(sc.batch)} user${sc.batch === 1 ? '' : 's'}, ${int(sc.prompt_tokens)}-token prompt`;
  const ROW_CLASS: Record<string, string> = { memory: 's1', network: 's2', none: 's3', compute: 's4' };
  const profSource = () => h('div', { class: 'nx-notice', role: 'note' }, icon('file'), h('div', null,
    h('strong', null, 'The newest profile of this model on this machine. '), 'From ', h('span', { class: 'mono' }, pr!.folder),
    `, made ${dateTime(iso(pr!.made))}${pr!.setting ? `, setting ${pr!.setting.name} (gate ${pr!.setting.gate})` : ''}${pr!.layout ? `, ${pr!.layout}` : ''}. `,
    `${pr!.scenarios.length} scenarios.`));
  const gapList = () => {
    // one row per kind of work, largest gap first; the scenarios as a small list inside it
    const kinds = new Map<string, { name: string; items: { sc: Scenario; r: PRow }[] }>();
    for (const sc of pr!.scenarios) for (const r of sc.rows) {
      if (r.lost_ms === null) continue;
      const k = kinds.get(r.row) ?? { name: r.name, items: [] };
      k.items.push({ sc, r });
      kinds.set(r.row, k);
    }
    const order = [...kinds.entries()].map(([row, k]) => ({ row, ...k, items: k.items.sort((x, y) => (y.r.lost_ms ?? 0) - (x.r.lost_ms ?? 0)) }))
      .sort((x, y) => (y.items[0].r.lost_ms ?? 0) - (x.items[0].r.lost_ms ?? 0));
    const none = pr!.scenarios.filter((sc) => sc.no_bound);
    return h('section', { class: 'nx-section', 'aria-label': 'Biggest gaps' },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, 'Biggest gaps, by kind of work'),
        info('the gaps', 'A gap is the time a kind of work takes above its lower bound, per step. Work with no lower bound (small glue kernels, routing, the gaps between kernels) is all gap.',
          'Each bound is for the context it names. They come from the v0.5 layout analysis, with measured hardware.'))),
      h('div', { class: 'nx-panel', style: 'padding:8px 24px' }, h('ul', { class: 'nx-gapkinds' }, order.map((k) => h('li', null,
        h('div', { class: 'nx-gk-head' }, h('span', { class: 'nx-f-title strong' }, h('span', { class: `nx-swatch ${ROW_CLASS[k.row] ?? 's4'}` }), k.name),
          h('span', { class: 'small muted' }, `up to ${num(k.items[0].r.lost_ms!)} ms per step above its bound`)),
        h('ul', { class: 'nx-gk-items' }, k.items.map(({ sc, r }) => h('li', null,
          h('span', { class: 'small' }, ctxOf(sc)),
          h('span', { class: 'nx-f-value' }, numBtn(num(r.lost_ms!), 'ms', 'measured', [['What', `Time above the bound, ${r.name.toLowerCase()}, per step`], ['Scenario', ctxOf(sc)],
            ['Measured', `${num(r.measured_ms)} ms`], ['Bound', `${num(r.limit_ms ?? 0)} ms (calculated)${sc.bound_context ? `, at ${sc.bound_context}` : ''}`],
            ['Bound from', sc.bound_file ?? r.basis], ['File', h('span', { class: 'mono' }, sc.file)]], false)),
          h('span', { class: 'small muted' }, `measured ${num(r.measured_ms)} ms, bound ${num(r.limit_ms ?? 0)} ms${sc.bound_context ? ` at ${sc.bound_context}` : ''}`))))))),
        none.length ? h('p', { class: 'small muted', style: 'padding:8px 0 12px' }, `No bound yet for ${none.map((sc) => ctxOf(sc).toLowerCase()).join(' and ')}: ${none[0].no_bound}.`) : null));
  };
  const scenario = (sc: Scenario) => {
    const segs = sc.rows.flatMap((r) => r.groups.map((g) => ({ r, g })));
    const total = segs.reduce((t, x) => t + x.g.ms, 0);
    const bound = sc.rows.every((r) => r.limit_ms !== null) ? sc.rows.reduce((t, r) => t + (r.limit_ms ?? 0), 0) : null;
    const max = Math.max(total, sc.step_ms_median ?? 0, bound ?? 0) * 1.02;
    const pct = (v: number) => `${(100 * v) / max}%`;
    const bar = h('div', { class: 'nx-stack', role: 'img', 'aria-label': `${ctxOf(sc)}: ${num(total)} ms of kernel time per step` },
      segs.map(({ r, g }) => {
        const b = h('button', { class: `nx-seg-part ${ROW_CLASS[r.row] ?? 's4'}`, type: 'button', style: `width:${pct(g.ms)}`, 'aria-label': `${g.name}: ${num(g.ms)} ms (${r.name.toLowerCase()})` });
        b.addEventListener('click', () => pop(b, h('div', { class: 'pop-title' }, h('span', { class: 'nx-mark measured' }), g.name),
          h('dl', null, h('dt', null, 'Per step'), h('dd', null, `${num(g.ms)} ms`), h('dt', null, 'Kind of work'), h('dd', null, r.name),
            h('dt', null, 'Scenario'), h('dd', null, ctxOf(sc)), h('dt', null, 'GPU'), h('dd', null, `rank ${sc.rank}`), h('dt', null, 'File'), h('dd', null, h('span', { class: 'mono' }, sc.file)))));
        return b;
      }),
      sc.step_ms_median ? h('span', { class: 'nx-step-tick', style: `left:${pct(sc.step_ms_median)}`, title: `median step ${num(sc.step_ms_median)} ms` }) : null);
    return h('section', { class: 'nx-section', 'aria-label': ctxOf(sc) },
      h('div', { class: 'nx-section-head' }, h('div', { class: 'left' }, h('h2', null, ctxOf(sc)),
        info('this bar', 'Each part is one group of GPU kernels, coloured by the kind of work. Its length is that group\u2019s time per step on the GPU the profiler chose.',
          'The kernel time can add up to more than the step time, because some kernels run at the same time. Each scenario has its own scale.')),
        h('span', { class: 'small muted' }, `${sc.id}, ${int(sc.steps)} steps profiled`)),
      h('div', { class: 'nx-panel', style: 'padding:16px 24px' },
        h('div', { class: 'nx-sc-grid' },
          h('span', { class: 'small muted' }, 'Kernel time'), bar,
          numBtn(num(total), 'ms', 'measured', [['What', 'Kernel time per step, all groups'], ['Scenario', ctxOf(sc)], ['GPU', `rank ${sc.rank}`], ['File', h('span', { class: 'mono' }, sc.file)]], false),
          h('span', { class: 'small muted' }, sc.bound_context ? `Bound at ${sc.bound_context}` : 'Bound'),
          bound !== null ? h('div', { class: 'nx-solbar' }, h('i', { class: 'calculated', style: `width:${pct(bound)}` })) : h('span', { class: 'small faint' }, 'not calculated for this size'),
          bound !== null ? numBtn(num(bound), 'ms', 'calculated', [['What', 'Lower bound per step: the bounds of the three kinds of work added up'], ['Context', sc.bound_context ?? 'not stated'], ['From', sc.bound_file ?? sc.rows[0]?.basis ?? '']], false) : h('span'),
          h('span', { class: 'small muted' }, 'Step'), h('span', { class: 'small muted' }, 'Median step time: the line on the bar'),
          sc.step_ms_median ? numBtn(num(sc.step_ms_median), 'ms', 'measured', [['What', `Median step time of ${int(sc.steps)} steps`], ['Scenario', ctxOf(sc)], ['File', h('span', { class: 'mono' }, sc.file)]], false) : h('span')),
        h('div', { class: 'nx-b-legend small muted' }, sc.rows.map((r) => h('span', null, h('span', { class: `nx-swatch ${ROW_CLASS[r.row] ?? 's4'}` }),
          `${r.name} ${num(r.measured_ms)} ms${r.lost_ms !== null ? `, ${num(r.lost_ms)} ms above its bound` : ''}`)), h('span', null, 'Click a part for its name'))));
  };

  Promise.allSettled([
    stage === 'v2' || stage === 'v3'
      ? fetch(`/api/app/runs/${encodeURIComponent(id)}/${stage}`).then(async (r) => (r.ok ? r.json() : Promise.reject(new Error((await r.json().catch(() => ({}))).detail ?? `status ${r.status}`))))
      : stage === 'v1'
      ? fetch(`/api/app/runs/${encodeURIComponent(id)}/profiles`).then(async (r) => (r.ok ? r.json() : Promise.reject(new Error((await r.json().catch(() => ({}))).detail ?? `status ${r.status}`))))
      : fetch(`/api/app/runs/${encodeURIComponent(id)}/parallelism`).then(async (r) => (r.ok ? r.json() : Promise.reject(new Error((await r.json().catch(() => ({}))).detail ?? `status ${r.status}`)))),
    fetch(`/api/app/runs/${encodeURIComponent(id)}/stages`).then((r) => (r.ok ? r.json() : null)),
  ]).then(([x, y]) => {
    if (x.status === 'fulfilled') { if (stage === 'v1') pr = x.value; else if (stage === 'v2' || stage === 'v3') loop = x.value; else a = x.value; } else err = String((x.reason as Error).message);
    if (y.status === 'fulfilled') st = y.value;
    draw();
  });
  draw();
  return () => closePop();
}

/** Round tick values for an axis from 0 to max: 4 to 6 of them. */
function niceTicks(max: number): number[] {
  const raw = max / 5, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => max / s <= 6) ?? p * 10;
  const out: number[] = [];
  for (let t = 0; t <= max; t += step) out.push(Math.round(t * 1000) / 1000);
  return out;
}
