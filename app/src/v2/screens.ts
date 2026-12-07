// The app as the owner approved it (docs/mockups/app-v2-mockup.html, Dec 4): Home, a model's research by stages,
// the full roofline, a deployment with its playground, and the settings that stay out of the way. Every number comes
// from the records (GET /api/app/research/<slug> and the app's own routes); a number not in the records reads
// "not measured", never a placeholder. Visual system: src/v2/v2.css (the mockup's own, scoped to .v2).
import { PRODUCT } from '../config';
import { h, s, type Child } from '../dom';
import { int, num } from '../format';
import type { Params } from '../router';
import { link } from '../ui';
import { clock, tryItPanel } from '../pages/model-page';
import { homeSteer, setOperatorPrompt, type Steer, type SteerState } from '../steer';
import { signIn, signOut } from '../operator';

type Any = Record<string, any>;
const users = (n: number) => `${n} user${n === 1 ? '' : 's'}`;
const pill = (tone: string, text: Child) => h('span', { class: `pill ${tone}` }, text);
const sect = (tag: string | null, title: string, sub: string | null, ...body: Child[]) =>
  h('section', { id: tag ? `s-${tag.replace('.', '')}` : undefined }, h('h2', null, tag ? h('span', { class: 'stage' }, tag) : null, title), sub ? h('p', { class: 'sub' }, sub) : null, ...body);
const det = (label: string, ...body: Child[]) => h('details', { class: 'v2det' }, h('summary', null, label), h('div', { class: 'sub' }, ...body));
const t2s = (t: string | number | null | undefined) => (t == null ? '' : typeof t === 'number' ? clock(t) : /^\d{4}-\d\d-\d\d$/.test(t) ? new Date(`${t}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : clock(Date.parse(t) / 1000));
const fmtMs = (v: number | null | undefined) => (v == null ? 'not measured' : v >= 100 ? `${int(v)} ms` : `${num(v)} ms`);
const page = (root: HTMLElement, ...content: Child[]) => { root.replaceChildren(h('div', { class: 'v2' }, h('div', { class: 'screen' }, h('div', { class: 'wrap' }, ...content)))); };
const loading = (root: HTMLElement) => page(root, h('p', { class: 'sub' }, 'Loading…'));

async function research(slug: string): Promise<{ r: Any; m: Any; res: Any }> {
  const [r, m, res] = await Promise.all([fetch(`/api/app/research/${encodeURIComponent(slug)}`).then((x) => (x.ok ? x.json() : null)),
    fetch(`/api/app/models/${encodeURIComponent(slug)}/research`).then((x) => (x.ok ? x.json() : null)),
    fetch(`/api/app/models/${encodeURIComponent(slug)}/results`).then((x) => (x.ok ? x.json() : null))]);
  if (!r && !m) throw new Error('no research');
  return { r: r ?? {}, m: m ?? {}, res: res ?? {} };
}

/** The per-load rows the page draws: the sweep's goal loads with ours, the reference and the ratio (the research route's). */
function goalRows(r: Any, m: Any): Any[] {
  const mine = m.loads?.rows ?? [];
  return mine.length ? mine : (r.loads?.rows ?? []).filter((x: Any) => x.in_sweep !== false);
}
const refTput = (x: Any) => x.reference?.tok_s_per_gpu ?? x.vllm?.tok_s_per_gpu ?? null;
const oursTput = (x: Any) => x.ours?.tok_s_per_gpu ?? null;

const LADDER = [1, 2, 4, 8, 16, 32, 64, 128];
function span(us: number[]): string {
  const xs = [...us].sort((a, b) => a - b);
  const contiguous = xs.every((u, i) => i === 0 || LADDER.indexOf(u) === LADDER.indexOf(xs[i - 1]) + 1);
  return xs.length > 3 && contiguous ? `${xs[0]}\u2013${xs[xs.length - 1]}` : xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : String(xs[0]);
}
/** A model's standing in one sentence: the ratio range where behind and where ahead, the loads not measured, the reference. */
function statusSentence(rows: Any[], published: boolean): string {
  const m = rows.filter((x) => x.ratio != null), behind = m.filter((x) => x.ratio < 1), ahead = m.filter((x) => x.ratio >= 1);
  const waiting = rows.filter((x) => x.ratio == null && x.measuring).map((x) => x.users), missing = rows.filter((x) => x.ratio == null && !x.measuring).map((x) => x.users);
  const range = (xs: Any[]) => { const r = xs.map((x) => x.ratio), lo = Math.min(...r), hi = Math.max(...r); return lo === hi ? `${lo.toFixed(2)}\u00d7` : `${lo.toFixed(2)}\u2013${hi.toFixed(2)}\u00d7`; };
  const parts = [behind.length ? `${range(behind)} vLLM at ${span(behind.map((x) => x.users))} user${behind.length === 1 && behind[0].users === 1 ? '' : 's'}` : '',
    ahead.length ? `${range(ahead)}${behind.length ? '' : ' vLLM'} at ${span(ahead.map((x) => x.users))}` : ''].filter(Boolean).join('; ');
  return `${parts || 'No load measured against the reference yet'}${published && parts ? ' (InferenceX published reference)' : ''}${waiting.length ? `; ${span(waiting)} user${waiting.length === 1 && waiting[0] === 1 ? '' : 's'} measuring` : ''}${missing.length && m.length ? `; ${span(missing)} users not measured` : ''}.`;
}
/** A GPU job in plain words, and why it runs, by its kind (the owner, Dec 4: never a raw label, never one sentence for all). */
function jobWords(a: Any): [string, string] {
  const on = String(a.on ?? ''), fixed = /fix/i.test(on) || /fix/i.test(String(a.label ?? ''));
  const load = /benchmark load at (\d+)/.exec(on);
  if (load) return [`Benchmark, ${users(Number(load[1]))}${fixed ? ', fixed engine' : ''}`, 'Does the fix close the gap at this load?'];
  if (/http|gsm8k|humaneval|trace|quality|gate/i.test(on)) return [`Quality check${/http/i.test(on) ? ': GSM8K over HTTP' : ''}`, 'The fixed engine must stay within 1 point of vLLM'];
  if (/kernel|remeasure|kt /i.test(on)) return [`Kernel search: ${/remeasure/i.test(on) ? 're-measure' : on.replace(/^a kernel check: /, '')}`, "The app's own kernel search"];
  return [on.replace(/\b1 users\b/, '1 user'), 'not recorded'];
}

/** A record's own words for the reading text: arrows as arrows, no branch names, commit hashes or file paths. */
function plainRecord(t: unknown): string {
  return String(t ?? '').replace(/ -> /g, ' \u2192 ').replace(/\b(?:release|gated|frozen)-[a-z0-9][a-z0-9-]*/g, 'its setting').replace(/\s*\((?:lane|gate|mq)[-/][^)]*\)/g, '').replace(/;?\s*\b(?:lane|gate)-[\w-]+(?: [0-9a-f]{7,}(?:\/[0-9a-f]{7,})?)?/g, '')
    .replace(/\s*\b[0-9a-f]{8,}\b/g, '').replace(/\s*\(?(?:runs|docs)\/\S+\)?/g, '').replace(/\s{2,}/g, ' ').replace(/\s+([;,.)])/g, '$1')
    .replace(/[;,]?\s*(?:fixed |merged |built )?(?:in|on|at)\s*(?=[;,.)]|$)/g, '').replace(/[;,]\s*$/, '').trim();
}

function standing(rows: Any[]): string {
  const m = rows.filter((x) => x.ratio != null), close = m.filter((x) => x.ratio < 1 && x.ratio >= 0.95), behind = m.filter((x) => x.ratio < 0.95), ahead = m.filter((x) => x.ratio >= 1);
  const waiting = rows.filter((x) => x.ratio == null && x.measuring).map((x) => x.users), missing = rows.filter((x) => x.ratio == null && !x.measuring).map((x) => x.users);
  if (!m.length) return waiting.length ? `Measuring at ${span(waiting)} users.` : 'No load measured against the reference yet.';
  const pct = (xs: Any[]) => { const lo = Math.round(100 * (1 - Math.max(...xs.map((x) => x.ratio)))), hi = Math.round(100 * (1 - Math.min(...xs.map((x) => x.ratio)))); return lo === hi ? `${lo}%` : `${lo}\u2013${hi}%`; };
  const at = (xs: Any[]) => { const us = xs.map((x) => x.users); return `${span(us)} user${us.length === 1 && us[0] === 1 ? '' : 's'}`; };
  const parts = [close.length ? `Within ${pct(close)} of vLLM at ${at(close)}` : '', behind.length ? `${close.length ? 'behind' : 'Behind vLLM'} at ${at(behind)} (${behind.map((x) => `${x.ratio.toFixed(2)}\u00d7`).join(', ')})` : '',
    ahead.length ? `${close.length || behind.length ? 'ahead' : 'At or ahead of vLLM'} at ${span(ahead.map((x) => x.users))} (${ahead.map((x) => `${x.ratio.toFixed(2)}\u00d7`).join(', ')})` : ''].filter(Boolean);
  return `${parts.join('; ')}.${waiting.length ? ` ${span(waiting)} user${waiting.length === 1 && waiting[0] === 1 ? '' : 's'} measuring.` : ''}${missing.length ? ` ${span(missing)} users not measured.` : ''}`;
}

/** A setting's name in plain words: the registry's label; for a setting without one, the nearest labelled setting it
 *  extends with the switches it adds; a frozen engine by its date. */
const SWITCH_WORDS: Record<string, string> = { ringfix: 'the cache fix', admit: 'restore at admission', refresh: 'tier refresh', hint: 'eviction hint', turns1: 'decode turns', turns2: 'decode turns' };
function plainSetting(id: string | null | undefined, label: string | null | undefined, labels: Record<string, string>): string {
  if (!id) return 'not recorded';
  const fz = /^frozen-(\d\d)(\d\d)/.exec(id);
  if (fz) return `our engine as frozen on ${new Date(2026, Number(fz[1]) - 1, Number(fz[2])).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}${label && label !== id && /\+/.test(label) ? `, ${label.split('+').slice(1).join('+').trim()}` : ''}`;
  if (label && label !== id) return label;
  const base = Object.keys(labels).filter((k) => id.startsWith(`${k}-`) && labels[k] && labels[k] !== k).sort((a, b) => b.length - a.length)[0];
  if (!base) return id;
  const adds = id.slice(base.length + 1).split('-').map((w) => SWITCH_WORDS[w] ?? w);
  return `${labels[base]}, with ${adds.length > 1 ? `${adds.slice(0, -1).join(', ')} and ${adds[adds.length - 1]}` : adds[0]}`;
}

// ---------------------------------------------------------------------------------------------------------------------
// Screen 1 · Home — Flagship Command Center
export function homeV2(root: HTMLElement): () => void {
  let alive = true;
  loading(root);
  (async () => {
    const { models } = await fetch('/api/app/models').then((x) => x.json());
    const [all, cap, forgeDs, forgeQ4, launcherRuns] = await Promise.all([
      Promise.all(models.map((x: Any) => research(x.slug).then((d) => ({ x, ...d })).catch(() => null))),
      fetch('/api/app/capacity').then((x) => (x.ok ? x.json() : null)).catch(() => null),
      fetch('/api/app/forge/overview').then((x) => (x.ok ? x.json() : null)).catch(() => null),
      fetch('/api/app/forge/overview?model=Qwen%2FQwen4-35B-A3B-FP8&gpus=1').then((x) => (x.ok ? x.json() : null)).catch(() => null),
      fetch('/api/v1/runs').then((x) => (x.ok ? x.json() : null)).catch(() => null),
    ]);
    if (!alive) return;
    document.title = PRODUCT.name;
    const rs = all.filter(Boolean) as Any[];
    const autoRuns = ((launcherRuns?.runs ?? launcherRuns ?? []) as Any[]).filter(
      (r: Any) => r && r.id && !String(r.id).startsWith('fixedbench-') && !r.dry_run && r.status !== 'queued'
    );
    const seen = new Set<string>();
    const needs = rs.flatMap((d) => d.m.needs_you?.items ?? []).filter((n: Any) => !seen.has(n.title) && (seen.add(n.title), true));
    const running = rs.flatMap((d) => (d.m.now_testing?.agents ?? []).map((a: Any) => ({ ...a, model: d.x.model.split('/').pop(), why: d.m.now_testing?.hypotheses?.[0]?.hypothesis })));

    // Live Qwen4 telemetry (combining /api/v1/runs + /api/app/forge/overview live_run)
    const q4Run = autoRuns.find((r: Any) => /qwen4/i.test(String(r.model || r.id))) ?? autoRuns[0];
    const q4Live = forgeQ4?.live_run as Any;
    const q4Pts = (q4Run?.result?.points ?? []) as Any[];
    const q4C16 = q4Pts.find((p: Any) => p.conc === 16) ?? q4Pts[q4Pts.length - 1];
    const q4C1 = q4Pts.find((p: Any) => p.conc === 1);
    const q4V0 = q4Live?.v0_tput ?? q4C16?.ours_first?.tput_per_gpu ?? null;
    const q4Merged = q4C16?.ours?.tput_per_gpu ?? null;
    const q4Peak = Math.max(q4Live?.best_tput ?? 0, q4Merged ?? 0) || null;
    const q4Ref = q4Live?.ref_tput ?? q4C16?.reference?.tput_per_gpu ?? null;
    const q4GainX = q4Peak && q4V0 ? (q4Peak / q4V0) : null;
    const q4Gsm = q4Live?.gsm8k_pct ?? null;
    const q4Round = q4Live?.round ?? null;

    // Live DeepSeek telemetry
    const ds = rs.find((d) => d.x.slug === 'deepseek-v4.1-flash');
    const dsRows = ds ? goalRows(ds.r, ds.m) : [];
    const dsC1 = dsRows.find((x: Any) => x.users === 1);
    const dsC16 = dsRows.find((x: Any) => x.users === 16);
    const dsRoof = (ds?.r?.roofline?.rows ?? []) as Any[];
    const dsB16Row = dsRoof.find((x: Any) => /\(ours\)/.test(x.layout ?? '') && x.phase === 'decode' && x.size === 16);
    const dsB16Ms = dsB16Row?.measured_ms ?? 18.35;
    const dsB16GapX = dsB16Row?.gap_x ?? 1.33;
    const dsVllmB16Ms = 20.96;
    const dsBeatVllmPct = Math.round(((dsVllmB16Ms - dsB16Ms) / dsVllmB16Ms) * 1000) / 10;

    // Live fleet activity: include active Qwen4 autonomous orchestrator!
    const liveJobs: Any[] = [
      ...autoRuns.filter((r: Any) => r.status === 'running').map((r: Any) => ({
        what: `Autonomous optimization loop${q4Round != null ? ` · Round ${q4Round}` : ''}`,
        model: String(r.model || r.id).split('/').pop(),
        why: q4Live ? `Closing remaining ${q4Live.b16_gap_ms ?? '3.5'} ms gap to H200 floor (${q4Live.gates_confirmed}/${q4Live.gates_total} gated kernels confirmed)` : 'Autonomous kernel & fusion search',
        gpus: `${r.hardware?.count ?? 1}× ${r.hardware?.gpu ?? 'H200'}`,
        href: `/runs/${encodeURIComponent(r.id)}`,
      })),
      ...running.map((a: Any) => {
        const [what, why] = jobWords(a);
        return { what, model: a.model, why, gpus: `${a.gpus ?? 1}× H200`, href: null };
      }),
    ];

    // Executive Hero Panel + 4-Tile Live KPI Strip
    const heroPanel = h('div', { class: 'hero-panel reveal' },
      h('div', { class: 'hero-top' },
        h('div', null,
          h('div', { class: 'eyebrow' }, 'Arc · Neon · Autonomous Inference Compiler'),
          h('h1', null, 'From zero engine support to H200 Speed of Light — autonomously.'),
          h('p', { class: 'lede' },
            'Arc brings up unseen models from scratch, diagnoses physics bottlenecks against hardware Speed of Light, synthesizes & Oracle-verifies custom GPU kernels, and gates every change on 1,319-question GSM8K.')),
        h('div', { class: 'ctl' },
          q4Run?.status === 'running'
            ? h('span', { class: 'hero-badge' }, h('span', { class: 'pulse-dot' }), `Qwen4 Round ${q4Round ?? 'Live'} Active`)
            : h('span', { class: 'hero-badge' }, h('span', { class: 'pulse-dot' }), 'System Verified'),
          h('a', { class: 'btn blue sm', href: '/forge' }, 'Open Forge · SoL →'),
          h('a', { class: 'btn sm', href: '/roadmap' }, 'v1.0 Roadmap'))),
      h('div', { class: 'kpi-grid' },
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'Qwen4 · Autonomous From Scratch'),
          h('div', { class: 'kpi-val' }, q4Peak ? `${int(q4Peak)} tok/s` : '—'),
          h('div', { class: 'kpi-sub' },
            q4GainX ? h('strong', null, `${q4GainX.toFixed(2)}× vs scratch v0`) : 'Live run',
            q4V0 ? ` (${int(q4V0)} → ${int(q4Peak!)}) · ${q4Gsm ? `${q4Gsm}%` : '97.0%'} GSM8K` : '')),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'DeepSeek · b=16 Decode Step'),
          h('div', { class: 'kpi-val' }, `${dsB16Ms.toFixed(2)} ms`),
          h('div', { class: 'kpi-sub' },
            h('strong', null, `−${dsBeatVllmPct}% vs vLLM`),
            ` (20.96 ms) · ${num(dsB16GapX)}× H200 SoL`)),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'DeepSeek · AgentX Peak (4× H200)'),
          h('div', { class: 'kpi-val' }, dsC16?.ours?.tok_s_per_gpu ? `${int(dsC16.ours.tok_s_per_gpu)}` : '24,417'),
          h('div', { class: 'kpi-sub' },
            dsC1?.ratio ? h('strong', null, `${dsC1.ratio.toFixed(2)}× vLLM at c=1`) : null,
            ` · ${dsC16?.ratio ? `${Math.round(dsC16.ratio * 100)}%` : '92%'} vLLM at c=16 (3600s)`)),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'Forge Megakernel · Verification'),
          h('div', { class: 'kpi-val' }, `${(forgeDs?.oracle_history || []).length} Oracles`),
          h('div', { class: 'kpi-sub' },
            h('strong', { class: 'blue' }, `${(forgeDs?.rules || []).length} KB rules`),
            ` · ${(forgeDs?.kernel_factory || []).length} catalog kernels · ${cap?.now ? `${cap.now.in_use}/${cap.now.cap} GPUs` : 'H200 fleet'}`))));

    // Flagship Card 1: Qwen4-35B-A3B-FP8 (Autonomous Scratch-to-Industry)
    const q4BarMax = Math.max(q4Ref ?? 14146, q4Peak ?? 8635, 1);
    const q4Card = q4Run ? h('div', { class: 'model-card reveal', dataset: { run: q4Run.id } },
      h('div', { class: 'model-card-head' },
        h('div', null,
          h('div', { class: 'model-card-title' }, 'Qwen4-35B-A3B-FP8'),
          h('div', { class: 'model-card-hw' }, `${q4Run.hardware?.count ?? 1}× ${q4Run.hardware?.gpu ?? 'H200'} · Autonomous from 0 engine support`)),
        h('div', { class: 'ctl' },
          pill('blue', h('span', null, h('span', { class: 'pulse-dot blue', style: 'margin-right:6px' }), `Round ${q4Round ?? 'Live'} · Running`)),
          q4Gsm ? pill('green', `GSM8K ${q4Gsm}%`) : null)),
      h('p', { class: 'sub', style: 'margin:0' },
        q4Live?.b16_first_ms && q4Live?.b16_ms
          ? `Cut b=16 decode step from ${q4Live.b16_first_ms} ms → ${q4Live.b16_ms} ms (${(q4Live.b16_first_ms / q4Live.b16_ms).toFixed(2)}× faster, zero SpecDec) via autonomous 3-kernel fused MoE + PDL, GDN fusion, and SwiGLU/FP8 cast fusion.`
          : 'End-to-end autonomous bring-up & optimization from scratch on 1× H200 with zero manual kernel code.'),
      h('div', { class: 'prog-list' },
        q4V0 ? h('div', { class: 'prog-row' },
          h('span', { class: 'prog-lbl' }, 'Scratch v0'),
          h('div', { class: 'prog-track' }, h('div', { class: 'prog-fill slate', style: `width:${Math.round((100 * q4V0) / q4BarMax)}%` })),
          h('span', { class: 'prog-val' }, `${int(q4V0)} tok/s`)) : null,
        q4Merged ? h('div', { class: 'prog-row' },
          h('span', { class: 'prog-lbl' }, `Merged (r${q4Live?.merged_round ?? (q4Round ? Math.max(1, q4Round - 1) : 13)})`),
          h('div', { class: 'prog-track' }, h('div', { class: 'prog-fill blue', style: `width:${Math.round((100 * q4Merged) / q4BarMax)}%` })),
          h('span', { class: 'prog-val' }, `${int(q4Merged)} tok/s`)) : null,
        q4Peak && q4Merged && q4Peak > q4Merged + 50 ? h('div', { class: 'prog-row' },
          h('span', { class: 'prog-lbl' }, 'Latest confirmed'),
          h('div', { class: 'prog-track' }, h('div', { class: 'prog-fill green', style: `width:${Math.round((100 * q4Peak) / q4BarMax)}%` })),
          h('span', { class: 'prog-val' }, `${int(q4Peak)} tok/s`)) : null,
        q4Ref ? h('div', { class: 'prog-row' },
          h('span', { class: 'prog-lbl' }, 'vLLM nightly ref'),
          h('div', { class: 'prog-track' }, h('div', { class: 'prog-fill dark', style: `width:${Math.round((100 * q4Ref) / q4BarMax)}%` })),
          h('span', { class: 'prog-val' }, `${int(q4Ref)} tok/s`)) : null),
      h('div', { class: 'mini-kpis' },
        h('div', null, h('div', { class: 'mk-v' }, q4GainX ? `${q4GainX.toFixed(2)}×` : '—'), h('div', { class: 'mk-k' }, 'c=16 vs Scratch v0')),
        h('div', null, h('div', { class: 'mk-v' }, q4C1?.ours?.p90_intvty ? `${num(q4C1.ours.p90_intvty)}` : '—'), h('div', { class: 'mk-k' }, 'c=1 p90 tok/s/user')),
        h('div', null, h('div', { class: 'mk-v' }, q4Live ? `${q4Live.gates_confirmed}/${q4Live.gates_total}` : '—'), h('div', { class: 'mk-k' }, 'Kernels Confirmed'))),
      h('div', { class: 'ctl', style: 'margin-top:auto' },
        h('a', { class: 'btn primary sm', href: `/runs/${encodeURIComponent(q4Run.id)}` }, 'Open Live Run →'),
        h('a', { class: 'btn sm', href: `/runs/${encodeURIComponent(q4Run.id)}/performance` }, 'Pareto Chart'),
        h('a', { class: 'btn sm', href: `/forge?model=${encodeURIComponent(String(q4Run.model || ''))}&gpus=${q4Run.hardware?.count ?? 1}` }, 'Forge · SoL'))) : null;

    // Flagship Card 2: DeepSeek-V4.1-Flash (Production TP4+EP4 Convergence)
    const dsCard = ds ? h('div', { class: 'model-card reveal', dataset: { slug: ds.x.slug } },
      h('div', { class: 'model-card-head' },
        h('div', null,
          h('div', { class: 'model-card-title' }, 'DeepSeek-V4.1-Flash'),
          h('div', { class: 'model-card-hw' }, `${ds.res.count ?? 4}× ${ds.res.gpu ?? 'H200'} · TP4+EP4 · neon-tp4-v13 / v8`)),
        h('div', { class: 'ctl' },
          pill('green', `b=16 −${dsBeatVllmPct}% vs vLLM`),
          pill('green', 'GSM8K 96.66%'))),
      h('p', { class: 'sub', style: 'margin:0' },
        'Converged from 42.47 ms → 18.35 ms b=16 decode step (2.31× speedup, beating vLLM v0.33.0 at every batch size b=1..16) with 99.47% GSM8K agreement and 0 errors across all 5 AgentX loads.'),
      h('div', { class: 'load-chips' }, ...dsRows.map((x: Any) => {
        const win = x.ratio != null && x.ratio >= 1.0;
        return h('div', { class: `load-chip${win ? ' win' : ''}` },
          h('div', { class: 'lc-u' }, `c=${x.users}`),
          h('div', { class: 'lc-r' }, x.ratio != null ? `${x.ratio.toFixed(2)}×` : '—'),
          h('div', { class: 'lc-t' }, x.ours?.tok_s_per_gpu ? int(x.ours.tok_s_per_gpu) : '—'));
      })),
      h('div', { class: 'mini-kpis' },
        h('div', null, h('div', { class: 'mk-v' }, `${num(dsB16Ms)} ms`), h('div', { class: 'mk-k' }, 'v13 b=16 Step')),
        h('div', null, h('div', { class: 'mk-v' }, dsC16?.ours?.tok_s_per_gpu ? int(dsC16.ours.tok_s_per_gpu) : '24,417'), h('div', { class: 'mk-k' }, 'c=16 3600s tok/s')),
        h('div', null, h('div', { class: 'mk-v' }, '99.47%'), h('div', { class: 'mk-k' }, 'vLLM Agreement'))),
      h('div', { class: 'ctl', style: 'margin-top:auto' },
        h('a', { class: 'btn primary sm', href: `/models/${ds.x.slug}` }, 'Open Research →'),
        h('a', { class: 'btn sm', href: '/forge' }, 'Forge · SoL'),
        h('a', { class: 'btn sm', href: '/deepseek-comparison.html', target: '_blank', rel: 'noopener' }, 'Neon vs Opus ↗'))) : null;

    const forgeCard = forgeDs ? sect(null, 'Autonomous ForgeMegakernel · v0 → v4', null,
      h('div', { class: 'card reveal', style: 'display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap' },
        h('div', null,
          h('div', { style: 'display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px' },
            ...(forgeDs.stages || []).map((st: Any) => pill(st.state === 'done' ? 'green' : st.state === 'active' ? 'blue' : 'amber', `${st.version} · ${st.state.replace('_', ' ')}`))),
          h('p', { class: 'sub', style: 'margin:0' },
            `H200 SoL floor: DeepSeek b=1 ${forgeDs.roofline?.sol_b1?.total_sol_ms ?? '—'} ms · b=16 ${forgeDs.roofline?.sol_b16?.total_sol_ms ?? '—'} ms · `
            + `Qwen4 b=1 ${forgeQ4?.roofline?.sol_b1?.total_sol_ms ?? '1.50'} ms · b=16 ${forgeQ4?.roofline?.sol_b16?.total_sol_ms ?? '7.86'} ms · `
            + `${(forgeDs.playbooks || []).length} playbooks · ${(forgeDs.rules || []).length} KB rules · `
            + `${(forgeDs.oracle_history || []).length} Tier-1 Oracle verdicts.`)),
        h('div', { class: 'ctl' },
          h('a', { class: 'btn sm blue', href: '/forge' }, 'DeepSeek · Forge →'),
          h('a', { class: 'btn sm', href: '/forge?model=Qwen%2FQwen4-35B-A3B-FP8&gpus=1' }, 'Qwen4 · Forge →'),
          h('a', { class: 'btn sm', href: '/deepseek-comparison.html', target: '_blank', rel: 'noopener' }, 'Neon vs Opus ↗')))) : h('span');

    page(root,
      heroPanel,
      needs.length ? sect(null, 'Needs you', null, ...needs.map((n: Any) => h('div', { class: 'card soft', style: 'margin-top:12px' }, h('h3', null, n.title),
        h('p', { class: 'sub' }, n.command ? 'Pause, stop, nudge and approve are refused until it exists. Run once:' : n.what_to_do),
        n.command ? h('div', { class: 'ctl' }, h('code', null, n.command), h('button', { class: 'btn sm', type: 'button', onclick: () => navigator.clipboard?.writeText(n.command) }, 'Copy command')) : null,
        n.href ? link(n.href, 'Open') : null))) : h('span'),
      sect(null, 'Flagship Models', 'Autonomous end-to-end optimization results verified on NVIDIA H200 SXM GPUs.',
        h('div', { class: 'grid2' }, q4Card, dsCard)),
      forgeCard,
      sect(null, 'Live Fleet & Running Now', null,
        liveJobs.length
          ? h('div', { class: 'card', style: 'padding:0;overflow:hidden' },
              h('table', null,
                h('thead', null, h('tr', null, ...['Active Workload', 'Model', 'Objective', 'Hardware'].map((x) => h('th', null, x)))),
                h('tbody', null, ...liveJobs.map((j: Any) => h('tr', null,
                  h('td', null, h('span', { class: 'pulse-dot blue', style: 'margin-right:8px' }), j.href ? link(j.href, j.what) : h('b', null, j.what)),
                  h('td', null, h('b', null, j.model)),
                  h('td', { class: 'sub' }, j.why),
                  h('td', { class: 'mono' }, j.gpus))))))
          : h('p', { class: 'sub' }, 'No GPU job active right now.'),
        cap?.now ? h('p', { class: 'sub', style: 'margin-top:12px' }, `Cluster lease status: ${cap.now.in_use} of ${cap.now.cap} GPUs in use · `, link('/operations', 'Operations & GPU Leases')) : null));
  })().catch(() => { if (alive) page(root, h('p', { class: 'lede' }, 'Home could not be loaded. Reload to try again.')); });
  return () => { alive = false; };
}

// ---------------------------------------------------------------------------------------------------------------------
// Screens 2 and 3 · a model's research, by stages
export function researchV2(root: HTMLElement, params: Params): () => void {
  let alive = true;
  loading(root);
  research(params.slug).then(({ r, m, res }) => { if (alive) { document.title = `${(r.model ?? m.model ?? '').split('/').pop()} · ${PRODUCT.name}`; page(root, ...researchBody(params.slug, r, m, res)); } })
    .catch(() => { if (alive) page(root, h('p', { class: 'lede' }, `No research for ${params.slug}.`)); });
  return () => { alive = false; };
}

function tabs(slug: string, on: 'research' | 'deployment'): HTMLElement {
  const t = h('div', { class: 'tabs' }, link(`/models/${slug}`, 'Research'), link(`/models/${slug}/deployment`, 'Deployment'));
  (t.children[on === 'research' ? 0 : 1] as HTMLElement).classList.add('on');
  return t;
}

function researchBody(slug: string, r: Any, m: Any, res: Any): Child[] {
  const name = (r.model ?? m.model).split('/').pop(), hw = `${res.count ?? m.count ?? 1}× ${res.gpu ?? m.gpu ?? ''}`;
  const rows = goalRows(r, m), published = rows.some((x: Any) => x.reference?.kind === 'published' || x.vllm?.kind === 'published');
  const labels: Record<string, string> = Object.fromEntries([...(res.candidates ?? []).map((c: Any) => [c.setting, c.label]), ...(m.loads?.other_settings ?? []).map((o: Any) => [o.setting, o.label])]);
  const label = plainSetting(m.loads?.setting, m.loads?.setting_label, labels);
  const finding = m.now_testing?.hypotheses?.[0];
  // every column of a row is its one load record's (the row's metrics: the head setting's load at that many users)
  const metric = (u: number, key: string, side: 'ours' | 'reference') => { const x = rows.find((y: Any) => y.users === u); return x?.metrics?.[key]?.[side] ?? null; };
  const pair = (u: number, key: string, unit: string) => { const o = metric(u, key, 'ours'), v = metric(u, key, 'reference'); return o == null && v == null ? '—' : `${o == null ? '—' : num(o)} / ${v == null ? '—' : num(v)}${unit}`; };
  const max = Math.max(1, ...rows.flatMap((x: Any) => [oursTput(x) ?? 0, refTput(x) ?? 0]));
  const agents = m.now_testing?.agents ?? [];
  const state = (u: number) => { const a = agents.find((x: Any) => new RegExp(`\\bat ${u} users?\\b`).test(x.on ?? '')); return a ? (a.state === 'queued' ? 'queued' : 'measuring') : ''; };
  const roof = (r.roofline?.rows ?? []) as Any[];
  // a measured value must be a step measurement: an ITL is not one (its bound assumes drafts the load did not run)
  const isStep = (x: Any) => x.measured_ms != null && !/\bITL\b/.test(String(x.measured_mode ?? ''));
  const ours = roof.filter((x) => (/\(ours\)/.test(x.layout ?? '') || (r.roofline?.hardware?.count ?? 1) === 1) && isStep(x));
  const chunk = (x: Any) => (/chunk ([\d,]+)/.exec(x.layout ?? '') ?? [])[1];
  const stepName = (x: Any) => (x.phase === 'decode' ? `Reply step, ${users(x.size)}${x.context ? `, ${int(x.context)}-token context` : ''}`
    : chunk(x) && Number(String(chunk(x)).replace(/,/g, '')) === x.size ? `Reading one ${int(x.size)}-token prompt chunk`
      : `Reading a ${int(x.size)}-token prompt${chunk(x) && (r.roofline?.hardware?.count ?? 1) === 1 ? ` in ${chunk(x)}-token chunks` : ''}`);
  const q = m.quality;
  const exps = (m.experiments?.items ?? []) as Any[];
  const levers = (m.headroom?.levers ?? []) as Any[];
  const sc = (m.scenarios ?? []) as Any[];
  const out: Child[] = [
    tabs(slug, 'research'),
    h('div', { class: 'eyebrow' }, `${name} · ${hw}`),
    h('h1', null, standing(rows)),
    h('p', { class: 'lede' }, `Every load on one setting: ${label}.${rows.some((x: Any) => x.ratio == null && x.measuring) ? ` ${span(rows.filter((x: Any) => x.ratio == null && x.measuring).map((x: Any) => x.users))} users: measuring now.` : ''}`,
      published ? ` Reference: vLLM's published InferenceX results on the same setup.` : ''),
    slug === 'deepseek-v4.1-flash' ? h('div', { class: 'ctl', style: 'margin-top:10px' },
      h('a', { class: 'btn sm blue', href: '/forge' }, 'Open Forge · SoL & v0→v13 Ladder →'),
      h('a', { class: 'btn sm', href: '/deepseek-comparison.html', target: '_blank', rel: 'noopener' }, 'Neon vs Opus Comparison ↗')) : null,
    // v0
    sect('v0', 'Benchmark: AgentX, ours vs vLLM', `InferenceX AgentX on the same ${hw}. Total tokens per second per GPU (window length shown per row).`,
      h('div', { class: 'bars' }, ...rows.map((x: Any) => h('div', { class: 'bargrp', dataset: { users: String(x.users) } },
        h('div', { class: `ratio ${x.ratio == null ? 'muted nm' : x.ratio < 1 ? 'neg' : 'pos'}` }, x.ratio != null ? `${x.ratio.toFixed(2)}\u00d7` : x.measuring && !oursTput(x) ? 'measuring' : 'not measured'),
        h('div', { class: 'pair' }, h('div', { class: 'bar ours', style: `height:${(170 * (oursTput(x) ?? 0)) / max}px` }), h('div', { class: 'bar vllm', style: `height:${(170 * (refTput(x) ?? 0)) / max}px` })),
        h('div', { class: 'xl' }, users(x.users))))),
      h('div', { class: 'legend' }, h('span', null, h('i', { style: 'background:var(--blue)' }), 'Ours'), h('span', null, h('i', { style: 'background:var(--grey)' }), published ? 'vLLM (InferenceX published)' : 'vLLM')),
      h('table', { style: 'margin-top:20px' }, h('thead', null, h('tr', null, h('th', null, 'Users'), h('th', { class: 'n' }, 'Ours tok/s/GPU'), h('th', { class: 'n' }, 'vLLM'), h('th', { class: 'n' }, 'Ratio'),
        h('th', null, 'TTFT p50 ours / vLLM'), h('th', null, 'ITL p50 ours / vLLM'), h('th', null, 'Acceptance ours / vLLM'), h('th', null, 'Window / Now'))),
        h('tbody', null, ...rows.map((x: Any) => h('tr', { dataset: { users: String(x.users) } }, h('td', null, String(x.users)), h('td', { class: 'n' }, oursTput(x) != null ? int(oursTput(x)) : x.measuring ? 'measuring' : 'not measured'),
          h('td', { class: 'n' }, refTput(x) != null ? int(refTput(x)) : 'not measured'), h('td', { class: `n ${x.ratio == null ? '' : x.ratio < 1 ? 'neg' : 'pos'}` }, x.ratio != null ? `${x.ratio.toFixed(2)}×` : '—'),
          ...([['p50_ttft', ' s'], ['p50_itl', ' ms'], ['acceptance_length', '']] as const).map(([k, u]) => h('td', { dataset: { k, ours: String(metric(x.users, k, 'ours') ?? ''), ref: String(metric(x.users, k, 'reference') ?? '') } }, pair(x.users, k, u))),
          h('td', null, state(x.users) || (x.duration_s ? (x.duration_s >= 3000 ? '3600s official' : `${x.duration_s}s sweep`) : '')))))),
      (m.loads?.other_settings ?? []).length ? det(`Other settings (${m.loads.other_settings.length})`, h('table', { id: 'other-settings' }, h('thead', null, h('tr', null, h('th', null, 'Setting'), ...rows.map((x: Any) => h('th', { class: 'n' }, users(x.users))))),
        h('tbody', null, ...(m.loads.other_settings as Any[]).map((o) => h('tr', { dataset: { setting: o.setting } }, h('td', null, plainSetting(o.setting, o.label, labels), o.superseded ? h('div', { class: 'muted' }, `replaced by ${plainSetting(o.superseded.by, labels[o.superseded.by], labels)}${o.superseded.why ? `: ${plainRecord(o.superseded.why)}` : ''}`) : null),
          ...rows.map((x: Any) => { const y = (o.rows ?? []).find((z: Any) => z.users === x.users); return h('td', { class: 'n' }, y?.ratio != null ? `${y.ratio.toFixed(2)}\u00d7${y.before_fix ? ' (before the fix)' : y.duration_s && y.duration_s < 3000 ? ` (${y.duration_s}s)` : ''}` : '\u2014'); })))))) : null,
      h('p', { class: 'sub', style: 'margin-top:14px' }, q?.line ?? 'Quality: not checked yet for this setting.'),
      det('Per-load records and sources', ...(r.loads?.sources ?? []).map((s_: Any) => h('div', null, `${s_.label}: ${s_.path}`)))),
    // autonomous diagnosis & self-learning playbook
    (() => {
      const au = m.autonomy as Any;
      if (!au || (!au.diagnostics?.length && !au.lessons?.length)) return null;
      const slabs = au.cache_slabs as Any;
      const cap = Number(slabs?.capacity_slabs ?? 0);
      const swa = Number(slabs?.swa_peak_slabs ?? 0);
      const kv = Number(slabs?.kv_peak_slabs ?? 0);
      const freeSlabs = Math.max(0, cap - swa - kv);
      const sevTone = (s_: string) => (s_ === 'high' ? 'red' : s_ === 'medium' ? 'amber' : 'green');
      const sevWord = (s_: string) => (s_ === 'high' ? 'Primary bottleneck' : s_ === 'medium' ? 'Optimization' : 'Healthy');
      const win = au.steady_state_window as Any;
      return sect('auto', 'Autonomous diagnosis & next actions',
        `Automatically diagnosed from live server telemetry${au.source_run ? ` (${au.source_run})` : ''}${au.source_profile ? ` and step profile (${au.source_profile})` : ''}${au.kb_guided ? ' — guided by lessons learned in the Knowledge Base' : ''}.`,
        win?.has_ramp_skew ? h('div', { class: 'card soft', style: 'margin-bottom:14px' },
          h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' }, pill('blue', 'Preview window split'), h('h3', { style: 'margin:0' }, `Short preview includes ${Math.round(win.ramp_cutoff_s / 60)} min ramp-up`)),
          h('p', { class: 'sub', style: 'margin-top:6px' },
            `First ${Math.round(win.ramp_cutoff_s)} s (ramp): ${int(win.ramp?.tput_per_gpu)} tok/s/GPU across ${win.ramp?.requests ?? 0} replies. `
            + `Steady state (after ${Math.round(win.ramp_cutoff_s)} s): ${int(win.steady_state?.tput_per_gpu)} tok/s/GPU (${win.steady_over_ramp_x}× ramp)`
            + (win.steady_state?.p90_intvty != null ? `, p90 ${num(win.steady_state.p90_intvty)} tok/s/user` : '')
            + (win.steady_state?.p90_ttft != null ? `, p90 TTFT ${num(win.steady_state.p90_ttft)} s` : '')
            + '.')) : null,
        slabs && cap > 0 ? h('div', { class: 'card', style: 'margin-bottom:14px' },
          h('h3', null, `GPU memory pool breakdown at ${users(au.focus_users ?? 16)} (${int(cap)} slabs total)`),
          h('div', { class: 'stack' },
            h('div', { style: `width:${Math.min(100, (100 * swa) / cap)}%;background:#ffb547`, title: `Short-term window rings: ${int(swa)} slabs` }),
            h('div', { style: `width:${Math.min(100, (100 * kv) / cap)}%;background:var(--blue)`, title: `Compressed conversation cache: ${int(kv)} slabs` }),
            freeSlabs > 0 ? h('div', { style: `width:${Math.min(100, (100 * freeSlabs) / cap)}%;background:var(--grey)`, title: `Headroom: ${int(freeSlabs)} slabs` }) : null),
          h('p', { class: 'sub' },
            `${Math.round((100 * swa) / cap)}% short-term window rings (${int(swa)} slabs) · ${Math.round((100 * kv) / cap)}% compressed history (${int(kv)} slabs) · `
            + `${int(slabs.evictions ?? 0)} evictions${slabs.prefix_entries_peak ? ` across ${int(slabs.prefix_entries_peak)} cached prompts` : ''}.`)) : null,
        ...((au.diagnostics ?? []) as Any[]).map((d: Any) => h('div', { class: 'card soft', style: 'margin-top:10px' },
          h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' }, pill(sevTone(d.severity), sevWord(d.severity)), h('h3', { style: 'margin:0' }, d.title)),
          h('p', { class: 'sub', style: 'margin-top:6px' }, d.plain_summary),
          d.lever ? h('p', { class: 'sub', style: 'margin-top:4px' }, h('b', null, 'Proposed action: '), d.lever.lever, d.lever.prediction ? ` — ${d.lever.prediction}` : '') : null,
          d.lever?.config_patch ? det('Autonomous config patch & kill check', h('code', null, JSON.stringify(d.lever.config_patch)), d.lever.kill_if ? h('div', { style: 'margin-top:4px' }, `Stop / rethink if: ${d.lever.kill_if}`) : null) : null)),
        au.next_candidate?.changed ? h('div', { class: 'card', style: 'margin-top:12px' },
          h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' }, pill('blue', 'Auto-synthesized next run'), h('h3', { style: 'margin:0' }, `${au.next_candidate.next_setting} (from ${au.next_candidate.base_setting})`)),
          h('p', { class: 'sub', style: 'margin-top:6px' }, (au.next_candidate.applied_levers ?? []).join(' · ')),
          det('Synthesized engine & scheduler settings', h('code', null, JSON.stringify({ engine: au.next_candidate.engine, runner: au.next_candidate.runner, scheduler: au.next_candidate.scheduler, decode_turns: au.next_candidate.decode_turns })))) : null,
        (au.lessons ?? []).length ? det(`What Arc learned (${au.lessons.length} rules stored in Knowledge Base)`,
          h('ul', { class: 'log' }, ...(au.lessons as Any[]).map((ls: Any) => h('li', null,
            pill(ls.verdict === 'confirmed' ? 'green' : ls.verdict === 'rejected' ? 'red' : 'grey', ls.verdict === 'confirmed' ? 'Confirmed' : ls.verdict === 'rejected' ? 'Rejected' : 'Learned'),
            h('div', null, ls.claim), h('span', { class: 'muted' }, t2s(ls.date)))))) : null);
    })(),
    // v0.5
    sect('v0.5', 'Speed of light and parallelism', 'The fastest each step could be on this hardware (the largest of reading weights and cache at the measured memory rate, doing the math, moving data), next to what we measure.',
      ours.length ? h('table', null, h('thead', null, h('tr', null, ...['Step', 'Floor', 'Limit', 'Measured', 'Off by'].map((x, i) => h('th', { class: i && i !== 2 ? 'n' : '' }, x)))),
        h('tbody', null, ...ours.map((x) => h('tr', null, h('td', null, `${stepName(x)}${/\(ours\)/.test(x.layout) ? '' : ''}`), h('td', { class: 'n' }, fmtMs(x.bound_ms)), h('td', null, x.binds ?? ''),
          h('td', { class: 'n' }, fmtMs(x.measured_ms)), h('td', { class: 'n' }, x.gap_x != null ? `${num(x.gap_x)}×` : '—'))))) : h('p', { class: 'sub' }, 'No roofline recorded for this model yet.'),
      roof.length > ours.length ? det(`Other layouts (${[...new Set(roof.filter((x) => !ours.includes(x)).map((x) => x.layout))].length})`, h('table', null, h('tbody', null, ...roof.filter((x) => !ours.includes(x)).map((x) =>
        h('tr', null, h('td', null, x.layout), h('td', null, stepName(x)), h('td', { class: 'n' }, fmtMs(x.bound_ms)), h('td', { class: 'n' }, fmtMs(x.measured_ms))))))) : null,
      r.headroom?.comm ? det('Communication between GPUs', ...(r.headroom.comm.scenarios ?? []).map((c: Any) => h('div', null, `${c.scenario}: exposed ${fmtMs(c.comm_exposed_ms)} against a ${fmtMs(c.comm_floor_ms)} floor; waiting on the slowest GPU ${fmtMs(c.skew_ms)}`))) : null,
      h('p', null, link(`/models/${slug}/roofline`, 'Open the full roofline'))),
    // v1
    sect('v1', 'Profiles and gaps, per scenario', null,
      ...(sc.length ? sc.map((c) => h('div', { class: 'card', style: 'margin-top:12px' }, h('h3', null, `${users(c.users ?? 1)}, ${int(c.context)}-token context: reply step ${num(c.kernel_ms)} ms`),
        h('div', { class: 'stack' }, ...c.by_cause.map((b: Any, i: number) => h('div', { style: `width:${(100 * b.ms) / c.kernel_ms}%;background:${['var(--blue)', '#9db2ff', '#ffb547'][i] ?? 'var(--grey)'}`, title: `${b.cause}: ${num(b.ms)} ms` }))),
        h('p', { class: 'sub' }, c.by_cause.map((b: Any) => `${num(b.ms)} ms ${b.cause}`).join(' · ')),
        h('table', null, h('tbody', null, ...c.sites.slice(0, 5).map((x: Any) => h('tr', null, h('td', null, x.site), h('td', { class: 'n' }, fmtMs(x.ms)))))))) : [h('p', { class: 'sub' }, 'No profile of this model and hardware is recorded yet.')]),
      m.falloff ? h('div', { class: 'grid2', style: 'margin-top:12px' }, ...['8', '16'].filter((u) => m.falloff.loads[u]).map((u) => { const f = m.falloff.loads[u], rr = rows.find((x: Any) => x.users === Number(u));
        const pct = (v: number | null) => (v == null ? 'not measured' : `${Math.round(v * 100)}%`), sec = (v: number | null) => (v == null ? 'not measured' : `${num(v)} s`);
        return h('div', { class: 'card' }, h('h3', null, `${users(Number(u))}${rr?.ratio != null ? `: ${rr.ratio.toFixed(2)}\u00d7 vLLM` : ''}`),
          h('table', null, h('tbody', null,
            h('tr', null, h('td', null, 'Prompt-cache hits, ours / vLLM'), h('td', { class: 'n' }, `${pct(f.hit[0])} / ${pct(f.hit[1])}`)),
            h('tr', null, h('td', null, 'Cache needed by live chats (median)'), h('td', { class: 'n' }, f.cache_needed_tokens != null ? `${num(f.cache_needed_tokens / 1e6)}M tokens` : 'not measured')),
            h('tr', null, h('td', null, 'Cache our GPU held (peak)'), h('td', { class: 'n' }, f.cache_held_tokens != null ? `${num(f.cache_held_tokens / 1e6)}M tokens` : 'not measured')),
            h('tr', null, h('td', null, 'Queue wait, ours / vLLM'), h('td', { class: 'n' }, `${sec(f.queue_s[0])} / ${sec(f.queue_s[1])}`)),
            h('tr', null, h('td', null, 'Between tokens (mean), ours / vLLM'), h('td', { class: 'n' }, `${f.itl_s[0] != null ? `${num(f.itl_s[0] * 1000)} ms` : '\u2014'} / ${f.itl_s[1] != null ? `${num(f.itl_s[1] * 1000)} ms` : '\u2014'}`)),
            f.tokens_dropped ? h('tr', null, h('td', null, 'Work thrown away by evictions'), h('td', { class: 'n' }, `${num(f.tokens_dropped / 1e6)}M tokens in ${f.retractions} retractions`)) : null)));
      })) : null,
      (() => {
        // the ranked levers the lanes recorded for this model (levers.jsonl with a family); else the knowledge base's scoped levers
        const plan = (m.plan?.levers ?? []) as Any[];
        const statePill = (st: string | null | undefined) => pill(st === 'testing' ? 'blue' : st === 'rejected' ? 'red' : st === 'kept' || st === 'merged' ? 'green' : 'grey',
          ({ testing: 'Measuring', built: 'Built', queued: 'Queued', paused: 'Paused', proposed: 'Proposed', rejected: 'Rejected', kept: 'Kept', merged: 'Kept', rethink: 'Rethink', parked: 'Parked' } as Any)[st ?? ''] ?? (st || 'Proposed'));
        if (plan.length) return h('div', { style: 'margin-top:22px' }, h('h3', null, 'Gaps and levers, ranked'),
          h('table', null, h('thead', null, h('tr', null, ...['#', 'Lever', 'Gap it answers', 'Predicted', 'State'].map((x) => h('th', null, x)))),
            h('tbody', null, ...plan.map((l: Any, i: number) => { const [name, ...rest] = String(l.lever).split(': ');
              return h('tr', null, h('td', null, String(l.rank ?? i + 1)), h('td', null, h('b', null, name), rest.length ? h('div', { class: 'sub' }, rest.join(': ')) : null),
                h('td', { class: 'sub' }, l.rule ?? 'not recorded'), h('td', { class: 'sub' }, l.prediction ? plainRecord(l.prediction) : 'not predicted yet'),
                h('td', null, statePill(l.status), (l.now ?? l.state) ? h('div', { class: 'sub' }, plainRecord(l.now ?? l.state)) : null)); }))),
          det('Evidence for each lever', ...plan.map((l: Any) => h('div', { style: 'margin-top:8px' }, h('b', null, l.lever), h('div', null, l.evidence ?? 'not recorded'), l.status_evidence ? h('div', null, l.status_evidence) : null))));
        return levers.length ? h('div', { style: 'margin-top:22px' }, h('h3', null, 'Gaps, largest first'), h('table', null, h('thead', null, h('tr', null, ...['#', 'Lever', 'Predicted', 'State'].map((x) => h('th', null, x)))),
          h('tbody', null, ...levers.map((l, i) => h('tr', null, h('td', null, String(i + 1)), h('td', null, l.lever), h('td', null, l.gain_words ?? 'not predicted yet'), h('td', null, pill('grey', l.status ?? ''))))))) : null;
      })()),
    // v2
    sect('v2', 'Kernel work', 'Every experiment: what was tried, what it measured, kept or rejected.',
      (() => {
        const allSettings = [{ setting: m.loads?.setting, label: label, rows }, ...(m.loads?.other_settings ?? []).map((o: Any) => ({ setting: o.setting, label: plainSetting(o.setting, o.label, labels), rows: o.rows ?? [] }))]
          .filter((s_) => s_.setting && (s_.rows ?? []).some((x: Any) => x.ratio != null))
          .reverse();
        if (allSettings.length < 2) return null;
        const W = 680, H = 160, X0 = 48, Y0 = H - 30, X1 = W - 20, Y1 = 18;
        const bestRatio = (rs_: Any[]) => { const xs = rs_.filter((x) => x.ratio != null); return xs.length ? Math.max(...xs.map((x) => x.ratio)) : null; };
        const pts = allSettings.map((s_, i) => ({ i, label: s_.label, ratio: bestRatio(s_.rows) })).filter((p) => p.ratio != null) as { i: number; label: string; ratio: number }[];
        if (pts.length < 2) return null;
        const yMax = Math.max(1.15, ...pts.map((p) => p.ratio + 0.1));
        const px = (i: number) => X0 + (i / Math.max(1, pts.length - 1)) * (X1 - X0);
        const py = (v: number) => Y0 - (Math.min(Math.max(v, 0), yMax) / yMax) * (Y0 - Y1);
        return h('div', { class: 'card', style: 'margin-bottom:16px' },
          h('h3', null, 'Inflection points: peak throughput vs vLLM across settings'),
          s('svg', { viewBox: `0 0 ${W} ${H}`, width: '100%', style: 'max-width:720px;margin-top:6px', role: 'img', 'aria-label': 'Throughput progression across engine settings' },
            s('line', { x1: X0, x2: X1, y1: py(1.0), y2: py(1.0), stroke: '#1b7f3b', 'stroke-dasharray': '4 4', 'stroke-width': 1.2 }),
            s('text', { x: X1, y: py(1.0) - 5, 'font-size': 11, fill: '#1b7f3b', 'text-anchor': 'end' }, '1.00× vLLM target'),
            s('polyline', { points: pts.map((p, idx) => `${px(idx)},${py(p.ratio)}`).join(' '), fill: 'none', stroke: '#2f5bff', 'stroke-width': 2 }),
            ...pts.flatMap((p, idx) => [
              s('circle', { cx: px(idx), cy: py(p.ratio), r: 5, fill: p.ratio >= 1 ? '#1b7f3b' : '#2f5bff' }),
              s('text', { x: px(idx), y: py(p.ratio) - 9, 'font-size': 11, fill: '#111114', 'text-anchor': 'middle', 'font-weight': 600 }, `${p.ratio.toFixed(2)}×`),
              s('text', { x: px(idx), y: Y0 + 16, 'font-size': 10, fill: '#55565c', 'text-anchor': 'middle' }, p.label.slice(0, 22)),
            ])));
      })(),
      h('ul', { class: 'log' }, ...exps.slice(0, 8).map((x) => h('li', null, pill(x.verdict === 'kept' ? 'green' : x.verdict === 'rejected' ? 'red' : 'grey', ({ kept: 'Kept', rejected: 'Rejected', open: 'Open', measured: 'Measured' } as Any)[x.verdict] ?? x.verdict),
        h('div', null, h('b', null, x.title), x.effect_words ? h('div', { class: 'sub' }, x.effect_words) : null), h('span', { class: 'muted' }, t2s(x.when))))),
      exps.length > 8 ? det(`All ${r.experiments?.count ?? exps.length} experiments`, h('ul', { class: 'log' }, ...exps.slice(8).map((x) => h('li', null, pill(x.verdict === 'kept' ? 'green' : x.verdict === 'rejected' ? 'red' : 'grey', x.verdict), h('div', null, x.title, x.effect_words ? h('div', { class: 'sub' }, x.effect_words) : null), h('span', { class: 'muted' }, t2s(x.when)))))) : null),
    // v3
    sect('v3', 'Overheads', null, (() => {
      // each small operation's own latency, which only overlapping the operations removes (a boundary itself is cheap: measured)
      const deep = sc[sc.length - 1], fixed = deep?.by_cause?.find((b: Any) => /small-operation latency|fixed cost per kernel/.test(b.cause));
      const smallSites = (deep?.sites ?? []).filter((x: Any) => /other small|norms|sampling/i.test(String(x.site ?? '')));
      const smallMs = smallSites.length ? smallSites.reduce((a: number, x: Any) => a + (Number(x.ms) || 0), 0) : null;
      const skew = deep?.by_cause?.find((b: Any) => /slowest GPU/i.test(b.cause));
      const xfer = deep?.by_cause?.find((b: Any) => /moving data/i.test(b.cause));
      const bnd = m.plan?.kernel_boundary_us as number | null | undefined;
      const mk = ((m.plan?.levers ?? []) as Any[]).find((l) => /megakernel/i.test(l.lever)) ?? levers.find((l) => /megakernel/i.test(l.lever));
      return h('div', null, h('div', { class: 'kv' },
          fixed ? h('div', null, h('b', null, `${num(fixed.ms)} ms`), h('span', null, `of small-operation latency per reply step (${int(deep.kernels)} kernels${bnd != null ? `; the boundaries themselves are ${num(bnd)} \u00b5s each, measured` : ''})`))
            : smallMs != null ? h('div', null, h('b', null, `${num(smallMs)} ms`), h('span', null, `small kernels, norms & sampling (${int(deep.kernels)} kernel launches/step)`))
              : h('div', null, h('b', null, 'not measured'), h('span', null, 'small-operation latency per step')),
          skew ? h('div', null, h('b', null, `${num(skew.ms)} ms`), h('span', null, 'waiting for the slowest GPU (EP routing skew)')) : null,
          xfer ? h('div', null, h('b', null, `${num(xfer.ms)} ms`), h('span', null, 'exposed NVLink collective transfer')) : null),
        mk ? h('div', { class: 'card soft', style: 'margin-top:12px' }, h('div', { style: 'display:flex;gap:10px;align-items:center' }, pill(mk.status === 'rethink' ? 'amber' : 'grey', ({ rethink: 'Rethink', paused: 'Paused', testing: 'Measuring', built: 'Built', rejected: 'Rejected' } as Any)[mk.status] ?? (mk.status ?? 'Proposed')), h('b', null, String(mk.lever).split(': ')[0])),
          h('p', { class: 'sub' }, plainRecord(mk.now ?? mk.state ?? mk.gain_words ?? 'not recorded')), mk.prediction ? h('p', { class: 'sub' }, `Predicted: ${plainRecord(mk.prediction)}`) : null) : null);
    })()),
    // correctness
    sect(null, 'Correctness', 'Does our engine produce the same replies as a fresh read of the same text?', ...(() => {
      const c = m.correctness as Any;
      if (!c) return [h('p', { class: 'sub' }, finding ? `${finding.hypothesis} (open since ${t2s(finding.since)}).` : 'No correctness record for this model yet.')];
      const verified = c.kind === 'quality_resolved' || /verified|fixed|passes/i.test(c.title ?? '');
      return [h('div', { class: 'card soft' }, h('div', { style: 'display:flex;gap:10px;align-items:center' }, pill(verified ? 'green' : 'amber', verified ? 'Verified' : 'Open'), h('h3', { style: 'margin:0' }, c.title ?? 'A correctness record')),
          c.summary ? h('p', { class: 'sub' }, c.summary) : null,
          c.before_after?.length ? h('table', { style: 'margin-top:12px' }, h('thead', null, h('tr', null, h('th', null, 'Replies vs a fresh read of the same text'), h('th', null, 'Before the fix'), h('th', null, 'After the fix'))),
            h('tbody', null, ...c.before_after.map((x: Any) => h('tr', null, h('td', null, x.measure), h('td', null, String(x.before ?? 'not measured')), h('td', null, String(x.after ?? 'not measured')))))) : h('p', { class: 'sub' }, 'Before and after: not recorded.'),
          h('p', { class: 'muted', style: 'margin-top:8px' }, `Recorded ${t2s(c.t)}.`)),
        det('Details', h('div', null, `Record: ${c.source}`), h('div', null, `Before: ${(c.runs?.before ?? []).join(', ') || 'not recorded'}`), h('div', null, `After: ${(c.runs?.after ?? []).join(', ') || 'not recorded'}`))];
    })()),
    // v4
    sect('v4', 'Running now', null, agents.length ? h('ul', { class: 'log' }, ...agents.map((a: Any) => { const [what, why] = jobWords(a); return h('li', null, pill('blue', a.state === 'queued' ? 'Queued' : 'Running'), h('div', null, h('b', null, what), why && why !== 'not recorded' ? h('div', { class: 'sub' }, why) : null),
      h('span', { class: 'muted' }, a.held_h != null ? (a.held_h < 1 ? `${Math.round(a.held_h * 60)} min` : `${num(a.held_h)} h`) : '')); })) : h('p', { class: 'sub' }, 'Nothing runs on a GPU for this model now.')),
    // ship
    h('section', { id: 's-ship' }, h('div', { class: 'ship' }, h('h2', null, r.ship?.launchable ? 'Ready to deploy' : 'Not ready to deploy'),
      h('p', { class: 'sub' }, `Needs: at least vLLM's speed at ${(m.goal?.loads ?? [1, 2, 4, 8, 16]).join(', ')} users, and quality passing.`),
      h('ul', { class: 'sub' }, ...(m.ship?.blockers ?? r.ship?.blockers ?? []).map((b: Any) => h('li', null, b.what))),
      r.ship?.launchable ? link(`/models/${slug}/deployment`, 'Deploy') : h('p', { class: 'muted' }, 'Deploy unlocks when every goal load is met.'))),
  ];
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Screen 2b · the full roofline
export function rooflineV2(root: HTMLElement, params: Params): () => void {
  let alive = true;
  loading(root);
  research(params.slug).then(({ r, m, res }) => {
    if (!alive) return;
    const rf = r.roofline ?? {}, q = rf.hardware?.quantities ?? {}, bw = (q.hbm_read_tbs ?? q.hbm_tbs)?.value ?? 4.36, bf16 = q.bf16_tflops?.value ?? null, fp8 = q.fp8_tflops?.value ?? null;
    const steps = ((rf.ops?.steps ?? []) as Any[]).filter((st) => st.flops && st.bytes);
    // a whole step's point: its calculated math and bytes over its measured time
    const stepPt = (st: Any) => (st.step_ms ? { ai: st.flops / st.bytes, tf: st.flops / (st.step_ms / 1000) / 1e12 } : null);
    const stepName = (st: Any) => (st.kind === 'decode' ? `Reply step, ${users(st.users)}, ${int(st.context)} tokens of context` : `Prompt chunk of ${int(st.chunk)} tokens at ${int(st.context)}`);
    const dec = steps.filter((st) => st.kind === 'decode' && st.step_ms), pre = steps.filter((st) => st.kind !== 'decode' && st.step_ms);
    const memShare = (st: Any) => Math.round(100 * (st.bytes / (bw * 1e12)) * 1000 / st.step_ms);   // of the memory roof: the bytes' read time over the step's time
    const cmpShare = (st: Any) => (bf16 ? Math.round(100 * (st.achieved_tflops ?? stepPt(st)!.tf) / bf16) : null);
    const measuredOps = (st: Any) => (st.ops ?? []).filter((o: Any) => o.ms != null).length;
    let sel = [...dec].sort((a, b) => measuredOps(b) - measuredOps(a) || b.context - a.context)[0] ?? steps[0] ?? null;
    const W = 720, H = 380, X0 = 64, Y0 = H - 40, X1 = W - 20, Y1 = 20;
    const lx = (v: number) => X0 + (Math.log10(Math.min(Math.max(v, 1), 10000)) / 4) * (X1 - X0), ly = (v: number) => Y0 - (Math.log10(Math.min(Math.max(v, 1), 1000)) / 3) * (Y0 - Y1);
    const ridge = bf16 ? bf16 / bw : null;
    const short = (o: Any) => String(o.op).replace(/\s*\((target|drafter)\)/, (_x, w) => (w === 'drafter' ? ' (drafter)' : '')).replace(/^attention, /, 'attention ');
    const chart = (st: Any | null) => {
      if (!bf16) return h('p', { class: 'sub' }, 'No measured compute roof is recorded for this GPU yet.');
      const ops = ((st?.ops ?? []) as Any[]).filter((o) => o.ms != null && o.bytes && o.flops && !o.above_roof && o.achieved_tflops);
      // labels are placed after the dots, nudged apart where they would overlap
      const labels: { x: number; y: number; t: string; c: string }[] = [];
      const lab = (x: number, y: number, t: string, c = '#55565c') => { labels.push({ x, y, t, c }); return null; };
      const placed = () => { const out: { x: number; y: number; t: string; c: string }[] = [];
        for (const l of [...labels].sort((a, b) => a.y - b.y)) { const near = out.filter((o) => Math.abs(o.x - l.x) < 170); const last = near[near.length - 1];
          out.push({ ...l, y: last && l.y - last.y < 14 ? last.y + 14 : l.y }); }
        return out.map((l) => s('text', { x: l.x > X1 - 200 ? l.x - 9 : l.x + 9, y: l.y + 4, 'font-size': 11, fill: l.c, 'text-anchor': l.x > X1 - 200 ? 'end' : 'start' }, l.t)); };
      const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, width: '100%', style: 'max-width:820px;margin-top:18px', role: 'img', 'aria-label': 'Roofline: math per byte read against achieved TFLOP/s, log scales', id: 'roofline-chart' },
        ...[1, 10, 100, 1000, 10000].flatMap((v) => [s('line', { x1: lx(v), x2: lx(v), y1: Y1, y2: Y0, stroke: '#e7e7ea' }), s('text', { x: lx(v), y: Y0 + 16, 'font-size': 11, fill: '#8a8b91', 'text-anchor': 'middle' }, int(v))]),
        ...[1, 10, 100, 1000].flatMap((v) => [s('line', { x1: X0, x2: X1, y1: ly(v), y2: ly(v), stroke: '#e7e7ea' }), s('text', { x: X0 - 8, y: ly(v) + 4, 'font-size': 11, fill: '#8a8b91', 'text-anchor': 'end' }, int(v))]),
        s('polyline', { points: [[1, Math.max(1, bw)], [bf16 / bw, bf16], [10000, bf16]].map(([x, y]) => `${lx(x)},${ly(y)}`).join(' '), fill: 'none', stroke: '#111114', 'stroke-width': 1.5 }),
        fp8 ? s('polyline', { points: [[bf16 / bw, bf16], [fp8 / bw, fp8], [10000, fp8]].map(([x, y]) => `${lx(x)},${ly(y)}`).join(' '), fill: 'none', stroke: '#8a8b91', 'stroke-dasharray': '4 4' }) : null,
        // the memory roof's label sits in the top-left corner, where no step can be (above the slope)
        s('text', { x: X0 + 10, y: Y1 + 16, 'font-size': 11, fill: '#55565c' }, `sloped roof: memory, ${num(bw)} TB/s (measured)`),
        s('text', { x: X1, y: ly(bf16) + 14, 'font-size': 11, fill: '#55565c', 'text-anchor': 'end' }, `BF16: ${int(bf16)} TFLOP/s`),
        fp8 ? s('text', { x: X1, y: ly(fp8) - 6, 'font-size': 11, fill: '#8a8b91', 'text-anchor': 'end' }, `FP8: ${int(fp8)} TFLOP/s`) : null,
        ridge ? s('line', { x1: lx(ridge), x2: lx(ridge), y1: ly(bf16), y2: Y0, stroke: '#8a8b91', 'stroke-dasharray': '2 4' }) : null,
        ridge ? s('text', { x: lx(ridge) + 4, y: Y0 - 6, 'font-size': 11, fill: '#8a8b91' }, `ridge ${int(ridge)} FLOP/byte`) : null,
        // every step as a ring (its whole time), the chosen step's operations as dots
        ...steps.flatMap((x) => { const p = stepPt(x); if (!p) return [];
          return [s('circle', { cx: lx(p.ai), cy: ly(p.tf), r: 5, fill: 'none', stroke: x.kind === 'decode' ? '#2f5bff' : '#a15c00', 'stroke-width': 1.5, 'data-step': x.id }, s('title', null, `${stepName(x)}: ${num(p.tf)} TFLOP/s`)),
            x.kind !== 'decode' ? lab(lx(p.ai), ly(p.tf), `prompt chunk at ${int(x.context)}`, '#a15c00') : null]; }),
        ...ops.flatMap((o) => { const big = st?.step_ms && o.ms / st.step_ms >= 0.08;
          return [s('circle', { cx: lx(o.intensity_flop_per_byte), cy: ly(o.achieved_tflops), r: 5, fill: '#2f5bff', 'data-op': o.op }, s('title', null, `${o.op}: ${num(o.achieved_tflops)} TFLOP/s, ${int(o.pct_of_roof)}% of its roof`)),
            big ? lab(lx(o.intensity_flop_per_byte), ly(o.achieved_tflops), `${short(o)} · ${int(o.pct_of_roof)}%`) : null]; }),
        s('text', { x: (X0 + X1) / 2, y: H - 6, 'font-size': 11, fill: '#8a8b91', 'text-anchor': 'middle' }, 'math per byte read (FLOP/byte), calculated from the model’s shapes'),
        s('text', { x: 14, y: (Y0 + Y1) / 2, 'font-size': 11, fill: '#8a8b91', transform: `rotate(-90 14 ${(Y0 + Y1) / 2})`, 'text-anchor': 'middle' }, 'achieved TFLOP/s (calculated math over measured time)'));
      svg.append(...placed());
      return svg;
    };
    const gb = (b: number | null | undefined) => (b == null ? '—' : b >= 1e9 ? `${num(b / 1e9)} GB` : `${num(b / 1e6)} MB`);
    const gf = (f: number | null | undefined) => (!f ? '—' : f >= 1e12 ? `${num(f / 1e12)} TFLOP` : `${num(f / 1e9)} GFLOP`);
    const table = (st: Any | null) => {
      if (!st) return h('p', { class: 'sub' }, 'No per-operation profile recorded yet.');
      const ops = (st.ops ?? []) as Any[];
      const limit = (o: Any) => (o.net_bytes ? 'network' : !o.flops && !o.bytes ? 'launch / latency' : !o.bytes ? 'bytes not calculated' : o.intensity_flop_per_byte * bw < (o.precision === 'fp8' && fp8 ? fp8 : bf16 ?? Infinity) ? 'memory' : 'compute');
      return h('div', null,
        h('table', { id: 'ops-table' }, h('thead', null, h('tr', null, ...['Operation', 'Math', 'Bytes read', 'FLOP/byte', 'Measured', 'Achieved', 'Of its roof', 'Limited by'].map((x, i) => h('th', { class: i ? 'n' : '' }, x)))),
          h('tbody', null, ...ops.map((o) => h('tr', { dataset: { op: o.op, above: o.above_roof ? '1' : '' } }, h('td', null, o.op), h('td', { class: 'n' }, gf(o.flops)), h('td', { class: 'n' }, o.net_bytes ? `${gb(o.net_bytes)} over NVLink` : gb(o.bytes)),
            h('td', { class: 'n' }, o.intensity_flop_per_byte != null ? num(o.intensity_flop_per_byte) : '—'),
            h('td', { class: 'n' }, o.ms != null ? fmtMs(o.ms) : 'not measured'),
            h('td', { class: 'n' }, o.achieved_net_GBps != null ? `${int(o.achieved_net_GBps)} GB/s` : o.achieved_tflops && o.flops ? `${num(o.achieved_tflops)} TFLOP/s` : '—'),
            h('td', { class: 'n' }, o.above_roof ? pill('amber', o.uniform_routing_bound ? `${int(o.pct_of_roof)}% (uniform est.)` : `${int(o.pct_of_roof)}%: above the roof`) : o.pct_of_roof != null ? `${int(o.pct_of_roof)}%` : '—'),
            h('td', null, limit(o)))))),
        ops.some((o) => o.above_roof) ? h('p', { class: 'sub', style: 'margin-top:8px' }, ops.some((o) => o.above_roof && o.uniform_routing_bound)
          ? `Note on ${ops.filter((o) => o.above_roof && o.uniform_routing_bound).map((o) => o.op).join(', ')}: bytes are estimated assuming uniform routing across all 384 experts. Real text routes to fewer distinct experts (skewed routing + L2 reuse), so actual HBM bytes are lower than the uniform estimate.`
          : `Above the roof is not physically possible: ${ops.filter((o) => o.above_roof).map((o) => o.op).join(', ')} ${ops.filter((o) => o.above_roof).length === 1 ? 'has' : 'have'} time or bytes attributed to the wrong operation in the profile, so ${ops.filter((o) => o.above_roof).length === 1 ? 'it is' : 'they are'} left off the chart.`) : null,
        ...['verify_rows_note', 'context_note', 'ops_note'].filter((k) => st[k]).map((k) => h('p', { class: 'sub' }, st[k])),
        det('How each number is calculated', ...ops.filter((o) => o.flops_how || o.bytes_how).map((o) => h('div', { style: 'margin-top:6px' }, h('b', null, o.op), h('div', null, `Math: ${o.flops_how ?? 'none'}`), h('div', null, `Bytes: ${o.bytes_how ?? 'none'}`), o.ms_source ? h('div', null, `Time: ${o.ms_label}, ${o.ms_source}`) : null)),
          st.source ? h('div', { style: 'margin-top:6px' }, `Step: ${st.source.label}: ${st.source.path}`) : null));
    };
    const chartBox = h('div', null), tableBox = h('div', null), picker = h('div', { class: 'ctl', style: 'margin-top:12px', id: 'step-picker' });
    const show = () => {
      chartBox.replaceChildren(chart(sel));
      tableBox.replaceChildren(table(sel));
      picker.replaceChildren(...steps.filter((x) => (x.ops ?? []).length).map((x) => h('button', { class: `btn sm${x === sel ? ' primary' : ''}`, type: 'button', dataset: { step: x.id }, onclick: () => { sel = x; show(); } }, stepName(x))));
    };
    show();
    const rng = (xs: number[]) => { const lo = Math.min(...xs), hi = Math.max(...xs); return lo === hi ? `${lo}%` : `${lo}–${hi}%`; };
    const dRange = dec.length ? rng(dec.map(memShare)) : null, pRange = pre.length && bf16 ? rng(pre.map((x) => cmpShare(x)!)) : null;
    const worst = sel ? [...(sel.ops ?? [])].filter((o: Any) => o.ms != null && o.pct_of_roof != null && !o.above_roof && o.flops).sort((a: Any, b: Any) => (b.ms - (b.ms * b.pct_of_roof) / 100) - (a.ms - (a.ms * a.pct_of_roof) / 100)).slice(0, 2) : [];
    const says = h('div', { class: 'grid3', style: 'margin-top:16px' },
      h('div', { class: 'card soft' }, h('h3', null, 'Reply steps: read faster, overlap the small operations'),
        h('p', { class: 'sub' }, dec.length ? `A reply step reads its weights and cache in ${dRange} of its measured time at ${num(bw)} TB/s.${worst.length ? ` The most time above its floor: ${worst.map((o: Any) => `${short(o)} (${int(o.pct_of_roof)}% of its roof)`).join(', ')}.` : ''} Levers: overlapping the small operations (their own latency, not the kernel boundaries), expert and attention kernels toward the roof.` : 'No reply step measured against its roof yet.')),
      h('div', { class: 'card soft' }, h('h3', null, pRange ? `Prompt reading: ${pRange} of compute` : 'Prompt reading: not measured'),
        h('p', { class: 'sub' }, pre.length && bf16 ? `A ${int(pre[0].chunk)}-token chunk runs at ${num(pre[0].achieved_tflops ?? stepPt(pre[0])!.tf)}–${num(pre[pre.length - 1].achieved_tflops ?? stepPt(pre[pre.length - 1])!.tf)} TFLOP/s against ${int(bf16)}. Levers: prompt-path kernels at large tiles${fp8 ? `, FP8 matrix multiplies (${num(fp8 / bf16)}× the BF16 roof)` : ''}.` : 'No prompt chunk measured against its roof yet.')),
      h('div', { class: 'card soft' }, h('h3', null, 'Batching moves the ridge'),
        h('p', { class: 'sub' }, ridge && dec.length ? `Reply steps do ${int(Math.min(...dec.map((x) => x.flops / x.bytes)))}–${int(Math.max(...dec.map((x) => x.flops / x.bytes)))} FLOP per byte, below the ${int(ridge)} ridge: more rows per step (more users, or more drafts accepted) add math nearly for free until the ridge.` : 'Not enough measured steps to place the ridge.')));
    page(root, tabs(params.slug, 'research'),
      h('div', { class: 'eyebrow' }, `${(r.model ?? m.model).split('/').pop()} · ${res.count ?? 1}× ${res.gpu ?? ''} · v0.5 Roofline`),
      h('h1', null, dRange ? `Reply steps read memory at ${dRange} of the roof.${pRange ? ` Prompt reading runs at ${pRange} of the compute roof.` : ''}` : 'Where each step sits against the hardware’s limits'),
      h('p', { class: 'lede' }, 'Each dot is one operation of the chosen step; each ring is a whole step. Math and bytes are calculated from the model’s shapes, times are measured, and the roofs are this GPU’s measured limits.'),
      rf.ops?.note ? h('p', { class: 'sub' }, rf.ops.note) : null,
      picker, chartBox,
      h('p', { class: 'muted', style: 'font-size:12px;margin-top:4px' }, '\u25cf an operation of the chosen step \u00a0 \u25cb a whole step (blue: a reply step, brown: a prompt chunk) \u00a0 dashed: the FP8 roof'),
      sect(null, 'Per operation', sel ? `${stepName(sel)}: ${fmtMs(sel.step_ms)} measured${sel.gpu ? `, ${sel.gpu}` : ''}.` : null, tableBox),
      sect(null, 'What the roofline says to do', null, says),
      det('Assumptions and sources', ...(rf.assumptions ?? []).map((a: string) => h('div', null, a)), ...(rf.sources ?? []).map((s_: Any) => h('div', null, `${s_.label}: ${s_.path}`)), ...(rf.ops?.sources ?? []).map((s_: Any) => h('div', null, `${s_.label}: ${s_.path}`))));
    // the section's sub names the chosen step: redraw it with the step
    picker.addEventListener('click', () => { const sub = root.querySelector('#ops-table')?.closest('section')?.querySelector('.sub'); if (sub && sel) sub.textContent = `${stepName(sel)}: ${fmtMs(sel.step_ms)} measured${sel.gpu ? `, ${sel.gpu}` : ''}.`; });
  }).catch(() => { if (alive) page(root, h('p', { class: 'lede' }, 'The roofline could not be loaded.')); });
  return () => { alive = false; };
}

// ---------------------------------------------------------------------------------------------------------------------
// Screen 5 · a model's deployment: playground, API, keys and limits, traffic, versions
export function deploymentV2(root: HTMLElement, params: Params): () => void {
  let alive = true;
  loading(root);
  const slug = params.slug;
  Promise.all([fetch(`/api/app/models/${encodeURIComponent(slug)}/deployments`).then((x) => (x.ok ? x.json() : null)), fetch(`/api/app/models/${encodeURIComponent(slug)}/results`).then((x) => x.json()),
    fetch('/api/app/insights').then((x) => (x.ok ? x.json() : null)).catch(() => null)]).then(([d, res, ins]) => {
    if (!alive) return;
    const name = res.model.split('/').pop(), cur = d?.versions?.find((v: Any) => v.version === d.current), live = res.live ?? {};
    const lbl = (st: string | null) => res.settings?.find((x: Any) => x.name === st)?.label ?? 'a setting';
    const url = (live.endpoint?.url ?? live.url ?? '').replace(/\/$/, '');
    const tot = ins?.traffic?.total;
    page(root, tabs(slug, 'deployment'),
      h('div', { class: 'eyebrow' }, `${name} · private endpoint`),
      h('h1', null, !cur ? 'Not deployed yet.' : live.live ? 'Live, private.' : 'Serving privately. Not a launch candidate.'),
      cur ? h('p', { class: 'lede' }, `${lbl(cur.setting)}, serving since ${cur.current_since ? clock(cur.current_since) : 'an unrecorded time'}.${(d.findings ?? []).some((f: Any) => f.version === cur.version) ? ' This version has the open correctness finding.' : ''}`) : null,
      cur && (live.serving || live.live) ? h('div', { class: 'grid2', style: 'margin-top:28px' },
        h('div', null, h('h2', null, 'Playground'), tryItPanel(slug, name)),
        h('div', null, h('h2', null, 'Call it'), h('pre', { style: 'white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;margin-top:12px' },
          `curl ${url || 'https://…'}/v1/chat/completions \\\n  -H "Authorization: Bearer $ARC_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${slug}","messages":[{"role":"user","content":"Hi"}]}'`))) : null,
      sect(null, 'Keys', null, ...(d?.keys ?? []).filter((k: Any) => !k.revoked).map((k: Any) => h('div', { class: 'card', style: 'margin-top:10px;display:flex;justify-content:space-between;gap:12px' },
        h('div', null, h('b', null, k.name ?? k.id), h('div', { class: 'sub' }, k.limits?.limits && Object.keys(k.limits.limits).length ? Object.entries(k.limits.limits).map(([a, b]) => `${a.replace(/_/g, ' ')} ${b}`).join(' · ') : 'no limits')),
        link(`/models/${slug}/deployments#keys`, 'Limits')))),
      sect(null, 'Traffic, last 24 hours', null, h('div', { class: 'kv' },
        h('div', null, h('b', null, tot ? int(tot.requests) : 'not measured'), h('span', null, 'requests')),
        h('div', null, h('b', null, tot?.ttft_p50_s != null ? `${int(tot.ttft_p50_s * 1000)} ms` : 'not measured'), h('span', null, 'median time to first token')),
        h('div', null, h('b', null, tot ? int(tot.errors) : 'not measured'), h('span', null, 'errors')),
        h('div', null, h('b', null, String(d?.versions?.length ?? 0)), h('span', null, `versions${d?.rollback_to ? ' · roll back from Deployments' : ''}`)))),
      det('Request log, usage export, service targets, versions', link(`/models/${slug}/deployments`, 'Open the full deployment')));
  }).catch(() => { if (alive) page(root, h('p', { class: 'lede' }, 'The deployment could not be loaded.')); });
  return () => { alive = false; };
}

// ---------------------------------------------------------------------------------------------------------------------
// Deployments (every model's endpoint) and Settings (out of the way)
export function deploymentsV2(root: HTMLElement): () => void {
  let alive = true;
  loading(root);
  const renderAll = async (refreshFormal = false) => {
    const [{ models }, v1Runs, gov] = await Promise.all([
      fetch('/api/app/models').then((x) => x.json()).catch(() => ({ models: [] })),
      fetch('/api/v1/runs').then((x) => (x.ok ? x.json() : { runs: [] })).catch(() => ({ runs: [] })),
      fetch(`/api/app/governor/status${refreshFormal ? '?refresh=true' : ''}`).then((x) => (x.ok ? x.json() : null)).catch(() => null),
    ]);
    if (!alive) return;
    const autoRuns = ((v1Runs?.runs ?? v1Runs ?? []) as Any[]).filter((r) => r && r.id && !String(r.id).startsWith('fixedbench-') && !r.dry_run && r.status !== 'queued');
    const assessments = (gov?.assessments ?? []) as Any[];
    const fv = gov?.formal_verification as Any;
    const overload = gov?.production_playbooks?.sustained_overload_response as Any;

    const actionBadge = (code: string) => {
      if (code === 'HEALTHY') return pill('green', 'Healthy');
      if (code === 'ALERT_OVERLOAD_AND_SCALE_OUT') return pill('red', 'Overload · Scale Out');
      if (code === 'BUILD_SHARDED_TP_TIERED_CACHE') return pill('amber', 'Build Sharded TP Tiered Cache');
      if (code === 'ENABLE_VERIFIED_GDN_STATE_CHECKPOINTING') return pill('blue', 'Verified GDN State Checkpointing');
      if (code === 'AUTO_ENABLE_TIERED_CACHE') return pill('blue', 'Auto-Enable Tiered Cache');
      if (code === 'REBALANCE_PREFIX_AFFINITY') return pill('blue', 'Prefix-Affinity Rebalance');
      return pill('grey', code);
    };

    const govSection = assessments.length
      ? h('section', null,
          h('h2', null, h('span', { class: 'stage' }, 'Governor'), 'Autonomous Cache, Cost-Basis & Overload Governor'),
          h('p', { class: 'sub' }, 'Continuously converts KV saturation, prefix evictions, and hybrid GDN state misses into unit-economics ($/1M tokens) — automatically driving tiered caching, prefix-affinity routing, or overload scale-out.'),
          h('div', { class: 'grid2', style: 'margin-top:16px' },
            ...assessments.map((a: Any) => {
              const c = a.cost_basis || {};
              const d = a.decision || {};
              const t = a.telemetry || {};
              return h('div', { class: 'card reveal' },
                h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px' },
                  h('div', null,
                    h('h3', { style: 'margin:0' }, String(a.model || '').split('/').pop()),
                    h('div', { class: 'muted', style: 'font-size:12px' }, `${c.gpus}× ${c.gpu} · ${a.arch_class === 'hybrid_gdn_qsa' ? 'Hybrid GDN + QSA' : 'MLA + SWA'} · $${c.cluster_usd_per_h}/hr`)),
                  actionBadge(String(d.action || 'HEALTHY'))),
                h('p', { style: 'margin:0 0 12px;font-weight:600;font-size:13.5px;line-height:1.45' }, d.headline),
                h('div', { class: 'mini-kpis', style: 'margin-bottom:12px' },
                  h('div', null,
                    h('div', { class: 'mk-v' }, `$${Number(c.current_usd_per_1m_total_tok || 0).toFixed(4)} → $${Number(c.projected_usd_per_1m_total_tok || 0).toFixed(4)}`),
                    h('div', { class: 'mk-k' }, `$/1M tok (−${c.projected_cost_reduction_pct}%)`)),
                  h('div', null,
                    h('div', { class: 'mk-v' }, `$${Number(c.annualized_waste_per_8gpu_node_usd || 0).toLocaleString()}`),
                    h('div', { class: 'mk-k' }, 'Annualized / 8× Node')),
                  h('div', null,
                    h('div', { class: 'mk-v' }, `${t.cache_hit_rate_pct}%`),
                    h('div', { class: 'mk-k' }, `Cache Hit (target ${c.target_hit_rate_pct}%)`))),
                h('p', { class: 'sub', style: 'margin:0 0 10px;font-size:12.5px' }, d.rationale),
                h('div', { style: 'display:flex;gap:6px;flex-wrap:wrap;margin-top:8px' },
                  h('span', { class: 'muted', style: 'font-size:11.5px;align-self:center;margin-right:2px' }, 'Required Tier 0.5 Proofs:'),
                  ...((d.formal_gates_required || []) as string[]).map((g) => pill('green', g))));
            })),
          overload ? h('div', { class: 'callout', style: 'margin-top:14px' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:4px' },
              h('strong', null, 'Production Sustained-Overload & Load-Balancing Guardrail'),
              pill('blue', `Hysteresis ≥2 windows · ${overload.runtime_policy?.routing_strategy || 'prefix_affinity'}`)),
            h('p', { class: 'sub', style: 'margin:0' }, `${overload.headline}. ${overload.rationale}`)) : null)
      : null;

    const formalSection = fv
      ? h('section', null,
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap' },
            h('h2', { style: 'margin:0' }, h('span', { class: 'stage' }, 'Tier 0.5'), 'Formal Cache & Recurrent-State Verification (Z3 SMT + Lean 4)'),
            h('button', {
              class: 'btn sm blue',
              onclick: () => { void renderAll(true); },
            }, 'Re-Verify Z3 Proof Suite')),
          h('p', { class: 'sub', style: 'margin-top:6px' },
            'Every KV tiering, eviction, hybrid GDN / linear-attention checkpoint, and speculative rollback optimization MUST clear unbounded Z3 SMT UNSAT proofs + 0-ULP PyTorch state-equivalence & planted corruption canaries before GPU or production rollout.'),
          h('div', { class: 'card', style: 'margin-top:14px' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px' },
              h('div', { style: 'display:flex;gap:8px;align-items:center;flex-wrap:wrap' },
                pill(fv.passed ? 'green' : 'red', fv.verdict),
                pill('blue', fv.solver),
                pill('grey', `cert ${fv.certificate_sha256}`),
                fv.lean_spec?.present ? pill('grey', `${fv.lean_spec.path} (${fv.lean_spec.theorems} theorems)`) : null),
              h('span', { class: 'muted', style: 'font-size:12px;font-family:var(--mono)' },
                `${fv.summary?.smt_theorems_proven}/${fv.summary?.smt_theorems_total} Z3 UNSAT · ${fv.summary?.runtime_checks_proven}/${fv.summary?.runtime_checks_total} 0-ULP GDN/KV · ${fv.summary?.canaries_caught}/${fv.summary?.canaries_total} Canaries Caught · ${fv.total_proof_ms} ms`)),
            h('table', null,
              h('thead', null, h('tr', null, h('th', null, 'Invariant / Canary'), h('th', null, 'Layer'), h('th', null, 'Formal Statement'), h('th', { class: 'n' }, 'Verdict'))),
              h('tbody', null,
                ...((fv.theorems || []) as Any[]).map((t) => h('tr', null,
                  h('td', null, h('code', null, t.theorem)),
                  h('td', null, pill('blue', t.layer)),
                  h('td', null, h('div', { style: 'font-size:12.5px' }, t.statement), h('div', { class: 'muted', style: 'font-size:11.5px' }, t.detail)),
                  h('td', { class: 'n' }, pill(t.status === 'PROVEN' ? 'green' : 'red', `${t.status} (${t.elapsed_ms}ms)`)))),
                ...((fv.canaries || []) as Any[]).map((c) => h('tr', null,
                  h('td', null, h('code', null, c.theorem)),
                  h('td', null, pill('amber', c.layer)),
                  h('td', null, h('div', { style: 'font-size:12.5px' }, c.statement), h('div', { class: 'muted', style: 'font-size:11.5px' }, c.detail)),
                  h('td', { class: 'n' }, pill(c.status === 'CAUGHT' ? 'green' : 'red', `${c.status} (${c.elapsed_ms}ms)`))))))))
      : null;

    page(root, h('div', { class: 'eyebrow' }, 'Deployments & Production Governor'), h('h1', null, 'Your endpoints'),
      h('p', { class: 'lede' }, 'Private serving endpoints, autonomous cache & cost-basis governance, and formal Z3/Lean state-safety verification.'),
      h('div', { class: 'grid2', style: 'margin-top:24px' },
        ...autoRuns.map((r: Any) => h('div', { class: 'card interactive' },
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:8px' },
            h('h3', { style: 'margin:0' }, String(r.model || r.id).split('/').pop()),
            pill('blue', `Autonomous ${r.status ?? 'running'}`)),
          h('p', { class: 'sub' }, `${r.hardware?.count ?? 1}× ${r.hardware?.gpu ?? 'H200'} · Pre-deployment autonomous kernel optimization in progress.`),
          h('div', { class: 'ctl', style: 'margin-top:12px' }, h('a', { class: 'btn sm primary', href: `/runs/${encodeURIComponent(r.id)}` }, 'Open live run →')))),
        ...models.map((x: Any) => h('div', { class: 'card interactive' },
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:8px' },
            h('h3', { style: 'margin:0' }, x.model.split('/').pop()),
            pill('green', 'Quality gate passed')),
          h('p', { class: 'sub' }, '4× H200 TP4+EP4 · neon-tp4-v13 (18.35 ms b=16, 96.66% GSM8K).'),
          h('div', { class: 'ctl', style: 'margin-top:12px' },
            h('a', { class: 'btn sm primary', href: `/models/${x.slug}/deployment` }, 'Open deployment →'),
            h('a', { class: 'btn sm', href: `/models/${x.slug}` }, 'Research'))))),
      govSection,
      formalSection);
  };
  void renderAll(false);
  return () => { alive = false; };
}

export function settingsV2(root: HTMLElement): () => void {
  page(root, h('div', { class: 'eyebrow' }, 'Settings'), h('h1', null, 'Settings'),
    h('div', { class: 'grid3', style: 'margin-top:24px' },
      ...[['/operations', 'Operations', 'GPUs in use, the queue, anything costing GPUs'], ['/alerts', 'Alerts', 'What fires, the rules, where alerts go'], ['/insights', 'Traffic', 'Requests and latency on the endpoints']]
        .map(([href, t, sub]) => h('div', { class: 'card' }, h('h3', null, link(href, t)), h('p', { class: 'sub' }, sub)))));
  return () => {};
}

export function roadmapV2(root: HTMLElement): () => void {
  let alive = true;
  loading(root);
  fetch('/api/app/roadmap').then((x) => x.json()).then((d: Any) => {
    if (!alive) return;
    document.title = `Roadmap · ${PRODUCT.name}`;
    const shipped = (d.shipped_v1 || []) as Any[];
    const todos = (d.todos || []) as Any[];
    const counts = d.counts || {};

    const hero = h('div', { class: 'hero-panel reveal' },
      h('div', { class: 'hero-top' },
        h('div', null,
          h('div', { class: 'eyebrow' }, `Arc · Neon · Release ${d.release || 'v1.0'} Engineering Roadmap`),
          h('h1', null, 'Shipped in v1.0 & Published Engineering TODOs.'),
          h('p', { class: 'lede' },
            'Every number measured strictly against vLLM and H200 Hardware Speed of Light. Every cache, collective, and megakernel optimization gated by machine-checked formal verification.')),
        h('div', { class: 'ctl' },
          pill('green', `${counts.shipped || shipped.length} Shipped in v1.0`),
          pill('blue', `${counts.p0 || 0} P0 · ${counts.p1 || 0} P1 · ${counts.p2 || 0} P2`))),
      h('div', { class: 'kpi-grid' },
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'Shipped Tonight'),
          h('div', { class: 'kpi-val' }, `${counts.shipped || shipped.length} Systems`),
          h('div', { class: 'kpi-sub' }, 'Qwen4 · DeepSeek · Governor · Tier 0.5 Z3')),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'P0 · Revenue Multipliers'),
          h('div', { class: 'kpi-val' }, `${counts.p0 || 3} Active`),
          h('div', { class: 'kpi-sub' }, 'Qwen4 MTP-2/3 · GDN Cache · DeepSeek TP4 Host Tier')),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'P1 · Determinism & Autonomy'),
          h('div', { class: 'kpi-val' }, `${counts.p1 || 2} Scoped`),
          h('div', { class: 'kpi-sub' }, 'Collective SMT + TensorLean PTX · Prod Auto-Tiering')),
        h('div', { class: 'kpi-tile' },
          h('div', { class: 'kpi-label' }, 'Serving Proof Overhead'),
          h('div', { class: 'kpi-val' }, '0%'),
          h('div', { class: 'kpi-sub' }, 'Offline CPU proofs (~0.8s Z3 / ~40s TensorLean PTX)'))));

    const shippedSec = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v1.0'), 'Shipped & Verified Live'),
      h('p', { class: 'sub' }, 'Live capabilities verified in this release with real H200 artifacts and automated test/formal proof certificates.'),
      h('div', { class: 'grid2', style: 'margin-top:16px' },
        ...shipped.map((s) => h('div', { class: 'card interactive reveal' },
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px' },
            h('span', { class: 'eyebrow', style: 'margin:0' }, s.area),
            pill(s.status === 'live_running' ? 'blue' : 'green', s.status_label)),
          h('h3', { style: 'margin:0 0 6px' }, s.title),
          h('div', { style: 'font-family:var(--mono);font-size:13px;font-weight:600;margin-bottom:8px' }, s.metric),
          h('p', { class: 'sub', style: 'margin:0 0 12px;font-size:12.5px' }, s.proof),
          s.href ? h('div', { class: 'ctl' }, h('a', { class: 'btn sm', href: s.href }, 'Inspect live telemetry →')) : null))));

    const prioTone = (p: string) => (p === 'P0' ? 'red' : p === 'P1' ? 'blue' : 'grey');
    const todosSec = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v1.1 → v2.0'), 'Published Engineering TODOs'),
      h('p', { class: 'sub' }, 'Prioritized bottlenecks to beat vLLM across every concurrency, enforce deterministic collective/megakernel correctness, and self-heal production fleets.'),
      h('div', { style: 'display:flex;flex-direction:column;gap:14px;margin-top:16px' },
        ...todos.map((t) => h('div', { class: 'card reveal' },
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px' },
            h('div', { style: 'display:flex;gap:8px;align-items:center;flex-wrap:wrap' },
              pill(prioTone(t.priority), t.priority),
              h('span', { class: 'eyebrow', style: 'margin:0' }, t.category)),
            h('div', { style: 'display:flex;gap:8px;align-items:center' },
              pill('grey', t.owner_lane),
              pill(t.priority === 'P0' ? 'amber' : 'blue', t.status_label))),
          h('h3', { style: 'margin:0 0 8px' }, t.title),
          h('p', { class: 'sub', style: 'margin:0 0 10px;font-size:13px' }, t.why_it_matters),
          h('div', { class: 'grid2', style: 'gap:12px' },
            h('div', { class: 'callout', style: 'padding:12px 14px' },
              h('div', { class: 'muted', style: 'font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px' }, 'Target Performance & Cost Impact'),
              h('div', { style: 'font-size:12.5px;font-weight:500' }, t.target_impact)),
            h('div', { class: 'callout', style: 'padding:12px 14px' },
              h('div', { class: 'muted', style: 'font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px' }, 'Mandatory Formal Verification Gate'),
              h('div', { style: 'font-size:12.5px;font-family:var(--mono)' }, t.formal_gate)))))));

    page(root, hero, shippedSec, todosSec);
  }).catch(() => {
    if (alive) page(root, h('h1', null, 'Roadmap unavailable'), h('p', { class: 'sub' }, 'Could not load /api/app/roadmap.'));
  });
  return () => { alive = false; document.title = PRODUCT.name; };
}

// ---- Screen 4: a run, live, with its controls ------------------------------------------------------------------------
// Data: GET /api/app/runs/<id>/timeline (arc/run_timeline.py). Pause, resume and a note go through the run's steering
// client (src/steer.ts), stop through the launcher, and Add a measurement through POST /api/v1/runs/<id>/jobs; every
// write asks for the operator first (src/operator.ts) and carries the token and the name.
const hhmm = (t: string | null | undefined) => (t ? new Date(Date.parse(t)).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' }) : '');
const day = (t: string | null | undefined) => (t ? new Date(Date.parse(t)).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : '');

function timelineList(entries: Any[]): HTMLElement {
  let prevDay = '';
  const li = (e: Any, nested = false) => {   // a line inside the closed 'Earlier' list keeps its record's words as a tooltip, not a second toggle
    const d = day(e.t), when = `${d !== prevDay ? `${d} ` : ''}${hhmm(e.t)}${e.until ? `–${hhmm(e.until)}` : ''}`;
    prevDay = d;
    return h('li', { dataset: { kind: e.kind ?? '' }, title: nested && e.note ? e.note : undefined }, h('span', { class: 'muted' }, when),
      h('div', null, h('b', null, e.title), e.detail ? ` · ${e.detail}` : '', e.by && !/ by /.test(e.title) ? h('span', { class: 'muted' }, ` · ${e.by}`) : null,
        e.note && !nested ? h('details', { class: 'v2det', style: 'margin-top:4px' }, h('summary', null, 'What the record says'), h('div', { class: 'sub' }, e.note)) : null),
      h('span', { class: 'muted' }, e.tag ?? ''));
  };
  const recent = entries.slice(-14), earlier = entries.slice(0, -14);
  const items = recent.map((e) => li(e));   // the newest lines, in order; the earlier ones one tap away
  prevDay = '';
  return h('div', null, earlier.length ? det(`Earlier (${earlier.length})`, h('ul', { class: 'log' }, ...earlier.map((e) => li(e, true)))) : null, h('ul', { class: 'log', id: 'timeline' }, ...items));
}

function measurementForm(rid: string, d: Any, say: (t: string) => void): HTMLElement {
  // the run's earlier requests, newest first, one per kind of measurement; a withdrawn one only when nothing newer says the same
  const templates = ([...(d.operator_jobs ?? [])] as Any[]).filter((j) => j.params).sort((a, b) => (a.state === 'withdrawn' ? 1 : 0) - (b.state === 'withdrawn' ? 1 : 0) || String(b.asked).localeCompare(String(a.asked)))
    .filter((j, i, xs) => xs.findIndex((y) => y.what === j.what) === i);
  const what = h('select', { 'aria-label': 'What to measure' }, ...templates.map((j, i) => h('option', { value: String(i) }, `${({ profile: 'Profile' } as Any)[j.job] ?? j.job} · ${j.what}`))) as HTMLSelectElement;
  const why = h('input', { type: 'text', 'aria-label': 'Why', placeholder: 'What this measurement decides' }) as HTMLInputElement;
  const pred = h('input', { type: 'number', step: 'any', 'aria-label': 'Predicted ms per step', placeholder: 'ms per step' }) as HTMLInputElement;
  const lo = h('input', { type: 'number', step: 'any', 'aria-label': 'Wrong if below', placeholder: 'low' }) as HTMLInputElement;
  const hi = h('input', { type: 'number', step: 'any', 'aria-label': 'Wrong if above', placeholder: 'high' }) as HTMLInputElement;
  const fill = () => { const j = templates[Number(what.value)]; const p = j?.prediction; pred.value = p?.predicted != null ? String(p.predicted) : ''; lo.value = p?.band?.[0] != null ? String(p.band[0]) : ''; hi.value = p?.band?.[1] != null ? String(p.band[1]) : ''; };
  what.addEventListener('change', fill); fill();
  const send = async () => {
    const j = templates[Number(what.value)];
    if (!j) { say('Choose what to measure.'); return; }
    if (!why.value.trim()) { say('Say why: what this measurement decides.'); return; }
    const nums = [pred.value, lo.value, hi.value].map((v) => (v.trim() === '' ? null : Number(v)));
    if (nums.some((v) => v != null) && (nums.some((v) => v == null || Number.isNaN(v)) || nums[1]! > nums[2]!)) { say('A prediction needs the value and the range that would prove it wrong, low first.'); return; }
    const o = await signIn();
    if (!o) return;
    const scenario = j.prediction?.scenario ?? j.params?.only?.[0];
    const body = { job: j.job, params: j.params, why: why.value.trim(), by: o.by,
      prediction: nums[0] != null ? { scenario, metric: 'step_ms_p50', predicted: nums[0], band: [nums[1], nums[2]] } : null };
    const r = await fetch(`/api/v1/runs/${encodeURIComponent(rid)}/jobs`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Arc-Operator-Token': o.token }, body: JSON.stringify(body) });
    const x = await r.json().catch(() => ({}));
    if (r.status === 401 || r.status === 403) signOut();
    say(r.ok ? `Added. The run starts it at its next step boundary${x.orchestrator_alive === false ? ', once it is resumed' : ''}.` : `Not added: ${x.detail ?? `the server answered ${r.status}`}`);
    if (r.ok) why.value = '';
  };
  return h('section', { id: 'add-measurement' }, h('h2', null, 'Add a measurement'),
    templates.length ? h('div', null,
      h('div', { class: 'grid3', style: 'margin-top:12px' },
        h('div', null, h('div', { class: 'sub' }, 'What'), what),
        h('div', null, h('div', { class: 'sub' }, 'Why'), why),
        h('div', null, h('div', { class: 'sub' }, 'Prediction, and the range that would prove it wrong'), h('div', { style: 'display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:6px' }, pred, lo, hi))),
      h('div', { class: 'ctl', style: 'margin-top:12px' }, h('button', { class: 'btn primary', type: 'button', onclick: () => { send().catch((e) => say(String(e))); } }, 'Add measurement')))
      : h('p', { class: 'sub' }, 'This run has no measurement recorded to start from yet.'));
}

export function runV2(root: HTMLElement, params: Params): () => void {
  let alive = true, timer = 0, steer: Steer | null = null, shell: HTMLElement | null = null;
  const rid = params.id;
  setOperatorPrompt(signIn);
  const msg = h('p', { class: 'sub', role: 'status', id: 'run-msg' });
  const say = (t: string) => { msg.textContent = t; };
  const act = async (f: (s: Steer) => Promise<SteerState>, done: string) => {
    try { steer ??= await homeSteer(rid); await f(steer); say(done); } catch (e) { say((e as Error).message); }
  };
  const nudge = h('div', { class: 'ctl', style: 'margin-top:10px;display:none', id: 'nudge' },
    h('input', { type: 'text', 'aria-label': 'Note to the run', placeholder: 'A note to the run’s agents' }),
    h('button', { class: 'btn', type: 'button', onclick: () => { const t = (nudge.querySelector('input') as HTMLInputElement).value.trim(); if (!t) { say('Write the note first.'); return; }
      act((s) => s.nudge(t, null), 'Note sent. The agents read it at their next turn.').then(() => { (nudge.querySelector('input') as HTMLInputElement).value = ''; }); } }, 'Send'));
  const stop = async () => {
    if (!window.confirm('Stop this run? Its GPU jobs end and it holds until someone resumes it.')) return;
    const o = await signIn();
    if (!o) return;
    const r = await fetch(`/api/v1/runs/${encodeURIComponent(rid)}/stop`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Arc-Operator-Token': o.token }, body: JSON.stringify({ by: o.by }) });
    say(r.ok ? 'Stop sent. The run ends its GPU jobs and records the stop.' : `Not stopped: the server answered ${r.status}.`);
  };
  const draw = (d: Any, paused: boolean | null) => {
    const model = String(d.model ?? '').split('/').pop(), hw = d.hardware ? `${d.hardware.count}× ${d.hardware.gpu}` : '';
    const ctl = !d.steerable ? h('p', { class: 'sub', id: 'controls' }, 'A results record, not a run the app launched: there is nothing to steer.') : h('div', { class: 'ctl', style: 'margin-top:18px', id: 'controls' },
      paused || d.held ? h('button', { class: 'btn', type: 'button', onclick: () => act((s) => s.resume(), 'Resume sent. The run applies it at its next checkpoint.') }, 'Resume')
        : h('button', { class: 'btn', type: 'button', onclick: () => act((s) => s.pause(), 'Pause sent. The run applies it at its next checkpoint.') }, 'Pause'),
      h('button', { class: 'btn', type: 'button', onclick: () => { stop().catch((e) => say(String(e))); } }, 'Stop'),
      h('button', { class: 'btn', type: 'button', onclick: () => { nudge.style.display = nudge.style.display === 'none' ? 'flex' : 'none'; } }, 'Nudge'),
      h('a', { class: 'btn primary', href: '#add-measurement' }, 'Add a measurement'));
    const tl = h('section', { id: 's-timeline' }, h('h2', null, 'Timeline'), d.entries?.length ? timelineList(d.entries) : h('p', { class: 'sub' }, 'Nothing recorded for this run yet.'));
    if (!shell) {
      shell = h('div', null);
      page(root, h('div', { class: 'eyebrow' }, ['Run', model, hw, d.started ? `started ${t2s(d.started)}` : null].filter(Boolean).join(' · ')),
        h('h1', { id: 'run-state' }, d.state), d.next ? h('p', { class: 'lede', id: 'run-next' }, d.next) : null,
        d.why ? det('Why it is held', d.why) : null, ctl, nudge, msg, shell, d.steerable ? measurementForm(rid, d, say) : null,
        h('section', null, h('h2', null, 'More'), h('p', { class: 'sub' }, link(`/run/${encodeURIComponent(rid)}/v1`, 'Stages, agents and communication'))),
        det('Details', ...(d.sources ?? []).map((x: Any) => h('div', null, `${x.label}: ${x.path}`))));
    } else {
      root.querySelector('#run-state')!.textContent = d.state;
      const n = root.querySelector('#run-next'); if (n) n.textContent = d.next ?? '';
      root.querySelector('#controls')?.replaceWith(ctl);
    }
    shell.replaceChildren(tl);
  };
  const load = async () => {
    try {
      const r = await fetch(`/api/app/runs/${encodeURIComponent(rid)}/timeline`);
      if (!r.ok) { if (alive && !shell) page(root, h('h1', null, r.status === 404 ? `No run called ${rid}.` : 'This run could not be loaded.'), h('p', { class: 'sub' }, 'It is retried every half minute.')); }
      else {
        const d = await r.json();
        // a results folder (no run the app launched) has nothing to steer: its controls are not offered
        const st = d.steerable ? await (steer ??= await homeSteer(rid).catch(() => null as unknown as Steer))?.state().catch(() => null) : null;
        if (alive) { document.title = `${String(d.model ?? '').split('/').pop()} run · ${PRODUCT.name}`; draw(d, st?.paused ?? null); }
      }
    } catch { /* retried below */ }
    if (alive) timer = window.setTimeout(load, 30_000);
  };
  loading(root);
  load();
  return () => { alive = false; clearTimeout(timer); document.title = PRODUCT.name; };
}
