// Adapters for the kernel profiles agents write (two formats so far). Each subsystem gets
// time-vs-batch series per profiling job, its share of a decode step where measured,
// the tile variants an agent tried, and any part of the profile that failed to run.
import { isNum } from './format'

export interface PSeries { id: string; label: string; color: string; dashed?: boolean; points: { x: number; y: number }[] }
export interface Share { rows: number; plain?: [number, number]; spec?: [number, number]; source: string }
export interface Variants { title: string; rows: number; base?: number; items: { label: string; us: number }[]; source: string }
export interface SubProfile { unit: string; series: PSeries[]; shares: Share[]; variants: Variants[]; errors: string[] }

const sumKeys = (o: Record<string, number> | undefined, re: RegExp) =>
  o ? Object.entries(o).filter(([k]) => re.test(k)).reduce((s, [, v]) => s + (isNum(v) ? v : 0), 0) : 0

function jobLabel(p: any) {
  const m = String(p.agent).match(/r(\d+)/)
  return m ? `Round ${m[1]} profile` : p.agent
}

export function subsystemProfiles(profiles: any[]): Record<string, SubProfile> {
  const out: Record<string, SubProfile> = {}
  const get = (id: string, unit: string) => (out[id] ??= { unit, series: [], shares: [], variants: [], errors: [] })
  const colorFor = (i: number, n: number) => (i === n - 1 ? 'var(--arc)' : 'var(--ref)')
  profiles.forEach((p, pi) => {
    const d = p.data ?? {}
    const lbl = jobLabel(p)
    const col = colorFor(pi, profiles.length)
    const rows = (o: any) => Object.keys(o ?? {}).filter((k) => /^\d+$/.test(k)).map(Number).sort((a, b) => a - b)

    if (d.summary_ms) {
      // format A: per-subsystem p50 by batch rows + a per-step summary for plain and speculative decode
      const moe = get('moe', 'µs per layer')
      moe.series.push({ id: `${p.job}-moe`, label: lbl, color: col, points: rows(d.moe).filter((b) => isNum(d.moe[b]?.us_per_layer)).map((b) => ({ x: b, y: d.moe[b].us_per_layer })) })
      const hc = get('hc', 'µs per call')
      hc.series.push({ id: `${p.job}-hc`, label: lbl, color: col, points: rows(d.hc).filter((b) => isNum(d.hc[b]?.us_per_call)).map((b) => ({ x: b, y: d.hc[b].us_per_call })) })
      const gdn = get('gdn', 'ms for 30 layers')
      gdn.series.push({ id: `${p.job}-gdnv`, label: `${lbl} · verify`, color: col, points: rows(d.gdn).filter((b) => isNum(d.gdn[b]?.verify_30L?.p50_us)).map((b) => ({ x: b, y: d.gdn[b].verify_30L.p50_us / 1000 })) })
      const attn = get('attn', 'µs per layer')
      attn.series.push({ id: `${p.job}-qsa`, label: lbl, color: col, points: rows(d.qsa).map((b) => ({ x: b, y: ['proj_rope_o', 'block_scores', 'topk_512_of_10240', 'qsa_decode'].reduce((s, k) => s + (d.qsa[b]?.[k]?.p50_us ?? 0), 0) })).filter((q) => q.y > 0) })
      const smp = get('sample', 'µs per call')
      smp.series.push({ id: `${p.job}-lm`, label: `${lbl} · LM head`, color: col, points: rows(d.lm_head_sampling).filter((b) => isNum(d.lm_head_sampling[b]?.lm_head?.p50_us)).map((b) => ({ x: b, y: d.lm_head_sampling[b].lm_head.p50_us })) })
      for (const b of rows(d.summary_ms)) {
        const pl = d.summary_ms[b]?.plain
        const sp = d.summary_ms[b]?.spec
        const share = (id: string, plain: number, spec: number) =>
          get(id, out[id]?.unit ?? '').shares.push({ rows: b, plain: pl ? [plain, pl.total_ms] : undefined, spec: sp ? [spec, sp.total_ms] : undefined, source: lbl })
        share('moe', sumKeys(pl, /^moe/), sumKeys(sp, /^moe/))
        share('hc', sumKeys(pl, /^hc/), sumKeys(sp, /^hc/))
        share('gdn', sumKeys(pl, /^gdn/), sumKeys(sp, /^gdn/))
        share('attn', sumKeys(pl, /^qsa/), sumKeys(sp, /^qsa/))
        share('sample', sumKeys(pl, /^(lm_head|samp)/), sumKeys(sp, /^(lm_head|samp)/))
      }
    } else {
      // format B: baselines with routing variants and tile prototypes
      if (d.moe) {
        const moe = get('moe', 'µs per layer')
        const bs = rows(d.moe)
        const u = bs.filter((b) => isNum(d.moe[b]?.base_pdl1_unif?.us_per_L))
        const c = bs.filter((b) => isNum(d.moe[b]?.base_pdl1_corr?.us_per_L))
        if (u.length) moe.series.push({ id: `${p.job}-moe-u`, label: `${lbl} · uniform routing`, color: col, points: u.map((b) => ({ x: b, y: d.moe[b].base_pdl1_unif.us_per_L })) })
        if (c.length) moe.series.push({ id: `${p.job}-moe-c`, label: `${lbl} · correlated routing`, color: col, dashed: true, points: c.map((b) => ({ x: b, y: d.moe[b].base_pdl1_corr.us_per_L })) })
        for (const b of bs) {
          const m = d.moe[b]
          if (m?.error) moe.errors.push(`${lbl}, ${b} rows: ${String(m.error).split('\n')[0]}`)
          if (m?.w13_proto_us) moe.variants.push({ title: 'Gate/up projection (w13) tiles', rows: b, base: m.only_w13_base_us, source: lbl, items: Object.entries<any>(m.w13_proto_us).map(([k, v]) => ({ label: k, us: v.us_per_L })) })
          if (m?.w2_proto) moe.variants.push({ title: 'Down projection (w2) tiles', rows: b, base: m.only_w2_base_us, source: lbl, items: Object.entries<any>(m.w2_proto).map(([k, v]) => ({ label: k, us: v.us_per_L })) })
        }
      }
      if (d.hyper) {
        const hc = get('hc', 'µs per call')
        const bs = rows(d.hyper).filter((b) => isNum(d.hyper[b]?.base_pdl1?.us_per_call))
        hc.series.push({ id: `${p.job}-hc`, label: lbl, color: col, points: bs.map((b) => ({ x: b, y: d.hyper[b].base_pdl1.us_per_call })) })
        const rb = bs.filter((b) => isNum(d.hyper[b]?.reuse_pdl1?.us_per_call))
        if (rb.length) hc.series.push({ id: `${p.job}-hc-r`, label: `${lbl} · reuse variant`, color: col, dashed: true, points: rb.map((b) => ({ x: b, y: d.hyper[b].reuse_pdl1.us_per_call })) })
      }
      if (d.gdn) {
        const gdn = get('gdn', 'ms for 30 layers')
        const bs = rows(d.gdn).filter((b) => isNum(d.gdn[b]?.verify_30L_pdl1_ms))
        gdn.series.push({ id: `${p.job}-gdnv`, label: `${lbl} · verify`, color: col, points: bs.map((b) => ({ x: b, y: d.gdn[b].verify_30L_pdl1_ms })) })
      }
      if (d.lm_head_sampling) {
        const s = get('sample', 'µs per call')
        const bs = rows(d.lm_head_sampling).filter((b) => isNum(d.lm_head_sampling[b]?.lm_head_3calls_ms))
        s.series.push({ id: `${p.job}-lm`, label: `${lbl} · LM head`, color: col, points: bs.map((b) => ({ x: b, y: (d.lm_head_sampling[b].lm_head_3calls_ms / 3) * 1000 })) })
      }
      if (d.attn_qkvi) {
        const a = get('attn', 'µs per layer')
        for (const b of rows(d.attn_qkvi)) if (d.attn_qkvi[b]?.error) a.errors.push(`${lbl}, ${b} rows: ${String(d.attn_qkvi[b].error).split('\n')[0]}`)
      }
    }
  })
  for (const s of Object.values(out)) s.series = s.series.filter((x) => x.points.length)
  return out
}
