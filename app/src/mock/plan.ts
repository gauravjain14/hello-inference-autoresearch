// MOCK. A stand-in for lane P's POST /v1/plan until it exists. Used only when that endpoint is missing, or with
// ?mock=plan. Every result carries `mock: true` and the UI labels it as a sample everywhere it appears.
// It is a deliberately simple roofline (memory, compute, a communication share) so the screen behaves sensibly while
// the real planner is built; its numbers are not predictions.
import type { Feasibility, Hardware, HardwareGpu, Plan, PlanCandidate, PlanPoint, PlanPool, PlanRequest } from '../api';

/** Scale-up domains of the GPU types the launcher knows (public platform facts), until /v1/hardware carries them. */
export const DOMAINS: Record<string, { domain: string; size: number; fp8: number; link: number }> = {
  H100: { domain: 'NVLink node', size: 8, fp8: 1979, link: 450 },
  H200: { domain: 'NVLink node', size: 8, fp8: 1979, link: 450 },
  B200: { domain: 'NVLink node', size: 8, fp8: 4500, link: 900 },
  B300: { domain: 'NVLink node', size: 8, fp8: 5000, link: 900 },
  'A100-80GB': { domain: 'NVLink node', size: 8, fp8: 312, link: 300 },
  'A100-40GB': { domain: 'NVLink node', size: 8, fp8: 312, link: 300 },
  'RTX-PRO-6000': { domain: 'PCIe server', size: 8, fp8: 1000, link: 64 },
  L40S: { domain: 'PCIe server', size: 8, fp8: 733, link: 32 },
};

/** Sample catalog entries for rack-scale hardware, shown only in mock mode. */
const MOCK_RACKS: HardwareGpu[] = [
  { type: 'GB200-NVL72', mem_gb: 186, hbm_tbs: 8.0, usd_per_h: 10.5, cc: '10.0', domain: 'NVL72 rack', domain_size: 72, fp8_tflops: 5000, link_gbs: 900, launchable: false, sample: true },
  { type: 'GB300-NVL72', mem_gb: 288, hbm_tbs: 8.0, usd_per_h: 12.5, cc: '10.3', domain: 'NVL72 rack', domain_size: 72, fp8_tflops: 5000, link_gbs: 900, launchable: false, sample: true },
];

export function withDomains(hw: Hardware, mock: boolean): Hardware {
  const gpus: HardwareGpu[] = hw.gpus.map((g) => {
    const d = DOMAINS[g.type];
    return { ...g, domain: g.domain ?? d?.domain ?? 'node', domain_size: g.domain_size ?? d?.size ?? 8, fp8_tflops: g.fp8_tflops ?? d?.fp8, link_gbs: g.link_gbs ?? d?.link, launchable: g.launchable ?? true };
  });
  if (mock) for (const r of MOCK_RACKS) if (!gpus.some((g) => g.type === r.type)) gpus.push(r);
  return { ...hw, gpus };
}

interface Shape {
  id: string;
  label: string;
  n: number;
  pools: PlanPool[];
  pd: [number, number] | null;
  af: [number, number] | null;
}

const pool = (role: PlanPool['role'], gpus: number, o: Partial<PlanPool> = {}): PlanPool => ({ role, gpus, tp: 1, pp: 1, ep: 1, dp_attention: 1, cp: 1, ...o });

export function mockPlan(req: PlanRequest, feas: Feasibility | null, g: HardwareGpu): Plan {
  const W = (feas?.weights_gb ?? 16) - (feas?.host_gb ?? 0);  // GB that must live in GPU memory
  const kvTok = feas?.kv_bytes_per_token ?? 65536;
  const moeM = String(feas?.active_params_note ?? '').match(/(\d+) of (\d+) experts/);
  const moe = moeM ? { per_token: Number(moeM[1]), experts: Number(moeM[2]) } : null;
  const maxCtx = feas?.max_context ?? 131072;
  const wl = req.workload as { kind?: string; isl?: number; osl?: number };
  const agentx = wl.kind === 'agentx';
  const isl = agentx ? Math.min(142_000, Math.round(maxCtx * 0.8)) : wl.kind === 'fixed' ? Number(wl.isl ?? 8000) : 8000;
  const osl = agentx ? 444 : wl.kind === 'fixed' ? Number(wl.osl ?? 1000) : 500;
  const prefixHit = agentx ? 0.9 : 0;
  const tokMult = agentx ? 58 : (isl + osl) / osl;  // InferenceX counts input tokens in throughput per GPU
  const domain = g.domain_size ?? 8;
  const mem = g.mem_gb;
  const bw = g.hbm_tbs * 1e12 * 0.8;
  const flops = (g.fp8_tflops ?? 1000) * 1e12 * 0.45;
  const link = g.link_gbs ?? 450;
  const working = Math.max(4, mem * 0.08);
  const sloX = req.slo.p90_intvty ?? null;
  const sloT = req.slo.p90_ttft ?? null;
  const counts = req.hardware.count ? [req.hardware.count] : [1, 2, 4, 8, 16, 32, 36, 64, 72].filter((n) => n <= (g.max_gpus ?? domain));
  const minFit = Math.max(1, Math.ceil(W / (mem * 0.9 - working)));

  const shapes: Shape[] = [];
  for (const n of counts) {
    if (n < minFit) continue;
    const tpn = Math.min(n, 8);
    shapes.push({ id: `tp${tpn}-x${n / tpn}`, label: n > tpn ? `Tensor parallel ${tpn}, ${n / tpn} replicas` : n === 1 ? 'Single GPU' : `Tensor parallel ${n}`, n, pools: [pool('serve', n, { tp: tpn })], pd: null, af: null });
    if (moe && n >= 2) shapes.push({ id: `dpa${n}-ep${n}`, label: `Data-parallel attention, expert parallel ${n}`, n, pools: [pool('serve', n, { ep: n, dp_attention: n })], pd: null, af: null });
    for (const [p, d] of [[1, 1], [1, 2], [1, 3]] as [number, number][]) {
      if (n < 4 || n % (p + d) !== 0) continue;
      const np = (n / (p + d)) * p;
      const nd = n - np;
      if (nd < minFit || np < minFit) continue;
      shapes.push({ id: `pd${np}-${nd}`, label: `Prefill/decode split, ${p}:${d}`, n, pd: [np, nd], af: null,
        pools: [pool('prefill', np, { tp: Math.min(np, 8), ep: moe ? np : 1 }), pool('decode', nd, moe ? { ep: nd, dp_attention: nd } : { tp: Math.min(nd, 8) })] });
    }
    if (moe && n >= 16) for (const [a, f] of [[1, 1], [1, 3]] as [number, number][]) {
      if (n % (a + f) !== 0) continue;
      const na = (n / (a + f)) * a;
      shapes.push({ id: `af${na}-${n - na}`, label: `Attention/FFN split, ${a}:${f}`, n, pd: null, af: [na, n - na],
        pools: [pool('attention', na, { dp_attention: na }), pool('ffn', n - na, { ep: n - na })] });
    }
  }

  const candidates: PlanCandidate[] = shapes.map((sh) => evaluate(sh));

  function evaluate(sh: Shape): PlanCandidate {
    const dec = sh.pools.find((p) => p.role === 'decode' || p.role === 'serve' || p.role === 'ffn')!;
    const nd = sh.af ? sh.n : dec.gpus;
    const np = sh.pd ? sh.pd[0] : sh.n;
    const wPer = W / nd;
    const kvPer = Math.max(0, mem * 0.9 - wPer - working);
    const ctx = isl + osl / 2;
    const replicas = dec.role === 'serve' && dec.tp < sh.n ? sh.n / dec.tp : 1;
    const seqCap = Math.floor((kvPer * nd * 1e9) / (ctx * kvTok)) * (dec.dp_attention > 1 || sh.af ? 1.3 : 1);
    const hostGb = agentx ? Math.min(2048, 256 * sh.n) : 0;
    const maxB = Math.max(1, Math.min(512, seqCap + (agentx ? Math.floor((hostGb * 1e9 * 0.2) / (ctx * kvTok)) : 0)));
    const commBase = sh.n === 1 ? 0 : (dec.dp_attention > 1 ? 0.22 : 0.12) * (450 / link) * (sh.af ? 1.4 : 1);
    const pts: PlanPoint[] = [];
    let last: { tMem: number; tComp: number; tComm: number; t: number; wRead: number; kvRead: number; perRep: number } | null = null;
    for (let b = 1; b <= maxB; b *= 2) {
      const per = b / replicas;
      const touched = moe ? 0.12 + 0.88 * (1 - Math.pow(1 - moe.per_token / moe.experts, Math.max(1, per * 2))) : 1;
      const perRep = nd / replicas;  // GPUs in one model copy
      const wRead = W * 1e9 * touched;  // every copy reads its own weights each step
      const kvRead = per * ctx * kvTok;
      // attention/FFN split: attention GPUs stream the KV, FFN GPUs stream the expert weights, in overlap
      const tMem = sh.af ? Math.max(kvRead / (bw * sh.af[0]), wRead / (bw * sh.af[1])) : (wRead + kvRead) / (bw * perRep);
      const active = moe ? W * 1e9 * (0.12 + 0.88 * moe.per_token / moe.experts) : W * 1e9;
      const tComp = (2 * active * per) / (flops * perRep);
      const tComm = commBase * tMem;
      const t = Math.max(tMem, tComp) + tComm + 0.0006;
      const x = 1 / t;
      const prefill = (2 * (moe ? W * 1e9 * 0.2 : W * 1e9) * isl * (1 - prefixHit)) / (flops * np);
      const ttft = prefill * (sh.pd ? 1 + b / (np * 64) : 1 + b / 16) + 0.05;
      const y = (b * x * tokMult) / sh.n;
      const outPerGpu = (b * x) / sh.n;
      pts.push({ conc: b, p90_intvty: round(x), tput_per_gpu: round(y), p90_ttft: round(ttft, 3), usd_per_mtok: round((g.usd_per_h * 1e6) / (3600 * outPerGpu), 3) });
      last = { tMem, tComp, tComm, t, wRead, kvRead, perRep };
    }
    const ok = (p: PlanPoint) => (sloX === null || p.p90_intvty >= sloX) && (sloT === null || p.p90_ttft <= sloT);
    const good = pts.filter(ok);
    const atSlo = good.length ? good.reduce((a, b) => (b.tput_per_gpu > a.tput_per_gpu ? b : a)) : null;
    const L = last!;
    const decodeShare = Math.max(L.tMem, L.tComp) / L.t;
    const memBound = L.tMem >= L.tComp;
    const binding: PlanCandidate['binding'] = [
      { phase: 'decode', resource: memBound ? 'HBM bandwidth' : 'Tensor compute', share: round(decodeShare, 2),
        detail: memBound ? `Each step reads ${round((L.wRead + L.kvRead) / 1e9 / L.perRep, 1)} GB per GPU at ${g.hbm_tbs} TB/s` : 'The batch is large enough that math, not memory, sets the step time' },
      { phase: 'prefill', resource: 'Tensor compute', share: 1, detail: `${Math.round(isl * (1 - prefixHit)).toLocaleString('en-US')} new prompt tokens per request at FP8` },
    ];
    if (L.tComm > 0) binding.push({ phase: 'communication', resource: sh.n > domain ? 'Network' : g.domain === 'PCIe server' ? 'PCIe' : 'NVLink', share: round(L.tComm / L.t, 2),
      detail: dec.dp_attention > 1 || sh.af ? 'All-to-all exchanges for expert dispatch and combine' : 'All-reduce after attention and MLP in every layer' });
    const tiers: PlanCandidate['kv']['tiers'] = [{ tier: 'hbm', gb: round(kvPer * nd, 0), tokens: Math.round((kvPer * nd * 1e9) / kvTok) }];
    if (hostGb) tiers.push({ tier: 'host', gb: hostGb, tokens: Math.round((hostGb * 1e9) / kvTok) });
    return {
      id: sh.id, label: sh.label, gpus: sh.n, pd_ratio: sh.pd, af_ratio: sh.af, pools: sh.pools,
      kv: { tiers, sessions_at_context: Math.floor((kvPer * nd * 1e9) / (ctx * kvTok)) },
      memory_per_gpu: { weights_gb: round(wPer, 1), kv_gb: round(kvPer, 1), working_gb: round(working, 1), total_gb: mem },
      curve: pts, at_slo: atSlo, meets_slo: !!atSlo,
      binding, why: whyText(sh, memBound, nd, np, wPer), tradeoffs: [],
    };
  }

  function whyText(sh: Shape, memBound: boolean, nd: number, np: number, wPer: number): string {
    const bits: string[] = [];
    bits.push(`${sh.n} ${g.type} GPU${sh.n === 1 ? '' : 's'} hold ${round(wPer, 1)} GB of weights each.`);
    bits.push(memBound ? `Decoding is limited by memory bandwidth, so spreading the weights over ${nd} GPUs shortens every step.` : 'Decoding is limited by compute at high load, so more GPUs add throughput directly.');
    if (sh.pd) bits.push(`Prefill runs on its own ${np} GPUs, so long prompts never stall the users already decoding.`);
    if (sh.af) bits.push(`Attention and the experts run on separate GPUs, so each pool is sized for its own bottleneck.`);
    if (!sh.pd && !sh.af && sh.n > 1) bits.push('Prefill and decode share the GPUs, which keeps the layout simple but lets long prompts slow decoding.');
    return bits.join(' ');
  }

  const byScore = (f: (c: PlanCandidate) => number) => candidates.length ? candidates.reduce((a, b) => (f(b) > f(a) ? b : a)).id : '';
  const minUsd = (c: PlanCandidate) => Math.min(...c.curve.filter((p) => sloT === null || p.p90_ttft <= sloT).map((p) => p.usd_per_mtok), Infinity);
  const sloPick = candidates.filter((c) => c.at_slo).sort((a, b) => b.at_slo!.tput_per_gpu - a.at_slo!.tput_per_gpu)[0];
  return {
    plan_version: 'mock-1', mock: true,
    model: { id: req.model, family: feas?.model_type ?? null, weights_gb: feas?.weights_gb ?? null, moe, kv_bytes_per_token: kvTok },
    hardware: { gpu: g.type, domain: g.domain ?? 'node', domain_size: domain, mem_gb: mem, hbm_tbs: g.hbm_tbs, usd_per_h: g.usd_per_h },
    workload: { label: agentx ? 'AgentX coding agents' : wl.kind === 'fixed' ? 'Fixed lengths' : 'Your trace', isl, osl },
    slo: { p90_intvty: sloX, p90_ttft: sloT },
    candidates: candidates.sort((a, b) => (b.at_slo?.tput_per_gpu ?? -1) - (a.at_slo?.tput_per_gpu ?? -1)),
    picks: {
      latency: byScore((c) => (c.curve[0]?.p90_intvty ?? 0) - c.gpus * 1e-6),
      throughput: byScore((c) => Math.max(...c.curve.map((p) => p.tput_per_gpu))),
      cost: byScore((c) => -minUsd(c)),
      slo: sloPick?.id ?? null,
    },
    // No calibration in sample mode: a made-up prediction error would read as a real accuracy claim.
    calibration: null,
    assumptions: [
      'Sample: a simplified roofline in the app, not the planner.',
      'Memory-bound decode at 80% of peak HBM bandwidth; compute at 45% of peak FP8.',
      agentx ? '90% of AgentX prompt tokens hit the prefix cache.' : 'No prefix cache reuse.',
    ],
  };
}

function round(v: number, d = 1): number {
  const f = 10 ** d;
  return Math.round(v * f) / f;
}
