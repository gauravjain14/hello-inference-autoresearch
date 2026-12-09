// Plain words for Arc's internal names. Standard inference terms (TTFT, ITL, throughput…)
// stay as they are; everything else gets a clear engineering explanation.

export const LANES: Record<string, { name: string; about: string }> = {
  runtime: { name: 'Runtime', about: 'How the engine runs the model: CUDA graphs, launches, memory.' },
  sched: { name: 'Scheduling', about: 'Which requests run together, and how prompts are chunked and cached.' },
  step: { name: 'Decode step', about: 'Fusing and trimming the kernels that run for every generated token.' },
  kernels: { name: 'Kernels', about: 'Rewriting individual CUDA / Triton GPU kernels.' },
  specdec: { name: 'Speculative decoding', about: 'Drafting multiple tokens and verifying them in one step.' },
  arith: { name: 'Arithmetic', about: 'Removing redundant conversions, casts, and memory copies.' },
  quant: { name: 'Precision', about: 'Lower-precision weights or KV cache.' },
  integration: { name: 'Merge', about: 'Accepted changes merged into the engine and re-measured together.' },
  port: { name: 'Bring-up', about: 'Bringing a new model onto the engine.' },
  winner: { name: 'Settings', about: 'Engine settings search.' },
}
export const laneName = (l?: string) => (l ? LANES[l]?.name ?? l : '—')

export type Status = 'engine' | 'kept' | 'held' | 'staged' | 'rejected' | 'neutral' | 'failed' | 'pending' | 'reference'
export const STATUS: Record<Status, { name: string; short: string; tone: string; about: string }> = {
  engine: {
    name: 'Merged engine',
    short: 'Merged',
    tone: 'arc',
    about: 'Live baseline: every accepted change merged together and re-verified on H200.',
  },
  kept: {
    name: 'Ready to merge',
    short: 'Ready to merge',
    tone: 'arc',
    about: 'Passed H200 speed, GSM8K accuracy, planted-bug tests, and independent code review. Queued for the next merge.',
  },
  held: {
    name: 'Needs review fix',
    short: 'Review fix',
    tone: 'amber',
    about: 'Passed H200 speed and GSM8K accuracy, but independent code review flagged an engineering or test fix required before merging.',
  },
  staged: {
    name: 'Valley step',
    short: 'Valley step',
    tone: 'violet',
    about: 'Deliberately staged intermediate unlock (temporarily slower alone) so a follow-up fusion step can leap past a local optimum.',
  },
  rejected: {
    name: 'Rejected',
    short: 'Rejected',
    tone: 'rose',
    about: 'Slower than baseline, or violated latency, fidelity, or accuracy guardrails.',
  },
  neutral: {
    name: 'No change',
    short: 'No change',
    tone: '',
    about: 'Within ±3% measurement noise — not merged.',
  },
  failed: {
    name: 'Build failed',
    short: 'Failed',
    tone: 'rose',
    about: 'Failed to compile or crashed during GPU verification.',
  },
  pending: {
    name: 'Measuring',
    short: 'Measuring',
    tone: '',
    about: 'Benchmarking on GPU right now.',
  },
  reference: {
    name: 'Reference · vLLM',
    short: 'vLLM ref',
    tone: '',
    about: 'Familiar reference engine on the same GPUs and prompts. Shown for orientation — the actual goal is the hardware speed of light.',
  },
}

export const PIPELINE_STAGES: { step: number; status: Status; title: string; summary: string }[] = [
  { step: 1, status: 'rejected', title: 'GPU Speed & Accuracy Gate', summary: 'Every idea is timed on real GPUs + 1,319-Q GSM8K + top-K KL fidelity. Regressions are rejected.' },
  { step: 2, status: 'staged', title: 'Valley-Crossing (Optional)', summary: 'Structural unlocks (like batched SpecDec) are staged even if slower alone so step-2 fusion leaps past the plateau.' },
  { step: 3, status: 'held', title: 'Independent Code Review', summary: 'Faster, accurate builds are audited + tested against planted bugs. Blocking findings hold the merge until fixed.' },
  { step: 4, status: 'engine', title: 'Merged Engine', summary: 'Cleared changes merge into the engine, get re-benchmarked together, and become the new floor for every future worker.' },
]

export type MetricKey = 'tput' | 'otput' | 'p90i' | 'p50i' | 'p50ttft' | 'p90ttft' | 'p50itl' | 'p90itl' | 'hit' | 'al'
export interface MetricDef {
  key: MetricKey
  label: string
  short: string
  unit: string
  better: 'up' | 'down'
  about: string
  kind: 'num' | 'ms' | 'pct' | 'x'
}
export const METRICS: MetricDef[] = [
  { key: 'tput', label: 'Throughput', short: 'Throughput', unit: 'tok/s per GPU', better: 'up', kind: 'num', about: 'Input + output tokens processed per second, per GPU.' },
  { key: 'p90i', label: 'Interactivity (p90)', short: 'p90 speed', unit: 'tok/s per user', better: 'up', kind: 'num', about: 'Output tokens per second each user sees. p90 is the slower tail: 90% of requests are at least this fast.' },
  { key: 'p50i', label: 'Interactivity (p50)', short: 'p50 speed', unit: 'tok/s per user', better: 'up', kind: 'num', about: 'Output tokens per second the typical (median) user sees.' },
  { key: 'p50ttft', label: 'TTFT (p50)', short: 'TTFT p50', unit: 'time to first token', better: 'down', kind: 'ms', about: 'Time to first token for the median request.' },
  { key: 'p90ttft', label: 'TTFT (p90)', short: 'TTFT p90', unit: 'time to first token', better: 'down', kind: 'ms', about: 'Time to first token for the slower 10% of requests.' },
  { key: 'p50itl', label: 'ITL (p50)', short: 'ITL p50', unit: 'between tokens', better: 'down', kind: 'ms', about: 'Inter-token latency: time between consecutive output tokens (median).' },
  { key: 'p90itl', label: 'ITL (p90)', short: 'ITL p90', unit: 'between tokens', better: 'down', kind: 'ms', about: 'Inter-token latency for the slower 10%.' },
  { key: 'hit', label: 'Prefix cache hit', short: 'Cache hit', unit: 'of prompt tokens', better: 'up', kind: 'pct', about: 'Share of prompt tokens served from the prefix cache instead of recomputed.' },
  { key: 'al', label: 'Acceptance length', short: 'Accept. length', unit: 'tokens per step', better: 'up', kind: 'x', about: 'Speculative decoding: tokens accepted per verify step. 1.0 means no speculation.' },
  { key: 'otput', label: 'Output throughput', short: 'Output tok/s', unit: 'tok/s per GPU', better: 'up', kind: 'num', about: 'Output tokens generated per second, per GPU.' },
]
export const metric = (k: MetricKey) => METRICS.find((m) => m.key === k)!

export const PHASES: Record<string, { name: string; about: string }> = {
  'weights (GEMM + MoE)': { name: 'Weights · GEMM + MoE', about: 'Matrix multiplies and mixture-of-experts layers reading model weights from HBM.' },
  attention: { name: 'Attention', about: 'Reading the KV cache, scoring sparse blocks, and computing attention.' },
  collectives: { name: 'GPU-to-GPU', about: 'NVLink communication between GPUs. Zero on one GPU.' },
  'elementwise + norms': { name: 'Elementwise + norms', about: 'Small kernels between big ones: norms, activations, hyper-connections. Floor is 0 once fused away.' },
  sampling: { name: 'Sampling', about: 'Turning logits into the next token.' },
  'other kernels': { name: 'Other kernels', about: 'Everything else running on the GPU during the step.' },
  'host gap': { name: 'CPU gaps', about: 'Time the GPU sits idle waiting on the host CPU between kernel launches.' },
  prefill: { name: 'Prefill', about: 'Processing prompt tokens before the first output token.' },
  step: { name: 'Whole step', about: 'One decode step, end to end.' },
}
export const phaseName = (p: string) => PHASES[p]?.name ?? p

export function regimeName(r: string) {
  const d = r.match(/^decode b(\d+) @(\w+)/)
  if (d) return `Decode · ${d[1]} ${+d[1] === 1 ? 'request' : 'requests'} · ${d[2]} context`
  const p = r.match(/^prefill (\d+) tok/)
  if (p) return `Prefill · ${(+p[1]).toLocaleString()}-token prompt`
  return r
}

export const SUBSYSTEMS: { id: string; name: string; about: string; re: RegExp }[] = [
  { id: 'moe', name: 'MoE experts', about: 'Routing each token to active experts and running their matrix multiplies.', re: /\bmoe\b|expert|grouped.?gemm|w13|\bw2\b/i },
  { id: 'gdn', name: 'Recurrent layers (GDN)', about: 'Gated DeltaNet linear-attention layers and their running state.', re: /\bgdn\b|recurrent|conv1d|linear.?attn/i },
  { id: 'attn', name: 'Attention (QSA / MLA)', about: 'Full-attention layers: projections, block scoring, top-k, and KV reads.', re: /\bqsa\b|attention|qkvi|rope|kv.?store|split-?kv/i },
  { id: 'hc', name: 'Hyper-connections + norms', about: 'Residual mixing and normalisation around every layer.', re: /\bhc\b|hyper|norm|elementwise|\bple\b/i },
  { id: 'sample', name: 'LM head + sampling', about: 'Final projection to the vocabulary and picking the next token.', re: /sampl|lm.?head|logprob|top-?k sampler/i },
  { id: 'spec', name: 'Speculative decoding', about: 'The draft head (MTP) and verifying its tokens.', re: /spec|mtp|draft|verify/i },
  { id: 'prefill', name: 'Prefill + cache', about: 'Prompt processing, chunking, and prefix-cache reuse.', re: /prefill|chunk|admission|prefix|checkpoint/i },
]

export const PLAIN_SPECS: {
  re: RegExp
  title: string
  plain: string
  figure?: string
  figureLabel?: string
  area: string
  discoveredIn?: string
  chapterId?: string
}[] = [
  { re: /Window-only SWA KV publish/i, area: 'Memory', title: 'Fits 6.2× more context in GPU memory', figure: '6.2×', figureLabel: 'KV cache vs starting engine (1.76× vLLM)', discoveredIn: 'v15', chapterId: 'v15',
    plain: 'Sliding-window layers only read the last 3 blocks, yet the starting engine pinned all 131 historical blocks (~41 GB of dead HBM). Freezing only the active window expands GPU context from 5.68M → 35.23M tokens with zero evictions.' },
  { re: /prompt-end snapshot retention/i, area: 'Cache', title: 'More of every prompt comes from cache', figure: '96.7%', figureLabel: 'cache hit rate (205 ms TTFT)', discoveredIn: 'v15', chapterId: 'v15',
    plain: 'A clean snapshot is kept at the aligned end of each prompt without splitting the tail, cutting p50 TTFT from 343 ms → 205 ms.' },
  { re: /Continuation tail overlap/i, area: 'Scheduling', title: 'Less idle time between turns', discoveredIn: 'v15', chapterId: 'v15',
    plain: 'The end of one turn overlaps the start of the next with a 4-page lease, the four GPUs launch CUDA graphs with a faster control path, and metrics sync every 5 s.' },
  { re: /8,192-token prefill chunks/i, area: 'Prefill', title: 'Bigger prompt chunks, plus optional CPU tier', figure: '173 ms', figureLabel: 'per 8K-token chunk', discoveredIn: 'v14', chapterId: 'v14',
    plain: 'Prompts are processed 8,192 tokens at a time. An optional 100 GiB Host-DRAM KV tier (tested in v14, where it exposed the 41 GB SWA leak) remains available for >35M-token fleets.' },
  { re: /K1 pipelined decode/i, area: 'Decode', title: 'Faster token-by-token generation', figure: '18.3 ms', figureLabel: '16-user decode step (-36% vs v1)', discoveredIn: 'v8 → v13', chapterId: 'v11_v13',
    plain: 'Pipelined K1 sparse attention (v8), automatic EP4 expert placement (v13), ordered Humming MoE (v2), and a sharded indexer cut 16-request decode from 28.50 ms → 18.31 ms.' },
  { re: /Full 131,072-token context (static build|inference engine)/i, area: 'Build', title: 'Sized for 131K multi-turn coding sessions', figure: '131K', figureLabel: 'token context window', discoveredIn: 'Start · engine', chapterId: 'r5_start',
    plain: 'Dedicated inference engine compiled on real multi-turn coding traces where prompts dominate (86% prefill share at c=16) and KV peaks at 94%.' },
  { re: /UVA zero-copy pinned CPU RAM offload/i, area: 'HBM KV Capacity', title: 'UVA zero-copy FP8 PLE CPU offload + right-sized reserve', figure: '90.6 GB', figureLabel: 'HBM KV (2.09× r3 · exceeds vLLM 85.3 GiB)', discoveredIn: 'Iteration 4 · r4', chapterId: 'integration_r24',
    plain: 'Offloads the 20.5 GB FP8 PLE N-gram table to pinned host RAM with a CUDA-graph-capturable Triton UVA gather, eliminates the 19.1 GiB shard leak, and cuts 1-hr c=16 p90 TTFT −55% (2.27 → 1.02 s) while lifting p90i +59% and throughput +7.4% to 30,302 tok/s.' },
  { re: /prefix-state persistence/i, area: 'Speculation & KV', title: 'Warm-prefix speculation + boundary-retention KV', figure: '2.01–2.06', figureLabel: 'accepted tok/step across 87–91% warm hits', discoveredIn: 'Iteration 2 · r2', chapterId: 'integration_r20',
    plain: 'Persists shifted 288 KiB MTP-2 draft state across warm prefix hits and adds GPU-only gmu=0.93 boundary-retention + short-first scheduling with 0 errors across all official 3,600 s runs.' },
  { re: /Fused SM90 QSA prefill|Batched MTP speculative decoding/i, area: 'Fused Prefill & GEMMs', title: 'Fused SM90 sparse prefill + merged GDN/QSA GEMMs', figure: '979.8 ms', figureLabel: '36K prefill (−31.8% · 96.89% GSM8K)', discoveredIn: 'Iteration 3 · r3', chapterId: 'integration_final',
    plain: 'Fused SM90 QSA prefill, merged QSA/GDN input projections, and varlen causal_conv1d+SiLU cut 36K prefill from 1,439 → 979.8 ms with 96.89% GSM8K accuracy.' },
  { re: /Independent (static build|inference engine) decoupled/i, area: 'Regime Separation', title: 'Compiled separately from the 40K short-prompt build', figure: '86%', figureLabel: 'prefill share at 131K (vs 11% at 40K)', discoveredIn: undefined, chapterId: undefined,
    plain: 'Same Qwen4 model on the same 1× H200 hits completely different bottlenecks at 131K than at 40K — Arc ships independent inference engines instead of one compromised server.' },
  { re: /Coupled GDN \+ Causal Conv1d/i, area: 'Cache', title: 'A prompt cache that works for a hybrid model', figure: '86.2%', figureLabel: 'cache hit rate at 8u (81.3% at 16u)', discoveredIn: 'Stable · r801', chapterId: 'r801',
    plain: 'Qwen4 mixes attention with recurrent (GDN) layers whose state is normally uncacheable. Arc autonomously checkpointed that recurrent state alongside the KV cache.' },
  { re: /CUDA-graphed prefill/i, area: 'Prefill & Speculation', title: 'Graphed prefills + batched speculation at every load', figure: '2.09', figureLabel: 'tokens accepted/step (Nightly · +28% vs Stable)', discoveredIn: 'Nightly · r802-1-8', chapterId: 'r802_1_8',
    plain: 'CUDA-graphed prefill & short tails paired with batched MTP k=2 speculative decoding across c=1..16 lift throughput from 13,505 → 17,243 tok/s (c=16) and 359 p90 tok/s/u at c=1.' },
  { re: /Fused 4-in-1 attention input projection/i, area: 'Attention', title: 'Four times fewer matrix multiplies in attention', figure: '48 → 12', figureLabel: 'GEMMs per pass', discoveredIn: 'Stable · r801', chapterId: 'r801',
    plain: 'The attention input projections are fused into one, and decode attention is split across the KV cache with overlapped kernel launches (PDL).' },
  { re: /BV=32 fused GDN verify/i, area: 'Recurrent & MoE', title: 'Fused recurrent verify + bucketed FP8 MoE decode', figure: '5.6×', figureLabel: 'total climb gain vs starting engine', discoveredIn: 'Nightly · r802-1-8', chapterId: 'r802_1_8',
    plain: 'Recurrent (GDN) layers verify draft tokens in a single BV=32 PDL kernel and commit state in one batched 3D launch, alongside 64-row bucketed FP8 MoE decode.' },
]
export function plainSpec(text: string) {
  const hit = PLAIN_SPECS.find((p) => p.re.test(text))
  if (hit) return hit
  const title = text.split(/[(:]/)[0].trim()
  return { re: /./, area: 'Change', title: title.length > 70 ? title.slice(0, 68) + '…' : title, plain: '', figure: undefined, figureLabel: undefined, discoveredIn: undefined, chapterId: undefined }
}

export const PARAMS: Record<string, { name: string; group: string; about?: string; fmt?: (v: unknown) => string }> = {
  max_context: { name: 'Context length', group: 'Model', fmt: (v) => `${Number(v).toLocaleString()} tokens` },
  gpu_hbm_gb: { name: 'GPU memory', group: 'Model', fmt: (v) => `${v} GB per GPU` },
  gmu: { name: 'Memory reserved by the engine', group: 'Model', about: 'Fraction of GPU memory reserved for weights + KV cache.', fmt: (v) => `${Math.round(Number(v) * 100)}%` },
  attn_tp: { name: 'Attention tensor-parallel', group: 'Parallelism' },
  ep: { name: 'Expert parallel', group: 'Parallelism' },
  cp: { name: 'Context parallel', group: 'Parallelism' },
  max_batch: { name: 'Max running requests', group: 'Batching', about: 'Most requests decoded together in one step.' },
  max_batch_tokens: { name: 'Max tokens per step', group: 'Batching' },
  chunk_prefill_tokens: { name: 'Prefill chunk', group: 'Batching', about: 'Prompts are processed in chunks of this many tokens.', fmt: (v) => `${Number(v).toLocaleString()} tokens` },
  prefill_chunk_tokens: { name: 'Prefill chunk', group: 'Batching', fmt: (v) => `${Number(v).toLocaleString()} tokens` },
  prefill_budget_while_decoding: { name: 'Prefill tokens while decoding', group: 'Batching', fmt: (v) => `${Number(v).toLocaleString()} tokens` },
  chunk_prefill_batches: { name: 'Graphed prefill batches', group: 'Batching', fmt: (v) => (Array.isArray(v) ? v.join(', ') : String(v)) },
  short_prefill_max_tokens: { name: 'Short-prompt graph length', group: 'Batching', fmt: (v) => `≤ ${v} tokens` },
  short_prefill_batches: { name: 'Short-prompt graph batches', group: 'Batching', fmt: (v) => (Array.isArray(v) ? v.join(', ') : String(v)) },
  mixed_batch_graph_partition: { name: 'Mixed prefill + decode graphs', group: 'Batching' },
  decode_turns: { name: 'Decode turns', group: 'Batching', fmt: (v) => (Array.isArray(v) ? v.join(', ') : String(v)) },
  draft_tokens: { name: 'Draft tokens', group: 'Speculative decoding', about: 'Tokens the draft head proposes per step.' },
  spec_max_batch: { name: 'Speculation up to', group: 'Speculative decoding', fmt: (v) => `${v} requests` },
  mtp_prefix_persist: { name: 'Draft state cached with prompts', group: 'Speculative decoding' },
  state_block_tokens: { name: 'Recurrent-state checkpoint every', group: 'Cache', fmt: (v) => `${Number(v).toLocaleString()} tokens` },
  window_publish: { name: 'Window-only KV snapshots', group: 'Cache' },
  host_tier_pinned_gb: { name: 'CPU-memory KV cache', group: 'Cache', fmt: (v) => `${v} GiB` },
  broadcast_chunk_bytes: { name: 'KV broadcast chunk', group: 'Cache', fmt: (v) => `${Math.round(Number(v) / 2 ** 20)} MiB` },
  continuation_tail_overlap: { name: 'Overlap turn tails', group: 'Scheduling' },
  fast_tp_control: { name: 'Fast multi-GPU graph control', group: 'Scheduling' },
  metrics_interval_secs: { name: 'Metrics interval', group: 'Scheduling', fmt: (v) => `${v} s` },
  moe_decode_mode: { name: 'MoE decode kernel', group: 'Kernels' },
  qsa_decode_mode: { name: 'Attention decode kernel', group: 'Kernels' },
  decode_pdl: { name: 'Overlapped kernel launch (PDL)', group: 'Kernels' },
  gdn_fused_verify: { name: 'Fused recurrent verify', group: 'Kernels' },
  gdn_verify_pdl: { name: 'PDL on recurrent verify', group: 'Kernels' },
}
