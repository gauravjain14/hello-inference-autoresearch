// Chart and data colours, by role. Each is a CSS custom property from styles/tokens.css, so light and dark swap in one
// place. The three series colours are the dataviz reference palette's violet, orange and aqua, checked all-pairs with
// its validator in both modes (see tokens.css); a chart never carries more than these three identity colours.
export const SERIES = {
  ours: 'var(--series-ours)',
  vllm: 'var(--series-vllm)',
  sglang: 'var(--series-sglang)',
  fourth: 'var(--series-4)',
  muted: 'var(--series-muted)',
  faint: 'var(--series-faint)',
  surface: 'var(--chart-surface)',
} as const;

/** Colours for up to three compared items (plan candidates and the like), in the validated order. */
export const SLOTS = [SERIES.ours, SERIES.vllm, SERIES.sglang] as const;
export const slot = (i: number): string => SLOTS[i] ?? SERIES.muted;

/** A memory breakdown: neutral ink for what is fixed, one colour for the KV cache that serves users. */
export const MEMORY = { weights: 'var(--text-2)', working: 'var(--series-muted)', kv: SERIES.sglang, reserve: SERIES.faint } as const;
