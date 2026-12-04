// Linear and log scales with clean ticks.
export interface Scale {
  (v: number): number;
  log: boolean;
  domain: [number, number];
  ticks: number[];
}

function niceStep(span: number, count: number): number {
  const raw = span / Math.max(1, count);
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}

export function linear(min: number, max: number, r0: number, r1: number, count = 5, fromZero = true): Scale {
  let lo = fromZero ? Math.min(0, min) : min;
  let hi = max <= lo ? lo + 1 : max;
  const step = niceStep(hi - lo, count);
  lo = Math.floor(lo / step) * step;
  hi = Math.ceil((hi * 1.04) / step) * step;
  const ticks: number[] = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toPrecision(12));
  const f = ((v: number) => r0 + ((v - lo) / (hi - lo)) * (r1 - r0)) as Scale;
  f.log = false;
  f.domain = [lo, hi];
  f.ticks = ticks;
  return f;
}

export function log(min: number, max: number, r0: number, r1: number): Scale {
  const steps = [1, 2, 5];
  const below = (v: number) => {
    const e = Math.floor(Math.log10(v));
    const c = [...steps].reverse().map((s) => s * 10 ** e).find((x) => x <= v * 1.0000001);
    return c ?? 10 ** e;
  };
  const above = (v: number) => {
    const e = Math.floor(Math.log10(v));
    const c = steps.map((s) => s * 10 ** e).find((x) => x >= v * 0.9999999);
    return c ?? 10 ** (e + 1);
  };
  const lo = below(min / 1.15);
  const hi = above(max * 1.15);
  const l0 = Math.log10(lo);
  const l1 = Math.log10(hi);
  const f = ((v: number) => r0 + ((Math.log10(Math.max(v, 1e-12)) - l0) / (l1 - l0)) * (r1 - r0)) as Scale;
  f.log = true;
  f.domain = [lo, hi];
  let ticks: number[] = [];
  for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) for (const s of steps) {
    const v = s * 10 ** e;
    if (v >= lo * 0.999 && v <= hi * 1.001) ticks.push(+v.toPrecision(6));
  }
  if (ticks.length > 9) ticks = ticks.filter((v) => /^1|^5/.test(v.toExponential()) );
  if (ticks.length > 9) ticks = ticks.filter((v) => v.toExponential().startsWith('1'));
  f.ticks = ticks;
  return f;
}

/** A log axis when the data spans more than `ratio` times, else linear from zero. */
export function auto(min: number, max: number, r0: number, r1: number, ratio = 8): Scale {
  return min > 0 && max / min > ratio ? log(min, max, r0, r1) : linear(min, max, r0, r1);
}
