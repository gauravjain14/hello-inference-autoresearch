// Number, money, time and id formatting. One place, so every screen says a number the same way.

const nf0 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2, minimumFractionDigits: 2 });

export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** Integers with separators; small values keep sensible precision (0.93, 76.8). */
export function num(v: number | null | undefined): string {
  if (!isNum(v)) return '';
  const a = Math.abs(v);
  if (a >= 1000) return nf0.format(v);
  if (a >= 100) return nf0.format(v);
  if (a >= 10) return trimZeros(nf1.format(v));
  if (a >= 1) return trimZeros(nf2.format(v));
  if (a === 0) return '0';
  return trimZeros(v.toPrecision(2));
}

function trimZeros(s: string): string {
  return s.includes('.') ? s.replace(/\.?0+$/, '') : s;
}

export function int(v: number | null | undefined): string {
  return isNum(v) ? nf0.format(Math.round(v)) : '';
}

/** Axis ticks in one style per axis: full under 10,000; K/M when the axis reaches 10,000. */
export function axisFormatter(ticks: number[]): (v: number) => string {
  const max = Math.max(...ticks.map(Math.abs));
  if (max < 1e4) return (v) => compact(v);
  return (v) => {
    const a = Math.abs(v);
    if (a >= 1e6) return `${trimZeros((v / 1e6).toPrecision(3))}M`;
    if (a >= 1e3) return `${trimZeros((v / 1e3).toPrecision(3))}K`;
    return compact(v);
  };
}

/** Axis ticks: 1,000 / 10K / 1.5M */
export function compact(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e6) return `${trimZeros((v / 1e6).toFixed(1))}M`;
  if (a >= 1e4) return `${trimZeros((v / 1e3).toFixed(1))}K`;
  if (a >= 1) return nf0.format(v);
  return trimZeros(v.toPrecision(2));
}

export function usd(v: number | null | undefined, opts: { cents?: boolean } = {}): string {
  if (!isNum(v)) return '';
  const cents = opts.cents ?? Math.abs(v) < 1000;
  return (v < 0 ? '-$' : '$') + (cents ? nf2.format(Math.abs(v)) : nf0.format(Math.abs(v)));
}

export function usdShort(v: number | null | undefined): string {
  if (!isNum(v)) return '';
  return Math.abs(v) >= 100 || Number.isInteger(v) ? `$${nf0.format(v)}` : `$${nf2.format(v)}`;
}

export function pct(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return '';
  return `${trimZeros((v * 100).toFixed(digits))}%`;
}

export function signedPct(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return '';
  const s = trimZeros(Math.abs(v).toFixed(digits));
  return `${v >= 0 ? '+' : '−'}${s}%`;
}

/** 0.085 -> "0.09×", 1.64 -> "1.6×", 5.28 -> "5.3×", 12.4 -> "12×" */
export function ratio(r: number | null | undefined): string {
  if (!isNum(r)) return '';
  if (r < 1) return `${r.toFixed(2)}×`;
  if (r < 10) return `${r.toFixed(1)}×`;
  return `${Math.round(r)}×`;
}

/** Scientific values like KL: 6.4 × 10⁻³ */
export function sci(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return '';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 0.01 && a < 1000) return trimZeros(v.toFixed(a >= 1 ? 2 : 3));
  const e = Math.floor(Math.log10(a));
  const m = v / 10 ** e;
  return `${trimZeros(m.toFixed(digits - 1))} × 10${sup(e)}`;
}

function sup(n: number): string {
  const map: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  return String(n).split('').map((c) => map[c] ?? c).join('');
}

export function seconds(v: number | null | undefined): string {
  if (!isNum(v)) return '';
  if (v < 1) return `${trimZeros((v * 1000).toFixed(0))} ms`;
  if (v < 10) return `${trimZeros(v.toFixed(2))} s`;
  if (v < 100) return `${trimZeros(v.toFixed(1))} s`;
  return `${nf0.format(v)} s`;
}

export function micros(v: number | null | undefined): string {
  if (!isNum(v)) return '';
  if (v >= 1000) return `${trimZeros((v / 1000).toFixed(2))} ms`;
  return `${trimZeros(v.toFixed(1))} µs`;
}

export function duration(sec: number | null | undefined): string {
  if (!isNum(sec) || sec < 0) return '';
  if (sec < 60) return `${Math.round(sec)} s`;
  const m = Math.round(sec / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  const mm = m % 60;
  if (h < 48) return mm ? `${h} h ${mm} min` : `${h} h`;
  const d = Math.floor(h / 24);
  const hh = h % 24;
  return hh ? `${d} d ${hh} h` : `${d} d`;
}

export function hours(h: number | null | undefined): string {
  if (!isNum(h)) return '';
  if (h < 1) return `${Math.round(h * 60)} min`;
  return `${trimZeros(h.toFixed(h < 10 ? 1 : 0))} h`;
}

export function ago(t: number | null | undefined, now = Date.now() / 1000): string {
  if (!isNum(t)) return '';
  const d = Math.max(0, now - t);
  if (d < 45) return 'just now';
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) return `${Math.round(d / 3600)} h ago`;
  return `${Math.round(d / 86400)} d ago`;
}

const dtf = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false });
const tf = new Intl.DateTimeFormat('en-US', { hour: '2-digit', minute: '2-digit', hour12: false });
const dfull = new Intl.DateTimeFormat('en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false, timeZoneName: 'short' });

export function dateTime(t: number | null | undefined): string {
  return isNum(t) ? dtf.format(new Date(t * 1000)) : '';
}

export function clock(t: number | null | undefined): string {
  return isNum(t) ? tf.format(new Date(t * 1000)) : '';
}

/** The time of day when it is today, else the date and time ("Dec 1, 23:36"). */
export function stamp(t: number | null | undefined): string {
  if (!isNum(t)) return '';
  return new Date(t * 1000).toDateString() === new Date().toDateString() ? clock(t) : dateTime(t);
}

export function dateFull(t: number | null | undefined): string {
  return isNum(t) ? dfull.format(new Date(t * 1000)) : '';
}

/** Long ids: keep the readable head and the tail. */
export function shortId(id: string, max = 24): string {
  if (!id || id.length <= max) return id;
  const head = Math.ceil((max - 1) * 0.62);
  const tail = max - 1 - head;
  return `${id.slice(0, head)}…${id.slice(-tail)}`;
}

export function shortSha(sha: string | null | undefined, n = 10): string {
  return sha ? sha.slice(0, n) : '';
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${int(n)} ${n === 1 ? one : many}`;
}

export function cap(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}
