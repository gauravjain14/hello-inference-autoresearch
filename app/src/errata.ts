// Parts of our engine whose result was withdrawn. Nothing here names a model, a GPU, a run or a part: it all comes from
// the records of the run's own model and GPU (tested.ts reads them; an `erratum` record lists what it withdraws).
// If those records cannot be read, the app says so. It never fills the gap with a claim of its own.
import type { PairInfo } from './tested';

/** null: nothing to say about this part. */
export function partMark(part: string, info: PairInfo): { word: string; line: string } | null {
  if (info.state === 'unknown' || info.verdict === 'unreadable') return { word: 'could not check our records', line: 'We could not check our records for this part.' };
  const e = info.withdrawn.find((w) => w.parts.some((t) => t.includes(part)));
  if (!e) return null;
  const failed = typeof info.verdict === 'object' && !info.verdict.oneChange && info.verdict.bad ? info.verdict : null;
  return { word: 'not qualified', line: failed ? `Not qualified: the engine that uses it failed its check here (${failed.source}).` : `Not qualified: its result was withdrawn (${e.source}).` };
}
