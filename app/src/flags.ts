// Settings that change after a release without a new build (public/app-flags.json).
// registry_corrected_at: when the corrected feature registry went live (unix seconds), or null while it has not.
// Resuming a run launched before that may keep unproven features on, so Resume is off for it. If the file is missing or
// unreadable, Resume is off for every run: the safe side.
export const RESUME_OFF_NOTE = 'Resume is off for older runs while we fix how they reuse features';
let correctedAt: number | null = null;
export const flagsReady: Promise<void> = fetch('/app-flags.json', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null))
  .then((j) => { const t = j?.registry_corrected_at; correctedAt = typeof t === 'number' && Number.isFinite(t) && t > 0 ? t : null; }).catch(() => { correctedAt = null; });

/** Launched before the registry correction, or with no launch time we can trust. */
export const resumeOff = (run: { created?: number | null }): boolean => !(correctedAt !== null && typeof run.created === 'number' && run.created > correctedAt);
