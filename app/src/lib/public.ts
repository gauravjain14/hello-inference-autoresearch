// Public, read-only build of the console (VITE_ARC_PUBLIC=1).
//
// The public site has no backend of its own: every GET the app makes is served from a
// static snapshot exported by scripts/export_public_snapshot.py, and every write
// (launch, stop, hold, nudge, policy edits) is removed from the UI and refused in code.
// The only thing a visitor can send anywhere is a model request, which goes to a
// separate vote-collecting Worker (site/request-worker) that cannot launch anything.

export const PUBLIC = import.meta.env.VITE_ARC_PUBLIC === '1'

/** Where the vote-collecting Worker lives (e.g. https://requests.example.dev). */
export const REQUEST_API = (import.meta.env.VITE_ARC_REQUEST_API as string | undefined)?.replace(/\/$/, '') ?? ''

/** Cloudflare Turnstile site key (public by design). */
export const TURNSTILE_SITEKEY = (import.meta.env.VITE_ARC_TURNSTILE_SITEKEY as string | undefined) ?? ''

/** Public repository URL, shown on the request page when set. */
export const REPO_URL = (import.meta.env.VITE_ARC_REPO_URL as string | undefined) ?? ''

const DATA_BASE = `${import.meta.env.BASE_URL}data/`

/**
 * Map an API URL used by the app to the static file the exporter wrote for it.
 * Must stay identical to snapshot_path() in scripts/export_public_snapshot.py.
 *   /api/app/targets                              -> data/api/app/targets.json
 *   /api/app/runs/R/ledger?stream=points&limit=2000 -> data/api/app/runs/R/ledger__stream_points_limit_2000.json
 */
export function snapshotPath(url: string): string {
  const [path, query] = url.replace(/^\//, '').split('?', 2)
  const safe = decodeURIComponent(path)
  return safe + (query ? `__${decodeURIComponent(query).replace(/[&=]/g, '_')}` : '') + '.json'
}

export function snapshotUrl(url: string): string {
  // Re-encode each path segment so ids with unusual characters still resolve on a static host.
  return DATA_BASE + snapshotPath(url).split('/').map(encodeURIComponent).join('/')
}

export type SnapshotManifest = { generated_at: string; source: string; urls: string[] }

let manifest: Promise<SnapshotManifest | null> | null = null
export function loadManifest(): Promise<SnapshotManifest | null> {
  if (!manifest) {
    manifest = fetch(`${DATA_BASE}manifest.json`, { cache: 'no-cache' })
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null)
  }
  return manifest
}

/** Hardware a visitor may request. Upper limits per the release plan; GB300 is not offered on Modal. */
export const REQUEST_HARDWARE = [
  { gpu: 'H100', memGb: 80, counts: [1, 2, 4, 8] },
  { gpu: 'H200', memGb: 141, counts: [1, 2, 4, 8] },
  { gpu: 'B300', memGb: 288, counts: [1, 2, 4] },
] as const
