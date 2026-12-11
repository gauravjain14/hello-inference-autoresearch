/**
 * "Optimize this model" requests for the public Arc site, on Cloudflare (a Worker and one D1 database).
 *
 * Visitors vote for a model and a hardware config; the owner reads the tally and launches runs by hand. This Worker
 * only stores votes: nothing here starts, queues or touches a run.
 *
 * Routes (JSON; every error is {ok:false, error:"<sentence>"}):
 * - OPTIONS *               CORS preflight, answered only for the page origins in ALLOWED_ORIGINS.
 * - GET  /v1/health         {ok:true}
 * - POST /v1/requests       One vote. The Origin must be allowed, the Turnstile check must pass, the model must be a
 *                           public Hugging Face repo, and its weights must fit the GPUs (when HF says how big they are).
 *                           One vote per visitor and config; 10 new votes per visitor per rolling 24 h; 5,000 per UTC day.
 * - GET  /v1/requests/top   The public tally (never the notes), cached for 60 s.
 * - GET  /v1/admin/requests Owner only (Authorization: Bearer ADMIN_TOKEN): every vote with its note, newest first,
 *                           at most 1,000; ?format=csv for a spreadsheet. Without ADMIN_TOKEN the route does not exist.
 *
 * A visitor is SHA-256(IP_SALT + address), with IPv6 counted by /64; the address itself is never stored or logged.
 */

export interface Env {
  DB: D1Database;
  ALLOWED_ORIGINS: string; // comma-separated page origins
  TURNSTILE_SECRET?: string; // secret
  IP_SALT?: string; // secret
  ADMIN_TOKEN?: string; // secret; unset (or shorter than 16 characters) disables the admin route
}

type Gpu = 'H100' | 'H200' | 'B300';
const GPUS: Gpu[] = ['H100', 'H200', 'B300'];
const HBM_GB: Record<Gpu, number> = { H100: 80, H200: 141, B300: 288 };
const COUNTS: Record<Gpu, number[]> = { H100: [1, 2, 4, 8], H200: [1, 2, 4, 8], B300: [1, 2, 4] };
const TRAFFIC = ['short', 'agentic', 'other'];
const MODEL_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9._-]{1,96}$/;
// Bytes per parameter by safetensors dtype; any other dtype counts as 2.
const DTYPE_BYTES = new Map<string, number>([
  ['F64', 8], ['I64', 8], ['U64', 8],
  ['F32', 4], ['I32', 4], ['U32', 4],
  ['BF16', 2], ['F16', 2], ['I16', 2], ['U16', 2],
  ['F8_E4M3', 1], ['F8_E5M2', 1], ['F8_E8M0', 1], ['I8', 1], ['U8', 1], ['BOOL', 1],
]);
const FIT_FRACTION = 0.85; // weights may use at most this share of HBM; the rest is KV cache and activations

const MAX_BODY_BYTES = 4096;
const MAX_LIVE_BYTES = 256 * 1024;
const RUN_ID_RE = /^[A-Za-z0-9._-]{1,120}$/;
const LIVE_CACHE_S = 15;
const MAX_NOTE_CHARS = 280;
const MAX_TOKEN_CHARS = 2048;
const PER_VISITOR_PER_DAY = 10;
const ALL_PER_UTC_DAY = 5000;
const DAY_MS = 86_400_000;
const HF_TIMEOUT_MS = 3000;
const TURNSTILE_TIMEOUT_MS = 5000;
const HF_FOUND_TTL_MS = DAY_MS;
const HF_MISSING_TTL_MS = 3_600_000; // re-check a missing repo after an hour; it may have just gone public
const TOP_MAX = 50;
const TOP_DEFAULT = 10;
const TOP_CACHE_S = 60;
const ADMIN_MAX_ROWS = 1000;

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly headers: Record<string, string> = {},
  ) {
    super(message);
  }
}

const bad = (message: string) => new HttpError(400, message);

function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      ...headers,
    },
  });
}

const fail = (status: number, error: string, headers: Record<string, string> = {}) => json({ ok: false, error }, status, headers);
const notAllowed = (methods: string) => fail(405, 'Method not allowed', { Allow: `${methods}, OPTIONS` });

/** The request's Origin if it is one of the allowed page origins, else null. */
function allowedOrigin(req: Request, env: Env): string | null {
  const origin = req.headers.get('Origin');
  if (!origin) return null;
  const allowed = (env.ALLOWED_ORIGINS ?? '').split(',').map((s) => s.trim()).filter(Boolean);
  return allowed.includes(origin) ? origin : null;
}

function withCors(res: Response, origin: string | null): Response {
  const out = new Response(res.body, res);
  out.headers.append('Vary', 'Origin');
  if (origin) out.headers.set('Access-Control-Allow-Origin', origin);
  return out;
}

export default {
  async fetch(req: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(req.url);
    const origin = allowedOrigin(req, env);
    let res: Response;
    try {
      res = await route(req, env, ctx, url, origin);
    } catch (err) {
      if (err instanceof HttpError) {
        res = fail(err.status, err.message, err.headers);
      } else {
        console.log(JSON.stringify({ error: String((err as Error)?.message ?? err).slice(0, 300), path: url.pathname }));
        res = fail(500, 'Something went wrong on our side, please try again');
      }
    }
    return url.pathname.startsWith('/v1/admin/') ? res : withCors(res, origin);
  },
} satisfies ExportedHandler<Env>;

async function route(req: Request, env: Env, ctx: ExecutionContext, url: URL, origin: string | null): Promise<Response> {
  if (req.method === 'OPTIONS') return preflight(origin);
  if (url.pathname.startsWith('/v1/live/')) {
    const rid = decodeURIComponent(url.pathname.slice('/v1/live/'.length));
    return req.method === 'GET' ? getLiveTree(env, rid) : notAllowed('GET');
  }
  if (url.pathname.startsWith('/v1/admin/live/')) {
    if ((env.ADMIN_TOKEN ?? '').length < 16) return fail(404, 'Not found');
    const rid = decodeURIComponent(url.pathname.slice('/v1/admin/live/'.length));
    return req.method === 'POST' || req.method === 'PUT' ? putLiveTree(req, env, rid) : notAllowed('POST, PUT');
  }
  switch (url.pathname) {
    case '/v1/health':
      return req.method === 'GET' ? json({ ok: true }) : notAllowed('GET');
    case '/v1/requests':
      return req.method === 'POST' ? submit(req, env, ctx, url, origin) : notAllowed('POST');
    case '/v1/requests/top':
      return req.method === 'GET' ? top(env, ctx, url) : notAllowed('GET');
    case '/v1/admin/requests':
      if ((env.ADMIN_TOKEN ?? '').length < 16) return fail(404, 'Not found');
      return req.method === 'GET' ? admin(req, env, url) : notAllowed('GET');
  }
  return fail(404, 'Not found');
}

function preflight(origin: string | null): Response {
  if (!origin) return fail(403, 'This site may not send requests here');
  return new Response(null, {
    status: 204,
    headers: {
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
      'Access-Control-Max-Age': '86400',
    },
  });
}

// ---------------------------------------------------------------------------------------------------------------
// POST /v1/requests

interface Vote {
  model: string;
  gpu: Gpu;
  count: number;
  traffic: string;
  note: string | null;
  token: string;
}

interface Fit {
  weights_gb: number | null;
  hbm_gb: number;
  fits: boolean | null;
}

async function submit(req: Request, env: Env, ctx: ExecutionContext, url: URL, origin: string | null): Promise<Response> {
  if (!origin) throw new HttpError(403, 'Requests are accepted only from the Arc site');
  if (!env.TURNSTILE_SECRET || !env.IP_SALT) throw new HttpError(503, 'Requests are not open right now, please try again later');

  let body: unknown;
  try {
    body = JSON.parse(await readBody(req));
  } catch (err) {
    if (err instanceof HttpError) throw err;
    throw bad('The request body is not valid JSON');
  }
  const vote = validate(body);

  // The bot check comes before any database or Hugging Face work.
  const ip = req.headers.get('CF-Connecting-IP') ?? '';
  if (!(await turnstileOk(env.TURNSTILE_SECRET, vote.token, ip))) throw new HttpError(403, 'Bot check failed, please retry');

  const visitor = await sha256Hex(env.IP_SALT + addressKey(ip));
  const modelKey = vote.model.toLowerCase();
  const config = [modelKey, vote.gpu, vote.count, vote.traffic] as const;
  const hbmGb = vote.count * HBM_GB[vote.gpu];
  const now = Date.now();

  // A repeat of the same vote is answered, not counted (and not held against the limits).
  const again = await repeatVote(env, visitor, config, hbmGb);
  if (again) return again;

  await checkLimits(env, visitor, now);

  const weightsBytes = await modelWeightBytes(env, vote.model, modelKey, now);
  const fit: Fit = { weights_gb: null, hbm_gb: hbmGb, fits: null };
  if (weightsBytes !== null) {
    fit.weights_gb = Math.round(weightsBytes / 1e8) / 10;
    fit.fits = weightsBytes <= FIT_FRACTION * hbmGb * 1e9;
    if (!fit.fits) throw new HttpError(422, tooBig(weightsBytes, vote.gpu, vote.count));
  }

  // The insert re-checks the limits itself, so two requests racing each other cannot pass them together.
  const dayStart = Math.floor(now / DAY_MS) * DAY_MS;
  const [inserted, tally] = await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO votes (created_at, ip_hash, model, model_key, gpu, gpu_count, traffic, note, weights_gb, fits)
       SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10
       WHERE (SELECT COUNT(*) FROM votes WHERE ip_hash = ?2 AND created_at > ?11) < ?12
         AND (SELECT COUNT(*) FROM votes WHERE created_at >= ?13) < ?14
       ON CONFLICT DO NOTHING`,
    ).bind(now, visitor, vote.model, ...config, vote.note, fit.weights_gb, fit.fits ? 1 : null,
      now - DAY_MS, PER_VISITOR_PER_DAY, dayStart, ALL_PER_UTC_DAY),
    countStmt(env, config),
  ]);
  if (!inserted.meta.changes) {
    const raced = await repeatVote(env, visitor, config, hbmGb);
    if (raced) return raced;
    await checkLimits(env, visitor, now);
    throw new HttpError(429, 'Too many requests right now, please try again later');
  }
  const votes = (tally.results[0] as { n: number }).n;
  ctx.waitUntil(caches.default.delete(topCacheKey(url)).catch(() => false));
  console.log(JSON.stringify({ vote: 'accepted', model: vote.model, gpu: vote.gpu, count: vote.count, traffic: vote.traffic, votes }));
  return json({ ok: true, duplicate: false, votes, fit });
}

function validate(body: unknown): Vote {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) {
    throw bad('Send a JSON object with model, gpu, count, traffic and token');
  }
  const b = body as Record<string, unknown>;

  const model = typeof b.model === 'string' ? b.model.trim() : '';
  if (!MODEL_RE.test(model) || model.includes('..')) throw bad('Use a Hugging Face model id like org/name');

  const gpu = GPUS.find((g) => g === b.gpu);
  if (!gpu) throw bad('Choose H100, H200 or B300');

  const counts = COUNTS[gpu];
  if (typeof b.count !== 'number' || !counts.includes(b.count)) {
    const choices = `${counts.slice(0, -1).join(', ')} or ${counts[counts.length - 1]}`;
    throw bad(`${gpu} goes up to ${counts[counts.length - 1]} GPUs: choose ${choices}`);
  }

  if (typeof b.traffic !== 'string' || !TRAFFIC.includes(b.traffic)) throw bad('Choose short, agentic or other traffic');

  let note: string | null = null;
  if (b.note !== undefined && b.note !== null) {
    if (typeof b.note !== 'string') throw bad('The note must be text');
    const clean = b.note
      .replace(/[\t\n\r]+/g, ' ')
      .replace(/[\p{Cc}‪-‮⁦-⁩]/gu, '') // control characters and bidi overrides
      .replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '�') // lone surrogates
      .trim();
    if ([...clean].length > MAX_NOTE_CHARS) throw bad(`Keep the note to ${MAX_NOTE_CHARS} characters`);
    note = clean || null;
  }

  const token = typeof b.token === 'string' ? b.token : '';
  return { model, gpu, count: b.count, traffic: b.traffic, note, token };
}

/** The body as text, refusing more than maxBytes however it is sent. */
async function readBody(req: Request, maxBytes: number = MAX_BODY_BYTES): Promise<string> {
  const tooLarge = () => new HttpError(413, `The request is too large (${Math.round(maxBytes / 1024)} KB at most)`);
  if (Number(req.headers.get('Content-Length') ?? 0) > maxBytes) throw tooLarge();
  if (!req.body) return '';
  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBytes) {
      await reader.cancel().catch(() => undefined);
      throw tooLarge();
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) {
    bytes.set(c, at);
    at += c.byteLength;
  }
  return new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes); // invalid UTF-8 throws: answered as bad JSON
}

async function turnstileOk(secret: string, token: string, ip: string): Promise<boolean> {
  if (!token || token.length > MAX_TOKEN_CHARS) return false;
  const form = new URLSearchParams({ secret, response: token });
  if (ip) form.set('remoteip', ip);
  try {
    const res = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      body: form,
      signal: AbortSignal.timeout(TURNSTILE_TIMEOUT_MS),
    });
    if (!res.ok) return false;
    const out = (await res.json()) as { success?: unknown };
    return out.success === true;
  } catch {
    return false;
  }
}

type Config = readonly [modelKey: string, gpu: Gpu, count: number, traffic: string];

const countStmt = (env: Env, config: Config) =>
  env.DB.prepare('SELECT COUNT(*) AS n FROM votes WHERE model_key = ? AND gpu = ? AND gpu_count = ? AND traffic = ?').bind(...config);

/** The answer to a vote this visitor already cast, or null if it is new. */
async function repeatVote(env: Env, visitor: string, config: Config, hbmGb: number): Promise<Response | null> {
  const [mine, tally] = await env.DB.batch([
    env.DB.prepare(
      'SELECT weights_gb, fits FROM votes WHERE ip_hash = ? AND model_key = ? AND gpu = ? AND gpu_count = ? AND traffic = ?',
    ).bind(visitor, ...config),
    countStmt(env, config),
  ]);
  const row = mine.results[0] as { weights_gb: number | null; fits: number | null } | undefined;
  if (!row) return null;
  const fit: Fit = { weights_gb: row.weights_gb, hbm_gb: hbmGb, fits: row.fits === 1 ? true : null };
  return json({ ok: true, duplicate: true, votes: (tally.results[0] as { n: number }).n, fit });
}

async function checkLimits(env: Env, visitor: string, now: number): Promise<void> {
  const dayStart = Math.floor(now / DAY_MS) * DAY_MS;
  const [mine, all] = await env.DB.batch([
    env.DB.prepare('SELECT COUNT(*) AS n, MIN(created_at) AS first FROM votes WHERE ip_hash = ? AND created_at > ?').bind(visitor, now - DAY_MS),
    env.DB.prepare('SELECT COUNT(*) AS n FROM votes WHERE created_at >= ?').bind(dayStart),
  ]);
  const m = mine.results[0] as { n: number; first: number | null };
  if (m.n >= PER_VISITOR_PER_DAY) {
    const wait = Math.max(60, Math.ceil(((m.first ?? now) + DAY_MS - now) / 1000));
    throw new HttpError(429, `You have sent ${PER_VISITOR_PER_DAY} requests in the last 24 hours, please try again later`, {
      'Retry-After': String(wait),
    });
  }
  if ((all.results[0] as { n: number }).n >= ALL_PER_UTC_DAY) {
    throw new HttpError(429, 'Requests are closed for today', { 'Retry-After': String(Math.ceil((dayStart + DAY_MS - now) / 1000)) });
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Hugging Face lookup and the fit check

/**
 * The model's weight bytes from its safetensors metadata (cached in D1), or null when unknown: no metadata, or
 * Hugging Face slow or failing (the vote is then accepted with an unknown fit). Throws 404 for a missing repo.
 */
async function modelWeightBytes(env: Env, model: string, modelKey: string, now: number): Promise<number | null> {
  const notFound = () => new HttpError(404, 'Model not found on Hugging Face (use a public repo id like org/name)');
  const cached = await env.DB.prepare('SELECT found, weights_bytes, checked_at FROM models WHERE model_key = ?')
    .bind(modelKey)
    .first<{ found: number; weights_bytes: number | null; checked_at: number }>();
  if (cached && now - cached.checked_at < (cached.found ? HF_FOUND_TTL_MS : HF_MISSING_TTL_MS)) {
    if (!cached.found) throw notFound();
    return cached.weights_bytes;
  }

  let meta: { safetensors?: { parameters?: unknown } };
  try {
    // model matches MODEL_RE (no '..'), so it is safe in the path as is; expand keeps the reply small.
    const res = await fetch(`https://huggingface.co/api/models/${model}?expand%5B%5D=safetensors`, {
      headers: { Accept: 'application/json', 'User-Agent': 'inference-autoresearch-requests' },
      signal: AbortSignal.timeout(HF_TIMEOUT_MS),
    });
    if (res.status === 404 || res.status === 401) {
      await remember(env, modelKey, false, null, now);
      throw notFound();
    }
    if (!res.ok) return null; // Hugging Face trouble: not cached, the next vote asks again
    meta = (await res.json()) as typeof meta;
  } catch (err) {
    if (err instanceof HttpError) throw err;
    return null; // timeout, network error or a reply that is not JSON
  }
  const bytes = weightBytes(meta?.safetensors?.parameters);
  await remember(env, modelKey, true, bytes, now);
  return bytes;
}

function remember(env: Env, modelKey: string, found: boolean, bytes: number | null, now: number) {
  return env.DB.prepare(
    `INSERT INTO models (model_key, found, weights_bytes, checked_at) VALUES (?, ?, ?, ?)
     ON CONFLICT (model_key) DO UPDATE SET found = excluded.found, weights_bytes = excluded.weights_bytes, checked_at = excluded.checked_at`,
  )
    .bind(modelKey, found ? 1 : 0, bytes, now)
    .run();
}

/** Weight bytes from safetensors `parameters` (dtype -> parameter count), or null if there are none. */
function weightBytes(params: unknown): number | null {
  if (!params || typeof params !== 'object') return null;
  let total = 0;
  let seen = false;
  for (const [dtype, n] of Object.entries(params as Record<string, unknown>)) {
    if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) continue;
    total += n * (DTYPE_BYTES.get(dtype.toUpperCase()) ?? 2);
    seen = true;
  }
  return seen && total > 0 ? total : null;
}

const gb = (n: number) => Math.round(n).toLocaleString('en-US');

/** Why the weights do not fit, and the smallest config of each GPU type that holds them. */
function tooBig(weightsBytes: number, gpu: Gpu, count: number): string {
  const need = weightsBytes / 1e9;
  const have = count * HBM_GB[gpu];
  let text = `Needs ~${gb(need)} GB of weights; ${count}× ${gpu} holds ${gb(have)} GB`;
  text += need <= have ? `, and about ${Math.round((1 - FIT_FRACTION) * 100)}% must stay free for the KV cache.` : '.';
  const options = GPUS.flatMap((g) => {
    const c = COUNTS[g].find((k) => weightsBytes <= FIT_FRACTION * k * HBM_GB[g] * 1e9);
    return c === undefined ? [] : [{ g, c, total: c * HBM_GB[g] }];
  }).sort((a, b) => a.total - b.total);
  if (options.length) {
    const names = options.map((o) => `${o.c}× ${o.g}`);
    return `${text} Try ${names.length > 1 ? `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}` : names[0]}.`;
  }
  const biggest = GPUS.map((g) => ({ g, c: Math.max(...COUNTS[g]) })).sort((a, b) => b.c * HBM_GB[b.g] - a.c * HBM_GB[a.g])[0];
  return `${text} That is more than any option here holds (the most is ${biggest.c}× ${biggest.g}, ${gb(biggest.c * HBM_GB[biggest.g])} GB).`;
}

// ---------------------------------------------------------------------------------------------------------------
// GET /v1/requests/top

interface TopItem {
  model: string;
  gpu: string;
  count: number;
  traffic: string;
  votes: number;
  last_at: string;
}

interface Top {
  updated_at: string;
  total_votes: number;
  items: TopItem[];
}

/** One cache entry holds the top 50; every limit is a slice of it, and a new vote clears it. */
const topCacheKey = (url: URL) => new Request(new URL('/v1/requests/top?cache=all', url.origin).toString());

async function top(env: Env, ctx: ExecutionContext, url: URL): Promise<Response> {
  let limit = TOP_DEFAULT;
  const asked = url.searchParams.get('limit');
  if (asked !== null && asked !== '') {
    const n = Number(asked);
    if (!Number.isInteger(n) || n < 1) throw bad(`limit must be a whole number from 1 to ${TOP_MAX}`);
    limit = Math.min(n, TOP_MAX);
  }

  const key = topCacheKey(url);
  let data: Top | undefined;
  const hit = await caches.default.match(key).catch(() => undefined);
  if (hit) data = (await hit.json()) as Top;
  if (!data) {
    data = await readTop(env);
    const entry = new Response(JSON.stringify(data), {
      headers: { 'Content-Type': 'application/json', 'Cache-Control': `max-age=${TOP_CACHE_S}` },
    });
    ctx.waitUntil(caches.default.put(key, entry).catch(() => undefined));
  }
  return json({ ...data, items: data.items.slice(0, limit) }, 200, { 'Cache-Control': `public, max-age=${TOP_CACHE_S}` });
}

async function readTop(env: Env): Promise<Top> {
  const [rows, total] = await env.DB.batch([
    // The model is shown as typed in its first vote; the vote count is per exact config.
    env.DB.prepare(
      `SELECT (SELECT model FROM votes f WHERE f.model_key = v.model_key ORDER BY f.id LIMIT 1) AS model,
              gpu, gpu_count, traffic, COUNT(*) AS votes, MAX(created_at) AS last_at
       FROM votes v
       GROUP BY model_key, gpu, gpu_count, traffic
       ORDER BY votes DESC, last_at DESC
       LIMIT ?`,
    ).bind(TOP_MAX),
    env.DB.prepare('SELECT COUNT(*) AS n FROM votes'),
  ]);
  type Row = { model: string; gpu: string; gpu_count: number; traffic: string; votes: number; last_at: number };
  return {
    updated_at: new Date().toISOString(),
    total_votes: (total.results[0] as { n: number }).n,
    items: (rows.results as Row[]).map((r) => ({
      model: r.model,
      gpu: r.gpu,
      count: r.gpu_count,
      traffic: r.traffic,
      votes: r.votes,
      last_at: new Date(r.last_at).toISOString(),
    })),
  };
}

// ---------------------------------------------------------------------------------------------------------------
// GET /v1/admin/requests

async function admin(req: Request, env: Env, url: URL): Promise<Response> {
  if (!(await bearerOk(req, env.ADMIN_TOKEN ?? ''))) {
    return fail(401, 'Admin token required', { 'WWW-Authenticate': 'Bearer' });
  }
  const [rows, total] = await env.DB.batch([
    env.DB.prepare(
      `SELECT id, created_at, model, gpu, gpu_count, traffic, note, weights_gb, fits, ip_hash
       FROM votes ORDER BY created_at DESC, id DESC LIMIT ?`,
    ).bind(ADMIN_MAX_ROWS),
    env.DB.prepare('SELECT COUNT(*) AS n FROM votes'),
  ]);
  type Row = {
    id: number; created_at: number; model: string; gpu: string; gpu_count: number; traffic: string;
    note: string | null; weights_gb: number | null; fits: number | null; ip_hash: string;
  };
  const items = (rows.results as Row[]).map((r) => ({
    id: r.id,
    created_at: new Date(r.created_at).toISOString(),
    model: r.model,
    gpu: r.gpu,
    count: r.gpu_count,
    traffic: r.traffic,
    note: r.note,
    weights_gb: r.weights_gb,
    fits: r.fits === 1 ? true : null,
    visitor: r.ip_hash.slice(0, 12), // enough to spot one visitor's votes
  }));

  if (url.searchParams.get('format') === 'csv') {
    const cols = ['id', 'created_at', 'model', 'gpu', 'count', 'traffic', 'note', 'weights_gb', 'fits', 'visitor'] as const;
    const lines = [cols.join(',')];
    for (const it of items) {
      const cells = [it.id, it.created_at, it.model, it.gpu, it.count, it.traffic, it.note, it.weights_gb, it.fits, it.visitor];
      lines.push(cells.map(csvCell).join(','));
    }
    return new Response(lines.join('\r\n') + '\r\n', {
      headers: {
        'Content-Type': 'text/csv; charset=utf-8',
        'Content-Disposition': 'attachment; filename="requests.csv"',
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  }
  return json({ ok: true, total: (total.results[0] as { n: number }).n, items });
}

/** A CSV cell, quoted as needed; text that a spreadsheet would run as a formula is prefixed with '. */
function csvCell(v: unknown): string {
  if (v === null || v === undefined) return '';
  let s = String(v);
  if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\r\n]/.test(s) || s !== s.trim() ? `"${s.replace(/"/g, '""')}"` : s;
}

/** Constant-time check of `Authorization: Bearer <token>` (both sides hashed, so lengths do not leak). */
async function bearerOk(req: Request, token: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [got, want] = await Promise.all([
    crypto.subtle.digest('SHA-256', enc.encode(req.headers.get('Authorization') ?? '')),
    crypto.subtle.digest('SHA-256', enc.encode(`Bearer ${token}`)),
  ]);
  return crypto.subtle.timingSafeEqual(got, want);
}

// ---------------------------------------------------------------------------------------------------------------
// Visitors

async function sha256Hex(s: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** IPv6 addresses count by /64, the block one household or host holds. */
function addressKey(ip: string): string {
  if (!ip.includes(':')) return ip;
  const head = ip.toLowerCase().split('::')[0].split(':');
  const groups = ip.includes('::') ? [...head, '0', '0', '0', '0'].slice(0, 4) : ip.toLowerCase().split(':').slice(0, 4);
  return `${groups.map((h) => (parseInt(h || '0', 16) || 0).toString(16)).join(':')}::/64`;
}

// ---------------------------------------------------------------------------------------------------------------
// GET /v1/live/<run_id> & POST /v1/admin/live/<run_id>

async function getLiveTree(env: Env, runId: string): Promise<Response> {
  if (!RUN_ID_RE.test(runId)) throw bad('Invalid run id');
  const row = await env.DB.prepare('SELECT payload, updated_at FROM live_trees WHERE run_id = ?')
    .bind(runId)
    .first<{ payload: string; updated_at: number }>();
  if (!row) return fail(404, 'No live orchestration snapshot for this run yet');
  return new Response(row.payload, {
    status: 200,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': `public, max-age=${LIVE_CACHE_S}, stale-while-revalidate=30`,
      'X-Content-Type-Options': 'nosniff',
    },
  });
}

async function putLiveTree(req: Request, env: Env, runId: string): Promise<Response> {
  if (!(await bearerOk(req, env.ADMIN_TOKEN ?? ''))) {
    return fail(401, 'Admin token required', { 'WWW-Authenticate': 'Bearer' });
  }
  if (!RUN_ID_RE.test(runId)) throw bad('Invalid run id');
  const raw = await readBody(req, MAX_LIVE_BYTES);
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw bad('Live snapshot body is not valid JSON');
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw bad('Live snapshot body must be a JSON object');
  }
  const now = Date.now();
  await env.DB.prepare(
    `INSERT INTO live_trees (run_id, updated_at, payload) VALUES (?1, ?2, ?3)
     ON CONFLICT(run_id) DO UPDATE SET updated_at = excluded.updated_at, payload = excluded.payload`,
  ).bind(runId, now, raw).run();
  return json({ ok: true, run_id: runId, updated_at: now, bytes: raw.length });
}
