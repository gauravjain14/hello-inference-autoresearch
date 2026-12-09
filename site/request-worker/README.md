# inference-autoresearch-requests

A Cloudflare Worker (with one D1 database) that collects "optimize this model" votes for the public, read-only Arc
site. A visitor picks a Hugging Face model, a GPU type and count, and a traffic shape; the Worker stores one vote.
The owner reads the tally and launches the most-requested config by hand. **Nothing here can start a run.**

## API

All responses are JSON. Every error is `{ok:false, error:"<sentence>"}`.

| Route | What it does |
|---|---|
| `OPTIONS *` | CORS preflight. `Access-Control-Allow-Origin` is sent only for origins in `ALLOWED_ORIGINS`; other origins get 403. |
| `GET /v1/health` | `{ok:true}` |
| `POST /v1/requests` | One vote (below). |
| `GET /v1/requests/top?limit=N` | `{updated_at, total_votes, items:[{model, gpu, count, traffic, votes, last_at}]}`, votes desc then last_at desc. Default 10, max 50. Never includes notes. `Cache-Control: public, max-age=60`. |
| `GET /v1/admin/requests` | Owner only, `Authorization: Bearer <ADMIN_TOKEN>`. Every vote with its note, newest first, at most 1,000. `?format=csv` for a spreadsheet. 404 when `ADMIN_TOKEN` is not set. |

`POST /v1/requests` body (at most 4 KB):
`{model:"org/name", gpu:"H100"|"H200"|"B300", count:1|2|4|8 (B300: 1|2|4), traffic:"short"|"agentic"|"other", note?:string (≤280 chars), token:"<Turnstile token>"}`

Success: `{ok:true, duplicate:boolean, votes:<votes for this exact config>, fit:{weights_gb, hbm_gb, fits}}`.

| Status | When |
|---|---|
| 400 | Bad JSON or a field out of range (`"Choose H100, H200 or B300"`, `"B300 goes up to 4 GPUs: choose 1, 2 or 4"`, ...) |
| 403 | Origin not allowed or missing; Turnstile failed (`"Bot check failed, please retry"`) |
| 404 | Not a public Hugging Face repo |
| 413 | Body over 4 KB |
| 422 | Weights do not fit (`"Needs ~688 GB of weights; 8× H100 holds 640 GB. Try 8× H200 or 4× B300."`) |
| 429 | 10 new votes per visitor per rolling 24 h, or 5,000 votes per UTC day (`"Requests are closed for today"`); `Retry-After` is set |

How it decides:

- **Visitor** = SHA-256(`IP_SALT` + client address), IPv6 counted by /64. The address itself is never stored or logged.
- **One vote per visitor and config** (model compared case-insensitively). A repeat answers 200 with
  `duplicate:true` and does not count against the limits.
- **Fit**: weight bytes come from the repo's `safetensors.parameters` on Hugging Face (F64/I64 8 bytes, F32 4,
  BF16/F16 2, FP8/INT8/U8/BOOL 1, anything else 2). It fits if weights ≤ 0.85 × count × HBM (H100 80 GB, H200 141 GB,
  B300 288 GB). With no safetensors metadata, or if Hugging Face is slow (3 s) or failing, the vote is accepted with
  `fits:null`. Lookups are cached in the `models` table for 24 h (a missing repo for 1 h).
- The top list is shown with the model's casing from its first vote. The page should show the `votes` from the POST
  answer right after a vote, since the top list may be up to 60 s old.

## Local test

```sh
npm install
cp .dev.vars.example .dev.vars        # then put random IP_SALT and ADMIN_TOKEN in it (see the file)
export WRANGLER_SEND_METRICS=false
npx wrangler d1 execute inference-autoresearch-requests --local --file schema.sql
npx wrangler dev --local --port 18787
bash test/smoke.sh                     # in a second terminal; exit 0 = all checks passed
```

The `.dev.vars` Turnstile secret `1x0000000000000000000000000000000AA` is Cloudflare's test secret that always
passes. To check the failure path, restart with the one that always fails and run the short mode:

```sh
npx wrangler dev --local --port 18787 --var TURNSTILE_SECRET:2x0000000000000000000000000000000AA
SMOKE_MODE=turnstile-fails bash test/smoke.sh
```

For a local copy of the site (port 18480), use Turnstile's test site key `1x00000000000000000000AA` in the widget.

## Deploy (owner)

```sh
npm install
npx wrangler login
npx wrangler d1 create inference-autoresearch-requests
#   -> copy the printed database_id into wrangler.toml (replace the 0000... placeholder)
npx wrangler d1 execute inference-autoresearch-requests --remote --file schema.sql
```

Turnstile: in the Cloudflare dashboard, Turnstile → Add widget, hostname `gauravjain14.github.io`, mode Managed.
The **site key** goes in the website; the **secret key** goes in the Worker:

```sh
npx wrangler secret put TURNSTILE_SECRET            # paste the widget's secret key
openssl rand -hex 32 | npx wrangler secret put IP_SALT
(umask 077; openssl rand -hex 32 > ~/.arc-requests-admin-token)
npx wrangler secret put ADMIN_TOKEN < ~/.arc-requests-admin-token
npx wrangler deploy
#   -> https://inference-autoresearch-requests.<account>.workers.dev
curl -s https://inference-autoresearch-requests.<account>.workers.dev/v1/health
```

Keep `IP_SALT` fixed once votes exist: changing it makes every visitor new (old votes stay, but the per-visitor
dedupe and limits restart). `ADMIN_TOKEN` must be at least 16 characters, or the admin route stays off.

Optional custom domain: uncomment `routes` in `wrangler.toml` with e.g. `requests.<domain>` (a zone on the same
account), set `workers_dev = false`, and deploy again. The 60 s Cache API cache of the top list only works on a custom
domain; on workers.dev each read goes to D1, which is fine at this size. If the site moves, update `ALLOWED_ORIGINS`
in `wrangler.toml` and the widget's hostnames.

## Read the tally

```sh
URL=https://inference-autoresearch-requests.<account>.workers.dev
curl -s "$URL/v1/requests/top?limit=50"
curl -s -H "Authorization: Bearer $(cat ~/.arc-requests-admin-token)" "$URL/v1/admin/requests?format=csv" > requests.csv
npx wrangler d1 execute inference-autoresearch-requests --remote --command \
  "SELECT model_key, gpu, gpu_count, traffic, COUNT(*) AS votes FROM votes GROUP BY 1,2,3,4 ORDER BY votes DESC LIMIT 20"
```

## Reset

Export first, then clear the votes (the top list catches up within 60 s):

```sh
npx wrangler d1 export inference-autoresearch-requests --remote --output requests-backup.sql
npx wrangler d1 execute inference-autoresearch-requests --remote --command "DELETE FROM votes"
# one config only:
npx wrangler d1 execute inference-autoresearch-requests --remote --command \
  "DELETE FROM votes WHERE model_key = 'qwen/qwen3-8b' AND gpu = 'H100' AND gpu_count = 1 AND traffic = 'short'"
# forget cached Hugging Face lookups:
npx wrangler d1 execute inference-autoresearch-requests --remote --command "DELETE FROM models"
```

Use `--local` instead of `--remote` for the local database.

## Notes

- Turnstile tokens are documented as up to 2,048 characters (usually well under 1 KB). The body cap is 4 KB
  (`MAX_BODY_BYTES` in `src/index.ts`) so a maximum-length token plus a full 280-character note always fits.
- Logs hold only the Worker's own lines (accepted votes, errors); invocation logs are off so no request metadata
  with client addresses is kept.
