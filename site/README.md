# Public site: read-only Arc + "Request a model"

The public site is the same console UI built with `VITE_ARC_PUBLIC=1`:

- **Read-only.** Every launch, stop, hold, resume, steer, dismiss and policy control is removed, and
  `apiPost` refuses in code. The site has no backend: pages read a static JSON snapshot of the run
  ledgers (`data/`), exported by `scripts/export_public_snapshot.py`. Your launcher (:8465) and API
  (:8461) are never exposed; nothing on the internet can reach your machine.
- **Request a model** replaces *Optimize*. Requests go to a separate Cloudflare Worker
  (`site/request-worker/`) that only stores votes: bot check (Turnstile), 10 requests per visitor per
  day, one vote per visitor per setup, a hardware cap (up to 8× H100, 8× H200, 4× B300; no GB300) and a
  Hugging Face size check. You read the tally and launch the winner yourself from your local app.

## One-time setup (owner)

1. **Request Worker** (see `site/request-worker/README.md`): create the D1 database, load the
   schema, set the `TURNSTILE_SECRET`, `IP_SALT` and `ADMIN_TOKEN` secrets, deploy, and optionally
   route it to a subdomain (e.g. `inference-autoresearch.gauravjain.dev`).
2. **Turnstile**: in the Cloudflare dashboard → Turnstile, add a widget for the site's hostname
   (`gauravjain14.github.io`, plus any custom domain). Copy the site key; the secret key goes to
   the Worker (step 1).
3. **Site settings**, in `~/.config/arc/public.env` (outside git):
   ```sh
   export ARC_PUBLIC_REQUEST_API=https://inference-autoresearch.gauravjain.dev   # or the workers.dev URL
   export ARC_PUBLIC_TURNSTILE_SITEKEY=<site key>
   export ARC_PUBLIC_REPO_URL=https://github.com/gauravjain14/hello-inference-autoresearch   # only if public
   ```
4. **Host**: create an empty public repo `inference-autoresearch` and enable GitHub Pages on its
   `gh-pages` branch. The site is then at `https://gauravjain14.github.io/inference-autoresearch/`.
   (The build uses relative paths and hash routes, so any host or subpath works: Cloudflare Pages
   with `wrangler pages deploy site/dist --project-name inference-autoresearch` is the alternative.)

## Publish / refresh

With the local stack running (`./scripts/launch.sh`):

```sh
./scripts/build_public_site.sh              # UI + fresh data snapshot -> site/dist
python3 -m http.server 18480 --bind 127.0.0.1 --directory site/dist   # look before you push
```

Then publish `site/dist` as a single commit, so the data refreshes don't pile up in git history:

```sh
cd site/dist
git init -q -b gh-pages && git add -A && git commit -qm "Arc public snapshot $(date -u +%FT%TZ)"
git push -f https://github.com/gauravjain14/inference-autoresearch.git gh-pages
```

To refresh only the data (UI unchanged), re-run
`python3 scripts/export_public_snapshot.py --out site/dist/data` and publish again. A cron entry
every 15–30 minutes keeps the site current while a climb runs.

The exporter refuses to write anything if it finds a credential-looking string in the data, and it
replaces local paths with `~`. Dismissed and dry runs are not exported.

## Reading requests and launching the winner

```sh
curl -s https://inference-autoresearch.gauravjain.dev/v1/requests/top?limit=20 | python3 -m json.tool
curl -s -H "Authorization: Bearer $ADMIN_TOKEN" "https://inference-autoresearch.gauravjain.dev/v1/admin/requests?format=csv"
```

Launch the top entry from your local app (Optimize page) as usual; its climb appears on the public
site at the next refresh.
