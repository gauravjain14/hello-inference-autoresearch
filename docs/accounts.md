# Accounts and roles (lane U's IA, section 8; designed 2026-12-04, built the same day)

An organisation and its members have roles: admin, engineer and viewer. Every write the app accepts records who made it,
and every intervention on a run shows that person.

## Built (arc/accounts.py, arc/tests/test_accounts.py), with the lead's reversible defaults
- **Defaults chosen** (each reversible, each still an open question for the owner, below):
  - one organisation;
  - local personal tokens and session cookies, no OIDC yet;
  - viewers do not see spend: every JSON key naming spend, a cost, usd, a bill, a price or a budget is left out of
    what a viewer receives (JSON bodies and event streams alike);
  - no invitation mail: an admin adds a member, who is active at once, and the admin is shown the member's first
    token once, to hand over.
- **Off until bootstrap.** Until an admin exists nothing changes: the operator token and an owner's name, and each
  write records `actor: {legacy: <by>}`. `POST /app/org/bootstrap` with `X-Arc-Operator-Token` creates the first
  admin, once, and turns the other legacy owner names into engineers (their tokens shown once). From then on the
  operator token opens only that route.
- **One guard on both apps** (`accounts.Guard`, an ASGI middleware on the launcher and the app API): the member from
  `Authorization: Bearer arc_pat_...` or the `arc_session` cookie (a write from a session also sends `X-Arc-CSRF`),
  the route's least role, the actor set for the request's duration. A write route that is in neither
  `ROUTE_ROLES` nor `OPEN` needs an admin, and a test fails on it.
- **Signed requests sign the member.** Steering and review acceptance sign `actor` when it names a member; the
  orchestrator refuses a request signed in one member's name with another's `by`. A legacy actor is said on the
  record but not signed, so records signed before accounts verify as they did.
- **Routes**: `GET /app/me`, `POST /app/me/tokens`, `POST /app/me/tokens/{id}/revoke`, `POST /app/session`,
  `POST /app/session/end`, `GET|POST /app/org`, `POST /app/org/bootstrap`, `GET|POST /app/org/members`,
  `POST /app/org/members/{id}` (`{"role"}` or `{"remove": true}`), `GET /app/audit?since=&member=&run=`.
- **Not built yet**: the `system` and `agent` actors on the app's own processes' and agents' records; the app's
  sign-in screen (the frontend's part).

## What exists today
- **Writes**. There is one operator secret (`state/operator_secret`, mode 600) and a list of owner names
  (`state/operator.json` `owners`, default `owner`, `lead`). A write route needs the token (`X-Arc-Operator-Token`) and
  a name from that list (`by`). This applies to:
  - steering (`arc/api_steering.py`, `arc/steering.py`);
  - the app's steering proxy;
  - alerts and notifications (`arc/app_api.py`).
- **Interventions**. They are recorded with that free-text `by`. The run page's `people` list (`arc/stages_app.py`
  `_who`) can only tell "owner" from "lead".
- **The launch endpoint's keys** (`infra/launcher/gateway.py`, `launch.py keys add`) are customer API keys. Each is
  stored as a sha256, with a name. They give access to the model, not to the app.
- **Hosting**. The app and the launcher listen on 127.0.0.1 only, and there is no sign-in.

## Model
- **Organisation**: `{id, name, created}`. There is one per installation to start with; several organisations are an
  open question (below).
- **Member**: `{id, email, name, role, status: invited | active | removed, created_by, t}`.
- **Roles**, each including the one below it:
  - **viewer**: every GET. Whether a viewer sees spend and the bill is open (below).
  - **engineer**:
    - create, stop, resume, pause and redirect runs;
    - approve, veto, edit and nudge proposals;
    - launch, swap, canary and roll back releases;
    - set alert rules and run an evaluation;
    - start sweeps and re-runs.
  - **admin**:
    - add, remove and set the role of members;
    - set price and GPU cap;
    - manage the launch endpoint's keys;
    - manage alert subscriptions (they carry secrets);
    - change the operator settings.
- **Where each route sits**. Every write route's minimum role is stated in the OpenAPI document (`arc/openapi.py`)
  as `x-arc-role`. A test fails when a non-GET operation has none. The document is generated from the routes, so a new
  write route cannot ship without a role.

## Signing in
- **On the workstation (today's use)**:
  - Each member has a personal token: `arc_pat_<random>`, shown once. Its sha256 is kept in the canonical
    `state/members.json` (mode 600), the same rule as the gateway's keys and `alert_secrets.json`.
  - The browser holds a session cookie (HttpOnly, SameSite=Strict, 12 h) and sends a per-session CSRF header on every
    write.
  - The operator token becomes the **bootstrap**: it can create the first admin. It then stops counting as a member,
    and steering stops accepting it once an admin exists.
- **Hosted**:
  - Sign-in through the owner's identity provider (OIDC: Google, GitHub or Okta; the owner's call). The member is
    matched by email.
  - Personal tokens stay, for API and CLI use.
- **Agents and the orchestrator are not members.** Their records keep their own identity, below.

## Who did what: the actor on every record
- **Records from a write route** carry `actor: {member, name, role, via: app | api | cli, token_id}`.
  `token_id` is the token's sha256 prefix, never the token.
- **The app's own processes** carry `actor: {system: orchestrator | live-loop | alerts | sweep}`.
- **Agents** carry `actor: {agent: <name>, lane}`.
- **Signed control records.** Steering's control records are HMAC-signed today. The signature will cover `actor`, so
  the orchestrator applies a request only as the member who made it.
- **The run page's `people` list** reads `actor` and no longer guesses from `by`. Records written before accounts
  show "recorded before accounts: by '<name>'".
- **An audit view**, `GET /app/audit?since=&member=&run=`. It lists every record with a member actor, across runs, and
  every record links to its ledger line. It is read from the ledgers; no separate log.

## Storage
- The organisation and its members live in a hash-chained ledger run, `app-org`, with streams `members` and
  `tokens`. They hold no secret: a token is its hash prefix and its member. The per-member token hashes for sign-in
  are in `state/members.json`.
- Removing a member is a record. Their tokens and sessions stop at once, and their earlier records stay as they are.

## Routes (all writes admin-only, except `/app/me`)
- `GET /app/me`: who am I, my role, my tokens (prefixes only).
- `POST /app/me/tokens`: create a token (shown once). `POST /app/me/tokens/{id}/revoke`: revoke one.
- `GET /app/org`; `POST /app/org`: the name.
- `GET /app/org/members`; `POST /app/org/members`: invite with `{email, role}`. An email invitation needs a mail relay,
  which is the owner's call; until then an invite shows a one-time sign-in link to the admin.
- `POST /app/org/members/{id}`: set role, or remove.
- `GET /app/audit`.

## Migration
1. The owners list becomes members: `owner` is admin, `lead` is engineer. Existing records are left unchanged.
2. Until the first admin signs in, today's operator token and owner names keep working. Each write made that way
   records `actor: {legacy: <by>}`.
3. Once an admin exists, the operator token no longer authorizes anything except `POST /app/org/bootstrap`. That
   recovery route has its own record and needs shell access to `state/operator_secret`.

## Tests (arc/tests/test_accounts.py)
- Every write route in the OpenAPI document has `x-arc-role`.
- For each role and write route: a viewer gets 403 on every write; an engineer gets 403 on admin routes; admin passes.
- Every record a write route makes has an `actor` naming the member.
- A removed member's token and session fail at once.
- Bootstrap works once only.
- No secret ever appears in a ledger or in a GET response.

## Open questions for the owner
- The identity provider for the hosted app.
- Whether viewers see spend, the bill and prices.
- A mail relay for invitations.
- One organisation per installation, or several.
- Whether an engineer may launch to the public endpoint, or only admins (today the launch rule gates it, not a role).
