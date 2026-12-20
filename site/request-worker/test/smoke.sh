#!/usr/bin/env bash
# Smoke test for the request Worker, run against a local `wrangler dev` (see README.md, "Local test").
#
#   bash test/smoke.sh [base_url]                       full suite (default base http://127.0.0.1:18787)
#   SMOKE_MODE=turnstile-fails bash test/smoke.sh       only checks that a failing Turnstile secret gives 403
#                                                       (start the server with TURNSTILE_SECRET 2x000...0AA first)
#
# Needs curl, openssl and python3. Reads ADMIN_TOKEN from .dev.vars and never prints it. Each run uses fresh,
# random visitor addresses (CF-Connecting-IP, which wrangler dev passes through), and vote counts are checked
# relative to what the local D1 already holds, so runs can repeat without resetting the database.
# Exit status: 0 when every check passes, 1 otherwise.
set -uo pipefail

BASE=${1:-http://127.0.0.1:18787}
ORIGIN=http://127.0.0.1:18480
HERE=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

R=$(openssl rand -hex 3)
ip() { echo "2001:db8:${R:0:4}:${R:4:2}0$1::1"; } # one /64 per visitor number, new every run
TOKEN=XXXX.DUMMY.TOKEN.XXXX # what Turnstile's test site keys hand out; the test secrets accept any token

PASSED=0
FAILED=0
CODE=000

req() { # method path [curl args...]: sets CODE, writes $TMP/body and $TMP/hdrs
  local method=$1 path=$2
  shift 2
  CODE=$(curl -s -m 20 -o "$TMP/body" -D "$TMP/hdrs" -w '%{http_code}' -X "$method" "$BASE$path" "$@")
}

vote() { # visitor-number json-body [origin]
  req POST /v1/requests -H "Origin: ${3-$ORIGIN}" -H 'Content-Type: application/json' -H "CF-Connecting-IP: $(ip "$1")" \
    --data-binary "$2"
}

body() { # model gpu count traffic [note-json]
  printf '{"model":"%s","gpu":"%s","count":%s,"traffic":"%s","token":"%s"%s}' "$1" "$2" "$3" "$4" "$TOKEN" "${5:+,\"note\":$5}"
}

# expect NAME STATUS [PYTHON]: the last response has STATUS and PYTHON is true, with d = parsed JSON body (or None),
# body = raw text, h = response headers (lower-case names).
expect() {
  local name=$1 want=$2 cond=${3:-True}
  if [ "$CODE" = "$want" ] && python3 -I - "$TMP/body" "$TMP/hdrs" "$cond" <<'PY'; then
import json, sys
body = open(sys.argv[1], encoding='utf-8', errors='replace').read()
try:
    d = json.loads(body)
except Exception:
    d = None
h = {}
for line in open(sys.argv[2], encoding='latin-1'):
    if ':' in line:
        k, v = line.split(':', 1)
        h[k.strip().lower()] = v.strip()
sys.exit(0 if eval('(' + sys.argv[3] + '\n)', {'d': d, 'h': h, 'body': body}) else 1)
PY
    PASSED=$((PASSED + 1))
    echo "PASS  $name"
  else
    FAILED=$((FAILED + 1))
    echo "FAIL  $name  (got $CODE: $(head -c 300 "$TMP/body"))"
  fi
}

finish() {
  echo
  echo "$PASSED passed, $FAILED failed"
  [ "$FAILED" -eq 0 ]
  exit $?
}

req GET /v1/health
expect "health" 200 "d == {'ok': True}"

if [ "${SMOKE_MODE:-}" = turnstile-fails ]; then
  vote 1 "$(body Qwen/Qwen3-8B H100 1 short)"
  expect "failing Turnstile secret -> 403" 403 "d == {'ok': False, 'error': 'Bot check failed, please retry'}"
  finish
fi

[ -f "$HERE/.dev.vars" ] || { echo "no .dev.vars in $HERE (copy .dev.vars.example)"; exit 1; }
ADMIN_TOKEN=$(grep -E '^ADMIN_TOKEN=' "$HERE/.dev.vars" | cut -d= -f2-)
admin_header() { printf 'Authorization: Bearer %s\n' "$ADMIN_TOKEN"; } # fed to curl via -H @<(...), off the command line

# The Qwen 1x H100 short config may already hold votes from earlier runs.
req GET '/v1/requests/top?limit=50'
BEFORE=$(python3 -I -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(next((i["votes"] for i in d["items"] if i["model"].lower() == "qwen/qwen3-8b" and i["gpu"] == "H100"
            and i["count"] == 1 and i["traffic"] == "short"), 0))' "$TMP/body")

NOTE="smoke $R\u0007 bell\nline two‮"
vote 1 "$(body Qwen/Qwen3-8B H100 1 short "\"$NOTE\"")"
expect "valid vote (Qwen/Qwen3-8B, 1x H100) -> 200, votes +1" 200 \
  "d['ok'] is True and d['duplicate'] is False and d['votes'] == $((BEFORE + 1)) and d['fit'] == {'weights_gb': 16.4, 'hbm_gb': 80, 'fits': True} and h.get('access-control-allow-origin') == '$ORIGIN'"

vote 1 "$(body Qwen/Qwen3-8B H100 1 short)"
expect "same vote again -> duplicate, no new vote" 200 "d['duplicate'] is True and d['votes'] == $((BEFORE + 1))"

vote 1 "$(body qwen/QWEN3-8b H100 1 short)"
expect "same vote, other model casing -> duplicate" 200 "d['duplicate'] is True and d['votes'] == $((BEFORE + 1))"

vote 2 "$(body Qwen/Qwen3-8B H100 1 short)"
expect "same config, another visitor (CF-Connecting-IP) -> votes +2" 200 \
  "d['duplicate'] is False and d['votes'] == $((BEFORE + 2))"

vote 1 "$(body Qwen/Qwen3-8B GB300 1 short)"
expect "GB300 -> 400" 400 "d == {'ok': False, 'error': 'Choose H100, H200 or B300'}"

vote 1 "$(body Qwen/Qwen3-8B B300 8 short)"
expect "8x B300 -> 400 naming the max" 400 "d['ok'] is False and 'up to 4' in d['error']"

vote 1 "$(body Qwen/Qwen3-8B H100 3 short)"
expect "3x H100 -> 400" 400 "d['ok'] is False and 'up to 8' in d['error']"

vote 1 "$(body Qwen/Qwen3-8B H100 1 batch)"
expect "unknown traffic -> 400" 400 "d['ok'] is False"

vote 1 "$(body not-a-model H100 1 short)"
expect "model without org/ -> 400" 400 "d['ok'] is False"

vote 1 "$(body Qwen/.. H100 1 short)"
expect "model with .. -> 400" 400 "d['ok'] is False"

vote 1 "$(body Qwen/Qwen3-8B H100 1 short "\"$(printf 'x%.0s' $(seq 281))\"")"
expect "281-character note -> 400" 400 "d['ok'] is False and '280' in d['error']"

vote 1 "$(body deepseek-ai/DeepSeek-V3 H100 8 short)"
expect "DeepSeek-V3 on 8x H100 -> 422 with a suggestion" 422 \
  "d['ok'] is False and d['error'].startswith('Needs ~688 GB of weights; 8× H100 holds 640 GB.') and 'Try 8× H200 or 4× B300.' in d['error']"

vote 1 "$(body deepseek-ai/DeepSeek-V3 H200 8 agentic)"
expect "DeepSeek-V3 on 8x H200 -> 200, fits" 200 \
  "d['ok'] is True and d['fit']['fits'] is True and d['fit']['hbm_gb'] == 1128 and 680 < d['fit']['weights_gb'] < 700"

vote 1 "$(body TheBloke/Llama-2-7B-GGUF H100 1 other)"
expect "repo without safetensors metadata -> 200, fit unknown" 200 \
  "d['ok'] is True and d['fit'] == {'weights_gb': None, 'hbm_gb': 80, 'fits': None}"

vote 1 "$(body "arc-smoke-$R/no-such-model-$R" H100 1 short)"
expect "model missing on Hugging Face -> 404" 404 \
  "d == {'ok': False, 'error': 'Model not found on Hugging Face (use a public repo id like org/name)'}"

vote 3 "$(body Qwen/Qwen3-8B H100 2 short)" https://evil.example
expect "disallowed Origin -> 403, no CORS header" 403 "d['ok'] is False and 'access-control-allow-origin' not in h"

req POST /v1/requests -H 'Content-Type: application/json' -H "CF-Connecting-IP: $(ip 3)" --data-binary "$(body Qwen/Qwen3-8B H100 2 short)"
expect "missing Origin -> 403" 403 "d['ok'] is False"

vote 3 '{"model":"Qwen/Qwen3-8B","gpu":"H100","count":2,"traffic":"short","token":""}'
expect "empty Turnstile token -> 403" 403 "d == {'ok': False, 'error': 'Bot check failed, please retry'}"

req OPTIONS /v1/requests -H "Origin: $ORIGIN" -H 'Access-Control-Request-Method: POST' -H 'Access-Control-Request-Headers: content-type'
expect "preflight from allowed origin -> 204 with CORS headers" 204 \
  "h.get('access-control-allow-origin') == '$ORIGIN' and 'POST' in h.get('access-control-allow-methods', '') and 'content-type' in h.get('access-control-allow-headers', '').lower() and 'origin' in h.get('vary', '').lower()"

req OPTIONS /v1/requests -H 'Origin: https://evil.example' -H 'Access-Control-Request-Method: POST'
expect "preflight from other origin -> 403" 403 "'access-control-allow-origin' not in h"

vote 3 '{"model":"Qwen/Qwen3-8B","gpu":"H100",'
expect "malformed JSON -> 400" 400 "d['ok'] is False and 'JSON' in d['error']"

vote 3 '[1,2,3]'
expect "JSON that is not an object -> 400" 400 "d['ok'] is False"

BIG=$(body Qwen/Qwen3-8B H100 2 short "\"$(head -c 5000 /dev/zero | tr '\0' a)\"")
vote 3 "$BIG"
expect "oversized body (5 KB) -> 413" 413 "d['ok'] is False"

req POST /v1/requests -H "Origin: $ORIGIN" -H 'Content-Type: application/json' -H 'Transfer-Encoding: chunked' \
  -H "CF-Connecting-IP: $(ip 3)" --data-binary "$BIG"
expect "oversized chunked body (no Content-Length) -> 413" 413 "d['ok'] is False"

req GET /v1/requests
expect "GET on the POST route -> 405" 405 "d['ok'] is False and 'POST' in h.get('allow', '')"

req GET /v1/nope
expect "unknown route -> 404" 404 "d == {'ok': False, 'error': 'Not found'}"

req GET '/v1/requests/top?limit=50' -H "Origin: $ORIGIN"
expect "top list: sorted, counts right, no notes, cached 60 s, CORS" 200 "
  all((a['votes'], a['last_at']) >= (b['votes'], b['last_at']) for a, b in zip(d['items'], d['items'][1:]))
  and any(i['model'] == 'Qwen/Qwen3-8B' and i['gpu'] == 'H100' and i['count'] == 1 and i['traffic'] == 'short'
          and i['votes'] == $((BEFORE + 2)) for i in d['items'])
  and all(set(i) == {'model', 'gpu', 'count', 'traffic', 'votes', 'last_at'} for i in d['items'])
  and 'note' not in body and 'smoke $R' not in body
  and d['total_votes'] >= sum(i['votes'] for i in d['items']) and d['updated_at'].endswith('Z')
  and 'max-age=60' in h.get('cache-control', '') and h.get('access-control-allow-origin') == '$ORIGIN'"

req GET /v1/requests/top
expect "top list default limit is 10" 200 "len(d['items']) <= 10"

req GET '/v1/requests/top?limit=1'
expect "top list limit=1" 200 "len(d['items']) == 1 and d['items'][0]['votes'] >= 2"

req GET '/v1/requests/top?limit=999'
expect "top list limit is capped at 50" 200 "len(d['items']) <= 50"

req GET /v1/admin/requests
expect "admin without token -> 401" 401 "d['ok'] is False and 'items' not in d"

req GET /v1/admin/requests -H 'Authorization: Bearer wrong-token-wrong-token-wrong'
expect "admin with a wrong token -> 401" 401 "d['ok'] is False"

req GET /v1/admin/requests -H @<(admin_header)
expect "admin with token -> 200, newest first, notes cleaned" 200 "
  d['ok'] is True and d['total'] >= len(d['items']) > 0
  and all(a['created_at'] >= b['created_at'] for a, b in zip(d['items'], d['items'][1:]))
  and any(i['note'] == 'smoke $R bell line two' for i in d['items'])
  and all('ip' not in i and len(i['visitor']) == 12 for i in d['items'])"

req GET '/v1/admin/requests?format=csv' -H @<(admin_header)
expect "admin CSV" 200 "h.get('content-type', '').startswith('text/csv') and body.startswith('id,created_at,model,gpu,count,traffic,note,') and 'smoke $R bell line two' in body"

# Rate limit: visitor 4 casts 10 different votes, then an 11th is refused; a repeat still answers as a duplicate.
n=0
ok=0
for count in 1 2 4 8; do
  for traffic in short agentic other; do
    n=$((n + 1))
    [ $n -gt 10 ] && break 2
    vote 4 "$(body Qwen/Qwen3-8B H100 $count $traffic)"
    [ "$CODE" = 200 ] && ok=$((ok + 1))
  done
done
CODE=$([ $ok = 10 ] && echo 200 || echo "$ok/10")
echo '{}' > "$TMP/body"
expect "10 distinct votes from one visitor -> all 200" 200
vote 4 "$(body Qwen/Qwen3-8B H100 8 agentic)"
expect "11th distinct vote in 24 h -> 429" 429 "d['ok'] is False and int(h.get('retry-after', '0')) > 0"
vote 4 "$(body Qwen/Qwen3-8B H100 1 short)"
expect "a repeat after the limit -> still 200 duplicate" 200 "d['duplicate'] is True"

finish
