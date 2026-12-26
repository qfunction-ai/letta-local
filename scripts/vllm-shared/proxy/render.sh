#!/bin/sh
# Render the vLLM proxy's nginx configuration into one directory.
#
#   render.sh <output directory>
#
# Input (all read-only mounts):
#   $PROXY_PRODUCTS            one line per product: <name> <requests at once> <requests per second> <addresses>
#                              (addresses: comma-separated IPs or ranges its key may be used from)
#   $PROXY_KEYS/<name>.key     the product's key
#   $PROXY_KEYS/<name>.next    optional second key, accepted during a key change
#   $PROXY_UPSTREAM_KEY        the key vLLM itself requires; no product ever sees it
#   $PROXY_TLS/server.crt, server.key
#
# Nothing here prints a key. Anything missing, weak, shared or malformed stops the render.
set -eu
umask 077

OUT="${1:?usage: render.sh <output directory>}"
PRODUCTS="${PROXY_PRODUCTS:-/run/proxy/products}"
KEYS="${PROXY_KEYS:-/run/secrets/proxy_keys}"
UPSTREAM_KEY_FILE="${PROXY_UPSTREAM_KEY:-/run/secrets/vllm_upstream_key}"
TLS="${PROXY_TLS:-/run/secrets/proxy_tls}"
UPSTREAM="${VLLM_UPSTREAM_HOST:-vllm:8000}"
PORT="${PROXY_PORT:-8443}"
HEALTH_PORT="${PROXY_HEALTH_PORT:-8081}"
HERE="$(cd "$(dirname "$0")" && pwd)"

fail() { echo "FATAL: $1" >&2; exit 1; }

# read_key <file> <what>: sets KEY. The character set lets the key sit in a regex unescaped.
read_key() {
  [ -s "$1" ] || fail "$2 is missing or empty, or user $(id -u) can't read it"
  KEY="$(cat "$1")"
  case "$KEY" in *[!A-Za-z0-9]*) fail "$2 may hold only letters and digits (generate it with: openssl rand -hex 32)" ;; esac
  [ "${#KEY}" -ge 32 ] || fail "$2 is shorter than 32 characters"
  [ "${#KEY}" -le 96 ] || fail "$2 is longer than 96 characters"
}

number() { case "$1" in ''|*[!0-9]*|0*) return 1 ;; esac; [ "$1" -le "$2" ]; }

[ -s "$PRODUCTS" ] || fail "the product list is missing or empty, or user $(id -u) can't read it"
[ -s "$TLS/server.crt" ] || fail "the TLS certificate is missing"
[ -s "$TLS/server.key" ] || fail "the TLS private key is missing"
case "$UPSTREAM" in ''|*[!A-Za-z0-9._:-]*) fail "VLLM_UPSTREAM_HOST may hold only letters, digits and . _ : -" ;; esac
number "$PORT" 65535 || fail "PROXY_PORT is not a port"
number "$HEALTH_PORT" 65535 || fail "PROXY_HEALTH_PORT is not a port"

read_key "$UPSTREAM_KEY_FILE" "the vLLM key"
UPSTREAM_KEY="$KEY"
mkdir -p "$OUT"
MAP="$OUT/keys.map"; ZONES="$OUT/zones.conf"; LIMITS="$OUT/limits.conf"; SEEN="$OUT/.seen"; WHERE="$OUT/where.map"
TOKENIZE="$OUT/tokenize_limits.conf"
# a render that is refused leaves no key behind
trap '[ -n "${DONE:-}" ] || for f in "$MAP" "$SEEN" "$OUT/upstream_auth.conf"; do : > "$f"; done' EXIT
: > "$MAP"; : > "$ZONES"; : > "$LIMITS"; : > "$SEEN"; : > "$WHERE"; : > "$TOKENIZE"
printf '%s\n' "$UPSTREAM_KEY" >> "$SEEN"

add_key() { # <file> <product> <what>
  read_key "$1" "$3"
  # the key is on no command line: every user of the machine could read it there
  if printf '%s\n' "$KEY" | grep -qxFf - "$SEEN"; then fail "$3 is already used elsewhere; every key must be different"; fi
  printf '%s\n' "$KEY" >> "$SEEN"
  # ~^ is an anchored, case-sensitive match; a plain string would ignore case
  printf '"~^Bearer %s$" %s;\n' "$KEY" "$2" >> "$MAP"
}

COUNT=0; NAMES=" "; LINE=0; PLACES=0
while read -r NAME CONNS RATE FROM REST || [ -n "${NAME:-}" ]; do
  LINE=$((LINE + 1))
  case "${NAME:-}" in ''|'#'*) continue ;; esac
  # checked before anything is said about it: somebody may have put a key here
  case "$NAME" in *[!a-z0-9]*|[0-9]*) fail "line $LINE of the product list: a product name may hold only lowercase letters and digits, and starts with a letter" ;; esac
  [ "${#NAME}" -le 32 ] || fail "line $LINE of the product list: a product name is longer than 32 characters"
  [ -z "${REST:-}" ] || fail "the product line for '$NAME' has too many fields"
  case "$NAMES" in *" $NAME "*) fail "product '$NAME' is listed twice" ;; esac
  number "${CONNS:-}" 1000 || fail "product '$NAME' needs a limit on requests at once, from 1 to 1000"
  number "${RATE:-}" 1000 || fail "product '$NAME' needs a limit on requests per second, from 1 to 1000"
  case "${FROM:-}" in ''|*[!0-9a-fA-F.:/,]*) fail "product '$NAME' needs the addresses its server connects from (IPs or ranges, separated by commas)" ;; esac
  case ",$FROM," in *,,*) fail "product '$NAME' has an empty address" ;; esac
  for ADDR in $(printf '%s' "$FROM" | tr ',' ' '); do
    case "$ADDR" in
      */0*|*/[1-7]|*:*/[89]|*:*/1[0-5]) fail "product '$NAME' has a range that allows too many addresses (/8 is the largest, and /16 for IPv6)" ;;
    esac
  done
  NAMES="$NAMES$NAME "; COUNT=$((COUNT + 1)); PLACES=$((PLACES + CONNS + 2))
  add_key "$KEYS/$NAME.key" "$NAME" "the key for '$NAME'"
  if [ -e "$KEYS/$NAME.next" ]; then add_key "$KEYS/$NAME.next" "$NAME" "the next key for '$NAME'"; fi
  {
    # the product's name if the caller's address is one of its own, otherwise nothing
    printf 'geo $from_%s {\n  default "";\n' "$NAME"
    printf '%s\n' "$FROM" | tr ',' '\n' | while read -r ADDR; do printf '  %s %s;\n' "$ADDR" "$NAME"; done
    printf '}\n'
  } >> "$ZONES"
  printf '%s $from_%s;\n' "$NAME" "$NAME" >> "$WHERE"
  {
    printf 'map $product $slot_%s { default ""; %s 1; }\n' "$NAME" "$NAME"
    printf 'limit_conn_zone $slot_%s zone=conn_%s:1m;\n' "$NAME" "$NAME"
    printf 'limit_req_zone $slot_%s zone=rate_%s:1m rate=%sr/s;\n' "$NAME" "$NAME" "$RATE"
  } >> "$ZONES"
  {
    printf 'limit_conn conn_%s %s;\n' "$NAME" "$CONNS"
    printf 'limit_req zone=rate_%s burst=%s nodelay;\n' "$NAME" "$((RATE * 2))"
  } >> "$LIMITS"
  {
    printf 'limit_conn_zone $slot_%s zone=tokenize_%s:1m;\n' "$NAME" "$NAME" >> "$ZONES"
    printf 'limit_conn tokenize_%s 2;\n' "$NAME"
    printf 'limit_req zone=rate_%s burst=%s nodelay;\n' "$NAME" "$((RATE * 2))"
  } >> "$TOKENIZE"
done < "$PRODUCTS"
: > "$SEEN"
[ "$COUNT" -gt 0 ] || fail "the product list names no product"

# Each request may bring 2 MB, and nginx keeps them here until vLLM takes them. If the room could run out,
# one product could make the requests of the others fail.
ROOM="$(df -Pk "$OUT" | sed -n '2s/^[^ ]* *\([0-9]*\) .*/\1/p')"
[ "${ROOM:-0}" -ge "$((PLACES * 2048 + 4096))" ] || fail "the temporary folder has $((${ROOM:-0} / 1024)) MB, and $PLACES requests at once need $((PLACES * 2 + 4)) MB: make it larger, or allow fewer"

printf 'proxy_set_header Authorization "Bearer %s";\n' "$UPSTREAM_KEY" > "$OUT/upstream_auth.conf"
sed -e "s|__OUT__|$OUT|g" -e "s|__TLS__|$TLS|g" -e "s|__UPSTREAM__|$UPSTREAM|g" \
    -e "s|__PORT__|$PORT|g" -e "s|__HEALTH_PORT__|$HEALTH_PORT|g" \
    "$HERE/nginx.conf.template" > "$OUT/nginx.conf"
DONE=yes
echo "rendered: $COUNT product(s):$NAMES"
