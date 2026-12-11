#!/bin/sh
# vLLM proxy entrypoint — DRAFT. Renders the nginx site config from the two keys into
# tmpfs, then starts nginx.
# KEY SOURCE (the operator's ruling, post 368 point 3): REMOTE mode — both keys arrive
# through THIS CONTAINER'S ENVIRONMENT (docker-compose.vllm-remote.yml); no key file is
# written anywhere on the host. LOCAL mode — the keys come from Docker secrets under
# /run/secrets exactly as before. The keys are never logged.
set -eu

if [ -n "${VLLM_PROXY_KEY:-}" ] && [ -n "${VLLM_UPSTREAM_KEY:-}" ]; then
  # remote mode: environment-supplied keys (no secret files exist there)
  PROXY_KEY="$VLLM_PROXY_KEY"
  UPSTREAM_KEY="$VLLM_UPSTREAM_KEY"
else
  # local mode: Docker secrets (docker-compose.vllm.yml)
  PROXY_KEY_FILE=/run/secrets/vllm_proxy_key
  UPSTREAM_KEY_FILE=/run/secrets/vllm_upstream_key
  for f in "$PROXY_KEY_FILE" "$UPSTREAM_KEY_FILE"; do
    if [ ! -s "$f" ]; then
      echo "FATAL: secret $f missing or empty" >&2
      exit 1
    fi
  done
  PROXY_KEY=$(cat "$PROXY_KEY_FILE")
  UPSTREAM_KEY=$(cat "$UPSTREAM_KEY_FILE")
fi

# Refuse keys that could break out of the nginx string literal or are too weak.
# The charset is [A-Za-z0-9] so the conf template can embed the key in a
# regex map key without escaping.
case "$PROXY_KEY$UPSTREAM_KEY" in
  *[!A-Za-z0-9]*) echo "FATAL: keys must be [A-Za-z0-9] only (since v0.16.44 '-' and '_' are refused); generate with: openssl rand -hex 32" >&2; exit 1 ;;
esac
if [ ${#PROXY_KEY} -lt 32 ] || [ ${#UPSTREAM_KEY} -lt 32 ]; then
  echo "FATAL: keys must be at least 32 characters" >&2
  exit 1
fi
# Refuse oversized keys BEFORE nginx sees them: the auth-map entry is "Bearer <key>",
# and a 128-byte map_hash bucket (set in the template) fits keys up to 103 characters.
# Longer keys would fail later as an opaque nginx "could not build map_hash" emerg.
if [ ${#PROXY_KEY} -gt 96 ] || [ ${#UPSTREAM_KEY} -gt 96 ]; then
  echo "FATAL: keys must be at most 96 characters" >&2
  exit 1
fi
if [ "$PROXY_KEY" = "$UPSTREAM_KEY" ]; then
  echo "FATAL: proxy and upstream keys must differ" >&2
  exit 1
fi

umask 077
# Upstream host:port for the template. LOCAL (default): "vllm:8000", byte-identical to
# the original template. REMOTE (docker-compose.vllm-remote.yml): VLLM_UPSTREAM_HOST is
# set by the overlay to the tunnel address on the host gateway (no address in the tree).
case "${VLLM_UPSTREAM_HOST:-}" in
  "") VLLM_UPSTREAM_HOST="vllm:8000" ;;
  *[!A-Za-z0-9._:-]*) echo "FATAL: VLLM_UPSTREAM_HOST must be [A-Za-z0-9._:-] only" >&2; exit 1 ;;
esac
sed -e "s|__PROXY_KEY__|$PROXY_KEY|" -e "s|__UPSTREAM_KEY__|$UPSTREAM_KEY|" \
  -e "s|__UPSTREAM_HOST__|$VLLM_UPSTREAM_HOST|" \
  /proxy/vllm.conf.template > /etc/nginx/conf.d/vllm.conf

# The image's default site would also listen; remove it if the image ships one.
rm -f /etc/nginx/conf.d/default.conf

nginx -t
exec nginx -g 'daemon off;'
