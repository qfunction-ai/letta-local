#!/bin/sh
# Render, check, start. Any problem stops the container before it listens.
set -eu
RUN="${PROXY_RUN:-/tmp/vllm-proxy}"
HERE="$(cd "$(dirname "$0")" && pwd)"
"$HERE/render.sh" "$RUN"
nginx -t -q -c "$RUN/nginx.conf"
exec nginx -c "$RUN/nginx.conf" -g 'daemon off;'
