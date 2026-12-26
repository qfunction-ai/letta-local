#!/bin/sh
# Apply changed keys, products or certificates without dropping requests in progress.
# The new configuration is checked first; if anything is wrong the running one stays in force.
set -eu
RUN="${PROXY_RUN:-/tmp/vllm-proxy}"
HERE="$(cd "$(dirname "$0")" && pwd)"
NEW="$RUN.new"
exec 9>"$RUN.lock"; flock 9   # one reload at a time: two would empty each other's files
# no key stays behind, however this ends
trap 'for f in keys.map upstream_auth.conf .seen; do if [ -e "$NEW/$f" ]; then : > "$NEW/$f"; fi; done' EXIT
"$HERE/render.sh" "$NEW" || { echo "reload refused: the running configuration is unchanged" >&2; exit 1; }
nginx -t -q -c "$NEW/nginx.conf" || { echo "reload refused: the running configuration is unchanged" >&2; exit 1; }
for f in keys.map where.map zones.conf limits.conf tokenize_limits.conf upstream_auth.conf; do cat "$NEW/$f" > "$RUN/$f"; done
nginx -s reload -c "$RUN/nginx.conf"
sleep 1   # until the new processes have taken over
echo "reloaded"
