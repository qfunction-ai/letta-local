#!/bin/sh
# The gosu-compatible privilege-drop shim.
#
# The call sites (the pgvector base image's entrypoint and this image's
# startup.sh) invoke `gosu <user> <command...>`. Every gosu binary the
# base ships — and every release upstream has published — carries
# Go-runtime findings no gosu release fixes, so the image ships this
# shim instead: backed by setpriv from Debian's util-linux (patched by
# Debian security), matching gosu's semantics — the target command
# replaces the process (exec), the target user's uid/gid apply with
# supplementary groups initialised, HOME is set to the target user's
# home directory, and the target command's exit status passes through.
[ "$#" -ge 1 ] || exit 1
u="$1"
shift
TARGET_HOME="$(getent passwd "$u" 2>/dev/null | cut -d: -f6)"
if [ -n "$TARGET_HOME" ]; then
    HOME="$TARGET_HOME"
    export HOME
fi
exec setpriv --reuid="$u" --regid="$(id -g "$u")" --init-groups "$@"
