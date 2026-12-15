# shellcheck shell=sh
# Encryption-key file helpers, sourced by letta/server/startup.sh (and by
# tests). Functions only — nothing here runs at source time, nothing is
# exported, and no key value or key length is ever printed: the only
# success line names the path.

# True (exit 0) when DIR lives on a mount worth writing a key to: the
# longest-prefix mount covering DIR (read from /proc/self/mountinfo, or the
# file named by LETTA_MOUNTINFO — tests only) is neither tmpfs nor overlay,
# and sits on a different major:minor device than the mount of /. A key
# written to a container's ephemeral root would vanish on the next boot and
# take every stored secret with it, so this gate decides generation.
letta_key_dir_persistent() {
    lkp_dir="${1%/}"
    if [ -z "$lkp_dir" ]; then
        lkp_dir="/"
    fi
    lkp_mountinfo="${LETTA_MOUNTINFO:-/proc/self/mountinfo}"
    if [ ! -r "$lkp_mountinfo" ]; then
        return 1
    fi
    awk -v target="$lkp_dir" '
        function unesc(s) {
            gsub(/\\040/, " ", s)
            gsub(/\\011/, "\t", s)
            gsub(/\\012/, "\n", s)
            gsub(/\\134/, "\\", s)
            return s
        }
        function covers(mp) {
            if (mp == target) return 1
            if (mp == "/") return 1
            return length(target) > length(mp) \
                && substr(target, 1, length(mp)) == mp \
                && substr(target, length(mp) + 1, 1) == "/"
        }
        {
            mp = unesc($5)
            dev = $3
            sep = 0
            for (i = 6; i <= NF; i++) {
                if ($i == "-") { sep = i; break }
            }
            if (sep == 0) next
            fs = $(sep + 1)
            if (covers(mp) && length(mp) >= bestlen) {
                bestlen = length(mp)
                bestdev = dev
                bestfs = fs
            }
            if (mp == "/") rootdev = dev
        }
        END {
            if (bestlen < 0) exit 1
            if (bestfs == "tmpfs" || bestfs == "overlay") exit 1
            if (bestdev == rootdev) exit 1
            exit 0
        }
    ' "$lkp_mountinfo"
}

# Ensure LETTA_DIR/keys/encryption_key exists (and stays valid). Skips
# without touching anything when the key comes from the environment, from
# an explicitly configured file, or when the operator opted out of secret
# encryption; skips with a warning when the directory is not on a
# persistent mount; never rewrites an existing key; generates one otherwise.
letta_ensure_key_file() {
    lek_letta_dir="$1"
    lek_key_dir="$lek_letta_dir/keys"
    lek_key_file="$lek_key_dir/encryption_key"

    if [ -n "${LETTA_ENCRYPTION_KEY:-}" ]; then
        echo "encryption key: LETTA_ENCRYPTION_KEY is set; the key file is not managed"
        return 0
    fi
    if [ -n "${LETTA_ENCRYPTION_KEY_FILE:-}" ]; then
        echo "encryption key: LETTA_ENCRYPTION_KEY_FILE is set; the key file is not managed"
        return 0
    fi
    if [ "${LETTA_ALLOW_PLAINTEXT_SECRETS:-}" = "true" ]; then
        echo "encryption key: LETTA_ALLOW_PLAINTEXT_SECRETS=true; the key file is not managed"
        return 0
    fi

    # keys/ must be a plain directory owned by the current uid and not
    # group- or other-writable — the same no-follow, ownership-aware spirit
    # as startup.sh's handling of the other LETTA_DIR subtrees. A symlinked
    # or foreign-owned key directory would let another mount (or another
    # uid) decide where the key lands.
    if [ -L "$lek_key_dir" ]; then
        echo "ERROR: $lek_key_dir is a symlink; refusing to manage the encryption key there" >&2
        exit 1
    fi
    if [ -d "$lek_key_dir" ]; then
        lek_owner="$(stat -c %u "$lek_key_dir" 2>/dev/null || stat -f %u "$lek_key_dir" 2>/dev/null)"
        if [ -n "$lek_owner" ] && [ "$lek_owner" != "$(id -u)" ]; then
            echo "ERROR: $lek_key_dir is owned by uid $lek_owner, not the current uid; refusing to manage the encryption key there" >&2
            exit 1
        fi
        lek_perm="$(stat -c %a "$lek_key_dir" 2>/dev/null || stat -f %Lp "$lek_key_dir" 2>/dev/null)"
        if [ -n "$lek_perm" ]; then
            # the last three octal digits: user, group, other. The write
            # bit sits in the digits 2, 3, 6 and 7: a group digit of
            # 2, 3, 6 or 7 is group-writable and an other digit of
            # 2, 3, 6 or 7 is other-writable — either is a refusal. The
            # case patterns must span all three digits, and POSIX sh has
            # no 8# base conversion to do this arithmetically.
            lek_last3="$(printf '%s' "$lek_perm" | awk '{ print substr($0, length($0) - 2) }')"
            case "$lek_last3" in
                ?[2367]? | ??[2367])
                    echo "ERROR: $lek_key_dir is group- or other-writable (mode $lek_perm); refusing to manage the encryption key there" >&2
                    exit 1
                    ;;
            esac
        fi
    fi
    if [ -L "$lek_key_file" ]; then
        echo "ERROR: $lek_key_file is a symlink; refusing to manage the encryption key there" >&2
        exit 1
    fi

    if [ -f "$lek_key_file" ]; then
        # An existing key is never rewritten. Validate only: the file is
        # read with exactly one trailing newline stripped and must hold at
        # least 32 characters of [A-Za-z0-9_-] (the same rules the server
        # applies when it loads the file — a mismatch here would only move
        # the failure to a later, louder place).
        lek_verdict="$(awk '
            {
                lines[NR] = $0
            }
            END {
                out = ""
                for (i = 1; i <= NR; i++) {
                    out = out lines[i]
                    if (i < NR) out = out "\n"
                }
                if (length(out) < 32) {
                    print "too short"
                    exit
                }
                if (out ~ /[^A-Za-z0-9_-]/) {
                    print "invalid character"
                    exit
                }
                print "ok"
            }
        ' "$lek_key_file")"
        if [ "$lek_verdict" != "ok" ]; then
            echo "ERROR: the existing encryption key file $lek_key_file is invalid ($lek_verdict); refusing to start" >&2
            exit 1
        fi
        return 0
    fi

    if ! letta_key_dir_persistent "$lek_letta_dir"; then
        # v0.16.44: encryption is required by default — a non-persistent
        # directory with no key anywhere cannot store a key safely, and the
        # server refuses to start without one. (The plaintext opt-out has
        # already skipped above.)
        echo "ERROR: $lek_letta_dir is not on a persistent mount and no encryption key exists; refusing to continue. Set LETTA_ENCRYPTION_KEY, or mount a volume at /data." >&2
        exit 1
    fi

    mkdir -p "$lek_key_dir"
    chmod 700 "$lek_key_dir"
    # 48 random bytes are exactly 64 base64url characters, no padding.
    # The key is written to a temp file inside keys/ and hardlinked into
    # place: ln refuses to clobber, so a key that appears concurrently is
    # kept, and the temp file is always removed.
    lek_tmp="$lek_key_dir/.encryption_key.tmp.$$"
    (
        umask 077
        head -c 48 /dev/urandom | base64 | tr -d "\n" | tr "+/" "-_" > "$lek_tmp"
    )
    chmod 600 "$lek_tmp"
    # The generation pipeline reports only the last tr's status (startup.sh
    # runs set -e): a failing head or base64 leaves the temp file empty or
    # short, and ln would install it — then every later boot finds an
    # invalid existing key and refuses to start forever, since the helper
    # never rewrites. Validate before installing: exactly 64 bytes, one
    # line, charset only.
    lek_tmp_bytes="$(wc -c < "$lek_tmp" | tr -d " ")"
    if [ "$lek_tmp_bytes" != "64" ] || ! awk 'BEGIN { ok = 1 } NR != 1 { ok = 0 } length($0) != 64 { ok = 0 } $0 !~ /^[A-Za-z0-9_-]+$/ { ok = 0 } END { exit !ok }' "$lek_tmp"; then
        rm -f "$lek_tmp"
        echo "ERROR: key generation produced an invalid file at $lek_tmp; refusing to install it" >&2
        return 1
    fi
    if ln "$lek_tmp" "$lek_key_file" 2>/dev/null; then
        rm -f "$lek_tmp"
        echo "generated a new encryption key at $lek_key_file"
    else
        rm -f "$lek_tmp"
        if [ -f "$lek_key_file" ]; then
            echo "an encryption key already exists at $lek_key_file; keeping it"
        else
            echo "ERROR: could not create the encryption key file $lek_key_file" >&2
            return 1
        fi
    fi
}
