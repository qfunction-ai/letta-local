#!/usr/bin/env python3
"""The one secret scan for posted evidence and logs (v0.16.42 P0-4).

Usage: secret_scan.py FILE [FILE ...]
Exit 0 = clean, 1 = a possible secret (pattern name and line numbers printed, never the match), 2 = usage
error. post_evidence.sh runs it on every log before posting; the reviewer kit's post_log.sh uses it too.

Environment:
  SECRET_SCAN_ALLOW  a file of exact strings (one per line) that are approved test fixtures; they are masked
                     before matching, and anything else on the line is still scanned.
  SECRET_SCAN_EXTRA  a file of extra patterns, "name<TAB>regex" per line, for values that must not be named
                     in a public repository (kept outside it).
"""

import os
import re
import sys

PATTERNS = [
    ("github-token", r"gh[opsur]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    ("api-key", r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}"),
    ("aws-key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("private-key", r"BEGIN [A-Z ]*PRIVATE KEY"),
    ("slack-token", r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    ("bearer", r"[Bb]earer [A-Za-z0-9._~+/-]{20,}"),
    ("jwt", r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."),
    # any driver suffix (+pg8000, +psycopg, +asyncpg); a "***" password is SQLAlchemy's redacted form
    ("db-url-password", r"postgres(?:ql)?(?:\+[a-z0-9_]+)?://[^:@\s/]+:(?!\*\*\*@)[^@\s]+@"),
    ("pgpassword", r"PGPASS" r"WORD=[^\s\"'$]{6,}"),  # split so this file does not match itself
    ("secret-assign", r"(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY)[A-Z_]*[=:]\s*[^\s$-]\S{5,}"),
]


def _lines(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def load_patterns(environ=os.environ):
    patterns = [(name, re.compile(rx)) for name, rx in PATTERNS]
    extra = environ.get("SECRET_SCAN_EXTRA")
    if extra:
        for line in _lines(extra):
            name, _, rx = line.partition("\t")
            if not rx:
                raise ValueError("each line of the SECRET_SCAN_EXTRA file must be 'name<TAB>regex'")
            patterns.append((name, re.compile(rx)))
    return patterns


def load_allow(environ=os.environ):
    path = environ.get("SECRET_SCAN_ALLOW")
    return _lines(path) if path else []


def scan_text(text, patterns, allow=()):
    """Return {pattern name: [line numbers]} for every possible secret in text."""
    hits = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        for value in allow:
            line = line.replace(value, "<ALLOWED>")
        for name, rx in patterns:
            if rx.search(line):
                hits.setdefault(name, []).append(lineno)
    return hits


def main(argv):
    if len(argv) < 2:
        print("usage: secret_scan.py FILE [FILE ...]", file=sys.stderr)
        return 2
    try:
        patterns, allow = load_patterns(), load_allow()
    except (OSError, ValueError, re.error) as e:
        print(f"secret_scan: {e}", file=sys.stderr)
        return 2
    found = False
    for path in argv[1:]:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            print(f"secret_scan: cannot read {path}: {e}", file=sys.stderr)
            return 2
        for name, lines in scan_text(text, patterns, allow).items():
            print(f"HIT [{name}] in {path} at lines: {' '.join(map(str, lines[:50]))}")
            found = True
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
