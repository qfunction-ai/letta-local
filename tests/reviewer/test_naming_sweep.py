"""v0.16.42 naming sweep: no personal or internal project names in the public tree (reviewer-authored).

The repository is public. Plans, evidence docs, code comments, tests and rig scripts named the maintainer and
three internal consumer projects. The maintainer's decision (2026-12-01): sweep the whole tree, in file
contents and in file names. This guard keeps them out, in any case and inside identifiers and file names
(`_X_`), plus one lowercase repository-name form. Generic uses (a streaming "delta", `ToolCallDelta`, test tags)
are lowercase or part of a longer word and don't match; the two generic all-caps uses are listed below.

Every subprocess gets an explicit env with no GIT_* or PYTEST* variables and GIT_CONFIG_NOSYSTEM=1 (this file
runs inside the pre-push hook; P0-10).
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELF = pathlib.Path(__file__).resolve().relative_to(ROOT).as_posix()

# Assembled at run time so this file doesn't carry the words it bans.
_WORDS = ["Ry" + "an", "Del" + "ta", "Nab" + "la", "Epsi" + "lon"]
_FORMS = _WORDS + [w.upper() for w in _WORDS]
CONTENT = re.compile(r"(?:^|[^A-Za-z])(" + "|".join(_FORMS) + r")(?=[^a-z]|$)|" + ("del" + "ta") + r"[-_]release")
PATHS = re.compile("|".join(w.lower() for w in _WORDS), re.I)

# (path, text on the line) pairs where the word is generic.
ALLOWED = {
    ("letta/settings.py", "{0: UNSPECIFIED, 1: "),  # OTel metric temporality
    ("tests/test_reasoning_watchdog.py", "the consecutive-identical-"),
}


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST"))}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, env=_clean_env(), capture_output=True, check=True, timeout=60).stdout
    return [p for p in out.decode().split("\0") if p]


def test_the_tree_is_listed():
    files = _tracked()
    assert SELF in files or len(files) > 1000, "git ls-files did not list this checkout"


def test_no_file_name_carries_a_name():
    assert [p for p in _tracked() if PATHS.search(p)] == []


def test_no_file_content_carries_a_name():
    hits = []
    for rel in _tracked():
        if rel == SELF:
            continue
        path = ROOT / rel
        if not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue  # binary
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            m = CONTENT.search(line)
            if m and not any(rel == p and text in line for p, text in ALLOWED):
                hits.append(f"{rel}:{n}: {line.strip()[:160]}")
    assert hits == [], f"{len(hits)} line(s):\n" + "\n".join(hits[:200])


def test_the_allowed_generic_uses_still_exist():
    # An allowlist entry that no longer matches anything is removed, not kept.
    for rel, text in ALLOWED:
        assert text in (ROOT / rel).read_text(), (rel, text)
