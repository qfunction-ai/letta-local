"""The gosu-compatible privilege-drop shim: unit tests.

gosu-shim.sh replaces every gosu binary in the image (the scanner reads
binaries on disk and no gosu release ships a fixed toolchain build).
The tests drive the script in a sandbox with fakes for setpriv, id and
getent on PATH, and pin the semantics its two call sites rely on —
the pgvector base entrypoint's `gosu postgres "$BASH_SOURCE" "$@"` and
startup.sh's `gosu postgres pg_ctl ...`:

- the target command is exec'd with the target user's uid/gid and
  supplementary groups initialised;
- HOME is set to the target user's home directory;
- the target command's exit status passes through.
"""
import os
import pathlib
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIM = ROOT / "gosu-shim.sh"

FAKE_SETPRIV = """#!/bin/sh
echo "setpriv $@"
echo "HOME=$HOME"
exit "${FAKE_SETPRIV_EXIT:-0}"
"""

FAKE_ID = """#!/bin/sh
for a in "$@"; do
    case "$a" in
        -g*) echo 999 ;;
    esac
done
"""

FAKE_GETENT = """#!/bin/sh
echo "postgres:x:999:999:PostgreSQL administrator:/var/lib/postgresql:/bin/sh"
"""


def _sandbox(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("setpriv", FAKE_SETPRIV),
        ("id", FAKE_ID),
        ("getent", FAKE_GETENT),
    ):
        f = bin_dir / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "HOME": "/root"}


def _run(env, args, tmp_path, extra_env=None):
    e = dict(env)
    if extra_env:
        e.update(extra_env)
    return subprocess.run(
        ["/bin/sh", str(SHIM), *args],
        env=e,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
    )


def test_the_base_entrypoint_path_runs_the_target_under_the_target_user(tmp_path):
    env = _sandbox(tmp_path)
    r = _run(env, ["postgres", "/bin/sh", "-c", "echo hi"], tmp_path)
    assert r.returncode == 0
    assert "--reuid=postgres" in r.stdout and "--regid=999" in r.stdout
    assert "--init-groups" in r.stdout
    assert "/bin/sh -c echo hi" in r.stdout, "the target command must pass through"


def test_home_is_set_to_the_target_users_home(tmp_path):
    env = _sandbox(tmp_path)
    env["HOME"] = "/root"
    r = _run(env, ["postgres", "/bin/sh", "-c", "true"], tmp_path)
    assert "HOME=/var/lib/postgresql" in r.stdout, "HOME must be the target user's home"


def test_nonzero_exit_propagates(tmp_path):
    env = _sandbox(tmp_path)
    r = _run(env, ["postgres", "/bin/sh", "-c", "true"], tmp_path, {"FAKE_SETPRIV_EXIT": "7"})
    assert r.returncode == 7, "the target command's exit status must pass through"


def test_exec_replaces_the_process(tmp_path):
    # the shim's last statement is exec: the shim process IS the target
    src = SHIM.read_text()
    assert "exec setpriv" in src, "the shim must exec, not fork a child"


def test_uid_and_groups_flags_present(tmp_path):
    env = _sandbox(tmp_path)
    r = _run(env, ["postgres", "/bin/true"], tmp_path)
    assert "--init-groups" in r.stdout, "supplementary groups must initialise"
    assert "--reuid=postgres" in r.stdout and "--regid=999" in r.stdout

def test_gosu_suppression_paths_only_the_shim_path():
    """The gosu-path suppression is only safe while /usr/local/bin/gosu is
    the shim, so every gosu entry in the shipped ignore file must carry
    exactly that one path — nothing else, and no other path."""
    import yaml

    root = pathlib.Path(__file__).resolve().parents[2]
    doc = yaml.safe_load((root / ".trivyignore.yaml").read_text())
    entries = [e for e in (doc.get("vulnerabilities") or []) if str(e.get("id", "")).startswith("CVE-")]
    gosu = [e for e in entries if "gosu" in str(e.get("statement", ""))]
    assert gosu, "the gosu suppression set must exist"
    for e in gosu:
        assert e.get("paths") == ["usr/local/bin/gosu"], (
            f"{e.get('id')} must be scoped to exactly the gosu runtime path, got {e.get('paths')}"
        )
