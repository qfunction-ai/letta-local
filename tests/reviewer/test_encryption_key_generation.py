"""The startup-time encryption key file (letta/server/encryption_key.sh).

The helper runs at container boot in the internal-Postgres path: it
generates ${LETTA_DIR}/keys/encryption_key when the directory sits on a
persistent mount, never rewrites an existing key, validates any existing
key (one trailing newline stripped; at least 32 characters of
[A-Za-z0-9_-]) and refuses to start on an invalid one, and skips without
touching anything when the key comes from the environment or the
operator opted out. Persistence is decided from mountinfo: the
longest-prefix mount must not be tmpfs/overlay and must be on a device
other than the mount of /.

These tests drive the helper through bash against a temp dir and a fake
mountinfo file (LETTA_MOUNTINFO). The root-only case skips everywhere the
suite does not run as root.
"""

import os
import pathlib
import re
import stat
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
HELPER = REPO / "letta" / "server" / "encryption_key.sh"
STARTUP = REPO / "letta" / "server" / "startup.sh"

KEY_LINE_RE = re.compile(r"^[A-Za-z0-9_-]{64}$")


def mountinfo_line(mount_id, parent, dev, mount_point, fstype, source="src"):
    return f"{mount_id} {parent} {dev} / {mount_point} rw - {fstype} {source} rw"


def write_mountinfo(tmp_path, lines):
    path = tmp_path / "mountinfo"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def run_helper(tmp_path, letta_dir, mountinfo, extra_env=None, preamble=""):
    """Source the helper and run letta_ensure_key_file against letta_dir."""
    env = dict(os.environ)
    for var in ("LETTA_ENCRYPTION_KEY", "LETTA_ENCRYPTION_KEY_FILE", "LETTA_ALLOW_PLAINTEXT_SECRETS", "LETTA_MOUNTINFO"):
        env.pop(var, None)
    if extra_env:
        env.update(extra_env)
    env["LETTA_MOUNTINFO"] = mountinfo
    script = f'. "{HELPER}"\n{preamble}\nletta_ensure_key_file "{letta_dir}"\n'
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)


def ext4_persistent_layout(tmp_path, mount_point=None):
    """An ephemeral / (overlay) plus a persistent ext4 volume. By default
    the volume is mounted at the temp tree's ancestor so it covers the
    letta_dir the test actually uses; a test may pass an explicit mount
    point instead (e.g. /data, for the pure persistence-decision check)."""
    if mount_point is None:
        mount_point = str(tmp_path)
    return write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "overlay", "overlay"),
            mountinfo_line(20, 1, "259:2", mount_point, "ext4", "/dev/sda2"),
        ],
    )


def test_the_first_run_generates_a_64_char_key_file_with_strict_modes(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode == 0, result.stderr
    key_file = letta_dir / "keys" / "encryption_key"
    assert key_file.exists()
    content = key_file.read_text()
    assert KEY_LINE_RE.match(content), content
    assert len(content) == 64
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert stat.S_IMODE((letta_dir / "keys").stat().st_mode) == 0o700


def test_the_second_run_keeps_the_key_byte_identical(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    first = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert first.returncode == 0, first.stderr
    before = (letta_dir / "keys" / "encryption_key").read_bytes()
    second = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert second.returncode == 0, second.stderr
    assert (letta_dir / "keys" / "encryption_key").read_bytes() == before


@pytest.mark.parametrize("content", ["too-short\n", "this key has a space inside and is long enough to pass length checks\n"])
def test_an_invalid_existing_key_file_refuses_to_start_and_stays_unchanged(tmp_path, content):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    key_file = letta_dir / "keys" / "encryption_key"
    key_file.parent.mkdir()
    key_file.write_text(content)
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert str(key_file) in combined
    assert key_file.read_text() == content


@pytest.mark.parametrize(
    "env_name, env_value",
    [
        ("LETTA_ENCRYPTION_KEY", "env-key-abcdefghijklmnopqrstuvwxyz0123456789"),
        ("LETTA_ENCRYPTION_KEY_FILE", "/somewhere/else/key"),
        ("LETTA_ALLOW_PLAINTEXT_" + "SECRETS", "true"),
    ],
)
def test_each_skip_leaves_no_file_and_says_why(tmp_path, env_name, env_value):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo, extra_env={env_name: env_value})
    assert result.returncode == 0, result.stderr
    assert not (letta_dir / "keys" / "encryption_key").exists()
    # the skip line names the reason (the variable that caused it)
    assert env_name in result.stdout
    assert "the key file is not managed" in result.stdout


def test_ext4_on_its_own_device_persists(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode == 0, result.stderr
    assert (letta_dir / "keys" / "encryption_key").exists()


def test_a_volume_mounted_at_data_with_the_dir_at_data_letta_persists(tmp_path):
    """The container case: an ext4 volume mounted at /data and the key dir
    at /data/letta — the dir sits under the mount, not on it. Checked two
    ways: the persistence decision itself against the real /data path, and
    the full generation flow against a temp dir covered by a volume mount
    at its ancestor (so the test never writes to the real /data)."""
    mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "overlay", "overlay"),
            mountinfo_line(20, 1, "259:2", "/data", "ext4", "/dev/sda2"),
        ],
    )
    decision = subprocess.run(
        ["bash", "-c", f'. "{HELPER}"\nletta_key_dir_persistent "/data/letta"'],
        capture_output=True,
        text=True,
        env={**os.environ, "LETTA_MOUNTINFO": mountinfo},
    )
    assert decision.returncode == 0, decision.stderr

    # the same prefix logic through the full flow, with the volume at the
    # temp tree's ancestor
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    ancestor = str(tmp_path)
    covered_mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "overlay", "overlay"),
            mountinfo_line(20, 1, "259:2", ancestor, "ext4", "/dev/sda2"),
        ],
    )
    result = run_helper(tmp_path, str(letta_dir), covered_mountinfo)
    assert result.returncode == 0, result.stderr
    assert (letta_dir / "keys" / "encryption_key").exists()
    assert "not on a persistent mount" not in result.stdout


def test_tmpfs_never_persists(tmp_path):
    """v0.16.44: a tmpfs data dir with no key anywhere refuses (exit 1,
    encryption is required by default) — the old warn-and-skip is gone."""
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "ext4", "/dev/sda1"),
            mountinfo_line(20, 1, "0:99", "/data", "tmpfs", "tmpfs"),
        ],
    )
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert "mount a volume at /data" in result.stdout + result.stderr
    assert "LETTA_ENCRYPTION_KEY" in result.stdout + result.stderr
    assert not (letta_dir / "keys" / "encryption_key").exists()


def test_overlay_never_persists(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "ext4", "/dev/sda1"),
            mountinfo_line(20, 1, "0:99", "/data", "overlay", "overlay"),
        ],
    )
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert not (letta_dir / "keys" / "encryption_key").exists()


def test_a_mount_on_the_same_device_as_root_never_persists(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "ext4", "/dev/sda1"),
            mountinfo_line(20, 1, "0:1", "/data", "ext4", "/dev/sda1"),
        ],
    )
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert not (letta_dir / "keys" / "encryption_key").exists()


def test_non_persistent_refuses_with_no_key_file(tmp_path):
    """v0.16.44: warn-and-skip became refuse — a non-persistent dir with no
    key file means the server would start without a key, which no longer
    happens. The message names the two fixes."""
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = write_mountinfo(
        tmp_path,
        [mountinfo_line(1, 0, "0:1", "/", "overlay", "overlay")],
    )
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert not (letta_dir / "keys" / "encryption_key").exists()
    combined = result.stdout + result.stderr
    assert "Set LETTA_ENCRYPTION_KEY" in combined
    assert "mount a volume at /data" in combined


def test_with_the_opt_out_a_non_persistent_dir_still_skips(tmp_path):
    """v0.16.44: with LETTA_ALLOW_PLAINTEXT_SECRETS=true the helper keeps
    skipping (the plaintext opt-out) — the refusal is for everyone else."""
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = write_mountinfo(
        tmp_path,
        [mountinfo_line(1, 0, "0:1", "/", "overlay", "overlay")],
    )
    result = run_helper(
        tmp_path,
        str(letta_dir),
        mountinfo,
        extra_env={("LETTA_ALLOW_PLAINTEXT_" + "SECRETS"): "true"},
    )
    assert result.returncode == 0, result.stderr
    assert not (letta_dir / "keys" / "encryption_key").exists()
    assert "the key file is not managed" in result.stdout


def test_the_key_value_never_reaches_stdout_or_stderr(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode == 0, result.stderr
    key_value = (letta_dir / "keys" / "encryption_key").read_text().strip()
    assert key_value
    assert key_value not in result.stdout
    assert key_value not in result.stderr


@pytest.mark.parametrize(
    "keys_mode, expect_refusal",
    [
        ("770", True),  # group-writable
        ("720", True),  # group-writable
        ("760", True),  # group-writable
        ("702", True),  # other-writable
        ("777", True),  # both
        ("700", False),
        ("750", False),  # group read+execute, not writable
        ("755", False),
    ],
)
def test_keys_dir_modes(tmp_path, keys_mode, expect_refusal):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    keys_dir = letta_dir / "keys"
    keys_dir.mkdir()
    keys_dir.chmod(int(keys_mode, 8))
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    if expect_refusal:
        assert result.returncode != 0
        assert str(keys_dir) in result.stdout + result.stderr
        assert not (keys_dir / "encryption_key").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (keys_dir / "encryption_key").exists()


def test_a_failed_generation_refuses_to_install_an_empty_key(tmp_path):
    """With a broken `head` on PATH the pipeline produces an empty temp
    file. The helper must refuse to install it, remove the temp file, and
    leave no key behind — otherwise every later boot would find an invalid
    existing key and refuse to start forever."""
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    (fake_bin / "head").write_text("#!/bin/sh\nexit 0\n")
    (fake_bin / "head").chmod(0o755)
    env_prefix = f'export PATH="{fake_bin}:$PATH"\n'
    result = run_helper(tmp_path, str(letta_dir), mountinfo, preamble=env_prefix)
    assert result.returncode != 0
    assert str(letta_dir / "keys") in result.stdout + result.stderr
    assert not (letta_dir / "keys" / "encryption_key").exists()
    assert list((letta_dir / "keys").iterdir()) == []


def test_a_symlinked_keys_dir_is_refused_with_nothing_written_to_the_target(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    (letta_dir / "keys").symlink_to(target)
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert str(letta_dir / "keys") in result.stdout + result.stderr
    assert list(target.iterdir()) == []


def test_a_symlinked_key_file_is_refused(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    keys_dir = letta_dir / "keys"
    keys_dir.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("innocent file\n")
    (keys_dir / "encryption_key").symlink_to(victim)
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode != 0
    assert str(keys_dir / "encryption_key") in result.stdout + result.stderr
    assert victim.read_text() == "innocent file\n"


def test_stacked_mountinfo_lines_use_the_last_one(tmp_path):
    """When two mountinfo lines share a mount point, the later line is the
    mount on top — here an ephemeral tmpfs stacked over an ext4 volume. The
    topmost mount decides: not persistent."""
    mountinfo = write_mountinfo(
        tmp_path,
        [
            mountinfo_line(1, 0, "0:1", "/", "ext4", "/dev/sda1"),
            mountinfo_line(20, 1, "259:2", "/data", "ext4", "/dev/sda2"),
            mountinfo_line(30, 1, "0:99", "/data", "tmpfs", "tmpfs"),
        ],
    )
    decision = subprocess.run(
        ["bash", "-c", f'. "{HELPER}"\nletta_key_dir_persistent "/data/letta"'],
        capture_output=True,
        text=True,
        env={**os.environ, "LETTA_MOUNTINFO": mountinfo},
    )
    assert decision.returncode != 0


def test_startup_sh_exports_no_key_variable_and_calls_the_helper_before_the_migration():
    text = STARTUP.read_text()
    export_lines = [line for line in text.splitlines() if "export" in line and "LETTA_ENCRYPTION_KEY" in line]
    assert export_lines == [], export_lines
    helper_calls = [i for i, line in enumerate(text.splitlines()) if "letta_ensure_key_file" in line and not line.strip().startswith("#")]
    alembic_lines = [i for i, line in enumerate(text.splitlines()) if "alembic upgrade head" in line]
    assert helper_calls and alembic_lines
    assert helper_calls[0] < alembic_lines[0]
    # and the ownership handling never touches keys/
    ownership_lines = [
        line for line in text.splitlines()
        if (line.strip().startswith("chown") or line.strip().startswith("find") or line.strip().startswith("chmod")) and "keys" in line
    ]
    assert ownership_lines == [], ownership_lines


@pytest.mark.skipif(os.geteuid() != 0, reason="the unprivileged-read check needs root")
def test_an_unprivileged_uid_cannot_read_the_key_file(tmp_path):
    letta_dir = tmp_path / "letta"
    letta_dir.mkdir()
    mountinfo = ext4_persistent_layout(tmp_path)
    result = run_helper(tmp_path, str(letta_dir), mountinfo)
    assert result.returncode == 0, result.stderr
    key_file = letta_dir / "keys" / "encryption_key"
    probe = subprocess.run(
        ["setpriv", "--reuid", "65534", "--regid", "65534", "--clear-groups", "cat", str(key_file)],
        capture_output=True,
        text=True,
    )
    assert probe.returncode != 0
