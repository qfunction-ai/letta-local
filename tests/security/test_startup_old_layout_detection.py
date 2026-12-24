"""The startup.sh old-layout detection: a pre-.41 volume (a /root/.letta
mount point, or the agent_files/ layout) gives the banner and keeps the
old path; a bare logs/ directory (created by a container exec that ran
the letta CLI without LETTA_DIR) gives no banner, and LETTA_DIR becomes
/data/letta."""

import subprocess

STARTUP = "letta/server/startup.sh"
CUT_AT = "# v0.16.41 (sandbox uid writable dirs)"


def _run_detection(tmp_path, make_root_letta, mounts_text=None):
    """Run startup.sh's detection block with /root, /data and
    /proc/mounts scoped into the test's temp tree."""
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    make_root_letta(root)
    script = open(STARTUP).read()
    script = script.split(CUT_AT)[0]
    script = script.replace("/proc/mounts", str(tmp_path / "proc_mounts"))
    script = script.replace("/root/.letta", str(root / ".letta"))
    script = script.replace('"/data/letta"', f'"{tmp_path}/data_letta"')
    script += f"\nprintf 'LETTA_DIR=%s\\n' \"${{LETTA_DIR:-}}\"\n"
    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        mounts_text
        or f"sysfs /sys sysfs rw 0 0\nproc /proc proc rw 0 0\noverlay {tmp_path}/root/.letta overlay rw 0 0\n"
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        env={"PATH": "/bin:/usr/bin"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = proc.stdout + proc.stderr
    letta_dir = None
    for line in out.splitlines():
        if line.startswith("LETTA_DIR="):
            letta_dir = line.split("=", 1)[1]
    return out, letta_dir


def test_a_mounted_root_letta_gives_the_banner_and_keeps_the_old_path(tmp_path):
    out, letta_dir = _run_detection(
        tmp_path,
        lambda root: (root / ".letta" / "config").mkdir(parents=True),
    )
    assert "WARNING: a populated" in out and "pre-v0.16.41 volume mount" in out, "the banner did not print for a mount-point /root/.letta"
    assert "TOOL EXECUTION IS DISABLED" in out
    assert letta_dir == "", out


def test_a_mount_check_ignores_a_non_mount_directory(tmp_path):
    # the same populated directory WITHOUT a /root/.letta mount line:
    # only the agent_files/ layout can trip the banner now
    out, letta_dir = _run_detection(
        tmp_path,
        lambda root: (root / ".letta" / "config").mkdir(parents=True),
        mounts_text=f"sysfs /sys sysfs rw 0 0\nproc /proc proc rw 0 0\n",
    )
    assert "populated /root/.letta" not in out, out
    assert letta_dir == f"{tmp_path}/data_letta", out


def test_the_agent_files_layout_gives_the_banner_without_a_mount(tmp_path):
    def make(root):
        (root / ".letta" / "agent_files").mkdir(parents=True)

    out, letta_dir = _run_detection(
        tmp_path,
        make,
        mounts_text="sysfs /sys sysfs rw 0 0\nproc /proc proc rw 0 0\n",
    )
    assert "WARNING: a populated" in out and "pre-v0.16.41 volume mount" in out, "the banner did not print for the agent_files layout"
    assert "TOOL EXECUTION IS DISABLED" in out
    assert letta_dir == "", out


def test_a_bare_logs_dir_from_an_exec_gives_no_banner_and_uses_data_letta(tmp_path):
    def make(root):
        (root / ".letta" / "logs").mkdir(parents=True)
        (root / ".letta" / "logs" / "Letta.log").touch()

    out, letta_dir = _run_detection(
        tmp_path,
        make,
        mounts_text="sysfs /sys sysfs rw 0 0\nproc /proc proc rw 0 0\n",
    )
    assert "WARNING: a populated" not in out, "the banner tripped on an exec-created logs/ directory"
    assert letta_dir == f"{tmp_path}/data_letta", out


def test_an_empty_root_letta_gives_no_banner(tmp_path):
    out, letta_dir = _run_detection(
        tmp_path,
        lambda root: (root / ".letta").mkdir(),
        mounts_text="sysfs /sys sysfs rw 0 0\nproc /proc proc rw 0 0\n",
    )
    assert "populated /root/.letta" not in out
    assert letta_dir == f"{tmp_path}/data_letta", out
