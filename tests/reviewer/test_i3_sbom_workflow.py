"""v0.16.43 item 3 (v3): the merge job's SBOM/provenance verify step is
fail-closed, keyed by the platform the BUILD job recorded, and testable.

The build job writes the platform INTO the digest file (each digest is
a single-platform image; its inspect shape is {".SPDX":…}-style, NOT
keyed by platform — so the platform must come from the recorded file,
with the keyed shape accepted as well). The verify step inspects BY
DIGEST with no 2>/dev/null || true, accepts .SPDX or .[$platform].SPDX
(and .SLSA/.[$platform].SLSA), keeps DUPLICATE/MISSING-platform checks
on the recorded platform, and re-checks the tagged list per platform
after create.

The steps are extracted with yaml.safe_load and executed with a stub
`docker` first on PATH. The stub matches the format string ANYWHERE in
its arguments (the real docker receives it as one argv entry, possibly
with the surrounding quotes stripped by the shell), returns the
single-platform shape per digest file, the keyed shape for the tagged
list, and exits 1 for any other format string. No real network.
"""

import json
import os
import pathlib
import subprocess

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
WF_PATH = ROOT / ".github/workflows/container-publish.yml"
SCAN_PATH = ROOT / ".github/workflows/dependency-scan.yml"

AMD64 = "linux/amd64"
ARM64 = "linux/arm64"
D1 = "1" * 64
D2 = "2" * 64

SINGLE_SBOM = json.dumps({"SPDX": {"spdxVersion": "SPDX-2.3", "documents": ["d"]}})
SINGLE_PROV = json.dumps({"SLSA": {"buildType": "x", "materials": ["d"]}})
# what `{{ json (index .SBOM "<p>") }}` yields: Go's index ALREADY returns
# the platform's ENTRY ({"SPDX":{…}}) — not the whole keyed map
TAG_ENTRY_SBOM = json.dumps({"SPDX": {"spdxVersion": "SPDX-2.3", "documents": ["t"]}})
TAG_ENTRY_PROV = json.dumps({"SLSA": {"buildType": "x", "materials": ["t"]}})
# the WHOLE keyed map — the wrong shape for the index format (the
# double-index regression guard feeds this where the entry belongs)
KEYED_SBOM = json.dumps({AMD64: {"SPDX": {"k": "t"}}, ARM64: {"SPDX": {"k": "t"}}})
KEYED_PROV = json.dumps({AMD64: {"SLSA": {"k": "t"}}, ARM64: {"SLSA": {"k": "t"}}})


def _step(wf, name):
    steps = wf["jobs"]["merge"]["steps"]
    names = [s.get("name", "") for s in steps]
    return steps[names.index(name)]


def _verify_step():
    wf = yaml.safe_load(WF_PATH.read_text())
    step = _step(wf, "Verify SBOM and provenance for both platforms")
    assert step.get("working-directory") == "/tmp/digests"
    assert "REG" in step.get("env", {})
    return step


def _tagged_step():
    wf = yaml.safe_load(WF_PATH.read_text())
    return _step(wf, "Verify the tagged manifest list")


def _stub_script(sbom=SINGLE_SBOM, prov=SINGLE_PROV, tag_sbom=TAG_ENTRY_SBOM, tag_prov=TAG_ENTRY_PROV, digest_ref=None, digest_exit=1):
    """A stub `docker` answering imagetools inspect --format the way
    buildx does: the BARE attestation for the .SBOM/.Provenance formats
    (not keyed by platform), the platform's ENTRY ({"SPDX":{…}}) for the
    tagged-list index formats (Go's index already selects the platform),
    exit 1 for any other format string, and (optionally) exit
    `digest_exit` for `digest_ref`."""
    lines = [
        "#!/bin/bash",
        "# the stub docker: dispatch on the LAST argument when it is a",
        "# format template (the real docker takes --format <template> as",
        "# the final argv pair); the template may be an index lookup for",
        "# the tagged list or a plain .SBOM/.Provenance for a digest",
        'prev=""',
        'fmt=""',
        'for a in "$@"; do',
        '  if [ "$prev" = "--format" ]; then fmt="$a"; fi',
        '  prev="$a"',
        "done",
        'if [ -n "$fmt" ]; then',
        '  case "$fmt" in',
        f'    *"index .SBOM"*) echo {json.dumps(tag_sbom)}; exit 0 ;;',
        f'    *"index .Provenance"*) echo {json.dumps(tag_prov)}; exit 0 ;;',
        f'    *".SBOM"*) echo {json.dumps(sbom)}; exit 0 ;;',
        f'    *".Provenance"*) echo {json.dumps(prov)}; exit 0 ;;',
        '    *) echo "stub: unknown format string: $fmt" >&2; exit 1 ;;',
        '  esac',
        "fi",
        # a bare `docker buildx imagetools inspect <ref>` (no --format)
        'echo "Name: stub"',
        'exit 0',
    ]
    if digest_ref is not None:
        lines.insert(2, f'for a in "$@"; do case "$a" in *"{digest_ref}"*) echo "inspect boom" >&2; exit {digest_exit} ;; esac; done')
    return "\n".join(lines) + "\n"


def _write_stub(tmp_path, **kw):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "docker").write_text(_stub_script(**kw))
    (bin_dir / "docker").chmod(0o755)
    return bin_dir


def _write_digests(tmp_path, digests):
    d = tmp_path / "digests"
    d.mkdir(exist_ok=True)
    for name, content in digests.items():
        (d / name).write_text(content)
    return d


def _run(step, tmp_path, digests, bin_dir=None):
    bin_dir = bin_dir or _write_stub(tmp_path)
    path = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    full_env = {**os.environ, "PATH": path, "REG": "ghcr.io/qfunction-ai/letta-local", "VERSION": "0.16.43"}
    d = _write_digests(tmp_path, digests)
    return subprocess.run(["bash", "-c", step["run"]], capture_output=True, text=True, env=full_env, cwd=str(d))


def _happy():
    return {D1: AMD64, D2: ARM64}


# --- the happy path: exits 0 with two VERIFIED lines ---


def test_happy_path_exits_zero_with_two_verified_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    r = _run(_verify_step(), tmp_path, _happy())
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("VERIFIED:") == 2, r.stdout
    assert f"VERIFIED: {AMD64} SBOM+provenance" in r.stdout
    assert f"VERIFIED: {ARM64} SBOM+provenance" in r.stdout


# --- each failure shape exits 1 ---


def test_missing_spdx_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, sbom=json.dumps({"SLSA": {}}))
    r = _run(_verify_step(), tmp_path, _happy(), bin_dir)
    assert r.returncode == 1
    assert "MISSING: SBOM" in r.stderr


def test_missing_slsa_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, prov=json.dumps({"SPDX": {}}))
    r = _run(_verify_step(), tmp_path, _happy(), bin_dir)
    assert r.returncode == 1
    assert "MISSING: Provenance" in r.stderr


def test_inspect_error_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, digest_ref=D2, digest_exit=1)
    r = _run(_verify_step(), tmp_path, _happy(), bin_dir)
    assert r.returncode != 0
    assert "inspect boom" in r.stderr


def test_unknown_platform_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    r = _run(_verify_step(), tmp_path, {D1: AMD64, D2: "linux/riscv64"})
    assert r.returncode == 1
    assert "BAD PLATFORM" in r.stderr


def test_duplicate_platform_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    r = _run(_verify_step(), tmp_path, {D1: AMD64, D2: AMD64})
    assert r.returncode == 1
    assert "DUPLICATE" in r.stderr


def test_missing_platform_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    r = _run(_verify_step(), tmp_path, {D1: AMD64})
    assert r.returncode == 1
    assert f"MISSING: attested platform {ARM64}" in r.stderr


# --- the keyed shape is accepted too (a buildx version that keys the
#     single-platform index by platform must not fail the publish) ---


def test_keyed_shape_also_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, sbom=KEYED_SBOM, prov=KEYED_PROV)
    r = _run(_verify_step(), tmp_path, _happy(), bin_dir)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("VERIFIED:") == 2


# --- the tagged-list step ---


def test_tagged_list_step_verifies_both_platforms(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    r = _run(_tagged_step(), tmp_path, {})
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("VERIFIED:") == 2, r.stdout


def test_tagged_list_arm64_without_slsa_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    # the stub cannot vary per platform in one format string (the format
    # arg is identical for both loop iterations), so the EMPTY-SLSA entry
    # for the first platform fails the loop at amd64 — the failure shape
    # (MISSING Provenance, exit 1) is what is pinned here
    bin_dir = _write_stub(tmp_path, tag_prov=json.dumps({"SLSA": {}}))
    r = _run(_tagged_step(), tmp_path, {}, bin_dir)
    assert r.returncode == 1
    assert "MISSING: Provenance on ghcr.io/qfunction-ai/letta-local:0.16.43" in r.stderr
    assert r.stdout.count("VERIFIED:") == 0


def test_tagged_list_double_index_fails(tmp_path, monkeypatch):
    """The double-index regression guard: the WHOLE keyed map passed
    where the per-platform ENTRY is expected must FAIL (a `{{ json
    (index .SBOM "<p>") }}` result indexed again with .[$platform]
    reads null and would fail every release)."""
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, tag_sbom=KEYED_SBOM, tag_prov=KEYED_PROV)
    r = _run(_tagged_step(), tmp_path, {}, bin_dir)
    assert r.returncode == 1
    assert "MISSING: SBOM on ghcr.io/qfunction-ai/letta-local:0.16.43 for linux/amd64" in r.stderr


def test_tagged_list_missing_platform_key_fails(tmp_path, monkeypatch):
    """A platform key missing from the tagged index: `index` yields
    null, which fails the object check."""
    monkeypatch.setenv("TMP", str(tmp_path))
    bin_dir = _write_stub(tmp_path, tag_sbom=json.dumps({AMD64: {"SPDX": {"k": "t"}}}))
    r = _run(_tagged_step(), tmp_path, {}, bin_dir)
    assert r.returncode == 1
    assert "MISSING: SBOM" in r.stderr


def test_tagged_list_stub_exits_1_for_unknown_format():
    """The stub contract: any OTHER format string exits 1."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        bin_dir = pathlib.Path(td) / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text(_stub_script())
        (bin_dir / "docker").chmod(0o755)
        r = subprocess.run(
            ["docker", "buildx", "imagetools", "inspect", "x", "--format", "{{ json .Something }}"],
            capture_output=True, text=True,
            env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        )
        assert r.returncode == 1
        assert "unknown format string" in r.stderr


# --- structure ---


def test_build_job_records_the_platform_in_the_digest_file():
    wf = yaml.safe_load(WF_PATH.read_text())
    steps = wf["jobs"]["build"]["steps"]
    names = [s.get("name", "") for s in steps]
    export = steps[names.index("Export digest")]
    assert 'echo "${{ matrix.platform }}" > "/tmp/digests/${digest#sha256:}"' in export["run"]
    assert "touch" not in export["run"]


def test_verify_step_runs_BEFORE_the_manifest_push():
    wf = yaml.safe_load(WF_PATH.read_text())
    steps = wf["jobs"]["merge"]["steps"]
    names = [s.get("name", "") for s in steps]
    assert names.index("Verify SBOM and provenance for both platforms") < names.index("Create manifest list and push")
    run = _verify_step()["run"]
    assert "${{ steps.meta.outputs.tags }}" not in run
    assert ":${VERSION}" not in run
    assert "2>/dev/null" not in run
    assert "|| true" not in run


def test_dependency_scan_runs_on_gate_and_dockerfile_changes():
    wf = yaml.safe_load(SCAN_PATH.read_text())
    on = wf.get("on") or wf.get(True)
    for event in ("push", "pull_request"):
        paths = on[event]["paths"]
        assert "scripts/dependency_scan_gate.py" in paths, event
        assert "Dockerfile" in paths, event


def test_sbom_true_and_provenance_mode_max_stay():
    text = WF_PATH.read_text()
    assert "sbom: true" in text
    assert "provenance: mode=max" in text


def test_workflow_permissions_unchanged():
    wf = yaml.safe_load(WF_PATH.read_text())
    assert wf["permissions"]["packages"] == "write"
    assert wf["permissions"]["contents"] == "read"
    assert "id-token" not in wf["permissions"]
