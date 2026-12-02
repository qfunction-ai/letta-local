"""v0.16.43 item 3 (v2): the merge job's SBOM/provenance verify step is fail-closed and testable.

The step's run script is extracted from the workflow and executed with a stub `docker` first on
PATH. A stub that prints `null` (or nothing) for `.SBOM`/`.Provenance` on either platform must
make the script exit non-zero, naming the platform and attestation. A stub printing non-empty
JSON objects for both must let it exit 0. Every inspect call must use the published tag passed
through `env:` (never `${{ }}` interpolated into `run:`) and select the platform.
"""

import os
import pathlib
import subprocess

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
WF_PATH = ROOT / ".github/workflows/container-publish.yml"


def _verify_step():
    wf = yaml.safe_load(WF_PATH.read_text())
    steps = wf["jobs"]["merge"]["steps"]
    names = [s.get("name", "") for s in steps]
    idx = names.index("Verify SBOM and provenance for both platforms")
    return steps[idx]


def _run_verify(env, stub_script):
    stub = pathlib.Path(env["TMP"]) / "bin"
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "docker").write_text(stub_script)
    (stub / "docker").chmod(0o755)
    path = f"{stub}{os.pathsep}{os.environ.get('PATH', '')}"
    run = _verify_step()["run"]
    full_env = {**os.environ, **env, "PATH": path, "REG": "ghcr.io/qfunction-ai/letta-local", "VERSION": "0.16.43"}
    return subprocess.run(["bash", "-c", run], capture_output=True, text=True, env=full_env)


def test_verify_step_exists_after_the_manifest_push():
    wf = yaml.safe_load(WF_PATH.read_text())
    steps = wf["jobs"]["merge"]["steps"]
    names = [s.get("name", "") for s in steps]
    assert names.index("Verify SBOM and provenance for both platforms") > names.index("Create manifest list and push")
    step = _verify_step()
    assert step.get("working-directory") == "/tmp/digests"
    assert "REG" in step.get("env", {}) and "VERSION" in step.get("env", {})
    assert "${{ steps.meta.outputs.tags }}" not in step["run"]


def test_missing_attestation_fails_closed_and_names_it(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    stub = 'case "$*" in *".SBOM"*) echo null ;; *".Provenance"*) echo null ;; *) exit 0 ;; esac'
    r = _run_verify({k: v for k, v in os.environ.items() if k in ("TMP",)}, stub) if False else _run_verify(
        {"TMP": str(tmp_path)}, stub)
    assert r.returncode != 0
    assert "MISSING: SBOM for linux/amd64" in r.stderr
    assert "MISSING: Provenance for linux/arm64" in r.stderr


def test_present_attestations_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    stub = 'case "$*" in *".SBOM"*) echo \'{"linux/amd64":{}}\' ;; *".Provenance"*) echo \'{"linux/arm64":{"key":"v"}}\' ;; *) exit 0 ;; esac'
    r = _run_verify({"TMP": str(tmp_path)}, stub)
    assert r.returncode == 0, r.stderr


def test_every_inspect_call_uses_the_published_tag_and_selects_the_platform(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    calls = []
    stub = ('for a in "$@"; do echo "CALL:$a" >> "$CALLS"; done; '
            'case "$*" in *".SBOM"*) echo \'{"x":{}}\' ;; *".Provenance"*) echo \'{"y":{}}\' ;; esac')
    env = {"TMP": str(tmp_path), "CALLS": str(tmp_path / "calls")}
    (tmp_path / "calls").write_text("")
    r = _run_verify(env, stub)
    calls = (tmp_path / "calls").read_text()
    assert "ghcr.io/qfunction-ai/letta-local:0.16.43" in calls, calls
    assert "linux/amd64" in calls and "linux/arm64" in calls


def test_sbom_true_and_provenance_mode_max_stay():
    text = WF_PATH.read_text()
    assert "sbom: true" in text
    assert "provenance: mode=max" in text


def test_workflow_permissions_unchanged():
    wf = yaml.safe_load(WF_PATH.read_text())
    assert wf["permissions"]["packages"] == "write"
    assert wf["permissions"]["contents"] == "read"
    assert "id-token" not in wf["permissions"]
