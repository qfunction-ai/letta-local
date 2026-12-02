"""v0.16.43 item 3: the published image ships an SBOM and provenance, verified at merge time.

The publish workflow's build step records an SBOM (`sbom: true`) and full provenance
(`provenance: mode=max`); the merge job fails closed if either attestation is missing for
either platform; tags reach the shell through env (never `${{ steps.meta.outputs.tags }}`
interpolated into a run string).
"""

import pathlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WF = yaml.safe_load((ROOT / ".github/workflows/container-publish.yml").read_text())


def _steps(job):
    return {s.get("name"): s for s in WF["jobs"][job]["steps"]}


def test_the_build_step_records_sbom_and_full_provenance():
    build = WF["jobs"]["build"]["steps"]
    step = next(s for s in build if s.get("name") == "Build and push by digest")
    with_ = step.get("with", {})
    assert with_.get("sbom") is True or "type=sbom" in str(with_.get("attests", "")), with_
    assert with_.get("provenance") == "mode=max", with_


def test_the_merge_job_verifies_sbom_and_provenance_for_both_platforms():
    steps = WF["jobs"]["merge"]["steps"]
    names = [s.get("name", "") for s in steps]
    create_idx = names.index("Create manifest list and push")
    after = steps[create_idx + 1:]
    verifiers = [s for s in after if s.get("run") and "SBOM" in s["run"] and "Provenance" in s["run"]]
    assert verifiers, "a verification step must follow the manifest push"
    run = verifiers[0]["run"]
    assert "linux/amd64" in run and "linux/arm64" in run
    assert "exit 1" in run or "exit 2" in run, "the check must fail closed"


def test_no_run_string_interpolates_tags():
    import json

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "run" and isinstance(v, str):
                    assert "${{ steps.meta.outputs.tags }}" not in v, v
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    raw = json.loads(json.dumps(WF))
    walk(raw)


def test_workflow_permissions_unchanged():
    assert WF["permissions"]["packages"] == "write"
    assert WF["permissions"]["contents"] == "read"
    assert "id-token" not in WF["permissions"]
    assert "attestations" not in WF["permissions"]
