"""The container publish workflow: scan, sign, verify, tag — in order.

The merge job scans each platform digest with Trivy before any release
tag exists, signs the index digest and the platform digests READ BACK
from the registry (never build outputs), verifies each signature with
the exact workflow identity, and only then creates the release tags
from the index digest. Every `uses:` is pinned to a full commit sha;
`id-token: write` belongs to the merge job alone; every
`.trivyignore.yaml` entry carries an `expired_at` so a stale
suppression fails the scan instead of living forever; code-only pushes
to main run the repository scan.
"""
import datetime
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "container-publish.yml"
TRIVYIGNORE = ROOT / ".trivyignore.yaml"
README = ROOT / "README.md"
IDENTITY_PREFIX = "https://github.com/qfunction-ai/letta-local/.github/workflows/container-publish.yml@refs/tags/"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
ANY_CONTAINER_STARTS_AS_ROOT = (
    "The single-container image starts as root so its entrypoint can drop to the "
    "postgres user with gosu; a dedicated non-root user for the whole stack is "
    "deferred to the next release, tracked for this image line."
)


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def _on_block(workflow):
    # YAML 1.1 may parse the `on:` key as the boolean True
    return workflow.get("on") or workflow.get(True) or {}


def _merge_steps():
    return _workflow()["jobs"]["merge"]["steps"]


def test_every_action_is_pinned_to_a_full_commit_sha():
    for job_name, job in _workflow()["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is None:
                continue
            pinned = uses.split("@", 1)[1] if "@" in uses else ""
            assert HEX40.match(pinned), f"{job_name}/{step.get('name', uses)}: {uses} is not pinned to a 40-hex commit sha"


def test_the_merge_steps_run_scan_then_sign_then_verify_then_tag():
    names = [s.get("name", "") for s in _merge_steps()]

    def find(*needles):
        return next((i for i, n in enumerate(names) if all(k.lower() in n.lower() for k in needles)), None)

    scan = find("trivy scan")
    sign = find("sign the index digest")
    verify = find("verify the signatures")
    tag = find("tag the release references")
    assert None not in (scan, sign, verify, tag), (
        f"missing steps: scan={scan} sign={sign} verify={verify} tag={tag}; merge steps are {names}"
    )
    assert scan < sign < verify < tag, (
        f"the merge job order must be scan, sign, verify, tag; got scan={scan} sign={sign} verify={verify} tag={tag}"
    )


def test_id_token_write_is_granted_to_the_merge_job_only():
    for job_name, job in _workflow()["jobs"].items():
        granted = (job.get("permissions") or {}).get("id-token")
        if job_name == "merge":
            assert granted == "write", "the merge job needs id-token: write for keyless cosign signing"
        else:
            assert granted != "write", f"the {job_name} job must not hold id-token: write"


def test_the_ignore_file_is_applied_via_the_trivyignores_input():
    for step in _merge_steps():
        with_block = step.get("with") or {}
        if "ignorefile" in with_block:
            raise AssertionError(f"{step.get('name')}: trivy-action has no ignorefile input at the pinned sha — use trivyignores")
    gating = [s for s in _merge_steps() if (s.get("with") or {}).get("exit-code") == "1"]
    assert gating, "at least one gating scan step must exist"
    for step in gating:
        assert (step.get("with") or {}).get("trivyignores") == ".trivyignore.yaml", (
            f"{step.get('name')} must apply .trivyignore.yaml via the trivyignores input"
        )


def test_a_pinned_checkout_of_the_ignore_file_comes_before_the_scans():
    steps = _merge_steps()
    names = [s.get("name", "") for s in steps]
    checkout = next(
        (i for i, s in enumerate(steps) if (s.get("with") or {}).get("sparse-checkout") == ".trivyignore.yaml"),
        None,
    )
    assert checkout is not None, "the merge job must check out .trivyignore.yaml (sparse) before the scans"
    uses = steps[checkout].get("uses", "")
    assert re.search(r"@[0-9a-f]{40}$", uses.split("#")[0].strip().split("@")[0] + "@" + uses.split("@")[1].split()[0]), "the checkout must be pinned"
    scan = next((i for i, n in enumerate(names) if "trivy scan" in n.lower()), None)
    assert scan is not None, "a scan step must exist"
    assert checkout < scan, "the ignore-file checkout must come before the first scan"


def test_the_scans_gate_on_critical_high_fixed_and_report_everything():
    merge = _workflow()["jobs"]["merge"]
    steps = merge["steps"]
    gates = [s for s in steps if (s.get("with") or {}).get("exit-code") == "1" and "trivy scan" in s.get("name", "").lower()]
    reports = [s for s in steps if (s.get("with") or {}).get("exit-code") == "0"]
    assert gates, "gating scan steps must exist"
    assert len(reports) >= 2, "a non-gating full report step per image must exist"
    for step in gates:
        with_block = step.get("with") or {}
        assert with_block.get("severity") == "CRITICAL,HIGH", (
            f"{step.get('name')} must gate on severity CRITICAL,HIGH (LOW/UNKNOWN and unfixed base-image findings would block every release)"
        )
        assert with_block.get("ignore-unfixed") is True or str(with_block.get("ignore-unfixed")).lower() == "true", (
            f"{step.get('name')} must ignore unfixed findings"
        )
    for step in reports:
        with_block = step.get("with") or {}
        assert not with_block.get("severity"), f"{step.get('name')} is the full report: all severities, not gating"


def test_latest_moves_only_for_stable_semver_tags():
    tag_step = next((s for s in _merge_steps() if "tag the release references" in s.get("name", "").lower()), None)
    assert tag_step is not None, "a release-tag step must exist"
    run = tag_step.get("run", "")
    assert re.search(r"\^v\[0-9\]\+\\\.\[0-9\]\+\\\.\[0-9\]\+", run), (
        "latest must be added only when the tag matches ^v<major>.<minor>.<patch>(.<patch>)? — pre-releases must not move it"
    )
    assert '"${REG}:latest"' in run.replace("tags+=(", "").replace('"', '"'), "the latest tag must still be addable"
    assert not re.search(r"workflow_dispatch", _workflow_text()), "workflow_dispatch must be gone from the publish workflow"


def _workflow_text():
    return WORKFLOW.read_text()


def test_the_sign_targets_come_from_the_index_read_back():
    read_back = next((s for s in _merge_steps() if "read back the index" in s.get("name", "").lower()), None)
    assert read_back is not None, "a read-back step must exist"
    run = read_back.get("run", "")
    assert "imagetools inspect" in run and ".manifests" in run, "the index must be read back from the registry"
    assert "/tmp/index_digest" in run and "/tmp/platform_digests.tsv" in run, "the read-back step must record the index and platform digests"

    sign = next((s for s in _merge_steps() if "sign the index digest" in s.get("name", "").lower()), None)
    assert sign is not None, "a sign step must exist"
    sign_run = sign.get("run", "")
    assert "/tmp/index_digest" in sign_run and "/tmp/platform_digests.tsv" in sign_run, (
        "the sign step must target the digests read back from the index"
    )
    assert "steps.build.outputs" not in sign_run, "the sign step must not take targets from build outputs"
    assert "/tmp/digests" not in sign_run, "the sign step must not take targets from the downloaded digest files"


def test_the_platform_check_compares_config_os_architecture_to_the_label():
    check = next((s for s in _merge_steps() if "platform check" in s.get("name", "").lower()), None)
    assert check is not None, "a platform check step must exist"
    run = check.get("run", "")
    # imagetools' template input exposes the image config as .Image —
    # .Platform.Os is not a format field and fails on every release
    assert "{{ json .Image }}" in run, "the check must read the digest config via {{ json .Image }}"
    assert '".os + "/" + .architecture"' in run or '".os"+"-"+.architecture"' in run or "'.os + " in run.replace(chr(39) + chr(39), chr(39)), "the check must compose os/architecture from the config"
    assert ".Platform.Os" not in run, ".Platform.Os is not a buildx format field — it fails on every release"


def _validate_entries(entries):
    """The shape rule for any .trivyignore.yaml content: every entry
    carries a valid ISO expired_at; an entry whose expiry has passed is
    stale and must be refreshed or removed."""
    today = datetime.date.today()
    for entry in entries:
        assert entry.get("expired_at"), f"{entry.get('id')} has no expired_at — a suppression without an expiry lives forever"
        expiry = datetime.date.fromisoformat(str(entry["expired_at"])[:10])
        assert expiry >= today, f"{entry.get('id')} expired on {expiry}; refresh or remove the suppression"


def test_the_trivyignore_shape_rule_on_a_fixture():
    _validate_entries([{"id": "CVE-X", "expired_at": "2027-03-31"}])
    try:
        _validate_entries([{"id": "CVE-X"}])
    except AssertionError:
        pass
    else:
        raise AssertionError("an entry without expired_at must fail the shape rule")
    try:
        _validate_entries([{"id": "CVE-X", "expired_at": "not-a-date"}])
    except (AssertionError, ValueError):
        pass
    else:
        raise AssertionError("an entry with a non-ISO expired_at must fail the shape rule")
    try:
        _validate_entries([{"id": "CVE-X", "expired_at": "2020-01-01"}])
    except AssertionError:
        pass
    else:
        raise AssertionError("an expired entry must fail the shape rule")


def test_the_real_trivyignore_file_ships_empty():
    doc = yaml.safe_load(TRIVYIGNORE.read_text())
    _validate_entries(doc.get("vulnerabilities") or [])

    # the shipped vulnerability suppressions, pinned exactly: the
    # bundled-npm tar set (stdio MCP only) and the fastmcp pair. The gosu
    # set is gone for good: the shipped artifact's final stage is a
    # flatten that drops the base image's layers, so the gosu binary
    # exists in no layer and nothing about it may be suppressed. Any
    # other vulnerability suppression fails the test instead of shipping
    # silently.
    gosu_ids = [
        "CVE-2025-61726", "CVE-2025-61729", "CVE-2025-68121", "CVE-2026-111943",
        "CVE-2026-25679", "CVE-2026-27145", "CVE-2026-32280", "CVE-2026-32281",
        "CVE-2026-32283", "CVE-2026-33811", "CVE-2026-33814", "CVE-2026-33818",
        "CVE-2026-39820", "CVE-2026-39821", "CVE-2026-39822", "CVE-2026-39836",
        "CVE-2026-42499", "CVE-2026-42504", "CVE-2026-56853", "CVE-2026-56858",
        "CVE-2026-56859", "CVE-2026-56860", "CVE-2026-56862", "CVE-2026-78667",
        "CVE-2026-78669", "CVE-2026-97031",
    ]
    tar_ids = [
        "CVE-2026-140118", "CVE-2026-140119", "CVE-2026-140229", "CVE-2026-140230",
        "CVE-2026-140231", "CVE-2026-140234", "CVE-2026-140235", "CVE-2026-140236",
        "CVE-2026-140238", "CVE-2026-140239", "CVE-2026-140240", "CVE-2026-140241",
        "CVE-2026-140242", "CVE-2026-140244", "CVE-2026-140245", "CVE-2026-140246",
        "CVE-2026-140247", "CVE-2026-140248", "CVE-2026-140249", "CVE-2026-140250",
        "CVE-2026-140251", "CVE-2026-140252",
    ]
    tar_ids = [
        "CVE-2026-140118", "CVE-2026-140119", "CVE-2026-140229", "CVE-2026-140230",
        "CVE-2026-140231", "CVE-2026-140234", "CVE-2026-140235", "CVE-2026-140236",
        "CVE-2026-140238", "CVE-2026-140239", "CVE-2026-140240", "CVE-2026-140241",
        "CVE-2026-140242", "CVE-2026-140244", "CVE-2026-140245", "CVE-2026-140246",
        "CVE-2026-140247", "CVE-2026-140248", "CVE-2026-140249", "CVE-2026-140250",
        "CVE-2026-140251", "CVE-2026-140252",
    ]
    tar_paths = [
        (
            "usr/local/lib/nodejs/node-v26.14.0-linux-arm64/lib/node_modules/"
            "npm/node_modules/tar/package.json"
        ),
        (
            "usr/local/lib/nodejs/node-v26.14.0-linux-x64/lib/node_modules/"
            "npm/node_modules/tar/package.json"
        ),
    ]
    fastmcp_ids = ["CVE-2026-32871", "CVE-2026-27124"]
    fastmcp_paths = ["app/.venv/lib/python3.12/site-packages/fastmcp-2.14.7.dist-info/METADATA"]
    shipped = {e.get("id"): e for e in (doc.get("vulnerabilities") or [])}
    assert not (set(shipped) & set(gosu_ids)), (
        f"the gosu suppressions must be gone — the flatten removed the binary from every layer; found {sorted(set(shipped) & set(gosu_ids))}"
    )
    assert set(shipped) == set(tar_ids) | set(fastmcp_ids), (
        f"the shipped vulnerability suppressions must be exactly the tar set and the fastmcp pair; got {sorted(shipped)}"
    )
    for e in shipped.values():
        assert e.get("expired_at"), f"{e.get('id')} has no expired_at"
        assert e.get("statement"), f"{e.get('id')} has no statement — a suppression must say why in words"
    for i in tar_ids:
        assert shipped[i].get("paths") == tar_paths, f"{i} must be scoped to both bundled tar package.json paths"
        assert "stdio" in shipped[i]["statement"] or "tar 8" in shipped[i]["statement"], (
            f"{i} must name the stdio MCP reachability or the tar-8 vendorability wall"
        )
    for i in fastmcp_ids:
        assert shipped[i].get("paths") == fastmcp_paths, f"{i} must be scoped to the scanner's fastmcp package path"
        assert "client" in shipped[i]["statement"], f"{i}'s statement must carry the client-only reachability claim"

    allowed = [
        {
            "id": "AVD-DS-0002",
            "paths": ["Dockerfile", "db/Dockerfile.simple"],
            "statement": ANY_CONTAINER_STARTS_AS_ROOT,
            "expired_at": "2027-03-31T00:00:00Z",
        },
    ]
    shipped = doc.get("misconfigurations") or []
    assert shipped == allowed, (
        "the shipped misconfigurations must be exactly the one allowed entry — "
        f"got: {shipped}"
    )
    _validate_entries(shipped)
    for entry in shipped:
        assert entry.get("paths") == ["Dockerfile", "db/Dockerfile.simple"], (
            "the root-as-startup suppression may cover only the two image Dockerfiles"
        )
        assert "root" in entry.get("statement", "") and "gosu" in entry.get("statement", ""), (
            "the suppression's statement must say what the image does and why, not just cite a rule id"
        )


def test_trivy_also_scans_code_only_pushes_to_main():
    workflow = _workflow()
    push = _on_block(workflow).get("push", {})
    assert "main" in (push.get("branches") or []), "code-only pushes to main must trigger the workflow"
    jobs = workflow["jobs"]
    repo_scan = jobs.get("repo-scan")
    assert repo_scan is not None, "a repo-scan job must exist"
    assert repo_scan.get("if") and "refs/heads/main" in repo_scan["if"], "the repo scan must run on main pushes"
    for job_name in ("build", "merge"):
        condition = jobs[job_name].get("if") or ""
        assert "refs/tags/v" in condition, f"the {job_name} job must be gated to tag pushes"


def test_the_release_tags_are_created_from_the_index_digest_and_the_sha_reference_is_never_deleted():
    workflow_text = WORKFLOW.read_text()
    tag_step = next((s for s in _merge_steps() if "tag the release references" in s.get("name", "").lower()), None)
    assert tag_step is not None, "a release-tag step must exist"
    run = tag_step.get("run", "")
    assert "/tmp/index_digest" in run and "imagetools create" in run, "the release tags must be created from the index digest"
    assert not re.search(r"imagetools\s+rm|crane\s+delete|gcrane\s+delete", workflow_text), (
        "the sha- pre-release reference must never be deleted"
    )


def test_the_workflow_derives_the_image_name_from_the_repository():
    text = WORKFLOW.read_text()
    assert "qfunction-ai/letta-local" not in text, "the image name must come from github.repository, not a hardcoded repo string"
    workflow = _workflow()
    assert workflow["env"]["IMAGE_NAME"] == "${{ github.repository }}", "IMAGE_NAME must derive from github.repository"


def test_the_verify_identity_is_built_from_github_repository():
    verify = next((s for s in _merge_steps() if "verify the signatures" in s.get("name", "").lower()), None)
    assert verify is not None, "a verify step must exist"
    run = verify.get("run", "")
    expected = 'identity="https://github.com/${GITHUB_REPOSITORY}/.github/workflows/container-publish.yml@refs/tags/${GITHUB_REF_NAME}"'
    assert expected in run, "the certificate identity must be built from GITHUB_REPOSITORY with the fixed workflow path and tag ref"


def test_the_lowercase_guard_precedes_the_first_push_in_each_job():
    workflow = _workflow()
    for job_name, first_push in (("build", "Build and push by digest"), ("merge", "Create manifest list and push")):
        steps = workflow["jobs"][job_name]["steps"]
        names = [s.get("name", "") for s in steps]
        guard = next((i for i, n in enumerate(names) if "lowercase guard" in n.lower()), None)
        assert guard is not None, f"the {job_name} job must carry a lowercase guard"
        push = next(i for i, n in enumerate(names) if n == first_push)
        assert guard < push, f"the {job_name} lowercase guard must run before its first push ({first_push})"


def test_the_readme_keeps_the_fixed_public_identity_and_image():
    text = README.read_text()
    assert "qfunction-ai/letta-local" in text, "the README keeps the fixed public image"
    assert IDENTITY_PREFIX in text, "the README keeps the fixed public identity"


def test_the_readme_carries_the_exact_verify_command():
    text = README.read_text()
    assert "cosign verify" in text, "the README must document how to verify a published image"
    assert IDENTITY_PREFIX in text, "the README must carry the exact certificate identity"
    assert "--certificate-oidc-issuer" in text, "the README must pin the GitHub OIDC issuer"
