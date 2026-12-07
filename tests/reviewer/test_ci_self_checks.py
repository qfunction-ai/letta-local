"""v0.16.42 P0-12 and the start of P0-6: CI (reviewer-authored).

Every `uv sync` in CI uses --locked, so a stale uv.lock fails CI. tests.yml installs the image's extras
(the Dockerfile's) plus dev, so CI tests what ships. A host-suite job runs the pre-push test set and the
rig, evidence and K-8 witness self-tests on Linux, and tests.yml runs on pushes to release branches.
These land in their own commits: pushing a workflow change needs the `workflows` permission, which the
implementer's GitHub App doesn't have (Interim-186 step 6).
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts/hooks/pre-push"
WORKFLOWS = ROOT / ".github/workflows"


def _workflow(name):
    return (WORKFLOWS / name).read_text()


def test_every_uv_sync_in_ci_is_locked():
    syncs = [(f.name, line.strip()) for f in sorted(WORKFLOWS.glob("*.yml")) for line in f.read_text().splitlines() if "uv sync" in line]
    assert syncs, "no uv sync in CI"
    unlocked = [s for s in syncs if "--locked" not in s[1]]
    assert not unlocked, unlocked


def test_ci_extras_are_the_images_plus_dev():
    docker = (ROOT / "Dockerfile").read_text()
    m = re.search(r"RUN uv sync\b((?:[^\n]*\\\n)*[^\n]*)", docker)
    assert m, "no uv sync in the Dockerfile"
    image = set(re.findall(r"--extra (\S+)", m.group(1)))
    assert image, "the Dockerfile's uv sync names no extras"
    for line in [x for x in _workflow("tests.yml").splitlines() if "uv sync" in x]:
        assert set(re.findall(r"--extra (\S+)", line)) == image | {"dev"}, line


def test_ci_runs_the_pre_push_test_set_on_release_branches():
    hook_sets = re.findall(r"-m pytest (tests/\S+(?: tests/\S+)*)", HOOK.read_text())
    assert hook_sets, "no pytest command in the hook"
    ci = _workflow("tests.yml")
    assert hook_sets[0] in ci, f"CI does not run the hook's test set: {hook_sets[0]}"
    assert re.search(r"branches: \[ main, 'letta/\*\*' \]", ci), "CI does not run on release-branch pushes"


def test_ci_runs_the_self_tests():
    ci = _workflow("tests.yml")
    assert "SMOKE_SELF_TEST=1 bash scripts/smoke/smoke_test.sh" in ci
    assert "bash scripts/smoke/post_evidence.sh self-test" in ci
    assert "K8_SELF_TEST=1 bash scripts/smoke/endpoint_key_witness.sh" in ci
