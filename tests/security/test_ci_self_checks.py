"""The CI self-checks.

Every `uv sync` in CI uses --locked, so a stale uv.lock fails CI. tests.yml installs the image's extras
(the Dockerfile's) plus dev, so CI tests what ships. A host-suite job runs the pre-push test set and the
rig, evidence and endpoint key witness self-tests on Linux, and tests.yml runs on pushes to release branches.
These land in their own commits: pushing a workflow change needs the `workflows` permission, which the
the bot identity can't hold.
"""

import pathlib
import re

import yaml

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


# the test folder is tests/security after the folder move, tests/reviewer
# before it; the hook resolves it per worktree, CI per job step
FOLDER_RESOLUTION = 'T=tests/security; [ -d "$T" ] || T=tests/reviewer'
CI_TEST_SET = 'pytest tests/test_v041_*.py "$T"/*.py'


def test_ci_runs_the_pre_push_test_set_on_release_branches():
    hook = HOOK.read_text()
    hook_sets = re.findall(r"-m pytest (tests/test_v041_\*\.py \"\$\{(\w+)\}\"/\*\.py)", hook)
    assert len(hook_sets) == 2, f"expected the hook's two pytest runs (pushed and baseline), found {hook_sets}"
    hook_text = hook.replace(" ", "")
    assert 'if[-d"$1/tests/security"];then\necho"tests/security"\nelif[-d"$1/tests/reviewer"];then\necho"tests/reviewer"' in hook_text, (
        "the hook resolves tests/security first, then tests/reviewer"
    )
    ci = _workflow("tests.yml")
    workflow = yaml.safe_load(ci)
    on = workflow.get("on") or workflow.get(True)
    assert on["push"]["branches"] == ["main", "letta/**", "theta/**"], "CI does not run on release-branch pushes"
    jobs = workflow["jobs"]
    for job in ("host-suite", "host-suite-py311"):
        runs = [str(step.get("run", "")) for step in jobs[job]["steps"] if "pytest" in str(step.get("run", ""))]
        assert len(runs) == 1, f"{job}: expected one pytest step, found {len(runs)}"
        assert FOLDER_RESOLUTION in runs[0], f"{job}: the step must resolve the test folder"
        assert CI_TEST_SET in runs[0], f"{job}: the step must run the hook's test set"


def test_ci_runs_the_pre_push_test_set_on_python_3_11():
    job = yaml.safe_load(_workflow("tests.yml"))["jobs"]["host-suite-py311"]
    assert str(job.get("env", {}).get("UV_PYTHON")) == "3.11", job.get("env")
    runs = [str(step.get("run", "")) for step in job["steps"]]
    check = [r for r in runs if "sys.version_info[:2] == (3, 11)" in r]
    install = [i for i, r in enumerate(runs) if "uv sync --locked" in r]
    tests = [i for i, r in enumerate(runs) if CI_TEST_SET in r]
    assert check and install and tests, runs
    assert install[0] < runs.index(check[0]) < tests[0], "install, then the interpreter check, then the tests"


def test_the_repository_scan_runs_before_merge_with_the_main_push_settings():
    scan = yaml.safe_load(_workflow("repo-scan.yml"))
    on = scan.get("on") or scan.get(True)
    assert on["push"]["branches"] == ["letta/**", "theta/**", "stage/**"], on
    publish = yaml.safe_load(_workflow("container-publish.yml"))

    def trivy(steps):
        found = [step for step in steps if str(step.get("uses", "")).startswith("aquasecurity/trivy-action@")]
        assert len(found) == 1, found
        return found[0]

    pre = trivy(scan["jobs"]["repo-scan"]["steps"])
    main = trivy(publish["jobs"]["repo-scan"]["steps"])
    assert pre["uses"] == main["uses"], "the same pinned Trivy action as the main-push scan"
    assert pre["with"] == main["with"], "the same scan settings as the main-push scan"
    assert pre["with"]["scan-type"] == "fs" and pre["with"]["exit-code"] == "1", pre["with"]


def test_the_other_release_branch_checks_run_on_both_branch_names():
    """The release branches were called letta/... and are called theta/...
    now: a check that knows only the old name silently stops running."""
    for name in ("dependency-scan.yml", "migration-test.yml"):
        workflow = yaml.safe_load(_workflow(name))
        on = workflow.get("on") or workflow.get(True)
        branches = on["push"]["branches"]
        assert "letta/**" in branches and "theta/**" in branches, f"{name}: {branches}"


def test_ci_runs_the_self_tests():
    ci = _workflow("tests.yml")
    assert "SMOKE_SELF_TEST=1 bash scripts/smoke/smoke_test.sh" in ci
    assert "bash scripts/smoke/post_evidence.sh self-test" in ci
    assert "K8_SELF_TEST=1 bash scripts/smoke/endpoint_key_witness.sh" in ci


def test_both_host_suite_jobs_check_out_the_full_history():
    # tests in the pre-push set read older commits with `git show`, so a
    # shallow checkout fails them (the 3.11 job did, before this)
    jobs = yaml.safe_load(_workflow("tests.yml"))["jobs"]
    for job in ("host-suite", "host-suite-py311"):
        checkout = [s for s in jobs[job]["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")]
        assert len(checkout) == 1, f"{job}: {checkout}"
        assert (checkout[0].get("with") or {}).get("fetch-depth") == 0, f"{job}: checkout must fetch the full history"
