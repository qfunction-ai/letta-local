"""CI actions pinned to commits; the Migration Tester runs on every PR (reviewer).

A tag like `actions/checkout@v4` can be moved to other code by whoever controls that repository, and the workflow
runs whatever it points to, with the workflow's token (container-publish.yml can write packages). Every action is
pinned to a full commit SHA, with the tag it was resolved from in a comment. The Migration Tester ran only on PRs
that changed a .py file under its path filter; as a required check it has to run on every PR.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$")
PINNED = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?@[0-9a-f]{40}$")


def _uses():
    for f in sorted(WORKFLOWS.glob("*.yml")):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            m = USES.match(line)
            if m:
                yield f.name, n, m.group(1), m.group(2)


def test_there_are_actions_to_check():
    assert len(list(_uses())) >= 10


def test_every_action_is_pinned_to_a_commit():
    loose = [(f, n, ref) for f, n, ref, _ in _uses() if not ref.startswith(("./", "docker://")) and not PINNED.match(ref)]
    assert not loose, loose


def test_every_pin_names_its_tag():
    unnamed = [(f, n, ref) for f, n, ref, rest in _uses() if PINNED.match(ref) and not re.search(r"#\s*v\d", rest)]
    assert not unnamed, unnamed


def test_migration_tester_runs_on_every_pull_request():
    import yaml

    workflow = yaml.safe_load((WORKFLOWS / "migration-test.yml").read_text())
    on = workflow.get(True) or workflow.get("on") or {}
    push_branches = (on.get("push") or {}).get("branches") or []
    assert "pull_request:" in (WORKFLOWS / "migration-test.yml").read_text().split("\njobs:", 1)[0]
    assert "paths:" not in (WORKFLOWS / "migration-test.yml").read_text().split("\njobs:", 1)[0], (
        "the Migration Tester still has a path filter"
    )
    assert "main" in push_branches and "letta/**" in push_branches, "the Migration Tester does not run on release-branch pushes"
