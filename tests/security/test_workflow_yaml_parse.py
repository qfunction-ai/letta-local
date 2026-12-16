"""Every workflow file must parse as YAML with a jobs mapping.

Background: test-pip-install.yml at 9a8bfb64 shipped an invalid mapping
value (an unquoted plain scalar whose ':all:' segment read as a mapping
key), and no test noticed because the structural tests matched the file as
raw text and the behavioural runs copied command strings out of it. This
test parses each workflow the way GitHub Actions does."""

from pathlib import Path

import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml"))


def test_every_workflow_parses_and_has_jobs():
    assert WORKFLOWS, "no workflow files found"
    bad = []
    for wf in WORKFLOWS:
        try:
            doc = yaml.safe_load(wf.read_text())
        except yaml.YAMLError as exc:
            bad.append(f"{wf.name}: {exc}")
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("jobs"), dict):
            bad.append(f"{wf.name}: missing a jobs mapping")
    assert not bad, bad
