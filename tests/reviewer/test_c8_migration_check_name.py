"""v0.16.42: the Migration Tester reports under a unique check name (reviewer-authored).

The main-gate ruleset will require the Migration Tester. A required status check is matched by name only, and
the job was named `test`: any job called `test` in any workflow, including one a pull request adds, would then
satisfy it. The job now has a name no other workflow job uses.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CHECK = "alembic-migration-test"


def _job_names(text):
    """(job id, check name) pairs: the check name is the job's `name:` if it has one, else its id."""
    jobs = text.split("\njobs:\n", 1)[1]
    out = []
    for m in re.finditer(r"^  ([A-Za-z0-9_-]+):\n((?:    .*\n|\n)*)", jobs, re.M):
        named = re.search(r"^    name: *(.+)$", m.group(2), re.M)
        out.append((m.group(1), named.group(1).strip().strip("'\"") if named else m.group(1)))
    return out


def test_the_migration_job_has_the_unique_check_name():
    assert _job_names((WORKFLOWS / "migration-test.yml").read_text()) == [("test", CHECK)]


def test_no_other_workflow_job_uses_that_name():
    others = [(wf.name, job, name) for wf in sorted(WORKFLOWS.glob("*.yml")) if wf.name != "migration-test.yml"
              for job, name in _job_names(wf.read_text()) if name == CHECK or job == CHECK]
    assert others == []
