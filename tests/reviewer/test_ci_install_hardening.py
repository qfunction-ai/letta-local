"""The CI install jobs must not run mutable installers or build arbitrary
source in CI. test-pip-install.yml deliberately tests the user-facing install
path (pyproject bounds, not the lockfile), so it is hardened in place: the pip
installer itself is pinned, build scripts are excluded for everything with a
wheel, and source builds are allowed only for the three dependencies with no
usable wheels (demjson3 and wikipedia publish none; psycopg2 publishes no
Linux wheels). dependency-scan.yml installs pip-audit from a hash-checked
requirements file, so any changed byte in any installed wheel fails the job."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
_TEST_PIP_DOC = yaml.safe_load((ROOT / ".github/workflows/test-pip-install.yml").read_text())
_DEP_SCAN_DOC = yaml.safe_load((ROOT / ".github/workflows/dependency-scan.yml").read_text())
# every run: string across all steps of every job (parsed YAML — the raw
# text once hid an invalid mapping value the parser rejects)
TEST_PIP_INSTALL = "\n".join(
    step["run"] for job in _TEST_PIP_DOC["jobs"].values() for step in job["steps"] if "run" in step
)
DEPENDENCY_SCAN = "\n".join(
    step["run"] for job in _DEP_SCAN_DOC["jobs"].values() for step in job["steps"] if "run" in step
)
HASH_FILE = ROOT / ".github/workflows/pip-audit-hashes.txt"


def test_pip_itself_is_pinned():
    """The installer is pinned to an exact version, hash-checked, before it
    resolves anything (--hash only works through a requirements file, so the
    pin is written to a generated one-liner file and installed with
    --require-hashes)."""
    assert "--require-hashes" in TEST_PIP_INSTALL
    m = re.search(r"pip==(\d+\.\d+(?:\.\d+)?)\s+--hash=sha256:([0-9a-f]{64})", TEST_PIP_INSTALL)
    assert m, "no hash-checked pip pin found"
    assert m.group(1) == "26.3"


def test_wheels_only_with_named_source_build_exceptions():
    """--only-binary=:all: keeps build scripts out of CI; the ONLY source
    builds allowed are the wheel-less deps, named explicitly."""
    m = re.search(r"pip install[^\n]*--only-binary=:all:([^\n]*)", TEST_PIP_INSTALL)
    assert m, "--only-binary=:all: missing from the package install"
    exceptions = re.search(r"--no-binary\s+(\S+)", m.group(1))
    assert exceptions, "source-build exceptions must be named"
    assert set(exceptions.group(1).split(",")) == {"demjson3", "wikipedia", "psycopg2"}


def test_pip_audit_installs_from_the_hash_checked_file():
    """pip-audit is installed with --require-hashes from the committed
    requirements file (not the mutable latest). Asserted on the parsed run
    strings: exactly one install touches pip-audit, and it is the
    hash-checked one."""
    installs = [r_ for r_ in DEPENDENCY_SCAN.splitlines() if "pip-audit" in r_ and r_.strip().startswith("python -m pip install")]
    assert installs, "no pip-audit install run found"
    assert len(installs) == 1, installs
    assert "--require-hashes" in installs[0], installs[0]
    assert "pip-audit-hashes.txt" in installs[0], installs[0]
    assert not re.search(r"pip install pip-audit(?!-)", DEPENDENCY_SCAN), "a bare mutable pip-audit install remains"


def test_the_hash_file_covers_the_whole_closure():
    """Every pin carries an exact version AND a sha256 hash; pip-audit itself
    is pinned to the same version the comment declares."""
    lines = [line for line in HASH_FILE.read_text().splitlines() if line and not line.startswith("#")]
    assert lines, "hash file is empty"
    bad = [line for line in lines if not re.match(r"^[\w.-]+==[^\s]+ --hash=sha256:[0-9a-f]{64}$", line)]
    assert not bad, bad
    audits = [line for line in lines if line.startswith("pip-audit==")]
    assert len(audits) == 1 and "pip-audit==2.9.0" in audits[0]
