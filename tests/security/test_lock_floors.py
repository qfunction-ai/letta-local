"""The lockfile floors for the flagged advisory fixes.

Each scanned package with a fixed vulnerability must sit at least at the
first version carrying the fix, so a later lock change cannot silently
drop back under it. Read straight from uv.lock so a downgrade fails the
suite, not the scan.
"""

import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "uv.lock"

# package -> the first version that clears the flagged advisories
FLOORS = {
    "granian": "2.7.4",
    "langchain": "0.3.30",
    "langsmith": "0.8.18",
    "msgpack": "1.2.3",
    "python-engineio": "4.13.2",
    "python-socketio": "5.16.2",
    "tornado": "6.5.9",
    "virtualenv": "21.14.9",
    "soupsieve": "3.0.2",
    "langchain-core": "1.2.22",
    "httpx2": "2.12.0",
    "httpcore2": "2.10.0",
}


def _locked_versions() -> dict[str, list[str]]:
    data = tomllib.loads(LOCK.read_text())
    versions: dict[str, list[str]] = {}
    for package in data["package"]:
        versions.setdefault(package["name"], []).append(package["version"])
    return versions


def test_every_flagged_package_sits_at_its_fix_floor():
    locked = _locked_versions()
    for name, floor in FLOORS.items():
        assert name in locked, (
            f"{name} vanished from the lock; the floor test must follow the "
            "package, not disappear with it"
        )
        lowest = min(Version(v) for v in locked[name])
        assert lowest >= Version(floor), (
            f"{name} sits at {lowest}, below the fix floor {floor}; "
            "upgrade the lock entry back over the floor"
        )


@pytest.mark.xfail(
    strict=True,
    reason="fastmcp is repinned to fastmcp>=3.4.10,<4 separately; until then "
    "the lock carries 2.14.7, below the 3.4.10 that clears CVE-2026-32871",
)
def test_fastmcp_sits_at_its_fix_floor():
    locked = _locked_versions()
    lowest = min(Version(v) for v in locked["fastmcp"])
    assert lowest >= Version("3.4.10"), (
        f"fastmcp sits at {lowest}, below the repin floor 3.4.10"
    )
