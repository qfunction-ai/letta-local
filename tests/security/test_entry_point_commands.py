"""The two commands, `letta` and `theta`, start the same program.

The product is named Theta. The Python package is still `letta`, and the
`letta` command keeps working, so the new name is a second entry point
next to it with the same target - not a new program.

This test reads pyproject.toml and checks:

  - both names are there, and both point at the same target;
  - the target is the package's own `main:app`;
  - the package name in pyproject.toml is still `letta` (the package
    keeps its name, so every import stays as it is).
"""

import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"


def _pyproject():
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)


def test_both_commands_are_declared_and_point_at_the_same_target():
    scripts = _pyproject()["project"]["scripts"]
    assert "letta" in scripts, "the letta command keeps working"
    assert "theta" in scripts, "the new name is a command next to letta"
    assert scripts["theta"] == scripts["letta"], (
        f"theta and letta must start the same program: {scripts['theta']} vs {scripts['letta']}"
    )


def test_the_target_is_the_package_own_main():
    scripts = _pyproject()["project"]["scripts"]
    assert scripts["theta"] == "letta.main:app", (
        f"the command starts the package's own program: {scripts['theta']}"
    )


def test_the_package_keeps_its_name():
    assert _pyproject()["project"]["name"] == "letta", (
        "the Python package keeps the name letta, so every import stays as it is"
    )
