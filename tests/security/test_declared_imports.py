"""Every package that `letta/` imports at the top of a file is declared in `pyproject.toml`.

One that only comes along with another package can disappear with an update, and then the server doesn't start.
Not checked: imports inside a function or a `try`. Those are loaded when they are needed, or are optional.
"""

import ast
import pathlib
import re
import sys

import tomllib

_THE_ROOT = pathlib.Path(__file__).resolve().parents[2]
_THE_PROJECT = tomllib.loads((_THE_ROOT / "pyproject.toml").read_text())["project"]

# module -> package, where the names differ
_THE_PACKAGE_OF = {
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "fastmcp": "fastmcp-slim",
    "google": "google-genai",
    "humps": "pyhumps",
    "jwt": "pyjwt",
    "opentelemetry": "opentelemetry-api",
    "yaml": "pyyaml",
}
# only for a service that a deployment has to install itself, in files that nothing else imports at the top
_THE_SERVICES = {"composio", "e2b", "ipython"}
# a package's own building block, which it shows in its interface
_THE_PARTS_OF = {"starlette": "fastapi", "marshmallow": "marshmallow-sqlalchemy"}


def _the_names(the_requirements):
    return {re.match(r"[A-Za-z0-9_.-]+", a_line).group().lower().replace("_", "-") for a_line in the_requirements}


_THE_DECLARED = _the_names(_THE_PROJECT["dependencies"])
_THE_EXTRAS = _the_names(a_line for the_lines in _THE_PROJECT["optional-dependencies"].values() for a_line in the_lines)


def _the_imports_of(the_source):
    for a_node in ast.parse(the_source).body:
        if isinstance(a_node, ast.Import):
            yield from (a_name.name.split(".")[0] for a_name in a_node.names)
        elif isinstance(a_node, ast.ImportFrom) and not a_node.level:
            yield a_node.module.split(".")[0]


def _the_undeclared(the_declared):
    the_found = {}
    for a_file in sorted((_THE_ROOT / "letta").rglob("*.py")):
        for a_module in _the_imports_of(a_file.read_text(encoding="utf-8")):
            if a_module in sys.stdlib_module_names or a_module == "letta":
                continue
            a_module = _THE_PARTS_OF.get(a_module, a_module)
            a_package = _THE_PACKAGE_OF.get(a_module, a_module).lower().replace("_", "-")
            if a_package not in the_declared | _THE_SERVICES:
                the_found.setdefault(a_package, a_file.relative_to(_THE_ROOT).as_posix())
    return the_found


def test_every_import_is_declared():
    assert _the_undeclared(_THE_DECLARED | _THE_EXTRAS) == {}


def test_a_missing_declaration_is_found():
    for a_package in ("requests", "cryptography", "anyio", "pydantic-core", "typing-extensions"):
        assert set(_the_undeclared((_THE_DECLARED | _THE_EXTRAS) - {a_package})) == {a_package}
