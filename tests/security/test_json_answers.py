"""Every answer is written by Python's own JSON encoder, in the form it had before."""

import ast
import dataclasses
import enum
import json
import pathlib
import tomllib
import uuid
from datetime import date, datetime, timezone

import pytest

from letta.server.rest_api.json_response import IndentedJSONResponse, SafeJSONResponse, to_json

ROOT = pathlib.Path(__file__).resolve().parents[2]


class _Color(enum.Enum):
    RED = "red"


@dataclasses.dataclass
class _Point:
    x: int = 1


@pytest.mark.parametrize(
    "the_value, the_text",
    [
        ({"a": [1, 2.5, None, True], "b": {}}, '{"a":[1,2.5,null,true],"b":{}}'),
        ("Grüße \U0001f600 \u2028 \x01 \"", '"Grüße \U0001f600 \u2028 \\u0001 \\""'),
        ({"n": float("nan"), "i": [float("inf"), -float("inf")]}, '{"n":null,"i":[null,null]}'),
        ({"half": "a\ud83db"}, '{"half":"ab"}'),
        ({1: 1, None: 2, uuid.UUID(int=0): 3, _Color.RED: 4}, '{"1":1,"null":2,"00000000-0000-0000-0000-000000000000":3,"red":4}'),
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), '"2026-01-02T03:04:05+00:00"'),
        ([date(2026, 1, 2), _Color.RED, _Point(), uuid.UUID(int=0)], '["2026-01-02","red",{"x":1},"00000000-0000-0000-0000-000000000000"]'),
    ],
)
def test_the_form_of_an_answer(the_value, the_text):
    assert SafeJSONResponse(the_value).body == the_text.encode()


def test_nested_lists_of_strings_and_numbers_come_back_whole():
    the_value = [[["s" * a_length, 1.7976931348623157e308, a_length], [[[]]] * a_length] for a_length in range(300)]
    assert json.loads(to_json(the_value)) == the_value


def test_an_exported_agent_is_indented():
    assert to_json({"a": [1, {}], "b": []}, indent=2) == b'{\n  "a": [\n    1,\n    {}\n  ],\n  "b": []\n}'


def test_deep_lists_are_not_indented():
    """Each level repeats the indentation: a small body became an answer of hundreds of megabytes."""
    the_value = "x"
    for _ in range(500):
        the_value = [the_value]
    assert len(IndentedJSONResponse({"a": the_value}).body) < 2000


def test_what_has_no_form_in_json_is_an_error():
    with pytest.raises(TypeError, match="object"):
        to_json({"a": object()})


def test_the_server_does_not_use_orjson():
    for a_file in (ROOT / "letta").rglob("*.py"):
        the_modules = set()
        for a_node in ast.walk(ast.parse(a_file.read_text())):
            if isinstance(a_node, ast.Import):
                the_modules |= {a_name.name.split(".")[0] for a_name in a_node.names}
            elif isinstance(a_node, ast.ImportFrom):
                the_modules.add((a_node.module or "").split(".")[0])
                assert not {a_name.name for a_name in a_node.names} & {"ORJSONResponse", "UJSONResponse"}, a_file
        assert "orjson" not in the_modules, a_file


def test_the_image_does_not_contain_orjson():
    the_packages = {a_package["name"]: a_package for a_package in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    the_line = next(a_line for a_line in (ROOT / "Dockerfile").read_text().splitlines() if "--extra postgres" in a_line)
    the_extras = [a_word for a_word in the_line.replace("\\", " ").split() if a_word != "--extra"]
    assert "server" in the_extras
    the_waiting = [("letta", an_extra) for an_extra in [None, *the_extras]]
    the_seen = set()
    while the_waiting:
        a_name, an_extra = the_waiting.pop()
        if (a_name, an_extra) in the_seen:
            continue
        the_seen.add((a_name, an_extra))
        a_package = the_packages[a_name]
        for a_need in a_package.get("dependencies", []) if an_extra is None else a_package.get("optional-dependencies", {}).get(an_extra, []):
            the_waiting += [(a_need["name"], None), *((a_need["name"], one) for one in a_need.get("extra", []))]
    the_names = {a_name for a_name, _ in the_seen}
    assert len(the_names) > 100 and "fastapi" in the_names
    assert "orjson" not in the_names
