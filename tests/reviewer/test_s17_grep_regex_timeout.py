"""v0.16.42 S-17: grep_files on the server's own executor can't be held by a catastrophic pattern
(reviewer-authored).

The pattern check was length plus compile, and the search ran synchronously inside a coroutine, so the
30-second `asyncio.wait_for` could not interrupt it: one pattern such as `(a+)+$` blocked the event loop for every
user. Every search now goes through regex_guard: the `regex` engine (already a dependency) with a per-call
timeout that never exceeds what is left of the operation's overall deadline. Running out raises RegexTimeout, a
ValueError, so the tool returns an error.

The behaviour tests need the `regex` package (present in the project environment).
"""

import ast
import importlib.util
import pathlib
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
GUARD = ROOT / "letta/services/tool_executor/regex_guard.py"
EXECUTOR = ROOT / "letta/services/tool_executor/files_tool_executor.py"

EVIL = r"(a+)+$"
VICTIM = "a" * 40 + "b"  # `re` backtracks for a very long time on this
SLOW, LONG = r"[0-9]{3}[a-f]{3}", "x" * 10_000_000  # no literal to skip ahead on: every position is tried


def _guard():
    rx = pytest.importorskip("regex")
    if not getattr(rx, "__file__", None):
        pytest.skip("the real regex package is not installed here (a stand-in module was found)")
    spec = importlib.util.spec_from_file_location("regex_guard_under_test", GUARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bounded(fn):
    started = time.monotonic()
    try:
        fn()
    except ValueError:
        pass
    return time.monotonic() - started


def test_a_catastrophic_pattern_returns_or_stops_quickly():
    # `re` takes minutes here. Whatever the regex engine does with it (it may also refuse to backtrack), the
    # search must come back, with a result or a RegexTimeout, well inside the bound.
    g = _guard()
    deadline = g.Deadline(30, call_timeout=0.2)
    assert _bounded(lambda: deadline.search(g.compile_guarded(EVIL), VICTIM)) < 5
    assert _bounded(lambda: deadline.search(g.compile_guarded(r"^(\w+\s?)*$"), "word " * 40 + "!")) < 5


class _Compiled:
    """Stands in for a compiled pattern: records the timeout it is given, and can time out on demand."""

    def __init__(self, raise_timeout=False):
        self.timeouts = []
        self._raise = raise_timeout

    def search(self, text, timeout=None):
        self.timeouts.append(timeout)
        if self._raise:
            raise TimeoutError("regex timed out")
        return None


def test_an_engine_timeout_surfaces_as_regex_timeout():
    # Deterministic (no timing): the engine's TimeoutError becomes RegexTimeout. A real slow scan was flaky
    # here: whether the engine checks its clock before a 10 MB scan finishes depends on machine load
    # (Interim-219 step 4).
    g = _guard()
    with pytest.raises(g.RegexTimeout):
        g.Deadline(30).search(_Compiled(raise_timeout=True), "x")


def test_each_call_gets_the_smaller_of_the_cap_and_the_time_left():
    g = _guard()
    capped = _Compiled()
    g.Deadline(30, call_timeout=0.2).search(capped, "x")
    assert capped.timeouts == [0.2]
    budget = _Compiled()
    g.Deadline(0.5, call_timeout=10).search(budget, "x")
    assert 0 < budget.timeouts[0] <= 0.5


def test_the_overall_deadline_caps_every_call():
    g = _guard()
    deadline = g.Deadline(0.000001, call_timeout=10)  # the per-call cap is larger: the deadline must win
    time.sleep(0.01)
    with pytest.raises(g.RegexTimeout):
        deadline.search(g.compile_guarded(SLOW), LONG)


def test_an_exhausted_deadline_refuses_further_searches():
    g = _guard()
    deadline = g.Deadline(0)
    with pytest.raises(g.RegexTimeout):
        deadline.search(g.compile_guarded("x"), "x")


def test_timeouts_are_value_errors_so_the_tool_reports_them():
    assert issubclass(_guard().RegexTimeout, ValueError)


def test_ordinary_searches_still_match_like_re():
    g = _guard()
    deadline = g.Deadline(5)
    assert deadline.search(g.compile_guarded(r"error\s+\d+"), "line: ERROR 42 here")  # IGNORECASE by default
    assert not deadline.search(g.compile_guarded("needle"), "haystack")
    assert deadline.search(g.compile_guarded("^b", multiline=True), "a\nb")
    assert not deadline.search(g.compile_guarded("abc", ignore_case=False), "ABC")


def test_an_invalid_pattern_is_a_value_error():
    g = _guard()
    with pytest.raises(ValueError):
        g.compile_guarded("(unclosed")


# ------------------------------------------------------------------ the executor uses it everywhere


def _source():
    return EXECUTOR.read_text()


def _method(name):
    tree = ast.parse(_source())
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(name)


def test_grep_paths_compile_with_the_guard_and_never_with_re():
    for name in ("grep_files", "_grep_files_filesystem"):
        src = _method(name)
        assert "compile_guarded(" in src, name
        assert "re.compile(" not in src, name
        assert "Deadline(self.GREP_TIMEOUT_SECONDS)" in src, name


def test_every_grep_search_goes_through_the_deadline():
    for name in ("grep_files", "_grep_files_filesystem"):
        src = _method(name)
        searches = [ln.strip() for ln in src.splitlines() if ".search(" in ln]
        assert searches, name
        assert all("deadline.search(" in ln for ln in searches), (name, searches)
        assert "await deadline.pace()" in src, name  # yields to other requests on time (F4; test_f4_redaction_and_grep.py)


def test_the_executor_imports_the_guard():
    assert "from letta.services.tool_executor.regex_guard import Deadline, compile_guarded" in _source()
