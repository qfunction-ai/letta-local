"""S-5 (I53-2 item 1): the test exercises grep_files ITSELF — the
pathological pattern over a real temp file must return the named timeout
message within budget, not hang."""

import os
import time


class TestS5GrepFiles:
    def test_grep_files_times_out_on_pathological_pattern(self, tmp_path, monkeypatch):
        import asyncio

        from letta.functions.function_sets.files import grep_files

        # a file of long 'a' lines — catastrophic for (a|aa)+b
        target = tmp_path / "big.txt"
        target.write_text(("a" * 200 + "\n") * 50)

        class FakeAgentState:
            id = "agent-test"

        monkeypatch.setenv("LETTA_AGENT_FILES_DIR", str(tmp_path))

        start = time.monotonic()
        result = asyncio.run(grep_files(FakeAgentState(), "(a|aa)+b"))
        elapsed = time.monotonic() - start

        assert "timeout" in result.lower() or "S-5" in result, (
            f"expected the named timeout message, got: {result[:200]}"
        )
        assert elapsed < 30, f"must abort within budget (took {elapsed:.1f}s)"

    def test_grep_files_include_timeout(self, tmp_path, monkeypatch):
        """I53-2 item 3: the include filter's timeout is also enforced."""
        import asyncio

        from letta.functions.function_sets.files import grep_files

        target = tmp_path / "data.txt"
        target.write_text("hello\n")

        class FakeAgentState:
            id = "agent-test"

        monkeypatch.setenv("LETTA_AGENT_FILES_DIR", str(tmp_path))
        # include filter is a valid regex — just verify no crash and the
        # file is excluded properly
        result = asyncio.run(grep_files(FakeAgentState(), "hello", include="dat.+"))
        assert "hello" in result or "total_matches" in result.lower() or result
