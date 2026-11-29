# tests/reviewer/test_i79_1_lines.py  (reviewer-authored; commit unchanged)
import asyncio
import letta.functions.function_sets.file_persistence as fp
from letta.services.tool_executor.files_tool_executor import LettaFileToolExecutor

RAW = b"alpha\r\nbeta\r\ngamma\x0cdelta\xe2\x80\xa8epsilon\n"
WANT = ["alpha", "beta", "gamma\x0cdelta\u2028epsilon"]  # \u2028 kept as an escape (a literal U+2028 breaks the post)

class _S:
    id = "agent-i791"

def _setup(tmp_path, monkeypatch):
    base = tmp_path / "agent_files" / "agent-i791"
    base.mkdir(parents=True)
    (base / "crlf.txt").write_bytes(RAW)
    monkeypatch.setattr(fp, "_agent_file_dir", lambda state, create=True: str(base))
    return LettaFileToolExecutor.__new__(LettaFileToolExecutor)

def test_open_exact_output(tmp_path, monkeypatch):
    ex = _setup(tmp_path, monkeypatch)
    out = ex._open_file_from_filesystem(_S(), "crlf.txt", None, None)
    body = out.split("\n")[1:]
    assert body == [f"{i + 1}: {w}" for i, w in enumerate(WANT)], repr(out)

def test_grep_line_numbers_and_no_cr(tmp_path, monkeypatch):
    ex = _setup(tmp_path, monkeypatch)
    out = asyncio.run(ex._grep_files_filesystem(_S(), "beta"))
    assert "Line 2: beta" in out and "\r" not in out, repr(out)
    out2 = asyncio.run(ex._grep_files_filesystem(_S(), "epsilon"))
    assert "Line 3: gamma\x0cdelta\u2028epsilon" in out2, repr(out2)
